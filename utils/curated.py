# Curated open-source datasets as a train_sources source (`type: curated`), read in place from a curated_dataset/
# folder (the data curation repo's layout: _index/samples.parquet, <dataset>/annotation_<split>.parquet,
# manifest.json), without converting the images or labels to YOLO files.
#
# The unit is a curated *sample* (a row of _index/samples.parquet): a whole image, or a 1024 px tile of an image whose
# long side is above 2048 px. Each sample is one frame here: its window is cropped out of the image file when loaded,
# then trained like any frame (resize mode, mosaic, crops). Selection follows the curation repo:
#   train: a curated variant (dedup, bal50, ... or a budgeted ranking: bal / rand / rand_dedup with budget: N),
#   val:   an eval filter (raw, dedup, dedup_noleak; val / test are never subsampled by the curation), optionally
#          capped to max_samples (a seeded, fixed subset).
# Labels: objects of super class 'vehicle' become class vehicle_class (default 0); every other class (person, cycle,
# other) is left unlabelled, i.e. background. An object belongs to a window if at least min_in_window (0.5) of its
# box area is inside it (its centre, for zero-area boxes), as in the curation repo; boxes are clipped to the window.
# Samples overlapping an 'ignore' region are skipped (this loader has no ignore regions to mask in the loss).
#
# Data yaml (README.md, section 8, "Curated open-source data"):
#   - name: open_vehicles
#     type: curated
#     root: /mnt/datasets/curated_dataset
#     variant: bal50            # or variant: bal + budget: 200000
#     modality: rgb             # rgb or ir (required)
#     exclude_datasets: [...]   # optional: datasets: [...] (only these), domains: [uav, aerial, ...]
#     val: {split: val, eval_variant: dedup_noleak, max_samples: 5000}   # optional
#     weight: 30
#     simulated: true
#
# Selection fingerprint: '<samples>:<hash of their ids>'. tools/propose_weights.py writes it into the yaml it outputs
# (fingerprint: on the source, and on its val); training then stops if the selection no longer matches (e.g. the
# curation was re-run), so the weights are never applied to a different selection unnoticed.

import hashlib
import json
import keyword
import logging
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from utils.datasets import LoadImagesAndLabels, DEFAULT_LABEL_FOLDER
from utils.sensor_profile import SENSOR_KEYS

logger = logging.getLogger(__name__)

# Copied from the curation repo (curation/subsets.py, curation/torch_dataset.py), used unless curation_repo: is set
# (then its own query_for() is used) or a query: is given. Each is a pandas query on _index/samples.parquet.
VARIANTS = {
    'raw': 'tile_id >= 0',
    'raw_noleak': 'cur_raw_noleak',
    'dedup': 'cur_dedup',
    'dedup_t090': 'cur_dedup_t090 and not cur_eval_leak',
    'dedup_t095': 'cur_dedup_t095 and not cur_eval_leak',
    'bal50': 'cur_bal50',
    'bal25': 'cur_bal25',
    'bal50_hard': 'cur_bal50_hard',
    'bal50_bg15': 'cur_bal50_bg15',
    'bal50_hard_bg15': 'cur_bal50_hard_bg15',
    'rand_dedupsize': 'cur_rand_dedupsize',
    'rand_bal50size': 'cur_rand_bal50size',
    'protect': 'cur_dedup and cur_protect',
    'background': 'cur_dedup and is_background',
}
BUDGETED = {'bal': 'cur_bal_rank', 'rand': 'cur_rand_rank', 'rand_dedup': 'cur_rand_rank_dedup'}
EVAL_VARIANTS = {'raw': 'tile_id >= 0', 'dedup': 'cur_dedup', 'dedup_noleak': 'cur_dedup and not cur_eval_leak'}

SOURCE_KEYS = {'type', 'root', 'variant', 'budget', 'query', 'modality', 'datasets', 'exclude_datasets', 'domains',
               'vehicle_class', 'curation_repo', 'fingerprint', 'min_in_window', 'valid_region', 'tile_cache'}
VAL_KEYS = {'split', 'eval_variant', 'query', 'max_samples', 'seed', 'fingerprint'}
SAMPLE_COLS = ['dataset', 'modality', 'split', 'relative_image_path', 'tile_id', 'x0', 'y0', 'x1', 'y1']
ANN_COLS = ['relative_image_path', 'combined_classname', 'super_class', 'xmin', 'ymin', 'xmax', 'ymax']
VEHICLE = 'vehicle'
IGNORE = 'ignore'
MERGE_ROWS = 4_000_000  # window x object pairs per merge chunk (memory)


def is_curated(s):
    # a train_sources entry (dict) or a parsed spec
    return isinstance(s, CuratedSpec) or (isinstance(s, dict) and s.get('type') == 'curated')


def _as_list(x):
    if x is None:
        return None
    return [x] if isinstance(x, str) else [str(v) for v in x]


class CuratedSpec:
    """One curated selection (a source's train set, or its val set): what to read and how to label it."""

    def __init__(self, root, split, query, modality, datasets=None, exclude_datasets=None, domains=None,
                 vehicle_class=0, max_samples=None, seed=0, fingerprint=None, min_in_window=0.5, valid_region=True,
                 label='', tile_cache=None):
        self.root = str(root)
        self.split = split
        self.query = query
        self.modality = modality
        self.datasets, self.exclude_datasets, self.domains = (_as_list(datasets), _as_list(exclude_datasets) or [],
                                                              _as_list(domains))
        self.vehicle_class = int(vehicle_class)
        self.max_samples = None if max_samples is None else int(max_samples)
        self.seed = int(seed)
        self.fingerprint = None if fingerprint is None else str(fingerprint)
        self.min_in_window = float(min_in_window)
        self.valid_region = bool(valid_region)
        self.label = label  # e.g. 'bal50 train', for messages
        self.tile_cache = None if not tile_cache else str(tile_cache)  # tools/pretile_curated.py output (read only)

    def key(self):  # what the selection depends on (not the fingerprint, which only checks it)
        return (self.root, self.split, self.query, self.modality, tuple(self.datasets or ()),
                tuple(self.exclude_datasets), tuple(self.domains or ()), self.vehicle_class, self.max_samples,
                self.seed, self.min_in_window, self.valid_region)

    def __repr__(self):
        return f'CuratedSpec({self.label or self.query}, {self.modality}, {self.root})'


def _query_for(variant, budget, curation_repo):
    if curation_repo:  # the curation repo's own definitions
        repo = str(Path(curation_repo).resolve())
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from curation.subsets import query_for
        return query_for(variant, budget=budget)
    if variant in BUDGETED:
        assert budget is not None, f'curated variant {variant!r} needs budget: N'
        col = BUDGETED[variant]
        return f'{col} >= 0 and {col} < {int(budget)}'
    assert variant in VARIANTS, (f'unknown curated variant {variant!r}; known: {sorted(VARIANTS) + sorted(BUDGETED)} '
                                 f'(or give query:, or curation_repo: for the repo\'s current list)')
    assert budget is None, f'budget: only applies to the variants {sorted(BUDGETED)}'
    return VARIANTS[variant]


def parse_source(s, name='curated', with_test=False):
    """(train spec, val spec or None) of a `type: curated` train_sources entry; with_test: also its test spec (the
    final test after training, test.py --task test), (train, val, test)."""
    extra = {'name', 'weight', 'target', 'val', 'test', 'resize', 'fg_crop_prob', 'mosaic_max_cells',
             'repeat_factor_threshold', 'px_inversion_prob', 'inversion_border', 'to_gray', 'jpeg_prob',
             'jpeg_quality', 'jpeg_stage', 'cache_images', 'simulated', 'share', 'share_final', *SENSOR_KEYS}
    unknown = set(s) - SOURCE_KEYS - extra
    assert not unknown, f'curated source "{name}": unknown keys {sorted(unknown)} (curated sources take ' \
                        f'{sorted(SOURCE_KEYS)} and {sorted(extra)})'
    for k in ('path', 'label_folder', 'cache_path', 'val_cache_path'):
        assert k not in s, f'curated source "{name}": {k} does not apply (use root:)'
    assert s.get('root'), f'curated source "{name}" needs root: (the curated_dataset folder)'
    modality = str(s.get('modality') or '').strip().lower()  # RGB, ' rgb' and rgb are the same
    assert modality in ('rgb', 'ir'), f'curated source "{name}" needs modality: rgb or ir, got {s.get("modality")!r}'
    assert ('variant' in s) != ('query' in s), f'curated source "{name}" needs variant: (or query:), not both'
    query = s['query'] if 'query' in s else _query_for(s['variant'], s.get('budget'), s.get('curation_repo'))
    common = dict(root=s['root'], modality=modality, datasets=s.get('datasets'),
                  exclude_datasets=s.get('exclude_datasets'), domains=s.get('domains'),
                  vehicle_class=s.get('vehicle_class', 0), min_in_window=s.get('min_in_window', 0.5),
                  valid_region=s.get('valid_region', True), tile_cache=s.get('tile_cache'))
    train = CuratedSpec(split='train', query=query, fingerprint=s.get('fingerprint'),
                        label=f"{s.get('variant', 'query')} train", **common)
    val = _eval_spec(s.get('val'), common, name, 'val')
    if with_test:
        return train, val, _eval_spec(s.get('test'), common, name, 'test')
    return train, val


def _eval_spec(v, common, name, key):
    """val: / test: of a curated source: true (defaults) or {split, eval_variant | query, max_samples, seed,
    fingerprint}; split defaults to the key's own split. None if absent."""
    if not v:
        return None
    v = {} if v is True else v
    assert isinstance(v, dict), f'curated source "{name}": {key} must be true or {{split, eval_variant, max_samples}}'
    unknown = set(v) - VAL_KEYS
    assert not unknown, f'curated source "{name}": unknown {key} keys {sorted(unknown)}, expected {sorted(VAL_KEYS)}'
    split = v.get('split', key)
    assert split in ('val', 'test'), f'curated source "{name}": {key} split must be val or test, got {split!r}'
    ev = v.get('eval_variant', 'dedup_noleak')
    if 'query' in v:
        vq = v['query']
    else:
        assert ev in EVAL_VARIANTS, f'curated source "{name}": eval_variant must be one of {sorted(EVAL_VARIANTS)}'
        vq = EVAL_VARIANTS[ev]
    return CuratedSpec(split=split, query=vq, max_samples=v.get('max_samples'), seed=v.get('seed', 0),
                       fingerprint=v.get('fingerprint'), label=f"{ev if 'query' not in v else 'query'} {split}",
                       **common)


# ----------------------------------------------------------------------------------------------------------------------
# Selection
# ----------------------------------------------------------------------------------------------------------------------
def _pd():
    try:
        import pandas as pd
        import pyarrow  # noqa: F401 (parquet engine)
    except ImportError as e:
        raise ImportError(f'curated sources need pandas and pyarrow (pip install pandas pyarrow): {e}') from None
    return pd


def _columns(path):
    import pyarrow.parquet as pq
    return set(pq.read_schema(path).names)


def _query_columns(query, available):
    names = set(re.findall(r'\b[A-Za-z_]\w*\b', query)) - set(keyword.kwlist) - {'True', 'False'}
    missing = sorted(n for n in names if n not in available and not n.isupper())
    return sorted(names & available), missing


def _dataset_names(spec):
    root = Path(spec.root)
    mf = root / 'manifest.json'
    manifest = json.loads(mf.read_text())['datasets'] if mf.is_file() else None
    if manifest is None:
        assert spec.domains is None, f'{root}: domains: needs manifest.json'
        known = None
    else:
        known = sorted(manifest)
        unknown = sorted((set(spec.datasets or []) | set(spec.exclude_datasets)) - set(known))
        assert not unknown, f'{root}: unknown datasets {unknown}; known: {known}'
    if spec.datasets is None and spec.exclude_datasets == [] and spec.domains is None:
        return None  # all
    names = spec.datasets or known
    assert names is not None, f'{root}: exclude_datasets: without datasets: needs manifest.json'
    names = [d for d in names if d not in spec.exclude_datasets]
    if spec.domains is not None:
        all_dom = {m['domain'] for m in manifest.values()}
        bad = sorted(set(spec.domains) - all_dom)
        assert not bad, f'{root}: unknown domains {bad}; known: {sorted(all_dom)}'
        names = [d for d in names if manifest[d]['domain'] in spec.domains]
    assert names, f'{root}: no datasets left after datasets / exclude_datasets / domains'
    return names


def _windows(spec, pd):
    """Selected samples: DataFrame dataset, split, relative_image_path, tile_id, x0, y0, x1, y1 (window in image px,
    shrunk to the image's valid_region, as the curation repo's loader does)."""
    root = Path(spec.root)
    index = root / '_index' / 'samples.parquet'
    assert index.is_file(), f'{index} not found: root: must be a curated_dataset folder (with _index/samples.parquet)'
    cols = _columns(index)
    missing = [c for c in SAMPLE_COLS if c not in cols]
    assert not missing, f'{index}: missing columns {missing} (curation repo version?)'
    used, missing = _query_columns(spec.query, cols)
    assert not missing, (f'{index}: the query {spec.query!r} uses columns that are not there: {missing} '
                         f'(curation not applied yet, or a newer curation repo: set curation_repo: or query:)')
    names = _dataset_names(spec)
    filters = [('split', '==', spec.split), ('modality', '==', spec.modality)]
    if names is not None:
        filters.append(('dataset', 'in', names))
    df = pd.read_parquet(index, columns=list(dict.fromkeys(SAMPLE_COLS + used)), filters=filters)
    if len(df):
        df = df[pd.Series(df.eval(spec.query), index=df.index).fillna(False).to_numpy(bool)]  # (nullable flags)
    df = df[SAMPLE_COLS].copy()
    if spec.valid_region and len(df):
        images = root / '_index' / 'images.parquet'
        if images.is_file() and 'valid_region' in _columns(images):
            f = [('dataset', 'in', sorted(df['dataset'].unique()))]
            im = pd.read_parquet(images, columns=['dataset', 'relative_image_path', 'valid_region'], filters=f)
            im = im[im['valid_region'].notna()]
            if len(im):
                vr = np.stack([np.asarray(v, dtype=float) for v in im['valid_region']])
                im = pd.DataFrame({'dataset': im['dataset'].to_numpy(), 'relative_image_path':
                                   im['relative_image_path'].to_numpy(), 'v0': vr[:, 0], 'v1': vr[:, 1],
                                   'v2': vr[:, 2], 'v3': vr[:, 3]}).drop_duplicates(['dataset', 'relative_image_path'])
                df = df.merge(im, on=['dataset', 'relative_image_path'], how='left')
                has = df['v0'].notna().to_numpy()
                for c, v, fn in (('x0', 'v0', np.maximum), ('y0', 'v1', np.maximum), ('x1', 'v2', np.minimum),
                                 ('y1', 'v3', np.minimum)):
                    df.loc[has, c] = fn(df.loc[has, c].to_numpy(float), np.round(df.loc[has, v].to_numpy(float)))
                df = df[SAMPLE_COLS]
    for c in ('x0', 'y0', 'x1', 'y1', 'tile_id'):
        df[c] = df[c].astype(np.int64)
    df = df[(df['x1'] - df['x0'] > 9) & (df['y1'] - df['y0'] > 9)]  # as LoadImagesAndLabels: >= 10 px
    return df.sort_values(['dataset', 'relative_image_path', 'tile_id']).reset_index(drop=True)


def _objects(spec, win, pd):
    """Per window (row of win): vehicle boxes clipped to the window (x0, y0, x1, y1 in window px), and whether an
    ignore region overlaps it. Returns (list of (n, 4) arrays, bool array)."""
    root = Path(spec.root)
    boxes = [np.zeros((0, 4), dtype=np.float32)] * len(win)
    ignored = np.zeros(len(win), dtype=bool)
    win = win.assign(sid=np.arange(len(win)))
    for (ds, split), g in win.groupby(['dataset', 'split'], sort=True):
        f = root / ds / f'annotation_{split}.parquet'
        assert f.is_file(), f'{f} not found'
        missing = [c for c in ANN_COLS if c not in _columns(f)]
        assert not missing, f'{f}: missing columns {missing}'
        a = pd.read_parquet(f, columns=ANN_COLS)
        a = a[a['relative_image_path'].isin(set(g['relative_image_path']))]
        ign = (a['combined_classname'] == IGNORE) | (a['super_class'] == IGNORE)
        a = a[ign | (a['super_class'] == VEHICLE)].assign(ign=ign)
        if not len(a):
            continue
        # chunk by image so the window x object merge stays small
        per_img = a.groupby('relative_image_path').size() * g.groupby('relative_image_path').size()
        per_img = per_img.dropna()
        chunk, acc, chunks = [], 0, []
        for rel, k in per_img.items():
            chunk.append(rel)
            acc += k
            if acc >= MERGE_ROWS:
                chunks.append(chunk)
                chunk, acc = [], 0
        if chunk:
            chunks.append(chunk)
        for rels in chunks:
            m = a[a['relative_image_path'].isin(rels)].merge(
                g.loc[g['relative_image_path'].isin(rels), ['sid', 'relative_image_path', 'x0', 'y0', 'x1', 'y1']],
                on='relative_image_path')
            b = m[['xmin', 'ymin', 'xmax', 'ymax']].to_numpy(np.float64)
            w = m[['x0', 'y0', 'x1', 'y1']].to_numpy(np.float64)
            iw = (np.minimum(b[:, 2], w[:, 2]) - np.maximum(b[:, 0], w[:, 0])).clip(0)
            ih = (np.minimum(b[:, 3], w[:, 3]) - np.maximum(b[:, 1], w[:, 1])).clip(0)
            sid, is_ign = m['sid'].to_numpy(), m['ign'].to_numpy(bool)
            ignored[np.unique(sid[is_ign & (iw * ih > 0)])] = True
            area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            cx, cy = (b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2
            centre = (cx >= w[:, 0]) & (cx < w[:, 2]) & (cy >= w[:, 1]) & (cy < w[:, 3])
            inside = np.where(area > 0, iw * ih >= spec.min_in_window * area, centre)
            clip = np.stack([b[:, 0].clip(w[:, 0], w[:, 2]), b[:, 1].clip(w[:, 1], w[:, 3]),
                             b[:, 2].clip(w[:, 0], w[:, 2]), b[:, 3].clip(w[:, 1], w[:, 3])], 1) - w[:, [0, 1, 0, 1]]
            keep = ~is_ign & inside & (clip[:, 2] > clip[:, 0]) & (clip[:, 3] > clip[:, 1])
            sid, clip = sid[keep], clip[keep].astype(np.float32)
            order = np.argsort(sid, kind='stable')
            sid, clip = sid[order], clip[order]
            starts = np.flatnonzero(np.r_[True, sid[1:] != sid[:-1]]) if len(sid) else np.zeros(0, dtype=int)
            ends = np.r_[starts[1:], len(sid)]
            for s0, s1 in zip(starts, ends):
                boxes[sid[s0]] = clip[s0:s1]
    return boxes, ignored


def _fingerprint(ids):
    h = hashlib.sha1('\n'.join(ids).encode()).hexdigest()[:12]
    return f'{len(ids)}:{h}'


_SELECTIONS = {}


class CuratedSelection:
    """The items of a CuratedSpec: ids ('<dataset>/<relative_image_path>#<tile_id>'), image files, windows, labels
    (n x 5 normalised class, x, y, w, h), shapes (window w, h) and the fingerprint."""

    def __init__(self, spec):
        pd = _pd()
        win = _windows(spec, pd)
        boxes, ignored = _objects(spec, win, pd)
        n_sel, n_ign = len(win), int(ignored.sum())
        keep = ~ignored
        win = win[keep].reset_index(drop=True)
        boxes = [b for b, k in zip(boxes, keep) if k]
        ids = [f'{d}/{p}#{t}' for d, p, t in zip(win['dataset'], win['relative_image_path'], win['tile_id'])]
        if spec.max_samples is not None and len(ids) > spec.max_samples:  # fixed, seeded subset
            from utils.mixed_data import stable_hash
            pick = sorted(sorted(range(len(ids)), key=lambda i: stable_hash(spec.seed, 'curated', ids[i]))
                          [:spec.max_samples])
            win, boxes, ids = win.iloc[pick].reset_index(drop=True), [boxes[i] for i in pick], [ids[i] for i in pick]
        self.spec = spec
        self.ids = ids
        self.files = [str(Path(spec.root) / d / p) for d, p in zip(win['dataset'], win['relative_image_path'])]
        self.windows = win[['x0', 'y0', 'x1', 'y1']].to_numpy(np.int64)
        wh = (self.windows[:, 2:] - self.windows[:, :2]).astype(np.float64)
        self.shapes = wh
        self.labels = []
        for b, (w, h) in zip(boxes, wh):
            lb = np.zeros((len(b), 5), dtype=np.float32)
            if len(b):
                lb[:, 0] = spec.vehicle_class
                lb[:, 1] = (b[:, 0] + b[:, 2]) / 2 / w
                lb[:, 2] = (b[:, 1] + b[:, 3]) / 2 / h
                lb[:, 3] = (b[:, 2] - b[:, 0]) / w
                lb[:, 4] = (b[:, 3] - b[:, 1]) / h
                lb[:, 1:] = lb[:, 1:].clip(0, 1)
                lb = np.unique(lb, axis=0)  # duplicate boxes in the source annotations
            self.labels.append(lb)
        self.datasets = win['dataset'].to_numpy()
        self.fingerprint = _fingerprint(ids)
        self.n_selected, self.n_ignored = n_sel, n_ign
        assert self.ids, f'curated {spec.label}: no samples selected ({spec})'

    def summary(self):
        n_obj = sum(len(x) for x in self.labels)
        bg = sum(len(x) == 0 for x in self.labels)
        per = {}
        for d in self.datasets:
            per[d] = per.get(d, 0) + 1
        s = (f'{len(self.ids)} samples ({self.spec.label}, {self.spec.modality}; {self.n_ignored} of the '
             f'{self.n_selected} selected skipped: they overlap ignore regions'
             + (f'; capped to max_samples {self.spec.max_samples}' if self.spec.max_samples is not None else '') +
             f'), {n_obj} vehicles (class {self.spec.vehicle_class}), {bg} background samples, '
             f'{len(per)} datasets, fingerprint {self.fingerprint}')
        return s


def select(spec):
    """CuratedSelection of a spec, computed once per process."""
    k = spec.key()
    if k not in _SELECTIONS:
        _SELECTIONS[k] = CuratedSelection(spec)
    sel = _SELECTIONS[k]
    if spec.fingerprint is not None and spec.fingerprint != sel.fingerprint:
        raise ValueError(
            f'curated {spec.label} ({spec.root}): the selection is not the one the weights were proposed for: '
            f'fingerprint {sel.fingerprint}, the data yaml expects {spec.fingerprint}. The curation (or the variant / '
            f'datasets / modality settings) changed: re-run tools/propose_weights.py, or remove fingerprint: to train '
            f'on the new selection.')
    return sel


class CuratedFiles(list):
    """Item ids of a selection, with their window sizes (shapes, w h) and classes, for code that lists a source's
    frames without building the dataset (propose_weights, the dry run)."""

    def __init__(self, sel):
        super().__init__(sel.ids)
        self.shapes = sel.shapes
        self.classes = [lb[:, 0].astype(int) for lb in sel.labels]


def read_window(file, window):
    """BGR crop (x0, y0, x1, y1) of an image file, in the curation repo's convention: the stored pixel grid (no EXIF
    rotation), gray / 16 bit / RGBA converted to 3-channel 8 bit."""
    Image.MAX_IMAGE_PIXELS = None  # large satellite / aerial images are tiled here, not decompression bombs
    with Image.open(file) as im:
        return window_of(prepare_image(im), window)


def prepare_image(im):
    """An opened PIL image in a mode window_of() crops directly (RGB, L or 16 / 32 bit integer): converted once."""
    if im.mode in ('RGB', 'L') or im.mode.startswith('I;16') or im.mode == 'I':
        return im
    return im.convert('RGB')


def window_of(im, window):
    """read_window()'s crop of an image from prepare_image() (decoded once for all its windows)."""
    x0, y0, x1, y1 = (int(v) for v in window)
    if im.mode.startswith('I;16') or im.mode == 'I':  # 16 bit: stretched per window (0.5 / 99.5 percentiles)
        a = np.asarray(im, dtype=np.float32)[y0:y1, x0:x1]
        lo, hi = np.percentile(a, (0.5, 99.5)) if a.size else (0, 1)
        a = ((a - lo) / max(hi - lo, 1e-6) * 255).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(a, cv2.COLOR_GRAY2BGR)
    crop = np.asarray(im.crop((x0, y0, x1, y1)))
    if crop.ndim == 2:
        return cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(crop[:, :, ::-1])


# tile formats (tools/pretile_curated.py --format), per MP of aerial / UAV content on one core:
#   .jpg  JPEG quality 100, 4:4:4: ~9 ms to decode, ~0.8 MB, pixels within a few levels of read_window() (typically 1)
#   .webp lossless WebP: ~19 ms to decode, ~0.85 MB, the exact pixels of read_window()
TILE_EXTS = ('.jpg', '.webp')  # looked up in this order
TILE_EXT = TILE_EXTS[0]
TILE_MANIFEST = '_pretile.json'


def tile_path(cache, item_id, window, ext=TILE_EXT):
    """Where tools/pretile_curated.py stores an item's window: <cache>/<dataset>/<relative path>.<x0>_<y0>_<x1>_<y1><ext>
    (the window in the name: a changed window, e.g. another valid_region setting, is a miss, never a wrong tile)."""
    dataset, rest = item_id.split('/', 1)
    rel = rest.rsplit('#', 1)[0]
    x0, y0, x1, y1 = (int(v) for v in window)
    return Path(cache) / dataset / f'{rel}.{x0}_{y0}_{x1}_{y1}{ext}'



class CuratedImagesAndLabels(LoadImagesAndLabels):
    """LoadImagesAndLabels over a curated selection: every option (resize mode, mosaic, crops, rect validation,
    caching images in RAM) works as for image folders. img_files are the item ids; no label cache is written."""

    def __init__(self, spec, *args, **kwargs):
        kwargs.pop('label_folder_name', None)
        kwargs.pop('cache_path', None)
        assert kwargs.get('cache_images') != 'disk', "curated sources: cache_images 'disk' is not supported"
        super().__init__(spec, *args, **kwargs)

    def read_labels(self, path, prefix='', cache_path=None, label_folder_name=DEFAULT_LABEL_FOLDER):
        sel = select(path)
        self.selection = sel
        self.img_files = list(sel.ids)
        self.label_files = list(sel.ids)  # no label files
        self.labels = [x.copy() for x in sel.labels]
        self.shapes = sel.shapes.copy()
        self.segments = [[] for _ in sel.ids]
        self.cache_file = f'(curated, no label cache) {sel.spec.root}'
        self._window = {i: (f, w) for i, f, w in zip(sel.ids, sel.files, sel.windows)}  # survives rect sorting
        logger.info(f'{prefix}curated: {sel.summary()}')
        self._tile = {}  # item id: pre-tiled file (tools/pretile_curated.py), read instead of the original image
        if path.tile_cache:
            cache = Path(path.tile_cache)
            assert cache.is_dir(), f'{prefix}curated tile_cache: {cache} is not a folder (tools/pretile_curated.py --out)'
            man = cache / TILE_MANIFEST
            roots = json.loads(man.read_text()).get('roots', []) if man.is_file() else []
            if roots and str(Path(sel.spec.root).resolve()) not in roots:
                logger.warning(f'{prefix}curated tile_cache {cache} was made from {roots}, not {sel.spec.root}: '
                               f'tiles are matched by dataset, path and window, so check it is the same data')
            for i, w in zip(sel.ids, sel.windows):
                for ext in TILE_EXTS:
                    t = tile_path(cache, i, w, ext)
                    if t.is_file():
                        self._tile[i] = str(t)
                        break
            logger.info(f'{prefix}curated tile_cache: {len(self._tile)} of {len(sel.ids)} items pre-tiled in {cache} '
                        f'(the rest are read from the original images)')

    def sensor_keys(self):  # sensor-profile calibrations are per dataset (and modality): <dataset>.<modality>.json
        return [i.split('/', 1)[0] for i in self.img_files]

    def read_image(self, index):
        item = self.img_files[index]
        tile = self._tile.get(item)
        if tile is not None:
            img = cv2.imread(tile, cv2.IMREAD_COLOR)
            if img is not None:
                return img
            logger.warning(f'curated tile_cache: {tile} could not be read, using the original image')
            self._tile.pop(item, None)
        file, window = self._window[item]
        try:
            return read_window(file, window)
        except OSError as e:
            raise FileNotFoundError(f'curated image {file} could not be read: {e}') from None

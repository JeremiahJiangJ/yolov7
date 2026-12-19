"""Sensor-profile augmentation, training side: config parsing and binding of utils/sensor_aug.py (vendored unchanged
from the annotation software) to a training dataset.

A source with `sensor_profile:` gets, on a fraction `profile_prob` of its training samples, the sensor's measured look
(blur, noise, JPEG; optionally tone and stripes) on the FINAL training image (after mosaic, random scaling, mixup,
HSV and paste-in; before flips). Only the difference between the sensor and the source is added: per source dataset
(and modality) a calibration file from tools/calibrate_curated.py gives the source's own blur and noise after the
pipeline's rescale by s. A mosaic cell gets its own dataset's calibration (region mask); grey padding is untouched.
README section 13.
"""
import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from utils import sensor_aug

logger = logging.getLogger(__name__)

STEPS = ('blur', 'noise', 'jpeg', 'tone', 'stripes')
DEFAULT_STEPS = ('blur', 'noise', 'jpeg')
DEFAULT_PROB = 0.8
DEFAULT_JITTER = (0.75, 1.25)
SENSOR_KEYS = ('sensor_profile', 'profile_prob', 'profile_source_params', 'profile_steps', 'profile_jitter')
PAD_ID = 255  # region-mask id of grey padding (and of items without a calibration)
MAX_IDS = 255  # ids 0..254 per source


def params_name(dataset, modality):
    """Calibration file name of one curated dataset and modality (tools/calibrate_curated.py writes these)."""
    return f'{dataset}.{modality}.json'


def _load_json(path, what):
    p = Path(path)
    assert p.is_file(), f'{what}: file not found: {p}'
    try:
        return json.loads(p.read_text())
    except ValueError as e:
        raise AssertionError(f'{what}: {p} is not valid JSON: {e}') from None


@dataclass
class ProfileEntry:
    path: str
    profile: dict  # the sensor's training profile (format sensor_aug/3; /1 and /2 still work)
    weight: float
    source_params: object  # calibration dir (curated: <dataset>.<modality>.json) or file (plain source); None: none
    # (calibrations are sensor-independent: one folder serves every profile)

    @property
    def name(self):
        return str(self.profile.get('sensor') or Path(self.path).stem)


@dataclass
class SensorSpec:
    """Parsed sensor_profile keys of one source (picklable: dataloader workers get a copy)."""
    entries: list  # [ProfileEntry]
    prob: float = DEFAULT_PROB
    steps: tuple = DEFAULT_STEPS
    jitter: tuple = DEFAULT_JITTER
    modality: object = None  # curated sources: rgb / ir (profiles must match)
    source: str = ''  # source name, for messages and plain-source calibration files (<source>.json in a dir)

    def bind(self, dataset_keys, prefix=''):
        """A SensorAug for a dataset whose items belong to the given calibration keys (curated: the dataset name of
        each item; plain sources: None for every item)."""
        return SensorAug(self, dataset_keys, prefix)


def parse_sensor(s, name, defaults=None, modality=None):
    """SensorSpec from a source's keys (s: the source dict; defaults: the data yaml's top level, for profile_prob /
    profile_source_params / profile_steps / profile_jitter), or None without sensor_profile. Validates everything a
    run would otherwise only find out on its first sample."""
    defaults = defaults or {}
    raw = s.get('sensor_profile')
    if not raw:
        for k in SENSOR_KEYS[1:]:
            assert k not in s, f'"{name}": {k} needs sensor_profile'
        return None
    what = f'"{name}": sensor_profile'
    get = lambda k, d=None: s.get(k, defaults.get(k, d))
    prob = float(get('profile_prob', DEFAULT_PROB))
    assert 0 <= prob <= 1, f'"{name}": profile_prob must be in [0, 1], got {prob}'
    steps = get('profile_steps', DEFAULT_STEPS)
    steps = tuple([steps] if isinstance(steps, str) else steps)
    bad = set(steps) - set(STEPS)
    assert steps and not bad, f'"{name}": profile_steps must be a list of {list(STEPS)}, got {list(steps)}'
    jitter = get('profile_jitter', DEFAULT_JITTER)
    jitter = (float(jitter), float(jitter)) if isinstance(jitter, (int, float)) else tuple(float(x) for x in jitter)
    assert len(jitter) == 2 and 0 < jitter[0] <= jitter[1], \
        f'"{name}": profile_jitter must be [low, high] with 0 < low <= high, got {list(jitter)}'
    default_params = get('profile_source_params')
    items = raw if isinstance(raw, list) else [raw]
    entries = []
    for it in items:
        if isinstance(it, str):
            it = {'profile': it}
        assert isinstance(it, dict) and it.get('profile'), \
            f'{what}: entries are a profile JSON path or {{profile, weight, source_params}}, got {it!r}'
        unknown = set(it) - {'profile', 'weight', 'source_params'}
        assert not unknown, f'{what}: unknown keys {sorted(unknown)} (expected profile, weight, source_params)'
        prof = _load_json(it['profile'], what)
        assert prof.get('noise_var') is not None or any(prof.get(k) for k in ('edge_width', 'edge_width_x',
                                                                               'edge_width_y', 'jpeg')), \
            f'{what}: {it["profile"]} has none of noise_var, edge_width(_x/_y), jpeg: not a sensor training profile'
        pm = str(prof.get('modality') or '').strip().lower() or None  # case and spaces do not matter
        modality = str(modality).strip().lower() if modality else modality
        if modality and pm:
            assert pm == modality, (f'{what}: {it["profile"]} is a {pm} profile, the source is {modality} '
                                    f'(a profile only applies to frames of its own modality)')
        sp = it.get('source_params', default_params)
        if sp is not None:
            assert Path(sp).exists(), f'"{name}": profile_source_params not found: {sp}'
            if modality is not None:
                assert Path(sp).is_dir(), (f'"{name}": a curated source needs profile_source_params to be the folder '
                                           f'of <dataset>.<modality>.json calibrations, got the file {sp}')
        w = float(it.get('weight', 1))
        assert w >= 0, f'{what}: weight must be >= 0, got {w}'
        entries.append(ProfileEntry(str(it['profile']), prof, w, None if sp is None else str(sp)))
    assert sum(e.weight for e in entries) > 0, f'{what}: weights sum to 0'
    if all(e.source_params is None for e in entries):
        raise AssertionError(f'"{name}": sensor_profile needs profile_source_params (the calibration of this source '
                             f'from tools/calibrate_curated.py): without it there is nothing to subtract from the '
                             f'sensor, and blur / noise would be added on top of what the source already has')
    return SensorSpec(entries, prob, steps, jitter, modality, name)


class SensorAug:
    """A SensorSpec bound to one dataset: per item its region-mask id (ids index the source's calibration keys;
    PAD_ID: no calibration, left as it is) and per profile entry {id: source params}."""

    def __init__(self, spec, dataset_keys, prefix=''):
        self.spec = spec
        keys = sorted({k for k in dataset_keys if k is not None})
        plain = all(k is None for k in dataset_keys)
        if plain:
            keys = [None]
        assert len(keys) < MAX_IDS, f'{spec.source}: more than {MAX_IDS - 1} datasets in one source'
        index = {k: i for i, k in enumerate(keys)}
        self.keys = keys
        self.params = []  # per entry: {id: params}
        missing, old_fits = {}, set()
        for e in spec.entries:
            got = {}
            for i, k in enumerate(keys):
                p = self._params_file(e.source_params, k)
                if p is not None and p.is_file():
                    params = json.loads(p.read_text())
                    assert params.get('format', '').startswith('sensor_aug_source/'), \
                        f'{spec.source}: {p} is not a source calibration (format sensor_aug_source/N)'
                    # a calibration made by an older sensor_aug (format 1: no version; format 2: version 1) still
                    # works, with the old measurements (edges in quadrature, no detail curves): warned once below
                    if int(params.get('version') or 0) < sensor_aug.VERSION:
                        old_fits.add(str(p.parent))
                    got[i] = params
                else:
                    missing.setdefault(e.name, []).append('(this source)' if k is None else str(k))
            self.params.append(got)
        ids = np.full(len(dataset_keys), PAD_ID, np.uint8)
        has = set().union(*[set(p) for p in self.params])
        for j, k in enumerate(dataset_keys):
            i = index[None if plain else k]
            if i in has:
                ids[j] = i
        self.ids = ids
        self.weights = np.array([e.weight for e in spec.entries], np.float64)
        self.weights /= self.weights.sum()
        covered = float((ids != PAD_ID).mean()) if len(ids) else 0.0
        names = ', '.join(f'{e.name} (w {e.weight:g})' for e in spec.entries)
        logger.info(f'{prefix}sensor_profile {names}: prob {spec.prob:g}, steps {list(spec.steps)}, jitter '
                    f'{list(spec.jitter)}; {covered:.1%} of the items have a calibration')
        for e in spec.entries:  # how much noise a clean source can get, next to the sensor's own reading
            t = np.array([v for v in (e.profile.get('noise_var') or []) if v is not None], np.float64)
            g = e.profile.get('noise_gain')
            if len(t) and g and len(g) == len(e.profile['noise_var']) and 'noise' in spec.steps:
                tg = np.array(sensor_aug.fill_levels(e.profile['noise_var']), np.float64)  # gaps as apply() fills them
                add = float(np.sqrt(max(0.0, (tg * np.array(g, np.float64)).max()) * spec.jitter[1]))
                own = float(np.sqrt(np.median(t)))
                msg = (f'{prefix}sensor_profile {e.name}: up to noise sigma {add:.2f} added to a clean source '
                       f'(before JPEG; the sensor reads {own:.2f} after its codec, noise_gain up to {max(g):.1f})')
                if add > 3 * max(own, 0.3):
                    logger.warning(msg + ': a large correction, check samples with tools/inspect_sample.py')
                else:
                    logger.info(msg)
        no_gain = [e.name for e in spec.entries if not e.profile.get('noise_gain')]
        if no_gain:
            logger.warning(f'{prefix}sensor_profile {", ".join(no_gain)}: no noise_gain in the profile (made before '
                           f'format sensor_aug/2), so a format-1 calibration\'s gain or 1 is used and the added noise '
                           f'comes out weaker than the sensor\'s after JPEG. Download this sensor\'s profile again from '
                           f'the annotation software ("Download for training" adds noise_gain)')
        if old_fits:
            logger.warning(f'{prefix}sensor_profile: calibrations made with an older sensor_aug in '
                           f'{", ".join(sorted(old_fits))}: they still load, but measure the source with the old '
                           f'method (blur from edge widths only, which under-blurs by ~20%). Recalibrate: '
                           f'tools/calibrate_curated.py --out <new folder> (or --overwrite)')
        no_detail = [e.name for e in spec.entries if not e.profile.get('detail')]
        if no_detail and 'blur' in spec.steps:
            logger.warning(f'{prefix}sensor_profile {", ".join(no_detail)}: no detail curve in the profile (made '
                           f'before format sensor_aug/3), so the blur comes from edge widths only. Download this '
                           f'sensor\'s profile again from the annotation software')
        if 'blur' in spec.steps:  # the two blur estimates, at s = 1, where they disagree beyond scene content
            for e, got in zip(spec.entries, self.params):
                bad = []
                for i, params in got.items():
                    bp = sensor_aug.blur_plan(e.profile, params, 1.0)
                    if bp['disagree']:
                        bad.append(f'{"(this source)" if keys[i] is None else keys[i]} (detail {bp["detail"]:.2f}, '
                                   f'edges {bp["edges"][0]:.2f}/{bp["edges"][1]:.2f})')
                if bad:
                    logger.info(f'{prefix}sensor_profile {e.name}: blur sigma at s=1 from the detail curve vs edge '
                                f'widths differ beyond what scene content explains for {len(bad)} dataset(s); the '
                                f'detail curve is used (edges under-read added blur): {", ".join(bad[:10])}'
                                f'{" ..." if len(bad) > 10 else ""}')
        for n, ks in missing.items():  # once, at start-up
            logger.warning(f'{prefix}sensor_profile {n}: no calibration for {len(ks)} dataset(s), their frames get no '
                           f'profile: {", ".join(ks[:30])}{" ..." if len(ks) > 30 else ""}')

    def _params_file(self, sp, key):
        if sp is None:
            return None
        sp = Path(sp)
        if key is None:  # plain source: a file, or <source>.json in a folder
            return sp / f'{self.spec.source}.json' if sp.is_dir() else sp
        return sp / params_name(key, self.spec.modality)

    @property
    def active(self):
        return bool((self.ids != PAD_ID).any())

    def apply(self, img, mask=None, s=1.0):
        """The sensor's look on a final training image (uint8 BGR); mask: per-pixel id (PAD_ID: padding), None: the
        whole image is the first calibrated id. s: the total scale from the source's pixels to the sample's (load
        resize x random_perspective zoom). Draws from Python's random (seeded like the other augmentations)."""
        rng = np.random.default_rng(random.getrandbits(64))
        k = int(rng.choice(len(self.weights), p=self.weights)) if len(self.weights) > 1 else 0
        params = self.params[k]
        if not params:
            return img
        return sensor_aug.apply(img, self.spec.entries[k].profile, params, float(s), rng, region_mask=mask,
                                steps=self.spec.steps, jitter=self.spec.jitter, pad_id=PAD_ID)


@dataclass
class Meta:
    """What the training pipeline records for the sensor augmentation while it builds a sample: the region mask (one
    id per canvas pixel, warped with the image), the random_perspective zoom and the load scales of the pasted
    images (pixel count, scale)."""
    mask: object = None
    s: float = 1.0
    loads: list = field(default_factory=list)

    def canvas(self, shape):
        self.mask = np.full(shape[:2], PAD_ID, np.uint8)
        return self.mask

    def mark(self, ids, index, x1, y1, x2, y2, scale):
        if x2 > x1 and y2 > y1:
            self.mask[y1:y2, x1:x2] = ids[index]
            self.loads.append(((x2 - x1) * (y2 - y1), float(scale)))

    def load_scale(self):
        # pixel-weighted mean of the pasted images' load scales (all equal unless resize: fit)
        if not self.loads:
            return 1.0
        a = np.array(self.loads, np.float64)
        return float((a[:, 0] * a[:, 1]).sum() / a[:, 0].sum())

    def total_scale(self):
        return self.load_scale() * self.s

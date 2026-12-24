# Shared fixtures: small synthetic datasets (solid background, white square objects, YOLO labels) built once per test
# session. Every source has its own background colour, so each pixel of a training sample shows which source it is from.

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import utils.general  # noqa: E402,F401 (import order: utils.general before utils.metrics)

LABELS = 'labels_upright'  # this fork's default label folder


def make_source(root, name, size, colour, n, objects=2, polygon=False, seed=0, obj_px=(12, 40)):
    """n frames of size (w, h) with `objects` white squares each; labels as boxes, or as 4-corner polygons."""
    rng = np.random.default_rng(seed)
    w, h = size
    img_dir, lab_dir = Path(root) / name / 'images', Path(root) / name / LABELS
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = colour
        lines = []
        for _ in range(objects):
            s = int(rng.integers(*obj_px))
            x, y = int(rng.integers(0, w - s)), int(rng.integers(0, h - s))
            img[y:y + s, x:x + s] = 255
            if polygon:
                pts = np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]]) / [w, h]
                lines.append('0 ' + ' '.join(f'{v:.6f}' for v in pts.ravel()))
            else:
                lines.append(f'0 {(x + s / 2) / w:.6f} {(y + s / 2) / h:.6f} {s / w:.6f} {s / h:.6f}')
        cv2.imwrite(str(img_dir / f'{name}_{i}.png'), img)
        (lab_dir / f'{name}_{i}.txt').write_text('\n'.join(lines) + '\n')
    return str(img_dir)


# name: (frame size, background colour BGR, frames)
SOURCES = {'A': ((1920, 1080), (40, 40, 160), 30), 'B': ((720, 576), (40, 160, 40), 20),
           'C': ((320, 320), (160, 40, 40), 10)}


@pytest.fixture(scope='session')
def sources(tmp_path_factory):
    root = tmp_path_factory.mktemp('sources')
    return {k: make_source(root, k, size, col, n, seed=i) for i, (k, (size, col, n)) in enumerate(SOURCES.items())}


@pytest.fixture
def hyp():
    with open(ROOT / 'data' / 'hyp.scratch.tiny.yaml') as f:
        h = yaml.safe_load(f)
    h.update(hsv_h=0.0, hsv_s=0.0, hsv_v=0.0)  # keep colours exact (source identification, white objects)
    return h


def unlabelled_objects(img_hwc, boxes_xywh_px, thr=200, min_px=8):
    """Fully visible white square objects whose pixels are not >= 90% covered by label boxes.
    Returns (objects checked, objects without a label)."""
    H, W = img_hwc.shape[:2]
    mask = (img_hwc.min(2) >= thr).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(mask)
    covered = np.zeros((H, W), bool)
    for cx, cy, bw, bh in boxes_xywh_px:
        y1, y2 = max(int(cy - bh / 2), 0), int(np.ceil(cy + bh / 2))
        x1, x2 = max(int(cx - bw / 2), 0), int(np.ceil(cx + bw / 2))
        covered[y1:y2, x1:x2] = True
    checked = missing = 0
    for c in range(1, n):
        x, y, w, h, _ = st[c]
        if w < min_px or h < min_px or x == 0 or y == 0 or x + w >= W or y + h >= H or max(w, h) > 1.3 * min(w, h):
            continue  # small, or cut by the sample or a tile edge (the objects are squares; a cut piece with less than
            # 10% of its box left is dropped on purpose, as in stock YOLOv7)
        checked += 1
        missing += covered[cc == c].mean() < 0.9
    return checked, missing


def stray_labels(img_hwc, boxes_xywh_px, thr=120, min_px=8, fill=0.5):
    """The reverse of unlabelled_objects(): label boxes that are not on an object (less than `fill` of the box bright),
    e.g. boxes shifted, scaled or kept after their object was cropped away. Only boxes fully inside the sample and at
    least min_px a side (cut ones are clipped to the edge). thr 120 keeps objects bright under the HSV value
    augmentation (x 0.6) and the background (60, x 1.4) and mosaic padding (114) dark. Returns (checked, stray)."""
    H, W = img_hwc.shape[:2]
    bright = img_hwc.min(2) >= thr
    checked = stray = 0
    for cx, cy, bw, bh in boxes_xywh_px:
        x1, y1, x2, y2 = int(round(cx - bw / 2)), int(round(cy - bh / 2)), int(round(cx + bw / 2)), int(round(cy + bh / 2))
        if bw < min_px or bh < min_px or x1 <= 0 or y1 <= 0 or x2 >= W or y2 >= H:
            continue
        checked += 1
        stray += bright[y1:y2, x1:x2].mean() < fill
    return checked, stray


def sample_boxes(labels, shape):
    """LoadImagesAndLabels labels_out (n, 6: _, cls, x, y, w, h normalised) -> (n, 4) xywh pixels."""
    H, W = shape[:2]
    return np.asarray(labels)[:, 2:6] * [W, H, W, H]


def pytest_configure(config):
    config.addinivalue_line('markers', 'slow: end-to-end train.py / test.py runs (deselect with -m "not slow")')


def make_curated(root):
    """A small curated_dataset/ folder in the data curation repo's layout (manifest.json, _index/samples.parquet,
    _index/images.parquet, <dataset>/annotation_<split>.parquet), with white square vehicles, grey square persons,
    one sample overlapping an ignore region and one image with a valid_region. Returns (root, facts)."""
    import json
    import pandas as pd
    root = Path(root)
    rng = np.random.default_rng(0)
    samples, images, ann = [], [], {}

    def add_image(ds, split, rel, size, modality, objects, windows, flags, valid=None, colour=(60, 60, 60)):
        w, h = size
        img = np.zeros((h, w, 3), np.uint8)
        img[:] = colour
        for cls, (x0, y0, x1, y1) in objects:
            img[int(y0):int(y1), int(x0):int(x1)] = 255 if cls not in ('person', 'ignore') else 128
            sup = {'car': 'vehicle', 'truck': 'vehicle', 'person': 'person', 'ignore': 'ignore'}[cls]
            ann.setdefault((ds, split), []).append(dict(relative_image_path=rel, combined_classname=cls,
                                                        super_class=sup, xmin=x0, ymin=y0, xmax=x1, ymax=y1))
        f = root / ds / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(f), img)
        images.append(dict(dataset=ds, relative_image_path=rel, valid_region=valid))
        for t, win in enumerate(windows):
            samples.append(dict(dataset=ds, modality=modality, split=split, relative_image_path=rel, tile_id=t,
                                x0=win[0], y0=win[1], x1=win[2], y1=win[3], pair_key=None,
                                domain='uav' if ds == 'dsA' else 'satellite', n_objects=len(objects),
                                is_background=not objects, **flags))

    def squares(n, w, h, s=24):
        out = []
        for _ in range(n):
            x, y = int(rng.integers(0, w - s)), int(rng.integers(0, h - s))
            out.append(('car', (x, y, x + s, y + s)))
        return out

    flags_all = dict(cur_dedup=True, cur_bal50=True, cur_eval_leak=False, cur_bal_rank=0)
    for i in range(6):  # dsA rgb train: 6 frames, bal50 keeps the even ones
        f = dict(flags_all, cur_bal50=i % 2 == 0, cur_bal_rank=i)
        add_image('dsA', 'train', f'images/a{i}.png', (640, 480), 'rgb', squares(3, 640, 480), [(0, 0, 640, 480)], f)
    add_image('dsA', 'train', 'images/person.png', (640, 480), 'rgb',  # persons only: a background sample
              [('person', (100, 100, 130, 130))], [(0, 0, 640, 480)], dict(flags_all, cur_bal_rank=6))
    add_image('dsA', 'train', 'images/ign.png', (640, 480), 'rgb',  # overlaps an ignore region: skipped
              [('car', (10, 10, 40, 40)), ('ignore', (300, 300, 400, 400))], [(0, 0, 640, 480)],
              dict(flags_all, cur_bal_rank=7))
    add_image('dsA', 'train', 'images/valid.png', (640, 480), 'rgb',  # valid_region cuts the right 140 px
              [('car', (100, 100, 130, 130)), ('car', (560, 100, 590, 130))], [(0, 0, 640, 480)],
              dict(flags_all, cur_bal_rank=8), valid=[0.0, 0.0, 500.0, 480.0])
    for i in range(3):  # dsA ir train
        add_image('dsA', 'train', f'ir/a{i}.png', (640, 512), 'ir', squares(2, 640, 512), [(0, 0, 640, 512)],
                  dict(flags_all, cur_bal_rank=i))
    # dsB: a 2400 x 1024 satellite image in 3 tiles; a car across tile 0's right edge (60% inside it, whole in tile 1)
    add_image('dsB', 'train', 'big.png', (2400, 1024), 'rgb',
              [('car', (1000, 500, 1040, 540)), ('truck', (1500, 200, 1540, 260))],
              [(0, 0, 1024, 1024), (824, 0, 1848, 1024), (1376, 0, 2400, 1024)], dict(flags_all, cur_bal_rank=9))
    for i in range(5):  # val: dsA, one near-duplicate of train (eval leak)
        add_image('dsA', 'val', f'images/v{i}.png', (640, 480), 'rgb', squares(2, 640, 480), [(0, 0, 640, 480)],
                  dict(flags_all, cur_eval_leak=i == 4))
    for i in range(3):  # test: dsA
        add_image('dsA', 'test', f'images/t{i}.png', (640, 480), 'rgb', squares(2, 640, 480), [(0, 0, 640, 480)],
                  flags_all)
    idx = root / '_index'
    idx.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(samples).to_parquet(idx / 'samples.parquet')
    pd.DataFrame(images).to_parquet(idx / 'images.parquet')
    for (ds, split), rows in ann.items():
        pd.DataFrame(rows).to_parquet(root / ds / f'annotation_{split}.parquet')
    (root / 'manifest.json').write_text(json.dumps({'datasets': {'dsA': {'domain': 'uav', 'obb': False},
                                                                 'dsB': {'domain': 'satellite', 'obb': False}}}))
    return str(root)


@pytest.fixture(scope='session')
def curated(tmp_path_factory):
    pytest.importorskip('pandas')
    pytest.importorskip('pyarrow')
    return make_curated(tmp_path_factory.mktemp('curated') / 'curated_dataset')

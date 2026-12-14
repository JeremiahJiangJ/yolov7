# Data loading speed options (utils/datasets.py): reduced-size JPEG decoding of training frames (FAST_DECODE) and the
# dataloader worker count (--workers, -1 = every CPU this process may use).

from pathlib import Path

import cv2
import numpy as np
import pytest

from conftest import LABELS
import utils.datasets as D
from utils.datasets import LoadImagesAndLabels, load_image, num_workers, usable_cpus


@pytest.fixture(scope='module')
def jpeg_source(tmp_path_factory):
    root = tmp_path_factory.mktemp('jpeg')
    (root / 'images').mkdir()
    (root / LABELS).mkdir()
    rng = np.random.default_rng(0)
    for i, (w, h) in enumerate([(1920, 1080), (1280, 720), (500, 300)]):
        img = cv2.GaussianBlur(rng.integers(0, 255, (h, w, 3), dtype=np.uint8), (9, 9), 3)
        cv2.imwrite(str(root / 'images' / f'f{i}.jpg'), img)
        (root / LABELS / f'f{i}.txt').write_text('0 0.5 0.5 0.2 0.2\n')
    return root / 'images'


def dataset(path, hyp, augment, fast):
    D.FAST_DECODE = fast
    try:
        return LoadImagesAndLabels(str(path), 640, 2, augment=augment, hyp=hyp, label_folder_name=LABELS)
    finally:
        D.FAST_DECODE = True


@pytest.mark.parametrize('augment', [True, False])
def test_fast_decode_gives_the_same_frame_sizes_and_close_pixels(jpeg_source, hyp, augment):
    fast, full = dataset(jpeg_source, hyp, augment, True), dataset(jpeg_source, hyp, augment, False)
    for i in range(len(full)):
        a, hw0a, hwa = load_image(fast, i)
        b, hw0b, hwb = load_image(full, i)
        assert (hw0a, hwa) == (hw0b, hwb) and a.shape == b.shape
        diff = np.abs(a.astype(int) - b.astype(int)).mean()
        if augment and max(hw0a) >= 1280:  # decoded at reduced size: close, not identical
            assert diff < 6, diff
        else:  # validation, or not shrunk 2x: decoded exactly as before
            assert diff == 0


def test_fast_decode_reads_reduced_size(jpeg_source, hyp):
    ds = dataset(jpeg_source, hyp, True, True)
    i = next(i for i, f in enumerate(ds.img_files) if Path(f).name == 'f0.jpg')  # 1920 x 1080 -> 640: 1/2 size decode
    img, hw0 = D._read_reduced(ds, i)
    assert hw0 == (1080, 1920) and img.shape[:2] == (540, 960)
    assert D._read_reduced(dataset(jpeg_source, hyp, False, True), i) is None  # never for validation
    assert D._read_reduced(dataset(jpeg_source, hyp, True, False), i) is None  # --full-decode


def test_num_workers():
    cpus = usable_cpus()
    assert num_workers(8, 128) == min(8, cpus)
    assert num_workers(-1, 128) == max(min(cpus - 1, 128), 1)
    assert num_workers(-1, 1) == 0  # batch size 1: main process
    assert num_workers(64, 4, world_size=1) <= 4

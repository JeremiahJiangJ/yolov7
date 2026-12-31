# Labels through loading and augmentation (utils/datasets.py): every visible object keeps its box with native-resolution
# crops and mosaics, mixed polygon / box label files, and the label cache's checks.

import random

import numpy as np
import pytest

from conftest import LABELS, make_source, sample_boxes, stray_labels, unlabelled_objects
from utils.datasets import LoadImagesAndLabels, delete_label_caches_at_exit


def samples(ds, n, seed=0, index=None):
    random.seed(seed)
    np.random.seed(seed)
    for k in range(n):
        img, labels, *_ = ds[k % len(ds) if index is None else index]
        im = img.numpy().transpose(1, 2, 0)
        yield im, sample_boxes(labels, im.shape)


def count_unlabelled(ds, n, **kw):
    checked = missing = 0
    for im, boxes in samples(ds, n, **kw):
        c, m = unlabelled_objects(im, boxes)
        checked, missing = checked + c, missing + m
    return checked, missing


@pytest.fixture(scope='module')
def mixed_sizes(tmp_path_factory):
    root = tmp_path_factory.mktemp('sizes')
    return [make_source(root, k, size, (60, 60, 60), 12, objects=3, seed=i, obj_px=(8, 60))
            for i, (k, size) in enumerate({'big': (1920, 1080), 'mid': (720, 576), 'small': (320, 320)}.items())]


@pytest.mark.parametrize('variant', ['mosaic', 'crop', 'zoom', 'mixup', 'paste_in'])
def test_native_samples_keep_every_visible_label(mixed_sizes, hyp, variant):
    hyp.update({'mosaic': {'mosaic': 1.0, 'crop': 0.0}.get(variant, 1.0),
                'mixup': 1.0 if variant == 'mixup' else 0.0, 'paste_in': 1.0 if variant == 'paste_in' else 0.0})
    if variant == 'zoom':
        hyp.update(scale_min=0.8, scale_max=2.0)
    ds = LoadImagesAndLabels(mixed_sizes, 640, 16, augment=True, hyp=hyp, resize='native', fg_crop_prob=0.5)
    checked, missing = count_unlabelled(ds, 120) if variant != 'mixup' else (0, 0)
    if variant == 'mixup':  # blended objects are half as bright
        for im, boxes in samples(ds, 120):
            c, m = unlabelled_objects(im, boxes, thr=120)
            checked, missing = checked + c, missing + m
    assert checked > 100 and missing == 0, f'{missing} of {checked} objects without a label'
    if variant != 'mixup':  # and every label box is on an object (blended mixup objects are too dim to tell)
        boxes = [stray_labels(im, b) for im, b in samples(ds, 120)]
        assert sum(c for c, _ in boxes) > 100 and sum(x for _, x in boxes) == 0, boxes


def test_fit_resize_keeps_every_visible_label(mixed_sizes, hyp):
    hyp.update(mixup=0.0)  # blended objects are too dim for these checks (covered by the native mixup variant)
    ds = LoadImagesAndLabels(mixed_sizes, 640, 16, augment=True, hyp=hyp, resize='fit')
    checked, missing = count_unlabelled(ds, 80)
    assert checked > 50 and missing == 0
    boxes = [stray_labels(im, b) for im, b in samples(ds, 80)]
    assert sum(c for c, _ in boxes) > 50 and sum(x for _, x in boxes) == 0, boxes


def test_fg_crop_puts_an_object_in_every_crop(mixed_sizes, hyp):
    hyp.update(mosaic=0.0, mixup=0.0, paste_in=0.0, translate=0.0, scale_min=1.0, scale_max=1.0)  # no zoom or shift
    ds = LoadImagesAndLabels(mixed_sizes, 640, 16, augment=True, hyp=hyp, resize='native', fg_crop_prob=1.0)
    big = [i for i, f in enumerate(ds.img_files) if '/big/' in f]
    for i in big[:4]:
        assert all(len(boxes) for _, boxes in samples(ds, 10, index=i))


def test_mosaic_mixing_polygon_and_box_labels(tmp_path, hyp):
    """A mosaic mixing polygon- and box-labelled frames used to give labels the wrong polygons and drop the rest."""
    poly = make_source(tmp_path, 'poly', (1920, 1080), (60, 60, 60), 6, polygon=True, seed=1)
    box = make_source(tmp_path, 'box', (1920, 1080), (60, 60, 60), 18, seed=2)
    hyp.update(mixup=0.0, paste_in=0.0)
    ds = LoadImagesAndLabels([poly, box], 640, 16, augment=True, hyp=hyp, resize='native', fg_crop_prob=1.0)
    assert sum(len(s) for s in ds.segments) == 12  # the polygon files' labels are polygons
    checked, missing = count_unlabelled(ds, 150)
    assert checked > 100 and missing == 0, f'{missing} of {checked} objects without a label'


def test_polygon_labels_give_their_enclosing_box(tmp_path):
    d = tmp_path / 'p'
    (d / 'images').mkdir(parents=True)
    (d / LABELS).mkdir()
    import cv2
    cv2.imwrite(str(d / 'images' / 'x.png'), np.zeros((100, 200, 3), np.uint8))
    # a rotated rectangle: 4 corners
    (d / LABELS / 'x.txt').write_text('0 0.18465 0.61458 0.21094 0.582465 0.2642 0.6475 0.23793 0.67969\n')
    ds = LoadImagesAndLabels(str(d / 'images'), 640, 1)
    x1, y1, x2, y2 = 0.18465, 0.582465, 0.2642, 0.67969
    assert np.allclose(ds.labels[0][0, 1:], [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1], atol=1e-5)


# ----------------------------------------------------------------------------------------------------------------------
# Label cache
# ----------------------------------------------------------------------------------------------------------------------
@pytest.fixture
def three_folders(tmp_path):
    return [make_source(tmp_path, k, (320, 320), (60, 60, 60), 5, seed=i) for i, k in enumerate(['f1', 'f2', 'f3'])]


def test_pooled_folders_all_keep_their_labels(three_folders):
    ds = LoadImagesAndLabels(three_folders, 640, 4)
    for folder in ('/f1/', '/f2/', '/f3/'):
        idx = [i for i, f in enumerate(ds.img_files) if folder in f]
        assert len(idx) == 5 and all(len(ds.labels[i]) == 2 for i in idx)
    assert '_pooled_' in ds.cache_file.name  # never the first folder's own cache


def test_cache_is_rebuilt_when_labels_change(three_folders):
    ds = LoadImagesAndLabels(three_folders, 640, 4)
    assert ds.cache_file.exists()
    from pathlib import Path
    f2 = sorted((Path(three_folders[1]).parent / LABELS).glob('*.txt'))
    for f in f2:
        f.write_text('')  # e.g. a cache left by a killed run from before labels were added
    assert sum(len(l) for l in LoadImagesAndLabels(three_folders, 640, 4).labels) == 20
    for f in f2:
        f.write_text('0 0.5 0.5 0.1 0.1\n')
    assert sum(len(l) for l in LoadImagesAndLabels(three_folders, 640, 4).labels) == 25


def test_cache_is_rebuilt_for_another_label_folder(tmp_path):
    """One cache file shared by two label folders (an explicit --train-cache-path): the second run must not read the
    first folder's labels from it."""
    src = make_source(tmp_path, 's', (320, 320), (60, 60, 60), 3)
    other = tmp_path / 's' / 'labels_other'
    other.mkdir()
    for f in sorted((tmp_path / 's' / LABELS).glob('*.txt')):
        rows = [r.split() for r in f.read_text().splitlines()]
        # same file sizes (the size hash cannot tell them apart), other boxes: x and y swapped
        (other / f.name).write_text(''.join(f'{c} {y} {x} {h} {w}\n' for c, x, y, w, h in rows))
    cache = tmp_path / 'shared.cache'
    a = LoadImagesAndLabels(src, 640, 1, cache_path=cache).labels
    b = LoadImagesAndLabels(src, 640, 1, cache_path=cache, label_folder_name='labels_other').labels
    assert all(np.allclose(lb[:, [0, 2, 1, 4, 3]], la) for la, lb in zip(a, b))  # the other folder's boxes
    again = LoadImagesAndLabels(src, 640, 1, cache_path=cache).labels  # and back
    assert all(np.array_equal(x, y) for x, y in zip(a, again))


def test_missing_label_folder_is_an_error(tmp_path):
    src = make_source(tmp_path, 's', (320, 320), (60, 60, 60), 3)
    with pytest.raises(FileNotFoundError, match='no_such_folder'):
        LoadImagesAndLabels(src, 640, 1, label_folder_name='no_such_folder')


def test_missing_label_files_are_background(three_folders):
    from pathlib import Path
    for f in (Path(three_folders[2]).parent / LABELS).glob('*.txt'):
        f.unlink()
    ds = LoadImagesAndLabels(three_folders, 640, 4)
    assert sum(len(l) == 0 for l in ds.labels) == 5  # trained as background: the scan line reports 5 missing


@pytest.mark.parametrize('how', ['exit', 'sigterm'])
def test_label_caches_are_deleted_at_exit(tmp_path, how):
    """Caches go when the run ends normally or is stopped by SIGTERM (a scheduler), so a later run with edited labels
    cannot read stale ones; a forked worker exiting first must not delete them under the running process."""
    import subprocess
    import sys
    from conftest import ROOT
    src = make_source(tmp_path, 's', (320, 320), (60, 60, 60), 3)
    code = f"""
import os, signal, sys
sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
from utils.datasets import LoadImagesAndLabels, delete_label_caches_at_exit
delete_label_caches_at_exit()
d = LoadImagesAndLabels({src!r}, 640, 1)
assert d.cache_file.exists()
pid = os.fork()
if pid == 0:
    sys.exit(0)  # a worker leaving: runs the inherited atexit handlers
os.waitpid(pid, 0)
print('after worker exit:', d.cache_file.exists(), flush=True)
if {how!r} == 'sigterm':
    os.kill(os.getpid(), signal.SIGTERM)
"""
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=120)
    assert 'after worker exit: True' in r.stdout, r.stdout + r.stderr
    assert r.returncode == (0 if how == 'exit' else 128 + 15)
    assert not list((tmp_path / 's').glob('*.cache'))


def test_failed_cache_write_leaves_the_old_cache_intact(tmp_path, monkeypatch):
    """Cache writes go to a temporary file renamed into place: a run that dies mid-write (or another run reading at
    the same time, e.g. parallel seeds) never sees a half-written cache."""
    import utils.datasets as D
    real_replace = D.os.replace
    src = make_source(tmp_path, 's', (320, 320), (60, 60, 60), 3)
    d = LoadImagesAndLabels(src, 640, 1)
    before = d.cache_file.read_bytes()
    (tmp_path / 's' / 'labels_upright' / 's_0.txt').write_text('0 0.5 0.5 0.3 0.3\n')  # stale: forces a re-cache

    def fail(a, b):
        raise OSError('killed mid-write')
    monkeypatch.setattr(D.os, 'replace', fail)
    with pytest.raises(OSError, match='killed mid-write'):
        LoadImagesAndLabels(src, 640, 1)
    assert d.cache_file.read_bytes() == before  # the complete old cache, never a partial new one
    monkeypatch.setattr(D.os, 'replace', real_replace)
    assert sum(len(l) for l in LoadImagesAndLabels(src, 640, 1).labels) == 5  # the next run rebuilds it


def test_class_audit_by_source_shows_scale_consistency(tmp_path):
    """Objects of the same size on a 1280 px and a 640 px camera: about equal as trained at native resolution, 2x
    apart once stock YOLOv7 resizes each frame's long side to 640."""
    import subprocess
    import sys
    import yaml
    from conftest import ROOT
    a = make_source(tmp_path, 'camA', (1280, 720), (60, 60, 60), 4, seed=1, obj_px=(20, 21))
    b = make_source(tmp_path, 'camB', (640, 480), (60, 60, 60), 4, seed=2, obj_px=(20, 21))
    d = tmp_path / 'd.yaml'
    d.write_text(yaml.safe_dump({'nc': 1, 'names': ['veh'], 'resize': 'native', 'train_sources': [
        {'name': 'camA', 'path': a, 'val': a, 'target': True, 'weight': 1}, {'name': 'camB', 'path': b, 'weight': 1}]}))
    out = subprocess.run([sys.executable, 'tools/class_audit.py', '--data', str(d), '--by-source', '--img-size', '640'],
                         capture_output=True, text=True, cwd=ROOT, check=True).stdout
    rows = {l.split()[1]: l.split() for l in out.splitlines() if l.split()[:1] == ['veh'] and len(l.split()) == 5}
    assert float(rows['camA'][3]) == 20.0 and float(rows['camA'][4]) == 10.0  # native 20 px; stock 20 x 640/1280
    assert float(rows['camB'][3]) == float(rows['camB'][4]) == 20.0  # a 640 px camera is not resized
    spread = [l.split() for l in out.splitlines() if l.split()[:1] == ['spread']][0]
    assert spread[1] == '1.00x' and spread[2] == '2.00x'


def test_duplicate_label_lines_are_removed_not_the_image(tmp_path):
    """A repeated label line used to drop the whole image and all its labels (upstream); now only the copy goes.
    A cache built by the old rule (image left out) is rebuilt."""
    import torch
    from pathlib import Path
    src = make_source(tmp_path, 'd', (320, 240), (60, 60, 60), 3, objects=3)
    lab = sorted((Path(src).parent / LABELS).glob('*.txt'))[0]
    lines = lab.read_text().splitlines()
    lab.write_text('\n'.join(lines + [lines[1], lines[1]]) + '\n')  # one box written three times
    ds = LoadImagesAndLabels(src, 320, 4)
    assert len(ds) == 3 and [len(l) for l in ds.labels] == [3, 3, 3]
    i = [Path(f).stem for f in ds.img_files].index(lab.stem)
    want = np.array(sorted(tuple(map(float, x.split())) for x in lines))
    assert np.allclose(np.array(sorted(map(tuple, ds.labels[i].tolist()))), want, atol=1e-6)
    c = torch.load(ds.cache_file, weights_only=False)  # as the old rule left it: the image missing, old version
    c.pop(ds.img_files[i]), c.pop('duplicates')
    c['version'] = 0.1
    torch.save(c, ds.cache_file)
    assert len(LoadImagesAndLabels(src, 320, 4)) == 3


def test_cache_is_rebuilt_after_a_same_size_label_edit(tmp_path):
    """Labels are fingerprinted by content: an edit that keeps every file's size (a class id changed, two label files
    swapped) rebuilds the cache. Upstream compared the sum of file sizes and kept the stale labels."""
    from pathlib import Path
    src = make_source(tmp_path, 's', (320, 240), (60, 60, 60), 3, objects=2)
    labs = sorted((Path(src).parent / LABELS).glob('*.txt'))
    assert {int(c) for l in LoadImagesAndLabels(src, 320, 4).labels for c in l[:, 0]} == {0}
    labs[0].write_text(labs[0].read_text().replace('0 ', '1 ', 1))  # same size, class 0 -> 1
    a, b = labs[1].read_text(), labs[2].read_text()
    labs[1].write_text(b), labs[2].write_text(a)  # swapped: same sizes, same total
    ds = LoadImagesAndLabels(src, 320, 4)
    by_stem = {Path(f).stem: l for f, l in zip(ds.img_files, ds.labels)}
    assert by_stem[labs[0].stem][0, 0] == 1
    lines = lambda t: np.array([list(map(float, x.split())) for x in t.splitlines()])  # noqa: E731
    assert np.allclose(by_stem[labs[1].stem], lines(b), atol=1e-6)

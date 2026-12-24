# Curated open-source data as a train_sources source (`type: curated`, utils/curated.py): selection by variant,
# labels (vehicles -> class 0, the >= 50% in-window rule, valid regions, ignore regions), the val spec, the selection
# fingerprint, and the source inside the mixed training loader.

import copy
import types

import cv2
import numpy as np
import pytest

from conftest import sample_boxes, stray_labels, unlabelled_objects
from utils.curated import CuratedImagesAndLabels, CuratedSpec, parse_source, select
from utils.mixed_data import (MixedConfig, create_mixed_dataloader, create_val_dataloader, source_images,
                              train_class_frames)

OPT = types.SimpleNamespace(single_cls=False, train_cache_path=None)


def spec(root, **kw):
    s = {'type': 'curated', 'root': root, 'variant': 'dedup', 'modality': 'rgb', **kw}
    return parse_source(s)


def test_variants_select_the_curated_rows(curated):
    ids = lambda **kw: select(spec(curated, **kw)[0]).ids  # noqa: E731
    # dedup: 6 + person + valid + 3 tiles (the ignore sample is skipped)
    assert len(ids()) == 11 and not any('ign.png' in i for i in ids())
    assert [i for i in ids(variant='bal50') if i.startswith('dsA/images/a')] == \
        ['dsA/images/a0.png#0', 'dsA/images/a2.png#0', 'dsA/images/a4.png#0']
    assert ids(variant='bal', budget=3) == ['dsA/images/a0.png#0', 'dsA/images/a1.png#0', 'dsA/images/a2.png#0']
    assert ids(modality='ir') == [f'dsA/ir/a{i}.png#0' for i in range(3)]
    assert all(i.startswith('dsA') for i in ids(exclude_datasets=['dsB']))
    assert all(i.startswith('dsB') for i in ids(domains=['satellite']))
    assert ids(datasets=['dsB']) == ids(domains=['satellite'])


def test_query_replaces_variant(curated):
    s, _ = parse_source({'type': 'curated', 'root': curated, 'query': 'cur_bal_rank < 2', 'modality': 'rgb'})
    assert select(s).ids == ['dsA/images/a0.png#0', 'dsA/images/a1.png#0']


def test_labels(curated):
    sel = select(spec(curated)[0])
    lab = dict(zip(sel.ids, sel.labels))
    shp = dict(zip(sel.ids, sel.shapes.tolist()))
    assert len(lab['dsA/images/person.png#0']) == 0  # persons are background
    assert shp['dsA/images/valid.png#0'] == [500, 480]  # cropped to the valid region: the car outside it is gone
    np.testing.assert_allclose(lab['dsA/images/valid.png#0'][:, 1:] * [500, 480, 500, 480], [[115, 115, 30, 30]],
                               atol=1e-3)
    # the car at x 1000-1040 is 60% in tile 0 (clipped there), whole in tile 1; the truck in tiles 1 and 2
    t0, t1, t2 = (lab[f'dsB/big.png#{t}'] * [1, 1024, 1024, 1024, 1024] for t in range(3))
    np.testing.assert_allclose(t0[:, 1:], [[1012, 520, 24, 40]], atol=1e-3)
    assert len(t1) == 2 and len(t2) == 1
    assert all((x[:, 0] == 0).all() for x in sel.labels)
    # min_in_window: the car is only 60% inside tile 0, so at 0.7 it is dropped there (not a clipped stub) and kept
    # whole in tile 1
    strict = select(spec(curated, min_in_window=0.7)[0])
    lab7 = dict(zip(strict.ids, strict.labels))
    assert len(lab7['dsB/big.png#0']) == 0 and len(lab7['dsB/big.png#1']) == 2


def test_vehicle_class(curated):
    sel = select(spec(curated, vehicle_class=3)[0])
    assert {int(c) for x in sel.labels for c in x[:, 0]} == {3}


def test_frames_as_loaded_have_every_vehicle_labelled(curated, hyp):
    d = CuratedImagesAndLabels(spec(curated)[0], 640, 4, augment=False, hyp=hyp, resize='native')
    for i in range(len(d)):
        img, labels, path, _ = d[i]
        img = img.numpy().transpose(1, 2, 0)[:, :, ::-1]
        checked, missing = unlabelled_objects(img, sample_boxes(labels, img.shape))
        assert missing == 0, path
        assert stray_labels(img, sample_boxes(labels, img.shape))[1] == 0, path  # every box on its vehicle


def test_val_spec(curated):
    _, val = spec(curated, val={'split': 'val', 'eval_variant': 'dedup_noleak'})
    assert select(val).ids == [f'dsA/images/v{i}.png#0' for i in range(4)]  # v4 is an eval leak
    _, raw = spec(curated, val={'eval_variant': 'raw'})
    assert len(select(raw).ids) == 5
    _, cap = spec(curated, val={'max_samples': 2})
    _, cap2 = spec(curated, val={'max_samples': 2, 'seed': 1})
    a = select(cap).ids
    assert len(a) == 2 and a == sorted(a) and set(a) < set(select(val).ids)
    assert select(cap).ids == select(CuratedSpec(**{**vars(cap), 'fingerprint': None})).ids  # fixed subset
    assert len(select(cap2).ids) == 2
    _, default = spec(curated, val=True)
    assert default.split == 'val' and select(default).ids == select(val).ids


def test_fingerprint_is_checked(curated):
    s, _ = spec(curated, variant='bal50')
    fp = select(s).fingerprint
    assert fp.startswith('8:')
    assert select(spec(curated, variant='bal50', fingerprint=fp)[0]).fingerprint == fp
    with pytest.raises(ValueError, match='not the one the weights were proposed for'):
        select(spec(curated, variant='bal50', fingerprint='8:000000000000')[0])


def test_config_errors(curated, tmp_path):
    with pytest.raises(AssertionError, match='modality'):
        parse_source({'type': 'curated', 'root': curated, 'variant': 'dedup'})
    with pytest.raises(AssertionError, match='unknown keys'):
        spec(curated, label_folder='x')
    with pytest.raises(AssertionError, match='needs budget'):
        spec(curated, variant='bal')
    with pytest.raises(AssertionError, match='unknown curated variant'):
        spec(curated, variant='nope')
    with pytest.raises(AssertionError, match='unknown datasets'):
        select(spec(curated, exclude_datasets=['nope'])[0])
    with pytest.raises(AssertionError, match='uses columns that are not there'):
        select(parse_source({'type': 'curated', 'root': curated, 'query': 'cur_missing', 'modality': 'rgb'})[0])
    with pytest.raises(AssertionError, match='_index/samples.parquet'):
        select(spec(str(tmp_path))[0])


def mixed(sources, curated, **cur):
    return {'nc': 1, 'names': ['o'], 'resize': 'native', 'epoch_size': 40,
            'train_sources': [{'name': 'A', 'path': sources['A'], 'val': sources['A'], 'target': True, 'weight': 50},
                              {'name': 'open', 'type': 'curated', 'root': curated, 'variant': 'dedup',
                               'modality': 'rgb', 'weight': 50, 'simulated': True,
                               'val': {'max_samples': 3}, **cur}]}


def test_mixed_loader_with_a_curated_source(sources, curated, hyp):
    data = mixed(sources, curated)
    cfg = MixedConfig(copy.deepcopy(data))
    assert cfg.sources[1].curated is not None and cfg.sources[1].path == curated
    loader, dataset = create_mixed_dataloader(cfg, 640, 8, 32, OPT, hyp=hyp, workers=0, seed=1, epochs=2)
    assert dataset.sizes == [30, 11]
    seen = {'A': 0, 'open': 0}
    for imgs, targets, paths, _ in loader:
        for j, p in enumerate(paths):
            seen['open' if '#' in p else 'A'] += 1
            img = imgs[j].numpy().transpose(1, 2, 0)[:, :, ::-1]
            _, missing = unlabelled_objects(img, sample_boxes(targets[targets[:, 0] == j], img.shape))
            assert missing == 0, p
    assert seen == {'A': 20, 'open': 20}
    val = create_val_dataloader(cfg.sources[1], 640, 4, 32, OPT)
    assert len(val.dataset) == 3 and val.dataset.rect
    n = sum(len(t) for _, t, _, _ in val)
    assert n == sum(len(x) for x in val.dataset.labels) > 0


def test_curated_target_and_helpers(curated):
    data = {'nc': 1, 'names': ['o'], 'train_sources': [
        {'name': 'open', 'type': 'curated', 'root': curated, 'variant': 'dedup', 'modality': 'rgb', 'weight': 1,
         'target': True, 'val': True}]}
    cfg = MixedConfig(data)
    assert data['train'] == data['val'] == curated  # for check_dataset()
    files = source_images(cfg.sources[0])
    assert len(files) == 11 and files.shapes.shape == (11, 2)
    frames = train_class_frames(copy.deepcopy({k: v for k, v in data.items() if k not in ('train', 'val')}))
    assert frames.tolist() == [10]  # frames containing class 0 (the person-only sample has none)


# ------------------------------------------------------------------ tools/pretile_curated.py and tile_cache:
def test_pretile_wanted_windows(tmp_path):
    from PIL import Image
    from tools.pretile_curated import image_size, wanted
    # a JPEG: only windows that are a small enough part of the image (the original JPEG is as fast to read as a tile)
    assert not wanted(1000, 1000, 'jpeg', [0, 0, 1000, 1000], 1.25)
    assert not wanted(1000, 1000, 'jpeg', [0, 0, 900, 900], 1.25)  # 81% of the image
    assert wanted(1000, 1000, 'jpeg', [0, 0, 640, 640], 1.25)  # 41%
    # uncompressed: decodes faster than a tile, so only windows under a quarter of the image
    assert not wanted(1000, 1000, 'raw', [0, 0, 640, 640], 1.25)
    assert wanted(1000, 1000, 'raw', [0, 0, 400, 400], 1.25)
    # slow to decode: always, the whole image too
    assert wanted(1000, 1000, 'slow', [0, 0, 1000, 1000], 1.25)
    rgb = np.zeros((20, 30, 3), np.uint8)
    cases = [('a.jpg', {}, 'jpeg'), ('a.png', {}, 'slow'), ('a.webp', {}, 'slow'),
             ('raw.tif', {'compression': None}, 'raw'), ('lzw.tif', {'compression': 'tiff_lzw'}, 'slow'),
             ('jpg.tif', {'compression': 'jpeg'}, 'jpeg'), ('a.bmp', {}, 'raw'), ('a.ppm', {}, 'raw')]
    for name, kw, kind in cases:
        Image.fromarray(rgb).save(tmp_path / name, **kw)
        assert image_size(tmp_path / name) == (30, 20, kind), name
    # converted or stretched by training whatever the format: 16-bit (even uncompressed), palette, CMYK JPEG
    Image.fromarray(np.zeros((20, 30), np.uint16)).save(tmp_path / 'g16.tif', compression=None)
    Image.fromarray(rgb).convert('P').save(tmp_path / 'p.png')
    Image.fromarray(rgb).convert('CMYK').save(tmp_path / 'cmyk.jpg')
    for name in ('g16.tif', 'p.png', 'cmyk.jpg'):
        assert image_size(tmp_path / name)[2] == 'slow', name


def test_pretile_and_tile_cache(sources, curated, tmp_path, capsys):
    import yaml
    from tools.pretile_curated import main
    from utils.curated import CuratedImagesAndLabels, read_window, tile_path
    data = mixed(sources, curated)
    y = tmp_path / 'data.yaml'
    y.write_text(yaml.safe_dump(data))
    out = tmp_path / 'tiles'
    main(['--data', str(y), '--out', str(out), '--dry-run'])
    # the fixture's images are PNG: every window is pre-tiled (dsB's 3 windows of big.png and dsA's 11 whole images)
    assert '14 tiles to write' in capsys.readouterr().out and not out.exists()
    main(['--data', str(y), '--out', str(out), '--workers', '1', '--format', 'webp'])
    assert '14 tiles written, 0 existing skipped, 0 images failed' in capsys.readouterr().out
    main(['--data', str(y), '--out', str(out), '--workers', '1', '--format', 'webp'])
    assert '0 tiles written, 14 existing skipped' in capsys.readouterr().out  # resumable

    train, _ = parse_source({**data['train_sources'][1], 'tile_cache': str(out)}, 'open')
    d = CuratedImagesAndLabels(train, 640, 4, augment=False, resize='native')
    sel = d.selection
    tiled = set(sel.ids)
    assert set(d._tile) == tiled and len(tiled) == 11  # this train selection: 3 windows of big.png, 8 whole images
    for i, f, w in zip(sel.ids, sel.files, sel.windows):  # the same pixels as the original image's window
        k = d.img_files.index(i)
        assert np.array_equal(d.read_image(k), read_window(f, w)), i
    # really read from the tile (a marked tile comes back marked), and the labels are untouched
    i0 = sorted(tiled)[0]
    t = tile_path(out, i0, sel.windows[sel.ids.index(i0)], '.webp')
    marked = cv2.imread(str(t))
    marked[:8, :8] = (0, 0, 255)
    cv2.imwrite(str(t), marked, [cv2.IMWRITE_WEBP_QUALITY, 101])
    k = d.img_files.index(i0)
    assert (d.read_image(k)[:8, :8] == (0, 0, 255)).all()
    assert all(np.array_equal(a, b) for a, b in zip(d.labels, CuratedImagesAndLabels(
        train.__class__(**{**vars(train), 'tile_cache': None}), 640, 4, augment=False, resize='native').labels))
    # a different window (another valid_region setting) is a miss, never a wrong tile
    assert not tile_path(out, i0, [1, 0, 1024, 1024], '.webp').exists()
    # a grayscale image's tile is stored with one channel, read back as the same 3 channels
    g = np.random.default_rng(0).integers(0, 255, (300, 400), np.uint8)
    from tools.pretile_curated import tile_image
    gf = tmp_path / 'g.png'
    cv2.imwrite(str(gf), g)
    for ext, tol in (('.webp', 0), ('.jpg', 8)):
        gt = tmp_path / f'g_tile{ext}'
        assert tile_image((str(gf), [([10, 20, 210, 220], str(gt))], 1.25, ext))[:3] == (1, 0, None)
        if ext == '.jpg':  # (WebP has no one-channel mode: OpenCV stores 3)
            assert cv2.imread(str(gt), cv2.IMREAD_UNCHANGED).ndim == 2
        back = cv2.imread(str(gt), cv2.IMREAD_COLOR)
        assert np.abs(back.astype(int) - read_window(str(gf), [10, 20, 210, 220]).astype(int)).max() <= tol, ext
    # the default format: JPEG quality 100, 4:4:4, within a few grey levels of the original window
    oj = tmp_path / 'tiles_jpg'
    main(['--data', str(y), '--out', str(oj), '--workers', '1'])
    assert '14 tiles written' in capsys.readouterr().out
    dj = CuratedImagesAndLabels(train.__class__(**{**vars(train), 'tile_cache': str(oj)}), 640, 4, augment=False,
                                resize='native')
    assert set(dj._tile) == tiled and all(t.endswith('.jpg') for t in dj._tile.values())
    for i, f, w in zip(sel.ids, sel.files, sel.windows):
        diff = np.abs(dj.read_image(dj.img_files.index(i)).astype(int) - read_window(f, w).astype(int))
        assert diff.max() <= 8 and diff.mean() < 1.0, (i, diff.max(), diff.mean())
    with pytest.raises(AssertionError, match='tile_cache'):
        CuratedImagesAndLabels(parse_source({**data['train_sources'][1], 'tile_cache': str(tmp_path / 'no')},
                                            'open')[0], 640, 4, augment=False, resize='native')

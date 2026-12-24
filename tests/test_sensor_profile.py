# Sensor-profile augmentation (utils/sensor_profile.py, utils/sensor_aug.py vendored from the annotation software):
# config validation, the region mask through mosaic / crop / letterbox / random_perspective, padding untouched,
# training only, seeded determinism, missing calibrations, tools/calibrate_curated.py, and a fixed-image consistency
# case shared with the annotation software (same definition there; exact hash only with the same OpenCV).

import copy
import hashlib
import json
import logging
import os
import random
import types

import cv2
import numpy as np
import pytest

from utils import sensor_aug
from utils.datasets import LoadImagesAndLabels, load_mosaic_native
from utils.sensor_profile import PAD_ID, Meta, SensorSpec, parse_sensor

OPT = types.SimpleNamespace(single_cls=False, train_cache_path=None)

# ------------------------------------------------------------------ the shared fixed-image case
GOLDEN_PROFILE = {"format": "sensor_aug/1", "sensor": "golden", "modality": "rgb", "edge_width_x": 3.0,
                  "edge_width_y": 2.5, "noise_var": [6, 7, 8, 9, 10, 10, 10, 10, 9, 8, 7, 6], "noise_spectrum": None,
                  "noise_chroma": 0.3, "jpeg": {"deciles": [80, 83, 86, 88, 90, 92, 93, 94, 95]}}
GOLDEN_PARAMS = {
    0: {"format": "sensor_aug_source/1", "scales": [0.5, 1.0, 1.6], "sigma_x": [0.4, 0.6, 0.9],
        "sigma_y": [0.4, 0.6, 0.9], "noise_var": [[1.0] * 12, [0.5] * 12, [0.3] * 12], "jpeg_q": {"median": 97.0},
        "noise_gain": None},
    1: {"format": "sensor_aug_source/1", "scales": [0.5, 1.0, 1.6], "sigma_x": [1.5, 1.2, 1.0],
        "sigma_y": [1.5, 1.2, 1.0], "noise_var": [[4.0] * 12, [3.0] * 12, [2.0] * 12], "jpeg_q": {"median": 75.0},
        "noise_gain": [1.2] * 12}}
GOLDEN_S, GOLDEN_SEED = 1.25, 2026
# recorded with OpenCV 5.1.0 (the annotation software reproduces it with NumPy 2.2.6 and 2.5.3); with another OpenCV
# the statistics must agree within tolerance
GOLDEN = {"opencv": "5.1.0",
          "sha256": "a266b14eea23384d13abc58d266b495d5ac8e4e15175b54737753b7d6c88bd93",
          "mean": 128.9221, "mad": 2.2129}


def golden_image():
    """192 x 256 BGR: colour ramps, a bright and a dark rectangle, mild seeded noise."""
    rng = np.random.default_rng(12345)
    h, w = 192, 256
    ramp = np.tile(np.linspace(0, 255, w), (h, 1))
    img = np.stack([ramp, 255 - ramp, np.full((h, w), 128.0)], -1)
    img[40:100, 60:140] = 230
    img[120:170, 150:230] = 20
    img += rng.normal(0, 2, img.shape)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def golden_mask():
    m = np.zeros((192, 256), np.uint8)  # columns 0-127: id 0, 128-191: id 1, 192-255: padding
    m[:, 128:192] = 1
    m[:, 192:] = 255
    return m


def golden_output():
    return sensor_aug.apply(golden_image(), GOLDEN_PROFILE, GOLDEN_PARAMS, GOLDEN_S,
                            np.random.default_rng(GOLDEN_SEED), region_mask=golden_mask())


def test_golden_fixed_image():
    img, out = golden_image(), golden_output()
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out[:, 192:], img[:, 192:])  # padding untouched
    mad = float(np.abs(out.astype(int) - img).mean())
    stats = {"sha256": hashlib.sha256(out.tobytes()).hexdigest(), "mean": float(out.mean()), "mad": mad}
    if cv2.__version__ == GOLDEN["opencv"]:
        assert stats["sha256"] == GOLDEN["sha256"], stats
    assert abs(stats["mean"] - GOLDEN["mean"]) < 0.5, stats
    assert abs(stats["mad"] - GOLDEN["mad"]) < 0.5, stats


def golden_v3():
    """Format-3 shared case (same definition as _golden_v3 in the annotation software): detail curves, the sensor
    sigma 1.0 softer than the source at every scale."""
    k = sensor_aug._K - float(np.mean(sensor_aug._K[sensor_aug.DETAIL_F <= sensor_aug.DETAIL_LOW]))
    sens = [round(float(-6 * f), 4) for f in sensor_aug.DETAIL_F]
    srcd = [round(float(v + 1.0 * kk), 4) for v, kk in zip(sens, k)]
    prof = {"format": "sensor_aug/3", "sensor": "golden3", "modality": "rgb", "edge_width_x": 3.0, "edge_width_y": 2.5,
            "detail": sens, "noise_var": [1.0] * 12, "noise_spectrum": None, "noise_chroma": 0.0, "noise_gain": [2.0] * 12,
            "jpeg": {"deciles": [85] * 9}}
    par = {"format": "sensor_aug_source/3", "version": 2, "scales": [0.5, 1.0, 1.6], "sigma_x": [0.5, 0.6, 0.8],
           "sigma_y": [0.5, 0.6, 0.8], "noise_var": [[3.0] * 12, [0.3] * 12, [0.2] * 12], "detail": [srcd, srcd, None],
           "jpeg_q": {"median": 95.0}}
    return prof, par


GOLDEN_V3 = {"opencv": "5.1.0", "sha256": "a97b6e9a6de98842e5acbb6583d0c393e53e642844336225a1b0b7f786a699a8",
             "mean": 128.8853, "mad": 2.6045}


def test_golden_fixed_image_v3():
    prof, par = golden_v3()
    bp = sensor_aug.blur_plan(prof, par, 1.0)
    assert abs(bp['detail'] - 1.0) < 1e-3 and bp['x'] > bp['y']  # the detail curve's amount, the edges' x / y split
    img = golden_image()
    out = sensor_aug.apply(img, prof, {0: par}, 0.8, np.random.default_rng(2026))
    stats = {"sha256": hashlib.sha256(out.tobytes()).hexdigest(), "mean": float(out.mean()),
             "mad": float(np.abs(out.astype(int) - img).mean())}
    if cv2.__version__ == GOLDEN_V3["opencv"]:
        assert stats["sha256"] == GOLDEN_V3["sha256"], stats
    assert abs(stats["mean"] - GOLDEN_V3["mean"]) < 0.5 and abs(stats["mad"] - GOLDEN_V3["mad"]) < 0.5, stats


# ------------------------------------------------------------------ stub profile / calibrations
PROFILE = {"format": "sensor_aug/1", "sensor": "stub", "modality": "rgb", "edge_width": 3.0,
           "noise_var": [16.0] * 12, "jpeg": {"deciles": [80, 85, 90, 95]}}


def params(jpeg_median=None):
    return {"format": "sensor_aug_source/1", "scales": [0.5, 1.0, 1.6], "sigma_x": [0.3, 0.5, 0.8],
            "sigma_y": [0.3, 0.5, 0.8], "noise_var": [[0.2] * 12] * 3,
            "jpeg_q": None if jpeg_median is None else {"median": jpeg_median}, "noise_gain": None,
            "profile": "stub"}


@pytest.fixture
def profile_files(tmp_path):
    p = tmp_path / 'stub.json'
    p.write_text(json.dumps(PROFILE))
    calib = tmp_path / 'calib'
    calib.mkdir()
    return str(p), calib


def tmp_path_factory_profile(folder, profile):
    p = folder / 'big_gain.json'
    p.write_text(json.dumps(profile))
    return str(p)


def write_params(path, **kw):
    path.write_text(json.dumps(params(**kw)))


def flat_hyp(hyp, **kw):
    h = dict(hyp, degrees=0.0, translate=0.0, scale=0.0, shear=0.0, perspective=0.0, flipud=0.0, fliplr=0.0,
             mixup=0.0, paste_in=0.0, copy_paste=0.0, scale_min=1.0, scale_max=1.0)  # no zoom
    h.update(kw)
    return h


def seeded(d, i, seed=0):
    random.seed(seed)
    np.random.seed(seed)
    img = d[i][0].numpy().transpose(1, 2, 0)[:, :, ::-1]  # back to BGR
    return np.ascontiguousarray(img)


# ------------------------------------------------------------------ config
def test_config_validation(profile_files, tmp_path):
    prof, calib = profile_files
    s = {'sensor_profile': prof, 'profile_source_params': str(calib)}
    spec = parse_sensor(s, 'x')
    assert isinstance(spec, SensorSpec) and spec.prob == 0.8 and spec.steps == ('blur', 'noise', 'jpeg')
    spec = parse_sensor({'sensor_profile': [{'profile': prof, 'weight': 3}, prof]}, 'x',
                        {'profile_source_params': str(calib), 'profile_prob': 0.5, 'profile_steps': ['noise']})
    assert [e.weight for e in spec.entries] == [3, 1] and spec.prob == 0.5 and spec.steps == ('noise',)
    assert parse_sensor({}, 'x') is None
    bad = [({'profile_prob': 0.5}, 'needs sensor_profile'),
           ({'sensor_profile': prof}, 'needs profile_source_params'),
           ({**s, 'profile_prob': 2}, 'profile_prob'),
           ({**s, 'profile_steps': ['vignette']}, 'profile_steps'),
           ({**s, 'profile_jitter': [1.2, 0.8]}, 'profile_jitter'),
           ({**s, 'profile_source_params': str(tmp_path / 'nope')}, 'not found'),
           ({**s, 'sensor_profile': str(tmp_path / 'nope.json')}, 'not found')]
    for kw, msg in bad:
        with pytest.raises(AssertionError, match=msg):
            parse_sensor(kw, 'x')
    with pytest.raises(AssertionError, match='rgb profile, the source is ir'):
        parse_sensor(s, 'x', modality='ir')
    assert parse_sensor(s, 'x', modality=' RGB ') is not None  # case and spaces do not matter
    eo = tmp_path / 'eo.json'
    eo.write_text(json.dumps(dict(PROFILE, modality='EO')))
    with pytest.raises(AssertionError, match='eo profile, the source is rgb'):
        parse_sensor({**s, 'sensor_profile': str(eo)}, 'x', modality='rgb')


def test_mixed_config(sources, profile_files):
    from test_mixed_loader import mixed_yaml
    from utils.mixed_data import MixedConfig
    prof, calib = profile_files
    d = mixed_yaml(sources, profile_source_params=str(calib), profile_prob=0.6)
    d['train_sources'][1]['sensor_profile'] = prof
    cfg = MixedConfig(copy.deepcopy(d))
    assert [s.sensor is not None for s in cfg.sources] == [False, True, False]
    assert cfg.sources[1].sensor.prob == 0.6
    d2 = copy.deepcopy(d)
    d2['train_sources'][1]['jpeg_prob'] = 0.5
    with pytest.raises(AssertionError, match='both compress'):
        MixedConfig(d2)
    with pytest.raises(AssertionError, match='not at the top level'):
        MixedConfig(dict(copy.deepcopy(d), sensor_profile=prof))


# ------------------------------------------------------------------ the loader
def test_letterbox_padding_untouched_and_training_only(sources, hyp, profile_files):
    prof, calib = profile_files
    write_params(calib / 'B.json')
    h = flat_hyp(hyp, mosaic=0.0)
    spec = parse_sensor({'sensor_profile': prof, 'profile_source_params': str(calib), 'profile_prob': 1.0}, 'B')
    on = LoadImagesAndLabels(sources['B'], 640, 4, augment=True, hyp=h, sensor_profile=spec)
    off = LoadImagesAndLabels(sources['B'], 640, 4, augment=True, hyp=h)
    val = LoadImagesAndLabels(sources['B'], 640, 4, augment=False, hyp=h, sensor_profile=spec)
    assert on.sensor is not None and off.sensor is None and val.sensor is None
    a, b = seeded(on, 0), seeded(off, 0)
    # 720 x 576 fitted to 640 x 512: 64 grey rows; the geometry is the identity
    assert (b[:64] == 114).all(axis=2).sum() + (b[-64:] == 114).all(axis=2).sum() >= 64 * 640
    pad = (b == 114).all(axis=2)
    assert np.array_equal(a[pad], b[pad])  # padding untouched
    bg = (b == (40, 160, 40)).all(axis=2)  # the source's flat background gets noise
    assert a[bg].std(axis=0).min() > 2 and b[bg].std(axis=0).max() == 0
    assert np.array_equal(seeded(on, 0), a)  # seeded: the same sample again
    assert not np.array_equal(seeded(on, 0, seed=1), a)


def test_mosaic_mask_matches_the_pasted_cells(sources, hyp, profile_files):
    prof, calib = profile_files
    write_params(calib / 'C.json')
    spec = parse_sensor({'sensor_profile': prof, 'profile_source_params': str(calib)}, 'C')
    d = LoadImagesAndLabels(sources['C'], 640, 4, augment=True, hyp=flat_hyp(hyp), resize='native',
                            sensor_profile=spec)
    for i in range(6):  # integer shift only: the mask must match the canvas pixel for pixel
        random.seed(i)
        meta = Meta()
        img, _ = load_mosaic_native(d, i, meta)
        assert meta.mask.shape == img.shape[:2] and meta.s == 1.0 and meta.total_scale() == 1.0
        grey = (img == 114).all(axis=2)
        assert np.array_equal(meta.mask == PAD_ID, grey), i
        assert set(np.unique(meta.mask)) <= {0, PAD_ID}


@pytest.mark.parametrize('nine', [False, True])
def test_fit_mosaics_mask(sources, hyp, profile_files, nine):
    from utils.datasets import load_mosaic, load_mosaic9
    prof, calib = profile_files
    write_params(calib / 'B.json')
    spec = parse_sensor({'sensor_profile': prof, 'profile_source_params': str(calib)}, 'B')
    d = LoadImagesAndLabels(sources['B'], 640, 4, augment=True, hyp=flat_hyp(hyp), sensor_profile=spec)
    for i in range(4):
        random.seed(i)
        meta = Meta()
        img, _ = (load_mosaic9 if nine else load_mosaic)(d, i, meta)
        assert np.array_equal(meta.mask == PAD_ID, (img == 114).all(axis=2)), i
        assert abs(meta.load_scale() - 640 / 720) < 1e-9  # resize: fit, 720 x 576 frames


def test_mixup_and_profile_prob(sources, hyp, profile_files):
    prof, calib = profile_files
    write_params(calib / 'B.json')
    for p, changed in ((0.0, False), (1.0, True)):
        spec = parse_sensor({'sensor_profile': prof, 'profile_source_params': str(calib), 'profile_prob': p}, 'B')
        h = flat_hyp(hyp, mosaic=1.0, mixup=1.0)
        on = LoadImagesAndLabels(sources['B'], 640, 4, augment=True, hyp=h, resize='native', sensor_profile=spec)
        a = seeded(on, 0)
        bg = (np.abs(a.astype(int) - (40, 160, 40)).max(axis=2) < 30) & (np.abs(a.astype(int) - 114).max(axis=2) > 30)
        noisy = a[bg].std(axis=0).min() > 2  # mixup of two flat mosaics is flat where both are background
        assert noisy == changed, p


def test_mask_follows_random_perspective(sources, hyp, profile_files):
    prof, calib = profile_files
    write_params(calib / 'B.json')
    spec = parse_sensor({'sensor_profile': prof, 'profile_source_params': str(calib)}, 'B')
    d = LoadImagesAndLabels(sources['B'], 640, 4, augment=True, hyp=flat_hyp(hyp, scale_min=0.5, scale_max=1.6, degrees=10),
                            resize='native', sensor_profile=spec)
    for i in range(4):
        random.seed(i)
        meta = Meta()
        img, _ = load_mosaic_native(d, i, meta)
        assert 0.5 <= meta.s <= 1.6 and meta.mask.shape == img.shape[:2]
        grey = (img == 114).all(axis=2)
        inner = cv2.erode((meta.mask != PAD_ID).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        assert not grey[inner].any()  # inside the warped frames (away from interpolated edges) nothing is grey
        outer = cv2.erode((meta.mask == PAD_ID).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        assert grey[outer].all()


def test_curated_per_dataset_calibration(curated, hyp, profile_files, caplog):
    from utils.curated import CuratedImagesAndLabels, parse_source
    prof, calib = profile_files
    write_params(calib / 'dsA.rgb.json')  # dsB has none
    s = {'type': 'curated', 'root': curated, 'variant': 'dedup', 'modality': 'rgb', 'sensor_profile': prof,
         'profile_source_params': str(calib)}
    train, _ = parse_source(s)
    spec = parse_sensor(s, 'open', modality='rgb')
    with caplog.at_level(logging.WARNING):
        d = CuratedImagesAndLabels(train, 640, 4, augment=True, hyp=flat_hyp(hyp), resize='native',
                                   sensor_profile=spec)
    assert d.sensor.keys == ['dsA', 'dsB']
    assert 'no calibration for 1 dataset(s)' in caplog.text and 'dsB' in caplog.text
    want = [0 if f.startswith('dsA/') else PAD_ID for f in d.img_files]
    assert d.sensor.ids.tolist() == want
    assert parse_source({**s, 'modality': ' RGB'})[0].modality == 'rgb'
    with pytest.raises(AssertionError, match='folder'):
        parse_sensor({**s, 'profile_source_params': str(calib / 'dsA.rgb.json')}, 'open', modality='rgb')
    big = tmp_path_factory_profile(calib.parent, dict(PROFILE, noise_gain=[40.0] * 12))  # sigma ~28 vs the sensor's 4
    caplog.clear()
    with caplog.at_level(logging.INFO):
        parse_sensor({**s, 'sensor_profile': big}, 'open', modality='rgb').bind(['dsA'])
    assert 'up to noise sigma' in caplog.text and 'a large correction' in caplog.text
    # stale calibrations (an older sensor_aug) and profiles without a detail curve: warned once at start-up
    assert 'older sensor_aug' in caplog.text and 'no detail curve in the profile' in caplog.text
    prof3, par3 = golden_v3()
    (calib / 'dsA.rgb.json').write_text(json.dumps(dict(par3, version=sensor_aug.VERSION)))
    p3 = tmp_path_factory_profile(calib.parent, dict(prof3, edge_width_x=6.0, edge_width_y=6.0))
    caplog.clear()
    with caplog.at_level(logging.INFO):
        parse_sensor({**s, 'sensor_profile': p3}, 'open', modality='rgb').bind(['dsA'])
    assert 'older sensor_aug' not in caplog.text and 'no detail curve' not in caplog.text
    assert 'differ beyond what scene content explains for 1 dataset(s)' in caplog.text  # edges 2.3 vs detail 1.0


def test_mixed_loader_end_to_end(sources, curated, hyp, profile_files):
    from conftest import sample_boxes, unlabelled_objects
    from test_curated import mixed
    from utils.mixed_data import MixedConfig, create_mixed_dataloader
    prof, calib = profile_files
    write_params(calib / 'dsA.rgb.json')
    write_params(calib / 'dsB.rgb.json', jpeg_median=60)  # stored below the sensor: JPEG skipped
    data = mixed(sources, curated)
    data['train_sources'][1].update(sensor_profile=prof, profile_source_params=str(calib), profile_prob=1.0)
    cfg = MixedConfig(copy.deepcopy(data))
    loader, dataset = create_mixed_dataloader(cfg, 640, 8, 32, OPT, hyp=hyp, workers=0, seed=1, epochs=1)
    assert dataset.datasets[0].sensor is None and dataset.datasets[1].sensor is not None
    noise = {'A': [], 'curated': []}
    for imgs, targets, paths, _ in loader:
        for j, p in enumerate(paths):
            img = imgs[j].numpy().transpose(1, 2, 0)[:, :, ::-1]
            _, missing = unlabelled_objects(img, sample_boxes(targets[targets[:, 0] == j], img.shape))
            assert missing == 0, p  # objects are still where their labels are
            # high-frequency energy: the fixtures are flat colours, the profile adds the sensor's noise and blur
            hf = np.abs(img.astype(np.int16) - cv2.medianBlur(np.ascontiguousarray(img), 3)).mean()
            noise['A' if os.path.basename(p).startswith('A_') else 'curated'].append(hf)
    # the profile reaches every sample of its source (profile_prob 1), and only that source
    assert noise['A'] and noise['curated'] and max(noise['A']) < 0.1 and min(noise['curated']) > 0.5, noise


# ------------------------------------------------------------------ tools/calibrate_curated.py
def test_calibrate_tool_writes_and_resumes(sources, curated, tmp_path, capsys, profile_files):
    import yaml
    from test_curated import mixed
    from tools.calibrate_curated import main
    prof, _ = profile_files
    data = mixed(sources, curated)
    data['train_sources'][1]['sensor_profile'] = prof
    data['train_sources'][1]['profile_source_params'] = str(tmp_path / 'calib_out')
    y = tmp_path / 'data.yaml'
    y.write_text(yaml.safe_dump(data))
    out = tmp_path / 'calib_out'
    main(['--data', str(y), '--out', str(out), '--workers', '1'])
    text = capsys.readouterr().out
    res = json.loads((out / 'dsA.rgb.json').read_text())
    assert res['format'] == 'sensor_aug_source/3' and res['n'] == res['of'] > 0 and res['scales'][3] == 1.0
    assert res['source']['modality'] == 'rgb' and 'noise_gain' not in res  # sensor-independent: any profile works
    assert len(res['tone_stats']['hist_L']) == 256
    lightness = np.linspace(0, 1, 256)
    frame = np.full((64, 64, 3), 60, np.uint8)  # like the dataset's frames: flat grey and a white object
    frame[20:30, 20:30] = 255

    def toned(cdf):  # a sensor whose lightness distribution has this CDF
        prof = dict(PROFILE, noise_gain=[1.0] * 12, tone={'cdf_L': cdf.tolist()})
        return sensor_aug.apply(frame, prof, {0: res}, 1.0, np.random.default_rng(0), steps=('tone',)).astype(float)
    dark, bright = toned(lightness ** 0.3), toned(lightness ** 3)  # most of the dark sensor's pixels are dark
    assert np.array_equal(sensor_aug.apply(frame, dict(PROFILE, noise_gain=[1.0] * 12), {0: res}, 1.0,
                                           np.random.default_rng(0), steps=('tone',)), frame)  # no tone in the profile
    # the dataset's grey lands where each sensor's lightness distribution puts it
    assert dark[0, 0].mean() < 60 < bright[0, 0].mean() and bright[0, 0].mean() - dark[0, 0].mean() > 50
    assert 'dsB.rgb.json: NOT calibrated' in text  # 3 tiles: too few frames
    main(['--data', str(y), '--out', str(out), '--workers', '1'])
    assert 'dsA.rgb.json: exists, skipped' in capsys.readouterr().out

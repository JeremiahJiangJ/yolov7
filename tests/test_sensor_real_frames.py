# Sensor-profile augmentation on real footage (tests/data/real_frames, CC BY 3.0, see CREDITS.md there): the sensor is
# native video frames, the clean source the same footage downscaled x3. Calibration, the blur plan and apply() must
# bring the source's detail curve to the sensor's. Regression values recorded with the vendored sensor_aug VERSION 2.

from pathlib import Path

import cv2
import numpy as np
import pytest

from utils import sensor_aug

DATA = Path(__file__).parent / 'data' / 'real_frames'


@pytest.fixture(scope='module')
def real():
    sens = [cv2.imread(str(p)) for p in sorted(DATA.glob('sensor_*.jpg'))]
    src_files = sorted(DATA.glob('source_*.jpg'))
    assert len(sens) == len(src_files) == 8
    params = sensor_aug.calibrate([[str(p), None, None] for p in src_files])
    ex, ey, nx, ny = sensor_aug.edge_widths_xy(sens)
    profile = {'format': 'sensor_aug/3', 'sensor': 'nvarc2016', 'modality': 'rgb', 'edge_width_x': ex,
               'edge_width_y': ey, 'detail': sensor_aug.detail_curve(sens), 'noise_var': [None] * 12}
    return profile, params, [cv2.imread(str(p)) for p in src_files], (nx, ny)


def test_calibration_on_real_frames(real):
    _, par, _, _ = real
    assert par['format'] == 'sensor_aug_source/3' and par['version'] == sensor_aug.VERSION and par['n'] == 8
    for ax in ('sigma_x', 'sigma_y'):  # filled from the scale law: monotone in s (measured below 1 read too soft)
        assert all(a <= b + 1e-6 for a, b in zip(par[ax], par[ax][1:])), par[ax]
    assert par['sigma_measured']['x'][:3] == [None] * 3  # not measured at s < 1
    assert all(r is not None for r in par['detail'])  # 640x360 frames: a curve at every scale (>= 128 px at s=0.5)


def test_blur_plan_on_real_frames(real):
    prof, par, _, (nx, ny) = real
    assert nx >= 50 and ny >= 50
    bp = sensor_aug.blur_plan(prof, par, 1.0)
    assert abs(bp['detail'] - 0.86) < 0.1, bp  # regression value
    assert not bp['disagree'], bp  # the detail curve and the edge widths agree on this footage
    small, large = (sensor_aug.blur_plan(prof, par, s)['detail'] for s in (0.5, 1.6))
    assert small > bp['detail'] > large  # less blur to add where the pipeline's upscale already softens


@pytest.mark.parametrize('s', [0.5, 1.0])
def test_apply_matches_the_sensor_detail(real, s):
    prof, par, src, _ = real
    f = sensor_aug.DETAIL_F
    band = (f >= sensor_aug.DETAIL_BAND[0]) & (f <= sensor_aug.DETAIL_BAND[1])
    target = np.array(prof['detail'])[band]
    rms = lambda frames: float(np.sqrt(np.mean((np.array(sensor_aug.detail_curve(frames))[band] - target) ** 2)))
    warped = [sensor_aug._rescale(a, s, np.random.default_rng(i)) for i, a in enumerate(src)]
    out = [sensor_aug.apply(a, prof, {0: par}, s, np.random.default_rng(i), steps=('blur',), jitter=(1, 1))
           for i, a in enumerate(warped)]
    before, after = rms(warped), rms(out)
    assert before > 0.6 and after < 0.2, (before, after)  # recorded: 1.04 -> 0.075 (s 0.5), 0.83 -> 0.087 (s 1)

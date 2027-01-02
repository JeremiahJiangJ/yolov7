# tools/propose_weights.py: shares by purpose, simulated sources, --max-repeat caps, the fade schedule, and that the
# yaml it writes is accepted by training.

import subprocess
import sys

import numpy as np
import pytest
import yaml

from conftest import ROOT, SOURCES
from utils.mixed_data import MixedConfig, WeightSchedule, header_frames_per_sample, list_images

FRAMES = {'camA': 5919, 'camB': 40048, 'camC': 13071, 'D': 750, 'F': 287, 'sim': 35596}


def propose(data_path, *args, check=True):
    r = subprocess.run([sys.executable, str(ROOT / 'tools' / 'propose_weights.py'), '--data', str(data_path), *args],
                       capture_output=True, text=True, cwd=ROOT)
    if check:
        assert r.returncode == 0, r.stderr + r.stdout
    return r


def snippet(stdout):
    return yaml.safe_load(stdout.split('Proposed (merge into your data yaml):')[1].split('\nwrote ')[0])


@pytest.fixture
def counts_yaml(tmp_path):
    p = tmp_path / 'data.yaml'
    p.write_text(yaml.safe_dump({'nc': 1, 'names': ['o'], 'train_sources': [
        {'name': n, 'path': '/x', **({'val': '/x'} if n in ('camA', 'F') else {})} for n in FRAMES]}))
    return p


def frames_args():
    return ['--balance-by', 'samples', '--frames'] + [f'{k}={v}' for k, v in FRAMES.items()]


def weights(snip):
    return {s['name']: s['weight'] for s in snip['train_sources']}


def test_generalist_with_simulated_source_and_caps(counts_yaml):
    snip = snippet(propose(counts_yaml, '--purpose', 'generalist', '--simulated', 'sim', '--max-repeat', '300',
                           '--epochs', '100', *frames_args()).stdout)
    w = weights(snip)
    assert w['sim'] == 15 and abs(sum(w.values()) - 100) < 0.2  # the simulated source's fixed share, then the rest
    assert snip['epoch_size'] == sum(n for k, n in FRAMES.items() if k != 'sim')  # the real frames
    # uncapped sources: shares ~ sqrt(frames), the large ones leading
    per_sqrt = [w[k] / FRAMES[k] ** 0.5 for k in ('camA', 'camB', 'camC')]
    assert max(per_sqrt) / min(per_sqrt) < 1.01, per_sqrt
    # the small sources would repeat each frame more than --max-repeat at their sqrt share: held at (just under) the cap
    for k in ('D', 'F'):
        repeats = w[k] / 100 * snip['epoch_size'] * 100 / FRAMES[k]
        assert 280 <= repeats <= 300 and w[k] < np.mean(per_sqrt) * FRAMES[k] ** 0.5, (k, repeats)
    assert [s for s in snip['train_sources'] if s['name'] == 'sim'][0]['simulated'] is True


def test_caps_hold_after_rounding(counts_yaml):
    snip = snippet(propose(counts_yaml, '--purpose', 'generalist', '--simulated', 'sim', '--max-repeat', '300',
                           '--epochs', '100', '--sim-final', '0.08', *frames_args()).stdout)
    names = list(FRAMES)
    w = WeightSchedule(names, [weights(snip)[n] for n in names], snip['weight_schedule'], 100)
    samples = np.array([w(e) for e in range(100)]).sum(0) * snip['epoch_size']
    per_frame = samples / np.array([FRAMES[n] for n in names])
    assert per_frame.max() <= 300, dict(zip(names, per_frame.round()))


def test_sim_final_fades_simulation_and_sums_to_100(counts_yaml):
    snip = snippet(propose(counts_yaml, '--purpose', 'generalist', '--simulated', 'sim', '--max-repeat', '300',
                           '--epochs', '100', '--sim-final', '0.08', *frames_args()).stdout)
    final = snip['weight_schedule']['points'][0]
    assert final['progress'] == 0.6 and final['weights']['sim'] == 8
    assert abs(sum(weights(snip).values()) - 100) < 1e-6 and abs(sum(final['weights'].values()) - 100) < 1e-6
    assert final['weights']['D'] == weights(snip)['D'] and final['weights']['F'] == weights(snip)['F']  # capped: kept


def test_finetune_and_specialist(counts_yaml):
    ft = weights(snippet(propose(counts_yaml, '--purpose', 'finetune', '--target', 'camA', '--simulated', 'sim',
                                 *frames_args()).stdout))
    assert ft['camA'] == 80 and ft['sim'] == 4  # 5919 frames: 80% target; finetune sim share 4%
    sp = snippet(propose(counts_yaml, '--purpose', 'specialist', '--target', 'camB', '--simulated', 'sim',
                         *frames_args()).stdout)
    assert sp['weight_schedule']['points'][0]['weights']['camB'] == 90  # 40048 frames: 90% target at the end
    assert sp['weight_schedule']['points'][0]['weights']['sim'] == 4


@pytest.mark.parametrize('args, message', [
    (['--purpose', 'finetune'], 'needs --target'),
    (['--purpose', 'generalist', '--target', 'sim', '--simulated', 'sim'] + frames_args(), 'must be a real source'),
    (['--purpose', 'generalist', '--frames', 'camA=10'], '--balance-by samples'),
    (['--purpose', 'generalist', '--sim-final', '0.1', '--balance-by', 'samples', '--frames', 'camA=10'],
     'no source is simulated'),
])
def test_errors(counts_yaml, args, message):
    r = propose(counts_yaml, *args, check=False)
    assert r.returncode != 0 and message in r.stderr + r.stdout


def test_auto_target_is_a_real_source_with_a_val(counts_yaml):
    snip = snippet(propose(counts_yaml, '--purpose', 'generalist', '--simulated', 'sim', *frames_args()).stdout)
    assert [s['name'] for s in snip['train_sources'] if s.get('target')] == ['F']  # smallest real source with a val
    r = propose(counts_yaml, '--purpose', 'finetune', '--target', 'camB', *frames_args())
    assert 'WARNING: the target camB has no val' in r.stdout


def test_balance_by_frames_hits_the_requested_shares(sources, tmp_path):
    """With folders: frames balancing gives the requested shares of the frames loaded (simulated: 15% start)."""
    data = {'nc': 1, 'names': ['o'], 'resize': 'native', 'train_sources': [
        {'name': 'A', 'path': sources['A'], 'val': sources['A']}, {'name': 'B', 'path': sources['B']},
        {'name': 'C', 'path': sources['C'], 'simulated': True}]}
    p, out = tmp_path / 'd.yaml', tmp_path / 'out.yaml'
    p.write_text(yaml.safe_dump(data))
    propose(p, '--purpose', 'generalist', '--epochs', '10', '--out', str(out))
    written = yaml.safe_load(out.read_text())
    cfg = MixedConfig(written)  # training accepts the written yaml, simulated key included
    with open(ROOT / 'data' / 'hyp.scratch.tiny.yaml') as f:
        hyp = yaml.safe_load(f)
    fps = np.array(header_frames_per_sample(cfg, [list_images(s.path) for s in cfg.sources], hyp, 640))
    w = np.array([s.weight for s in cfg.sources], float)
    loaded = w * fps / (w * fps).sum()
    assert abs(loaded[2] - 0.15) < 0.01, loaded
    sq = np.sqrt([SOURCES['A'][2], SOURCES['B'][2]])  # real sources: square root of their frame counts
    assert np.allclose(loaded[:2] / loaded[:2].sum(), sq / sq.sum(), atol=0.01)


def test_measuring_keeps_label_caches_only_with_keep_cache(tmp_path):
    """--balance-by objects builds the sources' datasets: their label caches go on exit as after training, unless
    --keep-cache (then train.py --keep-cache with the same cache paths reads them instead of scanning again)."""
    from conftest import make_source
    data = {'nc': 1, 'names': ['o'], 'resize': 'native', 'train_sources': [
        {'name': n, 'path': make_source(tmp_path, n, (320, 320), (60, 60, 60), 6, seed=i), **({'val': '/x'} if i == 0
                                                                                              else {})}
        for i, n in enumerate(('A', 'B'))]}
    p = tmp_path / 'd.yaml'
    p.write_text(yaml.safe_dump(data))
    caches = lambda: sorted(tmp_path.rglob('*.cache'))  # noqa: E731
    for keep in (False, True):
        r = propose(p, '--purpose', 'generalist', '--epochs', '10', '--balance-by', 'objects', '--measure', '4',
                    *(['--keep-cache'] if keep else []))
        assert 'measuring objects per sample' in r.stdout
        assert len(caches()) == (2 if keep else 0), (keep, caches())
    # --train-cache-path: the caches are where train.py --train-cache-path puts them (<dir>/<source>.train.cache)
    for c in caches():
        c.unlink()
    propose(p, '--purpose', 'generalist', '--epochs', '10', '--balance-by', 'objects', '--measure', '4', '--keep-cache',
            '--train-cache-path', str(tmp_path / 'cc'))
    assert sorted(x.name for x in caches()) == ['A.train.cache', 'B.train.cache']
    assert all(x.parent == tmp_path / 'cc' for x in caches())


def test_object_compensation_power(tmp_path):
    """H11: omitted and 1 give the existing weights exactly; 0 the --balance-by samples weights; in between the
    dense : sparse weight ratio is (objects per sample ratio) ^ beta, so beta 0.5 is the geometric middle."""
    from conftest import make_source
    data = {'nc': 1, 'names': ['o'], 'resize': 'native', 'train_sources': [
        {'name': 'dense', 'path': make_source(tmp_path, 'dense', (320, 320), (60, 60, 60), 6, objects=8, seed=0,
                                              obj_px=(8, 16)), 'val': '/x'},
        {'name': 'sparse', 'path': make_source(tmp_path, 'sparse', (320, 320), (60, 60, 60), 6, objects=1, seed=1)}]}
    p = tmp_path / 'd.yaml'
    p.write_text(yaml.safe_dump(data))
    base = ['--purpose', 'generalist', '--epochs', '10', '--measure', '8']

    def weights(*args):
        out = tmp_path / 'out.yaml'
        r = propose(p, *base, *args, '--out', str(out))
        return {s['name']: s['weight'] for s in yaml.safe_load(out.read_text())['train_sources']}, r.stdout
    w_obj, out_obj = weights('--balance-by', 'objects')
    w1, out1 = weights('--balance-by', 'objects', '--object-compensation-power', '1')
    assert w1 == w_obj and out1 == out_obj  # explicit legacy value: identical weights and plan
    w0, _ = weights('--balance-by', 'objects', '--object-compensation-power', '0')
    assert w0 == weights('--balance-by', 'samples')[0]
    wh, out_h = weights('--balance-by', 'objects', '--object-compensation-power', '0.5')
    ratio = {k: w['dense'] / w['sparse'] for k, w in (('0', w0), ('0.5', wh), ('1', w1))}
    assert ratio['1'] < ratio['0.5'] < ratio['0'] and ratio['1'] < 0.5  # the sparse source gets more samples
    assert ratio['0.5'] / ratio['0'] == pytest.approx((ratio['1'] / ratio['0']) ** 0.5, rel=0.03)
    assert 'compensated to the power 0.5' in out_h
    for bad, msg in ((['--balance-by', 'objects', '--object-compensation-power', '1.5'], 'must be in [0, 1]'),
                     (['--balance-by', 'frames', '--object-compensation-power', '0.5'], 'goes with --balance-by')):
        r = propose(p, *base, *bad, check=False)
        assert r.returncode != 0 and msg in r.stderr


@pytest.fixture
def share_yaml(tmp_path):
    def make(**shares):
        p = tmp_path / 'share.yaml'
        p.write_text(yaml.safe_dump({'nc': 1, 'names': ['o'], 'train_sources': [
            {'name': n, 'path': '/x', **({'val': '/x'} if n == 'camA' else {}),
             **({'simulated': True} if n in ('sim', 'open') else {}), **shares.get(n, {})}
            for n in ('camA', 'camB', 'sim', 'open')]}))
        return p
    return make


SHARE_FRAMES = ['--balance-by', 'samples', '--frames', 'camA=5000', 'camB=20000', 'sim=30000', 'open=900000']


def test_own_share_is_fixed_and_the_rest_follows_sim_share(share_yaml):
    w = weights(snippet(propose(share_yaml(open={'share': 0.3}), '--purpose', 'generalist', '--target', 'camA',
                                '--sim-share', '0.1', *SHARE_FRAMES).stdout))
    assert w['open'] == 30 and w['sim'] == 10  # open: its own share; sim: --sim-share
    assert w['camA'] + w['camB'] == 60 and abs(w['camB'] / w['camA'] - 2) < 0.01  # square root of 20000 / 5000
    # without other simulated sources --sim-share has nothing to apply to
    r = propose(share_yaml(open={'share': 0.3}, sim={'share': 0.1}), '--purpose', 'generalist', '--target', 'camA',
                '--sim-share', '0.1', *SHARE_FRAMES, check=False)
    assert r.returncode != 0 and 'every simulated source has its own share' in r.stdout + r.stderr


def test_share_final_fades_one_source(share_yaml):
    snip = snippet(propose(share_yaml(open={'share': 0.3, 'share_final': 0.1}), '--purpose', 'generalist',
                           '--target', 'camA', '--sim-share', '0.1', *SHARE_FRAMES).stdout)
    final = snip['weight_schedule']['points'][0]['weights']
    assert weights(snip)['open'] == 30 and final['open'] == 10 and final['sim'] == 10  # sim: no --sim-final, kept
    assert abs(sum(final.values()) - 100) < 1e-6
    snip = snippet(propose(share_yaml(open={'share': 0.3}), '--purpose', 'generalist', '--target', 'camA',
                           '--sim-share', '0.1', '--sim-final', '0.05', *SHARE_FRAMES).stdout)
    final = snip['weight_schedule']['points'][0]['weights']
    assert final['open'] == 30 and final['sim'] == 5  # --sim-final fades only the sources without share:


def test_own_share_in_finetune_and_specialist(share_yaml):
    ft = weights(snippet(propose(share_yaml(open={'share': 0.05}), '--purpose', 'finetune', '--target', 'camA',
                                 *SHARE_FRAMES).stdout))
    assert ft['open'] == 5 and ft['sim'] == 4 and ft['camA'] == 80
    sp = snippet(propose(share_yaml(open={'share': 0.2, 'share_final': 0.05}), '--purpose', 'specialist',
                         '--target', 'camA', *SHARE_FRAMES).stdout)
    assert weights(sp)['open'] == 20 and sp['weight_schedule']['points'][0]['weights']['open'] == 5


@pytest.mark.parametrize('shares, message', [
    ({'camB': {'share': 0.2}}, 'is for simulated sources'),
    ({'open': {'share': 0.6}, 'sim': {'share': 0.5}}, 'must leave room for the real sources'),
    ({'open': {'share_final': 0.1}}, 'needs share:'),
    ({'open': {'share': 1.5}}, 'must be in [0, 1)'),
])
def test_share_errors(share_yaml, shares, message):
    r = propose(share_yaml(**shares), '--purpose', 'generalist', '--target', 'camA', *SHARE_FRAMES, check=False)
    assert r.returncode != 0 and message in r.stdout + r.stderr


def test_curated_source_counts_and_fingerprints(sources, curated, tmp_path):
    data = {'nc': 1, 'names': ['o'], 'resize': 'native', 'train_sources': [
        {'name': 'A', 'path': sources['A'], 'val': sources['A']},
        {'name': 'open', 'type': 'curated', 'root': curated, 'variant': 'bal50', 'modality': 'rgb',
         'simulated': True, 'share': 0.3, 'val': {'max_samples': 3}}]}
    p, out = tmp_path / 'd.yaml', tmp_path / 'out.yaml'
    p.write_text(yaml.safe_dump(data))
    r = propose(p, '--purpose', 'generalist', '--epochs', '10', '--balance-by', 'samples', '--out', str(out))
    assert 'open: 8 samples (bal50 train' in r.stdout
    written = yaml.safe_load(out.read_text())
    src = written['train_sources'][1]
    assert src['weight'] == 30 and src['fingerprint'].startswith('8:') and src['val']['fingerprint'].startswith('3:')
    cfg = MixedConfig(written)  # training accepts it, and checks the fingerprints when it selects
    from utils.curated import select
    assert select(cfg.sources[1].curated).fingerprint == src['fingerprint']
    assert select(cfg.sources[1].val).fingerprint == src['val']['fingerprint']


def test_measurement_stats():
    """Mean, sd, relative standard error (sd / sqrt(n) / mean) and its reading; unique primary frames, repeat rate,
    coverage; a zero mean leaves the relative error undefined. The brief's examples: mean 20, sd 5 over 64 samples is
    3.1%; mean 2, sd 6 is 37.5%."""
    import math
    sys.path.insert(0, str(ROOT))
    from utils.mixed_data import measurement_stats
    r = measurement_stats([1, 2, 3, 4], [0, 1, 1, 2], 10)
    assert r['mean'] == 2.5 and r['sd'] == pytest.approx(math.sqrt(5 / 3))
    assert r['rse'] == pytest.approx(math.sqrt(5 / 3) / 2 / 2.5)
    assert (r['unique_frames'], r['repeat_rate'], r['coverage']) == (3, 0.25, 0.3)
    z = measurement_stats([0, 0, 0], [0, 1, 2], 3)
    assert z['rse'] is None and z['reading'] == 'zero mean: undefined'
    assert 5 / 8 / 20 == pytest.approx(0.03125) and 6 / 8 / 2 == pytest.approx(0.375)  # sd / sqrt(64) / mean
    x = np.r_[np.full(32, 15.0), np.full(32, 25.0)]  # mean 20, sd ~5.04
    assert measurement_stats(x, range(64), 64)['reading'] == 'stable'
    y = np.r_[np.zeros(56), np.full(8, 16.0)]  # mean 2, sd ~5.3: ~33%
    assert measurement_stats(y, range(64), 64)['reading'] == 'check with a larger --measure'


def test_measure_report_and_seed(tmp_path):
    """--measure-report writes the uncertainty and prints it after the proposal, which stays as without it (same
    printout before the report, same yaml). --measure-seed: 0 is the default; another seed draws other samples,
    reproducibly. A larger --measure extends the same samples."""
    from conftest import make_source
    sys.path.insert(0, str(ROOT))
    data = {'nc': 1, 'names': ['o'], 'resize': 'native', 'train_sources': [
        {'name': 'dense', 'path': make_source(tmp_path, 'dense', (320, 320), (60, 60, 60), 6, objects=8, seed=0,
                                              obj_px=(8, 16)), 'val': '/x'},
        {'name': 'sparse', 'path': make_source(tmp_path, 'sparse', (320, 320), (60, 60, 60), 6, objects=1, seed=1)}]}
    p = tmp_path / 'd.yaml'
    p.write_text(yaml.safe_dump(data))
    base = ['--purpose', 'generalist', '--epochs', '10', '--balance-by', 'objects', '--measure', '16']

    def run(*args):
        out = tmp_path / 'out.yaml'
        r = propose(p, *base, *args, '--out', str(out))
        return r.stdout, yaml.safe_load(out.read_text())
    plain, y0 = run()
    rep = tmp_path / 'report.yaml'
    with_report, y1 = run('--measure-report', str(rep))
    assert y1 == y0 and with_report.startswith(plain.rsplit('\nwrote ', 1)[0])
    assert 'measurement uncertainty (16 samples per source and phase, seed 0' in with_report
    r = yaml.safe_load(rep.read_text())
    assert r['measure'] == 16 and r['measure_seed'] == 0 and set(r['sources']) == {'dense', 'sparse'}
    for ph in r['sources'].values():
        assert set(ph) == {'mosaic', 'clean'} and ph['mosaic']['samples'] == 16
        assert ph['mosaic']['rse'] is None or ph['mosaic']['rse'] > 0
    assert run('--measure-seed', '0') == (plain, y0)  # the default seed
    s1 = run('--measure-seed', '1', '--measure-report', str(rep))
    r1 = yaml.safe_load(rep.read_text())
    assert run('--measure-seed', '1', '--measure-report', str(rep))[1] == s1[1]  # reproducible
    assert yaml.safe_load(rep.read_text()) == r1
    assert r1['sources'] != r['sources']  # other samples

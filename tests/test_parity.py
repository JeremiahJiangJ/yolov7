# Parity with a baseline revision (PARITY_BASE, default 3ef5d82): unchanged commands and yamls must train the same
# model. The same deterministic CPU runs are made with the baseline's train.py (a git worktree) and with this
# checkout's, and compared exactly: every model / EMA tensor and the optimizer state (moments, step counts, learning
# rate and weight decay per parameter group) of every epoch checkpoint and of best.pt / last.pt, and results.txt,
# source_results.txt, fitness_smooth.txt and data_usage.txt (losses, metrics, fitness, samples and objects per source).
# Runs: a multi-source generalist (AdamW, val_policy geomean with weights, smoothing), fine-tuning from its stripped
# best.pt, the unstripped-checkpoint --weights path, and --resume from a mid-run checkpoint. Each also runs on this
# checkout with every new setting given explicitly at its legacy value. Skipped without git or the baseline commit.
# CPU only: GPU, DDP and full-scale runs are not covered here.

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from conftest import ROOT, make_source

pytestmark = pytest.mark.slow
BASE = os.environ.get('PARITY_BASE', '3ef5d82')
# every new setting at its legacy value (hyp keys); new flags are simply not passed
LEGACY_HYP = {'warmup_min_iters': 1000, 'weight_decay_scaling': 'effective_batch', 'weight_decay_reference_batch': 64}


@pytest.fixture(scope='module')
def base_root(tmp_path_factory):
    """A worktree of the baseline revision."""
    if shutil.which('git') is None:
        pytest.skip('git not available')
    if subprocess.run(['git', 'cat-file', '-e', f'{BASE}^{{commit}}'], cwd=ROOT).returncode:
        msg = f'baseline {BASE} not in this repository (a shallow clone? git fetch --unshallow)'
        if os.environ.get('CI'):  # CI must run the comparison, not skip it
            pytest.fail(msg)
        pytest.skip(msg)
    wt = tmp_path_factory.mktemp('parity') / 'base'
    subprocess.run(['git', 'worktree', 'add', '--detach', str(wt), BASE], cwd=ROOT, check=True, capture_output=True)
    yield wt
    subprocess.run(['git', 'worktree', 'remove', '--force', str(wt)], cwd=ROOT, capture_output=True)


@pytest.fixture(scope='module')
def fx(tmp_path_factory):
    root = tmp_path_factory.mktemp('parity_data')
    a = make_source(root, 'camA', (480, 360), (50, 50, 50), 6, seed=1)
    b = make_source(root, 'camB', (320, 320), (90, 90, 90), 6, seed=2)
    mixed = {'nc': 1, 'names': ['o'], 'resize': 'native', 'epoch_size': 12,
             'train_sources': [{'name': 'camA', 'path': a, 'val': a, 'weight': 60, 'target': True},
                               {'name': 'camB', 'path': b, 'val': b, 'weight': 40}],
             'val_policy': {'sources': ['camA', 'camB'], 'combine': 'geomean', 'weights': {'camA': 2, 'camB': 1},
                            'smooth': 2}}
    target = {'nc': 1, 'names': ['o'], 'train': b, 'val': b}
    mixed_s5 = {**mixed, 'epoch_size': 128, 'val_policy': {**mixed['val_policy'], 'smooth': 5}}  # 2 batches of 64
    with open(ROOT / 'data' / 'hyp.scratch.adamw.yaml') as f:
        hyp = yaml.safe_load(f)
    with open(ROOT / 'data' / 'hyp.finetune.adamw.yaml') as f:
        hyp_ft = yaml.safe_load(f)
    files = {'mixed': mixed, 'mixed_s5': mixed_s5, 'target': target, 'hyp': hyp, 'hyp_ft': hyp_ft,
             'hyp_legacy': {**hyp, **LEGACY_HYP}, 'hyp_ft_legacy': {**hyp_ft, **LEGACY_HYP}}
    paths = {}
    for k, d in files.items():
        paths[k] = root / f'{k}.yaml'
        paths[k].write_text(yaml.safe_dump(d, sort_keys=False))
    return root, paths


def run(code, root, name, *args):
    """train.py of `code` (a checkout), deterministic CPU settings; returns the run folder."""
    cmd = [sys.executable, 'train.py', '--device', 'cpu', '--workers', '0', '--seed', '0', '--batch-size', '4',
           '--img-size', '160', '160', '--project', str(root / 'runs'), '--name', name, '--exist-ok', *args]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=code, timeout=1800)
    assert r.returncode == 0, f'{code}: ' + r.stderr[-2500:]
    return root / 'runs' / name


def resume(code, run_dir):
    r = subprocess.run([sys.executable, 'train.py', '--resume', str(run_dir / 'weights' / 'last.pt')],
                       capture_output=True, text=True, cwd=code, timeout=1800)
    assert r.returncode == 0, f'{code}: ' + r.stderr[-2500:]
    return run_dir


def tensors(ckpt):
    """Every tensor and number a checkpoint holds that training produced (not paths, times or ids)."""
    import torch
    x = torch.load(ckpt, map_location='cpu', weights_only=False)
    out = {'epoch': x.get('epoch'), 'best_fitness': x.get('best_fitness'), 'updates': x.get('updates')}
    for k in ('model', 'ema'):
        if x.get(k) is not None:
            out.update({f'{k}.{n}': v for n, v in x[k].state_dict().items()})
    o = x.get('optimizer')
    if o is not None:
        for i, g in enumerate(o['param_groups']):
            out.update({f'opt.group{i}.{h}': g[h] for h in g if h != 'params'})
        for p, st in o['state'].items():
            out.update({f'opt.state{p}.{h}': v for h, v in st.items()})
    return out


def assert_same_ckpt(a, b):
    import torch
    ta, tb = tensors(a), tensors(b)
    assert ta.keys() == tb.keys(), (a, sorted(set(ta) ^ set(tb))[:10])
    for k in ta:
        x, y = ta[k], tb[k]
        same = torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y
        assert same, f'{a.name}: first mismatch at {k}'


TEXT = ('results.txt', 'source_results.txt', 'fitness_smooth.txt', 'data_usage.txt', 'final_test.txt')


def assert_same_run(base, new):
    for f in TEXT:
        if (base / f).exists() or (new / f).exists():
            assert (base / f).read_text() == (new / f).read_text(), f'{f} differs'
    wb, wn = base / 'weights', new / 'weights'
    names = sorted(p.name for p in wb.glob('*.pt') if p.name != 'init.pt')
    assert names == sorted(p.name for p in wn.glob('*.pt') if p.name != 'init.pt')
    assert 'best.pt' in names and 'last.pt' in names
    for n in names:
        assert_same_ckpt(wb / n, wn / n)


GENERALIST = ['--weights', '', '--cfg', 'cfg/training/yolov7-tiny.yaml', '--adam', '--epochs', '3',
              '--save-period', '1']


@pytest.fixture(scope='module')
def generalist(base_root, fx):
    """The generalist trained by the baseline and by this checkout (and with explicit legacy settings)."""
    root, p = fx
    out = {'base': run(base_root, root, 'gen_base', *GENERALIST, '--data', str(p['mixed']), '--hyp', str(p['hyp'])),
           'new': run(ROOT, root, 'gen_new', *GENERALIST, '--data', str(p['mixed']), '--hyp', str(p['hyp'])),
           'legacy': run(ROOT, root, 'gen_legacy', *GENERALIST, '--data', str(p['mixed']),
                         '--hyp', str(p['hyp_legacy']))}
    return out


def test_generalist_is_unchanged(generalist):
    assert_same_run(generalist['base'], generalist['new'])
    assert_same_run(generalist['base'], generalist['legacy'])


def test_finetune_from_the_generalist_is_unchanged(base_root, fx, generalist):
    root, p = fx
    start = root / 'gen_best.pt'
    shutil.copy2(generalist['base'] / 'weights' / 'best.pt', start)  # one common starting checkpoint
    args = ['--weights', str(start), '--adam', '--epochs', '2', '--save-period', '1', '--data', str(p['target'])]
    base = run(base_root, root, 'ft_base', *args, '--hyp', str(p['hyp_ft']))
    assert_same_run(base, run(ROOT, root, 'ft_new', *args, '--hyp', str(p['hyp_ft'])))
    assert_same_run(base, run(ROOT, root, 'ft_legacy', *args, '--hyp', str(p['hyp_ft_legacy'])))


def test_unstripped_weights_path_is_unchanged(base_root, fx, generalist):
    """--weights with a mid-run checkpoint (optimizer, epoch and EMA restored, as upstream)."""
    root, p = fx
    start = root / 'gen_epoch0.pt'
    shutil.copy2(generalist['base'] / 'weights' / 'epoch_000.pt', start)
    args = ['--weights', str(start), '--adam', '--epochs', '3', '--save-period', '1', '--data', str(p['target'])]
    base = run(base_root, root, 'uw_base', *args, '--hyp', str(p['hyp_ft']))
    assert_same_run(base, run(ROOT, root, 'uw_new', *args, '--hyp', str(p['hyp_ft'])))


def test_resume_is_unchanged(base_root, fx, generalist):
    """--resume from the generalist's epoch-0 checkpoint finishes the same run in both revisions."""
    root, p = fx
    dirs = {}
    for k, code in (('base', base_root), ('new', ROOT)):
        d = root / 'runs' / f'resume_{k}'
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(generalist['base'], d)
        w = d / 'weights'
        for f in w.glob('*.pt'):
            if f.name not in ('epoch_000.pt', 'init.pt'):
                f.unlink()
        shutil.copy2(w / 'epoch_000.pt', w / 'last.pt')
        (w / 'recent').mkdir(exist_ok=True)  # smoothing candidates as the interrupted run had them
        shutil.copy2(w / 'epoch_000.pt', w / 'recent' / 'epoch_000.pt')
        for f in TEXT:  # the run's text files as they were after epoch 0 (results.txt comes from the checkpoint)
            if (d / f).exists():
                lines = (d / f).read_text().splitlines(keepends=True)
                keep = {'source_results.txt': 1 + 3, 'fitness_smooth.txt': 0, 'data_usage.txt': None}.get(f)
                if f == 'data_usage.txt':
                    txt = (d / f).read_text()
                    (d / f).write_text(txt[:txt.index('epoch 1/')])
                elif keep is not None:
                    (d / f).write_text(''.join(lines[:keep]))
        (d / 'final_test.txt').unlink(missing_ok=True)
        opt = yaml.safe_load((d / 'opt.yaml').read_text())
        opt['save_dir'] = str(d)
        (d / 'opt.yaml').write_text(yaml.safe_dump(opt))
        dirs[k] = resume(code, d)
    assert_same_run(dirs['base'], dirs['new'])


def test_val_start_reports_and_changes_nothing(base_root, fx, generalist):
    """--val-start (H7): the run is identical to the baseline's without it; val_start.txt holds the starting weights'
    metrics (as test.py measures them) and, at the end, the selected best.pt against them."""
    root, p = fx
    gen = run(ROOT, root, 'gen_valstart', *GENERALIST, '--data', str(p['mixed']), '--hyp', str(p['hyp']),
              '--val-start')
    assert_same_run(generalist['base'], gen)
    txt = (gen / 'val_start.txt').read_text()
    assert '(none: random init)' in txt and '[geomean]' in txt and 'camA' in txt and 'end of run: ' in txt
    start = root / 'gen_best.pt'
    shutil.copy2(generalist['base'] / 'weights' / 'best.pt', start)
    args = ['--weights', str(start), '--adam', '--epochs', '2', '--save-period', '1', '--data', str(p['target']),
            '--hyp', str(p['hyp_ft'])]
    ft = run(ROOT, root, 'ft_valstart', *args, '--val-start')
    assert_same_run(run(base_root, root, 'ft_base2', *args), ft)
    assert 'end of run: best.pt = epoch' in (ft / 'val_start.txt').read_text()


def test_batch_64_workers_smoothing_5_is_unchanged(base_root, fx):
    """Accumulation 1 (batch 64: an optimizer update every batch), loader worker processes, smoothing 5 over 6
    epochs: the same run as the baseline's."""
    root, p = fx
    args = ['--weights', '', '--cfg', 'cfg/training/yolov7-tiny.yaml', '--adam', '--epochs', '6', '--data',
            str(p['mixed_s5']), '--hyp', str(p['hyp']), '--batch-size', '64', '--workers', '2']
    assert_same_run(run(base_root, root, 'b64_base', *args), run(ROOT, root, 'b64_new', *args))


def baseline_lrs(groups, base_lrs, last_epoch, lf, hyp, nb, nw, start_epoch, epochs, total_batch_size):
    """The learning rates of 3ef5d82's training loop, its code as it was (inline in train.py), on a real optimizer
    and LambdaLR: warmup interpolation per batch, one scheduler step per epoch."""
    import numpy as np
    import torch
    from torch.optim import lr_scheduler
    opt = torch.optim.AdamW([{'params': [torch.zeros(1, requires_grad=True)], **g} for g in groups])
    scheduler = lr_scheduler.LambdaLR(opt, lr_lambda=lf)
    scheduler.base_lrs = list(base_lrs)
    for x, g in zip(opt.param_groups, groups):
        x['lr'], x['initial_lr'] = g['lr'], g['initial_lr']
    scheduler.last_epoch = last_epoch
    nbs = 64
    out = []
    for epoch in range(start_epoch, epochs):
        for i in range(nb):
            ni = i + nb * epoch
            if ni <= nw:
                xi = [0, nw]  # x interp
                accumulate = max(1, np.interp(ni, xi, [1, nbs / total_batch_size]).round())  # noqa: F841
                for j, x in enumerate(opt.param_groups):
                    x['lr'] = np.interp(ni, xi, [hyp['warmup_bias_lr'] if j == 2 else 0.0, x['initial_lr'] * lf(epoch)])
                    if 'momentum' in x:
                        x['momentum'] = np.interp(ni, xi, [hyp['warmup_momentum'], hyp['momentum']])
            out.append([float(x['lr']) for x in opt.param_groups])
        scheduler.step()
    return np.asarray(out).T


@pytest.mark.parametrize('linear', [False, True])
@pytest.mark.parametrize('restored', [False, True])
def test_lr_code_matches_the_baseline_loop(linear, restored):
    """utils/train_settings.py (lr_lambda, warmup_step via lr_timeline: what train.py now runs) against 3ef5d82's
    inline loop, every group at every iteration of a 60-epoch run of 40 batches: through the 1000-iteration warmup
    floor, across its end, the scheduler after it, cosine and linear; fresh, and resumed at epoch 30 from restored
    groups whose initial_lr differs from the scheduler's base."""
    import numpy as np
    import torch
    sys.path.insert(0, str(ROOT))
    from utils.train_settings import lr_lambda, lr_timeline, warmup_iterations
    hyp = {'lr0': 0.001, 'lrf': 0.01, 'warmup_epochs': 3, 'warmup_bias_lr': 0.1, 'warmup_momentum': 0.8,
           'momentum': 0.937}
    nb, epochs, total = 40, 60, 128
    nw = warmup_iterations(hyp, nb, epochs)[0]
    assert nw == 1000
    lf = lr_lambda(hyp, epochs, linear)
    start = 30 if restored else 0
    opt = torch.optim.AdamW([{'params': [torch.zeros(1, requires_grad=True)]} for _ in range(3)], lr=hyp['lr0'],
                            betas=(hyp['momentum'], 0.999))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lf)
    if restored:  # as after optimizer.load_state_dict() of a checkpoint trained with lr0 0.01
        for g in opt.param_groups:
            g['initial_lr'], g['lr'] = 0.01, 0.01 * lf(start - 1)
    sched.last_epoch = start - 1
    groups = [{'lr': g['lr'], 'initial_lr': g['initial_lr']} for g in opt.param_groups]
    want = baseline_lrs(groups, sched.base_lrs, start - 1, lf, hyp, nb, nw, start, epochs, total)
    got = lr_timeline(opt, sched, lf, hyp, nb, nw, start, epochs, total)['lr']
    assert got.shape == want.shape == (3, (epochs - start) * nb)
    assert np.array_equal(got, want)
    if not restored:
        assert np.argmax(want[1]) <= 1000 and want[1, -1] < want[1, 1000] / 10  # warmup, then the schedule decays


def test_propose_weights_measure_is_unchanged(base_root, fx, tmp_path):
    """tools/propose_weights.py --balance-by objects --measure 64 (numeric measurement, the generalist proposal):
    the same printout and the same proposed yaml as the baseline's."""
    root, p = fx
    outs = {}
    for name, code in (('base', base_root), ('new', ROOT)):
        (tmp_path / name).mkdir()
        out = tmp_path / name / 'proposal.yaml'
        r = subprocess.run([sys.executable, 'tools/propose_weights.py', '--data', str(p['mixed']), '--purpose',
                            'generalist', '--epochs', '100', '--balance-by', 'objects', '--measure', '64', '--out',
                            str(out)], capture_output=True, text=True, cwd=code, timeout=900)
        assert r.returncode == 0, r.stderr[-2000:]
        outs[name] = (r.stdout.replace(str(out), 'OUT'), yaml.safe_load(out.read_text()))
    assert outs['new'] == outs['base']

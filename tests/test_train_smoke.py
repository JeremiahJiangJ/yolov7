# End to end on CPU: train.py with a multi-source yaml (schedule, simulated key, --close-mosaic, --save-period, NWD
# box loss) and with a plain yaml (P2 model, Wise-IoU v3, slide loss), test.py on the result, and seeded
# reproducibility. Tiny data and image size: this checks that everything runs and is wired together, not accuracy.

import os
import subprocess
import sys

import numpy as np
import pytest
import yaml

from conftest import ROOT, make_source

pytestmark = pytest.mark.slow


@pytest.fixture(scope='module')
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp('smoke')
    a = make_source(root, 'camA', (640, 480), (50, 50, 50), 8, seed=1)
    b = make_source(root, 'camB', (320, 320), (90, 90, 90), 8, seed=2)
    s = make_source(root, 'sim', (320, 240), (120, 120, 120), 8, seed=3)
    mixed = {'nc': 1, 'names': ['o'], 'resize': 'native', 'epoch_size': 16,
             'train_sources': [{'name': 'camA', 'path': a, 'val': a, 'target': True, 'weight': 50},
                               {'name': 'camB', 'path': b, 'val': b, 'weight': 30},
                               {'name': 'sim', 'path': s, 'weight': 20, 'simulated': True}],
             'weight_schedule': {'mode': 'linear', 'points': [{'progress': 0.5,
                                                               'weights': {'camA': 60, 'camB': 30, 'sim': 10}}]}}
    plain = {'nc': 1, 'names': ['o'], 'train': [a, b], 'val': a}
    with open(ROOT / 'data' / 'hyp.scratch.tiny.yaml') as f:
        hyp = yaml.safe_load(f)
    hyp_nwd = {**hyp, 'nwd': 0.5, 'nwd_assign': 0.5}  # the multi-source run also trains with NWD (loss, assignment)
    hyp_wiou = {**hyp, 'iou_loss': 'wiou', 'slide': 1}  # the plain runs with Wise-IoU v3 and slide loss
    paths = {}
    for name, d in (('mixed', mixed), ('plain', plain), ('hyp_nwd', hyp_nwd), ('hyp_wiou', hyp_wiou)):
        paths[name] = root / f'{name}.yaml'
        paths[name].write_text(yaml.safe_dump(d))
    return root, paths


def train(root, data_yaml, name, *extra, cfg='cfg/training/yolov7-tiny.yaml', epochs=2,
          hyp='data/hyp.scratch.tiny.yaml'):
    cmd = [sys.executable, 'train.py', '--weights', '', '--cfg', cfg, '--data', str(data_yaml),
           '--hyp', str(hyp), '--epochs', str(epochs), '--batch-size', '4', '--img-size', '160',
           '160', '--device', 'cpu', '--workers', '2', '--project', str(root / 'runs'), '--name', name, '--exist-ok',
           '--seed', '0', *extra]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return root / 'runs' / name, r.stdout + r.stderr


def same_weights(best, epoch_ckpt):
    """best.pt (stripped: model = the EMA, fp16) holds the same weights as an epoch_NNN.pt checkpoint's EMA."""
    import torch
    a = torch.load(best, map_location='cpu', weights_only=False)['model'].state_dict()
    b = torch.load(epoch_ckpt, map_location='cpu', weights_only=False)['ema'].state_dict()
    return a.keys() == b.keys() and all(torch.equal(a[k].half(), b[k].half()) for k in a)


def fitness_by_epoch(run, column):
    """{epoch: fitness} from source_results.txt rows whose source column is `column` (e.g. '[geomean]')."""
    rows = [ln.split() for ln in (run / 'source_results.txt').read_text().splitlines()[1:]]
    return {int(r[0].split('/')[0]): float(r[-1]) for r in rows if r[1] == column}


def test_train_mixed_then_test(data):
    root, paths = data
    run, log = train(root, paths['mixed'], 'mixed', '--close-mosaic', '1', '--save-period', '1', epochs=3,
                     hyp=paths['hyp_nwd'])
    w = run / 'weights'
    assert (w / 'last.pt').exists() and (w / 'best.pt').exists()
    assert (w / 'epoch_001.pt').exists()  # --save-period 1 (upstream saves epoch 0 and the last 5 anyway)
    assert len((run / 'results.txt').read_text().splitlines()) == 3
    assert (run / 'data_plan.txt').exists() and 'source_results.txt' in {p.name for p in run.iterdir()}
    assert 'Closing mosaic' in log and 'mixed sources from epoch' in log
    # plots of the final model, drawn when the run ends (the last files written; the PR / F1 curves need at least one
    # true positive, which this tiny model does not have), none left half-moved
    assert (run / 'confusion_matrix.png').exists() and (run / 'test_batch0_pred.jpg').exists()
    assert 'curves: ' in log and not (run / '.curves_tmp').exists() and not (run / 'plots').exists()
    # bookkeeping: the data yaml as used, per-epoch timings, the session summary
    saved = (run / 'data.yaml').read_text()
    assert saved.startswith(f'# copy of {paths["mixed"].resolve()}') and saved.split('\n', 1)[1] == \
        paths['mixed'].read_text()
    times = (run / 'epoch_times.txt').read_text().splitlines()
    assert times[0].split() == ['epoch', 'train_min', 'val_min', 'save_min', 'total_min', 'cum_h'] and len(times) == 4
    info = yaml.safe_load((run / 'run_info.yaml').read_text())
    sess = info['sessions'][-1]
    assert sess['status'] == 'finished' and sess['epochs_done'] == 3 and sess['epochs'] == '0-2' and sess['end']
    assert sess['wall_hours'] >= sess['hours'] > 0 and info['total_hours'] == sess['hours']
    r = subprocess.run([sys.executable, 'test.py', '--weights', str(w / 'last.pt'), '--data', str(paths['mixed']),
                        '--img-size', '160', '--batch-size', '4', '--device', 'cpu', '--task', 'val',
                        '--project', str(root / 'runs'), '--name', 'test', '--exist-ok'],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def test_val_policy_fitness_from_several_sources(data):
    """val_policy: fitness from camA's and camB's val sets (the target sim has none), geomean with weights, and pooled;
    each source's fitness and the combined row in source_results.txt, the combined metrics in results.txt."""
    root, paths = data
    base = yaml.safe_load(paths['mixed'].read_text())
    base.pop('weight_schedule')
    base['train_sources'][0].pop('target')
    base['train_sources'][2]['target'] = True  # sim: a target without a val of its own
    for combine, extra in (('geomean', {'weights': {'camA': 3, 'camB': 1}}), ('pooled', {})):
        d = {**base, 'val_policy': {'sources': ['camA', 'camB'], 'combine': combine, **extra}}
        p = root / f'policy_{combine}.yaml'
        p.write_text(yaml.safe_dump(d))
        run, log = train(root, p, f'policy_{combine}', epochs=3 if combine == 'geomean' else 1)
        assert f'fitness = {combine} of camA (8 images' in log and f'({combine} of camA ' in log, log[-3000:]
        rows = [ln.split() for ln in (run / 'source_results.txt').read_text().splitlines()]
        assert rows[0][-1] == 'fitness' and [r[1] for r in rows[1:4]] == ['camA', 'camB', f'[{combine}]']
        assert all(r[-1] != '-' for r in rows[1:])
        if combine == 'geomean':
            # each epoch's combined row is the weighted geomean of its per-source rows (weights 3:1)
            from utils.metrics import combine_fitness
            fa, fb, fg = (fitness_by_epoch(run, c) for c in ('camA', 'camB', '[geomean]'))
            for e in range(3):
                assert fg[e] == pytest.approx(combine_fitness([fa[e], fb[e]], [0.75, 0.25], 'geomean'), rel=2e-3,
                                              abs=1e-12), (e, fa, fb, fg)
            # best.pt (no smoothing): the epoch with the highest combined fitness (the later one on a tie, as
            # upstream), the very weights saved at that epoch
            best_e = max(e for e in fg if fg[e] == max(fg.values()))
            assert len(set(fg.values())) > 1, fg  # epochs that differ, or any epoch would pass
            assert same_weights(run / 'weights' / 'best.pt', run / 'weights' / f'epoch_{best_e:03d}.pt'), fg
        assert len((run / 'results.txt').read_text().splitlines()) == (3 if combine == 'geomean' else 1)
        # final-model plots: one folder per fitness source
        assert all((run / 'plots' / n / 'confusion_matrix.png').exists() for n in ('camA', 'camB'))
        assert not (run / '.curves_tmp').exists()
    # fitness smoothing (val_policy smooth: 2) with --close-mosaic 1: windows 0-1 and the close-mosaic epoch 2 alone
    d = {**base, 'val_policy': {'sources': ['camA', 'camB'], 'smooth': 2}}
    p = root / 'policy_smooth.yaml'
    p.write_text(yaml.safe_dump(d))
    run, log = train(root, p, 'policy_smooth', '--close-mosaic', '1', '--val-batch-size', '3', '--val-workers', '1',
                     epochs=3)
    assert 'batch size 3, 1 workers per val loader' in log
    assert 'best.pt = the best epoch of the best window of 2 validated epochs' in log
    assert 'shorter than the window (2)' in log
    rows = [ln.split() for ln in (run / 'fitness_smooth.txt').read_text().splitlines()]
    assert [r[1] for r in rows[1:]] == ['0-1', '2-2'], rows  # 1-2 spans the switch: no window
    # best.pt: the best window by mean fitness (the earlier one on a tie), then its best epoch, from the per-epoch
    # combined fitness; the very weights saved at that epoch
    f = fitness_by_epoch(run, '[mean]')
    windows = [(0, 1), (2, 2)]
    means = [np.mean([f[e] for e in range(a, b + 1)]) for a, b in windows]
    a, b = windows[int(np.argmax(means))]
    picks = [e for e in range(a, b + 1) if f[e] >= max(f[x] for x in range(a, b + 1)) - 1e-9]
    pick = int(rows[-1][3])
    assert pick in picks, (f, means, pick)
    w = run / 'weights'
    assert same_weights(w / 'best.pt', w / f'epoch_{pick:03d}.pt') and not (w / 'recent').exists()
    import torch
    assert torch.load(run / 'weights' / 'last.pt', map_location='cpu', weights_only=False)['epoch'] == -1  # stripped


def test_train_plain_p2_wiou_slide_is_reproducible(data):
    root, paths = data
    runs = [train(root, paths['plain'], f'plain{i}', cfg='cfg/training/yolov7-tiny-p2.yaml', hyp=paths['hyp_wiou'])[0]
            for i in range(2)]
    a, b = [(r / 'results.txt').read_text() for r in runs]
    assert a == b  # same seed, same CPU: identical losses and metrics


def test_curated_pretrain_then_transfer_head_finetune(data, curated):
    """Pretraining on a curated source (nc 6, only class 0 present) with a weight-0 camera source whose val is only
    reported, test.py on the curated val, then a 1-class fine-tune from it with --transfer-head --class-map."""
    root, paths = data
    a = str(root / 'camA' / 'images')
    pre = {'nc': 6, 'names': ['vehicle', 'b', 'c', 'd', 'e', 'f'], 'resize': 'native', 'epoch_size': 12,
           'train_sources': [{'name': 'open', 'type': 'curated', 'root': curated, 'variant': 'dedup',
                              'modality': 'rgb', 'weight': 100, 'target': True, 'simulated': True,
                              'val': {'max_samples': 3}, 'test': True},
                             {'name': 'camA', 'path': a, 'val': a, 'weight': 0, 'test': a},
                             {'name': 'broken', 'path': a, 'weight': 0, 'test': str(root / 'no_such_dir')}]}
    p = root / 'pre.yaml'
    p.write_text(yaml.safe_dump(pre))
    run, log = train(root, p, 'pre')
    assert 'curated: 11 samples' in log
    assert 'camA' in (run / 'source_results.txt').read_text()  # weight 0: never sampled, val still reported
    final = (run / 'final_test.txt').read_text()  # after training, on best.pt; a failing test set does not fail it
    rows = {ln.split()[0]: ln.split()[1:] for ln in final.splitlines()[2:5]}
    assert rows['open'][:2] == ['3', '6'] and rows['camA'][0] == '8' and rows['broken'][0] == 'FAILED:', final
    assert 'dedup_noleak test' in final and 'final_test' not in (run / 'results.txt').read_text()
    assert len((run / 'results.txt').read_text().splitlines()) == 2  # the 2 epochs only
    r = subprocess.run([sys.executable, 'test.py', '--weights', str(run / 'weights' / 'last.pt'), '--data', str(p),
                        '--img-size', '160', '--batch-size', '4', '--device', 'cpu', '--task', 'val', '--source',
                        'open', '--project', str(root / 'runs'), '--name', 'test_open', '--exist-ok'],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    r = subprocess.run([sys.executable, 'test.py', '--weights', str(run / 'weights' / 'last.pt'), '--data', str(p),
                        '--img-size', '160', '--batch-size', '4', '--device', 'cpu', '--task', 'test', '--source',
                        'open', '--project', str(root / 'runs'), '--name', 'test_open_t', '--exist-ok'],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0 and 'dedup_noleak test' in r.stdout + r.stderr, r.stdout[-3000:] + r.stderr[-3000:]
    ft = {'nc': 1, 'names': ['o'], 'train': a, 'val': a}
    f = root / 'ft.yaml'
    f.write_text(yaml.safe_dump(ft))
    cmd_weights = ['--weights', str(run / 'weights' / 'last.pt')]
    _, log = train(root, f, 'ft', *cmd_weights, '--transfer-head', '--class-map', 'vehicle=o', epochs=1)
    assert 'classes copied: vehicle -> o' in log


def test_weights_saved_before_validation_survive_a_crash(data):
    """A run killed during its final validation (the OOM killer: no exception handler runs) keeps the final epoch's
    weights; --resume then has nothing left to train and finishes."""
    root, paths = data
    run = root / 'runs' / 'crash'
    args = ['train.py', '--weights', '', '--cfg', 'cfg/training/yolov7-tiny.yaml', '--data', str(paths['plain']),
            '--hyp', 'data/hyp.scratch.tiny.yaml', '--epochs', '1', '--batch-size', '4', '--img-size', '160', '160',
            '--device', 'cpu', '--workers', '0', '--project', str(root / 'runs'), '--name', 'crash', '--exist-ok',
            '--seed', '0']
    kill = ("import os, runpy, sys, test; test.test = lambda *a, **k: os._exit(137); "
            f"sys.argv = {args!r}; runpy.run_path('train.py', run_name='__main__')")
    r = subprocess.run([sys.executable, '-c', kill], capture_output=True, text=True, cwd=ROOT, timeout=1200)
    assert r.returncode == 137, r.stdout[-3000:] + r.stderr[-3000:]
    import torch
    ck = torch.load(run / 'weights' / 'last.pt', map_location='cpu', weights_only=False)
    assert ck['epoch'] == 0 and ck['optimizer'] is not None  # the final epoch's weights, saved before validating
    r = subprocess.run([sys.executable, 'train.py', '--resume', str(run / 'weights' / 'last.pt')],
                       capture_output=True, text=True, cwd=ROOT, timeout=1200)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert 'every epoch is already trained' in r.stdout + r.stderr
    # a backup job resuming the finished run (in case of a walltime limit) exits cleanly
    r = subprocess.run([sys.executable, 'train.py', '--resume', str(run / 'weights' / 'last.pt')],
                       capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0 and 'this run already finished' in r.stdout + r.stderr, r.stdout[-2000:] + r.stderr[-2000:]


def test_patience_early_stop_finishes_the_run(data):
    """--patience stops early and the run still ends normally (best.pt / last.pt stripped, run_info.yaml says so)."""
    root, paths = data
    run, log = train(root, paths['plain'], 'patience', '--patience', '1', epochs=4)
    assert 'Early stopping at epoch' in log
    info = yaml.safe_load((run / 'run_info.yaml').read_text())
    assert info['sessions'][-1]['status'] == 'early-stopped' and info['sessions'][-1]['epochs_done'] < 4
    assert (run / 'data.yaml').exists() and (run / 'weights' / 'last.pt').exists()
    assert (run / 'confusion_matrix.png').exists()  # plots of best.pt even though the final epoch never came


def test_val_labels_outside_the_model_classes(data, tmp_path):
    """A val set labelled with more classes than the model (e.g. 6-class sensor val sets for a 1-class pretraining):
    stopped before training, since those objects could never be detected and would silently lower mAP; with
    --single-cls every class is one and it trains."""
    import shutil
    root, paths = data
    six = tmp_path / 'six'
    shutil.copytree(root / 'camB', six)
    for f in (six / 'labels_upright').glob('*.txt'):  # classes 0-5 as in the sensor val sets
        f.write_text(''.join(f'{i % 6} ' + ' '.join(ln.split()[1:]) + '\n'
                             for i, ln in enumerate(f.read_text().splitlines())) + '5 0.5 0.5 0.1 0.1\n')
    d = yaml.safe_load(paths['mixed'].read_text())
    d.pop('weight_schedule')  # a 1-epoch run
    d['train_sources'][1]['val'] = str(six / 'images')
    p = tmp_path / 'six.yaml'
    p.write_text(yaml.safe_dump(d))
    cmd = [sys.executable, 'train.py', '--weights', '', '--cfg', 'cfg/training/yolov7-tiny.yaml', '--data', str(p),
           '--hyp', 'data/hyp.scratch.tiny.yaml', '--epochs', '1', '--batch-size', '4', '--img-size', '160', '160',
           '--device', 'cpu', '--workers', '0', '--project', str(tmp_path / 'runs'), '--name', 'six', '--exist-ok']
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode != 0 and 'val[camB]: label class 5 but the model has nc=1' in r.stdout + r.stderr
    assert not (tmp_path / 'runs' / 'six' / 'weights' / 'last.pt').exists()  # before any training
    r = subprocess.run(cmd + ['--single-cls'], capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def test_best_curves_pooled_and_written_last(tmp_path, monkeypatch):
    """best_curves(): with val_policy, per-source plots and the run folder's curves over all fitness sources'
    detections together; everything moved into place with PR_curve.png last (it marks a finished run)."""
    import os
    import types
    sys.path.insert(0, str(ROOT))
    import train as T
    from utils.metrics import ap_per_class
    rng = np.random.default_rng(0)

    def fake_test(data, save_dir, stats_out, plots, **kw):  # detections with true positives
        assert plots
        (save_dir / 'confusion_matrix.png').write_bytes(b'png')
        n = 50
        tp = np.repeat((rng.random((n, 1)) < 0.7), 10, 1)
        stats = [tp, rng.random(n), np.zeros(n), np.zeros(40), np.ones(n), np.ones(40)]
        ap_per_class(*stats[:4], plot=True, save_dir=save_dir, names={0: 'o'})  # as test.test draws its curves
        stats_out.append(stats)
    moved = []
    real_replace = os.replace
    monkeypatch.setattr(T.test, 'test', fake_test)
    monkeypatch.setattr(T, 'attempt_load', lambda *a, **k: types.SimpleNamespace(names=['o']))
    monkeypatch.setattr(T.os, 'replace', lambda a, b: moved.append(str(b)) or real_replace(a, b))
    opt = types.SimpleNamespace(single_cls=False, v5_metric=False)
    T.best_curves([('camA', None), ('camB', None)], None, {}, 'best.pt', tmp_path, 160, 4, opt, 'cpu')
    assert all((tmp_path / 'plots' / n / f).exists() for n in ('camA', 'camB')
               for f in ('PR_curve.png', 'F1_curve.png', 'confusion_matrix.png'))
    assert (tmp_path / 'PR_curve.png').exists() and (tmp_path / 'F1_curve.png').exists()  # pooled
    assert moved[-1] == str(tmp_path / 'PR_curve.png') and not (tmp_path / '.curves_tmp').exists()


def test_start_evaluation_reports_the_policy_fitness_and_restores_rng(tmp_path, monkeypatch):
    """--val-start: per-source rows and the combined fitness as an epoch's validation computes them; random states
    restored (validation drawing random numbers must not shift training's), the model itself untouched."""
    import random
    import types
    import torch
    sys.path.insert(0, str(ROOT))
    import train as T
    from utils.mixed_data import ValPolicy
    scores = {'camA': (0.5, 0.4, 0.3, 0.2), 'camB': (0.9, 0.8, 0.6, 0.4)}

    def fake_test(dataloader, model, **kw):
        random.random(), np.random.rand(), torch.rand(1)  # validation may draw random numbers
        assert model is not net  # a copy is evaluated
        return (*scores[dataloader.name], 0, 0, 0), np.zeros(1), None, []
    monkeypatch.setattr(T.test, 'test', fake_test)
    net = torch.nn.Linear(1, 1)
    random.seed(1), np.random.seed(1), torch.manual_seed(1)
    want = (random.random(), np.random.rand(), torch.rand(1))
    random.seed(1), np.random.seed(1), torch.manual_seed(1)
    opt = types.SimpleNamespace(fitness_metric_weights=[0, 0, 0.9, 0.1], fitness_area_weights=None)
    policy = ValPolicy(['camA', 'camB'], 'geomean', {'camA': 2, 'camB': 1})
    class Loader(list):  # len(): batches; .dataset: images; .name: which scores
        def __init__(self, name):
            super().__init__([0])
            self.name, self.dataset = name, [0] * 5
    loaders = [(n, Loader(n)) for n in ('camA', 'camB')]
    fi = T.start_evaluation(net, policy, [(n, L) for n, L in loaders], None, 1, opt, {}, tmp_path, 'w.pt')
    assert (random.random(), np.random.rand(), torch.rand(1)) == want
    fa, fb = 0.9 * 0.3 + 0.1 * 0.2, 0.9 * 0.6 + 0.1 * 0.4
    assert fi == pytest.approx(fa ** (2 / 3) * fb ** (1 / 3))
    rows = {ln.split()[0]: [float(x) for x in ln.split()[1:]] for ln in (tmp_path / 'val_start.txt').read_text()
            .splitlines()[2:] if ln.strip()}
    assert rows['camA'] == pytest.approx([*scores['camA'], fa], abs=1e-4)
    assert rows['[geomean]'][-1] == pytest.approx(fi, abs=1e-4)


def test_warmup_iterations():
    """H1: upstream's max(round(warmup_epochs x batches), 1000) without the new keys; the floor and the cap when
    given; no warmup with warmup_epochs 0 and warmup_min_iters 0."""
    sys.path.insert(0, str(ROOT))
    from train import warmup_iterations as w
    assert w({'warmup_epochs': 3}, 40, 100) == 1000 and w({'warmup_epochs': 3}, 391, 100) == 1173
    assert w({'warmup_epochs': 0}, 40, 100) == 1000  # upstream: the floor even with warmup_epochs 0
    assert w({'warmup_epochs': 3, 'warmup_min_iters': 1000}, 40, 100) == 1000  # explicit legacy value
    assert w({'warmup_epochs': 3, 'warmup_min_iters': 0}, 40, 100) == 120
    assert w({'warmup_epochs': 0, 'warmup_min_iters': 0}, 40, 100) == 0
    assert w({'warmup_epochs': 3, 'warmup_max_fraction': 0.1}, 40, 100) == 400  # floor 1000 cut to 10% of 4000
    assert w({'warmup_epochs': 3, 'warmup_min_iters': 0, 'warmup_max_fraction': 0.1}, 391, 100) == 1173
    assert w({'warmup_epochs': 3, 'warmup_max_fraction': 0}, 1, 1) == 0  # one-step run: no division by zero
    with pytest.raises(AssertionError, match='warmup_max_fraction'):
        w({'warmup_epochs': 3, 'warmup_max_fraction': 1.5}, 40, 100)


def logged_lrs(run):
    """{group: [lr of each epoch's last batch]} from TensorBoard (x/lr0: no-decay weights, lr1: decayed, lr2: biases)."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    ea = EventAccumulator(str(run))
    ea.Reload()
    return {g: [e.value for e in ea.Scalars(f'x/lr{g}')] for g in range(3)}


def test_warmup_lr_first_transition_last(data, tmp_path):
    """The learning rate each group gets with warmup_min_iters 0 and 1 warmup epoch: rising during warmup (biases
    from warmup_bias_lr), then the cosine schedule, for every group; and the legacy floor still holding a 3-epoch run
    in warmup."""
    import math
    root, paths = data
    hyp = yaml.safe_load((ROOT / 'data' / 'hyp.scratch.tiny.yaml').read_text())
    hyp.update(warmup_epochs=1, warmup_min_iters=0, warmup_bias_lr=0.1)
    hp = tmp_path / 'hyp_w.yaml'
    hp.write_text(yaml.safe_dump(hyp))
    run, log = train(root, paths['mixed'], 'warm', epochs=3, hyp=hp)  # epoch_size 16, batch 4: 4 batches an epoch
    nb, lr0, lrf, E = 4, hyp['lr0'], hyp['lrf'], 3
    assert '4 iterations = 1.00 epochs of 4 batches' in log
    lf = lambda x: ((1 - math.cos(x * math.pi / E)) / 2) * (lrf - 1) + 1  # noqa: E731 (one_cycle)
    lr = logged_lrs(run)
    ni = nb - 1  # epoch 0's last batch, inside warmup: interpolated from the start values to lr0 * lf(0)
    for g in range(3):
        start = 0.1 if g == 2 else 0.0
        assert lr[g][0] == pytest.approx(start + ni / nb * (lr0 * lf(0) - start), rel=1e-5), g
        # transition: warmup ends at epoch 1's first batch with lr0 * lf(1), kept to the epoch's end; then the
        # scheduler's value set at the previous epoch's end (lr0 * lf(epoch - 1), upstream's one-epoch lag)
        assert lr[g][1] == pytest.approx(lr0 * lf(1), rel=1e-5) and lr[g][2] == pytest.approx(lr0 * lf(1), rel=1e-5)
    legacy, log = train(root, paths['mixed'], 'warm_legacy', epochs=3)
    assert 'raised to the warmup_min_iters floor' in log
    lr = logged_lrs(legacy)
    assert lr[1][2] == pytest.approx((3 * nb - 1) / 1000 * lr0 * lf(2), rel=1e-5)  # still warming up: 11 of 1000


def test_effective_weight_decay():
    """H2: upstream's scaling by default (batch 128, accumulate 1: 0.05 -> 0.10), the same with the explicit legacy
    keys, fixed when asked. Global batch 16 / 64 accumulate to 64, so the scaling only shows above 64."""
    sys.path.insert(0, str(ROOT))
    from train import effective_weight_decay as e
    acc = lambda b: max(round(64 / b), 1)  # noqa: E731 (train.py's accumulation)
    for b, want in ((16, 0.05), (64, 0.05), (128, 0.10), (256, 0.20)):
        old = 0.05
        old *= b * acc(b) / 64  # upstream's expression
        assert e({'weight_decay': 0.05}, b, acc(b))[0] == old == pytest.approx(want)
        assert e({'weight_decay': 0.05, 'weight_decay_scaling': 'effective_batch',
                  'weight_decay_reference_batch': 64}, b, acc(b))[0] == old
        assert e({'weight_decay': 0.05, 'weight_decay_scaling': 'fixed'}, b, acc(b))[0] == 0.05
    assert e({'weight_decay': 0.05, 'weight_decay_reference_batch': 128}, 128, 1)[0] == 0.05
    with pytest.raises(AssertionError, match='weight_decay_scaling'):
        e({'weight_decay': 0.05, 'weight_decay_scaling': 'linear'}, 128, 1)


def test_weight_decay_scaling_in_the_optimizer(data, tmp_path):
    """The decayed group's weight decay in the optimizer: fixed, and effective_batch with another reference batch
    (batch 4 accumulates 16 to 64: x 2 with reference 32); the other groups stay at 0."""
    import torch
    root, paths = data
    hyp = yaml.safe_load((ROOT / 'data' / 'hyp.scratch.adamw.yaml').read_text())
    for name, extra, want in (('wd_fixed', {'weight_decay_scaling': 'fixed'}, 0.05),
                              ('wd_ref32', {'weight_decay_reference_batch': 32}, 0.10)):
        hp = tmp_path / f'{name}.yaml'
        hp.write_text(yaml.safe_dump({**hyp, **extra}))
        run, _ = train(root, paths['plain'], name, '--adam', '--save-period', '1', epochs=1, hyp=hp)
        g = torch.load(run / 'weights' / 'epoch_000.pt', map_location='cpu', weights_only=False)['optimizer']
        assert [x['weight_decay'] for x in g['param_groups']] == [0.0, pytest.approx(want), 0.0], name


def test_fresh_start_from_a_mid_run_checkpoint(data, tmp_path):
    """H3: --weights with an unstripped checkpoint restores its training state, with a warning (as upstream);
    --fresh-start trains exactly as from the same checkpoint stripped (its EMA weights, fresh optimizer, EMA, epoch 0).
    --resume with --fresh-start is refused."""
    import shutil
    import torch
    sys.path.insert(0, str(ROOT))
    from utils.general import strip_optimizer
    root, paths = data
    src, _ = train(root, paths['plain'], 'fs_src', '--save-period', '1', epochs=2)
    mid = tmp_path / 'mid.pt'
    shutil.copy2(src / 'weights' / 'epoch_000.pt', mid)
    stripped = tmp_path / 'stripped.pt'
    strip_optimizer(str(mid), str(stripped))
    w = ['--weights', str(mid), '--cfg', '']
    _, log = train(root, paths['plain'], 'fs_restore', *w, '--save-period', '1', epochs=2)
    assert 'is a mid-run checkpoint (epoch 0, not stripped)' in log and '--fresh-start' in log
    fresh, log = train(root, paths['plain'], 'fs_fresh', *w, '--fresh-start', '--save-period', '1', epochs=2)
    assert 'loaded its EMA weights only' in log
    ref, _ = train(root, paths['plain'], 'fs_ref', '--weights', str(stripped), '--cfg', '', '--save-period', '1',
                   epochs=2)
    assert (fresh / 'results.txt').read_text() == (ref / 'results.txt').read_text()
    assert len((fresh / 'results.txt').read_text().splitlines()) == 2  # epochs 0 and 1 trained, not 1 only
    for f in ('epoch_000.pt', 'epoch_001.pt', 'last.pt'):
        a = torch.load(fresh / 'weights' / f, map_location='cpu', weights_only=False)
        b = torch.load(ref / 'weights' / f, map_location='cpu', weights_only=False)
        for k in ('model', 'ema'):
            if a.get(k) is not None:
                sa, sb = a[k].state_dict(), b[k].state_dict()
                assert all(torch.equal(sa[n], sb[n]) for n in sa), (f, k)
    r = subprocess.run([sys.executable, 'train.py', '--resume', str(src / 'weights' / 'last.pt'), '--fresh-start'],
                       capture_output=True, text=True, cwd=ROOT, timeout=300)
    assert r.returncode != 0 and '--fresh-start goes with --weights' in r.stderr


def simulate_patience(scores, k, patience, after_window):
    """The training loop's smoothing and --patience bookkeeping on a sequence of epoch fitness values: the epoch
    it stops at (None: ran to the end) and the best.pt epoch at that point."""
    sys.path.insert(0, str(ROOT))
    from train import patience_stop
    from utils.metrics import FitnessSmoother
    sm, best_epoch = FitnessSmoother(k), -1
    for epoch, fi in enumerate(scores):
        w = sm.update(epoch, fi)
        if w and w['improved']:
            best_epoch = epoch
        if patience_stop(epoch, best_epoch, patience, sm, after_window):
            return epoch, (sm.best or {}).get('pick')
    return None, (sm.best or {}).get('pick')


def test_patience_after_the_first_smoothing_window():
    """smooth 5, patience 3: upstream's rule stops a steadily improving run at epoch 2, before any window (no best.pt);
    with --patience-after-window the first window (epochs 0-4) sets the baseline and three non-improving windows stop
    it at epoch 7, with best.pt = epoch 4."""
    up = [0.1, 0.2, 0.3, 0.4, 0.5]
    assert simulate_patience(up + [0.0] * 5, 5, 3, False) == (2, None)
    assert simulate_patience(up + [0.0] * 5, 5, 3, True) == (7, 4)
    assert simulate_patience(up + [0.6, 0.7, 0.8, 0.9], 5, 3, True) == (None, 8)  # still improving: no stop
    # without smoothing both rules are the same
    sys.path.insert(0, str(ROOT))
    from train import patience_stop
    assert all(patience_stop(e, b, 3, None, True) == patience_stop(e, b, 3, None, False)
               for e in range(10) for b in range(-1, e + 1))


def test_patience_after_window_in_training(data):
    """In train.py: smoothing 3, patience 2 on a run whose fitness never improves after the first window: upstream's
    rule stops at epoch 1 (no window yet), --patience-after-window at epoch 4 (window 0-2, then 2 epochs)."""
    root, paths = data
    _, log = train(root, paths['plain'], 'pat_up', '--fitness-smooth', '3', '--patience', '2', epochs=8)
    assert 'Early stopping at epoch 1' in log
    _, log = train(root, paths['plain'], 'pat_win', '--fitness-smooth', '3', '--patience', '2',
                   '--patience-after-window', epochs=8)
    assert 'Early stopping at epoch 4' in log


SCRIPTED = """
import json, os, runpy, sys
import numpy as np
import test
scores, crash, per, calls = json.loads(os.environ['SCORES']), int(os.environ['CRASH']), int(os.environ['PER']), [0]
def fake(*a, **k):  # validation n (of `per` an epoch, fitness first): fitness scores[n // per] (mAP@.5 = mAP@.5:.95);
    n = calls[0]    # epoch `crash`'s first one dies (the OOM killer)
    calls[0] += 1
    if n == crash * per:
        os._exit(137)
    v = scores[n // per] if n // per < len(scores) else 0.0
    return (v, v, v, v, 0.0, 0.0, 0.0), np.zeros(1), (0.0, 0.0, 0.0), []
test.test = fake
sys.argv = json.loads(os.environ['ARGV'])
runpy.run_path('train.py', run_name='__main__')
"""


def run_scripted(argv, scores, crash=-1, per=1):
    import json
    env = {**os.environ, 'SCORES': json.dumps(scores), 'CRASH': str(crash), 'PER': str(per),
           'ARGV': json.dumps(['train.py', *argv])}
    r = subprocess.run([sys.executable, '-c', SCRIPTED], capture_output=True, text=True, cwd=ROOT, env=env,
                       timeout=1200)
    return r.returncode, r.stdout + r.stderr


def picked(log):
    import re
    m = re.findall(r'best\.pt = epoch (\d+) \(fitness', log)
    return int(m[-1]) if m else None


@pytest.mark.parametrize('crash_epoch, scores, want, yml', [(2, [0.1, 0.5, 0.9, 0.1], 2, 'plain'),  # middle epoch
                                                            (3, [0.1, 0.1, 0.1, 0.9], 3, 'plain'),  # final epoch
                                                            (1, [0.1, 0.9, 0.1, 0.1], 1, 'mixed')])  # mixed sampler
def test_recover_validation_after_a_crash_during_validation(data, crash_epoch, scores, want, yml):
    """Killed while validating epoch e (smoothing 2, 4 epochs; scores where e's result decides the best window):
    plain --resume loses e's validation and best.pt comes from another window; --resume --recover-validation
    validates e once (no training), so the fitness history, the windows and best.pt match the uninterrupted run;
    resuming again neither repeats nor adds anything. A checkpoint without the record resumes as usual."""
    import shutil
    import torch
    root, paths = data
    args = lambda name: ['--weights', '', '--cfg', 'cfg/training/yolov7-tiny.yaml', '--data', str(paths[yml]),  # noqa: E731
                         '--hyp', 'data/hyp.scratch.tiny.yaml', '--epochs', '4', '--batch-size', '4', '--img-size',
                         '160', '160', '--device', 'cpu', '--workers', '0', '--project', str(root / 'runs'), '--name',
                         name, '--exist-ok', '--seed', '0', '--fitness-smooth', '2']
    per = 2 if yml == 'mixed' else 1  # (mixed: camB's val set is also validated, for monitoring)
    code, log = run_scripted(args(f'rv_ref{crash_epoch}{yml}'), scores, per=per)
    assert code == 0 and picked(log) == want, log[-2000:]
    ref = root / 'runs' / f'rv_ref{crash_epoch}{yml}'
    runs = {}
    for mode in ('plain', 'recover', 'old_ckpt'):
        name = f'rv_{mode}{crash_epoch}{yml}'
        code, log = run_scripted(args(name), scores, crash=crash_epoch, per=per)
        assert code == 137
        run = root / 'runs' / name
        last = run / 'weights' / 'last.pt'
        ck = torch.load(last, map_location='cpu', weights_only=False)
        assert ck['epoch'] == crash_epoch and ck['val_pending'] is True and ck['pending_train']['s']
        if mode == 'old_ckpt':  # as saved before the option existed
            del ck['val_pending'], ck['pending_train']
            torch.save(ck, last)
        resume = ['train.py', '--resume', str(last)] + (['--recover-validation'] if mode != 'plain' else [])
        code, log = run_scripted(resume[1:], scores[crash_epoch:] if mode == 'recover' else scores[crash_epoch + 1:],
                                 per=per)
        assert code == 0, log[-3000:]
        runs[mode] = (run, log)
    run, log = runs['recover']
    assert 'validating it now' in log and picked(log) == want
    col = lambda r: [ln.split()[-5] for ln in (r / 'results.txt').read_text().splitlines()]  # noqa: E731 (mAP@.5)
    assert col(run) == col(ref) and len(col(run)) == 4  # every epoch validated once, with the same fitness
    assert (run / 'fitness_smooth.txt').read_text() == (ref / 'fitness_smooth.txt').read_text()
    for mode in ('plain', 'old_ckpt'):
        r, lg = runs[mode]
        assert picked(lg) != want and len(col(r)) == 3, mode  # the lost validation: another window wins
    assert 'does not record whether its validation finished' in runs['old_ckpt'][1]
    if yml == 'mixed':  # after the replayed epoch the sampler draws what the uninterrupted run drew
        usage = lambda r: (r / 'data_usage.txt').read_text().split('epoch ')  # noqa: E731
        after = [b for b in usage(run) if b.startswith(f'{crash_epoch + 1}/')]
        assert after and after == [b for b in usage(ref) if b.startswith(f'{crash_epoch + 1}/')]
    code, log = run_scripted(['--resume', str(run / 'weights' / 'last.pt'), '--recover-validation'], [])
    assert code == 0 and 'this run already finished' in log
    shutil.rmtree(root / 'runs' / f'rv_ref{crash_epoch}{yml}', ignore_errors=True)

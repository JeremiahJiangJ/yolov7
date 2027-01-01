import argparse
from datetime import datetime
import logging
import math
import os
import sys
import random
import re
import shutil
import time
from copy import deepcopy
from pathlib import Path
from threading import Thread

import numpy as np
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import torch.utils.data
import yaml
from torch.cuda import amp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

import test  # import test.py to get mAP after each epoch
from models.experimental import attempt_load
from models.yolo import Model
from utils.autoanchor import check_anchors
from utils.datasets import create_dataloader, rebuild_loader, parse_resize, delete_label_caches_at_exit, \
    check_label_classes, DEFAULT_LABEL_FOLDER
from utils.mixed_data import MixedConfig, is_mixed, create_mixed_dataloader, create_val_dataloader, usage_totals, \
    usage_report, measure_sources
from utils.sensor_profile import parse_sensor
from utils.distill import Distiller
from utils.general import labels_to_class_weights, increment_path, labels_to_image_weights, init_seeds, \
    fitness, strip_optimizer, get_latest_run, check_dataset, check_file, check_git_status, check_img_size, \
    check_requirements, print_mutation, set_logging, one_cycle, colorstr
from utils.google_utils import attempt_download
from utils.run_log import RunTimer, save_data_yaml
from utils.metrics import area_fitness, area_bins, class_frames, combine_fitness, pooled_metrics, \
    DEFAULT_FITNESS_WEIGHTS, FitnessSmoother
from utils.loss import ComputeLoss, ComputeLossOTA
from utils.plots import plot_images, plot_labels, plot_results, plot_evolution
from utils.transfer import class_map, head_prefix, transfer_head
from utils.torch_utils import ModelEMA, select_device, intersect_dicts, torch_distributed_zero_first, is_parallel, \
    torch_load, set_deterministic_algorithms
from utils.wandb_logging.wandb_utils import WandbLogger, check_wandb_resume

logger = logging.getLogger(__name__)


def policy_validation(policy, fit_val, nc, opt, test_kwargs):
    """Validate the val_policy sources (fit_val: [(name, loader)]) and combine them into one fitness.
    Returns (results: P, R, mAP@.5, mAP@.5:.95 and the 3 val losses, maps per class, area_results, fitness,
    per-source [(name, results, fitness)], normalised weights). results / maps: the weighted mean over the sources
    (min: the plain mean), or pooled; fitness: per policy.combine, each source's from its own metrics (and per-area
    weights) as without a policy."""
    pooled = policy.combine == 'pooled'
    stats = [] if pooled else None
    per = []
    for name, loader in fit_val:
        logger.info(colorstr(f'val[{name}]: ') + f'fitness (val_policy combine: {policy.combine})')
        r, m, _, a = test.test(dataloader=loader, stats_out=stats, **test_kwargs)
        fi_src = float(np.ravel(area_fitness(r, a, opt.fitness_metric_weights, opt.fitness_area_weights))[0])
        per.append((name, r, m, fi_src, len(loader), len(loader.dataset)))
    w = policy.source_weights({x[0]: x[5] for x in per})
    if pooled:
        nb = np.array([x[4] for x in per], dtype=float)  # val loss: per batch, as one loader over all of them
        losses = (np.array([x[1][4:] for x in per]) * nb[:, None]).sum(0) / nb.sum()
        m4, maps, area = pooled_metrics(stats, nc, opt.area_int, opt.v5_metric)
        results = (*m4, *losses.tolist())
        fi = float(np.ravel(area_fitness(results, area, opt.fitness_metric_weights, opt.fitness_area_weights))[0])
    else:
        mw = np.array(w if policy.combine != 'min' else [1 / len(per)] * len(per))[:, None]
        results = tuple((np.array([x[1] for x in per]) * mw).sum(0).tolist())
        maps = (np.array([x[2] for x in per]) * mw).sum(0)
        area = []
        fi = combine_fitness([x[3] for x in per], w, policy.combine)
    return results, maps, area, fi, [(x[0], x[1], x[3]) for x in per], w


def drop_epoch_rows(save_dir, epoch):
    """--recover-validation: remove the replayed epoch's rows from the per-epoch logs that validation appends to
    (written before a kill that left last.pt pending). Only that epoch's rows: any other history is kept as it is.
    results.txt needs nothing: resume rewrites it from the checkpoint, saved before validating."""
    for name in ('source_results.txt', 'fitness_smooth.txt'):
        f = Path(save_dir) / name
        if f.exists():
            lines = f.read_text().splitlines(keepends=True)
            kept = [x for x in lines if not x.split() or x.split()[0].split('/')[0] != str(epoch)]
            if len(kept) != len(lines):
                f.write_text(''.join(kept))
                logger.info(f'--recover-validation: removed {len(lines) - len(kept)} row(s) of epoch {epoch} from '
                            f'{f.name} (written before the interruption)')


def optimizer_overrides(saved, groups):
    """Optimizer settings a restored checkpoint (--resume, or --weights with a mid-run checkpoint) brings in place of
    this run's hyp, and when each applies. The scheduler's base rates come from this run's hyp (it is built before the
    restore), warmup aims at the groups' restored initial_lr, and nothing resets weight decay or betas."""
    names = {0: 'no-decay weights', 1: 'decayed weights', 2: 'biases'}
    out = []
    for j, (a, b) in enumerate(zip(saved, groups)):
        g = f'  group {j} ({names.get(j, "other")}): '
        if 'initial_lr' in a and 'initial_lr' in b and not np.isclose(a['initial_lr'], b['initial_lr']):
            out.append(g + f'initial_lr {a["initial_lr"]:.4g} from the checkpoint, {b["initial_lr"]:.4g} from the hyp '
                           f'(lr0). Warmup, if any is left, rises to the checkpoint\'s; with none left, the first epoch '
                           f'uses the checkpoint\'s last lr ({a["lr"]:.4g}). From the end of the epoch in which warmup '
                           f'ends (the first epoch with none left), the schedule runs on the hyp\'s lr0')
        for k, what in (('weight_decay', 'weight decay'), ('betas', 'betas')):  # (SGD momentum: warmup sets it)
            if k in a and k in b and not np.allclose(a[k], b[k]):
                out.append(g + f'{what} {a[k]} from the checkpoint, used for the whole run; the hyp gives {b[k]}')
    return out


def patience_stop(epoch, best_epoch, patience, smoother=None, after_window=False):
    """--patience: stop after `patience` epochs since fitness last improved (best_epoch: -1 before any improvement).
    With smoothing, improving means a better window, and before the first full window best_epoch is still -1, so
    upstream's rule can stop a steadily improving run before any window exists (and before any best.pt).
    after_window (--patience-after-window): with smoothing, count only once a window has set a baseline."""
    if after_window and smoother is not None and smoother.best is None:
        return False
    return epoch - best_epoch >= patience


def effective_weight_decay(hyp, total_batch_size, accumulate):
    """(weight decay of the decayed group, log line). hyp weight_decay_scaling: effective_batch (default, upstream):
    weight_decay x global batch x accumulation / weight_decay_reference_batch (default 64, upstream's nominal batch);
    fixed: weight_decay as given. Biases and BatchNorm weights are never decayed."""
    mode = hyp.get('weight_decay_scaling', 'effective_batch')
    assert mode in ('effective_batch', 'fixed'), f'weight_decay_scaling must be effective_batch or fixed, got {mode!r}'
    base = hyp['weight_decay']
    if mode == 'fixed':
        return base, f'weight decay {base:g} (weight_decay_scaling: fixed) on conv / linear weights; biases, BN: 0'
    ref = hyp.get('weight_decay_reference_batch', 64)
    assert ref > 0, f'weight_decay_reference_batch must be > 0, got {ref}'
    wd = base * (total_batch_size * accumulate / ref)  # (the same float operations as upstream)
    return wd, (f'Scaled weight_decay = {wd} (weight_decay {base:g} x batch {total_batch_size} x accumulate '
                f'{accumulate} / {ref}) on conv / linear weights; biases, BN: 0')


def warmup_iterations(hyp, nb, epochs):
    """Warmup length in loader iterations (batches; with accumulation, optimizer updates are fewer). Upstream:
    max(round(warmup_epochs x batches per epoch), 1000). hyp keys, both optional: warmup_min_iters (default 1000,
    the upstream floor) and warmup_max_fraction (default none: no cap), a cap as a fraction of the run's iterations
    (epochs x batches per epoch). warmup_epochs 0 with warmup_min_iters 0: no warmup."""
    req = round(hyp['warmup_epochs'] * nb)
    floor = int(hyp.get('warmup_min_iters', 1000))
    assert floor >= 0, f'warmup_min_iters must be >= 0, got {floor}'
    assert hyp.get('warmup_max_fraction') is None or 0 <= float(hyp['warmup_max_fraction']) <= 1, \
        f'warmup_max_fraction must be in [0, 1], got {hyp["warmup_max_fraction"]}'
    nw = max(req, floor)
    frac = hyp.get('warmup_max_fraction')
    cap = None if frac is None else math.floor(float(frac) * epochs * nb)
    if cap is not None:
        nw = min(nw, cap)
    why = ('' if nw == req else f' (requested {hyp["warmup_epochs"]:g} epochs = {req}; ' +
           ('raised to the warmup_min_iters floor' if nw == floor and floor > req else
            'cut to warmup_max_fraction of the run') + ')')
    logger.info(colorstr('warmup: ') + f'{nw} iterations = {nw / max(nb, 1):.2f} epochs of {nb} batches' + why)
    return nw


def start_evaluation(model, fit_val_policy, fit_val, testloader, nc, opt, test_kwargs, save_dir, weights):
    """--val-start: the starting weights (before any training) on the same val sets and fitness as every epoch, written
    to val_start.txt. Reporting only: not part of results.txt, smoothing, patience or best.pt. A copy of the model is
    evaluated and every random state is restored afterwards, so training is exactly as without it."""
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state(),
           torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    try:
        m = deepcopy(model)
        kw = {**test_kwargs, 'model': m, 'verbose': False, 'plots': False, 'compute_loss': None}
        if fit_val_policy is not None:
            results, _, _, fi, rows, _ = policy_validation(fit_val_policy, fit_val, nc, opt, kw)
            rows = [(n, r[:4], f) for n, r, f in rows] + [(f'[{fit_val_policy.combine}]', results[:4], fi)]
        else:
            results, _, _, area = test.test(dataloader=testloader, **kw)
            fi = float(np.ravel(area_fitness(results, area, opt.fitness_metric_weights, opt.fitness_area_weights))[0])
            rows = [('val', results[:4], fi)]
        del m
    finally:
        random.setstate(rng[0])
        np.random.set_state(rng[1])
        torch.set_rng_state(rng[2])
        if rng[3] is not None:
            torch.cuda.set_rng_state_all(rng[3])
    lines = [f'starting weights: {weights or "(none: random init)"}, before training (reporting only: not part of '
             f'results.txt, smoothing, patience or best.pt)',
             ('%14s' + '%12s' * 5) % ('source', 'P', 'R', 'mAP@.5', 'mAP@.5:.95', 'fitness')]
    lines += [('%14s' + '%12.4g' * 5) % (n, *r4, f) for n, r4, f in rows]
    (save_dir / 'val_start.txt').write_text('\n'.join(lines) + '\n')
    logger.info(colorstr('val start: ') + f'starting weights fitness {fi:.4g} (written to {save_dir / "val_start.txt"})')
    return float(fi)


def best_curves(fit_val, testloader, data_dict, weights, save_dir, imgsz, batch_size, opt, device, wandb_logger=None):
    """The last thing a run writes: PR / F1 / P / R curves, confusion matrix and val batch images of the final model
    (best.pt, else last.pt), after it is stripped and the final test is done, so their presence means the run's
    weights are final. One val pass per val set. Without val_policy: in the run folder, on the val set that decides
    fitness. With val_policy: plots/<source>/ per fitness source, and the run folder's curves over those sources'
    detections together (pooled). Drawn in a temporary folder and moved into place with PR_curve.png last. A failure
    is logged, never raised: the run itself is complete."""
    import traceback
    from utils.metrics import ap_per_class
    tmp = save_dir / '.curves_tmp'
    try:
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        model = attempt_load(weights, map_location=device)
        names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
        stats = []
        for name, loader in fit_val or [(None, testloader)]:
            d = tmp / 'plots' / name if name else tmp
            d.mkdir(parents=True, exist_ok=True)
            test.test(data_dict, batch_size=batch_size, imgsz=imgsz, model=model, single_cls=opt.single_cls,
                      dataloader=loader, save_dir=d, verbose=False, plots=True, v5_metric=opt.v5_metric,
                      stats_out=stats)
        if fit_val:  # the run folder: every fitness source's detections together
            pooled = [np.concatenate(x, 0) for x in zip(*[s for s in stats if len(s)])]
            if pooled and pooled[0].any():
                ap_per_class(*pooled[:4], plot=True, v5_metric=opt.v5_metric, save_dir=tmp, names=names)
        files = sorted(p for p in tmp.rglob('*') if p.is_file())
        files.sort(key=lambda p: p == tmp / 'PR_curve.png')  # PR_curve.png last: its presence means all are there
        for f in files:
            dst = save_dir / f.relative_to(tmp)
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(f, dst)
        shutil.rmtree(tmp, ignore_errors=True)
        logger.info(colorstr('curves: ') + f'PR / F1 / P / R curves and confusion matrix of {weights} in {save_dir}' +
                    (' (all fitness val sets together) and ' + ', '.join(str(save_dir / 'plots' / n) for n, _ in fit_val)
                     if fit_val else ''))
        if wandb_logger is not None and wandb_logger.wandb:
            imgs = [save_dir / f'{x}.png' for x in ('PR_curve', 'F1_curve', 'P_curve', 'R_curve', 'confusion_matrix')]
            wandb_logger.log({'Curves (best.pt)': [wandb_logger.wandb.Image(str(f), caption=f.name)
                                                   for f in imgs if f.exists()]})
    except Exception as e:  # noqa: BLE001 (a failed plot must not fail a finished run)
        logger.warning(f'curves of {weights} failed (the run itself is complete): {e}\n{traceback.format_exc()}')
        shutil.rmtree(tmp, ignore_errors=True)


def final_test(mixed, data_dict, weights, save_dir, imgsz, batch_size, gs, opt, hyp, device):
    """After training: test `weights` (best.pt, else last.pt) on every source's test: set and write final_test.txt.
    Reporting only: never fitness, results.txt or best.pt. Each source is tested on its own; a failure is logged
    and written to final_test.txt, never raised, so a finished run is not lost."""
    import traceback
    f = save_dir / 'final_test.txt'
    lines = [f'final test of {weights} (reporting only: not used for fitness, results.txt or best.pt)',
             ('%14s' + '%9s' * 2 + '%12s' * 4) % ('source', 'images', 'labels', 'P', 'R', 'mAP@.5', 'mAP@.5:.95')]
    notes = []
    try:
        model = attempt_load(weights, map_location=device)
    except Exception as e:  # noqa: BLE001
        logger.warning(f'final test: could not load {weights}: {e}')
        f.write_text('\n'.join(lines[:1] + [f'FAILED to load the model: {e!r}']) + '\n')
        return
    for src in mixed.sources:
        if not src.test:
            continue
        try:
            loader = create_val_dataloader(src, imgsz, batch_size, gs, opt, hyp=hyp,
                                           workers=opt.val_workers or opt.workers,
                                           prefix=colorstr(f'test[{src.name}]: '), kind='test')
            check_label_classes(loader.dataset.labels, 1 if opt.single_cls else int(data_dict['nc']),
                                f'test[{src.name}]')
            r = test.test(data_dict, batch_size=batch_size, imgsz=imgsz, model=model,
                          single_cls=opt.single_cls, dataloader=loader, save_dir=save_dir, verbose=False,
                          plots=False, v5_metric=opt.v5_metric)[0]
            labels = sum(len(x) for x in loader.dataset.labels)
            lines.append(('%14s' + '%9d' * 2 + '%12.4g' * 4) % (src.name, len(loader.dataset), labels, *r[:4]))
            sel = getattr(loader.dataset, 'selection', None)
            notes.append(f'{src.name}: ' + (sel.summary() if sel is not None else str(src.test)))
        except Exception as e:  # noqa: BLE001 (a failed test must not fail a finished run)
            logger.warning(f'final test of {src.name} failed (the run itself is complete): {e}\n'
                           f'{traceback.format_exc()}')
            msg = ' '.join(re.sub(r'\x1b\[[0-9;]*m', '', str(e)).split())  # one line, no terminal colours
            lines.append('%14s  FAILED: %s: %s' % (src.name, type(e).__name__, msg))
    f.write_text('\n'.join(lines + [''] + notes) + '\n')
    logger.info(colorstr('final test: ') + f'\n' + '\n'.join(lines) + f'\nwritten to {f}')


def train(hyp, opt, device, tb_writer=None):
    t_session = time.time()
    logger.info(colorstr('hyperparameters: ') + ', '.join(f'{k}={v}' for k, v in hyp.items()))
    save_dir, epochs, batch_size, total_batch_size, weights, rank, freeze = \
        Path(opt.save_dir), opt.epochs, opt.batch_size, opt.total_batch_size, opt.weights, opt.global_rank, opt.freeze

    # Directories
    wdir = save_dir / 'weights'
    wdir.mkdir(parents=True, exist_ok=True)  # make dir
    last = wdir / 'last.pt'
    best = wdir / 'best.pt'
    results_file = save_dir / 'results.txt'

    # Save run settings
    hyp_file = save_dir / 'hyp.yaml'
    if opt.resume and hyp_file.exists() and rank in [-1, 0]:  # resume reads the hyp file by its path, as it is now
        before = yaml.safe_load(hyp_file.read_text()) or {}
        diff = {k: (before.get(k), hyp.get(k)) for k in sorted(set(before) | set(hyp)) if before.get(k) != hyp.get(k)}
        if diff:
            hyp_file = save_dir / f'hyp.resumed_{datetime.now():%Y%m%d_%H%M%S}.yaml'
            logger.warning(f'WARNING: {opt.hyp} changed since this run started; the resumed training uses it as it is '
                           f'now: ' + ', '.join(f'{k} {a} -> {b}' for k, (a, b) in diff.items()) +
                           f'. hyp.yaml keeps the original; the new one is saved as {hyp_file.name}')
        else:
            hyp_file = None
    if hyp_file is not None:
        with open(hyp_file, 'w') as f:
            yaml.dump(hyp, f, sort_keys=False)
    with open(save_dir / 'opt.yaml', 'w') as f:
        yaml.dump(vars(opt), f, sort_keys=False)
    if rank in [-1, 0]:  # the data yaml as used (paths, sources, weights) for bookkeeping
        changed = save_data_yaml(opt.data, save_dir, resume=bool(opt.resume))
        if changed:
            logger.warning(f'WARNING: {opt.data} differs from the data.yaml this run started with; the resumed training '
                           f'uses it as it is now. Saved as {changed}')

    # Configure
    plots = not opt.evolve  # create plots
    cuda = device.type != 'cpu'
    if opt.seed is not None:
        init_seeds(opt.seed + max(rank, 0), deterministic=True)  # same seed on every rank would repeat augmentations
    else:
        init_seeds(2 + rank, deterministic=opt.deterministic)
    # Seed for the dataloaders (sampler, generator, workers); None keeps the original unseeded loaders
    data_seed = opt.seed if opt.seed is not None else (0 if opt.deterministic else None)
    with open(opt.data) as f:
        data_dict = yaml.load(f, Loader=yaml.SafeLoader)  # data dict
    is_coco = opt.data.endswith('coco.yaml')
    # Multi-source training (`train_sources:` in the data yaml, see README.md, section 8); None: stock YOLOv7 data
    mixed = MixedConfig(data_dict, opt.label_folder_name) if is_mixed(data_dict) else None
    if mixed:
        assert not opt.image_weights, '--image-weights is not supported with train_sources'
        assert not opt.rect, '--rect is not supported with train_sources'

    # Logging- Doing this before checking the dataset. Might update data_dict
    loggers = {'wandb': None}  # loggers dict
    if rank in [-1, 0]:
        opt.hyp = hyp  # add hyperparameters
        run_id = torch_load(weights, map_location=device).get('wandb_id') if weights.endswith('.pt') and os.path.isfile(weights) else None
        wandb_logger = WandbLogger(opt, Path(opt.save_dir).stem, run_id, data_dict)
        loggers['wandb'] = wandb_logger.wandb
        data_dict = wandb_logger.data_dict
        if wandb_logger.wandb:
            weights, epochs, hyp = opt.weights, opt.epochs, opt.hyp  # WandbLogger might update weights, epochs if resuming

    nc = 1 if opt.single_cls else int(data_dict['nc'])  # number of classes
    names = ['item'] if opt.single_cls and len(data_dict['names']) != 1 else data_dict['names']  # class names
    assert len(names) == nc, '%g names found for nc=%g dataset in %s' % (len(names), nc, opt.data)  # check

    # Model
    pretrained = weights.endswith('.pt')
    if pretrained:
        with torch_distributed_zero_first(rank):
            attempt_download(weights)  # download if not found locally
        ckpt = torch_load(weights, map_location=device)  # load checkpoint
        model = Model(opt.cfg or ckpt['model'].yaml, ch=3, nc=nc, anchors=hyp.get('anchors')).to(device)  # create
        exclude = ['anchor'] if (opt.cfg or hyp.get('anchors')) and not opt.resume else []  # exclude keys
        transfer = opt.transfer_head and not opt.resume
        if transfer:  # the detection layer is copied below, class by class
            exclude.append(head_prefix(model))
        # --fresh-start: a mid-run checkpoint's EMA (the validated weights, what best.pt holds), not its raw model
        src = ckpt['ema'] if opt.fresh_start and not opt.resume and ckpt.get('ema') is not None else ckpt['model']
        state_dict = src.float().state_dict()  # to FP32
        state_dict = intersect_dicts(state_dict, model.state_dict(), exclude=exclude)  # intersect
        model.load_state_dict(state_dict, strict=False)  # load
        logger.info('Transferred %g/%g items from %s' % (len(state_dict), len(model.state_dict()), weights))  # report
        old_names = list(getattr(src, 'names', []))
        if transfer:  # the head from the same source as the rest of the weights
            model.names = names
            cmap = class_map(old_names or [str(i) for i in range(src.model[-1].nc)], list(names), opt.class_map)
            logger.info(transfer_head(model, src, cmap, copy_anchors='anchor' not in exclude))
        elif not opt.resume and old_names and old_names != list(names):
            logger.warning(f'WARNING: the checkpoint classes {old_names} differ from the data yaml names {list(names)}: '
                           f'its head is ' + ('loaded by class index' if len(old_names) == nc else 'not loaded') +
                           '. --transfer-head copies box / objectness and maps classes by name (--class-map OLD=NEW)')
        del src, state_dict  # (the checkpoint's model would otherwise stay on the device for the whole run)
    else:
        model = Model(opt.cfg, ch=3, nc=nc, anchors=hyp.get('anchors')).to(device)  # create
    with torch_distributed_zero_first(rank):
        check_dataset(data_dict)  # check
    train_path = data_dict['train']
    test_path = data_dict['val']

    # Freeze
    freeze = [f'model.{x}.' for x in (freeze if len(freeze) > 1 else range(freeze[0]))]  # parameter names to freeze (full or partial)
    for k, v in model.named_parameters():
        v.requires_grad = True  # train all layers
        if any(x in k for x in freeze):
            print('freezing %s' % k)
            v.requires_grad = False
    frozen = len(freeze) > 0  # see --unfreeze-epoch

    # Knowledge distillation from a larger model (optional)
    distiller = Distiller(opt.teacher, model, hyp, device, weight=opt.distill_weight) if opt.teacher else None
    if distiller and not opt.resume:
        distiller.sync_anchors(model)  # pair predictions anchor by anchor; autoanchor is skipped below

    # Optimizer
    nbs = 64  # nominal batch size
    accumulate = max(round(nbs / total_batch_size), 1)  # accumulate loss before optimizing
    hyp['weight_decay'], wd_msg = effective_weight_decay(hyp, total_batch_size, accumulate)  # scale weight_decay
    logger.info(wd_msg)

    pg0, pg1, pg2 = [], [], []  # optimizer parameter groups
    for k, v in model.named_modules():
        if hasattr(v, 'bias') and isinstance(v.bias, nn.Parameter):
            pg2.append(v.bias)  # biases
        if isinstance(v, nn.BatchNorm2d):
            pg0.append(v.weight)  # no decay
        elif hasattr(v, 'weight') and isinstance(v.weight, nn.Parameter):
            pg1.append(v.weight)  # apply decay
        if hasattr(v, 'im'):
            if hasattr(v.im, 'implicit'):           
                pg0.append(v.im.implicit)
            else:
                for iv in v.im:
                    pg0.append(iv.implicit)
        if hasattr(v, 'imc'):
            if hasattr(v.imc, 'implicit'):           
                pg0.append(v.imc.implicit)
            else:
                for iv in v.imc:
                    pg0.append(iv.implicit)
        if hasattr(v, 'imb'):
            if hasattr(v.imb, 'implicit'):           
                pg0.append(v.imb.implicit)
            else:
                for iv in v.imb:
                    pg0.append(iv.implicit)
        if hasattr(v, 'imo'):
            if hasattr(v.imo, 'implicit'):           
                pg0.append(v.imo.implicit)
            else:
                for iv in v.imo:
                    pg0.append(iv.implicit)
        if hasattr(v, 'ia'):
            if hasattr(v.ia, 'implicit'):           
                pg0.append(v.ia.implicit)
            else:
                for iv in v.ia:
                    pg0.append(iv.implicit)
        if hasattr(v, 'attn'):
            if hasattr(v.attn, 'logit_scale'):   
                pg0.append(v.attn.logit_scale)
            if hasattr(v.attn, 'q_bias'):   
                pg0.append(v.attn.q_bias)
            if hasattr(v.attn, 'v_bias'):  
                pg0.append(v.attn.v_bias)
            if hasattr(v.attn, 'relative_position_bias_table'):  
                pg0.append(v.attn.relative_position_bias_table)
        if hasattr(v, 'rbr_dense'):
            if hasattr(v.rbr_dense, 'weight_rbr_origin'):  
                pg0.append(v.rbr_dense.weight_rbr_origin)
            if hasattr(v.rbr_dense, 'weight_rbr_avg_conv'): 
                pg0.append(v.rbr_dense.weight_rbr_avg_conv)
            if hasattr(v.rbr_dense, 'weight_rbr_pfir_conv'):  
                pg0.append(v.rbr_dense.weight_rbr_pfir_conv)
            if hasattr(v.rbr_dense, 'weight_rbr_1x1_kxk_idconv1'): 
                pg0.append(v.rbr_dense.weight_rbr_1x1_kxk_idconv1)
            if hasattr(v.rbr_dense, 'weight_rbr_1x1_kxk_conv2'):   
                pg0.append(v.rbr_dense.weight_rbr_1x1_kxk_conv2)
            if hasattr(v.rbr_dense, 'weight_rbr_gconv_dw'):   
                pg0.append(v.rbr_dense.weight_rbr_gconv_dw)
            if hasattr(v.rbr_dense, 'weight_rbr_gconv_pw'):   
                pg0.append(v.rbr_dense.weight_rbr_gconv_pw)
            if hasattr(v.rbr_dense, 'vector'):   
                pg0.append(v.rbr_dense.vector)

    if opt.adam:
        optimizer = optim.AdamW(pg0, lr=hyp['lr0'], betas=(hyp['momentum'], 0.999), weight_decay=0.0)  # adjust beta1 to momentum
    else:
        optimizer = optim.SGD(pg0, lr=hyp['lr0'], momentum=hyp['momentum'], nesterov=True)

    optimizer.add_param_group({'params': pg1, 'weight_decay': hyp['weight_decay']})  # add pg1 with weight_decay
    optimizer.add_param_group({'params': pg2})  # add pg2 (biases)
    logger.info('Optimizer groups: %g .bias, %g conv.weight, %g other' % (len(pg2), len(pg1), len(pg0)))
    del pg0, pg1, pg2

    # Scheduler https://arxiv.org/pdf/1812.01187.pdf
    # https://pytorch.org/docs/stable/_modules/torch/optim/lr_scheduler.html#OneCycleLR
    if opt.linear_lr:
        lf = lambda x: (1 - x / (epochs - 1)) * (1.0 - hyp['lrf']) + hyp['lrf']  # linear
    else:
        lf = one_cycle(1, hyp['lrf'], epochs)  # cosine 1->hyp['lrf']
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    # plot_lr_scheduler(optimizer, scheduler, epochs)

    # EMA
    ema = ModelEMA(model) if rank in [-1, 0] else None

    # Resume
    start_epoch, best_fitness = 0, 0.0
    replay_epoch, pending = None, None  # --recover-validation: an epoch trained but not validated, see below
    ckpt_data_signature = None
    smooth_state = None  # FitnessSmoother state of a resumed run
    fi_start_saved = None  # --val-start: the starting weights' fitness, kept across --resume
    if pretrained and not opt.resume and ckpt.get('optimizer') is not None:  # a mid-run checkpoint as --weights
        if opt.fresh_start:
            logger.info(f'--fresh-start: {weights} is a mid-run checkpoint (epoch {ckpt["epoch"]}): loaded its EMA '
                        f'weights only; optimizer, EMA, epoch and best fitness start fresh')
        else:
            logger.warning(f'WARNING: {weights} is a mid-run checkpoint (epoch {ckpt["epoch"]}, not stripped): its '
                           f'optimizer state, best fitness ({float(np.ravel(ckpt["best_fitness"])[0]):.4g}), EMA '
                           f'({ckpt.get("updates")} updates) and epoch count are restored, so training continues from '
                           f'epoch {ckpt["epoch"] + 1}. To start fresh from its weights: --fresh-start')
    if pretrained and (opt.resume or not opt.fresh_start):
        # Optimizer
        if ckpt['optimizer'] is not None:
            over = optimizer_overrides(ckpt['optimizer']['param_groups'], optimizer.param_groups)
            if over and rank in [-1, 0]:
                logger.warning(f'WARNING: {weights}: its optimizer groups, restored, differ from this run\'s hyp:\n'
                               + '\n'.join(over))
            optimizer.load_state_dict(ckpt['optimizer'])
            best_fitness = ckpt['best_fitness']
            smooth_state = ckpt.get('fitness_smooth') if opt.resume else None
            fi_start_saved = ckpt.get('val_start_fitness') if opt.resume else None

        # EMA
        if ema and ckpt.get('ema'):
            ema.ema.load_state_dict(ckpt['ema'].float().state_dict())
            ema.updates = ckpt['updates']

        # Results
        if ckpt.get('training_results') is not None:
            results_file.write_text(ckpt['training_results'])  # write results.txt

        # Multi-source data config the run was started with (compared once the sampler exists)
        ckpt_data_signature = ckpt.get('data_signature')

        # Epochs
        start_epoch = ckpt['epoch'] + 1
        if opt.resume:
            assert start_epoch > 0, '%s training to %g epochs is finished, nothing to resume.' % (weights, epochs)
            if opt.recover_validation:  # validate the epoch the checkpoint was saved before validating, once
                if ckpt.get('val_pending') is True:
                    replay_epoch, pending = ckpt['epoch'], ckpt['pending_train']
                    start_epoch = replay_epoch
                    logger.info(f'--recover-validation: epoch {replay_epoch} was trained but its validation did not '
                                f'finish: validating it now (no training), then continuing from epoch '
                                f'{replay_epoch + 1}')
                elif 'val_pending' not in ckpt:
                    logger.info(f'--recover-validation: {weights} does not record whether its validation finished '
                                f'(saved by an older version): resuming as usual')
        if epochs < start_epoch:
            logger.info('%s has been trained for %g epochs. Fine-tuning for %g additional epochs.' %
                        (weights, ckpt['epoch'], epochs))
            epochs += ckpt['epoch']  # finetune additional epochs
    if pretrained:
        del ckpt  # every path, --fresh-start included

    # Image sizes
    gs = max(int(model.stride.max()), 32)  # grid size (max stride)
    nl = model.model[-1].nl  # number of detection layers (used for scaling hyp['obj'])
    imgsz, imgsz_test = [check_img_size(x, gs) for x in opt.img_size]  # verify imgsz are gs-multiples

    # DP mode
    if cuda and rank == -1 and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    # SyncBatchNorm
    if opt.sync_bn and cuda and rank != -1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model).to(device)
        logger.info('Using SyncBatchNorm()')

    # Trainloader
    if mixed:
        dataloader, dataset = create_mixed_dataloader(mixed, imgsz, batch_size, gs, opt, hyp=hyp,
                                                      cache=opt.cache_images, rank=rank, world_size=opt.world_size,
                                                      workers=opt.workers, quad=opt.quad, prefix=colorstr('train: '),
                                                      start_epoch=start_epoch + (replay_epoch is not None),
                                                      seed=data_seed or 0, epochs=epochs)
        data_signature = dataloader.sampler.signature()
        if rank in [-1, 0]:  # how often each source / image is seen over the whole run
            objects = measure_sources(dataset.datasets, seed=data_seed or 0)  # objects per sample, measured
            plan = dataloader.sampler.plan(epochs, [d.expected_images() for d in dataset.datasets], opt.close_mosaic,
                                           objects)
            logger.info(colorstr('data plan: ') + plan)
            (save_dir / 'data_plan.txt').write_text(plan + '\n')
        if opt.resume and ckpt_data_signature not in (None, data_signature):
            logger.warning('WARNING: the train_sources config differs from the one this run was started with, '
                           'resumed training will not draw the data the original run would have')
    else:
        dataloader, dataset = create_dataloader(train_path, imgsz, batch_size, gs, opt,
                                                hyp=hyp, augment=True, cache=opt.cache_images, rect=opt.rect,
                                                rank=rank, world_size=opt.world_size, workers=opt.workers,
                                                image_weights=opt.image_weights, quad=opt.quad,
                                                prefix=colorstr('train: '), cache_path=opt.train_cache_path,
                                                label_folder_name=opt.label_folder_name, seed=data_seed,
                                                resize=parse_resize(data_dict.get('resize', 'fit')),
                                                fg_crop_prob=float(data_dict.get('fg_crop_prob', 0.5)),
                                                mosaic_max_cells=int(data_dict.get('mosaic_max_cells', 6)),
                                                invert_prob=data_dict.get('px_inversion_prob', 0.0),
                                                invert_border=data_dict.get('inversion_border'),
                                                gray_prob=data_dict.get('to_gray', 0.0),
                                                jpeg_prob=data_dict.get('jpeg_prob', 0.0),
                                                jpeg_quality=data_dict.get('jpeg_quality'),
                                                jpeg_stage=data_dict.get('jpeg_stage', 'sample'),
                                                sensor_profile=parse_sensor(data_dict, 'train'))
        data_signature = None
    mlc = np.concatenate(dataset.labels, 0)[:, 0].max()  # max label class
    nb = len(dataloader)  # number of batches
    train_class_frames = class_frames(dataset.labels, nc) if nc > 1 else None  # for mAP per class-frequency group
    assert mlc < nc, 'Label class %g exceeds nc=%g in %s. Possible class labels are 0-%g' % (mlc, nc, opt.data, nc - 1)
    if distiller:  # e.g. a P6 teacher (stride 64) needs input sizes that are multiples of 64
        assert imgsz % distiller.stride == 0, f'--img-size {imgsz} must be a multiple of the teacher stride {distiller.stride}'
        assert distiller.stride <= gs or not (opt.rect or opt.quad), \
            f'--rect / --quad batches are not multiples of the teacher stride {distiller.stride}'

    # Process 0
    # validation batch size and workers (default: twice the training batch, as upstream, and --workers)
    val_bs = opt.val_batch_size or batch_size * 2
    val_workers = opt.val_workers or opt.workers
    if rank in [-1, 0]:
        logger.info(colorstr('validation: ') + f'batch size {val_bs}, {val_workers} workers per val loader' +
                    (' (--val-batch-size / --val-workers)' if opt.val_batch_size or opt.val_workers else
                     ' (defaults: twice --batch-size, --workers)'))
    source_val = []  # [(name, loader)] of sources with a val path that do not decide fitness: reported only
    fit_val, fit_val_policy = [], None  # val_policy: its sources' [(name, loader)], see policy_validation()
    if rank in [-1, 0]:
        if mixed:  # the target's val (or val_policy's sources) drives fitness / best.pt
            fit_names = [src.name for src in mixed.fitness_sources]
            fit_val = [(src.name, create_val_dataloader(src, imgsz_test, val_bs, gs, opt, hyp=hyp,
                                                        cache=opt.cache_images and not opt.notest,
                                                        world_size=opt.world_size, workers=val_workers,
                                                        prefix=colorstr(f'val[{src.name}]: ')))
                       for src in mixed.fitness_sources]
            testloader = fit_val[0][1]
            source_val = [(src.name, create_val_dataloader(src, imgsz_test, val_bs, gs, opt, hyp=hyp,
                                                           world_size=opt.world_size, workers=val_workers,
                                                           prefix=colorstr(f'val[{src.name}]: ')))
                          for src in mixed.sources if src.name not in fit_names and src.val]
            if mixed.val_policy is not None:
                vp = mixed.val_policy
                w = vp.source_weights({n: len(ld.dataset) for n, ld in fit_val})
                logger.info(colorstr('val_policy: ') + f'fitness = {vp.combine} of ' + ', '.join(
                    f'{n} ({len(ld.dataset)} images' + (f', weight {x:.3g})' if vp.combine in ('mean', 'geomean')
                                                        else ')') for (n, ld), x in zip(fit_val, w)) +
                            ('; other val sets reported only: ' + ', '.join(n for n, _ in source_val)
                             if source_val else ''))
                fit_val_policy = vp
            else:
                fit_val = []
        else:
            testloader = create_dataloader(test_path, imgsz_test, val_bs, gs, opt,  # testloader
                                           hyp=hyp, cache=opt.cache_images and not opt.notest, rect=True, rank=-1,
                                           world_size=opt.world_size, workers=val_workers,
                                           pad=0.5, prefix=colorstr('val: '),
                                           cache_path=opt.test_cache_path, label_folder_name=opt.label_folder_name,
                                           seed=data_seed, resize=parse_resize(data_dict.get('resize', 'fit')),
                                           gray_prob=data_dict.get('to_gray', 0.0))[0]  # gray if to_gray is 1

        for name, loader in [('val', testloader)] + [(f'val[{n}]', ld) for n, ld in fit_val + source_val]:
            check_label_classes(loader.dataset.labels, nc, name)  # e.g. a 6-class val set for a 1-class model

        # Where every label cache of this run lives (to clean up afterwards)
        caches = [d.cache_file for d in (dataset.datasets if mixed else [dataset])] + \
                 [testloader.dataset.cache_file] + [loader.dataset.cache_file for _, loader in source_val + fit_val]
        logger.info(colorstr('label caches: ') + ', '.join(dict.fromkeys(str(c) for c in caches)))

        if not opt.resume:
            labels = np.concatenate(dataset.labels, 0)
            c = torch.tensor(labels[:, 0])  # classes
            # cf = torch.bincount(c.long(), minlength=nc) + 1.  # frequency
            # model._initialize_biases(cf.to(device))
            if plots:
                #plot_labels(labels, names, save_dir, loggers)
                if tb_writer:
                    tb_writer.add_histogram('classes', c, 0)

            # Anchors
            if distiller:
                logger.info('autoanchor: skipped, the student uses the teacher\'s anchors')
            elif not opt.noautoanchor:
                check_anchors(dataset.target_dataset if mixed else dataset, model=model, thr=hyp['anchor_t'],
                              imgsz=imgsz)
            model.half().float()  # pre-reduce anchor precision

    # DDP mode
    if cuda and rank != -1:
        model = DDP(model, device_ids=[opt.local_rank], output_device=opt.local_rank,
                    # nn.MultiheadAttention incompatibility with DDP https://github.com/pytorch/pytorch/issues/26698
                    find_unused_parameters=any(isinstance(layer, nn.MultiheadAttention) for layer in model.modules()))

    # Model parameters
    hyp['box'] *= 3. / nl  # scale to layers
    hyp['cls'] *= nc / 80. * 3. / nl  # scale to classes and layers
    hyp['obj'] *= (imgsz / 640) ** 2 * 3. / nl  # scale to image size and layers
    hyp['label_smoothing'] = opt.label_smoothing
    model.nc = nc  # attach number of classes to model
    model.hyp = hyp  # attach hyperparameters to model
    model.gr = 1.0  # iou loss ratio (obj_loss = 1.0 or iou)
    model.class_weights = labels_to_class_weights(dataset.labels, nc).to(device) * nc  # attach class weights
    model.names = names

    # Start training
    t0 = time.time()
    stopped_early = False
    run_timer = RunTimer(save_dir, opt, torch.cuda.get_device_name(device) if device.type == 'cuda' else device.type,
                         start_epoch, epochs) if rank in [-1, 0] else None
    nw = warmup_iterations(hyp, nb, epochs)  # max(warmup_epochs, 1k iterations), see warmup_iterations()
    # nw = min(nw, (epochs - start_epoch) / 2 * nb)  # limit warmup to < 1/2 of training
    maps = np.zeros(nc)  # mAP per class
    results = (0, 0, 0, 0, 0, 0, 0)  # P, R, mAP@.5, mAP@.5-.95, val_loss(box, obj, cls)
    area_results = []  # per object-area metrics, see --area-int
    best_epoch = start_epoch - 1  # last epoch fitness improved, see --patience (restarts counting on --resume)
    # Fitness smoothing (--fitness-smooth / val_policy smooth:): best.pt from the best window of k validated epochs
    k_smooth = opt.fitness_smooth or (mixed.val_policy.smooth if mixed and mixed.val_policy else 0)
    if opt.fitness_smooth and mixed and mixed.val_policy and mixed.val_policy.smooth:
        assert opt.fitness_smooth == mixed.val_policy.smooth, \
            f'--fitness-smooth {opt.fitness_smooth} and val_policy smooth: {mixed.val_policy.smooth} differ: set one'
    smoother = None
    if k_smooth and rank in [-1, 0]:
        if opt.evolve or opt.nosave:
            logger.warning(f'fitness smoothing is off with {"--evolve" if opt.evolve else "--nosave"} '
                           f'(it needs every epoch\'s checkpoint): best.pt is the best single epoch')
        else:
            if opt.resume and smooth_state is None:
                logger.warning('fitness smoothing: the resumed checkpoint has no window history, windows start afresh')
            smoother = FitnessSmoother(k_smooth, smooth_state)
            if opt.close_mosaic and 0 < opt.close_mosaic < k_smooth:
                logger.warning(f'fitness smoothing: --close-mosaic {opt.close_mosaic} is shorter than the window '
                               f'({k_smooth}): its epochs count as one shorter, noisier window at the end')
            logger.info(colorstr('fitness smoothing: ') + f'best.pt = the best epoch of the best window of {k_smooth} '
                        f'validated epochs (by mean fitness' + (', not spanning the --close-mosaic switch)'
                                                                 if opt.close_mosaic else ')'))
    recent = wdir / 'recent'  # fitness smoothing: the last k epochs' checkpoints (best.pt candidates)
    scheduler.last_epoch = start_epoch - 1 + (replay_epoch is not None)  # do not move (replay: no scheduler step)
    scaler = amp.GradScaler(enabled=cuda)
    compute_loss_ota = ComputeLossOTA(model)  # init loss class
    compute_loss = ComputeLoss(model)  # init loss class
    logger.info(f'Image sizes {imgsz} train, {imgsz_test} test\n'
                f'Using {dataloader.num_workers} dataloader workers\n'
                f'Logging results to {save_dir}\n'
                f'Starting training for {epochs} epochs...')
    torch.save(model, wdir / 'init.pt')
    usage_before = usage_totals(dataset)  # data loader usage counters, reported every epoch
    # source of each image path, to count the samples / objects per source the training loop consumes
    usage_names = dataset.names if mixed else ['train']
    source_of = {}
    for k, d in enumerate(dataset.datasets if mixed else [dataset]):
        for f in d.img_files:
            source_of.setdefault(f, k)
    epoch = start_epoch - 1  # (no epoch left: resumed from the final epoch's checkpoint saved before validating)
    if start_epoch >= epochs and rank in [-1, 0]:
        logger.warning(f'every epoch is already trained ({weights} was saved before its final validation, which did '
                       f'not finish): nothing to train; test it with test.py --weights {last}, or resume with '
                       f'--recover-validation to validate the final epoch (so it can be picked for best.pt)')
    if replay_epoch is not None and rank in [-1, 0]:  # rows a kill after them left behind: written once, again, below
        drop_epoch_rows(save_dir, replay_epoch)
    fi_start = fi_start_saved  # --val-start: fitness of the starting weights (validated once, at the run's start)
    if opt.val_start and rank in [-1, 0] and not opt.resume:
        fi_start = start_evaluation(
            ema.ema, fit_val_policy, fit_val, testloader, nc, opt,
            dict(data=data_dict, batch_size=val_bs, imgsz=imgsz_test, single_cls=opt.single_cls, save_dir=save_dir,
                 v5_metric=opt.v5_metric, area_int=opt.area_int, class_frames=train_class_frames), save_dir, weights)
    for epoch in range(start_epoch, epochs):  # epoch ------------------------------------------------------------------
        t_epoch = time.time()
        model.train()
        replaying = epoch == replay_epoch  # --recover-validation: this epoch is validated only (trained already)

        # Unfreeze frozen layers (optional)
        if frozen and opt.unfreeze_epoch and epoch >= opt.unfreeze_epoch:
            for v in model.parameters():
                v.requires_grad = True  # already in the optimizer param groups
            frozen = False
            logger.info(f'Unfreezing all layers from epoch {epoch}')

        # Turn off mosaic, mixup and paste-in for the last epochs (optional)
        if opt.close_mosaic and dataset.mosaic and epoch >= epochs - opt.close_mosaic:
            logger.info(f'Closing mosaic for the last {epochs - epoch} epochs')
            dataset.close_mosaic()
            pbar = None
            dataloader = rebuild_loader(dataloader, epoch=epoch + replaying)  # workers hold their own dataset copy

        # Update image weights (optional)
        if opt.image_weights and not replaying:
            # Generate indices
            if rank in [-1, 0]:
                cw = model.class_weights.cpu().numpy() * (1 - maps) ** 2 / nc  # class weights
                iw = labels_to_image_weights(dataset.labels, nc=nc, class_weights=cw)  # image weights
                dataset.indices = random.choices(range(dataset.n), weights=iw, k=dataset.n)  # rand weighted idx
            # Broadcast if DDP
            if rank != -1:
                indices = (torch.tensor(dataset.indices) if rank == 0 else torch.zeros(dataset.n)).int()
                dist.broadcast(indices, 0)
                if rank != 0:
                    dataset.indices = indices.cpu().numpy()

        # Update mosaic border
        # b = int(random.uniform(0.25 * imgsz, 0.75 * imgsz + gs) // gs * gs)
        # dataset.mosaic_border = [b - imgsz, -b]  # height, width borders

        mloss = torch.zeros(4, device=device)  # mean losses
        mkd = torch.zeros(3, device=device)  # mean distillation losses
        seen = np.zeros((len(usage_names), 2), dtype=np.int64)  # samples, objects consumed per source this epoch
        if rank != -1 and not replaying:
            dataloader.sampler.set_epoch(epoch)
        pbar = enumerate([] if replaying else dataloader)
        logger.info(('\n' + '%10s' * 8) % ('Epoch', 'gpu_mem', 'box', 'obj', 'cls', 'total', 'labels', 'img_size'))
        if rank in [-1, 0]:
            pbar = tqdm(pbar, total=nb)  # progress bar
        optimizer.zero_grad()
        for i, (imgs, targets, paths, _) in pbar:  # batch -------------------------------------------------------------
            if not opt.quad:  # per-source usage (quad batches merge images)
                n_obj = np.bincount(targets[:, 0].long().numpy(), minlength=len(paths))
                for j, f in enumerate(paths):
                    seen[source_of.get(f, 0)] += (1, n_obj[j])
            ni = i + nb * epoch  # number integrated batches (since train start)
            imgs = imgs.to(device, non_blocking=True).float() / 255.0  # uint8 to float32, 0-255 to 0.0-1.0

            # Warmup
            if nw and ni <= nw:  # (nw 0: no warmup, only with warmup_epochs 0 and warmup_min_iters 0)
                xi = [0, nw]  # x interp
                # model.gr = np.interp(ni, xi, [0.0, 1.0])  # iou loss ratio (obj_loss = 1.0 or iou)
                accumulate = max(1, np.interp(ni, xi, [1, nbs / total_batch_size]).round())
                for j, x in enumerate(optimizer.param_groups):
                    # bias lr falls from 0.1 to lr0, all other lrs rise from 0.0 to lr0
                    x['lr'] = np.interp(ni, xi, [hyp['warmup_bias_lr'] if j == 2 else 0.0, x['initial_lr'] * lf(epoch)])
                    if 'momentum' in x:
                        x['momentum'] = np.interp(ni, xi, [hyp['warmup_momentum'], hyp['momentum']])

            # Multi-scale
            if opt.multi_scale:
                ms = max(gs, distiller.stride) if distiller else gs  # sizes the teacher can take too
                sz = random.randrange(int(imgsz * 0.5), int(imgsz * 1.5) + ms) // ms * ms  # ints: python>=3.12 rejects floats
                sf = sz / max(imgs.shape[2:])  # scale factor
                if sf != 1:
                    ns = [math.ceil(x * sf / ms) * ms for x in imgs.shape[2:]]  # new shape (stretched to gs-multiple)
                    imgs = F.interpolate(imgs, size=ns, mode='bilinear', align_corners=False)

            # Forward
            with amp.autocast(enabled=cuda):
                pred = model(imgs)  # forward
                if 'loss_ota' not in hyp or hyp['loss_ota'] == 1:
                    loss, loss_items = compute_loss_ota(pred, targets.to(device), imgs)  # loss scaled by batch_size
                else:
                    loss, loss_items = compute_loss(pred, targets.to(device))  # loss scaled by batch_size
                if distiller:
                    loss_kd, kd_items = distiller(imgs, pred)
                    loss = loss + loss_kd
                    mkd = (mkd * i + kd_items) / (i + 1)  # mean distillation losses (box, obj, cls)
                if rank != -1:
                    loss *= opt.world_size  # gradient averaged between devices in DDP mode
                if opt.quad:
                    loss *= 4.

            # Backward
            scaler.scale(loss).backward()

            # Optimize
            if ni % accumulate == 0:
                if opt.clip_grad > 0:
                    scaler.unscale_(optimizer)  # clip the true gradients, not the AMP-scaled ones
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=opt.clip_grad)
                scaler.step(optimizer)  # optimizer.step
                scaler.update()
                optimizer.zero_grad()
                if ema:
                    ema.update(model)

            # Print
            if rank in [-1, 0]:
                mloss = (mloss * i + loss_items) / (i + 1)  # update mean losses
                mem = '%.3gG' % (torch.cuda.memory_reserved() / 1E9 if torch.cuda.is_available() else 0)  # (GB)
                s = ('%10s' * 2 + '%10.4g' * 6) % (
                    '%g/%g' % (epoch, epochs - 1), mem, *mloss, targets.shape[0], imgs.shape[-1])
                pbar.set_description(s)

                # Plot
                if plots and ni < 10:
                    f = save_dir / f'train_batch{ni}.jpg'  # filename
                    Thread(target=plot_images, args=(imgs, targets, paths, f), daemon=True).start()
                    # if tb_writer:
                    #     tb_writer.add_image(f, result, dataformats='HWC', global_step=epoch)
                    #     tb_writer.add_graph(torch.jit.trace(model, imgs, strict=False), [])  # add model graph
                elif plots and ni == 10 and wandb_logger.wandb:
                    wandb_logger.log({"Mosaics": [wandb_logger.wandb.Image(str(x), caption=x.name) for x in
                                                  save_dir.glob('train*.jpg') if x.exists()]})

            # end batch ------------------------------------------------------------------------------------------------
        # end epoch ----------------------------------------------------------------------------------------------------

        if replaying:  # the training losses and learning rates as the interrupted run had them
            s, lr = pending['s'], pending['lr']
            mloss = torch.tensor(pending['mloss'], device=device)
        if rank in [-1, 0] and not replaying:  # what the data loader actually used this epoch (this process's workers)
            usage_now = usage_totals(dataset)
            usage = usage_report({n: tuple(int(x) for x in seen[k]) for k, n in enumerate(usage_names)}, usage_now,
                                 usage_before)
            usage_before = usage_now
            logger.info(colorstr('data used: ') + f'epoch {epoch}\n{usage}')
            with open(save_dir / 'data_usage.txt', 'a') as f:
                f.write(f'epoch {epoch}/{epochs - 1}\n{usage}\n')

        if distiller and rank in [-1, 0] and not replaying:  # not part of results.txt (fixed columns), see TensorBoard train/distill_*
            logger.info(f'distill loss (box, obj, cls): {", ".join(f"{x:.4g}" for x in mkd.tolist())} '
                        f'(x {distiller.weight} in the total loss)')
            for x, tag in zip(mkd.tolist(), ('train/distill_box', 'train/distill_obj', 'train/distill_cls')):
                if tb_writer:
                    tb_writer.add_scalar(tag, x, epoch)
                if wandb_logger.wandb:
                    wandb_logger.log({tag: x})

        # Scheduler
        if not replaying:  # (replay: the checkpoint's optimizer already holds the next epoch's learning rates)
            lr = [x['lr'] for x in optimizer.param_groups]  # for tensorboard
            scheduler.step()

        # DDP process 0 or single-GPU
        t_val = time.time()
        if rank in [-1, 0]:
            # mAP
            ema.update_attr(model, include=['yaml', 'nc', 'hyp', 'gr', 'names', 'stride', 'class_weights'])
            final_epoch = epoch + 1 == epochs
            save_epoch = (not opt.nosave) or (final_epoch and not opt.evolve)

            def make_ckpt(pending_train=None):
                return {'epoch': epoch,
                        'best_fitness': best_fitness,
                        'training_results': results_file.read_text() if results_file.exists() else '',
                        'model': deepcopy(model.module if is_parallel(model) else model).half(),
                        'ema': deepcopy(ema.ema).half(),
                        'updates': ema.updates,
                        'optimizer': optimizer.state_dict(),
                        'data_signature': data_signature,
                        'fitness_smooth': smoother.state() if smoother is not None else None,
                        'val_start_fitness': None if fi_start is None else float(fi_start),
                        # saved before validating: what --recover-validation needs to validate this epoch on resume
                        'val_pending': pending_train is not None,
                        'pending_train': pending_train,
                        'wandb_id': wandb_logger.wandb_run.id if wandb_logger.wandb else None}

            if save_epoch and (not opt.notest or final_epoch):
                # the epoch's weights on disk before validating: a crash there (e.g. the OOM killer, which no
                # exception handler sees) loses no training. Rewritten with the validation result below.
                torch.save(make_ckpt({'s': s, 'mloss': mloss.tolist(), 'lr': [float(x) for x in lr]}), last)
            policy_rows = []  # val_policy: [(source, results, fitness)]
            if (not opt.notest or final_epoch) and fit_val_policy is not None:  # fitness from several val sets
                wandb_logger.current_epoch = epoch + 1
                results, maps, area_results, fi_policy, policy_rows, policy_w = policy_validation(
                    fit_val_policy, fit_val, nc, opt,
                    dict(data=data_dict, batch_size=val_bs, imgsz=imgsz_test, model=ema.ema,
                         single_cls=opt.single_cls, save_dir=save_dir, verbose=nc < 50 and final_epoch, plots=False,
                         compute_loss=compute_loss, v5_metric=opt.v5_metric, area_int=opt.area_int,
                         class_frames=train_class_frames))
                logger.info(colorstr('val_policy: ') + f'fitness {fi_policy:.4g} ({fit_val_policy.combine} of ' +
                            ', '.join(f'{n} {f:.4g}' for n, _, f in policy_rows) +
                            (f'; worst {min(policy_rows, key=lambda x: x[2])[0]})' if len(policy_rows) > 1 else ')'))
            elif not opt.notest or final_epoch:  # Calculate mAP
                wandb_logger.current_epoch = epoch + 1
                results, maps, times, area_results = test.test(data_dict,
                                                 batch_size=val_bs,
                                                 imgsz=imgsz_test,
                                                 model=ema.ema,
                                                 single_cls=opt.single_cls,
                                                 dataloader=testloader,
                                                 save_dir=save_dir,
                                                 verbose=nc < 50 and final_epoch,
                                                 plots=False,  # drawn on best.pt when the run ends: best_curves()
                                                 wandb_logger=wandb_logger,
                                                 compute_loss=compute_loss,
                                                 is_coco=is_coco,
                                                 v5_metric=opt.v5_metric,
                                                 area_int=opt.area_int,
                                                 class_frames=train_class_frames)
            if not opt.notest or final_epoch:
                # Other sources' val sets (opt-in): forgetting / retention monitoring, not used for fitness
                rows = [(n, r[:4], f'{f:.4g}') for n, r, f in policy_rows]  # val_policy sources: fitness each
                for name, loader in source_val:
                    logger.info(colorstr(f'val[{name}]: ') + 'not used for fitness')
                    r_src = test.test(data_dict, batch_size=val_bs, imgsz=imgsz_test, model=ema.ema,
                                      single_cls=opt.single_cls, dataloader=loader, save_dir=save_dir, verbose=False,
                                      plots=False, v5_metric=opt.v5_metric)[0]
                    rows.append((name, r_src[:4], '-'))
                if policy_rows:  # the combined row: what results.txt and best.pt use
                    rows.append((f'[{fit_val_policy.combine}]', results[:4], f'{fi_policy:.4g}'))
                if rows:
                    with open(save_dir / 'source_results.txt', 'a') as f:
                        if f.tell() == 0:
                            f.write(('%10s' * 2 + '%12s' * 5 + '\n') % ('epoch', 'source', 'P', 'R', 'mAP@.5',
                                                                        'mAP@.5:.95', 'fitness'))
                        for name, r4, fit in rows:
                            f.write(('%10s' * 2 + '%12.4g' * 4 + '%12s\n') % (f'{epoch}/{epochs - 1}', name, *r4, fit))
                for name, r4, fit in rows:
                    if name.startswith('['):
                        continue
                    for x, tag in zip(list(r4) + ([float(fit)] if fit != '-' else []),
                                      ('precision', 'recall', 'mAP_0.5', 'mAP_0.5:0.95', 'fitness')):
                        if tb_writer:
                            tb_writer.add_scalar(f'metrics_source/{name}/{tag}', x, epoch)
                        if wandb_logger.wandb:
                            wandb_logger.log({f'metrics_source/{name}/{tag}': x})

            t_val_end = time.time()  # validation (all val sets) done; the checkpoint saves follow
            # Write
            with open(results_file, 'a') as f:
                f.write(s + '%10.4g' * 7 % results + '\n')  # append metrics, val_loss
            if len(opt.name) and opt.bucket:
                os.system('gsutil cp %s gs://%s/results/results%s.txt' % (results_file, opt.bucket, opt.name))

            # Log
            tags = ['train/box_loss', 'train/obj_loss', 'train/cls_loss',  # train loss
                    'metrics/precision', 'metrics/recall', 'metrics/mAP_0.5', 'metrics/mAP_0.5:0.95',
                    'val/box_loss', 'val/obj_loss', 'val/cls_loss',  # val loss
                    'x/lr0', 'x/lr1', 'x/lr2']  # params
            for x, tag in zip(list(mloss[:-1]) + list(results) + lr, tags):
                if tb_writer:
                    tb_writer.add_scalar(tag, x, epoch)  # tensorboard
                if wandb_logger.wandb:
                    wandb_logger.log({tag: x})  # W&B
            if area_results:
                for b in area_results:
                    for k, name in ('p', 'precision'), ('r', 'recall'), ('map50', 'mAP_0.5'), ('map', 'mAP_0.5:0.95'):
                        if b['nt']:  # no metrics for bins without labels
                            tag = f"metrics_area/{b['name']}/{name}"
                            if tb_writer:
                                tb_writer.add_scalar(tag, b[k], epoch)
                            if wandb_logger.wandb:
                                wandb_logger.log({tag: b[k]})
                with open(save_dir / 'area_results.txt', 'a') as f:  # not results*.txt, see plot_results()
                    if f.tell() == 0:
                        f.write(('%10s' * 2 + '%12s' * 5 + '\n') % ('epoch', 'area', 'labels', 'P', 'R', 'mAP@.5',
                                                                    'mAP@.5:.95'))
                    for b in area_results:
                        f.write(('%10s' * 2 + '%12i' + '%12.4g' * 4 + '\n') % (
                            f'{epoch}/{epochs - 1}', b['name'], b['nt'], b['p'], b['r'], b['map50'], b['map']))

            # Update best mAP
            # weighted combination of [P, R, mAP@.5, mAP@.5-.95], per area bin if --fitness-area-weights
            fi = fi_policy if policy_rows else \
                area_fitness(results, area_results, opt.fitness_metric_weights, opt.fitness_area_weights)
            validated = not opt.notest or final_epoch
            pick = None  # fitness smoothing: the epoch to copy to best.pt now
            if smoother is None:  # as upstream: best.pt on a new best and on ties with it (e.g. fitness still 0)
                if fi > best_fitness:
                    best_fitness = fi
                    best_epoch = epoch
                new_best = bool(np.all(best_fitness == fi))
            elif validated:
                seg = int(bool(opt.close_mosaic) and epoch >= epochs - opt.close_mosaic)
                w = smoother.update(epoch, float(np.ravel(fi)[0]), seg, final=final_epoch)
                new_best = bool(w and w['improved'])
                if new_best:
                    best_fitness, best_epoch, pick = w['mean'], epoch, w['pick']
                elif final_epoch:
                    pick = smoother.fallback()
                    if pick is not None:
                        logger.info(f'fitness smoothing: fewer than {smoother.k} validated epochs, best.pt is the best '
                                    f'single epoch ({pick})')
                if w:
                    b = smoother.best
                    logger.info(colorstr('fitness window: ') + f'epochs {w["window"][0]}-{w["window"][1]} mean '
                                f'{w["mean"]:.4g}' + (f', new best: best.pt = epoch {w["pick"]} (its fitness '
                                                      f'{w["pick_fitness"]:.4g})' if new_best else
                                                      f'; best: epochs {b["window"][0]}-{b["window"][1]} mean '
                                                      f'{b["mean"]:.4g}, best.pt = epoch {b["pick"]}'))
                    with open(save_dir / 'fitness_smooth.txt', 'a') as f:
                        if f.tell() == 0:
                            f.write(('%10s' * 2 + '%12s' * 3 + '\n') % ('epoch', 'window', 'mean', 'best.pt', 'fitness'))
                        f.write(('%10s' * 2 + '%12.4g%12s%12.4g\n') % (
                            epoch, f'{w["window"][0]}-{w["window"][1]}', w['mean'], smoother.best['pick'],
                            smoother.best['pick_fitness']))
            else:
                new_best = False
            wandb_logger.end_epoch(best_result=new_best)

            # Save model
            if save_epoch:  # if save
                ckpt = make_ckpt()

                # Save best, then last (until last.pt is replaced it still records this epoch's validation as
                # pending, so --recover-validation can redo it after a kill here), and delete
                if smoother is None:
                    if new_best:
                        torch.save(ckpt, best)
                    if new_best and (epoch >= 200):
                        torch.save(ckpt, wdir / 'best_{:03d}.pt'.format(epoch))
                elif validated:  # keep this epoch's checkpoint while a window may still pick it
                    recent.mkdir(exist_ok=True)
                    torch.save(ckpt, recent / f'epoch_{epoch:03d}.pt')
                    if pick is not None:
                        shutil.copy2(recent / f'epoch_{pick:03d}.pt', best)
                        if pick >= 200:
                            shutil.copy2(recent / f'epoch_{pick:03d}.pt', wdir / 'best_{:03d}.pt'.format(pick))
                    keep = smoother.keep()
                    for f in recent.glob('epoch_*.pt'):
                        if int(f.stem.split('_')[1]) not in keep:
                            f.unlink()
                torch.save(ckpt, last)
                if epoch == 0:
                    torch.save(ckpt, wdir / 'epoch_{:03d}.pt'.format(epoch))
                elif ((epoch+1) % 25) == 0:
                    torch.save(ckpt, wdir / 'epoch_{:03d}.pt'.format(epoch))
                elif epoch >= (epochs-5):
                    torch.save(ckpt, wdir / 'epoch_{:03d}.pt'.format(epoch))
                elif opt.save_period > 0 and (epoch + 1) % opt.save_period == 0:
                    torch.save(ckpt, wdir / 'epoch_{:03d}.pt'.format(epoch))
                if wandb_logger.wandb:
                    if ((epoch + 1) % opt.save_period == 0 and not final_epoch) and opt.save_period != -1:
                        wandb_logger.log_model(
                            last.parent, opt, epoch, fi, best_model=new_best)
                del ckpt
            run_timer.epoch(epoch, t_val - t_epoch, t_val_end - t_val, time.time() - t_val_end)

        # Early stopping (optional), only rank 0 knows the fitness
        if opt.patience and not opt.notest:
            stop = int(rank in [-1, 0] and patience_stop(epoch, best_epoch, opt.patience, smoother,
                                                         opt.patience_after_window))
            if rank != -1:  # every DDP rank must leave the loop together
                stop_t = torch.tensor([stop], device=device)
                dist.broadcast(stop_t, 0)
                stop = int(stop_t.item())
            if stop:
                best_msg = f'best epoch {best_epoch}' if best_epoch >= start_epoch else 'no improvement this run'
                logger.info(f'Early stopping at epoch {epoch}: no fitness improvement for {opt.patience} epochs, '
                            f'{best_msg}')
                stopped_early = True
                break

        # end epoch ----------------------------------------------------------------------------------------------------
    # end training
    if rank in [-1, 0]:
        # Plots
        if plots:
            plot_results(save_dir=save_dir)  # save as results.png
            if wandb_logger.wandb:
                files = ['results.png', 'confusion_matrix.png', *[f'{x}_curve.png' for x in ('F1', 'PR', 'P', 'R')]]
                wandb_logger.log({"Results": [wandb_logger.wandb.Image(str(save_dir / f), caption=f) for f in files
                                              if (save_dir / f).exists()]})
        # Test best.pt
        logger.info('%g epochs completed in %.3f hours.\n' % (epoch - start_epoch + 1, (time.time() - t0) / 3600))
        if opt.data.endswith('coco.yaml') and nc == 80:  # if COCO
            for m in (last, best) if best.exists() else (last):  # speed, mAP tests
                results, _, _, _ = test.test(opt.data,
                                          batch_size=val_bs,
                                          imgsz=imgsz_test,
                                          conf_thres=0.001,
                                          iou_thres=0.7,
                                          model=attempt_load(m, device).half(),
                                          single_cls=opt.single_cls,
                                          dataloader=testloader,
                                          save_dir=save_dir,
                                          save_json=True,
                                          plots=False,
                                          is_coco=is_coco,
                                          v5_metric=opt.v5_metric)

        if smoother is not None:
            shutil.rmtree(recent, ignore_errors=True)
            if smoother.best is not None:
                b = smoother.best
                logger.info(colorstr('fitness smoothing: ') + f'best.pt = epoch {b["pick"]} (fitness '
                            f'{b["pick_fitness"]:.4g}), from epochs {b["window"][0]}-{b["window"][1]} (mean '
                            f'{b["mean"]:.4g}: the less optimistic estimate)')
        if fi_start is not None:  # --val-start: the starting weights against the selected best.pt, same metric
            if smoother is not None and smoother.best is not None:
                sel_epoch, sel_fi = smoother.best['pick'], smoother.best['pick_fitness']
            elif smoother is None and best.exists():  # (saved on a new best and on ties with it)
                sel_epoch, sel_fi = torch_load(best, map_location='cpu')['epoch'], float(np.ravel(best_fitness)[0])
            else:
                sel_epoch = sel_fi = None
            msg = ('no best.pt was selected in this run' if sel_fi is None else
                   f'best.pt = epoch {sel_epoch}, fitness {sel_fi:.4g}; starting weights {fi_start:.4g}; difference '
                   f'{sel_fi - fi_start:+.4g}' + ('' if sel_fi > fi_start else
                                                  ' (no improvement over the starting weights)'))
            logger.info(colorstr('val start: ') + msg)
            with open(save_dir / 'val_start.txt', 'a') as f:
                f.write(f'\nend of run: {msg}\n')
        # Strip optimizers
        final = best if best.exists() else last  # final model
        for f in last, best:
            if f.exists():
                strip_optimizer(f)  # strip optimizers

        # Final test (sources with test:): once, on the final model, reported in final_test.txt only
        if mixed and any(src.test for src in mixed.sources) and not opt.evolve:
            final_test(mixed, data_dict, final, save_dir, imgsz_test, val_bs, gs, opt, hyp, device)
        # Curves of the final model: written last, so they mean the run is done (see best_curves())
        if plots:
            best_curves(fit_val, testloader, data_dict, final, save_dir, imgsz_test, val_bs, opt, device,
                        wandb_logger)
        if opt.bucket:
            os.system(f'gsutil cp {final} gs://{opt.bucket}/weights')  # upload
        if wandb_logger.wandb and not opt.evolve:  # Log the stripped model
            wandb_logger.wandb.log_artifact(str(final), type='model',
                                            name='run_' + wandb_logger.wandb_run.id + '_model',
                                            aliases=['last', 'best', 'stripped'])
        wandb_logger.finish_run()
        run_timer.end('early-stopped' if stopped_early else 'finished', wall_s=time.time() - t_session)
        logger.info(f'Run bookkeeping: {save_dir / "data.yaml"}, {save_dir / "epoch_times.txt"}, '
                    f'{save_dir / "run_info.yaml"}')
    else:
        dist.destroy_process_group()
    torch.cuda.empty_cache()
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=str, default='yolo7.pt', help='initial weights path')
    parser.add_argument('--transfer-head', action='store_true',
                        help='--weights with other classes: copy the head\'s box / objectness outputs and the classes '
                             'with the same name (or --class-map) into the new head; other classes start fresh')
    parser.add_argument('--class-map', nargs='+', default=None, metavar='OLD=NEW',
                        help='--transfer-head: checkpoint class -> data yaml class (names or indices), in addition to '
                             'identical names, e.g. --class-map vehicle=car vehicle=truck (one old class may start '
                             'several new ones), or a yaml file {old: new} / {old: [new, ...]}')
    parser.add_argument('--cfg', type=str, default='', help='model.yaml path')
    parser.add_argument('--data', type=str, default='data/coco.yaml', help='data.yaml path')
    parser.add_argument('--hyp', type=str, default='data/hyp.scratch.p5.yaml', help='hyperparameters path')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=16, help='total batch size for all GPUs')
    parser.add_argument('--img-size', nargs='+', type=int, default=[640, 640], help='[train, test] image sizes')
    parser.add_argument('--rect', action='store_true', help='rectangular training')
    parser.add_argument('--resume', nargs='?', const=True, default=False, help='resume most recent training')
    parser.add_argument('--nosave', action='store_true', help='only save final checkpoint')
    parser.add_argument('--notest', action='store_true', help='only test final epoch')
    parser.add_argument('--noautoanchor', action='store_true', help='disable autoanchor check')
    parser.add_argument('--evolve', action='store_true', help='evolve hyperparameters')
    parser.add_argument('--bucket', type=str, default='', help='gsutil bucket')
    parser.add_argument('--cache-images', action='store_true', help='cache images for faster training')
    parser.add_argument('--image-weights', action='store_true', help='use weighted image selection for training')
    parser.add_argument('--device', default='', help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--multi-scale', action='store_true', help='vary img-size +/- 50%%')
    parser.add_argument('--single-cls', action='store_true', help='train multi-class data as single-class')
    parser.add_argument('--adam', action='store_true', help='use torch.optim.AdamW() optimizer')
    parser.add_argument('--sync-bn', action='store_true', help='use SyncBatchNorm, only available in DDP mode')
    parser.add_argument('--local_rank', type=int, default=-1, help='DDP parameter, do not modify')
    parser.add_argument('--workers', type=int, default=8, help='maximum number of dataloader workers')
    parser.add_argument('--project', default='runs/train', help='save to project/name')
    parser.add_argument('--entity', default=None, help='W&B entity')
    parser.add_argument('--name', default='exp', help='save to project/name')
    parser.add_argument('--exist-ok', action='store_true', help='existing project/name ok, do not increment')
    parser.add_argument('--quad', action='store_true', help='quad dataloader')
    parser.add_argument('--linear-lr', action='store_true', help='linear LR')
    parser.add_argument('--label-smoothing', type=float, default=0.0, help='Label smoothing epsilon')
    parser.add_argument('--upload_dataset', action='store_true', help='Upload dataset as W&B artifact table')
    parser.add_argument('--bbox_interval', type=int, default=-1, help='Set bounding-box image logging interval for W&B')
    parser.add_argument('--save-period', '--save_period', dest='save_period', type=int, default=-1,
                        help='also save weights/epoch_NNN.pt every N epochs (and log to W&B)')
    parser.add_argument('--artifact_alias', type=str, default="latest", help='version of dataset artifact to be used')
    parser.add_argument('--freeze', nargs='+', type=int, default=[0], help='Freeze layers: backbone of yolov7=50, first3=0 1 2')
    parser.add_argument('--v5-metric', action='store_true', help='assume maximum recall as 1.0 in AP calculation')
    parser.add_argument('--seed', type=int, nargs='?', const=42, default=None,
                        help='global training seed, implies --deterministic (bare --seed uses 42)')
    parser.add_argument('--deterministic', action='store_true',
                        help='reproducible training: cudnn.benchmark off, cudnn.deterministic on')
    parser.add_argument('--deterministic-algorithms', nargs='?', const='warn', default=None, choices=['warn', 'strict'],
                        help='also torch.use_deterministic_algorithms (slower; implies --deterministic): ops without a '
                             'deterministic version warn (default) or raise (strict)')
    parser.add_argument('--teacher', type=str, default='',
                        help='distill from this larger model (weights .pt with the same classes), see utils/distill.py')
    parser.add_argument('--distill-weight', type=float, default=1.0,
                        help='weight of the distillation loss relative to the detection loss')
    parser.add_argument('--keep-cache', action='store_true',
                        help='keep label caches after training (default: delete them when the run ends or is stopped)')
    parser.add_argument('--train-cache-path', type=str, default=None,
                        help='train labels cache: a .cache file or a directory (train_sources: one file per source, '
                             'see README.md, section 4); default: next to the labels')
    parser.add_argument('--test-cache-path', type=str, default=None,
                        help='val labels cache: a .cache file or a directory (train_sources: one file per source); '
                             'default: next to the labels')
    parser.add_argument('--area-int', nargs='+', type=float, default=None,
                        help='object area cut points in px^2 of the original image for per-area val metrics, '
                             'i.e. 300 650 1250 -> <300, 300<=A<650, 650<=A<1250, >=1250')
    parser.add_argument('--val-batch-size', type=int, default=0,
                        help='validation (and final test) batch size; default 0: twice --batch-size, as upstream. '
                             'GPU memory during validation scales with it: lower it when val uses far more than '
                             'training (e.g. native-resolution val frames larger than the training crops)')
    parser.add_argument('--val-workers', type=int, default=0,
                        help='dataloader workers of each val loader; default 0: --workers. Each worker holds its '
                             'own prefetched batches (host memory)')
    parser.add_argument('--fitness-smooth', type=int, default=0,
                        help='best.pt from the best window of N consecutive validated epochs (highest mean fitness), '
                             'its epoch with the highest fitness: a single lucky epoch cannot win (0: off). Windows '
                             'never span the --close-mosaic switch. Also val_policy: smooth: N in the data yaml')
    parser.add_argument('--fitness-metric-weights', nargs=4, type=float, default=DEFAULT_FITNESS_WEIGHTS,
                        help='fitness (best.pt, --evolve) weights for [P, R, mAP@.5, mAP@.5:.95], i.e. 0 0 1 0')
    parser.add_argument('--fitness-area-weights', nargs='+', type=float, default=None,
                        help='fitness weight per --area-int bin (one more than cut points), default: all objects')
    parser.add_argument('--close-mosaic', type=int, default=0, help='turn off mosaic (and mixup) for the last N epochs')
    parser.add_argument('--clip-grad', type=float, default=0.0, help='clip gradient norm to this value, i.e. 10.0')
    parser.add_argument('--recover-validation', action='store_true',
                        help='--resume: if the run stopped while validating an epoch (its checkpoint is saved before '
                             'validating), validate that epoch first, once, so its fitness counts for best.pt '
                             '(default: continue with the next epoch, that validation is lost)')
    parser.add_argument('--patience-after-window', action='store_true',
                        help='with --patience and fitness smoothing: count epochs without improvement only once the '
                             'first full window exists (default: from the start, so a run can stop before any window)')
    parser.add_argument('--fresh-start', action='store_true',
                        help='--weights from a mid-run (unstripped) checkpoint: load its EMA weights only, with a fresh '
                             'optimizer, EMA, epoch count and best fitness (default: those are restored, as upstream)')
    parser.add_argument('--val-start', action='store_true',
                        help='before training, validate the starting weights on the same val sets and fitness as '
                             'every epoch (val_start.txt); reporting only, training is unchanged')
    parser.add_argument('--patience', type=int, default=0, help='stop after N epochs without fitness improvement')
    parser.add_argument('--unfreeze-epoch', type=int, default=0, help='unfreeze --freeze layers from this epoch')
    parser.add_argument('--label-folder-name', type=str, default=DEFAULT_LABEL_FOLDER,
                        help="labels folder name, i.e. /dir/images/x.jpg -> /dir/<label-folder-name>/x.txt")
    opt = parser.parse_args()
    if opt.class_map and not opt.transfer_head:
        parser.error('--class-map needs --transfer-head')
    if opt.fitness_area_weights is not None:
        assert opt.area_int, '--fitness-area-weights needs --area-int'
        assert len(opt.fitness_area_weights) == len(area_bins(opt.area_int)), \
            f'--fitness-area-weights needs {len(area_bins(opt.area_int))} values, one per --area-int bin'
        assert not opt.evolve, '--fitness-area-weights is not supported with --evolve'
    if opt.seed is not None or opt.deterministic_algorithms:
        opt.deterministic = True

    # Set DDP variables
    opt.world_size = int(os.environ['WORLD_SIZE']) if 'WORLD_SIZE' in os.environ else 1
    opt.global_rank = int(os.environ['RANK']) if 'RANK' in os.environ else -1
    set_logging(opt.global_rank)
    if not opt.keep_cache and opt.global_rank in [-1, 0]:
        delete_label_caches_at_exit()  # stale caches (labels edited since) silently feed old labels to the next run
    if opt.train_cache_path and opt.train_cache_path == opt.test_cache_path and opt.train_cache_path.endswith('.cache'):
        logger.warning('WARNING: --train-cache-path and --test-cache-path are the same file: train and val labels would '
                       'overwrite each other\'s cache on every run. Use two files, or a directory for both')
    if opt.unfreeze_epoch:
        assert opt.freeze != [0], '--unfreeze-epoch needs --freeze'
        assert opt.local_rank == -1, '--unfreeze-epoch is not supported in DDP mode'
    #if opt.global_rank in [-1, 0]:
    #    check_git_status()
    #    check_requirements()

    # Resume
    wandb_run = check_wandb_resume(opt)
    assert not (opt.resume and opt.fresh_start), '--fresh-start goes with --weights; --resume continues a run as it was'
    if opt.resume and not wandb_run:  # resume an interrupted run
        ckpt = opt.resume if isinstance(opt.resume, str) else get_latest_run()  # specified or most recent path
        assert os.path.isfile(ckpt), 'ERROR: --resume checkpoint does not exist'
        done = torch_load(ckpt, map_location='cpu')
        if done.get('epoch', 0) == -1 or done.get('optimizer') is None:  # stripped at the end of a finished run
            logger.info(f'{ckpt}: this run already finished (all epochs trained and saved), nothing to resume')
            sys.exit(0)  # a clean exit: a backup job queued in case of a walltime limit is not an error
        del done
        apriori = opt.global_rank, opt.local_rank
        recover = opt.recover_validation  # given with --resume (the run's own opt.yaml may predate the option)
        with open(Path(ckpt).parent.parent / 'opt.yaml') as f:
            # replace, keeping defaults for options newer than the checkpoint's opt.yaml
            opt = argparse.Namespace(**{**vars(parser.parse_args([])), **yaml.load(f, Loader=yaml.SafeLoader)})
        opt.cfg, opt.weights, opt.resume, opt.batch_size, opt.global_rank, opt.local_rank = '', ckpt, True, opt.total_batch_size, *apriori  # reinstate
        opt.recover_validation = recover or opt.recover_validation
        logger.info('Resuming training from %s' % ckpt)
    else:
        # opt.hyp = opt.hyp or ('hyp.finetune.yaml' if opt.weights else 'hyp.scratch.yaml')
        opt.data, opt.cfg, opt.hyp = check_file(opt.data), check_file(opt.cfg), check_file(opt.hyp)  # check files
        assert len(opt.cfg) or len(opt.weights), 'either --cfg or --weights must be specified'
        opt.img_size.extend([opt.img_size[-1]] * (2 - len(opt.img_size)))  # extend to 2 sizes (train, test)
        opt.name = 'evolve' if opt.evolve else opt.name
        opt.save_dir = increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok | opt.evolve)  # increment run

    # DDP mode
    opt.total_batch_size = opt.batch_size
    if getattr(opt, 'deterministic_algorithms', None):  # before any CUDA work (cuBLAS reads its workspace setting once)
        set_deterministic_algorithms(opt.deterministic_algorithms)
    device = select_device(opt.device, batch_size=opt.batch_size)
    if opt.local_rank != -1:
        assert torch.cuda.device_count() > opt.local_rank
        torch.cuda.set_device(opt.local_rank)
        device = torch.device('cuda', opt.local_rank)
        dist.init_process_group(backend='nccl', init_method='env://')  # distributed backend
        assert opt.batch_size % opt.world_size == 0, '--batch-size must be multiple of CUDA device count'
        opt.batch_size = opt.total_batch_size // opt.world_size

    # Hyperparameters
    with open(opt.hyp) as f:
        hyp = yaml.load(f, Loader=yaml.SafeLoader)  # load hyps
    hyp_name = Path(opt.hyp).name
    if ('adam' in hyp_name) != bool(opt.adam):
        logger.warning(f"WARNING: --hyp {hyp_name} looks tuned for {'AdamW' if 'adam' in hyp_name else 'SGD'} "
                       f"but training with {'AdamW' if opt.adam else 'SGD'}, check --adam")

    # Train
    logger.info(opt)
    if not opt.evolve:
        tb_writer = None  # init loggers
        if opt.global_rank in [-1, 0]:
            prefix = colorstr('tensorboard: ')
            logger.info(f"{prefix}Start with 'tensorboard --logdir {opt.project}', view at http://localhost:6006/")
            tb_writer = SummaryWriter(opt.save_dir)  # Tensorboard
        train(hyp, opt, device, tb_writer)

    # Evolve hyperparameters (optional)
    else:
        # Hyperparameter evolution metadata (mutation scale 0-1, lower_limit, upper_limit)
        meta = {'lr0': (1, 1e-5, 1e-1),  # initial learning rate (SGD=1E-2, Adam=1E-3)
                'lrf': (1, 0.01, 1.0),  # final OneCycleLR learning rate (lr0 * lrf)
                'momentum': (0.3, 0.6, 0.98),  # SGD momentum/Adam beta1
                'weight_decay': (1, 0.0, 0.001),  # optimizer weight decay
                'warmup_epochs': (1, 0.0, 5.0),  # warmup epochs (fractions ok)
                'warmup_momentum': (1, 0.0, 0.95),  # warmup initial momentum
                'warmup_bias_lr': (1, 0.0, 0.2),  # warmup initial bias lr
                'box': (1, 0.02, 0.2),  # box loss gain
                'cls': (1, 0.2, 4.0),  # cls loss gain
                'cls_pw': (1, 0.5, 2.0),  # cls BCELoss positive_weight
                'obj': (1, 0.2, 4.0),  # obj loss gain (scale with pixels)
                'obj_pw': (1, 0.5, 2.0),  # obj BCELoss positive_weight
                'iou_t': (0, 0.1, 0.7),  # IoU training threshold
                'anchor_t': (1, 2.0, 8.0),  # anchor-multiple threshold
                'anchors': (2, 2.0, 10.0),  # anchors per output grid (0 to ignore)
                'fl_gamma': (0, 0.0, 2.0),  # focal loss gamma (efficientDet default gamma=1.5)
                'hsv_h': (1, 0.0, 0.1),  # image HSV-Hue augmentation (fraction)
                'hsv_s': (1, 0.0, 0.9),  # image HSV-Saturation augmentation (fraction)
                'hsv_v': (1, 0.0, 0.9),  # image HSV-Value augmentation (fraction)
                'degrees': (1, 0.0, 45.0),  # image rotation (+/- deg)
                'translate': (1, 0.0, 0.9),  # image translation (+/- fraction)
                'scale': (1, 0.0, 0.9),  # image scale (+/- gain)
                'shear': (1, 0.0, 10.0),  # image shear (+/- deg)
                'perspective': (0, 0.0, 0.001),  # image perspective (+/- fraction), range 0-0.001
                'flipud': (1, 0.0, 1.0),  # image flip up-down (probability)
                'fliplr': (0, 0.0, 1.0),  # image flip left-right (probability)
                'mosaic': (1, 0.0, 1.0),  # image mixup (probability)
                'mixup': (1, 0.0, 1.0),   # image mixup (probability)
                'copy_paste': (1, 0.0, 1.0),  # segment copy-paste (probability)
                'paste_in': (1, 0.0, 1.0)}    # segment copy-paste (probability)
        
        with open(opt.hyp, errors='ignore') as f:
            hyp = yaml.safe_load(f)  # load hyps dict
            if 'anchors' not in hyp:  # anchors commented in hyp.yaml
                hyp['anchors'] = 3
                
        assert opt.local_rank == -1, 'DDP mode not implemented for --evolve'
        opt.notest, opt.nosave = True, True  # only test/save final epoch
        # ei = [isinstance(x, (int, float)) for x in hyp.values()]  # evolvable indices
        yaml_file = Path(opt.save_dir) / 'hyp_evolved.yaml'  # save best result here
        if opt.bucket:
            os.system('gsutil cp gs://%s/evolve.txt .' % opt.bucket)  # download evolve.txt if exists

        for _ in range(300):  # generations to evolve
            if Path('evolve.txt').exists():  # if evolve.txt exists: select best hyps and mutate
                # Select parent(s)
                parent = 'single'  # parent selection method: 'single' or 'weighted'
                x = np.loadtxt('evolve.txt', ndmin=2)
                n = min(5, len(x))  # number of previous results to consider
                x = x[np.argsort(-fitness(x, opt.fitness_metric_weights))][:n]  # top n mutations
                w = fitness(x, opt.fitness_metric_weights) - fitness(x, opt.fitness_metric_weights).min()  # weights
                if parent == 'single' or len(x) == 1:
                    # x = x[random.randint(0, n - 1)]  # random selection
                    x = x[random.choices(range(n), weights=w)[0]]  # weighted selection
                elif parent == 'weighted':
                    x = (x * w.reshape(n, 1)).sum(0) / w.sum()  # weighted combination

                # Mutate
                mp, s = 0.8, 0.2  # mutation probability, sigma
                npr = np.random
                npr.seed(int(time.time()) if opt.seed is None else opt.seed + _)  # reproducible evolution with --seed
                g = np.array([x[0] for x in meta.values()])  # gains 0-1
                ng = len(meta)
                v = np.ones(ng)
                while all(v == 1):  # mutate until a change occurs (prevent duplicates)
                    v = (g * (npr.random(ng) < mp) * npr.randn(ng) * npr.random() * s + 1).clip(0.3, 3.0)
                for i, k in enumerate(hyp.keys()):  # plt.hist(v.ravel(), 300)
                    hyp[k] = float(x[i + 7] * v[i])  # mutate

            # Constrain to limits
            for k, v in meta.items():
                hyp[k] = max(hyp[k], v[1])  # lower limit
                hyp[k] = min(hyp[k], v[2])  # upper limit
                hyp[k] = round(hyp[k], 5)  # significant digits

            # Train mutation
            results = train(hyp.copy(), opt, device)

            # Write mutation results
            print_mutation(hyp.copy(), results, yaml_file, opt.bucket, fitness_weights=opt.fitness_metric_weights)

        # Plot results
        plot_evolution(yaml_file)
        print(f'Hyperparameter evolution complete. Best results saved as: {yaml_file}\n'
              f'Command to train a new model with these hyperparameters: $ python train.py --hyp {yaml_file}')

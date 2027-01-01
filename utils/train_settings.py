"""Training settings derived from the hyp file, the batch size and the data: weight decay scaling, warmup length, the
learning-rate schedule and its per-batch warmup, loss gains, and what a restored checkpoint's optimizer overrides.
train.py uses these to train; its --dry-run report (utils/run_plan.py) uses the same functions to describe a run, so
the two cannot disagree."""
import math
import warnings

import numpy as np
import torch

from utils.general import one_cycle

NBS = 64  # nominal batch size: gradients are accumulated to about this many images per optimizer update


def accumulation(total_batch_size):
    """Batches accumulated per optimizer update (outside warmup): about NBS images per update."""
    return max(round(NBS / total_batch_size), 1)


def effective_weight_decay(hyp, total_batch_size, accumulate):
    """Weight decay of the decayed group (conv / linear weights; biases and BatchNorm get none). Upstream scales it by
    the images per optimizer update: weight_decay x batch x accumulate / 64. hyp keys, both optional:
    weight_decay_scaling (effective_batch: that scaling, the default; fixed: weight_decay as given) and
    weight_decay_reference_batch (default 64). Returns (value, log message)."""
    base = hyp['weight_decay']
    mode = hyp.get('weight_decay_scaling', 'effective_batch')
    assert mode in ('effective_batch', 'fixed'), f'weight_decay_scaling must be effective_batch or fixed, got {mode}'
    if mode == 'fixed':
        return base, f'weight_decay = {base} (fixed: weight_decay_scaling) on conv / linear weights; biases, BN: 0'
    ref = hyp.get('weight_decay_reference_batch', NBS)
    wd = base * (total_batch_size * accumulate / ref)  # (the same float operations as upstream)
    return wd, (f'Scaled weight_decay = {wd} (weight_decay {base:g} x batch {total_batch_size} x accumulate '
                f'{accumulate} / {ref}) on conv / linear weights; biases, BN: 0')


def warmup_iterations(hyp, nb, epochs):
    """Warmup length in loader iterations (batches; with accumulation, optimizer updates are fewer). Upstream:
    max(round(warmup_epochs x batches per epoch), 1000). hyp keys, both optional: warmup_min_iters (default 1000,
    the upstream floor) and warmup_max_fraction (default none: no cap), a cap as a fraction of the run's iterations
    (epochs x batches per epoch). warmup_epochs 0 with warmup_min_iters 0: no warmup. Returns (iterations, the
    requested iterations, what decided it: 'requested', 'floor' or 'cap')."""
    req = round(hyp['warmup_epochs'] * nb)
    floor = int(hyp.get('warmup_min_iters', 1000))
    assert floor >= 0, f'warmup_min_iters must be >= 0, got {floor}'
    frac = hyp.get('warmup_max_fraction')
    assert frac is None or 0 <= float(frac) <= 1, f'warmup_max_fraction must be in [0, 1], got {frac}'
    nw = max(req, floor)
    if frac is not None:
        nw = min(nw, math.floor(float(frac) * epochs * nb))
    return nw, req, ('requested' if nw == req else 'floor' if nw == floor and floor > req else 'cap')


def warmup_message(hyp, nb, nw, req, why):
    return (f'{nw} iterations = {nw / max(nb, 1):.2f} epochs of {nb} batches' +
            {'requested': '', 'floor': f' (requested {hyp["warmup_epochs"]:g} epochs = {req}; raised to the '
                                        f'warmup_min_iters floor)',
             'cap': f' (requested {hyp["warmup_epochs"]:g} epochs = {req}; cut to warmup_max_fraction of the run)'}[why])


def lr_lambda(hyp, epochs, linear=False):
    """The schedule's factor of lr0 by epoch: cosine from 1 to lrf (upstream default), or linear (--linear-lr)."""
    if linear:
        return lambda x: (1 - x / (epochs - 1)) * (1.0 - hyp['lrf']) + hyp['lrf']
    return one_cycle(1, hyp['lrf'], epochs)


def warmup_step(param_groups, ni, nw, epoch, lf, hyp, total_batch_size):
    """One warmup batch (iteration ni <= nw): every group's lr interpolated from its start (warmup_bias_lr for the
    biases, group 2; 0 for the others) towards its initial_lr x lf(epoch), SGD momentum from warmup_momentum to
    momentum. Returns the batches to accumulate per update at this point."""
    xi = [0, nw]
    accumulate = max(1, np.interp(ni, xi, [1, NBS / total_batch_size]).round())
    for j, x in enumerate(param_groups):
        x['lr'] = np.interp(ni, xi, [hyp['warmup_bias_lr'] if j == 2 else 0.0, x['initial_lr'] * lf(epoch)])
        if 'momentum' in x:
            x['momentum'] = np.interp(ni, xi, [hyp['warmup_momentum'], hyp['momentum']])
    return accumulate


def loss_gains(hyp, nl, nc, imgsz):
    """The box / cls / obj loss gains training uses: the hyp's, scaled to the detection layers, the classes and the
    image size (upstream)."""
    return {'box': hyp['box'] * (3. / nl),
            'cls': hyp['cls'] * (nc / 80. * 3. / nl),
            'obj': hyp['obj'] * ((imgsz / 640) ** 2 * 3. / nl)}


GROUP_NAMES = {0: 'no-decay weights', 1: 'decayed weights', 2: 'biases'}


def optimizer_overrides(saved, groups):
    """Optimizer settings a restored checkpoint (--resume, or --weights with a mid-run checkpoint) brings in place of
    this run's hyp, and when each applies. The scheduler's base rates come from this run's hyp (it is built before the
    restore), warmup aims at the groups' restored initial_lr, and nothing resets weight decay or betas."""
    out = []
    for j, (a, b) in enumerate(zip(saved, groups)):
        g = f'  group {j} ({GROUP_NAMES.get(j, "other")}): '
        if 'initial_lr' in a and 'initial_lr' in b and not np.isclose(a['initial_lr'], b['initial_lr']):
            out.append(g + f'initial_lr {a["initial_lr"]:.4g} from the checkpoint, {b["initial_lr"]:.4g} from the hyp '
                           f'(lr0). Warmup, if any is left, rises to the checkpoint\'s; with none left, the first epoch '
                           f'uses the checkpoint\'s last lr ({a["lr"]:.4g}). From the end of the epoch in which warmup '
                           f'ends (the first epoch with none left), the schedule runs on the hyp\'s lr0')
        for k, what in (('weight_decay', 'weight decay'), ('betas', 'betas')):  # (SGD momentum: warmup sets it)
            if k in a and k in b and not np.allclose(a[k], b[k]):
                out.append(g + f'{what} {a[k]} from the checkpoint, used for the whole run; the hyp gives {b[k]}')
    return out


def lr_timeline(optimizer, scheduler, lf, hyp, nb, nw, start_epoch, epochs, total_batch_size, replay_epoch=None):
    """The learning rate of every group at every iteration from start_epoch to the end, as training will set it: a
    copy of the optimizer's groups (as restored, if a checkpoint was) and of the scheduler's state, stepped through
    the training loop's own sequence: warmup_step() while ni <= nw, one scheduler step per trained epoch (upstream's
    one-epoch lag: epoch e runs on lf(e - 1) after warmup), an update every `accumulate` iterations. A replayed epoch
    (--recover-validation) trains nothing and does not step. Returns {'ni', 'epoch', 'lr' (groups x iterations),
    'update' (bool per iteration)}."""
    shadow = torch.optim.SGD([{**{k: v for k, v in g.items() if k != 'params'}, 'params': [torch.zeros(1)]}
                              for g in optimizer.param_groups], lr=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(shadow, lr_lambda=lf)  # (its constructor steps once: restored below)
    sched.load_state_dict(dict(scheduler.state_dict()))  # base_lrs (this run's lr0), last_epoch
    for s, g in zip(shadow.param_groups, optimizer.param_groups):
        s['lr'] = g['lr']
        if 'momentum' in g:
            s['momentum'] = g['momentum']
    accumulate = accumulation(total_batch_size)
    rows, upd, nis, eps = [], [], [], []
    for epoch in range(start_epoch, epochs):
        if epoch == replay_epoch:
            continue
        for i in range(nb):
            ni = i + nb * epoch
            if nw and ni <= nw:
                accumulate = warmup_step(shadow.param_groups, ni, nw, epoch, lf, hyp, total_batch_size)
            rows.append([float(g['lr']) for g in shadow.param_groups])
            upd.append(ni % accumulate == 0)
            nis.append(ni)
            eps.append(epoch)
        with warnings.catch_warnings():  # (the copy never takes an optimizer step: PyTorch warns about the order)
            warnings.simplefilter('ignore', UserWarning)
            sched.step()
    return {'ni': np.asarray(nis, dtype=np.int64), 'epoch': np.asarray(eps, dtype=np.int64),
            'lr': np.asarray(rows, dtype=float).T.reshape(len(optimizer.param_groups), -1),
            'update': np.asarray(upd, dtype=bool)}


def lr_summary(timeline, nw):
    """Key points of an lr_timeline(), per group: the learning rate of the first and last optimizer updates, the peak,
    the last warmup iteration and the one after it, and the first change after warmup (the scheduler's first step
    that takes effect); and epoch_end: each epoch's last-iteration learning rates (what TensorBoard logs as x/lr0-2).
    Iterations are loader batches; updates are optimizer steps (every `accumulate` batches)."""
    ni, lr, upd, ep = timeline['ni'], timeline['lr'], timeline['update'], timeline['epoch']
    if not len(ni):
        return {'iterations': 0, 'updates': 0, 'groups': []}
    u = np.flatnonzero(upd)

    def at(i):
        return None if i is None else {'iteration': int(ni[i]), 'epoch': int(ep[i])}
    end = np.flatnonzero(ni == nw)
    end = int(end[0]) if nw and len(end) else None
    after = end + 1 if end is not None and end + 1 < len(ni) else None
    groups = []
    for j, row in enumerate(lr):
        g = {'group': j, 'name': GROUP_NAMES.get(j, 'other')}
        if len(u):
            g.update(first_update={**at(u[0]), 'lr': float(row[u[0]])}, last_update={**at(u[-1]), 'lr': float(row[u[-1]])},
                     peak={**at(u[np.argmax(row[u])]), 'lr': float(row[u].max())})
        if end is not None:
            g['warmup_last'] = {**at(end), 'lr': float(row[end])}
        if after is not None:
            g['after_warmup'] = {**at(after), 'lr': float(row[after])}
            ch = np.flatnonzero(row[after:] != row[after])
            if len(ch):
                g['first_scheduler_change'] = {**at(after + ch[0]), 'lr': float(row[after + ch[0]])}
        groups.append(g)
    last = np.flatnonzero(np.r_[ep[1:] != ep[:-1], True])  # each epoch's last iteration
    return {'iterations': int(len(ni)), 'updates': int(len(u)), 'first_iteration': int(ni[0]),
            'last_iteration': int(ni[-1]), 'warmup_covers_run': bool(nw and nw >= ni[-1]), 'groups': groups,
            'epoch_end': {int(ep[i]): [float(x) for x in lr[:, i]] for i in last}}

"""train.py --dry-run: what a run will do, read from its real startup (the constructed optimizer and scheduler, the
restored checkpoint, the sampler's draws, the validation setup) and written to its plan folder before any training:

  effective_hyp.yaml  settings as constructed: optimizer groups, batch and accumulation, weight decay, warmup,
                      schedule, loss gains, checkpoint overrides (not a hyp file: never pass it back to --hyp)
  plan.json           the same plus the inputs, the forecast (learning rates, samples per source) and the warnings
  summary.txt         a readable summary
  lr_schedule.png     every group's learning rate over the run
  data_plan.txt, hyp.yaml, opt.yaml, data.yaml   written by the same startup as a training run

Inspected values are read from the objects training would use; forecasts (the learning rate at every iteration,
the samples each source gets) follow the training loop's and the sampler's own code, but are not observed."""
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from utils.plots import plot_lr_timeline
from utils.torch_utils import git_describe
from utils.train_settings import GROUP_NAMES, lr_summary, lr_timeline, warmup_message

LONG_WARMUP = 0.2  # a warmup longer than this fraction of the run is pointed out (a heuristic)


@dataclass
class Startup:
    """What train.py has built when --dry-run stops it, just before the training loop."""
    opt: object
    hyp: dict  # as training uses it (weight decay and loss gains scaled)
    optimizer: object
    scheduler: object
    lf: object
    nb: int  # loader iterations (batches) per epoch
    nw: int
    nw_requested: int
    nw_why: str
    start_epoch: int
    epochs: int
    accumulate: int
    nl: int
    nc: int
    imgsz: int
    checkpoint: dict  # {'weights', 'kind', 'overrides': [...]}
    validation: dict
    data_table: dict = None  # multi-source runs: MixedSourceSampler.plan_table()
    caches: list = field(default_factory=list)
    replay_epoch: int = None


def validation_setup(fit_val, policy, source_val, testloader, fit_name, opt, smoothing, batch_size):
    """How validation will pick best.pt: the val sets (those deciding fitness, with their weights under val_policy, and
    those reported only), how their fitness is combined, the metric weights, smoothing and patience."""
    fit_sets = fit_val or [(fit_name, testloader)]
    w = policy.source_weights({n: len(ld.dataset) for n, ld in fit_val}) if policy else [None]
    return {'combine': policy.combine if policy else 'single val set',
            'sets': [{'name': n, 'images': len(ld.dataset), 'weight': None if x is None else float(x),
                      'decides_fitness': True} for (n, ld), x in zip(fit_sets, w)] +
                    [{'name': n, 'images': len(ld.dataset), 'weight': None, 'decides_fitness': False}
                     for n, ld in source_val],
            'metric_weights': [float(x) for x in opt.fitness_metric_weights],
            'area_weights': opt.fitness_area_weights, 'smoothing': smoothing, 'patience': opt.patience,
            'patience_after_window': opt.patience_after_window, 'batch_size': batch_size}


def effective_settings(st):
    """The settings as constructed (inspected, not forecast)."""
    opt, hyp = st.opt, st.hyp
    hyp_in = yaml.safe_load((Path(opt.save_dir) / 'hyp.yaml').read_text())  # the input, before any scaling
    groups = []
    for j, g in enumerate(st.optimizer.param_groups):
        e = {'group': j, 'name': GROUP_NAMES.get(j, 'other'), 'parameters': len(g['params']),
             'lr_now': float(g['lr']), 'initial_lr': float(g['initial_lr']),
             'scheduler_base_lr': float(st.scheduler.base_lrs[j]), 'weight_decay': float(g.get('weight_decay', 0))}
        if 'betas' in g:
            e['betas'] = [float(b) for b in g['betas']]
        if 'momentum' in g:
            e['momentum'] = float(g['momentum'])
        groups.append(e)
    world = max(getattr(opt, 'world_size', 1), 1)
    return {
        'phase': 'inspected at startup',
        'optimizer': type(st.optimizer).__name__,
        'batch': {'global': opt.total_batch_size, 'per_process': opt.batch_size, 'processes': world,
                  'accumulate': st.accumulate, 'images_per_update': opt.total_batch_size * st.accumulate,
                  'loader_iterations_per_epoch': st.nb},
        'groups': groups,
        'weight_decay': {'configured': hyp_in['weight_decay'],
                         'scaling': hyp_in.get('weight_decay_scaling', 'effective_batch'),
                         'reference_batch': hyp_in.get('weight_decay_reference_batch', 64),
                         'decayed_group': float(hyp['weight_decay']), 'biases': 0.0, 'batch_norm': 0.0},
        'warmup': {'requested_epochs': hyp['warmup_epochs'], 'requested_iterations': st.nw_requested,
                   'minimum_iterations': int(hyp.get('warmup_min_iters', 1000)),
                   'max_fraction': hyp.get('warmup_max_fraction'), 'iterations': st.nw,
                   'epochs': round(st.nw / max(st.nb, 1), 3), 'decided_by': st.nw_why,
                   'bias_lr_start': hyp['warmup_bias_lr'], 'momentum_start': hyp['warmup_momentum']},
        'schedule': {'type': 'linear' if opt.linear_lr else 'cosine', 'lr0': hyp['lr0'], 'lrf': hyp['lrf'],
                     'nominal_final_lr': hyp['lr0'] * hyp['lrf'], 'epochs': st.epochs, 'start_epoch': st.start_epoch,
                     'steps': 'once per trained epoch; epoch e runs on lr0 x lf(e - 1) after warmup (upstream lag)'},
        'loss_gains': {'configured': {k: hyp_in[k] for k in ('box', 'cls', 'obj')},
                       'used': {k: float(hyp[k]) for k in ('box', 'cls', 'obj')},
                       'scaled_for': {'detection_layers': st.nl, 'classes': st.nc, 'img_size': st.imgsz},
                       'label_smoothing': hyp.get('label_smoothing', 0.0)},
        'checkpoint': st.checkpoint,
        'validation': st.validation,
    }


def forecast(st):
    """What the run will do, from the training loop's and the sampler's code (not observed)."""
    tl = lr_timeline(st.optimizer, st.scheduler, st.lf, st.hyp, st.nb, st.nw, st.start_epoch, st.epochs,
                     st.opt.total_batch_size, st.replay_epoch)
    return tl, {'phase': 'forecast', 'learning_rate': lr_summary(tl, st.nw), 'data': st.data_table}


def run_warnings(st, eff, fc):
    w = list((st.data_table or {}).get('warnings', []))
    w += [f'checkpoint optimizer:{x}' for x in st.checkpoint.get('overrides', [])]
    total = (st.epochs - st.start_epoch) * st.nb
    if fc['learning_rate'].get('warmup_covers_run'):
        w.append(f'warmup ({st.nw} iterations) covers the whole run ({total} iterations): the learning rate never '
                 f'reaches the schedule (see warmup_min_iters / warmup_max_fraction)')
    elif total and st.nw > LONG_WARMUP * total:
        w.append(f'warmup is {st.nw / total:.0%} of the run ({st.nw} of {total} iterations; pointed out above '
                 f'{LONG_WARMUP:.0%}, a heuristic)')
    return w


def write_report(st):
    """Writes the dry-run files into opt.save_dir; returns the summary text."""
    save_dir = Path(st.opt.save_dir)
    eff = effective_settings(st)
    tl, fc = forecast(st)
    warnings = run_warnings(st, eff, fc)
    with open(save_dir / 'effective_hyp.yaml', 'w') as f:
        f.write('# train.py --dry-run: settings as constructed at startup (derived values, not a hyp file: do not pass '
                'it to --hyp; the input is hyp.yaml)\n')
        yaml.safe_dump(eff, f, sort_keys=False)
    inputs = {'command': ' '.join(sys.argv), 'revision': git_describe() or None, 'seed': st.opt.seed,
              'data': st.opt.data, 'hyp': st.opt.hyp if isinstance(st.opt.hyp, str) else 'hyp.yaml',
              'weights': st.opt.weights or None, 'cfg': st.opt.cfg or None, 'label_caches': st.caches}
    plan = {'inputs': inputs, 'effective': eff, 'forecast': fc, 'warnings': warnings}
    (save_dir / 'plan.json').write_text(json.dumps(plan, indent=1, default=float) + '\n')
    plot_lr_timeline(tl, st.nw, st.nw_requested, st.nb, save_dir / 'lr_schedule.png')
    text = summary_text(st, eff, fc, warnings)
    (save_dir / 'summary.txt').write_text(text + '\n')
    return text


def summary_text(st, eff, fc, warnings):
    b, wd, sc, lg = eff["batch"], eff["weight_decay"], eff["schedule"], eff["loss_gains"]
    lines = [f'dry run: {st.opt.save_dir}', '',
             'INSPECTED (the objects training would use)',
             f'  optimizer {eff["optimizer"]}; batch {b["global"]} ({b["processes"]} process(es) x {b["per_process"]}), '
             f'accumulate {b["accumulate"]} -> {b["images_per_update"]} images per update; {b["loader_iterations_per_epoch"]} '
             f'iterations per epoch',
             f'  weight decay {wd["decayed_group"]:.4g} on the decayed group (configured {wd["configured"]:g}, scaling '
             f'{wd["scaling"]}, reference batch {wd["reference_batch"]}); biases and BatchNorm 0',
             f'  warmup {warmup_message(st.hyp, st.nb, st.nw, st.nw_requested, st.nw_why)}',
             f'  schedule {sc["type"]}: lr0 {sc["lr0"]:g} -> nominal final {sc["nominal_final_lr"]:.3g} (lrf '
             f'{sc["lrf"]:g}), epochs {sc["start_epoch"]}-{sc["epochs"] - 1}',
             f'  loss gains used: box {lg["used"]["box"]:.4g}, cls {lg["used"]["cls"]:.4g}, obj {lg["used"]["obj"]:.4g} '
             f'(configured {lg["configured"]["box"]:g} / {lg["configured"]["cls"]:g} / {lg["configured"]["obj"]:g}; '
             f'scaled for {st.nl} layers, {st.nc} classes, img size {st.imgsz}); label smoothing '
             f'{lg["label_smoothing"]:g}',
             '  groups: ' + '; '.join(f'{g["name"]} ({g["parameters"]} tensors): initial_lr {g["initial_lr"]:.4g}, '
                                      f'scheduler base {g["scheduler_base_lr"]:.4g}, weight decay {g["weight_decay"]:.4g}'
                                      for g in eff['groups']),
             f'  checkpoint: {st.checkpoint["kind"]}' + (f' ({st.checkpoint["weights"]})' if st.checkpoint.get('weights')
                                                         else '')]
    v = st.validation
    lines.append(f'  validation: fitness = {v["combine"]} of ' + ', '.join(
        f'{s["name"]} ({s["images"]} images' + (f', weight {s["weight"]:.3g})' if s.get('weight') is not None else ')')
        for s in v['sets'] if s['decides_fitness']) +
        f'; metric weights (P, R, mAP@.5, mAP@.5:.95) {v["metric_weights"]}; smoothing '
        f'{v["smoothing"] or "off"}; patience {v["patience"] or "off"}' +
        (' (after the first window)' if v.get('patience_after_window') else '') +
        ('; reported only: ' + ', '.join(s['name'] for s in v['sets'] if not s['decides_fitness'])
         if any(not s['decides_fitness'] for s in v['sets']) else ''))
    lr = fc['learning_rate']
    lines += ['', 'FORECAST (the training loop\'s and the sampler\'s code, not observed)',
              f'  {lr["iterations"]} loader iterations, {lr["updates"]} optimizer updates' +
              (' (the whole run in warmup)' if lr.get('warmup_covers_run') else '')]
    for g in lr['groups']:
        pts = [(k, g[k]) for k in ('first_update', 'warmup_last', 'after_warmup', 'first_scheduler_change', 'peak',
                                   'last_update') if k in g]
        lines.append(f'  {g["name"]}: ' + ', '.join(f'{k.replace("_", " ")} {p["lr"]:.4g} (epoch {p["epoch"]})'
                                                   for k, p in pts))
    if st.data_table:
        lines.append(f'  samples: {st.data_table["samples"]} over the run, ' + ', '.join(
            f'{r["source"]} {r["share"]:.1%} (requested {r["requested"]:.1%}, {r["samples_per_frame"]:.1f} per frame)'
            for r in st.data_table['sources']) + ' (full table: data_plan.txt)')
    lines += ['', 'WARNINGS' if warnings else 'no warnings'] + [f'  - {w}' for w in warnings]
    lines += ['', f'label caches: {", ".join(st.caches) or "-"}',
              'files: effective_hyp.yaml, plan.json, summary.txt, lr_schedule.png, data_plan.txt (multi-source), '
              'hyp.yaml, opt.yaml, data.yaml']
    return '\n'.join(lines)

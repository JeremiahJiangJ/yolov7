"""Calibrate source datasets for the sensor-profile augmentation (README section 13).

For every curated source of a train_sources data yaml, one calibration per dataset of its selection (and the source's
modality): the dataset's own blur and noise after the training pipeline's rescale at each scale s, its files' JPEG
quality, and, with a profile, the noise gain through JPEG and the tone fit (utils/sensor_aug.py: calibrate()). Written
to <out>/<dataset>.<modality>.json, the names training looks up through profile_source_params: <out>. Plain (path:)
sources give <out>/<source name>.json.

Only the training selection's tiles are read (the windows training reads, already clipped to valid_region), so the
calibration describes exactly what the model sees. Exhaustive by default (every tile; --n for a sample), one process
per CPU core. Resumable: a dataset whose file exists is skipped (--overwrite redoes it); each file is written when its
dataset is done.

  python tools/calibrate_curated.py --data data/mixed/curated_pretrain.yaml --profile profiles/camA.json \\
      --out calib/camA
"""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root
import utils.general  # noqa: F401 (import order)
from utils import sensor_aug
from utils.mixed_data import MixedConfig, list_images
from utils.sensor_profile import params_name


def items_of(src):
    """{calibration file name: [[path, window or None, None], ...]} of a source's training frames."""
    if src.curated is not None:
        from utils.curated import select
        sel = select(src.curated)
        groups = {}
        for f, w, d in zip(sel.files, sel.windows, sel.datasets):
            groups.setdefault(params_name(d, src.curated.modality), []).append([f, [int(v) for v in w], None])
        return groups
    return {f'{src.name}.json': [[f, None, None] for f in list_images(src.path)]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='train_sources data yaml')
    ap.add_argument('--out', required=True, help='output folder (profile_source_params: in the data yaml)')
    ap.add_argument('--profile', help="the sensor's training profile JSON (default: the source's sensor_profile, if it "
                                      "has exactly one); adds the noise gain through JPEG and the tone fit")
    ap.add_argument('--source', nargs='*', help='sources to calibrate (default: those with sensor_profile; if none '
                                                'has one, the curated sources; if none, every source but the target)')
    ap.add_argument('--datasets', nargs='*', help='only these datasets of curated sources')
    ap.add_argument('--n', type=int, default=0, help='frames read per dataset; 0 = all (exhaustive, the default)')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1, help='processes (default: one per core)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--overwrite', action='store_true', help='redo datasets whose calibration file exists')
    ap.add_argument('--dry-run', action='store_true', help='list what would be calibrated, read no images')
    opt = ap.parse_args(argv)

    out = Path(opt.out)
    out.mkdir(parents=True, exist_ok=True)  # first: the data yaml may already name it as profile_source_params
    with open(opt.data) as f:
        data = yaml.safe_load(f)
    cfg = MixedConfig(copy.deepcopy(data))
    if opt.source:
        unknown = set(opt.source) - set(cfg.names)
        if unknown:
            sys.exit(f'error: no source named {sorted(unknown)} (sources: {cfg.names})')
        srcs = [s for s in cfg.sources if s.name in opt.source]
    else:
        srcs = [s for s in cfg.sources if s.sensor is not None] or [s for s in cfg.sources if s.curated is not None] \
            or [s for k, s in enumerate(cfg.sources) if k != cfg.target_idx]
    fixed = json.loads(Path(opt.profile).read_text()) if opt.profile else None
    t0 = time.time()
    done = skipped = 0
    for src in srcs:
        prof = fixed
        if prof is None and src.sensor is not None:
            if len(src.sensor.entries) > 1:
                sys.exit(f'error: source "{src.name}" has {len(src.sensor.entries)} profiles: give --profile and '
                         f'--out per profile (each profile\'s noise gain and tone fit are its own)')
            prof = src.sensor.entries[0].profile
        if prof is None:
            print(f'[{src.name}] no profile: blur, noise and JPEG quality only (no noise gain or tone fit)')
        modality = src.curated.modality if src.curated is not None else None
        pm = (prof or {}).get('modality')
        if modality and pm and pm != modality:
            sys.exit(f'error: source "{src.name}" is {modality}, the profile is {pm}')
        groups = items_of(src)
        if opt.datasets:
            groups = {k: v for k, v in groups.items() if k.split('.')[0] in opt.datasets}
        print(f'[{src.name}] {len(groups)} calibration(s), {sum(len(v) for v in groups.values())} frames')
        for name, items in sorted(groups.items(), key=lambda kv: len(kv[1])):
            path = out / name
            if path.exists() and not opt.overwrite:
                print(f'  {name}: exists, skipped ({len(items)} frames)')
                skipped += 1
                continue
            if opt.dry_run:
                print(f'  {name}: {len(items)} frames' + (f', {min(opt.n, len(items))} read' if opt.n else ''))
                continue
            t = time.time()
            last = [0.0]

            def progress(p, m, name=name):
                if time.time() - last[0] > 30:
                    last[0] = time.time()
                    print(f'  {name}: {p:5.0%} {m} ({time.time() - t:.0f} s)', flush=True)

            try:
                res = sensor_aug.calibrate(items, prof, opt.n or None, opt.seed, workers=opt.workers,
                                           progress=progress)
            except ValueError as e:  # too few readable frames
                print(f'  {name}: NOT calibrated: {e}')
                continue
            res['source'] = {'name': src.name, 'data': str(opt.data), 'modality': modality}
            tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(res, indent=1))
            os.replace(tmp, path)  # complete files only: an interrupted run redoes this dataset
            done += 1
            sx = res['sigma_x'][res['scales'].index(1.0)] if 1.0 in res['scales'] else None
            q = res['jpeg_q']['median'] if res['jpeg_q'] else None
            print(f'  {name}: {res["n"]} of {res["of"]} frames in {time.time() - t:.0f} s; sigma_x(s=1) {sx}, '
                  f'jpeg q {q}, chroma {res["chroma"]}')
            for w in res['warnings']:
                print(f'    warning: {w}')
    print(f'{done} calibrated, {skipped} existing skipped, in {time.time() - t0:.0f} s -> {out}')


if __name__ == '__main__':
    main()

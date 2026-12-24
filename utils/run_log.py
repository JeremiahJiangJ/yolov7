"""Bookkeeping files of a training run: the data yaml it used (data.yaml), per-epoch timings (epoch_times.txt)
and a summary of each training session (run_info.yaml: host, GPU, start / end, hours, mean minutes per epoch)."""
import datetime
import socket
from pathlib import Path

import yaml


def _now():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def save_data_yaml(data_path, save_dir, resume=False):
    """Copy the data yaml into save_dir/data.yaml, with a header naming where it came from. On --resume an existing
    data.yaml is kept; if the yaml now differs, it is copied as data.resumed_<time>.yaml and that name is returned."""
    src = Path(data_path)
    text = src.read_text()
    header = f'# copy of {src.resolve()} as used by this run, saved {_now()} on {socket.gethostname()}\n'
    dst = Path(save_dir) / 'data.yaml'
    if dst.exists() and resume:
        old = dst.read_text()
        old_body = old.split('\n', 1)[1] if old.startswith('# copy of ') else old
        if old_body == text:
            return None
        dst = dst.with_name(f'data.resumed_{datetime.datetime.now():%Y%m%d_%H%M%S}.yaml')
    dst.write_text(header + text)
    return dst.name if dst.name != 'data.yaml' else None


class RunTimer:
    """epoch_times.txt (appended, one row per epoch: minutes training, validating, saving, the epoch's total and the
    run's cumulative hours) and run_info.yaml (one entry per session, i.e. the first run and each --resume; written
    at the start and updated after every epoch, so a killed run still shows how far it got)."""

    def __init__(self, save_dir, opt, device_name, start_epoch, epochs):
        self.times = Path(save_dir) / 'epoch_times.txt'
        self.info = Path(save_dir) / 'run_info.yaml'
        self.cum_h = 0.0
        if self.times.exists():  # resumed: continue the cumulative hours of earlier sessions
            rows = [ln.split() for ln in self.times.read_text().splitlines()[1:] if ln.strip()]
            rows = [r for r in rows if r and r[0].isdigit() and int(r[0]) < start_epoch]
            self.cum_h = float(rows[-1][5]) if rows else 0.0
        self.data = yaml.safe_load(self.info.read_text()) if self.info.exists() else None
        self.data = self.data if isinstance(self.data, dict) else {'sessions': []}
        self.session = {'start': _now(), 'end': None, 'status': 'running', 'host': socket.gethostname(),
                        'device': device_name, 'data': str(Path(opt.data).resolve()), 'resume': bool(opt.resume),
                        'epochs': f'{start_epoch}-{epochs - 1}', 'epochs_done': 0, 'hours': 0.0,
                        'batch_size': opt.total_batch_size, 'workers': opt.workers,
                        'val_batch_size': opt.val_batch_size or opt.total_batch_size * 2,
                        'val_workers': opt.val_workers or opt.workers}
        self.data['sessions'].append(self.session)
        self.train_min, self.val_min = [], []
        self._write_info()

    def epoch(self, epoch, train_s, val_s, save_s):
        tot = train_s + val_s + save_s
        self.cum_h += tot / 3600
        new = not self.times.exists() or self.times.stat().st_size == 0
        with open(self.times, 'a') as f:
            if new:
                f.write(('%10s' * 6 + '\n') % ('epoch', 'train_min', 'val_min', 'save_min', 'total_min', 'cum_h'))
            f.write('%10d%10.2f%10.2f%10.2f%10.2f%10.3f\n' % (epoch, train_s / 60, val_s / 60, save_s / 60, tot / 60,
                                                             self.cum_h))
        self.train_min.append(train_s / 60)
        if val_s > 0:
            self.val_min.append(val_s / 60)
        s = self.session
        s['epochs_done'] += 1
        s['hours'] = round(s['hours'] + tot / 3600, 3)
        s['mean_train_min_per_epoch'] = round(sum(self.train_min) / len(self.train_min), 2)
        s['mean_val_min_per_validation'] = round(sum(self.val_min) / len(self.val_min), 2) if self.val_min else None
        self._write_info()

    def end(self, status='finished', wall_s=None):
        self.session['end'] = _now()
        self.session['status'] = status
        if wall_s is not None:  # whole session incl. set-up, final test and plots
            self.session['wall_hours'] = round(wall_s / 3600, 3)
        self._write_info()

    def _write_info(self):
        self.data['total_hours'] = round(sum(s.get('hours') or 0 for s in self.data['sessions']), 3)
        self.info.write_text(yaml.safe_dump(self.data, sort_keys=False))

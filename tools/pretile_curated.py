"""Pre-tile curated sources: store each tiled sample's window as its own small image, so training stops decoding a
whole large image (4K frames, 5000 px aerial, satellite scenes) to use one 1024 px tile of it (README section 8).

For every curated source of a train_sources data yaml (train selection, and its val / test with --splits), each
sample whose window is a small part of its image (image area >= --min-ratio x window area), and every sample of a
slow-to-decode image (PNG, compressed TIFF, WebP, 16-bit, palette or CMYK: a tile helps even for the whole image), is
written to (uncompressed TIFF / BMP / PPM decode fastest: only windows under 1/4 of their image are pre-tiled)
<out>/<dataset>/<relative path>.<x0>_<y0>_<x1>_<y1>.jpg: JPEG quality 100 with full-resolution colour (4:4:4), within
a few grey levels of the pixels read_window() returns (typically 1) and about twice as fast to decode as lossless WebP;
--format webp writes lossless WebP (.webp, the exact pixels) instead. The curated dataset itself is never modified, and
calibration (tools/calibrate_curated.py) always reads the original images.
Labels are not touched: training still takes the boxes from the curated parquet files, per window, as before. Set
tile_cache: <out> on the curated source; items without a tile are read from the original images as before.

One folder serves every variant and budget (tiles are keyed by dataset, path and window): pre-tile with the largest
selection you train on (e.g. dedup) and bal50 reuses it. Each image is decoded once for all its tiles; one process
per core; resumable (existing tiles are skipped).

  python tools/pretile_curated.py --data data/mixed/curated_pretrain.yaml --out /raid/curated_tiles --dry-run
  python tools/pretile_curated.py --data data/mixed/curated_pretrain.yaml --out /raid/curated_tiles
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
from utils.curated import TILE_EXTS, TILE_MANIFEST, parse_source, prepare_image, select, tile_path, window_of
from utils.mixed_data import MixedConfig

BYTES_PER_PX = 0.8  # JPEG q100 4:4:4 or lossless WebP of aerial / UAV content, roughly (dry-run estimate only)


def write_params(ext):
    import cv2
    if ext == '.webp':
        return [cv2.IMWRITE_WEBP_QUALITY, 101]  # > 100: lossless
    assert hasattr(cv2, 'IMWRITE_JPEG_SAMPLING_FACTOR'), \
        f'OpenCV {cv2.__version__} cannot write 4:4:4 JPEG (needs 4.5.5 or newer): use --format webp'
    return [cv2.IMWRITE_JPEG_QUALITY, 100, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]


JPEG_FORMATS = ('JPEG', 'MPO')  # MPO: multi-picture JPEG from some cameras, decoded as a JPEG
RAW_MIN_RATIO = 4.0  # uncompressed images decode ~5x faster than a JPEG quality-100 tile (~2 vs ~9 ms / MP)


def decode_kind(im):
    """How fast an opened PIL image decodes, compared with a JPEG quality-100 tile:
    'jpeg': about as fast (JPEG, MPO, JPEG-compressed TIFF); 'raw': faster (uncompressed TIFF, BMP, PPM / PGM);
    'slow': slower (PNG, compressed TIFF, WebP, ...), or anything training converts after decoding (16-bit images,
    stretched per window; palette, CMYK, RGBA: converted to RGB), whatever the file format."""
    if not (im.mode in ('RGB', 'L')):
        return 'slow'
    comp = str(im.info.get('compression') or '').lower()
    if im.format in JPEG_FORMATS or (im.format == 'TIFF' and comp in ('jpeg', 'tiff_jpeg')):
        return 'jpeg'
    if (im.format == 'TIFF' and comp == 'raw') or (im.format == 'BMP' and comp in ('', '0')) or im.format == 'PPM':
        return 'raw'
    return 'slow'


def wanted(W, H, kind, w, min_ratio):
    """Pre-tile this window? Only if reading the tile beats decoding the original: a window of a JPEG when its image is
    at least min_ratio times its area (a whole JPEG read as it is beats a quality-100 copy of it); of an uncompressed
    image, at least RAW_MIN_RATIO times (or min_ratio, if larger); of a slow-to-decode image (decode_kind()): always."""
    if kind == 'slow':
        return True
    r = min_ratio if kind == 'jpeg' else max(min_ratio, RAW_MIN_RATIO)
    return W * H >= r * (w[2] - w[0]) * (w[3] - w[1])


def image_size(file):
    """(width, height, decode_kind()) from the image header, or the error message."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(file) as im:
            return (*im.size, decode_kind(im))
    except OSError as e:
        return str(e)


def tile_image(job):
    """Decode one image once and write its windows' tiles. Returns (written, already there, error or None, windows)."""
    file, tiles, min_ratio, ext = job
    import cv2
    params = write_params(ext)
    from PIL import Image
    todo = [(w, Path(t)) for w, t in tiles if not Path(t).is_file()]
    existing = len(tiles) - len(todo)
    if not todo:
        return 0, existing, None, len(tiles)
    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(file) as im:
            W, H = im.size
            kind = decode_kind(im)
            todo = [(w, t) for w, t in todo if wanted(W, H, kind, w, min_ratio)]
            if not todo:  # e.g. whole-image samples of a JPEG: nothing to pre-tile
                return 0, existing, None, len(tiles)
            im = prepare_image(im)
            im.load()
            gray = im.mode == 'L' or im.mode.startswith('I;16') or im.mode == 'I'
            for w, t in todo:
                img = window_of(im, w)
                if gray:  # JPEG: one channel, a third of the data to decode (WebP stores 3); read back as 3 channels (IMREAD_COLOR)
                    img = img[:, :, 0]
                t.parent.mkdir(parents=True, exist_ok=True)
                tmp = t.with_name(t.name + f'.{os.getpid()}.tmp{ext}')
                if not cv2.imwrite(str(tmp), img, params):
                    raise OSError(f'could not write {tmp}')
                os.replace(tmp, t)  # complete files only
    except Exception as e:  # noqa: BLE001 (reported, the run goes on)
        return 0, 0, f'{file}: {e}', len(tiles)
    return len(todo), existing, None, len(tiles)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='train_sources data yaml')
    ap.add_argument('--out', required=True, help='tile folder (tile_cache: in the data yaml)')
    ap.add_argument('--source', nargs='*', help='curated sources to pre-tile (default: all of them)')
    ap.add_argument('--splits', nargs='+', default=['train', 'val'], choices=['train', 'val', 'test'],
                    help='selections to pre-tile (default: train val)')
    ap.add_argument('--min-ratio', type=float, default=None,
                    help='pre-tile a window of a JPEG only if its image is at least this many times its area (default '
                         '1.25 with --format jpg, 2 with webp: below that, decoding the original JPEG is about as fast '
                         'as the tile). Uncompressed images (TIFF, BMP, PPM): at least 4. Windows of slow-to-decode '
                         'images (PNG, compressed TIFF, WebP, 16-bit, palette, CMYK) are always pre-tiled')
    ap.add_argument('--workers', type=int, default=os.cpu_count() or 1, help='processes (default: one per core)')
    ap.add_argument('--format', choices=['jpg', 'webp'], default='jpg',
                    help='jpg (default): JPEG quality 100, 4:4:4, fast to decode, within a few grey levels of the '
                         'original; webp: lossless WebP, exact pixels, about twice as slow to decode')
    ap.add_argument('--dry-run', action='store_true', help='count tiles and estimate the disk space, write nothing')
    opt = ap.parse_args(argv)
    try:  # progress shows up at once in docker / sbatch logs too (stdout is block-buffered when not a terminal)
        sys.stdout.reconfigure(line_buffering=True)
    except AttributeError:
        pass
    print('reading the curated selections (parquet index and annotations; can take minutes)...')

    with open(opt.data) as f:
        data = yaml.safe_load(f)
    cfg = MixedConfig(copy.deepcopy(data))
    raw = {s['name']: s for s in data['train_sources']}
    srcs = [s for s in cfg.sources if s.curated is not None and (not opt.source or s.name in opt.source)]
    if opt.source and len(srcs) != len(set(opt.source)):
        sys.exit(f'error: curated sources are {[s.name for s in cfg.sources if s.curated is not None]}')
    if not srcs:
        sys.exit('error: no curated sources in this yaml')
    out = Path(opt.out)
    ext = '.' + opt.format
    if opt.min_ratio is None:
        opt.min_ratio = 1.25 if opt.format == 'jpg' else 2.0
    write_params(ext)  # fails early if this OpenCV cannot write the format
    jobs, roots = {}, set()  # image file: {tile path: window}
    for src in srcs:
        train, val, test = parse_source(raw[src.name], src.name, with_test=True)
        for split, spec in (('train', train), ('val', val), ('test', test)):
            if spec is None or split not in opt.splits:
                continue
            sel = select(spec)
            roots.add(str(Path(spec.root).resolve()))
            for i, f, w in zip(sel.ids, sel.files, sel.windows):
                jobs.setdefault(f, {})[str(tile_path(out, i, w, ext))] = [int(v) for v in w]
            print(f'[{src.name}] {split}: {len(sel.ids)} samples')
    n_win = sum(len(t) for t in jobs.values())
    print(f'{n_win} windows in {len(jobs)} images (pre-tiled: windows under 1/{opt.min_ratio:g} of a JPEG, 1/{max(opt.min_ratio, RAW_MIN_RATIO):g} of an '
          f'uncompressed image, every window of slow-to-decode images)',
          flush=True)
    if opt.dry_run:  # sizes from the image headers only (read in parallel, with progress: tens of thousands of files)
        from concurrent.futures import ThreadPoolExecutor
        n = px = 0
        per = {}
        t0 = last = time.time()
        with ThreadPoolExecutor(max(4, 2 * opt.workers)) as ex:
            for k, (f, size) in enumerate(zip(jobs, ex.map(image_size, jobs)), 1):
                if time.time() - last > 15:
                    last = time.time()
                    print(f'  read {k} of {len(jobs)} image headers ({time.time() - t0:.0f} s)', flush=True)
                if isinstance(size, str):
                    print(f'  unreadable: {f}: {size}')
                    continue
                W, H, kind = size
                for t, w in jobs[f].items():
                    if wanted(W, H, kind, w, opt.min_ratio):
                        n += 1
                        px += (w[2] - w[0]) * (w[3] - w[1])
                        d = Path(t).relative_to(out).parts[0]
                        per[d] = per.get(d, 0) + 1
        for d, k in sorted(per.items(), key=lambda kv: -kv[1]):
            print(f'  {d}: {k} tiles')
        print(f'{n} tiles to write, about {px * BYTES_PER_PX / 1e9:.0f} GB (rough, content dependent)')
        return
    out.mkdir(parents=True, exist_ok=True)
    man = out / TILE_MANIFEST
    old = json.loads(man.read_text()) if man.is_file() else {}
    formats = sorted(set(old.get('formats', ['.webp'] if old else [])) | {ext})
    if len(formats) > 1:
        print(f'note: {out} now holds {" and ".join(formats)} tiles; training reads {" before ".join(TILE_EXTS)} '
              f'(a separate --out folder per format keeps them apart)')
    man.write_text(json.dumps({'roots': sorted(set(old.get('roots', [])) | roots), 'formats': formats,
                               'name': '<dataset>/<relative path>.<x0>_<y0>_<x1>_<y1>' + ext}, indent=1))
    work = [(f, sorted((w, t) for t, w in tiles.items()), opt.min_ratio, ext) for f, tiles in jobs.items()]
    work.sort(key=lambda j: -len(j[1]))  # many-tile images first: better load balance
    t0, last = time.time(), time.time()
    written = skipped = done_win = 0
    errors = []
    print(f'pre-tiling {len(work)} images ({n_win} windows) with {opt.workers} worker(s) -> {out}; progress every 30 s')
    if opt.workers > 1:
        import multiprocessing as mp
        pool = mp.get_context('spawn').Pool(opt.workers)
        it = pool.imap_unordered(tile_image, work, chunksize=1)
    else:
        pool, it = None, map(tile_image, work)
    try:
        for k, (w_, s_, err, nw) in enumerate(it, 1):
            written += w_
            skipped += s_
            done_win += nw
            if err:
                errors.append(err)
            if time.time() - last > 30 or k == len(work):
                last = time.time()
                el = last - t0
                eta = el / done_win * (n_win - done_win) if done_win else 0
                print(f'  {k} of {len(work)} images, {written} tiles written, {skipped} already there, '
                      f'{len(errors)} failed; {written / max(el, 1e-9):.1f} tiles/s; {el / 60:.0f} min, '
                      f'about {eta / 60:.0f} min left')
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    for e in errors[:20]:
        print(f'  error: {e}')
    print(f'{written} tiles written, {skipped} existing skipped, {len(errors)} images failed, in '
          f'{time.time() - t0:.0f} s -> {out}\nSet tile_cache: {out} on the curated source(s).')


if __name__ == '__main__':
    main()

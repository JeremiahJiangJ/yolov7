"""A sensor's look as a training-time augmentation (SENSOR AUG CHANGE). One file, numpy + OpenCV only, no app state:
the annotation software imports it (its profiles measure with the same estimators) and a training repo can vendor it.

Agreed with the training side:
- ``apply`` runs LAST on the final training image (after mosaic, random scaling, mixup, HSV, paste-in; before flips),
  because everything a profile measures lives on the sensor's pixel grid (blur in px, noise per pixel, JPEG's 8 x 8
  blocks): a real sensor has the same per-pixel look whatever the object scale.
- "Add only the difference": per curated dataset (and modality), ``calibrate`` measures the source's own blur and noise
  after the training pipeline's bilinear rescale (cv2.warpAffine, INTER_LINEAR) at a grid of scales s, so ``apply``
  adds the blur that takes the source's detail curve to the sensor's (blur_plan) and (sensor - source(s)) noise
  variance, both jittered.
- JPEG last, at a quality drawn from the sensor's measured deciles; skipped where the dataset's own files are already
  stored below the drawn quality (re-encoding them would change nothing but cost).
- Mosaic tiles from different datasets: ``region_mask`` gives each pixel its source id; padding gets nothing.

Formats: a training profile (``profile_for_training`` in the software, "format": "sensor_aug/3", with the sensor's own
noise correction and detail curve) and a sensor-independent source params file per (dataset, modality) from
``calibrate`` ("format": "sensor_aug_source/3", "version": VERSION): fit each dataset once, then use any sensor's
profile with it (SENSOR-INDEPENDENT FITS CHANGE; format 1 and 2 files still work: without detail curves the blur
comes from edge widths alone; their "version" tells a caller to recalibrate). CLI: ``python sensor_aug.py
calibrate --items items.json --profile A.json --out ds.rgb.json`` and ``python sensor_aug.py apply ...`` (tests).
Revert: delete this file, the imports in sensor_profile.py and the /sensors/{name}/training-profile route.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

# REAL DATA CHANGE (2026-12-18, agreed with the training repo's session; tested on a real aerial video (NVARC, VP9)
# and CODrone q95 frames with known blur / noise / JPEG added):
# Why: (1) the noise gain came from single-frame Immerkaer readings, which are blind to coarse grain and to what
#      JPEG leaves of small noise: on a known-answer test (real frames + noise sigma0 + JPEG q75/q90) it added 0.2-3.5
#      for a true 1-3, 3-7x off either way, and gains of 30-50 for sensor A. (2) Source noise read from single frames
#      after a downscale is scene texture (2-6 at s=0.5 against 0.3-0.45 at s=1). (3) Edge widths under-read added
#      blur by 20-40% (sharpest-20% selection, 0.25 px grid); at s<1 too few edges survive (they read too soft); and
#      calibration skipped the pipeline's warp at s=1. (4) Sensors without JPEG tables (VP9 / H.264) got no codec step.
# What: VERSION 2. The sensor's noise is its frame-pair curve (profile), and noise_gain_for_profile checks the noise
#       on pairs of fresh draws through the sensor's JPEG (loop B, within ~30% on the known-answer test). A source's
#       own noise at any s is capped at its s=1 reading (bilinear keeps ~4/9 of white noise at every s). Blur comes
#       from the detail curve (contrast-normalised radial power), solved per scale against the source's curve (within
#       ~0.1 sigma on same- and cross-content tests), split over x / y like the edge widths, which remain a cross-check
#       (blur_plan). Edges: sub-grid 10/90% crossings, measured at s >= 1 only and filled down by the scale law
#       sigma^2 = (s sigma_opt)^2 + sigma0^2. _rescale always warps. Fits and profiles bump their formats to 3; format-2
#       fits still work (edge-based blur) and report their version.
# Revert: VERSION = 1 and git revert of this change (fits made with version 2 then need recalibrating).
VERSION = 2
BINS = np.linspace(0, 255, 13)            # brightness levels (the profile's noise curve)
MID = (BINS[:-1] + BINS[1:]) / 2
RISE = 2.563                              # 10-90% rise of a Gaussian edge, in sigmas
SCALES = (0.5, 0.63, 0.8, 1.0, 1.25, 1.6)  # the training pipeline's random scale range (scale: 0.5 -> 0.5..1.6)
# the IJG (Annex K) luminance table (natural order) and the zigzag order DQT stores tables in
STD_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.int64)
ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21,
    28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61,
    54, 47, 55, 62, 63])
_IJG = np.stack([np.clip((STD_LUMA * (5000 // q if q < 50 else 200 - 2 * q) + 50) // 100, 1, 255) for q in range(1, 101)])


# ------------------------------------------------------------------ estimators (shared with the profile measurement)
def _crossing(ts: np.ndarray, pn: np.ndarray, lv: float) -> float:
    """Where the rising profile pn (sampled at ts) first crosses lv, linearly interpolated."""
    i = int(np.argmax(pn > lv))
    if i == 0:
        return float(ts[0])
    d = float(pn[i] - pn[i - 1])
    return float(ts[i - 1] + (ts[i] - ts[i - 1]) * ((lv - pn[i - 1]) / d if d > 1e-6 else 0.5))


def edge_samples(frames: list[np.ndarray]) -> list[tuple[float, str]]:
    """(10-90% rise, "x" or "y": the axis the edge is crossed along) of strong straight edges."""
    w: list[tuple[float, str]] = []
    for a in frames:
        g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
        # edges found on a smoothed copy (noise breaks them up), with thresholds from this frame's own
        # gradients (a soft, low-contrast sensor has weak edges); measured on the frame itself
        sm = cv2.GaussianBlur(g, (0, 0), 1.5)
        mag = np.hypot(cv2.Sobel(sm, cv2.CV_32F, 1, 0), cv2.Sobel(sm, cv2.CV_32F, 0, 1))
        hi = float(np.percentile(mag, 96))
        lines = cv2.HoughLinesP(cv2.Canny(sm, hi / 2, hi), 1, np.pi / 180, 40, minLineLength=25, maxLineGap=3)
        if lines is None:
            continue
        gf = g.astype(np.float32)
        ts = np.arange(-7, 7.01, 0.25, dtype=np.float32)
        for x1, y1, x2, y2 in lines.reshape(-1, 4)[:300].astype(float):
            nx, ny = -(y2 - y1), (x2 - x1)
            n = np.hypot(nx, ny)
            if n == 0:
                continue
            nx, ny = nx / n, ny / n
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            # the profile across the edge averaged over 9 lines along it (a third of its length each side): one line
            # read the grain as much as the edge, so a noisy sensor's edges measured wider than its optics
            ex, ey = ny, -nx
            ss = np.linspace(-n / 3, n / 3, 9, dtype=np.float32)[:, None]
            mx = (cx + ss * ex + ts[None, :] * nx).astype(np.float32)
            my = (cy + ss * ey + ts[None, :] * ny).astype(np.float32)
            prof = cv2.remap(gf, mx, my, cv2.INTER_LINEAR).mean(axis=0)
            lo, hi = np.percentile(prof, 5), np.percentile(prof, 95)
            if hi - lo < 20:
                continue
            pn = (prof - lo) / (hi - lo)
            if pn[0] > pn[-1]:
                pn = pn[::-1]
            # REAL DATA CHANGE: the 10% / 90% crossings interpolated between samples (was: the first sample past
            # them, on a 0.25 px grid, a visible share of the error at 2-3 px widths)
            a10, a90 = _crossing(ts, pn, 0.1), _crossing(ts, pn, 0.9)
            if a90 > a10:
                w.append((float(a90 - a10), "x" if abs(nx) >= abs(ny) else "y"))
    return w


def edge_widths_xy(frames: list[np.ndarray]) -> tuple[float | None, float | None, int, int]:
    """The sharpest edges' 10-90% rise across x and across y (20th percentile each), and how many edges each."""
    smp = edge_samples(frames)
    sx = [w for w, ax in smp if ax == "x"]
    sy = [w for w, ax in smp if ax == "y"]
    q = lambda v: float(np.percentile(v, 20)) if len(v) >= 10 else None   # noqa: E731
    return q(sx), q(sy), len(sx), len(sy)


_IMM = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def noise_single(frames: list[np.ndarray], min_px: int = 400) -> list[float | None]:
    """Noise variance per brightness level from single images (no frame pairs: independent images work).
    Immerkaer's estimate (sigma = sqrt(pi / 2) mean|I * M| / 6, M the 3 x 3 Laplacian difference, which cancels smooth
    shading) on each image's flattest 35% of pixels, binned by local brightness; per level the median over images.
    Correlated grain reads lower than white noise of the same strength: sensor and sources are measured with this same
    estimator, and calibrate() closes the loop through JPEG, so that bias cancels."""
    per: list[list[float]] = [[] for _ in MID]
    for a in frames:
        g = (cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a).astype(np.float32)
        if g.shape[0] < 16 or g.shape[1] < 16:
            continue
        r = np.abs(cv2.filter2D(g, -1, _IMM))[2:-2, 2:-2]
        grad = cv2.GaussianBlur(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 1.5)[2:-2, 2:-2]
        lum = cv2.GaussianBlur(g, (0, 0), 2)[2:-2, 2:-2]
        flat = grad < np.percentile(grad, 35)
        idx = np.clip(np.digitize(lum[flat], BINS) - 1, 0, len(MID) - 1)
        rv = r[flat]
        for k in range(len(MID)):
            s = rv[idx == k]
            if len(s) >= min_px:
                sg = math.sqrt(math.pi / 2) * float(s.mean()) / 6.0
                per[k].append(sg * sg)
    return [float(np.median(v)) if v else None for v in per]


def pair_noise(firsts: list[np.ndarray], seconds: list[np.ndarray], min_px: int = 400) -> list[float | None]:
    """REAL DATA CHANGE: noise variance per level from pairs of pictures of the same (unmoved) content with independent
    noise: var(difference) / 2 (robust) over each pair's flattest 35%. What noise_gain_for_profile measures its own
    noise with: it reads fine and coarse grain alike, as the sensor's frame-pair curve does."""
    per: list[list[float]] = [[] for _ in MID]
    for a, b in zip(firsts, seconds):
        ga, gb = [(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) if x.ndim == 3 else x).astype(np.float32) for x in (a, b)]
        d, avg = gb - ga, (ga + gb) / 2
        grad = cv2.GaussianBlur(np.abs(cv2.Sobel(avg, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(avg, cv2.CV_32F, 0, 1)), (0, 0), 1.5)
        flat = grad < np.percentile(grad, 35)
        idx = np.clip(np.digitize(cv2.GaussianBlur(avg, (0, 0), 2)[flat], BINS) - 1, 0, len(MID) - 1)
        dv = d[flat]
        for k in range(len(MID)):
            s = dv[idx == k]
            if len(s) >= min_px:
                # the variance within +-20 of the median (not the MAD: JPEG'd pictures differ by whole grey levels,
                # and a MAD of integers snaps to 0 or 1, i.e. 0 or 1.1 here)
                s = s[np.abs(s - np.median(s)) < 20]
                per[k].append(float(s.var()) / 2)
    return [float(np.median(v)) if v else None for v in per]


# ------------------------------------------------------------------ detail curve (REAL DATA CHANGE)
# The radially averaged power spectrum of a centred crop (Hann window), log10, relative to its own low band
# (f <= 1/64 cycles/px: contrast and haze cancel). Crops: the largest power of 2 that fits, up to 512 px; under
# DETAIL_MIN px no curve. Frequencies in cycles/px on one grid (DETAIL_F), so crops of any size compare.
DETAIL_N = 128
DETAIL_F = (1 + np.arange(DETAIL_N) * 254 / (DETAIL_N - 1)) / 512   # 1/512 .. 255/512 cycles/px
DETAIL_MIN = 128
DETAIL_LOW = 1 / 64          # the normalising band
DETAIL_BAND = (0.18, 0.32)   # the band the blur is solved on (round f = 0.25)


def detail_power(img: np.ndarray) -> np.ndarray | None:
    """One picture's radial power density on DETAIL_F (NaN where its crop has no such frequency), or None if small."""
    g = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img).astype(np.float32)
    h, w = g.shape
    m = min(h, w, 512)
    if m < DETAIL_MIN:
        return None
    n = 1 << int(math.floor(math.log2(m)))
    c = g[(h - n) // 2:(h - n) // 2 + n, (w - n) // 2:(w - n) // 2 + n]
    win = np.outer(np.hanning(n), np.hanning(n)).astype(np.float32)
    F = np.abs(np.fft.fftshift(np.fft.fft2((c - c.mean()) * win))) ** 2 / float((win * win).sum())
    yy, xx = np.indices(F.shape)
    r = np.hypot(yy - n // 2, xx - n // 2).astype(int)
    rr = np.bincount(r.ravel(), F.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
    k = np.arange(1, n // 2)
    return np.interp(DETAIL_F, k / n, rr[1:n // 2], left=np.nan, right=np.nan)


def detail_from_power(total: np.ndarray, count: np.ndarray) -> list[float] | None:
    """The detail curve from summed powers and how many pictures had each frequency (NaN-free: ends held flat)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    ok = np.isfinite(p) & (p > 0)
    if ok.sum() < DETAIL_N // 2:
        return None
    c = np.full(DETAIL_N, np.nan)
    c[ok] = np.log10(p[ok] + 1e-12)
    low = ok & (DETAIL_F <= DETAIL_LOW)
    ref = float(np.mean(c[low])) if low.any() else float(c[ok][0])
    c = c - ref
    idx = np.arange(DETAIL_N)
    c = np.interp(idx, idx[ok], c[ok])   # ends held at the nearest measured value
    return [round(float(v), 4) for v in c]


def detail_curve(frames: list[np.ndarray]) -> list[float] | None:
    """The detail curve of a set of pictures (powers averaged, then log)."""
    total, count = np.zeros(DETAIL_N), np.zeros(DETAIL_N)
    for a in frames:
        p = detail_power(a)
        if p is not None:
            ok = np.isfinite(p)
            total[ok] += p[ok]
            count[ok] += 1
    return detail_from_power(total, count)


_K = (2 * np.pi * DETAIL_F) ** 2 / math.log(10)   # a Gaussian blur sigma lowers the curve by sigma^2 * _K (log10 power)


def detail_blur(sensor: list[float] | None, source: list[float] | None) -> float | None:
    """The Gaussian sigma that takes the source's detail curve down to the sensor's on DETAIL_BAND, least squares;
    the low band's own (tiny) loss accounted for. 0 when the source is already as soft; None without both curves."""
    if not sensor or not source or len(sensor) != DETAIL_N or len(source) != DETAIL_N:
        return None
    d = np.array(source, float) - np.array(sensor, float)
    k = _K - float(np.mean(_K[DETAIL_F <= DETAIL_LOW]))
    base = (DETAIL_F >= DETAIL_BAND[0]) & (DETAIL_F <= DETAIL_BAND[1])
    band = base
    s2 = 0.0
    for _ in range(4):
        # where the blur takes more than ~1.2 decades off, 8-bit rounding and noise floor the curve: solved below that
        # (from f = 0.06 up), so heavy blur isn't under-read
        s2 = float(np.sum(d[band] * k[band]) / np.sum(k[band] ** 2))
        if s2 <= 0:
            return 0.0
        nb = (DETAIL_F >= 0.06) & (DETAIL_F <= DETAIL_BAND[1]) & (s2 * k <= 1.2)
        nb = nb if nb.sum() >= 5 else base
        if np.array_equal(nb, band):
            break
        band = nb
    return math.sqrt(s2)


DETAIL_HIGH = 0.4   # the detail curve's high end (f >= this): the floor a codec leaves above a smooth roll-off


def detail_matched_q(frames: list[np.ndarray], soften: float = 0.5) -> int | None:
    """REAL DATA CHANGE: a JPEG quality standing in for a codec without JPEG tables (VP9, H.264): the sensor's own
    frames softened (sigma ``soften``, removing the codec's floor at the finest detail), then JPEG at each q; the q
    whose high end comes back closest to the frames' own. Content cancels (the same frames on both sides).
    Checked on real frames JPEG'd at a known q (30 / 50 / 70 / 90): read back within 10 (30, 40-50, 60-75, 85-90);
    softening by 1.0 read 15-20 low. The NVARC video (VP9, 2.2 Mb/s) reads 80; the end-to-end match on CODrone
    favoured 65-70, so treat it as +-10."""
    fr = [a for a in frames if min(a.shape[:2]) >= DETAIL_MIN][:12]
    real = detail_curve(fr)
    if real is None:
        return None
    hi = DETAIL_F >= DETAIL_HIGH
    soft = [cv2.GaussianBlur(a, (0, 0), soften) for a in fr]
    best, err = None, np.inf
    for q in range(20, 96, 5):
        c = detail_curve([jpeg(a, q) for a in soft])
        if c is None:
            continue
        e = float(np.mean((np.array(c)[hi] - np.array(real)[hi]) ** 2))
        if e < err:
            best, err = q, e
    return best


# ------------------------------------------------------------------ JPEG
def _dqt_quality(data: bytes) -> tuple[float | None, str | None]:
    """(IJG quality of the luma table: exact when it is a scaled standard table, else by the sum rule; chroma
    sampling) from a JPEG / MPO header."""
    if len(data) < 4 or data[:2] != b"\xff\xd8":
        return None, None
    i, tables, comps = 2, {}, []
    while i + 4 <= len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        m = data[i + 1]
        if m in (0xFF, 0xD8, 0x01) or 0xD0 <= m <= 0xD7:
            i += 1 if m == 0xFF else 2
            continue
        if m in (0xDA, 0xD9):
            break
        ln = (data[i + 2] << 8) | data[i + 3]
        seg = data[i + 4:i + 2 + ln]
        if m == 0xDB:
            j = 0
            while j < len(seg):
                pq, tq = seg[j] >> 4, seg[j] & 15
                j += 1
                n = 128 if pq else 64
                vals = [(seg[j + 2 * k] << 8) | seg[j + 2 * k + 1] for k in range(64)] if pq else list(seg[j:j + 64])
                j += n
                tables[tq] = vals
        elif 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC) and len(seg) >= 6:
            for c in range(seg[5]):
                o = 6 + 3 * c
                if o + 2 < len(seg):
                    comps.append((seg[o + 1] >> 4, seg[o + 1] & 15, seg[o + 2]))
        i += 2 + ln
    if not tables:
        return None, None
    zz = tables.get(comps[0][2] if comps else min(tables), next(iter(tables.values())))
    luma = np.zeros(64, np.int64)
    luma[ZIGZAG] = zz
    hit = np.nonzero((_IJG == luma).all(axis=1))[0]
    if len(hit):   # the standard tables scaled to one quality: exact (as the Sensors panel reads it)
        q = float(hit[0] + 1)
    else:          # custom tables: the sum rule
        sc = 100.0 * float(luma.sum()) / float(STD_LUMA.sum())
        q = (200.0 - sc) / 2.0 if sc <= 100 else 5000.0 / sc
    samp = None
    if len(comps) >= 3 and all(c[0] == 1 and c[1] == 1 for c in comps[1:]):
        samp = {(1, 1): "4:4:4", (2, 1): "4:2:2", (2, 2): "4:2:0"}.get((comps[0][0], comps[0][1]), f"{comps[0][0]}x{comps[0][1]}")
    elif len(comps) == 1:
        samp = "grey"
    return float(min(100.0, max(1.0, q))), samp


def draw_quality(profile: dict, rng: np.random.Generator) -> int | None:
    """A JPEG quality from the sensor's deciles (an interval uniformly, then a value uniformly inside it), else
    uniform over [p10, p90]; None when the profile has none."""
    j = profile.get("jpeg") or {}
    d = j.get("deciles")
    if d and len(d) >= 2:
        k = int(rng.integers(0, len(d) - 1))
        return int(round(rng.uniform(d[k], d[k + 1])))
    if j.get("p10") is not None and j.get("p90") is not None:
        return int(round(rng.uniform(j["p10"], j["p90"])))
    return None


def jpeg(img: np.ndarray, q: int) -> np.ndarray:
    """Encode and decode with OpenCV (libjpeg, 4:2:0 by default) at quality q."""
    ok, b = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(min(100, max(1, q)))])
    return cv2.imdecode(b, cv2.IMREAD_COLOR) if ok else img


# ------------------------------------------------------------------ noise texture
def shaped_noise(h: int, w: int, rng: np.random.Generator, spectrum: list[float] | None) -> np.ndarray:
    """Unit-variance noise with the sensor's measured spatial texture (radial spectrum of 32 px patches); white-ish
    fine grain when none was measured."""
    n0 = rng.standard_normal((h, w)).astype(np.float32)
    if not spectrum:
        n = cv2.GaussianBlur(n0, (0, 0), 0.5)
        return n / (n.std() + 1e-6)
    r = np.hypot(np.fft.fftfreq(h)[:, None], np.fft.rfftfreq(w)[None, :]) * 32
    sp = np.maximum(np.array(spectrum, np.float64), 1e-6)
    filt = np.sqrt(np.interp(r, np.arange(1, len(sp) + 1), sp)).astype(np.float32)
    n = np.fft.irfft2(np.fft.rfft2(n0) * filt, s=(h, w)).astype(np.float32)
    return n / (n.std() + 1e-6)


# ------------------------------------------------------------------ applying
def _interp_s(scales, values, s: float):
    return np.array([np.interp(s, scales, [v[k] for v in values]) for k in range(len(values[0]))]) if isinstance(values[0], list) \
        else float(np.interp(s, scales, values))


def _source_at(params: dict, s: float) -> tuple[float, float, np.ndarray]:
    """(sigma_x, sigma_y, noise variance per level) of a source after the pipeline's rescale by s."""
    sc = params["scales"]
    sx = _interp_s(sc, [v if v is not None else 0.0 for v in params["sigma_x"]], s)
    sy = _interp_s(sc, [v if v is not None else 0.0 for v in params["sigma_y"]], s)
    nv = np.array([np.interp(s, sc, [(row[k] if row[k] is not None else 0.0) for row in params["noise_var"]]) for k in range(len(MID))])
    # REAL DATA CHANGE: the pipeline's bilinear warp keeps about the same share of white noise at every s, so a source
    # reads at most its s=1 noise anywhere; more at s<1 is scene texture reaching fine scales, not noise
    if 1.0 in sc:
        one = params["noise_var"][list(sc).index(1.0)]
        nv = np.minimum(nv, np.array([v if v is not None else np.inf for v in one], float))
    return float(sx), float(sy), nv


def fill_levels(values: list) -> np.ndarray:
    """GAP FILL CHANGE (2026-12-19): the sensor's noise at every brightness level, levels it had no flat areas at
    filled from their measured neighbours (linear between them, the nearest value beyond the ends); all zeros when none
    was measured.
    Why: gaps took the median of all levels, so on sensor A level 223 got 0.34 between neighbours of 0.03 and 0.001.
    Revert: back to np.where(np.isnan(t), np.nanmedian(t), t) in _degrade and the raw curve in noise_gain_for_profile."""
    t = np.array([v if v is not None else np.nan for v in values], float)
    ok = np.isfinite(t)
    if not ok.any():
        return np.zeros(len(t))
    return np.interp(np.arange(len(t)), np.nonzero(ok)[0], t[ok])


def _sensor_sigma(profile: dict) -> tuple[float, float]:
    ex, ey = profile.get("edge_width_x"), profile.get("edge_width_y")
    e = profile.get("edge_width")
    ex, ey = ex or ey or e or 0.0, ey or ex or e or 0.0
    return float(ex) / RISE, float(ey) / RISE


def _source_detail(params: dict, s: float) -> list[float] | None:
    """The source's detail curve after the pipeline's rescale by s (interpolated between the fitted scales)."""
    rows = params.get("detail")
    if not rows:
        return None
    sc = [x for x, r in zip(params["scales"], rows) if r]
    rs = [r for r in rows if r]
    if not rs:
        return None
    return [float(np.interp(s, sc, [r[k] for r in rs])) for k in range(DETAIL_N)]


def blur_plan(profile: dict, params: dict, s: float) -> dict:
    """REAL DATA CHANGE: the blur added at scale s, per axis, and the two estimates behind it. ``detail``: the sigma
    from the detail curves (used when both have one); ``edges``: per-axis sigmas from the edge widths in quadrature
    (the cross-check; used alone for format-2 fits or profiles without a detail curve). ``disagree``: the two differ
    beyond what scene content explains (about +-0.2 in sigma^2, measured across CODrone sites, plus 15%)."""
    src_sx, src_sy, _ = _source_at(params, s)
    tx, ty = _sensor_sigma(profile)
    ex = math.sqrt(max(0.0, tx * tx - src_sx * src_sx))
    ey = math.sqrt(max(0.0, ty * ty - src_sy * src_sy))
    sd = detail_blur(profile.get("detail"), _source_detail(params, s))
    if sd is None:
        return {"x": ex, "y": ey, "detail": None, "edges": [ex, ey], "disagree": False}
    e_rms = math.sqrt((ex * ex + ey * ey) / 2)
    if e_rms > 1e-3:   # the edges' x / y split, scaled to the detail curve's amount
        bx, by = ex * sd / e_rms, ey * sd / e_rms
    else:
        bx = by = sd
    dis = abs(sd * sd - e_rms * e_rms) > 0.25 + 0.15 * max(sd * sd, e_rms * e_rms)
    return {"x": bx, "y": by, "detail": sd, "edges": [ex, ey], "disagree": bool(dis)}


def _degrade(img: np.ndarray, profile: dict, params: dict, s: float, rng: np.random.Generator,
             steps: tuple, jitter: tuple[float, float]) -> np.ndarray:
    """Blur, tone and noise for one source (the JPEG step is done once for the whole image)."""
    x = img
    src_sx, src_sy, src_nv = _source_at(params, s)
    if "blur" in steps:
        bp = blur_plan(profile, params, s)   # REAL DATA CHANGE: detail curve, split over x / y like the edges
        jb = float(rng.uniform(*jitter))
        bx, by = bp["x"] * jb, bp["y"] * jb
        if bx > 0.05 or by > 0.05:
            x = cv2.GaussianBlur(x, (0, 0), sigmaX=max(bx, 0.01), sigmaY=max(by, 0.01))
    t = (tone_fit(params["tone_stats"], profile) if params.get("tone_stats") else params.get("tone")) if "tone" in steps else None
    if t:
        lab = cv2.cvtColor(x, cv2.COLOR_BGR2LAB).astype(np.float32)
        lab[..., 0] = np.array(t["lut_L"], np.float32)[lab[..., 0].astype(np.uint8)]
        lab[..., 1] = (lab[..., 1] - 128) * t["sat_gain"] + 128 + t["da"]
        lab[..., 2] = (lab[..., 2] - 128) * t["sat_gain"] + 128 + t["db"]
        x = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    if "noise" in steps or "stripes" in steps:
        h, w = x.shape[:2]
        out = x.astype(np.float32)
        if "noise" in steps:
            target = fill_levels(profile["noise_var"])
            # SENSOR-INDEPENDENT FITS CHANGE: the noise correction belongs to the sensor (its JPEG and noise texture), so
            # it comes with the profile; a source file's own (format 1, fitted for one sensor) only when the profile has none
            gain = np.array(profile.get("noise_gain") or params.get("noise_gain") or [1.0] * len(MID), float)
            add = np.maximum(0.0, target - src_nv) * gain * float(rng.uniform(*jitter))
            if add.max() > 0:
                lum = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32)
                sd = np.sqrt(np.interp(lum, MID, add)).astype(np.float32)
                spec = profile.get("noise_spectrum")
                out += (shaped_noise(h, w, rng, spec) * sd)[..., None]
                ch = float(profile.get("noise_chroma") or 0.0)
                if ch > 0:   # colour speckle: Cr / Cb noise as B, G, R changes (no brightness change)
                    cr, cb = shaped_noise(h, w, rng, spec) * sd * ch, shaped_noise(h, w, rng, spec) * sd * ch
                    out[..., 2] += 1.403 * cr
                    out[..., 1] -= 0.714 * cr + 0.344 * cb
                    out[..., 0] += 1.773 * cb
        st = profile.get("stripes") or {}
        if "stripes" in steps and (st.get("col") or st.get("row")):
            out += (rng.standard_normal(w).astype(np.float32)[None, :] * float(st.get("col") or 0)
                    + rng.standard_normal(h).astype(np.float32)[:, None] * float(st.get("row") or 0))[..., None]
        x = np.clip(out + 0.5, 0, 255).astype(np.uint8)
    return x


def apply(img: np.ndarray, profile: dict, source_params_by_id: dict, s: float, rng: np.random.Generator,
          region_mask: np.ndarray | None = None, steps=("blur", "noise", "jpeg"), jitter=(0.75, 1.25),
          pad_id: int = 255) -> np.ndarray:
    """The sensor's look on a final training image (uint8 BGR, same size; labels untouched; deterministic given rng).
    ``source_params_by_id``: {mask id: source params}; without ``region_mask`` its first entry is used for the whole
    image. Pixels whose id is ``pad_id`` or has no params are left as they are. ``s``: the random scale the image
    went through. ``steps``: any of blur, noise, jpeg, tone, stripes (vignetting is never applied: a mosaic's corners
    are not the camera's)."""
    steps = tuple(steps)
    if not source_params_by_id:
        return img
    out = img.copy()
    if region_mask is None:
        params = next(iter(source_params_by_id.values()))
        out = _degrade(img, profile, params, s, rng, steps, jitter)
        own = [params]
    else:
        own = []
        # REGION CROP FIX: each source is degraded only inside its bounding box plus a margin that covers the widest
        # blur it can get (was: the whole image once per source, 2.5-3x slower with several sources in a mosaic).
        # Blur, tone and noise are local, so the pixels inside the region are the same but for the random draws.
        tx, ty = _sensor_sigma(profile)
        h, w = region_mask.shape[:2]
        for i in sorted(int(v) for v in np.unique(region_mask)):
            if i == pad_id:
                continue
            params = source_params_by_id.get(i, source_params_by_id.get(str(i)))
            if params is None:
                continue
            bp = blur_plan(profile, params, s)   # REAL DATA CHANGE: the detail curve's blur can exceed the edges'
            pad = int(math.ceil(3 * max(tx, ty, bp["x"], bp["y"]) * max(jitter))) + 1
            m = region_mask == i
            ys, xs = np.nonzero(np.any(m, axis=1))[0], np.nonzero(np.any(m, axis=0))[0]
            y0, y1 = max(0, int(ys[0]) - pad), min(h, int(ys[-1]) + 1 + pad)
            x0, x1 = max(0, int(xs[0]) - pad), min(w, int(xs[-1]) + 1 + pad)
            part = _degrade(img[y0:y1, x0:x1], profile, params, s, rng, steps, jitter)
            mm = m[y0:y1, x0:x1]
            out[y0:y1, x0:x1][mm] = part[mm]
            own.append(params)
    if "jpeg" in steps and own:
        q = draw_quality(profile, rng)
        # a dataset already stored below the drawn quality keeps its own (re-encoding would add nothing); with several
        # sources in one image, JPEG is applied unless all of them are below it
        if q is not None and not all(((p.get("jpeg_q") or {}).get("median") or 101) < q for p in own):
            j = jpeg(out, q)
            if region_mask is not None:   # padding keeps its pixels
                keep = region_mask == pad_id
                j[keep] = out[keep]
            out = j
    return out


# ------------------------------------------------------------------ calibrating a source dataset
def _read(item) -> np.ndarray | None:
    """An item: (path, tile window (x0, y0, x1, y1) or None, valid region or None) -> the training frame (BGR)."""
    path, win, valid = (list(item) + [None, None])[:3]
    data = np.fromfile(str(path), np.uint8)
    # EXIF FIX: orientation ignored, as the training reader does (PIL, no EXIF rotation): otherwise a rotated JPEG's
    # tile window lands on other pixels and sigma x / y swap. 16-bit images are shifted to 8 bits by OpenCV, where the
    # training reader stretches them by percentiles: an approximation for those (rare) images.
    img = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)   # JPEG, MPO (first picture), PNG, TIFF
    if img is None:
        return None
    if win:
        x0, y0, x1, y1 = (int(v) for v in win)
        img = img[max(0, y0):y1, max(0, x0):x1]
    if valid:
        x0, y0, x1, y1 = (int(v) for v in valid)
        if win:   # the valid region in the window's coordinates
            x0, y0, x1, y1 = x0 - int(win[0]), y0 - int(win[1]), x1 - int(win[0]), y1 - int(win[1])
        img = img[max(0, y0):max(0, y1), max(0, x0):max(0, x1)]
    return img if img.size and min(img.shape[:2]) >= 32 else None


def _rescale(img: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    """As the training pipeline does: cv2.warpAffine, INTER_LINEAR, a random sub-pixel offset. REAL DATA CHANGE: at
    s = 1 too (was: returned as is), since training's warp always resamples (its offset is continuous): unwarped, the
    s = 1 fit read 1.25 px edges where training gives 1.64, and white noise 2.25x what training keeps."""
    h, w = img.shape[:2]
    m = np.array([[s, 0, rng.uniform(0, 1)], [0, s, rng.uniform(0, 1)]], np.float32)
    return cv2.warpAffine(img, m, (max(16, int(w * s)), max(16, int(h * s))), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)


def tone_stats(frame: np.ndarray) -> dict:
    """A frame's tone statistics (sensor-independent): lightness histogram and colour sums in Lab (every 7th pixel)."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).reshape(-1, 3)[::7].astype(np.float32)
    return {"hist_L": np.bincount(lab[:, 0].astype(np.uint8), minlength=256).astype(np.int64).tolist(),
            "sum_a": float((lab[:, 1] - 128).sum()), "sum_b": float((lab[:, 2] - 128).sum()),
            "sum_sat": float(np.hypot(lab[:, 1] - 128, lab[:, 2] - 128).sum()), "n": int(len(lab))}


def tone_fit(stats: dict, profile: dict) -> dict | None:
    """The dataset's lightness histogram matched to the sensor's (cdf_L), and its colour cast / saturation shifted to
    the sensor's. Cheap: computed from the dataset's statistics and the profile when training starts (or per call)."""
    t = profile.get("tone") or {}
    if not t.get("cdf_L") or not stats or not stats.get("n"):
        return None
    hl = np.array(stats["hist_L"], np.float64)
    # each lightness value at the middle of its share of the histogram (not its top): a value holding much of the
    # image (a flat field) then lands where it belongs instead of at the bright end of its range
    mid = (np.cumsum(hl) - hl / 2) / max(hl.sum(), 1.0)
    lut = np.clip(np.interp(mid, np.array(t["cdf_L"]), np.arange(256)), 0, 255)
    n = float(stats["n"])
    sat = stats["sum_sat"] / n + 1e-3
    gain = float(np.clip((t.get("saturation") or sat) / sat, 0.3, 3.0))
    da = float((t.get("cast_a") or 0.0) - stats["sum_a"] / n * gain)
    db = float((t.get("cast_b") or 0.0) - stats["sum_b"] / n * gain)
    return {"lut_L": [round(float(v), 2) for v in lut], "sat_gain": gain, "da": da, "db": db}


def _reference_frames(seed: int = 0, n: int = 6, size: int = 384) -> list[np.ndarray]:
    """Clean synthetic frames for the noise correction: flat areas at every brightness, smooth ramps and edges."""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        img = np.zeros((size, size, 3), np.float32)
        ramp = np.tile(np.linspace(0, 255, size, dtype=np.float32), (size, 1))
        img[:] = (ramp if k % 2 == 0 else ramp.T)[..., None]
        for _ in range(10):   # flat patches at random brightness and colour
            x, y = (int(v) for v in rng.integers(0, size - 80, 2))
            img[y:y + int(rng.integers(40, 80)), x:x + int(rng.integers(40, 80))] = rng.integers(10, 245, 3)
        out.append(np.clip(cv2.GaussianBlur(img, (0, 0), 1.0) + 0.5, 0, 255).astype(np.uint8))
    return out


def noise_gain_for_profile(profile: dict, seed: int = 0) -> list[float] | None:
    """SENSOR-INDEPENDENT FITS CHANGE: per brightness level, the factor that makes noise added at this sensor's
    level, then this sensor's JPEG (median quality), measure like the sensor: JPEG removes much of fine noise, more
    the lower the quality and the finer the grain. A property of the sensor (its noise, texture and JPEG), so it is
    stored in its training profile and works with any dataset's fit. Up to five damped rounds on clean reference
    frames.
    REAL DATA CHANGE (loop B): the profile's noise_var is the sensor's frame-pair curve, and the result is measured
    the same way: two independent noise draws on each reference frame, each through the JPEG, pair_noise (was:
    noise_single on one draw, blind to coarse grain and misled by what JPEG leaves: 3-7x off on a known-answer test,
    within ~30% now). The quality: ``noise_gain_q`` when the profile names one (MPEG-4 / no-JPEG sensors: the
    detail-matched q), else its JPEG deciles' median."""
    if not profile.get("noise_var"):
        return None
    target = fill_levels(profile["noise_var"])   # GAP FILL CHANGE: the levels apply adds noise at, gaps included
    d = (profile.get("jpeg") or {}).get("deciles")
    q = profile.get("noise_gain_q") or (int(round(d[len(d) // 2])) if d else None)
    q = int(round(q)) if q else None
    frames = _reference_frames(seed)
    clean = {"scales": [1.0], "sigma_x": [0.0], "sigma_y": [0.0], "noise_var": [[0.0] * len(MID)]}
    gain = np.ones(len(MID))
    rng = np.random.default_rng(seed)
    prof = dict(profile)
    for _ in range(5):   # JPEG's effect on fine noise is strongly non-linear (small values quantized away)
        prof["noise_gain"] = gain.tolist()
        o1 = [_degrade(a, prof, clean, 1.0, rng, ("noise",), (1.0, 1.0)) for a in frames]
        o2 = [_degrade(a, prof, clean, 1.0, rng, ("noise",), (1.0, 1.0)) for a in frames]
        if q is not None:
            o1, o2 = [jpeg(o, q) for o in o1], [jpeg(o, q) for o in o2]
        got = np.array([v if v is not None else np.nan for v in pair_noise(o1, o2)], float)
        # nothing came through JPEG yet where the sensor has noise: raise it (was: left as is)
        ratio = np.where(np.isnan(got) | np.isnan(target) | (target <= 1e-3), 1.0, target / np.maximum(got, 1e-3))
        gain = np.clip(gain * np.clip(ratio, 0.25, 6.0) ** 0.85, 0.05, 50.0)
    return [round(float(g), 4) for g in gain]


EDGE_STEP = 0.05   # REAL DATA CHANGE: edge widths are interpolated now (was 0.25, their sampling grid)
EDGE_BINS = np.arange(0, 14.0 + EDGE_STEP / 2, EDGE_STEP)


def _measure_item(args) -> dict | None:
    """One training frame at every scale: edge-width histograms (x, y), single-frame noise per level, its file's
    JPEG quality, and the per-frame values for the spread. Its own rng (seed + index): results don't depend on the
    order or the number of workers."""
    item, scales, seed, idx = args
    img = _read(item)
    if img is None:
        return None
    rng = np.random.default_rng([seed, idx])
    path = item[0] if isinstance(item, (list, tuple)) else item
    with open(str(path), "rb") as f:
        q, sm = _dqt_quality(f.read(1 << 20))
    out = {"size": [int(img.shape[1]), int(img.shape[0])], "q": q, "samp": sm, "hx": [], "hy": [], "nv": [],
           "dp": [], "tone": tone_stats(img)}
    for s in scales:
        sc = _rescale(img, s, rng)
        # REAL DATA CHANGE: edges at s >= 1 only (below, too few survive and those read soft; filled by the scale
        # law in calibrate); the detail curve's power at every scale
        smp = edge_samples([sc]) if s >= 1.0 else []
        bx = np.histogram([w for w, a in smp if a == "x"], EDGE_BINS)[0]
        by = np.histogram([w for w, a in smp if a == "y"], EDGE_BINS)[0]
        out["hx"].append(bx.tolist())
        out["hy"].append(by.tolist())
        out["nv"].append(noise_single([sc]))
        dp = detail_power(sc)
        out["dp"].append(None if dp is None else [None if not np.isfinite(v) else float(v) for v in dp])
        if s == 1.0:
            ws = [w for w, _ in smp]
            out["edge1"] = float(np.percentile(ws, 20)) if len(ws) >= 5 else None
    return out


def _hist_pct(h: np.ndarray, p: float, min_n: int = 10) -> float | None:
    """The p-th percentile of widths from their histogram on EDGE_BINS (bin centres)."""
    n = int(h.sum())
    if n < min_n:
        return None
    c = np.cumsum(h)
    k = int(np.searchsorted(c, p / 100.0 * n, side="left"))
    return float(EDGE_BINS[min(k, len(EDGE_BINS) - 2)] + EDGE_STEP / 2)


def scale_law(scales, sig: list[float | None]) -> tuple[list[float | None], float | None, float | None]:
    """REAL DATA CHANGE: sigma at every scale from those measured at s >= 1, by sigma^2 = (s sigma_opt)^2 + sigma0^2
    (the source's optics scaled, plus what the warp and the estimator add): least squares on (s^2, sigma^2); with one
    scale, sigma0 is the estimator's floor for a perfect edge after the warp (0.49). (filled, sigma_opt, sigma0)."""
    pts = [(s * s, v * v) for s, v in zip(scales, sig) if s >= 1.0 and v]
    if not pts:
        return list(sig), None, None
    if len(pts) >= 2 and np.ptp([p[0] for p in pts]) > 0:
        a, b = np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)
    else:
        b = 0.49 ** 2
        a = (pts[0][1] - b) / pts[0][0]
    a = max(float(a), 0.0)
    b = float(np.clip(b, 0.0, min(p[1] for p in pts)))
    return [round(math.sqrt(a * s * s + b), 4) for s in scales], math.sqrt(a), math.sqrt(b)


def calibrate(items: list, profile: dict | None = None, n: int | None = None, seed: int = 0, scales=SCALES,
              workers: int = 1, progress=lambda p, m: None) -> dict:
    """The source params of one curated dataset (one modality), sensor-independent: its own blur and noise after the
    pipeline's rescale at each s, its files' JPEG quality, and its tone statistics. Any sensor's profile works with
    the result (the noise correction and tone match come from the profile). ``items``: (path, window or None, valid region or None), the training frames of that dataset; ``n`` of
    them are read (None or 0: all of them, exhaustive). Streams frame by frame (memory stays small at any n) and
    spreads the work over ``workers`` processes."""
    rng = np.random.default_rng(seed)
    order = np.arange(len(items)) if not n or len(items) <= n else np.sort(rng.permutation(len(items))[:n])
    jobs = [(items[int(i)], tuple(scales), seed, int(i)) for i in order]
    hx = np.zeros((len(scales), len(EDGE_BINS) - 1), np.int64)
    hy = np.zeros_like(hx)
    nv: list[list[list[float]]] = [[[] for _ in MID] for _ in scales]
    dpt, dpc = np.zeros((len(scales), DETAIL_N)), np.zeros((len(scales), DETAIL_N))   # REAL DATA CHANGE: detail power
    qs, samp, sizes, e1, n1, got = [], {}, {}, [], [], 0
    ts = {"hist_L": np.zeros(256, np.int64), "sum_a": 0.0, "sum_b": 0.0, "sum_sat": 0.0, "n": 0}
    if workers and workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(workers)
        it = pool.imap_unordered(_measure_item, jobs, chunksize=8)
    else:
        pool, it = None, map(_measure_item, jobs)
    try:
        for k, r in enumerate(it):
            if k % 50 == 0:
                progress(0.85 * k / max(1, len(jobs)), f"frame {k} of {len(jobs)}")
            if r is None:
                continue
            got += 1
            for si in range(len(scales)):
                hx[si] += r["hx"][si]
                hy[si] += r["hy"][si]
                for lv, v in enumerate(r["nv"][si]):
                    if v is not None:
                        nv[si][lv].append(v)
                dp = r["dp"][si]
                if dp is not None:
                    p = np.array([np.nan if v is None else v for v in dp], float)
                    ok = np.isfinite(p)
                    dpt[si][ok] += p[ok]
                    dpc[si][ok] += 1
            if r["q"] is not None:
                qs.append(r["q"])
            ts["hist_L"] += np.array(r["tone"]["hist_L"], np.int64)
            for key in ("sum_a", "sum_b", "sum_sat", "n"):
                ts[key] += r["tone"][key]
            samp[r["samp"] or "none"] = samp.get(r["samp"] or "none", 0) + 1
            sz = tuple(r["size"])
            sizes[sz] = sizes.get(sz, 0) + 1
            if r.get("edge1") is not None:
                e1.append(r["edge1"])
            mid = r["nv"][list(scales).index(1.0)][6] if 1.0 in scales else None
            if mid is not None:
                n1.append(mid)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    if got < 4:
        raise ValueError(f"only {got} readable frames (at least 4 needed)")
    sx = [(_hist_pct(hx[i], 20) or None) for i in range(len(scales))]
    sy = [(_hist_pct(hy[i], 20) or None) for i in range(len(scales))]
    sx = [round(v / RISE, 4) if v else None for v in sx]
    sy = [round(v / RISE, 4) if v else None for v in sy]
    # REAL DATA CHANGE: sigma measured at s >= 1, every scale from the scale law (was: measured at each scale, too
    # soft below 1, where few long soft contours survive); the measured values kept for the record
    meas_x, meas_y = list(sx), list(sy)
    sx, opt_x, s0_x = scale_law(scales, sx)
    sy, opt_y, s0_y = scale_law(scales, sy)
    for arr in (sx, sy):   # no scale with enough edges: the neighbours' value
        good = [(s, v) for s, v in zip(scales, arr) if v is not None]
        for k, v in enumerate(arr):
            if v is None and good:
                arr[k] = float(np.interp(scales[k], [g[0] for g in good], [g[1] for g in good]))
    # REAL DATA CHANGE: the detail curve per scale (None where fewer than 4 frames gave a DETAIL_MIN px crop; apply
    # interpolates over the scales that have one)
    detail = [detail_from_power(dpt[i], dpc[i]) if dpc[i].max() >= 4 else None for i in range(len(scales))]
    noise = [[round(float(np.median(lv)), 4) if lv else None for lv in row] for row in nv]
    warnings = []
    spread = {"edge_p10_p90": [float(np.percentile(e1, 10)), float(np.percentile(e1, 90))] if len(e1) >= 5 else None,
              "noise_mid_p10_p90": [float(np.percentile(n1, 10)), float(np.percentile(n1, 90))] if len(n1) >= 5 else None}
    if spread["edge_p10_p90"] and spread["edge_p10_p90"][1] > 2 * spread["edge_p10_p90"][0]:
        warnings.append("sharpness varies more than 2x across its images: several cameras?")
    if spread["noise_mid_p10_p90"] and spread["noise_mid_p10_p90"][1] > 4 * max(spread["noise_mid_p10_p90"][0], 1e-3):
        warnings.append("noise varies more than 4x across its images: several cameras?")
    out = {"format": "sensor_aug_source/3", "version": VERSION, "opencv": cv2.__version__, "n": got,
           "of": len(items), "scales": list(scales), "sigma_x": sx, "sigma_y": sy, "noise_var": noise,
           "sigma_measured": {"x": meas_x, "y": meas_y, "opt_x": opt_x, "opt_y": opt_y, "sigma0_x": s0_x, "sigma0_y": s0_y},
           "detail": detail, "detail_f": [round(float(f), 6) for f in DETAIL_F],
           "jpeg_q": ({"n": len(qs), "p10": float(np.percentile(qs, 10)), "median": float(np.median(qs)),
                       "p90": float(np.percentile(qs, 90))} if qs else None),
           "jpeg_share": len(qs) / got, "chroma": max(samp, key=samp.get) if samp else None,
           "sizes": [[int(w), int(h), c] for (w, h), c in sorted(sizes.items(), key=lambda kv: -kv[1])[:4]],
           "spread": spread, "warnings": warnings,
           # SENSOR-INDEPENDENT FITS CHANGE: the dataset's tone statistics (the match to a sensor is made from them and
           # its profile); no noise correction or tone fit for one sensor here any more: any profile works with this file
           "tone_stats": {"hist_L": ts["hist_L"].tolist(), "sum_a": ts["sum_a"], "sum_b": ts["sum_b"],
                          "sum_sat": ts["sum_sat"], "n": ts["n"]}}
    if profile:   # only for the report: a dataset stored below this sensor's JPEG quality
        q = draw_quality(profile, np.random.default_rng(seed))
        if out["jpeg_q"] and q is not None and out["jpeg_q"]["median"] < q:
            out["warnings"].append(f"stored at JPEG quality {out['jpeg_q']['median']:.0f}, below the sensor's: "
                                   "the JPEG step is skipped for it; only blur and noise are added")
    progress(1.0, "done")
    return out


# ------------------------------------------------------------------ command line
def _main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="A sensor's look as a training augmentation (see the module docstring).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate", help="source params of one dataset (one modality)")
    c.add_argument("--items", required=True, help="JSON list of [path, window|null, valid_region|null] (or paths)")
    c.add_argument("--profile", help="optional: a sensor's training profile, only to report datasets stored below its JPEG quality")
    c.add_argument("--n", type=int, default=0, help="frames read; 0 = all of them (exhaustive, the default)")
    c.add_argument("--workers", type=int, default=1, help="processes (exhaustive fitting: one per CPU core)")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)
    a = sub.add_parser("apply", help="apply to one image (testing)")
    a.add_argument("--image", required=True)
    a.add_argument("--profile", required=True)
    a.add_argument("--params", required=True)
    a.add_argument("--s", type=float, default=1.0)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--steps", default="blur,noise,jpeg")
    a.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "calibrate":
        items = [x if isinstance(x, list) else [x, None, None] for x in json.loads(Path(args.items).read_text())]
        prof = json.loads(Path(args.profile).read_text()) if args.profile else None
        res = calibrate(items, prof, args.n or None, args.seed, workers=args.workers,
                        progress=lambda p, m: print(f"{p:5.0%} {m}", flush=True))
        Path(args.out).write_text(json.dumps(res, indent=1))
        for w in res["warnings"]:
            print("warning:", w)
    else:
        img = cv2.imread(args.image, cv2.IMREAD_COLOR)
        res = apply(img, json.loads(Path(args.profile).read_text()), {0: json.loads(Path(args.params).read_text())},
                    args.s, np.random.default_rng(args.seed), steps=tuple(args.steps.split(",")))
        cv2.imwrite(args.out, res)


if __name__ == "__main__":
    _main()

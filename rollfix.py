#!/usr/bin/env python3
"""Stitch overlapping VueScan roll scans (TIFF) and re-cut them into frames.

Each input TIFF is one overlapping chunk of the film strip, in scan order.
Consecutive chunks are aligned by phase correlation over the overlap, then
the virtual strip is cut into frames either automatically (dark inter-frame
gaps) or by a fixed pitch + offset in mm.

The full strip is never held in memory; scans are loaded on demand.

Examples:
  rollfix.py scans/ -o frames/ --dry-run           # align + preview.jpg only
  rollfix.py scans/ -o frames/                     # auto frame detection
  rollfix.py scans/ -o frames/ --pitch-mm 38.00 --offset-mm 2.35
"""
import argparse
import heapq
import glob
import os
import re
import sys

import numpy as np
import tifffile
from PIL import Image, ImageDraw


# ---------------------------------------------------------------- loading

def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def read_dpi(path):
    try:
        with tifffile.TiffFile(path) as tf:
            tags = tf.pages[0].tags
            num, den = tags["XResolution"].value
            dpi = num / den
            unit = tags["ResolutionUnit"].value if "ResolutionUnit" in tags else 2
            if int(unit) == 3:
                dpi *= 2.54
            return dpi if dpi > 1 else None
    except Exception:
        return None


class Scans:
    """Loads scans oriented so film runs left->right along axis 1."""

    def __init__(self, paths, axis, reverse, flip=()):
        self.paths, self.axis, self.reverse = paths, axis, reverse
        self.flip = set(flip)  # scans made with the film the other way round (rotated 180)
        self.cache = {}

    def orient(self, a, flip=False):
        if a.ndim == 2:
            a = a[..., None]
        if flip:
            a = a[::-1, ::-1]
        if self.axis == "y":
            a = np.rot90(a, 1)    # 90 deg counter-clockwise (no mirroring); film runs left->right
        if self.reverse:
            a = a[:, ::-1]
        return a

    def unorient(self, a):
        if self.reverse:
            a = a[:, ::-1]
        if self.axis == "y":
            a = np.rot90(a, -1)
        return a

    def load(self, i):
        if i not in self.cache:
            if len(self.cache) >= 3:
                self.cache.pop(next(iter(self.cache)))
            a = tifffile.imread(self.paths[i])
            if a.ndim == 2:
                a = a[..., None]
            if not hasattr(self, "ref"):
                self.ref = a.shape
                self.warned = set()
            h, w = a.shape[:2]
            if (h, w) != self.ref[:2]:
                r0, r1 = self.ref[0] / h, self.ref[1] / w
                if abs(r0 - r1) < 0.01 * r0 and abs(r0 - 1) > 0.01:
                    if i not in self.warned:
                        print(f"  WARNING: {os.path.basename(self.paths[i])} is {w}x{h}, the roll is "
                              f"{self.ref[1]}x{self.ref[0]}: scaling x{r0:.2f} (lower resolution "
                              f"scan - rescan at the roll's dpi for full quality)")
                        self.warned.add(i)
                    a = resize(a, self.ref[:2])
            if a.shape[2] < self.ref[2]:  # e.g. no infrared channel
                a = np.concatenate([a, np.zeros(a.shape[:2] + (self.ref[2] - a.shape[2],), a.dtype)], 2)
            self.cache[i] = self.orient(a, i in self.flip)
        return self.cache[i]


def resize(a, shape):
    """Bilinear resize of an HxWxC array to shape (H', W')."""
    out = a.astype(np.float32)
    for ax, n in enumerate(shape):
        m = out.shape[ax]
        x = np.clip((np.arange(n) + 0.5) * m / n - 0.5, 0, m - 1)
        i0 = np.floor(x).astype(int)
        i1 = np.minimum(i0 + 1, m - 1)
        wt = (x - i0).astype(np.float32).reshape([-1 if k == ax else 1 for k in range(out.ndim)])
        out = np.take(out, i0, axis=ax) * (1 - wt) + np.take(out, i1, axis=ax) * wt
    if np.issubdtype(a.dtype, np.integer):
        out = np.clip(np.rint(out), 0, np.iinfo(a.dtype).max)
    return out.astype(a.dtype)


def gray(a):
    return a[..., : min(3, a.shape[2])].astype(np.float32).mean(axis=2)


# ---------------------------------------------------------------- registration

def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def overlap_views(A, B, ov, dy):
    """A's last `ov` cols vs B's first `ov` cols; B row r == A row r+dy."""
    a, b = A[:, -ov:], B[:, :ov]
    if dy >= 0:
        h = min(a.shape[0] - dy, b.shape[0])
        return a[dy:dy + h], b[:h]
    h = min(a.shape[0], b.shape[0] + dy)
    return a[:h], b[-dy:-dy + h]


def register(A, B, min_ov, max_ov, max_dy, dy_c=0):
    """Return (overlap_px, dy, score). A, B are gray float arrays."""
    W = min(max_ov, A.shape[1], B.shape[1])
    H = min(A.shape[0], B.shape[0])
    a = A[:H, -W:]
    b = B[:H, :W]
    # gradient magnitude -> insensitive to exposure differences
    def prep(x):
        gx = np.diff(x, axis=1, append=x[:, -1:])
        gy = np.diff(x, axis=0, append=x[-1:, :])
        g = np.hypot(gx, gy)
        g -= g.mean()
        # window rows only: the overlap sits at the column edges
        win = np.hanning(g.shape[0])[:, None]
        out = np.zeros((g.shape[0], 2 * g.shape[1]), np.float32)
        out[:, : g.shape[1]] = g * win
        return out
    Fa = np.fft.rfft2(prep(a))
    Fb = np.fft.rfft2(prep(b))
    R = Fa * np.conj(Fb)
    R /= np.abs(R) + 1e-9
    r = np.fft.irfft2(R, s=(H, 2 * W))
    # valid: dx in [0, W-min_ov], |dy| <= max_dy
    mask = np.full(r.shape, -np.inf, np.float32)
    rows = np.arange(dy_c - max_dy, dy_c + max_dy + 1) % H
    mask[np.ix_(rows, np.arange(0, W - min_ov + 1))] = 0
    r = r + mask
    best = (None, 0, -1.0)
    for idx in np.argsort(r.ravel())[::-1][:8]:
        dy, dx = np.unravel_index(idx, r.shape)
        if not np.isfinite(r[dy, dx]):
            break
        dy = dy if dy <= H // 2 else dy - H
        ov = W - dx
        va, vb = overlap_views(A, B, ov, dy)
        s = ncc(va, vb)
        if s > best[2]:
            best = (int(ov), int(dy), s)
    return best


def small_gray(g, d):
    h, w = g.shape[0] // d * d, g.shape[1] // d * d
    return g[:h, :w].reshape(h // d, d, w // d, d).mean(axis=(1, 3))


def gradmag(x):
    gy_, gx_ = np.gradient(x)
    g = np.hypot(gx_, gy_).astype(np.float32)
    return np.minimum(g, np.percentile(g, 90))  # frame-gap edges must not dominate


def views2(A, B, sy, sx):
    """Overlap of A and B when B's origin is at (sy, sx) in A's coordinates."""
    ya, yb = max(0, sy), min(A.shape[0], sy + B.shape[0])
    xa, xb = max(0, sx), min(A.shape[1], sx + B.shape[1])
    if yb <= ya or xb <= xa:
        return None, None
    return A[ya:yb, xa:xb], B[ya - sy:yb - sy, xa - sx:xb - sx]


def locate(A, B, min_cols):
    """Where B sits relative to A, anywhere (small gradient images). -> (sy, sx, ncc)."""
    H, W = A.shape[0] + B.shape[0], A.shape[1] + B.shape[1]
    R = np.fft.rfft2(A - A.mean(), s=(H, W)) * np.conj(np.fft.rfft2(B - B.mean(), s=(H, W)))
    r = np.fft.irfft2(R / (np.abs(R) + 1e-9), s=(H, W))
    best = (0, 0, -1.0)
    for idx in np.argsort(r.ravel())[::-1][:40]:
        sy, sx = (int(v) for v in np.unravel_index(idx, r.shape))
        sy = sy if sy < A.shape[0] else sy - H
        sx = sx if sx < A.shape[1] else sx - W
        va, vb = views2(A, B, sy, sx)
        if va is None or va.shape[0] < 0.5 * min(A.shape[0], B.shape[0]) or va.shape[1] < min_cols:
            continue
        sc = ncc(va, vb)
        if sc > best[2]:
            best = (sy, sx, sc)
    return best


# ---------------------------------------------------------------- frame finding

def overlap_samples(A, B, ov, dy, C, step=3):
    """Corresponding pixels (N x C float) of A's and B's shared columns, edges trimmed."""
    a, b = overlap_views(A, B, ov, dy)
    m = ov // 10
    a = a[::step, m: ov - m: step, :C].reshape(-1, C).astype(np.float32)
    b = b[::step, m: ov - m: step, :C].reshape(-1, C).astype(np.float32)
    return a, b


def fit_tone(src, dst, vmax):
    """Per-channel monotone curves (float arrays of length vmax+1) mapping src values onto dst.

    src/dst are the same film pixels as seen by two scans. The curve matches their quantiles
    over the overlap's tonal range and extends linearly beyond it."""
    x = np.arange(vmax + 1, dtype=np.float64)
    qs = np.r_[1, 2, 5:96:5, 98, 99]
    out = []
    for c in range(src.shape[1]):
        s, d = src[:, c], dst[:, c]
        keep = (s > 0.002 * vmax) & (s < 0.995 * vmax) & (d > 0.002 * vmax) & (d < 0.995 * vmax)
        s, d = s[keep], d[keep]
        if s.size < 1000:
            out.append(x.copy())
            continue
        ps, pd = np.percentile(s, qs), np.percentile(d, qs)
        if ps[-1] - ps[0] < 0.05 * vmax:          # narrow tonal range: shift only
            out.append(np.clip(x + float(np.median(d - s)), 0, vmax))
            continue
        g = float(np.clip((pd[-1] - pd[0]) / (ps[-1] - ps[0]), 0.75, 1.33))
        xs = np.r_[0.0, ps, float(vmax)]
        ys = np.r_[pd[0] - g * ps[0], pd, pd[-1] + g * (vmax - ps[-1])]
        k = np.r_[True, np.diff(xs) > 0]
        ys = np.maximum.accumulate(ys[k])
        out.append(np.clip(np.interp(x, xs[k], ys), 0, vmax))
    return out


def grade_luts(rgb, vmax, mode, black_pct, white_pct, gamma, wb_strength, dtype):
    """Per-frame grade, as if the frame had been scanned on its own.

    neutral: VueScan-style "Neutral": black/white points in linear light, one stretch for all
             channels (colour ratios kept).
    wb:      per-channel black point, white-patch balance (brightest unclipped 2%, partial
             strength), then the shared stretch.
    Stats skip a 5% border so frame lines and film edges don't set the points. Every step is
    per channel and pointwise, so the result is one LUT per channel: (3, vmax+1).
    Returns (luts, info string)."""
    h, w = rgb.shape[:2]
    m, n = h // 20, w // 20
    lin = np.power(np.clip(rgb[m:h - m: 2, n:w - n: 2, :3].astype(np.float32) / vmax, 0, 1), gamma)
    if mode == "wb":
        blk = np.array([np.percentile(lin[..., c], black_pct) for c in range(3)])
        clipped = lin.max(axis=2) >= 0.98
        l = np.clip(lin - blk, 0, None)
        ok = ~clipped if (~clipped).sum() > 1000 else np.ones_like(clipped)
        full = np.ones(3)
        for _ in range(3):   # re-pick the white patch on the balanced image (removes cast bias)
            y = (l * full).mean(axis=2)
            sel = ok & (y >= np.percentile(y[ok], 98))
            mc = l[sel].mean(axis=0)
            full = mc.mean() / np.maximum(mc, 1e-6)
        gain = full ** wb_strength
        gain /= gain.max() if gain.max() > 0 else 1
    else:
        blk = np.full(3, np.percentile(lin.min(axis=2), black_pct))
        gain = np.ones(3)
    l = np.clip(lin - blk, 0, None) * gain
    wt = max(float(np.percentile(l.max(axis=2), 100 - white_pct)), 1e-3)
    x = np.power(np.arange(vmax + 1, dtype=np.float64) / vmax, gamma)
    luts = np.stack([np.rint(np.power(np.clip((x - blk[c]) * gain[c] / wt, 0, 1), 1 / gamma) * vmax)
                     for c in range(3)]).astype(dtype)
    info = (f"black {' '.join(f'{v:.4f}' for v in blk)}  gain {' '.join(f'{v:.2f}' for v in gain)}"
            f"  white {wt:.3f} (linear)")
    return luts, info


def smooth(x, n):
    n = max(1, int(n))
    k = np.ones(n) / n
    return np.convolve(np.pad(x, n, mode="edge"), k, mode="same")[n:-n]


def centre_dark(pr, wide, g, s):
    """Middle of the darkest run of columns near frame line g (all in reduced px; s px/mm).

    The darkest point is searched within +-3 mm of g; the run around it may extend further.
    Keeps g if the run is not a clear narrow band (> 4 mm wide or centre > 3 mm away)."""
    a, b = max(0, g - int(6 * s)), min(len(pr), g + int(6 * s) + 1)
    k = max(1, int(0.15 * s))           # ignore single odd columns (dust, noise)
    loc = np.array([np.median(pr[max(0, i - k): i + k + 1]) for i in range(a, b)])
    s0, s1 = max(0, g - int(3 * s) - a), min(len(loc), g + int(3 * s) + 1 - a)
    j = s0 + int(np.argmin(loc[s0:s1]))
    thr = loc[j] + 0.15 * (wide[g] - loc[j])
    l = j
    while l > 0 and loc[l - 1] <= thr:
        l -= 1
    r = j
    while r < len(loc) - 1 and loc[r + 1] <= thr:
        r += 1
    c = a + (l + r) / 2.0
    return c if (r - l) <= 4 * s and abs(c - g) <= 3 * s else float(g)


def edge_profile(g, ppm):
    """Per-column signed and absolute brightness step along the film, at ~20 px/mm, over the
    picture rows (the film-border bands are left out). A frame boundary is a straight edge
    down the whole picture height: its steps all share one sign."""
    h = g.shape[0]
    rr = g[int(h * 0.12): int(h * 0.88): 4].astype(np.float32)
    k = max(1, int(ppm // 40))                      # half of a ~20 px/mm cell
    cs = np.cumsum(np.pad(rr, ((0, 0), (2 * k + 1, 2 * k + 1)), mode="edge"), axis=1)
    box = (cs[:, 2 * k:] - cs[:, : -2 * k]) / (2 * k)  # box mean of width 2k, shifted by k
    d = box[:, 2 * k: 2 * k + rr.shape[1]] - box[:, : rr.shape[1]]
    return d.mean(axis=0), np.abs(d).mean(axis=0)


def band_refine(gaps, em, ea, s, p):
    """Move frame lines to the middle of their boundary band.

    On rolls without dark frame lines (frames touching or slightly overlapping) the boundary
    is a narrow band with a straight edge on each side. Find the pair of opposite edges near
    each line, learn the usual band width from the clear ones, and centre the lines there;
    lines with no clear band move with their neighbours. Returns (gaps, n_centred, n_moved)."""
    st = em * np.abs(em) / (ea + 1e-9)
    st = np.convolve(st, np.ones(3) / 3, "same")
    X = len(st)

    def best_band(g, wmin, wmax):
        lo, hi = max(1, int(g - 3 * s)), min(X - 2, int(g + 3 * s))
        seg = st[lo:hi]
        if len(seg) < 4:
            return None
        noise = float(np.median(np.abs(seg))) + 1e-12
        best = None
        for w in range(max(1, int(wmin * s)), int(wmax * s) + 1):
            a_, b_ = seg[:-w], seg[w:]
            v = np.where(a_ * b_ < 0, np.minimum(np.abs(a_), np.abs(b_)), 0.0)
            i = int(np.argmax(v))
            if best is None or v[i] > best[0]:
                best = (float(v[i]), lo + i + w / 2.0, w / s)
        return None if best is None else (best[1], best[2], best[0] / noise)

    first = [best_band(g, 0.3, 3.0) for g in gaps]
    widths_ = [b[1] for b in first if b and b[2] >= 10]
    if len(widths_) < 3:
        return gaps, 0, 0
    w0 = float(np.median(widths_))
    bands = [best_band(g, 0.5 * w0, 1.8 * w0) for g in gaps]
    conf = [i for i, b in enumerate(bands) if b and b[2] >= 8 and abs(b[0] - gaps[i]) <= 3 * s]
    if len(conf) < 3:
        return gaps, 0, 0
    offs = np.array([bands[i][0] - gaps[i] for i in conf])
    new = []
    for i, g in enumerate(gaps):
        if i in conf:
            new.append(bands[i][0])
        else:
            new.append(g + float(np.interp(i, conf, offs)))
    # keep frame widths plausible; otherwise the old line stays
    for i in range(len(new)):
        ok_ = all(abs(abs(new[i] - new[j]) - p) <= 2.5 * s
                  for j in (i - 1, i + 1) if 0 <= j < len(new))
        if not ok_:
            new[i] = gaps[i]
    return new, len(conf), len(gaps) - len(conf)


def auto_frames(prof, ppm, pitch_mm=None, hi=None, edge=None):
    """Frame cells (start, end) in px, from the narrow dark lines between frames.

    A frame line is a ~1-1.5 mm band darker than the 8 mm around it. Broad dark picture
    areas don't qualify. Spacing varies (e.g. 36.6-39.2 mm), so each line is tracked from
    the previous one within +-3 mm.
    hi: optional per-column 90th-percentile profile, used to centre each line: a frame line is
    dark over the whole film height, a dark picture area next to it usually is not.
    """
    q = max(1, int(ppm // 20))                     # work at ~20 px/mm
    n_ = len(prof) // q * q
    pr = prof[:n_].reshape(-1, q).mean(axis=1)
    s = ppm / q
    X = len(pr)
    nar, wide = smooth(pr, 1.0 * s), smooth(pr, 8.0 * s)
    vc = (wide - nar) / (wide + 0.02 * np.median(pr) + 1e-9)
    if pitch_mm:
        p = pitch_mm * s
    else:
        z = np.clip(vc, 0, None)
        z = z - z.mean()
        nf = 1 << int(np.ceil(np.log2(2 * X)))
        F = np.fft.rfft(z, nf)
        ac = np.fft.irfft(F * np.conj(F), nf)[:X]
        lo_, hi_ = int(34 * s), int(42 * s)
        p = lo_ + int(np.argmax(ac[lo_:hi_]))
    # candidate frame lines: local maxima of vc, at least 3 mm apart
    order = np.argsort(vc)[::-1]
    taken = np.zeros(X, bool)
    cand = []
    sep = int(3 * s)
    for j in order:
        if vc[j] < 0.04:
            break
        if not taken[max(0, j - sep): j + sep + 1].any():
            cand.append(int(j))
            taken[j] = True
    cand.sort()
    # best chain: sum of line strengths, spacing ~ m*p (m=1, or 2 = one line not visible)
    lam = 0.04 / s          # penalty per mm of spacing deviation
    score = [vc[c] for c in cand]
    back = [None] * len(cand)
    for i_, c in enumerate(cand):
        for k_ in range(i_ - 1, -1, -1):
            d = c - cand[k_]
            if d > 2.2 * p:
                break
            for m, extra in ((1, 0.0), (2, 0.15)):
                dev = abs(d - m * p)
                if dev <= 0.12 * p:
                    sc = score[k_] + vc[c] - lam * dev - extra
                    if sc > score[i_]:
                        score[i_], back[i_] = sc, (k_, m)
    i_ = int(np.argmax(score)) if cand else None
    gaps = []
    while i_ is not None:
        gaps.append(float(cand[i_]))
        if back[i_] is None:
            break
        k_, m = back[i_]
        if m == 2:
            gaps.append((cand[i_] + cand[k_]) / 2.0)
        i_ = k_
    gaps.sort()
    # centre each line on its dark run: when one side of a line is a dark picture area, the
    # contrast peak sits at the bright-side edge of the band rather than in its middle
    found = set(cand)
    ph_ = pr if hi is None else hi[:n_].reshape(-1, q).mean(axis=1)
    wh = wide if hi is None else smooth(ph_, 8.0 * s)
    gaps = [centre_dark(ph_, wh, int(g), s) if int(g) in found else g for g in gaps]
    if not gaps:
        gaps = [0.0]
    # extend with the pitch to the roll ends (blank ends are dropped later)
    while gaps[0] - p > 0:
        gaps.insert(0, gaps[0] - p)
    while gaps[-1] + p < X:
        gaps.append(gaps[-1] + p)
    auto_frames.banded = None
    if edge is not None:
        em_ = edge[0][:n_].reshape(-1, q).mean(axis=1)
        ea_ = edge[1][:n_].reshape(-1, q).mean(axis=1)
        gaps, nc_, nm_ = band_refine(gaps, em_, ea_, s, p)
        if nc_:
            auto_frames.banded = (nc_, nm_)
    edges = [gaps[0] - p] + gaps + [gaps[-1] + p]
    cells = [(edges[k] * q, edges[k + 1] * q) for k in range(len(edges) - 1)]
    return cells, p * q


def even_frames(sd, hi, ppm, X, pitch_mm=None):
    """Frame cells on one even grid, for cameras that advance the film exactly (e.g. an SLR).

    Frame gaps are found only where they are certain: a narrow run (0.5-3 mm) of unexposed
    film (as flat and dark as the darkest film on the roll) with exposed picture on both
    sides. A whole black frame is a long run and doesn't count, and picture features (a
    pylon in every shot from a tripod) are never as flat as unexposed film. One pitch and
    phase is fitted to the gaps that agree; every frame, also in black stretches, is cut on
    that grid. Returns (cells, pitch_px, info) or None if too few gaps agree."""
    q = max(1, int(ppm // 20))
    s = ppm / q
    n_ = len(sd) // q * q
    sd_, hi_ = sd[:n_].reshape(-1, q).mean(axis=1), hi[:n_].reshape(-1, q).mean(axis=1)
    L = len(sd_)
    f_sd, f_hi, m_hi = np.percentile(sd_, 2), np.percentile(hi_, 2), np.median(hi_)
    U = (sd_ <= 3 * f_sd) & (hi_ <= f_hi + 0.15 * (m_hi - f_hi))
    xs, ws = [], []
    i, e1, e3 = 0, int(0.5 * s), int(3 * s)
    while i < L:
        if not U[i]:
            i += 1
            continue
        j = i
        while j < L and U[j]:
            j += 1
        if 0.5 * s <= j - i <= 3 * s and i > e1 and j < L - e1 \
                and not U[i - e1: i - 1].any() and not U[j + 1: j + e1].any():
            side = min(np.median(hi_[max(0, i - e3): i]), np.median(hi_[j: j + e3]))
            xs.append((i + j - 1) / 2.0)
            ws.append(np.log1p(side / (f_hi + 1e-9)))
        i = j
    x, w = np.array(xs), np.array(ws)
    lo_p, hi_p = (pitch_mm - 0.3, pitch_mm + 0.3) if pitch_mm else (34.0, 40.0)
    tol = 0.5 * s
    best = None
    for a in range(len(x)):
        for b in range(a + 1, len(x)):
            k = int(round((x[b] - x[a]) / (0.5 * (lo_p + hi_p) * s)))
            if k < 1:
                continue
            p = (x[b] - x[a]) / k
            if not lo_p * s <= p <= hi_p * s:
                continue
            r = (x - x[a]) / p
            inl = np.abs(r - np.round(r)) * p <= tol
            if best is None or w[inl].sum() > best[0]:
                best = (w[inl].sum(), p, x[a], inl)
    if best is None or best[3].sum() < 3:
        return None
    _, p, o, inl = best
    for _ in range(3):  # least-squares pitch and phase from the agreeing gaps
        k = np.round((x - o) / p)
        o, p = np.linalg.lstsq(np.vstack([np.ones(inl.sum()), k[inl]]).T, x[inl], rcond=None)[0]
        r = (x - o) / p
        res = np.abs(r - np.round(r)) * p
        inl = res <= tol
    if inl.sum() < 3:
        return None
    first = o - np.ceil(o / p) * p
    lines = [first + k * p for k in range(int((L - first) / p) + 2)]
    cells = [(lines[k] * q, lines[k + 1] * q) for k in range(len(lines) - 1)]
    info = (int(inl.sum()), len(x), float(np.sqrt(np.mean(res[inl] ** 2))) / s)
    return cells, p * q, info


def drop_blank_ends(cells, rowsd):
    """Drop blank (unexposed/leader) frames at either end of the roll.

    rowsd: per-column spread of brightness down the film. Picture frames, even dark night
    scenes, have structure top to bottom; blank film and leader have almost none."""
    def sd(c):
        a, b = int(max(0, c[0] + 0.1 * (c[1] - c[0]))), int(min(len(rowsd), c[1] - 0.1 * (c[1] - c[0])))
        return float(np.mean(rowsd[a:b])) if b > a else 0.0
    sds = [sd(c) for c in cells]
    if not sds:
        return cells, 0
    thr = 0.3 * float(np.median(sds))
    a, b = 0, len(cells)
    while a < b and sds[a] < thr:
        a += 1
    while b > a and sds[b - 1] < thr:
        b -= 1
    return cells[a:b], len(cells) - (b - a)


def source_meta(path):
    """Tags to carry over from a source scan: description, software, date, make/model, ICC, XMP."""
    kw, extra = {}, []
    try:
        with tifffile.TiffFile(path) as tf:
            t = tf.pages[0].tags
            def val(code):
                tag = t.get(code)
                return None if tag is None else tag.value
            if val(270) and not str(val(270)).lstrip().startswith('{"shape"'):  # not tifffile's own
                kw["description"] = val(270)
            if val(305): kw["software"] = val(305)
            if val(306): kw["datetime"] = val(306)
            for code in (271, 272, 315, 33432):  # Make, Model, Artist, Copyright
                if val(code):
                    extra.append((code, "s", 0, val(code), True))
            if val(34675) is not None:
                kw["iccprofile"] = bytes(val(34675))
            if val(700) is not None:  # XMP
                x = bytes(val(700))
                extra.append((700, "B", len(x), x, True))
    except Exception as e:
        print(f"  (metadata not copied from {os.path.basename(path)}: {e})")
    return kw, extra


# ---------------------------------------------------------------- seam check

def seam_report(regs, widths, gx, own, profs, frames, ppm, args, mode):
    """Judge whether WEAK seams damage any frame. Returns True if no rescan needed."""
    print("\n==== overlap / rescan check ====")
    good = [r[0] for r in regs if not r[3]]
    weak = [k for k, r in enumerate(regs) if r[3]]
    steps = [(widths[k] - r[0]) / ppm for k, r in enumerate(regs) if not r[3]]
    W = np.median(widths) / ppm
    if good:
        g = np.array(good) / ppm
        print(f"measured overlap: min {g.min():.2f}  median {np.median(g):.2f}  max {g.max():.2f} mm"
              f"   (actual scanner step {min(steps):.2f}-{max(steps):.2f} mm, scan width {W:.2f} mm)")
        # how far off an unmatched seam placed at the typical step can be: the spread of the
        # scanner's normal steps (big overlaps from rescans or a --tail join don't count)
        reg = g[np.abs(g - np.median(g)) <= args.max_slip_mm]
        reg = reg if len(reg) else g
        u = int(round((np.percentile(reg, 95) - np.percentile(reg, 5)) * ppm / 2)) + int(0.3 * ppm)
    else:
        print("no seam could be matched at all")
        u = int(3 * ppm)
    print(f"seams matched: {len(regs) - len(weak)}/{len(regs)}")

    allp = np.concatenate(profs)
    lo, med = np.percentile(allp, 1), np.median(allp)
    thr = lo + 0.25 * (med - lo)

    def margin(pr, c):
        """px from column c to the nearest non-blank column (within +-u)."""
        a, b = max(0, c - u), min(len(pr), c + u)
        nb = np.nonzero(pr[a:b] >= thr)[0] + a
        return u if len(nb) == 0 else int(np.abs(nb - c).min())

    def frame_at(x):
        for j, (st, en) in enumerate(frames, 1):
            if st <= x < en:
                return j
        return None

    damaged, minor, drift = [], [], False
    for k in range(len(own) - 1):
        hole = gx[k + 1] - (gx[k] + widths[k])
        if hole > 0:
            hit = [j for j, (st, en) in enumerate(frames, 1)
                   if st < gx[k + 1] and en > gx[k] + widths[k]]
            print(f"  seam {k:3d}->{k+1:3d}: {hole/ppm:.1f} mm of film NOT SCANNED at "
                  f"{(gx[k]+widths[k])/ppm:.1f} mm (frames {hit}) - shown black")
            damaged += hit
    for k in weak:
        if gx[k + 1] > gx[k] + widths[k]:
            continue
        ov = regs[k][0]
        cA = widths[k] - ov // 2       # join column in scan k
        cB = ov // 2                   # join column in scan k+1
        x = own[k + 1][0]
        fr = frame_at(x)
        m = min(margin(profs[k], cA), margin(profs[k + 1], cB))
        dmg = (u - m) / ppm            # worst-case mm of image lost/duplicated
        where = f"frame {fr}" if fr else "outside frames (leader/trailer)"
        if m >= u:
            msg = "overlap is blank film: no image content, join is invisible"
            if fr and mode == "manual":
                drift = True
                msg += f"; later frame positions may shift up to {u/ppm:.2f} mm"
        elif fr is None:
            msg = "unmatched, but outside any frame"
        elif m > 0 and dmg <= args.max_edge_mm:
            msg = (f"join is in a frame gap; worst case the frame edge next to it loses or "
                   f"repeats a {dmg:.2f} mm sliver")
            minor.append(fr)
            drift = drift or mode == "manual"
        elif u / ppm <= args.max_edge_mm:
            msg = (f"unmatched, placed at the scanner's steady step; at most {u/ppm:.2f} mm of "
                   f"picture could be missing or repeated at the join")
            minor.append(fr)
        else:
            msg = (f"join cuts through image; up to {u/ppm:.2f} mm of picture could be "
                   f"missing or repeated there")
            damaged.append(fr)
        print(f"  seam {k:3d}->{k+1:3d} at {x/ppm:8.2f} mm ({where}): {msg}")

    min_ov = min(good) / ppm if good else 0
    rec_step = W - 5.0
    print()
    if damaged:
        print(f"VERDICT: RESCAN NEEDED. Frames possibly damaged: {sorted(set(damaged))}")
        print(f"  Cause: an overlap with too little image detail to align, and not safely blank.")
        print(f"  Rescan with VueScan frame spacing <= {rec_step:.1f} mm (overlap >= 5 mm), or")
        print(f"  rescan only those frames normally.")
        return False
    if drift:
        print("VERDICT: OK to keep, but use auto frame detection (no --offset-mm): it re-locks onto")
        print("  gaps after an unmatched seam; manual pitch/offset could drift.")
    elif minor:
        print("VERDICT: OK - unmatched seams are in frame gaps or placed at the steady scanner step;")
        print(f"  at worst a sliver of up to {u/ppm:.2f} mm at the join.")
    elif weak:
        print("VERDICT: OK - unmatched seams fall in blank film only. No rescan needed.")
    else:
        print("VERDICT: OK - every seam aligned. No rescan needed.")
    if minor:
        print(f"  Minor: check edges of frames {sorted(set(minor))} next to the join (blue tick in preview).")
    if good and min_ov < 3.0:
        print(f"  NOTE: smallest overlap was {min_ov:.2f} mm - close to a frame gap (~2 mm). For future")
        print(f"  rolls, VueScan frame spacing <= {rec_step:.1f} mm gives more margin.")
    return True


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="folder of TIFFs (or a glob pattern)")
    ap.add_argument("-o", "--out", default="frames", help="output folder")
    ap.add_argument("--pitch-mm", type=float, help="frame-to-frame distance in mm, e.g. 38.00 "
                    "(with --offset-mm: manual cut; alone: hint for auto detection)")
    ap.add_argument("--offset-mm", type=float, help="start of frame 1 from strip start, mm")
    ap.add_argument("--cut", type=float, nargs="+", action="extend", metavar="MM",
                    help="force a frame line at these strip positions in mm (as read off "
                         "preview.jpg's ruler); each moves the nearest auto cut")
    ap.add_argument("--width-mm", type=float, help="output frame width in mm, centred in each "
                    "pitch cell (default: full pitch)")
    ap.add_argument("--dpi", type=float, help="override scan dpi (default: from TIFF, else 4000)")
    ap.add_argument("--axis", choices=["x", "y"], default="x",
                    help="image axis the film runs along (default x)")
    ap.add_argument("--reverse", action="store_true",
                    help="scans advance right-to-left (next scan overlaps left edge)")
    ap.add_argument("--add", nargs="+", action="extend", metavar="FILE_OR_DIR",
                    help="extra scans (e.g. rescans) in any order/name: each is matched to where it "
                         "belongs, and the best-joining set of scans is used")
    ap.add_argument("--tail", nargs="+", action="extend", metavar="FILE_OR_DIR",
                    help="second scan round made from the far end of the roll (film fed in the "
                         "other way round, so each scan is upside down and the files run from the "
                         "roll's end backwards); joined onto the end of the main scans")
    ap.add_argument("--min-overlap-mm", type=float, default=0.3)
    ap.add_argument("--max-overlap-mm", type=float, default=10.0)
    ap.add_argument("--max-shift-mm", type=float, default=1.0, help="max perpendicular wander")
    ap.add_argument("--step-mm", type=float, help="nominal scan step (VueScan frame spacing); "
                    "used when an overlap can't be matched (default: median of good matches)")
    ap.add_argument("--max-slip-mm", type=float, default=2.5,
                    help="overlaps further than this from the median are rejected as false matches")
    ap.add_argument("--min-score", type=float, default=0.5, help="min NCC to trust a match")
    ap.add_argument("--max-edge-mm", type=float, default=1.0,
                    help="worst-case frame-edge sliver error tolerated before demanding a rescan")
    ap.add_argument("--keep-ir", action="store_true",
                    help="keep a 4th (infrared) channel in the output; default drops it")
    ap.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=None,
                    help="write frames as they look in preview.jpg, rotated clockwise by this much "
                         "(0 = exactly as in the preview). Default: keep the input scans' orientation")
    ap.add_argument("--mirror", action="store_true",
                    help="mirror output frames left-right (as seen in preview.jpg)")
    ap.add_argument("--jpeg", action="store_true",
                    help="also write half-resolution 8-bit JPEGs to OUT/jpg/")
    ap.add_argument("--jpeg-quality", type=int, default=92)
    ap.add_argument("--grade", choices=["none", "neutral", "wb"], default="none",
                    help="grade each frame as if scanned on its own: neutral = VueScan-style "
                         "Neutral levels; wb = levels plus white balance. Scan with VueScan Color "
                         "balance = None so all scans match, then let rollfix grade")
    ap.add_argument("--black-pct", type=float, default=0.1,
                    help="--grade: %% of pixels allowed to clip to black (default 0.1)")
    ap.add_argument("--white-pct", type=float, default=0.5,
                    help="--grade: %% of pixels allowed to clip to white (default 0.5)")
    ap.add_argument("--gamma", type=float, default=2.2,
                    help="--grade: gamma of the scans' encoding (default 2.2)")
    ap.add_argument("--wb-strength", type=float, default=0.7,
                    help="--grade wb: 0 keeps the cast, 1 makes the brightest area fully neutral "
                         "(default 0.7)")
    ap.add_argument("--match-tone", action="store_true",
                    help="even out brightness/colour steps between scans (fits a tone curve in "
                         "each overlap; use when VueScan's colour was not locked)")
    ap.add_argument("--blend-mm", type=float, default=None,
                    help="cross-fade width at each join in mm (default 0, or 2 with --match-tone)")
    ap.add_argument("--even-spacing", action="store_true",
                    help="the camera advances the film evenly (e.g. an SLR): fit one frame spacing "
                         "to the clearest frame gaps and cut the whole roll on that grid, also "
                         "through dark stretches where no frame line is visible")
    ap.add_argument("--keep-blank", action="store_true",
                    help="keep blank frames at the roll ends (default: skip them)")
    ap.add_argument("--keep-partial", action="store_true", help="also write cut-off end frames")
    ap.add_argument("--dry-run", action="store_true", help="only align and write preview.jpg")
    ap.add_argument("--preview-height", type=int, default=300)
    args = ap.parse_args()

    if os.path.isdir(args.input):
        paths = [p for p in glob.glob(os.path.join(args.input, "*"))
                 if p.lower().endswith((".tif", ".tiff"))]
    else:
        paths = glob.glob(args.input)
    paths.sort(key=natural_key)
    if len(paths) < 1:
        sys.exit("no TIFF files found")
    print(f"{len(paths)} scans: {os.path.basename(paths[0])} .. {os.path.basename(paths[-1])}")

    dpi = args.dpi or read_dpi(paths[0]) or 4000.0
    ppm = dpi / 25.4
    print(f"dpi {dpi:.0f}  ({ppm:.2f} px/mm)")

    extras = []
    for a in args.add or []:
        if os.path.isdir(a):
            extras += sorted((q for q in glob.glob(os.path.join(a, "*"))
                              if q.lower().endswith((".tif", ".tiff"))), key=natural_key)
        elif os.path.isfile(a):
            extras.append(a)
        else:
            sys.exit(f"--add: not found: {a}")
    tail = []
    for a in args.tail or []:
        if os.path.isdir(a):
            tail += sorted((q for q in glob.glob(os.path.join(a, "*"))
                            if q.lower().endswith((".tif", ".tiff"))), key=natural_key)
        elif os.path.isfile(a):
            tail.append(a)
        else:
            sys.exit(f"--tail: not found: {a}")
    tail.reverse()  # roll order: the last scan of the back round is nearest the roll's start
    ex_real = {os.path.realpath(q) for q in extras + tail}
    paths = [q for q in paths if os.path.realpath(q) not in ex_real]
    n0 = len(paths)
    n1 = n0 + len(extras)
    allp = paths + extras + tail
    N = len(allp)
    if extras:
        print(f"{len(extras)} extra scans to fit in (--add)")
    if tail:
        print(f"{len(tail)} scans from the roll's far end (--tail), turned 180 degrees")

    def label(i):
        base = os.path.splitext(os.path.basename(allp[i]))[0]
        m = re.search(r"(\d+)([A-Za-z]?)$", base)
        lab = m.group(1) + m.group(2) if m else base
        return lab if i < n0 else ("+" if i < n1 else "~") + lab
    labels = [label(i) for i in range(N)]

    scans = Scans(allp, args.axis, args.reverse, flip=range(n1, N))
    min_ov = int(args.min_overlap_mm * ppm)
    max_dy = int(args.max_shift_mm * ppm)
    D = 8  # downscale for whole-scan matching

    # ---- pass 1: read every scan once; register roll neighbours (filename order)
    first = scans.load(0)
    H0 = first.shape[0]
    f = max(1, int(round(H0 / args.preview_height)))
    f = max(f, int(np.ceil(N * first.shape[1] / 60000)))  # JPEG width limit 65535
    widths, heights, profs, tiles, smalls = [], [], [], [], []
    mids, D2 = {}, max(1, min(D, int(ppm // 20)))  # ~20 px/mm copies for the --tail join
    profs_hi, profs_sd, profs_em, profs_ea = [], [], [], []
    regs0 = {}
    prev_g = None
    for i in range(N):
        a = scans.load(i)
        g = gray(a)
        h, w = g.shape
        widths.append(w)
        heights.append(h)
        profs.append(np.median(g[int(h * 0.2): int(h * 0.8)], axis=0))  # robust to picture detail
        profs_hi.append(np.percentile(g[int(h * 0.05): int(h * 0.95): 4], 90, axis=0))
        profs_sd.append(g[int(h * 0.1): int(h * 0.9): 4].std(axis=0))
        em_, ea_ = edge_profile(g, ppm)
        profs_em.append(em_)
        profs_ea.append(ea_)
        sg = small_gray(g, D)
        smalls.append(gradmag(sg))
        if i >= n1 or (N > n1 and i < n0):
            mids[i] = sg if D2 == D else small_gray(g, D2)  # for joining the --tail rounds
        t = a[::f, ::f, : min(3, a.shape[2])].astype(np.float32)
        if a.dtype == np.uint16:
            t /= 257.0
        tiles.append(np.clip(t, 0, 255).astype(np.uint8))
        if 0 < i < n0 or i > n1:  # roll neighbours (each scan round on its own)
            ov, dy, sc = register(prev_g, g, min_ov, int(args.max_overlap_mm * ppm), max_dy)
            regs0[(i - 1, i)] = [ov, dy, sc, sc < args.min_score]
            print(f"  {labels[i-1]:>6}->{labels[i]:<6}: overlap {ov/ppm:6.2f} mm  shift {dy/ppm:+5.2f} mm"
                  f"  score {sc:.2f}{'' if sc >= args.min_score else '  WEAK'}")
        prev_g = g if (i < n0 or i >= n1) else None

    ok_ov = [r[0] for r in regs0.values() if not r[3]]
    if not ok_ov and not args.step_mm:
        sys.exit("no reliable overlaps (wrong --axis / --reverse?); or pass --step-mm")
    med_ov = int(np.median(ok_ov)) if ok_ov else int(np.median(widths) - args.step_mm * ppm)
    for (a, b), r in regs0.items():
        if not r[3] and abs(r[0] - med_ov) > args.max_slip_mm * ppm:
            r[3] = True
            print(f"  {labels[a]}->{labels[b]}: overlap {r[0]/ppm:.2f} mm is implausible "
                  f"(median {med_ov/ppm:.2f}) - false match, treated as WEAK")

    # ---- relations between scans: (a, b, dx, dy, score), b origin = a origin + (dx, dy)
    rel = []
    for (a, b), r in regs0.items():
        if not r[3]:
            rel.append((a, b, widths[a] - r[0], r[1], r[2]))
    min_cols = max(2, min_ov // D)
    coarse_pairs = [(i, i + 2) for i in range(n0 - 2)]  # bridges over one bad scan
    for j in range(n0, n1):
        coarse_pairs += [(i, j) for i in range(j)]
    for j in range(n1, N):  # --tail: find the join with the front round (and bridge bad scans)
        coarse_pairs += [(i, j) for i in range(n1)] + ([(j - 2, j)] if j - 2 >= n1 else [])
    tail_cands = []
    for a, b in coarse_pairs:
        if b >= n1 and a < n1:
            # joining the two rounds of --tail: demand half a scan of overlap (a few mm can line
            # up any frame gap with any other); the coarse score is only a lead, checked below
            # picture rows only: the film-border edges match at any position along the film
            ha, hb = smalls[a].shape[0], smalls[b].shape[0]
            sy, sx, sc = locate(smalls[a][ha // 10: ha - ha // 10], smalls[b][hb // 10: hb - hb // 10],
                                smalls[b].shape[1] // 2)
            sy += ha // 10 - hb // 10
            if sc >= 0.2:
                tail_cands.append((sc, a, b, sx * D, sy * D))
            continue
        sy, sx, sc = locate(smalls[a], smalls[b], max(min_cols, int(3 * ppm / D)))
        if sc >= max(0.7, args.min_score) and (b >= n0 or sx * D > 3 * ppm):
            rel.append((a, b, sx * D, sy * D, sc))

    if N > n1:
        # check the best leads at (near) full resolution; keep those that really match
        f2 = D2

        def refine(a, b, dx, dy):
            # at ~20 px/mm on the picture rows only (film-border edges match anywhere and
            # inflate false matches); the chain's precise joins refine at full resolution later
            if dx < 0:
                r_ = refine(b, a, -dx, -dy)
                return None if r_ is None else (-r_[0], -r_[1], r_[2])
            exp_ov = (widths[a] - dx) / f2
            if exp_ov * f2 < 2 * min_ov:
                return None
            ga, gb = mids[a], mids[b]
            ca, cb = ga.shape[0] // 10, gb.shape[0] // 10
            ov, dy2, sc = register(ga[ca: ga.shape[0] - ca], gb[cb: gb.shape[0] - cb],
                                   max(2, int(exp_ov - 2 * ppm / f2)), int(exp_ov + 2 * ppm / f2),
                                   int(2 * ppm / f2), int(dy / f2) + cb - ca)
            return widths[a] - ov * f2, (dy2 - cb + ca) * f2, sc

        # where each scan sits within its own round (neighbour joins; median step if weak)
        steps_ = [widths[a] - r[0] for (a, b), r in regs0.items() if not r[3]]
        stp = int(np.median(steps_)) if steps_ else int((args.step_mm or 30) * ppm)
        xr, yr = {0: 0, n1: 0}, {0: 0, n1: 0}
        for i in list(range(1, n0)) + list(range(n1 + 1, N)):
            r = regs0.get((i - 1, i))
            ok_ = r is not None and not r[3]
            xr[i] = xr[i - 1] + (widths[i - 1] - r[0] if ok_ else stp)
            yr[i] = yr[i - 1] + (r[1] if ok_ else 0)

        tail_cands.sort(reverse=True)
        good, tried, checked = [], [], {}
        for sc0, a, b, dx, dy in tail_cands[:20]:
            r_ = refine(a, b, dx, dy)
            tried.append((labels[a], labels[b], sc0, r_[2] if r_ else None))
            if r_:
                checked[(a, b)] = r_
            if r_ and r_[2] >= args.min_score and a < n0:
                good.append((r_[2], a, b, xr[a] + r_[0] - xr[b], yr[a] + r_[1] - yr[b]))
        # Each match implies where the whole back round sits. A single pair can match falsely
        # (frame gaps line up), so test each placement on several scan pairs it says overlap.
        hyps = []
        for g_ in sorted(good, reverse=True):
            if all(abs(g_[3] - h[0]) > 1.5 * ppm for h in hyps):
                hyps.append((g_[3], g_[4]))
        results = []
        for tx, ty in hyps[:4]:
            pairs = {}
            for b in range(n1, N):
                for a in range(n0):
                    dx = tx + xr[b] - xr[a]
                    ov_ = widths[a] - abs(dx)
                    if ov_ >= 0.5 * widths[a] and (b not in pairs or ov_ > pairs[b][0]):
                        pairs[b] = (ov_, a, dx, ty + yr[b] - yr[a])
            bs = sorted(pairs)
            if len(bs) > 5:
                bs = [bs[int(round(k * (len(bs) - 1) / 4))] for k in range(5)]
            scs, rels_ = [], []
            for b in bs:
                ov_, a, dx, dy = pairs[b]
                r_ = checked.get((a, b))
                if r_ is None or abs(r_[0] - dx) > 1.5 * ppm:
                    r_ = refine(a, b, dx, dy)
                    if r_:
                        checked[(a, b)] = r_
                scs.append(r_[2] if r_ else 0.0)
                if r_ and r_[2] >= args.min_score:
                    rels_.append((a, b, r_[0], r_[1], r_[2]))
            if scs:
                results.append((float(np.mean(scs)), len(scs), rels_, tx))
        results.sort(key=lambda r: r[0], reverse=True)
        if results:
            print("  --tail placements checked: " + "; ".join(
                f"{labels[r[2][0][0]] + ' ~ ' + labels[r[2][0][1]] if r[2] else '?'} "
                f"mean score {r[0]:.2f} over {r[1]} pair(s)" for r in results))
        ok_join = False
        if results:
            best_r = results[0]
            second = results[1][0] if len(results) > 1 else 0.0
            ok_join = best_r[0] >= 0.65 and (best_r[0] >= 0.9 or best_r[0] - second >= 0.08)
        if ok_join:
            for r_ in best_r[2]:
                rel.append(r_)
            print("  --tail join: " + ", ".join(
                f"{labels[a]} ~ {labels[b]} (overlap {(widths[a] - abs(dx)) / ppm:.1f} mm, score {sc:.2f})"
                for a, b, dx, dy, sc in best_r[2][:5]))
        else:
            if results:
                print("  --tail: no placement clearly better than the others - not trusted")
            print("  --tail join not found; best leads (coarse score -> full-res score): " +
                  (", ".join(f"{x} ~ {y} {c:.2f} -> {'-' if f_ is None else f'{f_:.2f}'}"
                             for x, y, c, f_ in tried[:5]) or "none"))

    # ---- global positions: maximum spanning forest over the relations
    adj = {i: [] for i in range(N)}
    for a, b, dx, dy, sc in rel:
        adj[a].append((sc, b, dx, dy))
        adj[b].append((sc, a, -dx, -dy))
    pos, comp = {}, {}
    comps = []
    for root in list(range(n0)) + list(range(n0, N)):
        if root in pos:
            continue
        cid = len(comps)
        comps.append([root])
        pos[root] = (0, 0)
        comp[root] = cid
        heap = [(-sc, root, nb, dx, dy) for sc, nb, dx, dy in adj[root]]
        heapq.heapify(heap)
        while heap:
            nsc, src, nb, dx, dy = heapq.heappop(heap)
            if nb in pos:
                continue
            pos[nb] = (pos[src][0] + dx, pos[src][1] + dy)
            comp[nb] = cid
            comps[cid].append(nb)
            for sc, nb2, dx2, dy2 in adj[nb]:
                if nb2 not in pos:
                    heapq.heappush(heap, (-sc, nb, nb2, dx2, dy2))
    # components without any roll scan could not be placed
    placed = []
    for cid, members in enumerate(comps):
        if min(members) >= n1 and len(members) > 1:
            print(f"  could not join the --tail scans {', '.join(labels[m_] for m_ in sorted(members))} "
                  f"to the main scans - the two rounds must overlap (by a frame or more)")
            sys.exit("--tail: the two scan rounds don't overlap; rescan a few frames where they "
                     "meet (or add those scans to either round) and run again")
        if min(members) >= n0:
            for m_ in members:
                print(f"  could not place {os.path.basename(allp[m_])} - no match anywhere in the roll")
            continue
        placed.append(sorted(members, key=lambda q: pos[q][0]))
    placed.sort(key=lambda mem: min(q for q in mem if q < n0))
    # chain components: a real gap in the film (fallback overlap, reported as WEAK)
    # The scanner advances one full step per roll slot (even after an aborted scan), so an
    # unmatched section is placed by slot number from the previous section's last roll scan.
    steps_ok = [widths[a] - r[0] for (a, b), r in regs0.items() if not r[3]]
    step_med = int(np.median(steps_ok)) if steps_ok else int(args.step_mm * ppm)
    prev_mem = None
    for k_, mem in enumerate(placed):
        if prev_mem is None:
            off = -min(pos[q][0] for q in mem)
        else:
            p_ = max(q for q in prev_mem if q < n0)
            r_ = min(q for q in mem if q < n0)
            def slot(q):  # slot number from the filename (files may have been deleted)
                m_ = re.findall(r"\d+", os.path.splitext(os.path.basename(allp[q]))[0])
                return int(m_[-1]) if m_ else q
            nsl = slot(r_) - slot(p_) if slot(r_) > slot(p_) else r_ - p_
            off = pos[p_][0] + nsl * step_med - pos[r_][0]
        for q in mem:
            pos[q] = (pos[q][0] + off, pos[q][1])
        prev_mem = mem
        if k_ > 0:
            print(f"  NOTE: no overlap found before {labels[mem[0]]}; placed with typical overlap")

    # ---- choose the best chain of scans (fewest, best-matching joins)
    order = sorted((q for mem in placed for q in mem), key=lambda q: pos[q][0])
    if os.environ.get("RF_DEBUG"):
        print([(labels[a], labels[b], round(dx / ppm, 1), round(sc, 2)) for a, b, dx, dy, sc in rel])
        print([(labels[q], round(pos[q][0] / ppm, 1), comp[q]) for q in order])
    xs = {q: pos[q][0] for q in order}
    left = min(xs.values())
    right = max(xs[q] + widths[q] for q in order)
    prog = 5 * ppm

    def seam_cost(a, b):
        sx = int(round((pos[b][0] - pos[a][0]) / D))
        sy = int(round((pos[b][1] - pos[a][1]) / D))
        # film not covered between a and b costs heavily (prefer full-length scans)
        hole = max(0.0, (pos[b][0] - pos[a][0] - widths[a]) / ppm)
        va, vb = views2(smalls[a], smalls[b], sy, sx)
        r0 = regs0.get((a, b))
        if (va is None or va.shape[1] < min_cols) and r0 is not None and not r0[3] and comp[a] == comp[b]:
            return (1.0 - r0[2]) + 0.05
        if va is None or va.shape[1] < min_cols or comp[a] != comp[b]:
            return 10.0 + hole
        sc = ncc(va, vb)
        r0 = regs0.get((a, b))
        if r0 is not None and not r0[3]:  # roll neighbours: the full-res match is better evidence
            sc = max(sc, r0[2])
        cross = 1.0 if (a >= n1) != (b >= n1) else 0.0  # cross between --tail rounds only once
        return (1.0 - sc) + 0.05 + cross if sc >= args.min_score else 10.0 + hole

    INF = float("inf")
    cost = {q: (0.0 if xs[q] <= left + prog else INF) for q in order}
    back = {q: None for q in order}
    for ia, a in enumerate(order):
        if cost[a] == INF:
            continue
        ra = xs[a] + widths[a]
        nxt = [b for b in order[ia + 1:] if xs[b] - xs[a] >= prog and xs[b] + widths[b] > ra]
        cands = [b for b in nxt if xs[b] <= ra - min_ov][:12] or nxt[:1]
        for b in cands:
            c = cost[a] + seam_cost(a, b)
            if c < cost[b]:
                cost[b], back[b] = c, a
    ends = [q for q in order if xs[q] + widths[q] >= right - prog and cost[q] < INF]
    q = min(ends, key=lambda e: cost[e])
    seq = []
    while q is not None:
        seq.append(q)
        q = back[q]
    seq.reverse()
    unused = [q for q in range(n0) if q not in seq]
    used_ex = [q for q in seq if q >= n0]
    if unused or used_ex or len(seq) != n0:
        print(f"chain: {len(seq)} scans" +
              (f"; dropped {', '.join(labels[q] for q in unused)}" if unused else "") +
              (f"; using added {', '.join(labels[q] for q in used_ex)}" if used_ex else ""))

    # ---- precise joins along the chain
    regs = []
    for a, b in zip(seq, seq[1:]):
        r0 = regs0.get((a, b))
        exp_ov = pos[a][0] + widths[a] - pos[b][0]
        exp_dy = pos[b][1] - pos[a][1]
        if r0 is not None and not r0[3]:
            regs.append(list(r0))
            continue
        if exp_ov >= min_ov:
            ov, dy, sc = register(gray(scans.load(a)), gray(scans.load(b)),
                                  max(min_ov, int(exp_ov - 1.5 * ppm)), int(exp_ov + 1.5 * ppm),
                                  max_dy, int(exp_dy))
        else:
            ov, dy, sc = exp_ov, exp_dy, 0.0
        if sc < args.min_score and exp_ov >= min_ov:  # retry: wider sideways search
            ov2, dy2, sc2 = register(gray(scans.load(a)), gray(scans.load(b)),
                                     max(min_ov, int(exp_ov - 3 * ppm)), int(exp_ov + 3 * ppm),
                                     int(4 * ppm), int(exp_dy))
            if sc2 > sc:
                ov, dy, sc = ov2, dy2, sc2
        weak = sc < args.min_score
        if weak:
            ov, dy = int(exp_ov), int(exp_dy)
        regs.append([int(ov), int(dy), sc, weak])
        print(f"  {labels[a]:>6}->{labels[b]:<6}: overlap {ov/ppm:6.2f} mm  shift {dy/ppm:+5.2f} mm"
              f"  score {sc:.2f}{'  WEAK (using estimated position)' if weak else ''}")

    # re-index everything to the chain
    widths = [widths[q] for q in seq]
    heights = [heights[q] for q in seq]
    profs = [profs[q] for q in seq]
    profs_hi = [profs_hi[q] for q in seq]
    profs_sd = [profs_sd[q] for q in seq]
    profs_em = [profs_em[q] for q in seq]
    profs_ea = [profs_ea[q] for q in seq]
    tiles = [tiles[q] for q in seq]
    short = [labels[q] for q in seq]
    n = len(seq)

    # ---- placement
    gx, gy = [0], [0]
    for k, (ov, dy, *_) in enumerate(regs):
        gx.append(gx[k] + widths[k] - ov)
        gy.append(gy[k] + dy)
    y0 = max(gy)
    y1 = min(gy[i] + heights[i] for i in range(n))
    X = gx[-1] + widths[-1]
    own = []
    for i in range(n):
        s_ = 0 if i == 0 else (gx[i] + gx[i - 1] + widths[i - 1]) // 2
        e_ = X if i == n - 1 else (gx[i + 1] + gx[i] + widths[i]) // 2
        s_, e_ = max(s_, gx[i]), min(e_, gx[i] + widths[i])  # real gaps stay black
        own.append((s_, max(s_, e_)))
    print(f"strip: {X/ppm:.2f} mm x {(y1-y0)/ppm:.2f} mm")

    # ---- tone matching: curves chained outwards from the middle scan
    C3 = min(3, first.shape[2])
    luts = None
    if args.match_tone:
        if first.dtype not in (np.uint8, np.uint16):
            print(f"  --match-tone: {first.dtype} scans not supported, skipped")
        else:
            vmax = int(np.iinfo(first.dtype).max)
            ident = np.arange(vmax + 1, dtype=np.float64)
            fwd, bwd, steps = [], [], []
            for k, (ov, dy, sc, weak) in enumerate(regs):
                if weak or ov < min_ov:
                    fwd.append(None)
                    bwd.append(None)
                    continue
                sa, sb = overlap_samples(scans.load(seq[k]), scans.load(seq[k + 1]), ov, dy, C3)
                fwd.append(fit_tone(sb, sa, vmax))   # scan k+1 values -> scan k
                bwd.append(fit_tone(sa, sb, vmax))   # scan k values -> scan k+1
                steps.append((float(np.abs(np.median(sa - sb, axis=0)).max()) / vmax * 100,
                              f"{short[k]}|{short[k+1]}"))
            ref = n // 2
            cur = [None] * n
            cur[ref] = [ident] * C3
            for i in range(ref + 1, n):
                m = fwd[i - 1]
                cur[i] = [ident] * C3 if m is None else \
                    [np.interp(m[c], ident, cur[i - 1][c]) for c in range(C3)]
            for i in range(ref - 1, -1, -1):
                m = bwd[i]
                cur[i] = [ident] * C3 if m is None else \
                    [np.interp(m[c], ident, cur[i + 1][c]) for c in range(C3)]
            luts = [np.stack([np.clip(np.rint(l), 0, vmax) for l in cur[i]]).astype(first.dtype)
                    for i in range(n)]
            steps.sort(reverse=True)
            print(f"tone match: {len(steps)} joins, reference {short[ref]}; largest steps "
                  + ", ".join(f"{lab} {s:.1f}%" for s, lab in steps[:5]))
    blend = args.blend_mm if args.blend_mm is not None else (2.0 if args.match_tone else 0.0)

    def tone(arr, i):
        """Apply scan i's tone curve to the colour channels of arr (copy)."""
        if luts is None:
            return arr
        arr = arr.copy()
        for c in range(min(C3, arr.shape[-1])):
            arr[..., c] = luts[i][c][arr[..., c]]
        return arr

    prof = np.zeros(X, np.float32)
    prof_hi = np.zeros(X, np.float32)
    prof_sd = np.zeros(X, np.float32)
    prof_em = np.zeros(X, np.float32)
    prof_ea = np.zeros(X, np.float32)
    for i, (s_, e_) in enumerate(own):
        prof_em[s_:e_] = profs_em[i][s_ - gx[i]: e_ - gx[i]]
        prof_ea[s_:e_] = profs_ea[i][s_ - gx[i]: e_ - gx[i]]
        prof[s_:e_] = profs[i][s_ - gx[i]: e_ - gx[i]]
        prof_hi[s_:e_] = profs_hi[i][s_ - gx[i]: e_ - gx[i]]
        prof_sd[s_:e_] = profs_sd[i][s_ - gx[i]: e_ - gx[i]]

    # ---- frames
    if args.offset_mm is not None:
        if not args.pitch_mm:
            sys.exit("--offset-mm needs --pitch-mm")
        p = args.pitch_mm * ppm
        cells, k = [], 0
        while args.offset_mm * ppm + k * p < X:
            st = args.offset_mm * ppm + k * p
            cells.append((st, st + p))
            k += 1
        mode = "manual"
    else:
        ev = even_frames(prof_sd, prof_hi, ppm, X, args.pitch_mm) if args.even_spacing else None
        if args.even_spacing and ev is None:
            print("  even spacing: fewer than 3 clear frame gaps agree - using normal frame detection")
        if ev is not None:
            cells, p, (n_in, n_gaps, rms_) = ev
            print(f"  even spacing: pitch {p / ppm:.3f} mm, fitted to {n_in} of {n_gaps} clear frame gaps "
                  f"(rms {rms_:.2f} mm)")
            mode = "even"
            auto_frames.banded = None
        else:
            cells, p = auto_frames(prof, ppm, args.pitch_mm, prof_hi, (prof_em, prof_ea))
            mode = "auto"
        if auto_frames.banded:
            print(f"  frame lines: {auto_frames.banded[0]} centred on their boundary band, "
                  f"{auto_frames.banded[1]} moved with their neighbours")
        if args.cut:
            edges = [c[0] for c in cells] + [cells[-1][1]]
            for mm in args.cut:
                k = int(np.argmin([abs(e - mm * ppm) for e in edges]))
                print(f"  cut at {mm:.1f} mm (auto had {edges[k]/ppm:.1f} mm)")
                edges[k] = mm * ppm
            edges.sort()
            cells = list(zip(edges[:-1], edges[1:]))
    if not args.keep_blank:
        cells, nb = drop_blank_ends(cells, prof_sd)
        if nb:
            print(f"skipped {nb} blank frame(s) at the roll ends (--keep-blank to keep)")
    wpx = args.width_mm * ppm if args.width_mm else None
    frames = []
    for st, en in cells:
        if wpx:
            c = (st + en) / 2
            st, en = c - wpx / 2, c + wpx / 2
        full = en - st
        st, en = int(round(max(0, st))), int(round(min(X, en)))
        if en - st >= 0.95 * full or (args.keep_partial and en - st > 0.3 * full):
            frames.append((st, en))
    print(f"{mode}: pitch {p/ppm:.2f} mm, {len(frames)} frames")
    for k, (st, en) in enumerate(frames, 1):
        src = [short[i] for i, (a0, a1) in enumerate(own) if a0 < en and a1 > st]
        print(f"  frame {k:2d}: {st/ppm:8.2f} - {en/ppm:8.2f} mm  (width {(en-st)/ppm:.2f})"
              f"  from {' + '.join(src)}")

    ok = seam_report(regs, widths, gx, own, profs, frames, ppm, args, mode)

    # ---- preview
    os.makedirs(args.out, exist_ok=True)
    ph = (y1 - y0) // f
    ruler = 40
    prev = np.zeros((ph + ruler, X // f + 1, 3), np.uint8)
    for i, (s, e) in enumerate(own):
        t = tiles[i][(y0 - gy[i]) // f:][:ph]
        if luts is not None:   # tiles are 8-bit: map through the curve at 8-bit steps
            sc8 = 257 if first.dtype == np.uint16 else 1
            l8 = (luts[i][:, np.arange(256) * sc8] // sc8).astype(np.uint8)
            t = np.stack([l8[c][t[..., c]] for c in range(t.shape[2])], axis=2)
        dcols = np.arange(s // f, min(e // f + 1, prev.shape[1]))  # no rounding gaps
        scols = np.clip((dcols * f - gx[i]) // f, 0, t.shape[1] - 1)
        prev[: t.shape[0], dcols] = t[:, scols]
    if args.grade != "none":   # approximate: measured on the preview's own pixels
        for st, en in frames:
            r = prev[:ph, st // f: en // f]
            if r.size:
                lu, _ = grade_luts(r, 255, args.grade, args.black_pct, args.white_pct, args.gamma,
                                   args.wb_strength, np.uint8)
                prev[:ph, st // f: en // f] = np.stack([lu[c][r[..., c]] for c in range(3)], axis=2)
    im = Image.fromarray(prev)
    d = ImageDraw.Draw(im)
    for mm in range(0, int(X / ppm) + 1):
        x = mm * ppm / f
        L = 14 if mm % 10 == 0 else (8 if mm % 5 == 0 else 3)
        d.line([(x, ph), (x, ph + L)], fill=(255, 255, 255))
        if mm % 10 == 0:
            d.text((x + 2, ph + 16), str(mm), fill=(255, 255, 255))
    for k, (st, en) in enumerate(frames, 1):
        d.line([(st / f, 0), (st / f, ph)], fill=(0, 255, 0), width=2)
        d.line([(en / f, 0), (en / f, ph)], fill=(255, 0, 0), width=2)
        d.text((st / f + 4, 4), str(k), fill=(255, 255, 0))
    for i in range(1, n):  # scan seams, labelled "prev|next" file numbers
        xs = own[i][0] / f
        d.line([(xs, ph - 10), (xs, ph)], fill=(0, 160, 255), width=2)
        d.text((xs + 3, ph - 22), f"{short[i-1]}|{short[i]}", fill=(0, 200, 255))
    pv = os.path.join(args.out, "preview.jpg")
    im.save(pv, quality=90)
    print(f"preview: {pv}  (green=frame start, red=end, blue=scan seam, ruler in mm)")
    if args.dry_run:
        sys.exit(0 if ok else 2)

    # ---- write frames
    C, dt = (first.shape[2] if args.keep_ir else min(3, first.shape[2])), first.dtype
    for k, (st, en) in enumerate(frames, 1):
        out = np.zeros((y1 - y0, en - st, C), dt)
        for i, (s, e) in enumerate(own):
            a0, a1 = max(st, s), min(en, e)
            if a0 >= a1:
                continue
            a = scans.load(seq[i])
            out[:, a0 - st: a1 - st] = tone(a[y0 - gy[i]: y1 - gy[i], a0 - gx[i]: a1 - gx[i], :C], i)
        for i in range(1, n) if blend > 0 else ():   # cross-fade good joins
            if regs[i - 1][3]:
                continue
            c = own[i][0]
            hw = int(min(blend * ppm / 2, c - gx[i], gx[i - 1] + widths[i - 1] - c))
            b0, b1 = max(st, c - hw), min(en, c + hw)
            if hw < 2 or b0 >= b1:
                continue
            A = tone(scans.load(seq[i - 1])[y0 - gy[i - 1]: y1 - gy[i - 1],
                                            b0 - gx[i - 1]: b1 - gx[i - 1], :C], i - 1)
            B = tone(scans.load(seq[i])[y0 - gy[i]: y1 - gy[i], b0 - gx[i]: b1 - gx[i], :C], i)
            w = ((np.arange(b0, b1) - (c - hw) + 0.5) / (2 * hw))[None, :, None].astype(np.float32)
            mix = A.astype(np.float32) * (1 - w) + B.astype(np.float32) * w
            out[:, b0 - st: b1 - st] = np.rint(mix).astype(dt)
        if args.grade != "none" and dt in (np.uint8, np.uint16) and C >= 3:
            lu, info = grade_luts(out, int(np.iinfo(dt).max), args.grade, args.black_pct,
                                  args.white_pct, args.gamma, args.wb_strength, dt)
            for c in range(3):
                out[..., c] = lu[c][out[..., c]]
            print(f"  frame {k:2d}: {args.grade} {info}")
        if args.rotate is not None or args.mirror:   # orientation as seen in preview.jpg, then rotate
            if args.mirror:
                out = out[:, ::-1]
            out = np.rot90(out, k=-(args.rotate // 90))
        else:
            out = scans.unorient(out)    # same orientation as the input scans
        if C == 1:
            out = out[..., 0]
        # metadata from the scan contributing most to this frame
        best = max(range(n), key=lambda i: min(en, own[i][1]) - max(st, own[i][0]))
        kw, extra = source_meta(allp[seq[best]])
        path = os.path.join(args.out, f"frame_{k:02d}.tif")
        tifffile.imwrite(path, np.ascontiguousarray(out),
                         photometric="rgb" if C >= 3 else "minisblack",
                         resolution=(dpi, dpi), resolutionunit="INCH",
                         metadata=None, extratags=extra, **kw)
        print(f"  wrote {path}")
        if args.jpeg:
            jdir = os.path.join(args.out, "jpg")
            os.makedirs(jdir, exist_ok=True)
            rgb = out if out.ndim == 3 else np.repeat(out[..., None], 3, axis=2)
            rgb = rgb[..., :3].astype(np.float32)
            h2, w2 = rgb.shape[0] // 2 * 2, rgb.shape[1] // 2 * 2
            rgb = rgb[:h2, :w2].reshape(h2 // 2, 2, w2 // 2, 2, 3).mean(axis=(1, 3))  # half size
            if dt == np.uint16:
                rgb /= 257.0
            img = Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))
            jkw = {"quality": args.jpeg_quality, "dpi": (dpi / 2, dpi / 2)}
            if kw.get("iccprofile"):
                jkw["icc_profile"] = kw["iccprofile"]
            jpath = os.path.join(jdir, f"frame_{k:02d}.jpg")
            img.save(jpath, **jkw)
            print(f"  wrote {jpath}")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()

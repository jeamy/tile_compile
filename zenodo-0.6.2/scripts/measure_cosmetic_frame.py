"""Per-frame cosmetic correction on one calibrated M31 CFA frame, before and after the
v0.6.2 star protection (tile_compile v0.6.2 Zenodo bundle).

Usage: python measure_cosmetic_frame.py CAL_FRAME.fit

A numpy port of image::cosmetic_correction_cfa (sigma 5): per Bayer plane median and MAD
sigma; a pixel is a hot candidate if it lies above median + 5 sigma with at most one same-
colour neighbour (2 px away) above that, or above the local median of the 8 same-colour
neighbours by a floor with at most one supporting neighbour, or far above it. v0.6.2 keeps a
candidate if two or more of its 8 direct neighbours (other colours) lie above
max(3 sigma, 20 % of its excess), each relative to its plane's median and the 5x5 ring.
Stars are extended peaks of the 2x2 luminance (> 15 sigma, the 8 neighbours above 25 % of
the peak), so that isolated hot pixels do not count as stars.
Writes JSON on the last line.
"""
import json, sys
import numpy as np
from astropy.io import fits
from numpy.lib.stride_tricks import sliding_window_view as sw

m = fits.getdata(sys.argv[1]).astype(np.float32); h, w = m.shape
P = np.pad(m, 2, mode="edge")
N = np.stack([P[2 + dy:2 + dy + h, 2 + dx:2 + dx + w] for dy in (-2, 0, 2) for dx in (-2, 0, 2) if dy or dx])
med = np.zeros((2, 2)); sg = np.zeros((2, 2)); old = np.zeros((h, w), bool)
for py in (0, 1):
    for px in (0, 1):
        v = m[py::2, px::2]; med[py, px] = np.median(v); sg[py, px] = 1.4826 * np.median(np.abs(v - med[py, px]))
        thr = med[py, px] + 5 * sg[py, px]; nn = N[:, py::2, px::2]
        g = (v > thr) & ((nn > thr).sum(0) <= 1)
        lm = np.median(nn, 0); ls = 1.4826 * np.median(np.abs(nn - lm), 0)
        fl = np.maximum.reduce([2 * ls, np.full_like(ls, 0.35 * 5 * sg[py, px]), 0.01 * np.maximum(1, np.abs(lm))])
        loc = (v > lm + fl) & ((nn > lm + 0.5 * fl).sum(0) <= 1)
        old[py::2, px::2] = g | loc | (v > lm + 5 * fl)
MED = np.tile(med, (h // 2, w // 2)); SG = np.tile(sg, (h // 2, w // 2))
rel = m - MED; R = np.pad(rel, 2, mode="edge"); RS = np.pad(SG, 2, mode="edge")
level = np.median(np.stack([R[2 + dy:2 + dy + h, 2 + dx:2 + dx + w] for dy in range(-2, 3) for dx in range(-2, 3) if max(abs(dy), abs(dx)) == 2]), 0)
exc = rel - level; lit = np.zeros((h, w), int)
for dy in (-1, 0, 1):
    for dx in (-1, 0, 1):
        if dy or dx:
            lit += (R[2 + dy:2 + dy + h, 2 + dx:2 + dx + w] - level) > np.maximum(3 * RS[2 + dy:2 + dy + h, 2 + dx:2 + dx + w], 0.2 * exc)
new = old & ~(lit >= 2)
repl = np.median(N, 0)

L = (m[0::2, 0::2] + m[0::2, 1::2] + m[1::2, 0::2] + m[1::2, 1::2]) / 4
bg = np.median(L); s = 1.4826 * np.median(np.abs(L - bg))
pk = (L == sw(np.pad(L, 3, mode="edge"), (7, 7)).max(axis=(2, 3))) & (L > bg + 15 * s)
ys, xs = np.nonzero(pk)
nbs = (sw(np.pad(L, 1, mode="edge"), (3, 3)).sum(axis=(2, 3)) - L) / 8
ext = (nbs[ys, xs] - bg) > 0.25 * (L[ys, xs] - bg)
ys, xs = ys[ext], xs[ext]; amp = (L[ys, xs] - bg) / s
res = {"frame": sys.argv[1], "plane_sigma": sg.ravel().tolist(), "pixels": int(h * w),
       "replaced_before": int(old.sum()), "replaced_after": int(new.sum()), "stars_extended": int(len(ys)), "bins": []}
for lo, hi in [(15, 30), (30, 100), (100, 300), (300, 1e9)]:
    row = {"snr_lo": lo, "snr_hi": hi if hi < 1e8 else None}
    for name, mask in (("before", old), ("after", new)):
        c = m.copy(); c[mask] = repl[mask]; hit = []; loss = []
        for y, x, a in zip(ys, xs, amp):
            if not (lo < a <= hi):
                continue
            Y, X = 2 * y, 2 * x; win = m[Y - 3:Y + 5, X - 3:X + 5]
            if win.shape != (8, 8):
                continue
            j = np.unravel_index(np.argmax(win), win.shape); yy, xx = Y - 3 + j[0], X - 3 + j[1]
            reg = (slice(yy - 3, yy + 4), slice(xx - 3, xx + 4))
            hit.append(mask[yy, xx]); loss.append((m[reg] - c[reg]).sum() / (m[reg] - MED[reg]).sum())
        row["n"] = len(hit); row[f"peak_replaced_{name}"] = float(np.mean(hit)); row[f"flux_removed_{name}"] = float(np.median(loss))
    res["bins"].append(row)
    print(f"SNR {lo}-{hi if hi < 1e8 else 'inf'}: n={row['n']} peak replaced {100*row['peak_replaced_before']:.0f}% -> {100*row['peak_replaced_after']:.0f}%, "
          f"flux removed {100*row['flux_removed_before']:.1f}% -> {100*row['flux_removed_after']:.1f}%")
z = rel / SG; Z = np.pad(z, 1, mode="edge")
nmax = np.max(np.stack([Z[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]), 0)
for lo in (8, 20):
    iso = (z > lo) & (nmax < 4)
    res[f"isolated_above_{lo}sigma"] = {"n": int(iso.sum()), "corrected_before": float(old[iso].mean()), "corrected_after": float(new[iso].mean())}
    print(f"isolated pixels > {lo} sigma: n={iso.sum()} corrected {100*old[iso].mean():.1f}% -> {100*new[iso].mean():.1f}%")
print(f"replaced pixels: {old.sum()} -> {new.sum()} of {h*w}")
print(json.dumps(res))

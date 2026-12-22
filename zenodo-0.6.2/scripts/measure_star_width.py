"""Star width of M31 runs on the same stars (tile_compile v0.6.2 Zenodo bundle).

Usage: python measure_star_width.py REF_OUTPUTS name=OUTPUTS [name=OUTPUTS ...]

Stars (SNR > 30, as the annotation selects them) are detected once on the
pre-denoise PCC luminance of REF_OUTPUTS; the same positions are measured in
every run and stage. Two widths per star in a 13x13 box:
  moment   - the annotation's FWHM: 2.3548 * sqrt of the second moments of
             max(0, residual); noise clipped at 0 widens it
  halfmax  - 2 * sqrt(A / pi), A the area above half the peak of a 4x
             bilinear upsampling after subtracting the box border's median
Prints the medians and writes JSON to stdout's last line.
"""
import json, sys
import numpy as np
from astropy.io import fits


def lum(p, pre):
    return sum(np.nan_to_num(fits.getdata(f"{p}/{pre}{c}.fit").astype(np.float64)) for c in "RGB") / 3


def bgmap(L, b=64):
    h, w = L.shape; hb, wb = h // b, w // b
    g = np.nanmedian(L[:hb * b, :wb * b].reshape(hb, b, wb, b).transpose(0, 2, 1, 3).reshape(hb, wb, -1), axis=2)
    yi = np.clip((np.arange(h) + .5) / b - .5, 0, hb - 1); xi = np.clip((np.arange(w) + .5) / b - .5, 0, wb - 1)
    y0 = np.floor(yi).astype(int); x0 = np.floor(xi).astype(int); y1 = np.minimum(y0 + 1, hb - 1); x1 = np.minimum(x0 + 1, wb - 1)
    fy = (yi - y0)[:, None]; fx = (xi - x0)[None, :]
    return g[y0][:, x0] * (1 - fy) * (1 - fx) + g[y0][:, x1] * (1 - fy) * fx + g[y1][:, x0] * fy * (1 - fx) + g[y1][:, x1] * fy * fx


def box(a, k):
    c = np.cumsum(np.cumsum(np.pad(a, ((k // 2 + 1, k // 2), (k // 2 + 1, k // 2))), 0), 1)
    return c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]


def detect(L):
    r = L - bgmap(L)
    s = 1.4826 * np.median(np.abs(r[::4, ::4] - np.median(r[::4, ::4])))
    sm = box(r, 3) / 9; ap = box(r, 9); bg = box(r, 13); fl = ap - 81 * (bg - ap) / 88
    g = fl[8:-8:7, 8:-8:7][np.abs(r[8:-8:7, 8:-8:7]) < 5 * s]; fn = 1.4826 * np.median(np.abs(g - np.median(g)))
    m = sm > 10 * s / 3
    for dy in range(-4, 5):
        for dx in range(-4, 5):
            if dy or dx:
                m &= sm >= np.roll(np.roll(sm, dy, 0), dx, 1)
    m[:16] = m[-16:] = 0; m[:, :16] = m[:, -16:] = 0
    ys, xs = np.nonzero(m); snr = fl[ys, xs] / fn; k = snr > 30
    return ys[k], xs[k]


def measure(r, y, x):
    p = r[y - 6:y + 7, x - 6:x + 7]; v = np.maximum(0, p); d = np.arange(-6, 7)
    S = v.sum(); mx = (v.sum(0) * d).sum() / S; my = (v.sum(1) * d).sum() / S
    mom = 2.3548 * np.sqrt((v * ((d[None, :] - mx) ** 2 + (d[:, None] - my) ** 2)).sum() / S / 2)
    ring = np.median(np.concatenate([p[:2].ravel(), p[-2:].ravel(), p[2:-2, :2].ravel(), p[2:-2, -2:].ravel()]))
    q = p - ring; t = np.linspace(0, 12, 49)
    zz = np.array([np.interp(t, np.arange(13), row) for row in q])
    zz = np.array([np.interp(t, np.arange(13), col) for col in zz.T]).T
    return mom, 2 * np.sqrt((zz > zz.max() / 2).sum() / 16.0 / np.pi)


def widths(p, pre, ys, xs):
    L = lum(p, pre); r = L - bgmap(L); out = []
    for a, b in zip(ys, xs):
        w = r[a - 3:a + 4, b - 3:b + 4]
        if w.shape != (7, 7):
            continue
        j = np.unravel_index(np.argmax(w), w.shape); yy = a + j[0] - 3; xx = b + j[1] - 3
        if 6 <= yy < r.shape[0] - 6 and 6 <= xx < r.shape[1] - 6:
            out.append(measure(r, yy, xx))
    return np.array(out)


if __name__ == "__main__":
    ref = sys.argv[1]; runs = [a.split("=", 1) for a in sys.argv[2:]]
    ys, xs = detect(lum(ref, "pcc_predenoise_"))
    res = {"stars": int(len(ys)), "runs": {}}
    for name, p in runs:
        res["runs"][name] = {}
        for st in ("forward_drizzle_raw_", "pcc_"):
            v = widths(p, st, ys, xs)
            res["runs"][name][st.rstrip("_")] = {"moment_median_px": float(np.median(v[:, 0])), "halfmax_median_px": float(np.median(v[:, 1])),
                                                 "halfmax_p25_px": float(np.percentile(v[:, 1], 25)), "halfmax_p75_px": float(np.percentile(v[:, 1], 75)),
                                                 "halfmax_all_px": [round(float(x), 3) for x in v[:, 1]]}
            print(f"{name:10s} {st:22s} n={len(v)} moment {np.median(v[:, 0]):.3f} halfmax {np.median(v[:, 1]):.3f}", flush=True)
    print(json.dumps(res))

"""calibration.dark_scale on M31: a numpy/OpenCV port of image::scale_master_dark and the spread of
its factor (tile_compile v0.6.2 Zenodo bundle).

Usage: python measure_dark_scale.py MASTER_DARK.fits LIGHTS_DIR

The port follows src/image/dark_scale.cpp: per CFA plane the dark's excess = plane - blur31(median5)
minus row and column medians; up to 40 lights spread evenly over the sorted frames, alternately into
two halves; per light and plane light - median5; ratio = min(half A mean, half B mean) / dark excess
at dark pixels between 10 and 50 robust sigma; factor = median of all ratios. Besides the factor of
the runner it reports: the robust spread of the ratios, the factor per Bayer plane, from the first and
the second half of the night alone (20 lights each), and for other sigma windows.
Writes JSON on the last line.
"""
import glob, json, sys
import numpy as np, cv2
from astropy.io import fits

dark = fits.getdata(sys.argv[1]).astype(np.float32)
frames = sorted(glob.glob(sys.argv[2] + "/*.fit*"))
planes = [(0, 0), (0, 1), (1, 0), (1, 1)]


def med(v):  # std::nth_element at size/2, as median_of in dark_scale.cpp
    v = np.asarray(v).ravel(); return float(np.partition(v, len(v) // 2)[len(v) // 2])


def excess_of(p):
    base = cv2.blur(cv2.medianBlur(p, 5), (31, 31), borderType=cv2.BORDER_REFLECT)
    r = p - base
    r -= np.array([med(row) for row in r], np.float32)[:, None]
    r -= np.array([med(col) for col in r.T], np.float32)[None, :]
    return r


def rsig(m):
    v = np.concatenate([m[y, y % 3::3] for y in range(0, m.shape[0], 3)])
    mm = med(v); return 1.4826 * med(np.abs(v - mm))


ex = []; sg = []
for y0, x0 in planes:
    p = np.nan_to_num(dark[y0::2, x0::2]).astype(np.float32); e = excess_of(p); ex.append(e); sg.append(rsig(e))


def light_halves(idx):
    acc = [[None] * 4, [None] * 4]; cnt = [0, 0]
    for s, k in enumerate(idx):
        L = np.nan_to_num(fits.getdata(frames[k]).astype(np.float32))
        for i, (y0, x0) in enumerate(planes):
            p = L[y0::2, x0::2].copy(); hp = p - cv2.medianBlur(p, 5)
            a = acc[s % 2]; a[i] = hp if a[i] is None else a[i] + hp
        cnt[s % 2] += 1
    return acc, cnt


def ratios(acc, cnt, lo=10, hi=50, plane=None):
    out = []
    for i in range(4):
        if plane is not None and i != plane:
            continue
        d = ex[i]; m = (d > lo * sg[i]) & (d < hi * sg[i])
        out.append(np.minimum(acc[0][i][m] / cnt[0], acc[1][i][m] / cnt[1]) / d[m])
    return np.concatenate(out)


n = min(len(frames), 40)
idx = [s * (len(frames) - 1) // (n - 1) for s in range(n)]
acc, cnt = light_halves(idx)
r = ratios(acc, cnt)
res = {"frames": len(frames), "light_samples": n, "plane_sigma": [float(x) for x in sg],
       "factor": med(r), "pixels": int(r.size), "ratio_mad_sigma": 1.4826 * med(np.abs(r - med(r))),
       "ratio_p16_p84": [float(np.percentile(r, 16)), float(np.percentile(r, 84))]}
res["factor_per_plane"] = {f"{y0}{x0}": {"factor": med(ratios(acc, cnt, plane=i)), "pixels": int(ratios(acc, cnt, plane=i).size)}
                           for i, (y0, x0) in enumerate(planes)}
res["sigma_windows"] = {f"{lo}-{hi}": {"factor": med(ratios(acc, cnt, lo, hi)), "pixels": int(ratios(acc, cnt, lo, hi).size)}
                        for lo, hi in ((5, 50), (10, 30), (20, 50), (10, 100), (30, 100))}
early = [s * (len(frames) // 2 - 1) // 19 for s in range(20)]
late = [len(frames) // 2 + s * (len(frames) - len(frames) // 2 - 1) // 19 for s in range(20)]
for name, ix in (("first_half_of_night", early), ("second_half_of_night", late)):
    a, c = light_halves(ix); rr = ratios(a, c); res[name] = {"factor": med(rr), "pixels": int(rr.size), "frames": [ix[0], ix[-1]]}
print(f"factor {res['factor']:.4f} from {res['pixels']} pixels (runner: 0.2772 from 20027); ratio spread (MAD sigma) {res['ratio_mad_sigma']:.3f}, p16-p84 {res['ratio_p16_p84'][0]:.3f}-{res['ratio_p16_p84'][1]:.3f}")
for k, v in res["factor_per_plane"].items():
    print(f"  plane {k}: {v['factor']:.4f} ({v['pixels']} px)")
for k, v in res["sigma_windows"].items():
    print(f"  window {k} sigma: {v['factor']:.4f} ({v['pixels']} px)")
for k in ("first_half_of_night", "second_half_of_night"):
    print(f"  {k}: {res[k]['factor']:.4f} ({res[k]['pixels']} px, frames {res[k]['frames']})")
print(json.dumps(res))

"""Per-frame cosmetic correction on one calibrated M31 CFA frame, run by the C++ functions
themselves (tile_compile v0.6.2 Zenodo bundle).

Usage: python measure_cosmetic_frame_cpp.py DRIVER CAL_FRAME.fit WORKDIR [SIGMA]

DRIVER is scripts/cosmetic_driver built against the library of commit e5012814 (README in
scripts/cosmetic_driver). It runs image::cosmetic_correction_cfa of v0.6.1 (the code before
e5012814, both hot and cold branches, border handling as in the runner) and of v0.6.2 on the
frame. A pixel counts as replaced where the output differs from the input; it is a hot
replacement if it went down, a cold one if it went up. The star sample and the flux
measure are those of measure_cosmetic_frame.py (extended 2x2-luminance peaks above 15 sigma,
flux within 7x7 px of the brightest CFA pixel), here on the driver's real outputs.
The numpy model of measure_cosmetic_frame.py (hot branch only) is compared pixel by pixel.
Writes JSON on the last line.
"""
import json, os, subprocess, sys
import numpy as np
from astropy.io import fits
from numpy.lib.stride_tricks import sliding_window_view as sw

drv, frame, work = sys.argv[1], sys.argv[2], sys.argv[3]
sigma = float(sys.argv[4]) if len(sys.argv) > 4 else 5.0
m = fits.getdata(frame).astype(np.float32); h, w = m.shape
os.makedirs(work, exist_ok=True)
fin, f61, f62 = (os.path.join(work, n) for n in ("in.f32", "v061.f32", "v062.f32"))
m.astype("<f4").tofile(fin)
subprocess.run([drv, fin, str(h), str(w), str(sigma), f61, f62], check=True)
out = {"v061": np.fromfile(f61, "<f4").reshape(h, w), "v062": np.fromfile(f62, "<f4").reshape(h, w)}

med = np.zeros((2, 2)); sg = np.zeros((2, 2))
for py in (0, 1):
    for px in (0, 1):
        v = m[py::2, px::2]; med[py, px] = np.median(v); sg[py, px] = 1.4826 * np.median(np.abs(v - med[py, px]))
MED = np.tile(med, (h // 2, w // 2))

L = (m[0::2, 0::2] + m[0::2, 1::2] + m[1::2, 0::2] + m[1::2, 1::2]) / 4
bg = np.median(L); s = 1.4826 * np.median(np.abs(L - bg))
pk = (L == sw(np.pad(L, 3, mode="edge"), (7, 7)).max(axis=(2, 3))) & (L > bg + 15 * s)
ys, xs = np.nonzero(pk)
nbs = (sw(np.pad(L, 1, mode="edge"), (3, 3)).sum(axis=(2, 3)) - L) / 8
ext = (nbs[ys, xs] - bg) > 0.25 * (L[ys, xs] - bg)
ys, xs = ys[ext], xs[ext]; amp = (L[ys, xs] - bg) / s

res = {"frame": frame, "sigma": sigma, "pixels": int(h * w), "plane_sigma": sg.ravel().tolist(),
       "stars_extended": int(len(ys)), "versions": {}}
for name, c in out.items():
    changed = c != m
    hot = changed & (c < m); cold = changed & (c > m)
    hit = []; loss = []; snr = []
    for y, x, a in zip(ys, xs, amp):
        Y, X = 2 * y, 2 * x; win = m[Y - 3:Y + 5, X - 3:X + 5]
        if win.shape != (8, 8):
            continue
        j = np.unravel_index(np.argmax(win), win.shape); yy, xx = Y - 3 + j[0], X - 3 + j[1]
        reg = (slice(yy - 3, yy + 4), slice(xx - 3, xx + 4))
        if m[reg].shape != (7, 7):
            continue
        hit.append(bool(changed[yy, xx])); loss.append(float((m[reg] - c[reg]).sum() / (m[reg] - MED[reg]).sum())); snr.append(float(a))
    hit = np.array(hit); loss = np.array(loss); snr = np.array(snr)
    v = {"replaced": int(changed.sum()), "replaced_hot": int(hot.sum()), "replaced_cold": int(cold.sum()),
         "stars_measured": int(len(hit)), "star_peaks_replaced": int(hit.sum()),
         "flux_loss_median": float(np.median(loss)), "flux_loss_p95": float(np.percentile(loss, 95)),
         "flux_loss_max": float(loss.max()), "bins": []}
    for lo, hi in [(15, 30), (30, 100), (100, 300), (300, 1e9)]:
        sel = (snr > lo) & (snr <= hi)
        v["bins"].append({"snr_lo": lo, "snr_hi": hi if hi < 1e8 else None, "n": int(sel.sum()),
                          "peak_replaced": float(hit[sel].mean()), "flux_loss_median": float(np.median(loss[sel])),
                          "flux_loss_p95": float(np.percentile(loss[sel], 95))})
    res["versions"][name] = v
    print(f"{name}: replaced {changed.sum()} (hot {hot.sum()}, cold {cold.sum()}); star peaks replaced {hit.sum()}/{len(hit)}; "
          f"flux loss median {100*np.median(loss):.2f}% p95 {100*np.percentile(loss, 95):.2f}% max {100*loss.max():.1f}%")
    for b in v["bins"]:
        print(f"   SNR {b['snr_lo']}-{b['snr_hi'] or 'inf'}: n={b['n']} peak replaced {100*b['peak_replaced']:.0f}% "
              f"flux loss median {100*b['flux_loss_median']:.1f}% p95 {100*b['flux_loss_p95']:.1f}%")

# Isolated bright pixels (8 direct neighbours below 4 sigma): corrected share.
z = (m - MED) / np.tile(sg, (h // 2, w // 2)); Z = np.pad(z, 1, mode="edge")
nmax = np.max(np.stack([Z[1 + dy:1 + dy + h, 1 + dx:1 + dx + w] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]), 0)
for lo in (8, 20):
    iso = (z > lo) & (nmax < 4)
    for name, c in out.items():
        res["versions"][name][f"isolated_above_{lo}sigma"] = {"n": int(iso.sum()), "corrected": float((c != m)[iso].mean())}
        print(f"{name}: isolated pixels > {lo} sigma: n={iso.sum()} corrected {100*(c != m)[iso].mean():.1f}%")

# Agreement of the numpy hot-branch model with the C++ hot replacements.
here = os.path.dirname(os.path.abspath(__file__))
model = subprocess.run([sys.executable, os.path.join(here, "measure_cosmetic_frame.py"), frame],
                       check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
res["numpy_model"] = json.loads(model)
for name, key in (("v061", "replaced_before"), ("v062", "replaced_after")):
    res["versions"][name]["numpy_model_replaced"] = res["numpy_model"][key]
    print(f"{name}: numpy hot model replaces {res['numpy_model'][key]}, C++ hot {res['versions'][name]['replaced_hot']}")
print(json.dumps(res))

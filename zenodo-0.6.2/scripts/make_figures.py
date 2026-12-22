"""Figures of the tile_compile v0.6.2 Zenodo bundle from the run artifacts and the JSON
results of the measurement scripts (matplotlib, astropy, numpy).

Usage: python make_figures.py OUTDIR RESULTS_DIR web=RUN bug=RUN off=RUN fixed=RUN rawdark=RUN
RUN is a run directory (outputs/, logs/run_events.jsonl).
"""
import json, sys
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits

out, resdir = sys.argv[1], sys.argv[2]
runs = dict(a.split("=", 1) for a in sys.argv[3:])
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})
C = {"web": "#4C72B0", "bug": "#C44E52", "off": "#8172B2", "fixed": "#55A868"}
LBL = {"web": "2026-12-19 (before the switch acted)", "bug": "correction on, v0.6.1 code",
       "off": "correction off", "fixed": "correction on, v0.6.2 code"}


def bin_mean(a, k):
    h, w = (a.shape[-2] // k) * k, (a.shape[-1] // k) * k
    a = a[..., :h, :w]
    return a.reshape(a.shape[:-2] + (h // k, k, w // k, k)).mean(axis=(-3, -1))


# 1 final image (HMS of the v0.6.2 run, correction on)
d = np.nan_to_num(fits.getdata(f"{runs['fixed']}/outputs/stacked_rgb_hms.fits").astype(np.float32))
img = np.clip(np.moveaxis(bin_mean(d, 2), 0, -1), 0, 1)
plt.figure(figsize=(7.2, 7.2 * img.shape[0] / img.shape[1]))
plt.imshow(img, origin="lower" if False else "upper"); plt.axis("off")
plt.savefig(f"{out}/fig_m31_final.png", bbox_inches="tight", pad_inches=0); plt.close()

# 2 pipeline phases and their wall time (v0.6.2 run)
ev = [json.loads(l) for l in open(f"{runs['fixed']}/logs/run_events.jsonl")]
ts = lambda e: datetime.fromisoformat(e["ts"].replace("Z", "+00:00"))
starts = [(e["phase_name"], ts(e)) for e in ev if e.get("type") == "phase_start"]
end = [ts(e) for e in ev if e.get("type") == "run_end"][-1]
names = [s[0] for s in starts]; dur = [((starts[i + 1][1] if i + 1 < len(starts) else end) - starts[i][1]).total_seconds() / 60 for i in range(len(starts))]
fig, ax = plt.subplots(figsize=(7.2, 3.6))
y = np.arange(len(names))[::-1]
ax.barh(y, dur, color="#4C72B0"); ax.set_yticks(y, names, fontsize=8.5); ax.set_xlabel("wall time [min]", fontsize=9)
for yy, dd in zip(y, dur):
    ax.text(dd + 0.1, yy, f"{dd:.1f}", va="center", fontsize=8)
ax.set_title(f"Phases of one M31 run (645 frames), total {sum(dur):.1f} min", fontsize=10)
plt.tight_layout(); plt.savefig(f"{out}/fig_phases_pipeline.png"); plt.close()
json.dump({"phases": [{"name": n, "minutes": round(t, 2)} for n, t in zip(names, dur)], "total_minutes": round(sum(dur), 2)},
          open(f"{resdir}/pipeline_phases.json", "w"), indent=1)

# 3 star width: crops of the same stars, linear PCC luminance, one stretch for all
sw = json.load(open(f"{resdir}/star_width.json"))
keys = [k for k in ("web", "bug", "off", "fixed") if k in sw["runs"]]
L = {k: sum(np.nan_to_num(fits.getdata(f"{runs[k]}/outputs/pcc_{c}.fit").astype(np.float32)) for c in "RGB") / 3 for k in keys}
cy, cx = sw.get("crop_center", [600, 3100]); r = 60
crops = {k: L[k][cy - r:cy + r, cx - r:cx + r] for k in keys}
ref = crops[keys[0]]; lo = np.percentile(ref, 20); hi = np.percentile(ref, 99.7)
fig = plt.figure(figsize=(7.2, 4.6))
for i, k in enumerate(keys):
    ax = fig.add_axes([0.01 + i * 0.247, 0.42, 0.235, 0.56])
    c = crops[k]; v = np.arcsinh(np.clip((c - lo) / (hi - lo), 0, None) * 8) / np.arcsinh(8)
    ax.imshow(np.clip(v, 0, 1), cmap="gray", interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
    hm = sw["runs"][k]["pcc"]["halfmax_median_px"]
    ax.set_title(f"{LBL[k]}\nhalf-max width {hm:.2f} px", fontsize=7, color=C[k])
ax = fig.add_axes([0.08, 0.08, 0.88, 0.27])
bins = np.linspace(1.5, 7, 45)
for k in keys:
    ax.hist(sw["runs"][k]["pcc"]["halfmax_all_px"], bins=bins, histtype="step", lw=1.4, color=C[k], label=LBL[k])
ax.set_xlabel(f"half-maximum width of the same {sw['stars']} stars [px]"); ax.set_ylabel("stars"); ax.legend(fontsize=6.5, frameon=False)
plt.savefig(f"{out}/fig_star_width.png"); plt.close()

# 4 cosmetic correction on one frame, the C++ functions of v0.6.1 and v0.6.2 (measure_cosmetic_frame_cpp.py)
cf = json.load(open(f"{resdir}/cosmetic_frame_cpp.json"))["versions"]
bins0, bins1 = cf["v061"]["bins"], cf["v062"]["bins"]
lab = [f"{b['snr_lo']}–{b['snr_hi'] or '∞'}\nn={b['n']}" for b in bins0]
x = np.arange(len(lab)); wdt = 0.38
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
for ax, key, tt in ((axs[0], "peak_replaced", "brightest pixel replaced [% of stars]"),
                    (axs[1], "flux_loss_median", "median flux loss in 7×7 px [%]"),
                    (axs[2], "flux_loss_p95", "95th percentile of flux loss [%]")):
    ax.bar(x - wdt / 2, [100 * b[key] for b in bins0], wdt, color=C["bug"], label="v0.6.1")
    ax.bar(x + wdt / 2, [100 * b[key] for b in bins1], wdt, color=C["fixed"], label="v0.6.2")
    ax.set_xticks(x, lab, fontsize=7); ax.set_title(tt, fontsize=8); ax.set_xlabel("peak SNR of the star [σ]", fontsize=7.5)
axs[0].legend(frameon=False, fontsize=7)
plt.tight_layout(); plt.savefig(f"{out}/fig_cosmetic_frame.png"); plt.close()

# 5 dark scaling: stretched final images, raw master dark against dark_scale, hard stretch
fig, axs = plt.subplots(2, 1, figsize=(7.2, 8.2))
for ax, k, tt in ((axs[0], "rawdark", "master dark subtracted as it is"), (axs[1], "bug", "calibration.dark_scale (factor 0.277)")):
    d = np.nan_to_num(fits.getdata(f"{runs[k]}/outputs/stacked_rgb_hms.fits").astype(np.float32))
    d = bin_mean(d, 4)
    v = np.empty_like(d)
    for ch in range(3):  # sky median at 0.35, one robust sigma of the 4x4 binned sky = 1/14
        med = np.median(d[ch][d[ch] > 0]); mad = 1.4826 * np.median(np.abs(d[ch][d[ch] > 0] - med))
        v[ch] = 0.35 + (d[ch] - med) / (14 * mad)
    ax.imshow(np.clip(np.moveaxis(v, 0, -1), 0, 1)); ax.set_axis_off(); ax.set_title(tt, fontsize=8)
plt.tight_layout(); plt.savefig(f"{out}/fig_dark_scale.png"); plt.close()
print("figures written")

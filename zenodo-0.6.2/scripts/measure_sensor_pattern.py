"""Sensor-pattern correction before and after the coarse stage of v0.6.2 (commit c64b8b54)
on M31 (tile_compile v0.6.2 Zenodo bundle).

Usage: python measure_sensor_pattern.py OUTDIR RESULTS_DIR BEFORE_RUN AFTER_RUN MOTTLE_JSON
  BEFORE_RUN  /media/tc_500/m31x_20261220_224629   (4504a60a, tree dirty)
  AFTER_RUN   /media/tc_500/m31x_coarse2_20261221_211404 (c64b8b54, tree dirty)
  MOTTLE_JSON the last line of
     measure_colour_mottle.py before=BEFORE_RUN/outputs/ after=AFTER_RUN/outputs/
Both runs read the same 645 frames with byte-identical config.yaml (checked here by sha256).
Reads artifacts/sensor_pattern.json and sensor_pattern_seg*.fits of each run: the share of
pixels whose stored correction is exactly 0 (nothing is subtracted there) and the object fraction per segment, and the
spread of the measured frame offsets (shift_spread_px, the jump check of the motion estimate).
Writes RESULTS_DIR/sensor_pattern.json and OUTDIR/fig_sensor_pattern.png (segment 1 pattern of
both runs, pixels with a stored correction of exactly 0 in red). The share counts these
zero values; it is not the evaluation of an object mask (object_fraction is the runner's own figure).
"""
import hashlib, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from astropy.io import fits

out, resdir, before, after, mottle = sys.argv[1:6]
runs = {"before": before, "after": after}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def git(run):
    sha_, dirty = None, None
    for line in open(f"{run}/logs/run_events.jsonl"):
        e = json.loads(line)
        sha_ = sha_ or e.get("git_sha"); dirty = e.get("git_dirty", dirty)
        if sha_ and dirty is not None:
            break
    return sha_, dirty


res = {"runs": {}, "config_identical": None}
pats = {}
for k, r in runs.items():
    j = json.load(open(f"{r}/artifacts/sensor_pattern.json"))
    g, dirty = git(r)
    segs = []
    for i, s in enumerate(j["segments"], 1):
        p = fits.getdata(f"{r}/artifacts/{s['pattern_file']}").astype(np.float32)
        if i == 1:
            pats[k] = p
        segs.append({"segment": i, "frames": s["frames"], "status": s["status"],
                     "zero_correction_fraction": float((p == 0).mean()), "object_fraction": s["object_fraction"],
                     "shift_spread_px": s["shift_spread_px"], "pattern_sigma": s["pattern_sigma"],
                     "coarse_sigma": s.get("coarse_sigma")})
    res["runs"][k] = {"run_id": r.rstrip("/").split("/")[-1], "git_sha": g, "git_dirty": dirty,
                      "config_sha256": sha(f"{r}/config.yaml"), "segments": segs}
    print(k, res["runs"][k]["run_id"], g[:8], "dirty" if dirty else "clean")
    for s in segs:
        print(f"  seg {s['segment']}: zero correction {100*s['zero_correction_fraction']:.2f}%  object {100*s['object_fraction']:.2f}%  "
              f"shift spread {s['shift_spread_px']:.1f} px")
res["config_identical"] = res["runs"]["before"]["config_sha256"] == res["runs"]["after"]["config_sha256"]
res["colour_mottle"] = json.loads(open(mottle).read().strip().splitlines()[-1])
for img, v in res["colour_mottle"]["images"].items():
    r = v["after"]["ratio"]
    print(img, " ".join(f"{k} {r[k]:.3f}" for k in r))
json.dump(res, open(f"{resdir}/sensor_pattern.json", "w"), indent=2)

plt.rcParams.update({"font.size": 9, "savefig.dpi": 200})
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for a, k, t in zip(ax, ("before", "after"), ("before: fine stage, object mask", "after: coarse stage, sky model (v0.6.2)")):
    p = pats[k][::4, ::4]
    rgb = plt.cm.gray(np.clip((p + 15) / 30, 0, 1))
    rgb[p == 0] = (0.85, 0.2, 0.2, 1)
    a.imshow(rgb, origin="lower")
    s = res["runs"][k]["segments"][0]
    a.set_title(f"{t}\nzero-valued {100*s['zero_correction_fraction']:.1f}\\%, offset spread {s['shift_spread_px']:.0f} px".replace("\\%", "%"), fontsize=8)
    a.set_xticks([]); a.set_yticks([])
fig.tight_layout()
fig.savefig(f"{out}/fig_sensor_pattern.png", bbox_inches="tight", pad_inches=0.05)
print("written", f"{resdir}/sensor_pattern.json", f"{out}/fig_sensor_pattern.png")

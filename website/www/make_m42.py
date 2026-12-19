#!/usr/bin/env python3
"""Pictures and numbers of the M42 run for the mockup: the BGE decision, the final image and its annotation.

    python3 -I website/mockup/make_m42.py <m42 run dir> [--out DIR]

Reads only. The BGE block grid is computed as in background_extraction.cpp (method "auto"): the G channel in
64 px blocks, the median of each block, a plane z = a x + b y + c through the blocks at or below the 70th
percentile, strength = (plane max - plane min over the corners) / sky median. The decision shown is the one the
run logged (artifacts/bge.json); the grid is recomputed from outputs/stacked_rgb.fits.
"""
import argparse, json
from pathlib import Path
import numpy as np
from astropy.io import fits
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--out", default=str(Path(__file__).parent / "img"))
args = ap.parse_args()
R, OUT = Path(args.run), Path(args.out)
OUT.mkdir(exist_ok=True)
media = {}

# BGE: the decision of the run.
bge = json.loads((R / "artifacts/bge.json").read_text())
ad = bge["auto_detect"]
media["bge"] = {"strength": round(ad["gradient_strength"], 4), "threshold": round(ad["gradient_threshold"], 3),
                "sky": round(ad["sky_median"], 2), "reason": bge["failure_reason"], "applied": bool(bge["success"])}

# BGE: the block grid as the code builds it.
G = fits.getdata(R / "outputs/stacked_rgb.fits")[1].astype(np.float32)
H, W = G.shape
GY, GX = max(2, H // 64), max(2, W // 64)
meds = np.full((GY, GX), np.nan, np.float32)
for by in range(GY):
    for bx in range(GX):
        v = G[by * H // GY:(by + 1) * H // GY, bx * W // GX:(bx + 1) * W // GX]
        v = v[np.isfinite(v) & (v > 0)]
        if v.size:
            v = np.sort(v, axis=None)
            meds[by, bx] = v[v.size // 2]
ok = np.isfinite(meds)
s = np.sort(meds[ok])
sky, p70 = s[s.size // 2], s[int(s.size * 0.7)]
yy, xx = np.mgrid[0:GY, 0:GX]
cx, cy = (xx * W // GX + (xx + 1) * W // GX) / 2 / W, (yy * H // GY + (yy + 1) * H // GY) / 2 / H
fit = ok & (meds <= p70)
a, b, c = np.linalg.lstsq(np.c_[cx[fit], cy[fit], np.ones(fit.sum())], meds[fit], rcond=None)[0]
zv = [c, a + c, b + c, a + b + c]
media["bge"]["recomputed"] = {"blocks": int(ok.sum()), "fit_blocks": int(fit.sum()), "sky": round(float(sky), 2),
                              "strength": round(float((max(zv) - min(zv)) / sky), 4), "grid": [GX, GY],
                              "corners": [round(float(z), 3) for z in zv]}

# Picture: block medians on one scale around the sky; blocks above p70 (the nebula) in the accent colour.
stops = np.array([[21, 43, 53], [92, 142, 160], [220, 232, 236]], float)
x = np.clip((meds - (sky - 1.0)) / 2.0, 0, 1) * 2
k = np.minimum(np.nan_to_num(x).astype(int), 1)
rgb = stops[k] * (1 - (np.nan_to_num(x) - k)[..., None]) + stops[k + 1] * (np.nan_to_num(x) - k)[..., None]
rgb[ok & ~fit] = [174, 216, 60]
rgb[~ok] = 0
Image.fromarray(rgb.astype(np.uint8)).resize((GX * 14, GY * 14), Image.NEAREST).save(OUT / "bge-blocks.png")
# The plane alone, exaggerated, to show its direction.
plane = a * cx + b * cy + c
pn = (plane - plane.min()) / max(plane.max() - plane.min(), 1e-9)
prgb = stops[0] * (1 - pn[..., None]) + stops[1] * pn[..., None]
Image.fromarray(prgb.astype(np.uint8)).resize((GX * 14, GY * 14), Image.BILINEAR).save(OUT / "bge-plane.png")

# BGE applied (a later resume with a lower threshold and the guards off): linear green channel before
# (stacked_rgb_solve) and after (stacked_rgb_bge_linear), and their difference, the subtracted model, all on one
# stretch around the sky so the background unevenness is visible.
after_p = R / "outputs/stacked_rgb_bge_linear.fits"
if after_p.exists() and bge.get("success"):
    g0 = fits.getdata(R / "outputs/stacked_rgb_solve.fits")[1].astype(np.float32)
    g1 = fits.getdata(after_p)[1].astype(np.float32)
    valid = np.isfinite(g0) & (g0 > 0)
    sky0 = float(np.median(g0[valid]))
    def mono(a, lo, hi, name):
        x = np.clip((a - lo) / (hi - lo), 0, 1)
        x[~valid] = 0
        im = Image.fromarray((x * 255).astype(np.uint8))
        im.resize((1200, round(1200 * a.shape[0] / a.shape[1])), Image.LANCZOS).save(OUT / name, quality=88)
    # A narrow window around the sky: -2.5 .. +5 data units, the same for both, shifted by the model median.
    d = g0 - g1
    dmed = float(np.median(d[valid]))
    mono(g0, sky0 - 2.5, sky0 + 5, "bge-lin-before.jpg")
    mono(g1, sky0 - dmed - 2.5, sky0 - dmed + 5, "bge-lin-after.jpg")
    # The model's shape: its deviation from its own median, -1.5 .. +1.5.
    mono(d - dmed, -1.5, 1.5, "bge-model.jpg")
    H, W = g0.shape
    probe = lambda r, c: round(float(np.median(d[r - 50:r + 50, c - 50:c + 50])), 2)
    media["bge_applied"] = {"threshold": round(ad["gradient_threshold"], 3),
                            "guards": bge["config"]["autobge"]["apply_guards"],
                            "sky": round(sky0, 2), "g_centre": probe(H // 2, W // 2),
                            "g_left": probe(H // 2, W // 6), "g_right": probe(H // 2, 5 * W // 6),
                            "shift": {c["channel"]: round(c["mean_shift"], 2) for c in bge["channels"]}}

# Final image and annotation, saved before any later edit of the run changes them.
hms = fits.getdata(R / "outputs/stacked_rgb_hms.fits").astype(np.float32)
img = (np.clip(np.moveaxis(hms, 0, -1), 0, 1) * 255).astype(np.uint8)
Image.fromarray(img).resize((1600, round(1600 * img.shape[0] / img.shape[1])), Image.LANCZOS).save(OUT / "m42-final.jpg", quality=88)
Image.open(R / "outputs/annotated_preview.jpg").convert("RGB").save(OUT / "m42-annotated.jpg", quality=86)

(OUT / "m42.json").write_text(json.dumps(media, separators=(",", ":")))
print(json.dumps(media))

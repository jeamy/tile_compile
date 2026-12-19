#!/usr/bin/env python3
"""Pictures and data of the website mockup, taken read-only from one finished run.

    python3 -I website/www/make_media.py <run dir> <lights dir> [--quality-run DIR] [--object M42] [--detail NGC1977] [--star X,Y] [--out DIR]

Needs numpy, astropy and Pillow. Writes JPEGs and one JSON file (media.json, and the
same as media.js) next to the mockup; nothing in the run directories or the lights
directory is changed. --quality-run names a finished run that still has
cache/source_quality_maps/ (the M31 run kept none), for the quality-map pictures.
"""
import argparse
import json
import os
import struct
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("lights")
ap.add_argument("--quality-run")
ap.add_argument("--object", default="M42", help="annotation object the overlay crop is centred on")
ap.add_argument("--detail", default="NGC1977", help="annotation object the drizzle-candidate crop is centred on")
ap.add_argument("--star", default="2530,1296", help="canvas x,y of a star for the registration ring and the drizzle animation")
ap.add_argument("--out", default=str(Path(__file__).parent / "img"))
args = ap.parse_args()
RUN = Path(args.run)
LIGHTS = Path(args.lights)
OUT = Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)

cfg_dark = None
for line in (RUN / "config.yaml").read_text().splitlines():
    if line.strip().startswith("dark_master:"):
        cfg_dark = line.split(":", 1)[1].strip()
dark = fits.getdata(cfg_dark).astype(np.float32) if cfg_dark else 0.0
plan = json.loads((RUN / "artifacts/registration_sampling.json").read_text())
frames = plan["frames"]
CW, CH = plan["canvas_width_native"], plan["canvas_height_native"]
light_files = sorted(LIGHTS.glob("*.fits"))


def load_raw(i):
    return fits.getdata(light_files[i]).astype(np.float32) - dark


def green_half(d):  # GBRG: the two greens of each 2x2 cell
    return 0.5 * (d[0::2, 0::2] + d[1::2, 1::2])


def bin2(a):
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w]
    return 0.25 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def warp_to_canvas(src, i, f):
    """src: plane at 1/f of the native scale. Returns the canvas at 1/f."""
    a00, a01, tx, a10, a11, ty = frames[i]["canvas_to_source"]
    img = Image.fromarray(np.ascontiguousarray(src), mode="F")
    out = img.transform((CW // f, CH // f), Image.AFFINE, (a00, a01, tx / f, a10, a11, ty / f),
                        resample=Image.BILINEAR, fillcolor=np.nan)
    return np.asarray(out)


def stretch(a, lo, hi, gamma=0.32):
    x = np.clip((a - lo) / (hi - lo), 0, 1)
    x = np.nan_to_num(x, nan=0.0)
    return (255 * x ** gamma).astype(np.uint8)


def save(a, name, q=88, size=None):
    im = Image.fromarray(a)
    if size:
        im.thumbnail(size, Image.LANCZOS)
    im.save(OUT / name, quality=q, optimize=True)


media = {"canvas": [CW, CH], "source": [plan["source_width"], plan["source_height"]], "bayer": plan["bayer_pattern"], "frames": len(frames)}
ann = json.loads((RUN / "artifacts/annotation.json").read_text())
obj = {o["name"]: (o["x"], o["y"]) for o in ann.get("objects", [])}
STAR = [round(float(v)) for v in args.star.split(",")]


def crop_at(x, y, w, h, W, H):
    x0 = int(min(max(0, round(x - w / 2)), W - w))
    y0 = int(min(max(0, round(y - h / 2)), H - h))
    return (slice(y0, y0 + h), slice(x0, x0 + w))

# 1. Registration: six frames across the night, unaligned and on the canvas (quarter scale).
picks = [int(i) for i in np.linspace(0, len(frames) - 1, 6).round()]
quarter = {i: bin2(green_half(load_raw(i))) for i in picks}
lo, hi = np.percentile(quarter[picks[0]], [5, 99.8])
reg = []
for k, i in enumerate(picks):
    save(stretch(quarter[i], lo, hi), f"reg-raw-{k}.jpg")
    save(stretch(warp_to_canvas(quarter[i], i, 4), lo, hi), f"reg-al-{k}.jpg")
    reg.append({"frame": i, "canvas_to_source": frames[i]["canvas_to_source"]})
ref = json.loads((RUN / "artifacts/global_registration.json").read_text())["ref_frame"]
# where the reference frame's sensor sits on the canvas: the raw pictures are drawn there
media["registration"] = {"frames": reg, "ref_frame": ref, "ref_offset": [round(frames[ref]["source_to_canvas"][2], 1), round(frames[ref]["source_to_canvas"][5], 1)], "star": STAR}

# 2. Overlay: the mean of 1, 4, 16 and 64 aligned frames, a crop at half scale (noise falls with sqrt(n)).
crop = crop_at(obj[args.object][0] / 2, obj[args.object][1] / 2, 480, 300, CW // 2, CH // 2)  # half-scale canvas around the object
order = np.linspace(0, len(frames) - 1, 64).round().astype(int)
acc = np.zeros((CH // 2, CW // 2), np.float64)
cnt = np.zeros_like(acc)
means = {}
for n, i in enumerate(order, 1):
    a = warp_to_canvas(green_half(load_raw(i)), i, 2)
    ok = np.isfinite(a)
    acc[ok] += a[ok]
    cnt[ok] += 1
    if n in (1, 4, 16, 64):
        means[n] = (acc / np.maximum(cnt, 1))[crop]
stack_lo, stack_hi = np.percentile(means[64], [20, 99.9])  # one stretch for all four, from the deepest
for n, m in means.items():
    save(stretch(m, stack_lo, stack_hi, 0.45), f"stack-{n}.jpg", q=90)

# 3. CFA patch around a star of the reference frame (raw values, for the channel-split animation).
r = load_raw(media["registration"]["ref_frame"])
g = green_half(r)[100:500, 100:500]  # a corner away from the galaxy: the brightest point is a star
gy, gx = np.unravel_index(np.argmax(g), g.shape)
cy, cx = 2 * (gy + 100), 2 * (gx + 100)
patch = r[cy - 6:cy + 6, cx - 8:cx + 8]
media["cfa_patch"] = {"origin": [int(cx - 8), int(cy - 6)], "values": np.round(patch, 1).tolist()}

# 4. Quality per frame.
gm = json.loads((RUN / "artifacts/global_metrics.json").read_text())
keys = ["fwhm", "star_count", "background", "noise", "global_weight", "roundness"]
media["quality"] = {k: [round(float(m.get(k, 0)), 4) for m in gm["metrics"]] for k in keys}
norm = json.loads((RUN / "artifacts/normalization.json").read_text())
media["normalization"] = {k: [round(float(x), 3) for x in v] for k, v in norm.items() if isinstance(v, list) and len(v) == len(frames) and isinstance(v[0], (int, float))}

# 5. Coverage and masks (whole canvas, small).
sup = fits.getdata(RUN / "outputs/effective_support.fits").astype(np.float32)
sup = np.nan_to_num(sup)
# the site's ramp (dark blue, teal, lime) from 150 to the maximum: the edges and the pattern inside both show
ramp = np.array([[21, 43, 53], [92, 142, 160], [174, 216, 60]], float)
x = np.clip((sup - 150) / (sup.max() - 150), 0, 1) * 2
k = np.minimum(x.astype(int), 1)
rgb = ramp[k] * (1 - (x - k)[..., None]) + ramp[k + 1] * (x - k)[..., None]
rgb[sup <= 0] = 0
save(rgb.astype(np.uint8), "support.jpg", size=(980, 980))
media["support_range"] = [150, float(sup.max())]
ovl = fits.getdata(RUN / "outputs/common_overlap_mask.fits").astype(np.float32)
save((255 * (ovl > 0)).astype(np.uint8), "overlap.jpg", size=(980, 980))
sp = fits.getdata(RUN / "artifacts/sensor_pattern_seg1.fits").astype(np.float32)
sp = sp[0] if sp.ndim == 3 else sp
c = np.percentile(sp, [1, 99])
save(stretch(sp, c[0], c[1], 1.0)[::2, ::2], "sensor-pattern.jpg", size=(980, 980))

# 6. Drizzle candidates: raw / uniform / multiband, green, the same crop and stretch.
dcrop = crop_at(*obj[args.detail], 480, 300, CW, CH)
planes = {name: np.nan_to_num(fits.getdata(RUN / f"outputs/forward_drizzle_{name}_G.fit").astype(np.float32))[dcrop]
          for name in ("raw", "uniform", "multiband")}
dlo, dhi = np.percentile(planes["uniform"], [20, 99.9])
for name, p in planes.items():
    save(stretch(p, dlo, dhi, 0.45), f"drizzle-{name}.jpg", q=90)


# 7. Colour: before and after PCC (same asinh stretch), the final HMS picture, the annotated preview.
def rgb_linear(path, ref_scale=None):
    d = np.nan_to_num(fits.getdata(path).astype(np.float32))
    d = np.stack([bin2(c) for c in d])
    if ref_scale is None:
        bg = np.median(d[1])
        ref_scale = (bg, np.percentile(d[1], 99.7) - bg)
    bg, sc = ref_scale
    x = np.clip((d - bg) / sc, 0, None)
    x = np.arcsinh(40 * x) / np.arcsinh(40)
    return (255 * np.clip(x, 0, 1)).astype(np.uint8).transpose(1, 2, 0), ref_scale


pre, sc = rgb_linear(RUN / "outputs/stacked_rgb_solve.fits")
post, _ = rgb_linear(RUN / "outputs/stacked_rgb_pcc.fits")  # its own stretch: PCC moves the levels
save(pre, "pcc-before.jpg", size=(1600, 1600))
save(post, "pcc-after.jpg", size=(1600, 1600))
hms = fits.getdata(RUN / "outputs/stacked_rgb_hms.fits").astype(np.float32)
hms = np.nan_to_num(hms)
save((255 * np.clip(hms, 0, 1)).astype(np.uint8).transpose(1, 2, 0), "final-hms.jpg", size=(1960, 1960), q=90)
Image.open(RUN / "outputs/annotated_preview.jpg").save(OUT / "annotated.jpg", quality=88)
# no local paths on the site
media["annotation"] = {k: ann[k] for k in ann if not isinstance(ann[k], (list, dict)) and k not in ("output", "object_catalog")}

# 8. Stretch: the PCC result shown linearly (white level = 1) against the HMS picture, with histograms.
lin = np.nan_to_num(fits.getdata(RUN / "outputs/stacked_rgb_pcc.fits").astype(np.float32))
white = float(np.percentile(lin.max(axis=0), 99.99))
lin = np.clip(lin / white, 0, 1)
save((255 * lin).astype(np.uint8).transpose(1, 2, 0), "hms-linear.jpg", size=(1960, 1960), q=90)
edges = np.linspace(0, 1, 65)
hist = lambda a: (lambda h: [round(float(x), 5) for x in h / h.max()])(np.histogram(a.mean(axis=0)[::4, ::4], bins=edges)[0].astype(float))
media["stretch_hist"] = {"linear": hist(lin), "hms": hist(np.clip(hms, 0, 1))}

# 9. Forward drizzle: 24 frames' maps (canvas to source; the page inverts them), for the drizzle animation around one star (canvas pixels).
media["drizzle"] = {"center": STAR, "frames": [frames[int(i)]["canvas_to_source"] for i in np.linspace(0, len(frames) - 1, 24).round()]}

# 10. Quality maps of one sharp and one soft frame of another run (stored per source CFA cell, uint16 / 65535).
if args.quality_run:
    qd = Path(args.quality_run) / "cache/source_quality_maps"
    have = {int(n[-10:-4]) for n in os.listdir(qd / "composite")}
    qf = [f for f in json.loads((qd / "source_quality_metrics-v1.json").read_text())["frames"] if f["source_index"] in have and f.get("fwhm")]
    qf.sort(key=lambda f: f["fwhm"])
    stops = np.array([[21, 43, 53], [92, 142, 160], [174, 216, 60]], float)
    media["quality_maps"] = {}
    for name, f in (("sharp", qf[0]), ("soft", qf[-1])):
        b = (qd / f"composite/source_quality_composite_{f['source_index']:06d}.bin").read_bytes()
        _, _, w, h, _, _ = struct.unpack("<4sIIIIQ", b[:28])  # magic, schema, width, height, divisor, index
        c = np.frombuffer(b[28:28 + 2 * w * h], "<u2").reshape(h, w) / 65535.0
        x = np.clip((c - 0.2) / 0.75, 0, 1) * 2  # one scale for both pictures
        k = np.minimum(x.astype(int), 1)
        rgb = stops[k] * (1 - (x - k)[..., None]) + stops[k + 1] * (x - k)[..., None]
        save(rgb.astype(np.uint8), f"qmap-{name}.jpg", size=(980, 980))
        media["quality_maps"][name] = {"frame": f["source_index"], "fwhm": round(f["fwhm"], 2), "stars": f["star_count"], "median": round(float(np.median(c)), 3)}
    media["quality_maps"]["frames"] = len(qf)


# 11. The HMS curve, recomputed from tile_compile_cpp/src/image/hypermetric_stretch.cpp (mode ready_to_use, frozen
# parameters) with the values of the run's last HYPERMETRIC_STRETCH event. The per-channel floors are not logged:
# they are measured again as the code does it (p20 of the reference after the asinh step, minus the logged margin).
def cfg_value(key, default):
    sec = False
    for line in (RUN / "config.yaml").read_text().splitlines():
        if line.startswith("hypermetric_stretch:"):
            sec = True
        elif sec and line and not line.startswith(" "):
            break
        elif sec and line.strip().startswith(key + ":"):
            return float(line.split(":", 1)[1].split("#")[0])
    return default


ev = [json.loads(l) for l in (RUN / "logs/run_events.jsonl").read_text().splitlines() if l.strip()]
he = [e for e in ev if e.get("type") == "phase_end" and e.get("phase_name") == "HYPERMETRIC_STRETCH"][-1]
assert he["profile"].startswith("Sony IMX415"), he["profile"]
W3 = np.array([0.2703, 0.5405, 0.1892], np.float32)  # profiles(): Sony IMX415 (DWARF II)
anc, logd, osc = he["anchor"], he["log_d"], he["output_scaling"]
pb, cpow = cfg_value("protect_b", 6.0), cfg_value("convergence_power", 4.0)
Dh = 10 ** logd
sf = lambda v: 0.5 * ((v - anc) + np.sqrt((v - anc) ** 2 + 0.00025 ** 2))
st = lambda x: (np.arcsinh(Dh * x + pb) - np.arcsinh(pb)) / (np.arcsinh(Dh + pb) - np.arcsinh(pb))
mtf = lambda x, m: np.clip(((m - 1) * x) / ((2 * m - 1) * x - m), 0, 1)
sclip = lambda v: np.clip(np.where(v > 0.98, 0.98 + 0.02 * (1 - (1 - np.clip((v - 0.98) / 0.02, 0, 1)) ** 2), v), 0, 1)


def hms_core(rgb):
    c = np.clip(np.nan_to_num(rgb / 65535.0), 0, 1)
    a = sf(c)
    L = (W3[:, None, None] * a).sum(0)
    Ls = np.clip(st(L), 0, 1)
    k = Ls ** cpow
    return np.clip(Ls * ((a / (L + 1e-9)) * (1 - k) + k) * 0.995 + 0.005, 0, 1)


cmask = fits.getdata(RUN / "outputs/canvas_mask.fits") > 0
refp = [RUN / f"outputs/pcc_predenoise_{c}.fit" for c in "RGB"]
refrgb = np.stack([fits.getdata(p).astype(np.float32) for p in refp]) if all(q.exists() for q in refp) and he.get("params_from_pre_denoise") == "used" else np.nan_to_num(fits.getdata(RUN / "outputs/stacked_rgb_pcc.fits").astype(np.float32))
cr = hms_core(refrgb)
idx = np.arange(0, cmask.size, max(1, cmask.size // 500000))
idx = idx[cmask.ravel()[idx]]
floors = np.array([np.percentile(cr[i].ravel()[idx], 20) for i in range(3)]) - osc["floor_margin"]
hsc, hm = osc["scale"], osc["mtf_midtone"]
expanded = np.clip((cr - floors[:, None, None]) * hsc + 0.001, 0, 1)
cur_bg = float(np.median((W3[:, None, None] * expanded).sum(0).ravel()[idx]))  # the background the MTF pins to target_bg
tbg = he["target_bg"]
m_check = cur_bg * (tbg - 1) / (cur_bg * (2 * tbg - 1) - tbg)
# the logged midtone fixes the background the code saw; shift the measured floors by the small difference
cb_logged = hm * tbg / (hm * (2 * tbg - 1) - (tbg - 1))
floor_shift = (cur_bg - cb_logged) / hsc
floors = floors + floor_shift
lin_in = np.nan_to_num(fits.getdata(RUN / "outputs/stacked_rgb_pcc.fits").astype(np.float32))
pred = sclip(mtf(np.clip((hms_core(lin_in) - floors[:, None, None]) * hsc + 0.001, 0, 1), hm))
dev = np.abs(pred - hms)[:, cmask]
fl = float((W3 * floors).sum())  # a neutral pixel: the luminance-weighted floor
xs = np.logspace(-5, 0, 241)
s1 = np.clip(st(sf(xs)), 0, 1) * 0.995 + 0.005
s2 = np.clip((s1 - fl) * hsc + 0.001, 0, 1)
s3 = mtf(s2, hm)
s4 = sclip(s3)
lum_in = (W3[:, None, None] * np.clip(lin_in / 65535.0, 0, 1)).sum(0).ravel()[idx]
sky_in = float(np.median(lum_in))
hb = np.logspace(-5, 0, 61)
hin = np.histogram(np.clip(lum_in, 1e-5, 1), bins=hb)[0].astype(float)
hout = np.histogram((W3[:, None, None] * hms).sum(0).ravel()[idx], bins=np.linspace(0, 1, 61))[0].astype(float)
r4 = lambda a: [round(float(v), 5) for v in a]
media["hms_curve"] = {
    "anchor": anc, "log_d": logd, "protect_b": pb, "weights": W3.tolist(), "floors": r4(floors), "floor_luma": round(fl, 5),
    "scale": hsc, "mtf_midtone": hm, "target_bg": round(tbg, 4), "current_bg": round(cb_logged, 6), "mtf_from_measured_floors": round(m_check, 5), "floor_shift": round(float(floor_shift), 6),
    "x": r4(xs), "stages": {"asinh": r4(s1), "expand": r4(s2), "mtf": r4(s3), "clip": r4(s4)},
    "sky_in": round(sky_in, 6), "hist_in": r4(hin / hin.max()), "hist_in_edges": [-5, 0], "hist_out": r4(hout / hout.max()),
    "check": {"median": float(np.median(dev)), "p99": float(np.percentile(dev, 99)), "max": float(dev.max())}}
# the same stretch with other target_bg values: only the MTF midtone changes (floors and scale do not depend on it)
small = np.stack([bin2(bin2(c)) for c in lin_in])
core_small = np.clip((hms_core(small) - floors[:, None, None]) * hsc + 0.001, 0, 1)
for t in (0.08, 0.12, 0.16, 0.24):
    mt = cb_logged * (t - 1) / (cb_logged * (2 * t - 1) - t)
    save((255 * sclip(mtf(core_small, mt))).astype(np.uint8).transpose(1, 2, 0), f"hms-tbg-{round(t * 100):02d}.jpg", q=86)
print("hms check", media["hms_curve"]["check"], "m logged", hm, "m from target", m_check)

(OUT / "media.json").write_text(json.dumps(media, separators=(",", ":")))
(OUT / "media.js").write_text("window.MEDIA=" + json.dumps(media, separators=(",", ":")) + ";\n")  # loads from file:// too
print("ok", sorted(p.name for p in OUT.iterdir()))

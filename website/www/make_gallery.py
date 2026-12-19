#!/usr/bin/env python3
"""Pictures and key figures of the further examples (M31, IC 434), read-only from finished runs.

    python3 -I website/www/make_gallery.py <name>=<run dir> [<name>=<run dir> ...] [--out DIR]

Writes <name>-final.jpg, <name>-annotated.jpg and gallery.json next to the page; no local paths are written.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--out", default=str(Path(__file__).parent / "img"))
args = ap.parse_args()
OUT = Path(args.out)
ts = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
gallery = {}
for item in args.runs:
    name, run = item.split("=", 1)
    run = Path(run)
    hms = np.nan_to_num(fits.getdata(run / "outputs/stacked_rgb_hms.fits").astype(np.float32))
    im = Image.fromarray((255 * np.clip(hms, 0, 1)).astype(np.uint8).transpose(1, 2, 0))
    im.thumbnail((1960, 1960), Image.LANCZOS)
    im.save(OUT / f"{name}-final.jpg", quality=88, optimize=True)
    ann_img = Image.open(run / "outputs/annotated_preview.jpg")
    ann_img.thumbnail((1960, 1960), Image.LANCZOS)
    ann_img.save(OUT / f"{name}-annotated.jpg", quality=86, optimize=True)
    ev = [json.loads(l) for l in (run / "logs/run_events.jsonl").read_text().splitlines() if l.strip()]
    start = next(e for e in ev if e.get("type") == "run_start")
    end = next(e for e in ev if e.get("type") == "run_end")
    scan = next(e for e in ev if e.get("type") == "phase_end" and e.get("phase_name") == "SCAN_INPUT")
    ann = json.loads((run / "artifacts/annotation.json").read_text())
    exposure = None
    for line in (run / "config.yaml").read_text().splitlines()[:3]:
        if "x " in line and " s " in line:
            exposure = line.strip("# ").strip()
    gallery[name] = {
        "frames": scan.get("frames_scanned"), "size": [hms.shape[2], hms.shape[1]],
        "run_seconds": round((ts(end["ts"]) - ts(start["ts"])).total_seconds()),
        "stars_verified": ann.get("stars_verified"), "fwhm_px": round(ann.get("fwhm_px", 0), 2),
        "scale_arcsec": round(ann.get("pixel_scale_arcsec", 0), 2), "ra": ann.get("center_ra"), "dec": ann.get("center_dec"),
        "objects": [o["name"] for o in ann.get("objects", [])][:8], "header": exposure}
(OUT / "gallery.json").write_text(json.dumps(gallery, indent=1))
print(json.dumps(gallery, indent=1))

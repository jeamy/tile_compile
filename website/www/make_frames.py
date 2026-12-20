"""The raw M42 frames to try, as one zip: from each thirtieth of the night (the lights in sorted order, which is
the run's frame order) the frame with the run's highest global weight. Usage:
    python3 -I website/www/make_frames.py <run dir> <lights dir> [--n 30] [--out website/www/media]
Writes media/m42-raw-<n>.zip (FITS unchanged, names without spaces, a README.txt) and media/m42-raw-<n>.json
(the chosen frames); reads only."""
import argparse, json, zipfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("lights")
ap.add_argument("--n", type=int, default=30); ap.add_argument("--out", default=str(Path(__file__).parent / "media"))
a = ap.parse_args()
RUN, OUT = Path(a.run), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
lights = sorted(Path(a.lights).glob("*.fits"))
w = [float(m.get("global_weight", 0)) for m in json.loads((RUN / "artifacts/global_metrics.json").read_text())["metrics"]]
assert len(w) == len(lights), (len(w), len(lights))
pick = []
for k in range(a.n):
    lo, hi = k * len(w) // a.n, (k + 1) * len(w) // a.n
    pick.append(max(range(lo, hi), key=lambda i: w[i]))
names = [lights[i].name.replace(" ", "") for i in pick]
readme = f"""M42 (Orion Nebula), {a.n} raw frames for tile_compile
DWARF II, Sony IMX415, 10 s, gain 60, Bayer GBRG, uncalibrated FITS as the telescope wrote them.
Night of 13 February 2026: from each {a.n}th of the {len(w)} frames the one with the highest weight of the run.
https://tile-compile.eibrain.org/
Frame (index in the run, weight):
""" + "".join(f"  {n}  #{i}  {w[i]:.3f}\n" for n, i in zip(names, pick))
z = OUT / f"m42-raw-{a.n}.zip"
with zipfile.ZipFile(z.with_suffix(".zip.part"), "w", zipfile.ZIP_DEFLATED, compresslevel=6) as f:
    f.writestr("m42-raw/README.txt", readme)
    for n, i in zip(names, pick):
        f.write(lights[i], f"m42-raw/{n}")
z.with_suffix(".zip.part").rename(z)
(OUT / f"m42-raw-{a.n}.json").write_text(json.dumps({"frames": names, "index": pick, "bytes": z.stat().st_size}))
print(z, z.stat().st_size)

"""Collect the results of the measurement scripts and the run artifacts into
m31_v062_run_summary.json and results/values_fixed_run.tex (tile_compile v0.6.2 Zenodo bundle).

Usage: python build_summary.py BUNDLE_DIR web=RUN bug=RUN off=RUN fixed=RUN rawdark=RUN nodark=RUN
                                 sp_before=RUN sp_after=RUN
Each run is listed with its configuration (sha256 of config.yaml and the switches that matter
here), the configuration differences to its comparison run, and its build (binary sha256,
build id, git sha, dirty flag and the digest of the dirty tree as written by the runner).
"""
import difflib, hashlib, json, os, sys

bundle = sys.argv[1]; runs = dict(a.split("=", 1) for a in sys.argv[2:]); res = f"{bundle}/results"
sw = json.load(open(f"{res}/star_width.json")); cf = json.load(open(f"{res}/cosmetic_frame.json"))
ph = json.load(open(f"{res}/pipeline_phases.json"))


def annotation(r):
    a = json.load(open(f"{r}/artifacts/annotation.json"))
    return {k: a[k] for k in ("fwhm_px", "gaia_stars") if k in a}


def calib(r):  # the calibration artifact is part of the SCAN_INPUT event in logs/run_events.jsonl
    import re
    for line in open(f"{r}/logs/run_events.jsonl"):
        m = re.search(r'"scale":(\{"light_samples"[^}]*\})', line)
        if m:
            return json.loads(m.group(1))
    return None


def cfg(r):
    import yaml
    c = yaml.safe_load(open(f"{r}/config.yaml"))
    return {"dark_scale": c["calibration"].get("dark_scale", False),
            "sensor_pattern_coarse": c["calibration"].get("sensor_pattern", {}).get("coarse"),
            "per_frame_cosmetic_correction": c["stacking"].get("per_frame_cosmetic_correction"),
            "luma_denoise": c.get("luma_denoise", {}).get("enabled"), "chroma_denoise": c.get("chroma_denoise", {}).get("enabled")}


def prov(r):
    p = f"{r}/artifacts/run_provenance.json"
    if not os.path.exists(p):
        return None
    b = json.load(open(p)).get("build", {})
    src = b.get("source", {})
    return {"version": b.get("project_version"), "git_sha": src.get("git_sha"), "git_describe": src.get("git_describe"),
            "git_dirty": src.get("git_dirty"), "dirty_tree_digest": src.get("dirty_tree_digest"),
            "source_tree_digest": src.get("source_tree_digest"), "build_id": b.get("build_id"),
            "binary_sha256": b.get("binary", {}).get("sha256")}


def cfg_sha(r):
    return hashlib.sha256(open(f"{r}/config.yaml", "rb").read()).hexdigest()


def cfg_diff(a, b):
    return [l for l in difflib.unified_diff(open(f"{a}/config.yaml").read().splitlines(), open(f"{b}/config.yaml").read().splitlines(), lineterm="", n=0)
            if l[:1] in "+-" and not l.startswith(("+++", "---"))]


summary = {"data": {"target": "M31", "instrument": "DWARF II", "frames": 645, "exposure_s": 10, "gain": 80,
                    "master_dark_frames": 10},
           "runs": {}, "star_width_same_stars": {"stars": sw["stars"]}, "cosmetic_single_frame": {k: v for k, v in cf.items() if k != "frame"},
           "pipeline_phases_fixed_run": ph}
for k, r in runs.items():
    summary["runs"][k] = {"run_id": os.path.basename(r.rstrip("/")), "config_sha256": cfg_sha(r), "config": cfg(r),
                          "annotation": annotation(r), "build": prov(r), "dark_scale_artifact": calib(r)}
# Which comparison isolates what: the config lines that differ (empty = identical file).
pairs = {"cosmetic_isolated_switch": ("off", "bug"), "cosmetic_isolated_code": ("bug", "fixed"),
         "cosmetic_historical_reference": ("web", "fixed"), "dark_scale": ("rawdark", "bug"), "no_dark": ("rawdark", "nodark"),
         "sensor_pattern_coarse": ("sp_before", "sp_after")}
summary["comparisons"] = {n: {"from": a, "to": b, "config_diff": cfg_diff(runs[a], runs[b])} for n, (a, b) in pairs.items()
                          if a in runs and b in runs}
summary["comparisons"]["cosmetic_isolated_code"]["note"] = "same config; v0.6.1 code (1db62084) against v0.6.2 code (7f2a7ee5 + the changes committed as e5012814)"
summary["comparisons"]["cosmetic_historical_reference"]["note"] = "2026-12-19 run: other build, no dark scaling, denoise on; a reference, not an isolated comparison"
summary["comparisons"]["sensor_pattern_coarse"]["note"] = "same config; code 4504a60a against c64b8b54 (coarse stage, sky model, jump check)"
summary["cosmetic_single_frame_cpp"] = {k: v for k, v in json.load(open(f"{res}/cosmetic_frame_cpp.json")).items() if k != "numpy_model"}
summary["sensor_pattern"] = json.load(open(f"{res}/sensor_pattern.json"))
summary["dark_scale_factor_uncertainty"] = json.loads(open(f"{res}/dark_scale.txt").read().strip().splitlines()[-1])
for k, v in sw["runs"].items():
    summary["star_width_same_stars"][k] = {st: {kk: vv for kk, vv in d.items() if kk != "halfmax_all_px"} for st, d in v.items()}
summary["colour_mottle"] = open(f"{res}/colour_mottle.txt").read()
json.dump(summary, open(f"{bundle}/m31_v062_run_summary.json", "w"), indent=1)

f = sw["runs"]["fixed"]["pcc"]; o = sw["runs"]["off"]["pcc"]; raw = sw["runs"]["fixed"]["forward_drizzle_raw"]
ann = summary["runs"]["fixed"]["annotation"]["fwhm_px"]
sent = (f"With the v0.6.2 code and the correction on, the median half-maximum width is {f['halfmax_median_px']:.2f}\\,px "
        f"({raw['halfmax_median_px']:.2f}\\,px in the unweighted drizzle) against {o['halfmax_median_px']:.2f}\\,px with the correction off, "
        f"and the annotated FWHM {ann:.2f}\\,px.")
open(f"{res}/values_fixed_run.tex", "w").write(
    f"\\newcommand{{\\fixhm}}{{{f['halfmax_median_px']:.2f}}}\n\\newcommand{{\\fixann}}{{{ann:.2f}}}\n"
    f"\\newcommand{{\\fixmin}}{{{ph['total_minutes']:.1f}}}\n\\newcommand{{\\fixedsentence}}{{{sent}}}\n")
print(sent)

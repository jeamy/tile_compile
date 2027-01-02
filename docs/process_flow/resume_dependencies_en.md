# Resume Dependencies

This document describes the implemented resume contract of the current
single-method runner (`tile_compile_runner resume-reconstruction`).
Legacy run layouts and legacy cache paths are outside that contract.

## Core rule

A resume is safe only when every input of the target phase exists as a
valid artifact or cache. `config.yaml` in the run directory is always
required, and `artifacts/run_provenance.json` must match the run.

The runner validates **fail-closed**: any missing artifact, hash
mismatch, or unsupported phase aborts with an error — it never falls back
to a silent partial run.

## Supported entry points

`resume-reconstruction --from-phase` accepts two groups of phases
(case-insensitive; `HMS` is an alias for `HYPERMETRIC_STRETCH`):

### Reconstruction resume

| Requested phase | Mechanism | Minimum dependencies | What runs |
|---|---|---|---|
| `NORMALIZATION` | Direct resume | `SCAN_INPUT` ended well in the log; `outputs/calibrated/` complete or, without calibration, the lights in their place and size | First removes all that is made from here on; then NORMALIZATION and all that follows. CHANNEL_SPLIT is no entry of its own |
| `REGISTRATION` | Direct resume | all of the above plus `normalization.json`, `global_metrics.json` and the normalized frames before the scale of the stars: `cache/normalized_frames/unscaled.json` with all frames | REGISTRATION and all that follows |
| `NORMALIZED_CACHE` | Direct resume | all of the above plus `registration_sampling.json` and `global_registration.json` | NORMALIZED_CACHE and all that follows |
| `SAMPLING_GEOMETRY` | Direct resume, also of a run that broke off in this phase, in `COMMON_OVERLAP` or later | config sections as for `GLOBAL_QUALITY`, `registration_sampling.json`, `global_registration.json`, `normalization.json` and a finished `cache/normalized_frames/` (its manifest is written last) with all frames in full size | First removes checkpoint, geometry files, `forward_drizzle_geometry/` and `cache/source_quality_maps/`, finished or not; then SAMPLING_GEOMETRY, COMMON_OVERLAP, SOURCE_QUALITY_MAPS and all that follows |
| `SOURCE_QUALITY_MAPS` | Direct resume | all of the above plus the checkpoint from the end of `COMMON_OVERLAP` with its geometry files | First removes `cache/source_quality_maps/`; then SOURCE_QUALITY_MAPS, GLOBAL_QUALITY and all that follows |
| `GLOBAL_QUALITY` | Direct resume | `config.yaml` byte-identical to the run-start config (sha256 in `run_provenance.json`), `registration_sampling.json`, `sampling_geometry.json`, `forward_common_overlap.json`, geometry files + `forward_drizzle_geometry/` cache (when local warps exist), `cache/source_quality_maps/`, `source_quality_plan.json`, `cache/normalized_frames/` | GLOBAL_QUALITY, FORWARD_DRIZZLE, MULTIBAND, STACKING marker, all enabled downstream phases |
| `FORWARD_DRIZZLE` | Direct resume | all of the above plus `forward_drizzle_checkpoint.json` (geometry hash + recorded artifact sizes must match) and a consistent `forward_drizzle_v2/` store | FORWARD_DRIZZLE (from checkpoint), MULTIBAND, all enabled downstream phases |

NORMALIZED_CACHE changes the frames in place. `unscaled.json` is written at the end of NORMALIZATION and removed before the
first change; after that, and for runs from before this file, NORMALIZATION is the next earlier entry. With a
`normalization.photometric_scale` that doesn't use the stars it stays.

A changed config may differ from the one the reused files were made with only in sections that are computed anew from the
entry on: `reconstruction` up to `SAMPLING_GEOMETRY`, `registration` and `dithering` up to `REGISTRATION`, `normalization`
and `stacking` at `NORMALIZATION`. What they were made with is in `artifacts/reconstruction_state.json` as soon as a resume
computes with another config than that of the run's start. Later entries let `data`, `calibration`, `registration` and other
sections before them pass, without effect.

A run that broke off and is resumed from one of these phases gives, with the same config, the same images as one without
the break. What each entry needs is in one place in the code,
`tile_compile_cpp/include/tile_compile/core/resume_entries.hpp`; runner and backend both read it, and
`GET /api/runs/<id>/resume-entries` tells it for a run (`docs/api/resume_entries_de.md`).

### Downstream resume

These entry points reuse only the persisted reconstruction outputs and
never touch the M1–M3 predecessors (sampling geometry, forward drizzle):

| Requested phase | Minimum dependencies | Mutable config sections | What runs |
|---|---|---|---|
| `ASTROMETRY` | `outputs/stacked_rgb.fits` or `stacked_rgb_solve.fits` | `astrometry`, `bge`, `pcc`, `chroma_denoise`, `luma_denoise`, `hypermetric_stretch`, `annotation`, `runtime_limits` | ASTROMETRY, BGE, PCC, HYPERMETRIC_STRETCH (as enabled) |
| `BGE` | as above | `bge`, `pcc`, `chroma_denoise`, `luma_denoise`, `hypermetric_stretch`, `annotation`, `runtime_limits` | BGE, PCC, HYPERMETRIC_STRETCH |
| `PCC` | as above; with `bge.method != "none"` also a consistent `stacked_rgb_bge_linear.fits` | `pcc`, `chroma_denoise`, `hypermetric_stretch`, `annotation`, `runtime_limits` | PCC, HYPERMETRIC_STRETCH |
| `HYPERMETRIC_STRETCH` | as above plus `outputs/stacked_rgb_pcc.fits` (the linear HMS input) | `hypermetric_stretch`, `annotation`, `runtime_limits` | HYPERMETRIC_STRETCH |

For a downstream resume the config is compared **per top-level section**
with the config the reused files were made with: that of the last
successful run or resume. After a BGE resume with a changed `bge` section,
that section is the reference for later PCC and HMS resumes, no longer the
run-start config. Only the sections listed above may differ. Any other
change is rejected with `FORWARD_STAGE_CONFIG_SCOPE_MISMATCH` — this lets
the HMS editor modify `hypermetric_stretch.*` without invalidating the
persisted PCC/reconstruction artifacts.

Every resume records the reference in `artifacts/downstream_state.json`:
`config_yaml` (the config text read when the resume began) and
`latest_resume_phase`, the latest phase that reuses only matching files. It
is lowered to the entry phase before the first write and raised again only on
success. After an aborted BGE resume only `BGE` or earlier can be resumed;
when PCC wrote no new `stacked_rgb_pcc.fits` (off, skipped, failed) it stays
at `PCC`. A later entry is refused with
`FORWARD_STAGE_DOWNSTREAM_STATE_INCOMPLETE`, and the message names the
possible phase. With an unreadable file only `ASTROMETRY` works. For runs
without the file the runner derives the state from `logs/run_events.jsonl`
and the revisions in `artifacts/config_revisions/`, else the run-start config
applies. `stacking.static_defect_map`,
`stacking.per_frame_cosmetic_correction`, `calibration.sensor_pattern` and
`calibration.dark_scale` are always compared with the run start.

`MULTIBAND` is not a resume entry point; it always re-runs together with
FORWARD_DRIZZLE. Every other phase name is rejected with
`FORWARD_STAGE_UNSUPPORTED_RESUME_PHASE` — there is no in-place full
rerun disguised as a resume anymore.

## Cache dependencies

| Cache | Produced by | Required by resume |
|---|---|---|
| `cache/normalized_frames` | NORMALIZATION (+ NORMALIZED_CACHE seal) | reconstruction entry points (source-LRU feeds the gather) |
| `cache/source_quality_maps` | SOURCE_QUALITY_MAPS | reconstruction entry points (sample weights) |
| `artifacts/forward_drizzle_geometry` | SAMPLING_GEOMETRY | reconstruction entry points when local warp models exist; skipped entirely for affine-only runs |

`reconstruction.delete_source_cache_after_run: true` deletes
`cache/source_quality_maps` (and the normalized-frame cache) at run end —
a **reconstruction resume** is then impossible; downstream resume from
the persisted outputs keeps working.
The v2 band store is always retained (resume predecessor).

## Environment overrides honored on resume

- `TC_FORWARD_DRIZZLE_MEMORY_BUDGET_MB` — overrides
  `reconstruction.drizzle.memory_budget_mb` without invalidating the
  checkpoint (the committed store is budget-invariant and bit-exact on the
  CPU path).

## Unsafe assumptions

- Requesting an unsupported phase does **not** degrade into a full rerun;
  it fails.
- A phase event does not replace a required artifact — the checkpoint
  verifies artifact byte sizes and the coverage-geometry hash.
- `STACKING` and `MULTIBAND` are not resume entry points. `ASTROMETRY`,
  `BGE`, `PCC`, `HYPERMETRIC_STRETCH` are downstream entry points: they
  need the persisted reconstruction outputs and allow changes only in the
  downstream config sections.
- A `config.yaml` that differs from the run-start config outside the
  allowed scope (or whose sha256 no longer matches `run_provenance.json`
  for a reconstruction resume) aborts the resume.

## Sources

- `tile_compile_cpp/apps/runner_forward_drizzle.cpp`
  (`run_forward_drizzle_stages`, resume validation)
- `tile_compile_cpp/apps/runner_pipeline.cpp`
- `web_backend_cpp/include/services/run_inspector.hpp`
  (`RESUME_FROM_PHASES`)

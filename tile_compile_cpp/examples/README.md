# tile_compile_cpp example profiles

The example files in this folder document configuration for the only
reconstruction method: **CFA Forward Drizzle + Multiband**.

## Files

- `reconstruction_tuning.example.yaml`
  Canonical full OSC reference configuration, kept in sync with the production
  `tile_compile.yaml` tuning: `drizzle.pixfrac: 0.6`,
  `chroma_denoise` configured for the single `post_pcc` stage with
  `star_protection.threshold_sigma: 4` / `dilate_px: 8`
  (the dilate radius must cover the full PSF including wings — a too-small
  radius lets the chroma wavelet erode star wings into green halos — while
  the sigma threshold must stay sparse: at `threshold_sigma: 2` the dilated
  mask covers ~94% of a dense field and the denoiser degenerates to a no-op),
  `chroma_denoise.large_scale_bias.enabled: false` (default off — see
  tuning note 4 below before turning it on),
  `luma_denoise.enabled: false` (default off — new luminance denoise stage,
  runs once on the post-stack linear RGB before BGE/PCC/HMS; the pipeline
  had no luma denoise of its own before this; when enabled,
  `luma_denoise.wavelet.local_noise: false` (default; `true` thresholds each
  region at its own sky noise, but cost nebula SNR on the finished IC434
  image, 11.6 -> 9.9),
  `luma_denoise.wavelet.noise_source: effective_support` (default since
  2026-12-17; raises the thresholds where the coverage map of the stack is
  thin and leaves the core bit for bit as with `global`, which keeps one
  image-wide threshold; without a coverage map the result is the `global`
  one; at the thinnest edges
  (coverage below 0.2) of the 2026-12-16 stacks the sky noise fell to
  0.34-0.57 instead of 0.69-0.90 of the input on IC434 and to 0.59-0.81
  instead of 0.78-0.93 on M42; `local_contrast.local_noise_shrink` and
  `local_contrast.protect_highlights` act only with local contrast, which
  these profiles leave off), and
  `luma_denoise.star_protection.local_background_px: 0` keeps the image-wide
  star cut -- set 12 for bright nebula or galaxy cores so they are not
  protected like stars),
  `normalization.photometric_scale: ensemble_star_flux` (default since
  2026-12-17; measures the photometric scale of every frame and channel from
  a fixed star set after registration, so sessions with different exposure,
  optics or transparency stack at one signal level; on M16 with VIS and
  Astro frames mixed the sky noise fell from 0.52 to 0.31;
  `exposure_ratio` keeps t_f/t_ref),
  `global_metrics.noise_variance_weighting: capped` (default since
  2026-12-17; multiplies the global quality weight by the inverse noise
  variance on the scaled frames, so frames through cloud, which the
  photometric scale brings up together with their noise, lose weight
  instead of reaching the upper clamp; `full` also raises quieter frames
  and was worse on M16, `off` keeps the plain index),
  `pcc.highlight_protection: auto` with `pcc.highlight_knee: 0.85` and
  `pcc.highlight_color: ring` (default since 2026-12-18; finds the sensor's
  white level as a plateau in the PCC input and gives clipped cores the
  colour of their unclipped surroundings at the same luminance instead of
  letting the PCC gains turn them magenta; `neutral` makes them grey;
  without a plateau, and away from clipped areas, the image stays
  bit-identical; `off` disables it),
  `pcc.saturation_rule: percentile` (default; which stars the PCC fit leaves
  out as saturated; `white_level` with `pcc.saturation_white_fraction: 0.70`
  takes 70 % of the sensor's white level instead of an image percentile,
  which keeps bright stars in star-poor fields, and falls back to
  `percentile` where the run does not prove the white level),
  `annotation.enabled: true` (default since 2026-12-18; writes
  `outputs/annotated_preview.jpg` after HMS: deep-sky objects, the
  brightest and the faintest verified stars and a panel with field,
  scale, noise, FWHM, position check and the faintest verified star; needs a WCS,
  never fails the run; object and star names come from Siril's installed
  catalogue),
  `reconstruction.drizzle.output_scale: 1` (the only value: the forward
  drizzle v2 delivery stores on the native grid, validation refuses 2),
  `runtime_limits.memory_budget: 16384`.
  Use this file to diff your own configuration against current production
  values.

  **Shipped defaults:** `tile_compile.yaml` and this file now enable
  `reconstruction.drizzle.full_frame_estimator: true` with
  `reconstruction.clipping.clip_sigma_low/high: 5/5` (4/4 until 2026-12-14;
  code and schema default stay `false` and `3.0`, so configs that omit the
  keys keep the legacy behaviour). Measured on M42, IC434 and M31, 4/4 gave
  9-13 % more pixel noise in the linear stack and cut 1.5-2.5 % of the star
  flux (up to 7.6 % on single stars); with 5/5 no satellite trail came
  through on M31. The mode needs `reconstruction.multiband.enabled`, costs about
  +65 to +70 % FORWARD_DRIZZLE time and is ~25x slower on the host kernel, so
  keep it for CUDA runs; the runner warns when no CUDA device is used.

- `mono.example.yaml`
  Full reference for MONO datasets: `data.color_mode: MONO`,
  `chroma_denoise.enabled: false`, `pcc.enabled: false`.
  Shows only the overrides that differ from schema defaults.

- `m42_dwarf2_full_frame.example.yaml`, `m31_dwarf2_full_frame.example.yaml`
  Complete DWARF II (OSC) profiles of the two reference datasets (M42, 610 x
  10 s, gain 60; M31, 645 lights, gain 80) with the pilot + full-frame
  estimator enabled: `reconstruction.drizzle.full_frame_estimator: true` and
  the wide, symmetric clip bounds it needs (`reconstruction.clipping.
  clip_sigma_low` / `clip_sigma_high` both `5`). All frames, not only the
  hash-selected reservoir (about 64 per pixel), determine the pixel value.
  Against a matched control with the same config and
  `full_frame_estimator: false`: M42 sky sigma 1.47 to 0.57, faint-nebula
  contrast in the HMS product 5.9/6.4 to 12.6/14.0; M31 sky sigma 2.26 to
  0.95, faint outer-arm contrast 4.2/4.0 to 8.4/8.0. The mode costs about
  +65 to +70 % FORWARD_DRIZZLE time (Q maps for all frames); it is off in
  the code/schema defaults but enabled (with clip 5/5) in the shipped
  `tile_compile.yaml`. Adapt the placeholder
  paths (`/path/to/...` for the dark master and the astap/siril data) before
  running. Background and measurements:
  `docs/dynamic_boost_implementierungsplan_2026-09-19_de.md`.
  Since 2026-12-13 the M42 profiles use the settings of the reference run
  `M42_20260928_230036`: `pixfrac: 1`, clip `5/5`,
  `hypermetric_stretch.target_bg: 0.12`, and `luma_denoise` on. Without luma
  denoise these reproduced that run bit for bit up to commit 9383278f; since
  the registration fix of 2026-12-15 (anchor warps composed in the right
  order) 103 of the 610 frames lie more than 1 px from that run's
  registration, all with a higher correlation (frames 110-118: 0.63-0.78 ->
  0.97), and the figures below were measured before the fix. The earlier
  `pixfrac: 0.8` with clip `4/4` had 23 % more pixel noise in the linear stack at the same
  FWHM, and `target_bg: 0.14` a brighter, noisier sky. With luma denoise the
  sky noise of the HMS product drops by 43 % against the reference and the
  nebula SNR rises from 19 to 34; star width, colour and the core stay as
  they were.
  Since 2026-12-14 the M31 profiles use the settings of the run
  `M31_F2_20261123_182507` (`pixfrac: 1`, clip `5/5`, luma and chroma
  denoise on, chroma after PCC, colour-cast correction off) with
  `target_bg: 0.12`; the code up to commit 9383278f reproduced that run bit
  for bit, since the registration fix of 2026-12-15 the frames differ by at
  most 0.24 px (correlation +-0.0007). With
  the same post-processing, `pixfrac: 0.8` + clip `4/4` gave sky noise
  +26 % and outer-arm SNR 20.9 -> 15.1. The earlier M31 post-processing
  (chroma denoise on the linear image with extended-source protection and
  large-scale bias, colour-cast correction, PCC chroma 0.7) lowered the sky
  noise further but flattened the dust lanes by 18 %.

- `m42_dwarf2_full_frame.demo.yaml`, `m31_dwarf2_full_frame.demo.yaml`
  Ready-to-run copies of the two profiles above with the dark master and
  astap/siril paths of the development machine filled in; otherwise
  identical. They started as the configs of the 2026-09-27 CUDA validation
  runs (backend `cuda_v2`, chroma and luma denoise off); both have
  followed their profile's changes of 2026-12-13/14. The paths exist only
  on that machine; elsewhere start from the `.example.yaml` files.

- `ic434_dwarf2_full_frame.example.yaml`, `ic434_dwarf2_full_frame.demo.yaml`
  Third reference dataset (IC 434 / Horsehead-Flame region, Alnitak; 359 x 15 s,
  gain 80): the shipped `tile_compile.yaml` default (clip 5/5) plus the
  calibration this dataset needs (dark master) and, since 2026-12-14,
  `luma_denoise` and `chroma_denoise` on -- the settings of the run
  `ic434a_20261123_203422`, which the code up to commit 9383278f reproduced
  bit for bit; since the registration fix of 2026-12-15, 32 of the 359 frames
  lie more than 1 px from that run's registration, all with a higher
  correlation (frames 11-17: 0.61 -> 0.88), and the figures below were
  measured before the fix.
  Against the earlier default (clip 4/4, no denoise) the finished image has
  sky noise 0.0083 -> 0.0015 and nebula SNR 2.0 -> 11.6, star FWHM and colour
  unchanged. The `.demo.yaml` has the
  machine-specific paths of the development box filled in; elsewhere start
  from the `.example.yaml` and adapt its placeholder paths.

- `m42_dwarf2_full_frame_luma.example.yaml`, `m31_dwarf2_full_frame_luma.example.yaml`
  The two profiles above with the recommended `luma_denoise` stage enabled:
  wavelet + `extended_source_protection`, bilateral off (the M42 and M31
  profiles have luma denoise on since 2026-12-13/14 as well, without
  `extended_source_protection`). Each `luma_denoise`
  block is commented parameter by parameter. Against the same profile without
  luma denoise: sky sigma x0.44 on both targets; faint-structure contrast in
  the HMS product 12.6/14.0 -> 16.7/18.8 (M42, above the DWARF reference
  15.2/16.8) and 8.4/8.0 -> 11.8/11.2 (M31); star flux and size unchanged; no
  new sky structure. The bilateral filter and stronger wavelet settings were
  not better (details in the plan). The stage is applied to the working image
  only; `outputs/stacked_rgb.fits` stays the plain reconstruction.

- Denoise and the stretched result (2026-11-23): every profile sets
  `chroma_denoise.preserve_luminance: hms_profile`,
  `chroma_denoise.excess_from_pre_denoise: true` and
  `hypermetric_stretch.params_from_pre_denoise: true`, the defaults since
  2026-11-23. HMS then takes its parameters from the state without denoise,
  so `luma_denoise`/`chroma_denoise` lower the noise without changing the sky
  level, the midtone or the star size of `stacked_rgb_hms.fits` (measured on
  M42, M31 and IC434: star FWHM +-0 %; before, luma + chroma made stars up to
  9.5 % wider). Without a denoise pass the keys change nothing.

- Colour-cast correction (`hypermetric_stretch.color_cast_correction`):
  optional adaptive average-neutral (SCNR-style) correction of a green cast,
  applied to the stretched RGB after HMS. The strength is chosen automatically
  per brightness class (`brightness_bins`, default 8) from the object pixels,
  so a cast that is stronger in a bright core than in faint arms is corrected
  in both; a class without a measured cast is left unchanged (protects
  genuinely green/teal objects). It corrects the excess ABOVE the sky and does
  not change the sky level unless `neutralize_sky: true` is set, which also shifts G so the sky itself is neutral (a tinted sky otherwise stays tinted). Enabled in the M31
  profiles (green excess above the sky: arms 1.73 -> 1.19, core 1.30 -> 1.02),
  disabled in the M42 profiles (measured 0.78, unchanged either way); off in
  `tile_compile.yaml`.

- `forward_drizzle_streaming.example.yaml`
  Minimal fragment documenting the bounded drizzle streaming/memory options
  (`chunk_rows`, `chunk_halo_rows`, `memory_budget_mb`, diagnostic store).
  Merge into a complete configuration; it is not standalone.

## Removed legacy profiles

The old per-scenario profiles (m104, ic434, M42, M45, m66, bright_star,
canon_*, small_n, medium_n, large_n, mono_small_n_*,
smart_telescope_*, very_bright_star_anti_seam,
ic434_background_gradient, m31_background_gradient_balanced) were removed.
They targeted the retired scenario system (`scenario_profile`, `run_dir`,
`log_level`, `input` top-level keys) that the current schema rejects, and
carried AQMH-era tuning values. Their content survives in git history if a
specific tuning needs to be consulted.

`hypermetric_stretch.large_scale_contrast` was removed on 2026-12-13: on M42
it burnt the core into the clip, on IC 434 it put a glow around Alnitak. A
config that still has the block loads; the block is dropped with a
`[CONFIG-MIGRATION] WARN`.

## Generic tuning notes

The snippets below are configuration fragments, not standalone files.

### 1) Equatorial (Canon/DSLR, guided)

Use stricter rejection to prevent false matches:

```yaml
registration:
  transform_model: similarity
  star_topk: 120
  star_inlier_tol_px: 2.5
  reject_cc_min_abs: 0.30
  reject_shift_px_min: 40.0
  reject_shift_median_multiplier: 3.0
reconstruction:
  clipping:
    clip_sigma_low: 2.0
    clip_sigma_high: 2.0
```

- **Why:** EQ sequences usually have small drift/rotation; stricter gates
  reduce misregistration risk.

### 2) Alt/Az (smart telescope, rotation-heavy)

Use tolerant rejection because large shift/rotation is physically expected:

```yaml
registration:
  transform_model: affine
  star_topk: 150
  star_inlier_tol_px: 4.0
  reject_cc_min_abs: 0.25
  reject_shift_px_min: 100.0
  reject_shift_median_multiplier: 5.0
reconstruction:
  clipping:
    clip_sigma_low: 1.8
    clip_sigma_high: 1.8
```

- **Why:** Alt/Az near pole can show wide shift distributions; too strict
  settings reject too many usable frames.
- For no-dark OSC sessions with fixed hot pixels, prefer enabling
  `stacking.per_frame_cosmetic_correction` (pre-stack) instead of trying to
  force this via more aggressive sigma clipping.

### 3) Small-N MONO anti-grid

Prefer seam stability over aggressive enhancement:

```yaml
reconstruction:
  clipping:
    clip_sigma_low: 2.5
    clip_sigma_high: 2.5
  drizzle:
    min_clip_contributors: 3
global_metrics:
  adaptive_weights: false
```

- **Why:** with low N, a higher survivor fraction and lower contributor
  requirements avoid empty pixels while still rejecting outliers.

### 4) Diffuse emission nebula vs. compact object (`chroma_denoise.large_scale_bias`)

`large_scale_bias` fits a smooth "background" color surface from every pixel
*outside* `extended_source_protection` (plus star/structure protection) and
subtracts it. It is safe only when that mask covers the target's full visual
extent — otherwise real object color outside the mask gets read as bias and
removed.

```yaml
# Compact object (e.g. a galaxy like M31): a genuinely flat sky remains
# outside the object, so extended_source_protection can cover it fully.
chroma_denoise:
  extended_source_protection:
    enabled: true
    luma_sigma: 2.5
    dilate_px: 15
  large_scale_bias:
    enabled: true
    block_size: 32
    blur_sigma: 24.0
    strength: 1.0
```

```yaml
# Large diffuse emission nebula (M42-class): the nebula fills most of the
# frame and fades gradually into the sky — no luma threshold isolates
# "just the nebula" from background. Keep large_scale_bias off.
chroma_denoise:
  extended_source_protection:
    enabled: true
    luma_sigma: 2.5
    dilate_px: 15
  large_scale_bias:
    enabled: false
```

- **Why:** on a real M42 run, `luma_sigma: 2.5` (the schema default) covered
  only `extended_source_protected_fraction ≈ 0.01` (`artifacts/chroma_denoise.json`)
  — just the bright Trapezium core. The remaining ~99% of the frame, mostly
  real colored nebulosity, was treated as background and subtracted, leaving
  a blue ring at the mask boundary and yellow/green blotches across the
  nebula (`large_scale_bias_removed_rms_c1/c2` was clearly > 0 in the
  artifact). A `luma_sigma` scan on the same frame found no safe middle
  ground either: `1.0` → ~7% coverage, `0.75` → already ~49% — there is no
  threshold between "misses the nebula" and "protects half the frame".
- **Diagnose it:** compare `extended_source_protected_fraction` in
  `artifacts/chroma_denoise.json` against the target's true visual extent
  (not just against `extended_source_sky_sigma`). A large gap plus a
  nonzero `large_scale_bias_removed_rms_c1`/`_c2` is this failure mode.
- Both C++ struct default and schema default for `large_scale_bias.enabled`
  are `false` (opt-in); only turn it on for compact targets where the
  mask coverage is verified.

### Forward-drizzle streaming (diagnostics)

`memory_budget_mb: 0` inherits the runner budget; `chunk_rows: 0` chooses at
most 256 target rows within it. Large materialized outputs fail before
allocation. Coverage retains two
byte masks and spools exact weighted-`n_eff` quantiles to temporary disk.

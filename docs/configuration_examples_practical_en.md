# Practical Configuration Examples for tile_compile

**[🇩🇪 Deutsche Version](configuration_examples_practical_de.md)**

This guide complements the configuration reference with practical examples, edge cases, and use cases based on methodology v3.3.

## Update Status (single-method cutover)

- The pipeline is fixed to **CFA Forward Drizzle + Multiband** (`tile_compile_runner reconstruct`); there is no method selector anymore.
- `method`, `pipeline.mode`, `aqmh.*`, `tile.*`, `tile_denoise.*`, `local_metrics.*`, `synthetic.*`, `validation.*`, `assumptions.*` and the classic `stacking.*` fields were removed; the old-to-new key mapping is in configuration reference §1.
- The former `aqmh.reconstruction.*` tuning values live on under `reconstruction.drizzle.*` / `reconstruction.clipping.*`; the prewarp/debayer keys under `registration.*` were removed on 2026-11-23.
- `aqmh.pyramid.*` is now `reconstruction.quality.pyramid.*`.
- `stacking.common_overlap_required_fraction` is now `reconstruction.common_overlap_required_fraction`.

**Base snippet (single method):**

```yaml
registration:
  engine: triangle_star_matching
  enable_star_pair_fallback: true
  debayer_first: true

reconstruction:
  common_overlap_required_fraction: 1.0
  diagnostics:
    level: full
  drizzle:
    robust_passes: 4
  clipping:
    clip_sigma_low: 2.0
    clip_sigma_high: 4.0
```

---

## Reconstruction (CFA Forward Drizzle + Multiband)

Reconstruction is the only method and always active. The most relevant
tunables are the robust contribution control (`clipping.*`), the
streaming/memory controls (`drizzle.*`) and the local quality maps
(`quality.pyramid.*`).

**Production profile (recommended, aligned with `tile_compile.yaml`):**

```yaml
registration:
  affine_refinement_enabled: true       # applied only when all residual/NCC/overlap gates pass
  smooth_local_refinement_enabled: true # extra held-out/Jacobian guard; atomic warp fallback otherwise
  debayer_first: true                   # OSC: demosaic before prewarp, reconstruct RGB directly

reconstruction:
  delete_source_cache_after_run: true   # delete cache after a successful run (disk space)
  diagnostics:
    level: full
  drizzle:
    robust_passes: 4                    # robust reprojection passes
  clipping:
    clip_sigma_low: 2.0                 # lower MAD threshold (more aggressive)
    clip_sigma_high: 4.0                # upper MAD threshold (more tolerant)
  quality:
    pyramid:
      scales: 4
      base_window_px: 4
      sharpness_weight: 0.6   # sharpness weight in the quality index
      snr_weight: 0.4         # SNR weight in the quality index
      score_scale: 1.8        # selectivity of the local quality maps
      artifact_sigma: 3.0     # MAD multiplier for artifact detection
      max_artifact_fraction: 0.25  # max. artifact fraction per window
```

**More tolerant of artifacts (satellites, clouds):**

```yaml
reconstruction:
  quality:
    pyramid:
      artifact_sigma: 5.0
      max_artifact_fraction: 0.35
  clipping:
    clip_sigma_low: 1.5
```

**Memory-saving (large sessions, low RAM):**

```yaml
reconstruction:
  drizzle:
    memory_budget_mb: 1024   # explicit budget; 0 inherits runtime_limits.memory_budget
    chunk_rows: 0            # 0 = budgeted stripes (<=256 rows)

runtime_limits:
  parallel_workers: 2
  memory_budget: 1024
```

**Field-filling objects (e.g. large galaxies):**

The `background_rms` gate measures noise in regions that contain real faint
structure for field-filling objects. The weighted stack may then show more
"RMS" while actually preserving more signal - and the gate rejects it in
favor of the unweighted control (detail loss). Diagnosis: check the report /
`forward_drizzle.json` whether `selected_candidate` fell back to
`drizzle_uniform` although `background_rms` only barely exceeded the
threshold.

```yaml
reconstruction:
  multiband_validation:
    background_rms_ratio_max: 1.15   # more tolerant when "background" holds structure
```

Loosen the remaining `multiband_validation.*` gates (FWHM, elongation,
seam) only with evidence from the validation artifacts.

---

## Background Gradient Extraction (BGE) - NEW in v3.3

**When to enable:**
- Visible background gradients (light pollution, moonlight)
- PCC shows color shifts across the field
- Urban/suburban imaging sites

**Recommended configuration:**

```yaml
bge:
  method: classic
  autotune:
    enabled: false
    strategy: conservative
    max_evals: 24
    holdout_fraction: 0.25
    alpha_flatness: 0.25
    beta_roughness: 0.10
  tile_weight_lambda_structure: 1.0  # Current default: moderate down-weighting for structure-rich tiles
  sample_quantile: 0.20  # Conservative, resistant to faint objects
  min_valid_sample_fraction_for_apply: 0.30  # Per-channel apply guard (fraction)
  min_valid_samples_for_apply: 96  # Per-channel apply guard (absolute count)
  fit:
    method: rbf  # Flexible, recommended baseline
    robust_loss: huber  # huber | tukey
    huber_delta: 1.5
    rbf_phi: multiquadric  # Good compromise
    rbf_mu_factor: 1.0  # Standard smoothing
```

**For strong gradients (e.g. city outskirts):**

```yaml
bge:
  method: classic
  sample_quantile: 0.15  # More conservative
  structure_thresh_percentile: 0.95  # Exclude more tiles
  min_valid_sample_fraction_for_apply: 0.30
  min_valid_samples_for_apply: 96
  fit:
    method: rbf
    robust_loss: tukey  # stronger outlier suppression
    rbf_phi: multiquadric
    rbf_mu_factor: 0.8  # Less smoothing for detail
```

**For large diffuse foreground objects (e.g. M31 / M42):**

```yaml
bge:
  method: classic
  min_valid_sample_fraction_for_apply: 0.28  # More tolerant for dense nebulosity/star fields
  min_valid_samples_for_apply: 96
  fit:
    method: modeled_mask_mesh  # Foreground-aware mesh sky model
```

**For weak gradients (e.g. moonlight):**

```yaml
bge:
  method: classic
  sample_quantile: 0.25  # Less conservative
  min_valid_sample_fraction_for_apply: 0.30
  min_valid_samples_for_apply: 96
  fit:
    method: poly  # Simpler for weak gradients
    polynomial_order: 2
```

**Select AutoBGE explicitly (planned, opt-in):**

```yaml
bge:
  method: autobge    # none | classic | autobge
  autobge:
    num_sample_points: 0
    poly_degree: 2
    rbf_smooth: 0.1
    downsample_scale: 4
    patch_size: 15
    patch_estimator: median
    stretch_mode: linear  # none | linear | mtf
    stretch_target_median: 0.25
    border_margin: 10
    bright_exclusion_fraction: 0.5
    gradient_descent_max_iters: 100
    random_seed: 42
    normalize_between_stages: true
    apply_guards: true
    mono_mode: rgb_duplicate
```

**Important:** BGE runs **before** PCC. When BGE is enabled, PCC should produce better results afterward.

Since the forward-drizzle cutover, AutoBGE anchors all three channels to a
shared pedestal (darkest model median) instead of each channel's own model
median. This equalizes channel-dependent background pedestals before
PCC/HMS. If the slope guard still fires (typically because the model failed
to absorb a channel offset), a re-anchored apply is tested that equalizes
the residual medians of all channels exactly; it is only accepted when the
channel-level spread measurably decreases and the residual tilt stays
bounded (ratio bound or absolute amplitude <= 25% of the removed spread).
This is recorded as `guard_override: "level_equalization"` in
`artifacts/bge.json` (per channel
`guard_reason: "slope_worsened_but_level_equalized"`). Without a level
improvement the guard still discards the correction entirely.

**PCC v3.3.6 options (recommended with BGE):**

```yaml
pcc:
  background_model: plane      # median | plane
  max_condition_number: 3.0
  max_residual_rms: 0.35
  radii_mode: auto_fwhm        # fixed | auto_fwhm
  aperture_fwhm_mult: 1.8
  annulus_inner_fwhm_mult: 3.0
  annulus_outer_fwhm_mult: 5.0
  min_aperture_px: 4.0
  chroma_strength: 1.0
  background_neutralization_mode: auto  # always | auto | off
  k_max: 3.2
  highlight_protection: auto   # auto | off
  highlight_knee: 0.85
  highlight_color: ring        # ring | neutral
  saturation_rule: percentile  # percentile | white_level
  saturation_white_fraction: 0.70
```

`chroma_strength` limits the PCC color gains, not background neutralization. `auto` fully neutralizes a spatially coherent global color cast while protecting locally varying nebulosity or field color.

**Saturated cores (protection after PCC):** A core in which one channel clips at the white level (usually green first) has no true colour left; the PCC gains would otherwise turn it magenta. `highlight_protection: auto` finds the white level itself as a plateau in the histogram and gives only pixels from `highlight_knee` of the white level upwards the colour of their unclipped surroundings (`highlight_color: ring`) or grey (`neutral`) at the same luminance. Without clipping everything stays bit-identical.

```yaml
pcc:
  highlight_protection: auto   # auto | off
  highlight_knee: 0.85         # (0.5, 0.99): lower = softer transition into the halo
  highlight_color: ring        # ring | neutral
```

**Few bright stars in the fit (star-poor fields such as M66):** The default rule takes stars for saturated from the 99.9th percentile of the image on. In a field with few star pixels that lies far below the white level, and almost only faint stars remain for the fit. `white_level` uses 70 % of the sensor's real white level instead:

```yaml
pcc:
  saturation_rule: white_level     # percentile (default) | white_level
  saturation_white_fraction: 0.70  # [0.30, 0.95]
```

To compare, resume a finished run from PCC on a copy of its folder and compare `saturation`, `stars_used`, `residual_rms` and `matrix` of the two PCC events. If `saturation.fallback_reason` is not empty, the white level could not be proven and the default rule was used. In star-rich fields little changes. Do not use it on stacks whose star cores were damaged by an earlier step.

---

## Chroma Denoise / Background Color Bias (`chroma_denoise.*`)

Default: disabled (opt-in), like every denoise stage (`chroma_denoise.enabled: false`).

**When to enable:**
- Chroma noise ("confetti") in the background after the stack
- Broad color casts/blotches that `chroma_wavelet`/`chroma_bilateral` alone
  don't remove

**`large_scale_bias` — only for objects whose full extent is covered by the mask:**

`large_scale_bias` fits a smooth "background" color surface from every pixel
**outside** `extended_source_protection` (plus star/structure protection)
and subtracts it. This is safe only when that mask covers the visible
object completely — otherwise real object color outside the mask gets read
as bias and removed.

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

- **Background:** on a real M42 run, `luma_sigma: 2.5` (the schema default)
  covered only `extended_source_protected_fraction ≈ 0.01`
  (`artifacts/chroma_denoise.json`) — just the bright Trapezium core. The
  remaining ~99% of the frame, mostly real colored nebulosity, was treated
  as background and subtracted, leaving a blue ring at the mask boundary
  and yellow/green blotches across the nebula
  (`large_scale_bias_removed_rms_c1`/`_c2` was clearly > 0). A `luma_sigma`
  scan on the same frame found no safe middle ground either: `1.0` → ~7%
  coverage, `0.75` → already ~49% — there is no threshold between "misses
  the nebula" and "protects half the frame".
- **Diagnose it:** compare `extended_source_protected_fraction` in
  `artifacts/chroma_denoise.json` against the target's true visual extent
  (not just against `extended_source_sky_sigma`). A large gap plus a
  nonzero `large_scale_bias_removed_rms_c1`/`_c2` is this failure mode.
- Both the C++ struct default and the schema default for
  `large_scale_bias.enabled` are `false` (opt-in); only enable it for
  compact targets where mask coverage is verified.
- With `reconstruction.diagnostics.level: full`, the runner writes the star,
  structure and extended-source component masks plus the effective denoise
  amount map as FITS artifacts in addition to the combined protection mask.
  This separates halo detection from mask-transition effects.

**Automatic instead of fixed (`mode: auto`) and guided filter (`chroma_guided`):**

```yaml
chroma_denoise:
  mode: auto            # ignores enabled
  auto_min_excess: 0.5  # at/below this excess: skipped
  auto_full_excess: 1.0 # full blend.amount from here on
  chroma_guided:
    enabled: true       # guided filter with Y as guide, after wavelet/bilateral
```

- `auto` measures the **chroma noise excess**: measured
  `chroma_sigma / luma_sigma` divided by the value independent noise in the
  three channels would give. `1` means "ordinary independent channel noise"
  and gets full strength with the defaults; only stacks whose noise is
  largely shared by all channels (excess `<= 0.5`) are skipped. This is
  deliberately not a measure of "how noisy the image is": the stretch carries
  color relative to luminance, so the ratio is what is visible.
- The thresholds are provisional. `artifacts/chroma_denoise.json` records
  `chroma_noise_excess`, `expected_chroma_to_luma_ratio` and `auto_mode_scale`
  in every run, so they can be calibrated later.
- Large-scale color mottling (15-40 px) is not seen by the measurement
  (pixel-scale high-pass); `large_scale_bias` remains the tool for it.
- `chroma_guided` defaults to `false`; enabling it changes the result of
  existing configs (luminance stays exact, star color fringes do not).


**Protect the final image (default since 2026-11-23):**

```yaml
chroma_denoise:
  preserve_luminance: hms_profile   # color_space | hms_profile
  excess_from_pre_denoise: true
hypermetric_stretch:
  params_from_pre_denoise: true
```

- `preserve_luminance: hms_profile`: the chroma pass keeps the luminance HMS
  stretches (weights of `sensor_profile`) unchanged, not only the Y of its
  colour space. Otherwise part of the chroma noise ends up in the stretched
  brightness (M42 +6 %, M31 +19 %).
- `excess_from_pre_denoise: true`: the excess for `auto` and the adaptation
  is measured without the earlier `luma_denoise`. The luma pass lowers the
  luma noise only and makes the chroma noise look larger (M42 0.97 -> 2.40,
  IC434 0.98 -> 2.68).
- `params_from_pre_denoise: true`: HMS takes every stretch parameter from the
  state without denoise (see HMS below). Without it the denoise passes shift
  the sky, the midtone and the star size of the final image (luma + chroma:
  stars up to 9.5 % wider); with it +-0 %.
- Without an active denoise pass the three keys change nothing. The behaviour
  before 2026-11-23: `color_space`, `false`, `false`.
---

## Luminance denoise (`luma_denoise.*`)

**When to enable:** fine-grained luminance noise in the reconstructed image
that is already visible on the reconstructed linear image before BGE/PCC (not just color noise --
that's `chroma_denoise`'s job).

```yaml
luma_denoise:
  enabled: true
  luma_guard_strength: 0.85
  blend_amount: 0.85
  star_protection:
    enabled: true
    threshold_sigma: 6
    dilate_px: 8
    local_background_px: 0   # 12 for bright nebula/galaxy cores
  structure_protection:
    enabled: true
    gradient_percentile: 90
  wavelet:
    enabled: true
    levels: 3
    threshold_scale: 1.5
    soft_k: 1.0
    local_noise: false
```

- **Background:** the previous architecture had a luminance denoise stage
  that was removed in a cutover and never replaced. `luma_denoise` runs by
  default **on the reconstructed linear image before BGE/PCC** -- ahead of `chroma_denoise`,
  which only smooths the color components.
- Reconstruction is additive (`R_new = R + (Y_denoised - Y)` etc.), not
  ratio-based. An earlier implementation used `R * (Y_denoised / Y)`; that
  amplifies noise in faint or partially protected regions and produced dark
  single pixels and chroma fringing at star edges in real M42 test runs.
  The additive form is exact for the 0.25/0.5/0.25 luma weighting and
  preserves every color difference.
- `star_protection`/`structure_protection` keep star sharpness and fine,
  faint nebula detail (e.g. in M42) from being blurred by the wavelet
  soft-thresholding -- check a crop preview before enabling on
  structure-rich targets.
- **Bright nebula and galaxy cores (`star_protection.local_background_px`,
  default 0):** the star cut lies `threshold_sigma` above the image-wide sky
  median; a bright core (M42, M31) clears it by its brightness alone, is
  protected like a star and stays a sharply bounded, undenoised island.
  `luma_denoise.star_protection.local_background_px: 12` cuts against a
  local background and the local noise: only sources narrower than about
  24 px count as stars, and noisy stack edges no longer do.
- **Uneven coverage (`wavelet.local_noise`, off by default):** in stacks
  whose edges or mosaic seams have fewer frames the noise is higher there.
  With one image-wide threshold that region stays under-denoised, and
  `structure_protection` takes its noise for structure.
  `luma_denoise.wavelet.local_noise: true` estimates the noise per 64 px
  block on sky pixels (bright nebula cores do not count) and thresholds each
  region at its own level. On evenly covered images the option changes
  practically nothing. On the finished IC434 image it lowered the nebula SNR
  from 11.6 to 9.9, because the quieter, larger part of the sky is smoothed
  less; it is therefore off again since 2026-12-14.
- **Under-covered edges from the coverage map (`wavelet.noise_source:
  effective_support`, default since 2026-12-17):** the noise scale comes from the
  stack's effective frame count (`outputs/effective_support.fits`), not from
  the image. In the fully covered core it is exactly 1: there the result
  stays bit-identical to `global` (beyond `guard_band_px` around the
  under-covered areas, see `artifacts/luma_denoise.json`), so the quiet sky
  is not smoothed less than today. Only under-covered rotation and mosaic
  edges are thresholded harder. With `sharpness_guard` an edge guard of its
  own checks the stars at the edge and takes back only the edge surcharge.
  Without a coverage map the result is the `global` one. Back to one
  image-wide threshold:

  ```yaml
  luma_denoise:
    wavelet:
      noise_source: global
  ```

  HMS local contrast uses the same map: with `local_noise_shrink` the excess
  noise at under-covered edges is taken off the detail before the boost; the
  core stays bit-identical.

  ```yaml
  hypermetric_stretch:
    local_contrast:
      enabled: true
      local_noise_shrink: true
      detail_noise_k: 1.0
      protect_highlights: true
  ```

  Measured on IC434 and M42 (2026-12-17): `local_contrast` boosts only
  inside detected objects and hardly raises the sky noise; the shrink takes
  at most 1.3 % of it back at the edge. More important on bright objects is
  `protect_highlights` (on by default): without it the Trapezium region of
  M42 and the stars in it burnt out.
- **Sharpness gate (`sharpness_guard`, off by default):**

  ```yaml
  luma_denoise:
    sharpness_guard:
      enabled: true
      max_fwhm_increase_pct: 1.0
      min_matched_stars: 15
      max_backoff_steps: 2
  ```

  Measures FWHM and peak of bright stars (`>= 10 sigma`) at the same
  positions before and after denoising, halves `blend_amount` on a
  regression and rejects the pass if that is not enough. With fewer than
  `min_matched_stars` measurable stars the pass is rejected as well
  (`guard_reason: insufficient_stars` in `artifacts/luma_denoise.json`) --
  disable the gate for fields with few stars. It checks bright stars only,
  not faint extended nebula detail; the crop preview is still needed for that.
- Default: disabled (opt-in), like every denoise stage.

---

## Cross-channel CFA consensus against chroma noise (`reconstruction.clipping.shared_frame_rejection`)

**When to enable:** fine color speckle/blotching around stars or in
structure-rich regions that persists after `chroma_denoise`/`luma_denoise`
and correlates with dropping cross-channel correlation (a *negative*
`corr(R,B)` in the crop is the characteristic signal, not positive -- real
point sources correlate positively across channels).

```yaml
reconstruction:
  clipping:
    shared_frame_rejection: true
    shared_frame_rejection_consensus: 0.5
```

- **Root cause:** R/G/B are reconstructed from disjoint sensor pixels
  (CFA-aware forward drizzle, without prior debayering: R≈1/4, G≈1/2, B≈1/4
  of pixels). The sigma clip in `finalize()` decides which frames are
  outliers independently per (pixel, channel) -- a deliberate architectural
  tradeoff, but one that lets a frame be rejected in one channel and kept in
  another even though both sample the same physical scene at slightly
  offset sensor positions. That produces anti-correlated noise between
  channels that looks like color speckle.
- `shared_frame_rejection` reconciles that decision across channels: a
  frame is rejected in a channel even if that channel's own clip pass kept
  it, if the fraction of channels that independently rejected it exceeds
  `shared_frame_rejection_consensus` (default `0.5` = majority). A frame
  seen as a candidate by only one channel is left untouched by the
  consensus rule -- there is nothing to vote against.
- Runs on both the CPU and CUDA backends (CUDA uses a separate three-kernel
  implementation -- build, cross-channel vote, reduce -- verified bit-exact
  against the original, non-SFR CUDA kernel at `consensus: 1.0`).
- `shared_frame_rejection_consensus: 1.0` effectively disables the
  consensus revision (bit-identical to `shared_frame_rejection: false`) --
  useful as a control run.
- Default: disabled (opt-in).

---

## Color noise around stars (`chroma_denoise`/`luma_denoise` protection mask)

**Symptom:** visible colored rings/halos around stars and elevated color
noise inside the protection zones (`star_protection`, `structure_
protection`, `extended_source_protection`), with a noticeable transition
right at the mask boundary.

**Cause:** `star_protection`/`extended_source_protection` reduce denoise
strength inside their mask (`luma_guard_strength`) but don't drop it to 0 --
the intent is "weaker inside, not off". Two separate issues contributed to
the visible transition:

1. **Hard mask edge:** unlike the other two mask components, `structure_
   protection` was never feathered -- a plain per-pixel threshold. As of
   this session all three mask components are feathered at their own
   scale before being combined.
2. **Large strength jump:** with the defaults (`blend.amount: 1.0`,
   `luma_guard_strength: 0.85`), denoise strength drops from ~100% outside
   to ~15% inside a fully protected zone -- a big step that a feathered
   mask edge alone doesn't fully hide.

**Pull both ends closer together:**

```yaml
chroma_denoise:
  blend:
    amount: 0.9        # was 1.0 -- slightly less aggressive outside
  luma_guard_strength: 0.5   # was 0.85 -- notably more effect inside
luma_denoise:
  blend_amount: 0.8     # was 0.85
  luma_guard_strength: 0.5   # was 0.85
```

- **Measured** (real M42 test runs, color-noise standard deviation R-G/B-G
  in a ring around a test star, same run, only these parameters changed):

  | Configuration | std(R-G) | std(B-G) |
  |---|---|---|
  | Default (`amount: 1.0`, `guard: 0.85`) | 21.05 | 25.26 |
  | Aggressive (`amount: 0.8`, `guard: 0.5`) | 7.92 | 9.24 |
  | Recommended (`amount: 0.9`, `guard: 0.5`) | 8.22 | 9.58 |

- **Trade-off:** a lower `blend.amount` reduces denoise strength
  *everywhere*, not just at the transition -- in the aggressive case,
  isolated dark speckle pixel count in a test crop rose from 65 to 206
  (only to 151 at `amount: 0.9`). `amount: 0.85-0.9` is usually a good
  middle ground between ring reduction and background noise.
- Default is unchanged (`blend.amount: 1.0`, `luma_guard_strength: 0.85`) --
  these values are opt-in tuning for targets with visible star halos, not
  a new baseline.

---

## HyperMetric Stretch after PCC

HMS is optional and runs after PCC. Keep it disabled when you only need the linear calibrated output; enable it when the run should also produce a directly viewable VeraLux-stretched RGB file.

**Ready-to-use output:**

```yaml
hypermetric_stretch:
  enabled: true
  require_successful_pcc: true
  mode: ready_to_use
  adaptive_anchor: true
  target_bg: 0.15
  log_d_mode: auto
  fixed_color_strategy: 0
  output_rgb: stacked_rgb_hms.fits
```

`ready_to_use` follows the VeraLux GUI default: Auto LogD, adaptive output scaling to the target background, and final soft clip. This is the recommended mode for normal final RGB output.

Without a successful PCC (PCC off, no WCS, no catalog stars, fit failed) `require_successful_pcc: true` skips HMS (`skipped`, `reason: pcc_not_successful`); an enabled PCC that fails fails the run. With `require_successful_pcc: false` HMS stretches the uncalibrated RGB and a PCC failure is not fatal.

With denoise: `params_from_pre_denoise: true` (default) first stretches the image without denoise and applies its parameters (anchor, `log D`, floors, scale, midtone) to the denoised image. The output scaling follows the extremes of the noise; without the switch less noise would lift the sky more steeply. HYPERMETRIC_STRETCH `phase_end` says in `params_from_pre_denoise` and `pre_denoise_post_stack` whether and how it was applied (in the `attenuated` PCC modes `luma_denoise` cannot be taken out).

**Scientific mode:**

```yaml
hypermetric_stretch:
  enabled: true
  mode: scientific
  log_d_mode: auto
  linear_expansion: 0.25
  color_grip: 1.0
  shadow_convergence: 0.0
```

`scientific` skips the final ready-to-use scaling/soft clip and allows `linear_expansion`. Use it when you want a less polished, more controlled stretch for later processing.

**More dynamics/"punch" (consumer-stack-style look):**

In `ready_to_use` mode, `adaptive_output_scaling` computes the final contrast scale as `min(contrast_scale, physical_scale)`, where `physical_scale` by default is chosen so the **single brightest real pixel** (e.g. a very bright, compact nebula core) never exceeds 1.0. On a real M42 run this made `physical_scale` only **0.6%** of `contrast_scale` — the rest of the frame was compressed into a tiny fraction of the achievable contrast, even though `black_clip_percent`/`white_clip_percent` both stayed exactly `0.0`. Consumer stacks (e.g. DWARF II's onboard processing) go the opposite way: they deliberately blow out the core to give the rest more contrast.

```yaml
hypermetric_stretch:
  enabled: true
  mode: ready_to_use
  target_bg: 0.140                    # lifts sky/faint nebulosity uniformly
  highlight_ceiling_percentile: 99.9  # 100 = never clip (default); lower = deliberate, bounded clipping of the brightest pixels for more contrast
```

Important, backed by numbers from the same simulation:
- `highlight_ceiling_percentile` alone moves **only the top ~1-2%** of the brightness distribution (stars, core edge) — the median/background stays pinned exactly at `target_bg` (the final MTF match anchors it there regardless of the ceiling value). p20/p50/p90 percentiles change by < 2%.
- To also brighten/"fill out" the **dark/mid-tone** area (sky, faint nebula wisps), `target_bg` must be raised as well — it scales p20/p50/p90 almost proportionally.
- Both levers are independent and **additive**, not alternatives.
- Remaining gap to a strongly saturated consumer look (e.g. DWARF II): pure **color saturation** — there is currently no HMS parameter for that; `color_grip`/`chroma_strength` only control how strongly color is pulled into the stretch, not the overall saturation afterward.
- `highlight_ceiling_percentile` is clamped to `[90, 100]` (validated); values below that would clip too large a share of the frame.

---

## Common overlap (`reconstruction.common_overlap_required_fraction`)

**Current sensible default:**

```yaml
reconstruction:
  common_overlap_required_fraction: 1.0
```

- `1.0` enforces the strict intersection of all usable frames.
- Lower values re-admit partially covered edge pixels into metrics, BGE/PCC, and background statistics.

**Recommendations by setup:**

- **Alt/Az with field rotation:** keep `1.0` (recommended)
- **EQ with very stable tracking:** keep `1.0` when you want neutral border/background statistics
- **Only when intentionally accepting more edge area:** for example `0.98` or `0.95`

---

## Diagnose visible boundaries / artifacts

The forward-drizzle pipeline no longer produces tile seams (no
overlap-add stacking). When visible artifacts appear, check:

- `reconstruction.coverage_gate.*` — coverage gates before FORWARD_DRIZZLE
- `reconstruction.clipping.*` — too-aggressive sigma values can discard
  signal; too-loose values keep outliers
- `reconstruction.diagnostics.level: full` — maximum diagnostics artifacts
- downstream differences from `BGE` or `PCC`

---

## Hot pixels / RGB single-pixel artifacts (fixed sensor defects)

If the final image still shows **isolated red/green/blue single pixels**, these are typically **fixed hot pixels** (sensor defects) that occur at the same coordinates in every frame. They can survive stack sigma clipping because they are not outliers across frames.

**Recommendation:** Correct hot pixels **per frame before stacking**. In the main run this happens in NORMALIZATION before normalization; a change needs a new run from NORMALIZATION (a resume is refused with `PER_FRAME_COSMETIC_REQUIRES_NORMALIZATION`).

```yaml
stacking:
  per_frame_cosmetic_correction: true
  per_frame_cosmetic_correction_sigma: 5.0
```

Alternatively the static defect map finds such pixels from the drift between
frames and corrects only the listed positions:

```yaml
stacking:
  static_defect_map:
    enabled: true
```

---

## Streaks along the drift (walking noise)

If the background shows fine streaks that run in the direction the frames
drifted across the sensor during the night (often vertical or diagonal, a few
hundred pixels long), and they become more visible after denoise, the cause is
usually a pattern fixed on the sensor that the slow, one-directional drift
smeared into streaks. Typical for alt-az smart telescopes without dithering.
A master dark from few frames removes it only in part.

**Recommendation:** measure the pattern from the lights themselves and remove
it before registration:

```yaml
calibration:
  sensor_pattern:
    enabled: true
```

It needs at least `min_frames_per_segment` frames (60) and real motion of the
sky on the sensor; guided sessions with little dither are left unchanged
(`skipped_insufficient_motion` in `artifacts/sensor_pattern.json`). On the
M31 reference session (645 x 10 s, DWARF II) it lowered the streak amplitude
of the final image by 40 % and its sky noise by 11 % (with a master dark from
10 frames; a large part of that was the noise of this dark, which the
correction takes out again: without a dark or with `dark_scale` the measured
gain falls from 23 to 3–4); on a Canon session of 30
frames the gain test left the frames unchanged. On M42 (gain 6–7) noise fell
by 2–3 %; IC434 (gain 2.8–3.0, fine nebulosity) came out with 3–6 % more
noise, so the default `min_gain: 5` skips sessions with that little gain
(`skipped_low_gain`).

`coarse` (default on) also takes out the fixed pattern above `smooth_px`,
measured once for the session from the motion of the sky, and leaves only
about 1 % of the image uncorrected (8–9 % on M31 before). In the M31 final
image the colour mottle of the sky at 24–200 px became about 11 % smaller,
the luminance streaks about 4 %; wide bands that remain after it are not
sensor-fixed pattern. `coarse: false` restores the earlier behaviour.

**Dark from another day:** if the master dark is not from the same night, its
strength rarely matches the lights. Then add:

```yaml
calibration:
  use_dark: true
  dark_scale: true
```

The factor is `calibration.steps.dark.scale.scale` in the SCAN_INPUT event.
On M31 the dark was 3.6 times too strong (factor 0.28); with `dark_scale` the
large colour mottle (200–800 px) in the linear stack became 21–22 % smaller,
the mottle at 24–200 px 7–8 %, with the luminance unchanged; in the stretched
final image it is 55 % and 26–29 %. The switch applies to reconstruction only,
not to the separate raw stack.

---

## Audit Note on Removed Parameters

With the single-method cutover the blocks `aqmh.*`, `tile.*`,
`tile_denoise.*`, `local_metrics.*`, `synthetic.*`, `validation.*`,
`assumptions.*`, `pipeline.*`, `method` and the classic `stacking.*` fields
(`method`, `sigma_clip.*`, `cluster_quality_weighting.*`, `output_stretch`,
`tile_common_valid_min_fraction`, `cosmetic_correction*`) were removed.
On 2026-11-23 `registration.prewarp_interpolation` and
`registration.pre_debayer_method` followed (parsed, never used); `bge.enabled`
no longer exists, BGE is switched by `bge.method` alone (`none` = off).
The mapping of migrated keys is in configuration reference §1.

The practical examples below now use only parameters that are active in the current code and schema.

---

## Photometric scale (`normalization.photometric_scale`)

Since 2026-12-17 the pipeline measures the photometric scale of every frame and channel after registration from a fixed star set (methodology §5.2 step 3a). Sessions with different exposure, optics or transparency end up at one common signal level.

**Default:**
```yaml
normalization:
  photometric_scale: ensemble_star_flux
```

**Exposure ratio only (identical optics, clear night):**
```yaml
normalization:
  photometric_scale: exposure_ratio
```

- On M16 with VIS and Astro frames mixed the sky noise fell from 0.52 to 0.31, the drizzle rejection from 23 % to under 4 %.
- The result per frame and channel is in `artifacts/photometric_scale.json`; when the measurement finds too few stars, the exposure ratio stays (status `not_applied`).

---

## Registration (`registration.*`)

The active key is `registration.engine`, not `registration.method`.

**Strict / methodology-aligned:**
```yaml
registration:
  engine: triangle_star_matching
  enable_star_pair_fallback: false
  allow_rotation: true
```

**Alt/Az / field rotation / difficult star fields:**
```yaml
registration:
  engine: triangle_star_matching
  allow_rotation: true
  enable_star_pair_fallback: true
  star_topk: 150
  star_min_inliers: 4
  star_inlier_tol_px: 4.0
  star_dist_bin_px: 5.0
  reject_outliers: true
  reject_cc_min_abs: 0.25
  reject_shift_px_min: 100.0
  reject_shift_median_multiplier: 5.0
  reject_scale_min: 0.92
  reject_scale_max: 1.08
  use_astrometry: true            # Astrometric rescue when needed
  enable_local_background_subtraction: false
  star_shift_radius_px: 200       # Alt/Az: 200-400, equatorial: 60
  affine_refinement_enabled: true  # gated; rejection preserves the global warp
  smooth_local_refinement_enabled: true # held-out/Jacobian/NCC-gated; MONO or debayer-first
```

**Star-poor / nebula-heavy / cloudy data:**
```yaml
registration:
  engine: robust_phase_ecc
  allow_rotation: true
  reject_outliers: true
  use_astrometry: true
  enable_local_background_subtraction: true  # For moonlight/gradients
  star_shift_radius_px: 200
```

**Well-tracked equatorial mount:**
```yaml
registration:
  engine: triangle_star_matching
  allow_rotation: true
  # New parameters (v2.0) — defaults
  use_astrometry: true
  enable_local_background_subtraction: false
  star_shift_radius_px: 60        # Equatorial with good tracking
```

**Practical profile: M104 / Alt-Az / somewhat stronger rotation / poor seeing:**
```yaml
registration:
  engine: triangle_star_matching
  auto_engine: true
  transform_model: affine
  enable_star_pair_fallback: true
  allow_rotation: true
  star_topk: 150
  star_min_inliers: 4
  star_inlier_tol_px: 4.0
  star_shift_radius_px: 200
  reject_outliers: true
  reject_cc_min_abs: 0.25
  use_astrometry: true
  enable_local_background_subtraction: true

global_metrics:
  adaptive_weights: true
  weight_exponent_scale: 1.3
  clamp: [-2.5, 2.5]
```

- Full example file: [`reconstruction_tuning.example.yaml`](https://github.com/jeamy/tile_compile/blob/master/tile_compile_cpp/examples/reconstruction_tuning.example.yaml)
- Intent of this profile: keep the multi-anchor Alt/Az registration path active, retain weak frames, but weight clearly better frames more strongly in the global ranking.

---

## Global Weighting (`global_metrics.*`)

Global weighting now uses the three metric weights `background`, `noise`, `gradient` plus `adaptive_weights`, `clamp`, and `weight_exponent_scale`.

**Balanced / near-default:**
```yaml
global_metrics:
  adaptive_weights: true
  weight_exponent_scale: 1.2
  weights:
    background: 0.40
    noise: 0.35
    gradient: 0.25
  clamp: [-3.0, 3.0]
```

**Stronger separation between good and bad frames:**
```yaml
global_metrics:
  adaptive_weights: true
  weight_exponent_scale: 1.3
  weights:
    background: 0.40
    noise: 0.35
    gradient: 0.25
  clamp: [-2.5, 2.5]
```

- Recommended when seeing or transparency varies noticeably across the session.
- This stronger separation is also shown in [`reconstruction_tuning.example.yaml`](https://github.com/jeamy/tile_compile/blob/master/tile_compile_cpp/examples/reconstruction_tuning.example.yaml).

**Softer weighting for homogeneous sessions:**
```yaml
global_metrics:
  adaptive_weights: false
  weight_exponent_scale: 0.8
```

**Frames through cloud (`noise_variance_weighting`):**
```yaml
global_metrics:
  noise_variance_weighting: capped   # default; full | off
```

- The photometric scale lifts a frame taken through thin cloud to the common signal level, and its noise with it. `capped` multiplies the weight by `(median σ / σ_f)²` and lowers only frames noisier than the median; no frame is dropped.
- On M42 (76 frames through cloud) their weight share fell from 17.7 % to 2.4 %; `full` also raises quieter frames and was worse on M16 (sky noise 0.357 instead of 0.310).

---

## Local Quality Maps (`reconstruction.quality.pyramid.*`)

Local per-pixel weighting is driven by the source-quality pyramid
(phase `SOURCE_QUALITY_MAPS`), not by tile metrics anymore.

**Near-default / robust:**
```yaml
reconstruction:
  quality:
    pyramid:
      scales: 4
      base_window_px: 4
      sharpness_weight: 0.6
      snr_weight: 0.4
      score_scale: 1.8
      artifact_sigma: 3.0
      max_artifact_fraction: 0.25
```

**Favor sharpness (seeing-limited sessions):**
```yaml
reconstruction:
  quality:
    pyramid:
      sharpness_weight: 0.7
      snr_weight: 0.3
      score_scale: 2.5
```

**Favor SNR (noisy, heterogeneous sessions):**
```yaml
reconstruction:
  quality:
    pyramid:
      sharpness_weight: 0.4
      snr_weight: 0.6
```

**Capture more spatial frequencies:**
```yaml
reconstruction:
  quality:
    pyramid:
      scales: 6
      base_window_px: 4
```

---

## Runtime Limits (`runtime_limits.*`)

The former reduced/emergency mode gating (`assumptions.*`,
`runtime_limits.allow_emergency_mode`) is gone; the pipeline has a single
mode. The runtime limits remain relevant:

```yaml
runtime_limits:
  parallel_workers: 8        # parallel workers
  memory_budget: 4096        # MiB; additionally caps parallelism
  hard_abort_hours: 6.0      # hard runtime limit
  acceleration_backend: auto # auto | cpu | opencv_cuda | opencv_opencl | opencl | cuda | metal
```

---

## Camera-Specific Notes (`data.*`, `pcc.*`)

The active color-mode key is `data.color_mode`, not `data.mode`.

**OSC / Bayer camera:**
```yaml
data:
  color_mode: OSC
  bayer_pattern: auto

pcc:
  enabled: true
  source: auto
  background_model: plane
  radii_mode: auto_fwhm
```

**Mono:**
```yaml
data:
  color_mode: MONO
```

---

## Performance Optimization (`runtime_limits.*`, `output.*`)

**Fast debug run:**
```yaml
linearity:
  max_frames: 4

runtime_limits:
  parallel_workers: 2
  memory_budget: 256
  acceleration_backend: cpu

output:
  write_registered_frames: false
```

**Production / high quality:**
```yaml
runtime_limits:
  parallel_workers: 8
  memory_budget: 4096
  acceleration_backend: auto
  hard_abort_hours: 6.0

output:
  write_registered_frames: true
```

**Memory-limited:**
```yaml
runtime_limits:
  parallel_workers: 2
  memory_budget: 256
  acceleration_backend: cpu

output:
  write_registered_frames: false
```

---

## Summary: Typical Setups

### DWARF II / Seestar S50

```yaml
data:
  color_mode: OSC
  bayer_pattern: auto

```

### DSLR on equatorial mount

```yaml
data:
  color_mode: OSC
  bayer_pattern: auto

```

Ready-to-use repository profiles:
- `tile_compile_cpp/examples/reconstruction_tuning.example.yaml` (OSC, canonical)
- `tile_compile_cpp/examples/mono.example.yaml` (MONO)

### Mono on a large telescope

```yaml
data:
  color_mode: MONO

```

### Flats per filter (MONO)

When the flats of all filters are in one folder, `calibration.flat_pattern` picks those of the filter (empty = `calibration.pattern`).

```yaml
calibration:
  use_flat: true
  flats_dir: /data/session/flats
  flat_pattern: "*Ha*.fit;*Ha*.fits"
```

In a queue with several filters every entry needs flats of its own (`flats_dir`, `flat_master` or `flat_pattern`), otherwise the start is refused with `FLAT_PER_FILTER_REQUIRED`.

## Raw Stack / Preprocessing

Raw Stack uses a separate preprocessing configuration through the GUI/API, not the normal `tile_compile.yaml` main pipeline. Input directories and calibration frames are selected in the GUI with the same controls as `Input & Scan`.

### CFA/OSC with calibration and default postprocess

```json
{
  "mode": "linear_prestack",
  "lights_dir": "/data/session/lights",
  "bias_dir": "/data/session/bias",
  "darks_dir": "/data/session/darks",
  "flats_dir": "/data/session/flats",
  "input_mode": "cfa_osc",
  "raw_formats": "tile_compile",
  "bayer_pattern": "auto",
  "cfa_mode": "tile_compile",
  "calibration": {
    "use_bias": true,
    "use_dark": true,
    "use_flat": true,
    "dark_auto_select": true
  },
  "quality_filter": {
    "mode": "auto",
    "min_stars": 30,
    "max_fwhm_sigma": 2.0,
    "max_eccentricity": 0.65,
    "min_correlation": 0.75
  },
  "rejection": {
    "method": "sigma",
    "low": 3.0,
    "high": 3.0
  },
  "stacking": {
    "normalization": "addscale",
    "weighting": "quality"
  },
  "postprocess": {
    "astrometry": true,
    "bge": true,
    "pcc": true,
    "hypermetric_stretch": true
  },
  "hypermetric_stretch": {
    "require_successful_pcc": true,
    "mode": "ready_to_use",
    "sensor_profile": "rec709",
    "fallback_profile": "rec709",
    "target_bg": 0.15,
    "output_rgb": "stacked_rgb_hms.fits"
  },
  "report": {
    "detailed": true,
    "formats": ["json", "markdown", "html"]
  }
}
```

### Mono without calibration frames

```json
{
  "mode": "linear_prestack",
  "lights_dir": "/data/session/mono_lights",
  "input_mode": "mono",
  "raw_formats": "tile_compile",
  "bayer_pattern": "auto",
  "mono_mode": "auto",
  "quality_filter": {
    "mode": "relaxed",
    "min_stars": 15,
    "min_correlation": 0.65
  },
  "stacking": {
    "normalization": "median",
    "weighting": "quality"
  },
  "postprocess": {
    "astrometry": true,
    "bge": true,
    "pcc": true,
    "hypermetric_stretch": true
  }
}
```

---

These examples now reflect the active parameters in code and schema (`v3.3.9` status) and stay closer to the maintained repository profiles.

Adjust values to your specific hardware and conditions.

## Forward drizzle: streaming and memory budget (development, 2026-09-05)

The CPU coverage/Uniform path processes target stripes instead of full-canvas
accumulators per frame or worker.

| Parameter | Units, range and default | Behavior |
|---|---|---|
| `reconstruction.drizzle.memory_budget_mb` | MiB, integer >=0, default 0 | 0 inherits `runtime_limits.memory_budget`; direct library calls use 512 MiB. Accounts for retained output/masks, one source plus transient load copy, stripe scratch and reserve. Available host/cgroup headroom can further reduce the budget. |
| `reconstruction.drizzle.chunk_rows` | internal target rows, integer >=0, default 0 | Auto selects at most 256 rows within budget. Oversized explicit values fail; if one row cannot fit, allocation is rejected before large buffers are created. |
| `reconstruction.drizzle.chunk_halo_rows` | rows, integer, -1 or >= 1 (0 is rejected), default -1 | Compatibility field. Exact source-footprint enumeration includes droplets crossing stripe boundaries; CPU Uniform/coverage does not need duplicate output halo rows. |
| `reconstruction.common_overlap_required_fraction` | fraction, (0,1], default 1 | Fraction of accepted dense frame footprints defining an independent analysis region, not intersection of sparse R/G/B droplets. |

Coverage and Uniform share the polygon kernel. `n_eff=(sum B)^2/sum(B^2)` uses
geometric frame weights; missing support counts as zero within the analysis region.
An empty analysis region fails its gate. Production coverage retains only two full
byte masks; frame buffers are striped. Exact percentiles use temporary float spools
and a bounded read buffer, at most approximately `4 * active_channels * internal_pixels`
bytes on disk, with an additional 64 MiB free-space requirement. Hole detection
uses two scanlines; FITS mask export uses one float row instead of a float image.

The CPU reference uses one worker and fixed frame order. Sources may be reloaded
per stripe; affine source rows are geometrically bounded, local warps conservatively
revisited. Extra I/O trades for bounded RAM. Diagnostics report `estimated_peak_bytes`,
`resolved_chunk_rows` and `workers_used`. This is an allocation estimate, not measured
whole-process RSS; existing registration data and concurrent processes require
separate accounting. There is no automatic method or scale fallback. See
`tile_compile_cpp/examples/forward_drizzle_streaming.example.yaml`.

For shared Uniform/Raw library calls, also prefer `chunk_rows: 0`: candidate storage grows with the number of frames, so more frames may require smaller stripes at the same image dimensions. If one row cannot fit, the call fails early. The streaming API avoids retaining both complete outputs in RAM; its sink must consume stripes immediately.

The checked predecessor library API uses an explicit source-quality MiB budget (512 MiB by default). It may reject large native frames under its conservative scratch estimate; do not bypass that check. Cache manifests identify existing normalized raw float files and do not perform calibration. Commit schema 2 binds cache and quality-plan hashes.

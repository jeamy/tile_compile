# Tile-Compile C++ Configuration Reference

This documentation describes all configuration options for `tile_compile.yaml` based on the C++ implementation in `configuration.hpp` and the schema files `tile_compile.schema.json` / `tile_compile.schema.yaml`.

**Source of truth for defaults:** `include/tile_compile/config/configuration.hpp`  
**Schema version:** v3  
**Reference:** Methodology v3.3

**Documentation status:**
- Single-method pipeline: CFA Forward Drizzle + Multiband is the only
  reconstruction method. The old `aqmh.*`, Classic and `method:` blocks no
  longer exist.
- `data.bayer_pattern` default is `auto`; FITS header (`BAYERPAT`/`COLORTYP`) takes precedence over the config value.
- Removed `output.crop_to_nonzero_bbox`, `reconstruction.keep_profile_cache_after_run` and `data.linear_required`: never implemented or without effect (the v2 band store is always retained as a resume predecessor; `linearity.enabled` is the only linearity gate). The legacy migration strips the keys with a warning.
- Removed `registration.blind_chain_drift_threshold_px`, `reconstruction.diagnostics.preview_forward_drizzle_uniform` and `reconstruction.diagnostics.persist_forward_drizzle_uniform_store`: they were only read by an unreachable registration/PREWARP path. The legacy migration strips the keys with a warning.
- Removed `reconstruction.clipping.min_fraction`, `min_n_eff` and `guard_fallback`: the old path's step-8 veto is not part of the v2 kernel. The kernel has no post-clip veto: a pixel without source support stays unsupported, below `drizzle.min_clip_contributors` candidates it takes the unclipped weighted mean, otherwise the weighted mean of the sigma-clip survivors. The legacy migration strips the keys with a warning.
- `bge.fit.robust_loss` and `bge.fit.huber_delta` are documented and user-configurable.
- `bge.min_valid_sample_fraction_for_apply` and `bge.min_valid_samples_for_apply` are documented as BGE channel-apply guards.
- PCC coverage includes active stability and apply controls (`max_condition_number`, `max_residual_rms`, `chroma_strength`, `k_max`).
- Removed `registration.max_blind_chain_depth`, `registration.blind_chain_strong_anchor_cc`, `pcc.apply_attenuation` and `hypermetric_stretch.color_strategy` (2026-12-19): switches without effect (no blind chain goes deeper than one step, the PCC fit is always diagonal, `color_strategy: auto` used `fixed_color_strategy` as well). The legacy migration strips the keys with a warning.
- `bge.tile_weight_lambda_structure` is aligned with the current default `1.0`.
- The classic/AQMH stacking parameters were removed; `stacking.common_overlap_required_fraction` lives on as `reconstruction.common_overlap_required_fraction` (§1, §14).

**💡 For practical examples and use cases, see:** [Configuration Examples & Best Practices](configuration_examples_practical_en.md)

## Image quality and run comparison

Successful PCC writes `artifacts/image_quality.json` from the saved pre-denoise
PCC planes when available and from the final linear PCC planes otherwise.
It records the median half-maximum diameter, its quartiles and the
moment-based width for the same valid stellar windows. The measurements use
a 13×13 window, a local ring background and fourfold bilinear sampling of
the half-maximum area. The existing annotation FWHM retains its definition.
When per-frame cosmetic correction is enabled, `artifacts/cosmetic_correction.json`
records examined, raised and lowered pixels and star-like hot candidates per
normalization input frame. Pixel value sums describe the correction applied
to the frame. Stellar flux is measured separately in apertures in the run
comparison. `artifacts/dark_scale.json` reports the fitted scale, the spread
of hot-pixel ratios and factors and counts by CFA parity and chronological
half. The additional factors are diagnostic and the runner still applies
one session-wide scale.

Compare two finished runs with the same target and pixel scale:

```sh
tile_compile_runner compare --reference /path/to/reference --candidate /path/to/candidate
```

The command reads both runs and prints JSON to standard output. It prefers
the same pre-denoise PCC stage in both runs and uses the final linear PCC
stage in both if either pre-denoise image is unavailable. Widths and flux
are measured on native pixels. The report counts unmatched sources and
includes the tails of the paired differences and coordinates of the largest
aperture losses. Flux and peak comparisons use a median matched-star flux
ratio, so they describe departures from the common photometric scale.
Sky statistics use a common mask and 8×8 median bins with 24–200 px and
200–800 px bandpasses. Where needed, the candidate sky is interpolated onto
the reference grid using WCS. For diffuse structure, pass
`--region x,y,width,height` in reference pixels. The report gives the
sky-subtracted RGB distribution in that region, including foreground stars
inside it. Choose a region that represents the structure being checked.

## Table of Contents

1. [Pipeline](#1-pipeline)
2. [Output](#2-output)
3. [Data](#3-data)
4. [Linearity](#4-linearity)
5. [Calibration](#5-calibration)
7. [Normalization](#7-normalization)
8. [Registration](#8-registration)
9b. [Chroma Denoise](#chroma-denoise)
9c. [Luma Denoise](#luma-denoise)
10. [Global Metrics](#10-global-metrics)
14. [Reconstruction](#14-reconstruction)
15. [Debayer](#15-debayer)
16. [Astrometry](#16-astrometry)
17. [BGE (Background Gradient Extraction)](#17-bge-background-gradient-extraction)
18. [PCC](#18-pcc)
19. [HyperMetric Stretch](#19-hypermetric-stretch)
20. [Stacking](#20-stacking)
21. [Annotation](#21-annotation)
22. [Runtime Limits](#22-runtime-limits)
23. [Raw Stack / Preprocessing](#raw-stack-preprocessing)

---

## 1. Pipeline

The pipeline is fixed to a single reconstruction method:
**CFA Forward Drizzle + Multiband** (`tile_compile_runner reconstruct`).
There is no method selector anymore.

### Removed legacy keys (migration)

The following keys were removed by the single-method cutover. When a config
still contains them they are discarded with a warning on load;
`tile_compile_cli migrate-config <in> <out>` writes a cleaned-up
configuration. Semantic method selectors are rejected fail-closed.

| Old key | Status |
|---------|--------|
| `method` | **Fail-closed** — there is exactly one method; remove the key or migrate |
| `reconstruction.engine` | **Fail-closed** — method selector |
| `aqmh.*` | removed; the whole block is discarded with a warning |
| `pipeline.*` | removed (unused) |
| `assumptions.*` | removed (reduced/emergency mode gating dropped) |
| `tile.*`, `tile_denoise.*`, `local_metrics.*`, `synthetic.*`, `validation.*` | removed (classic tile path) |
| `runtime_limits.allow_emergency_mode` | removed |
| `runtime_limits.tile_analysis_max_factor_vs_stack`, `runtime_limits.tile_reconstruction_diagnostics` | removed |
| `stacking.method`, `stacking.sigma_clip.*`, `stacking.cluster_quality_weighting.*`, `stacking.output_stretch`, `stacking.tile_common_valid_min_fraction`, `stacking.cosmetic_correction*` | removed (STACKING is a pass-through) |
| `registration.prewarp_interpolation`, `registration.pre_debayer_method` | removed (2026-11-23): parsed but never passed on; the prewarp always interpolates `cubic`, no demosaic step read the method |
| `registration.max_blind_chain_depth`, `registration.blind_chain_strong_anchor_cc`, `pcc.apply_attenuation`, `hypermetric_stretch.color_strategy` | removed (2026-12-19): without effect; no blind chain goes deeper than one step, the PCC fit is always diagonal (the attenuated apply never ran), `color_strategy: auto` used `fixed_color_strategy` as well |
| `hypermetric_stretch.large_scale_contrast` | removed (2026-12-13): with `amount` 2 it burnt the M42 core into the clip (42 % of the central 500x500 px at >= 98 % of the channel maximum) and put a glow around Alnitak on IC 434 |

**Mapped (migrated) keys:**

| Old | New |
|-----|-----|
| `stacking.common_overlap_required_fraction` | `reconstruction.common_overlap_required_fraction` |

---

## 2. Output

Output file and directory configuration.

### `output.registered_dir`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `"registered"` |

**Purpose:** Target directory of the registered single frames written by `output.write_registered_frames`. A relative name lies under `runs/<run_id>/` (not under `outputs/`), an absolute path is used as is. An empty value writes straight into the run directory. Without `write_registered_frames: true` the value has no effect.

### `output.write_registered_frames`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Write registered frames to disk as FITS.

- **`true`**: during REGISTRATION every frame is loaded normalized, warped onto the reference with its warp matrix (OSC as a CFA mosaic through the Bayer subplanes) and saved as `frame_NNNN.fits` (e.g. `frame_0000.fits`) under `runs/<run_id>/<output.registered_dir>`: **high disk usage**.
- **`false`**: no registered single frames are written.

**Note:** The pipeline does not need these files; the stack is built by forward drizzle regardless. Only recommended for inspection or debugging.

## 3. Data

Input data configuration.

### `data.image_width`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `0` |
| **Default** | `0` (header only) |

**Purpose:** Fallback image width in pixels. SCAN_INPUT reads the width from the FITS header (NAXIS1); the header always wins. Only when it gives no valid value is this value used (with a warning). All frames must have the same size, otherwise SCAN_INPUT aborts. Normally leave it at 0.

### `data.image_height`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `0` |
| **Default** | `0` (header only) |

**Purpose:** Fallback image height in pixels, used only when the FITS header (NAXIS2) gives no valid value (with a warning); otherwise the header applies.

### `data.color_mode`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `OSC`, `MONO`, `RGB` |
| **Default** | `"OSC"` |

**Purpose:** Fallback color mode when the FITS header carries no color hint (`BAYERPAT`, `COLORTYP`, a third image axis).

- **`OSC`**: one-shot color camera with a Bayer matrix (CFA); the pipeline works CFA-aware.
- **`MONO`**: monochrome camera without color filters; single-channel processing.
- **`RGB`**: already debayered RGB frames. Passes the config check but is rejected by SCAN_INPUT with `UNSUPPORTED_INPUT`.

**Behavior:** SCAN_INPUT detects the color mode from the first frame's header; if it differs from this value, a warning is logged and the **detected** mode applies. This value is used only without any color hint: `OSC` then needs a concrete `data.bayer_pattern` (with `auto` the run aborts). MONO data without a hint therefore need `MONO`. The pipeline processes only raw OSC (CFA) and MONO frames.

### `data.bayer_pattern`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Values** | `auto`, `RGGB`, `BGGR`, `GRBG`, `GBRG` |
| **Default** | `"auto"` |

**Purpose:** Bayer matrix pattern for OSC cameras; `auto` leaves it to the FITS header. Allowed: `auto`, `RGGB`, `BGGR`, `GRBG`, `GBRG` (case-insensitive); empty and the legacy `NONE` act like `auto`, any other value fails config validation. For MONO data the value is ignored.

**Runtime behaviour:** For OSC data, the runner first reads `BAYERPAT` and `COLORTYP` from the FITS header. If present, that value is used and the config value is ignored. If the header contains no Bayer metadata, the configured `bayer_pattern` is used as a fallback (with a warning). With `bayer_pattern: auto` and no header metadata, an OSC run aborts with an error instead of guessing a camera-specific pattern.


## 4. Linearity

Input-frame linearity diagnostics. The check looks for evidence of non-linear preprocessing (stretch, curves, hard compression), but it is not a direct camera-response linearity test.

### `linearity.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Enable/disable linearity diagnostics in phase 0 (SCAN_INPUT).

**Behavior:** Flagged frames are logged and kept by the current runner in warn-only mode.

### `linearity.max_frames`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `1` |
| **Default** | `8` |

**Purpose:** Maximum number of frames in the sample for the linearity check; up to `max_frames` evenly spaced frames are checked.

### `linearity.min_overall_linearity`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | 0.0 – 1.0 |
| **Default** | `0.9` |

**Purpose:** Threshold for the fraction of sampled frames judged linear (`overall_linearity`).

**Behaviour:** If `overall_linearity` is below this value, the run emits a warning (no abort) and writes `below_min_overall_linearity: true` into the linearity artifact: the data set as a whole looks non-linear (stretched or compressed frames?). Frames flagged non-linear are rejected one by one regardless of this threshold. Above it, a warning is emitted only when single frames are flagged.

### `linearity.strictness`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `strict`, `moderate`, `permissive` |
| **Default** | `"strict"` |

**Purpose:** Selects the diagnostic thresholds (skewness and kurtosis of the brightness distribution, allowed clipping fraction 2 %, 5 % or 10 %). The diagnosis stays warn-only at every level: the level only changes which frames are reported; the run does not abort and no frame is dropped.

The hard decision is conservative and object-agnostic: robust distribution shape plus obvious hard clipping/compression. Spectral, gradient, and variance metrics remain diagnostic because linear frames can legitimately vary strongly across objects (empty fields, star clusters, nebulosity, galaxy cores, CFA texture).

- **`strict`**: Tightest diagnostic thresholds, recommended for raw/calibrated linear data.
- **`moderate`**: More tolerant diagnostics for lightly preprocessed data or difficult fields.
- **`permissive`**: High tolerance for known problematic data.

---

## 5. Calibration

Calibration frame processing.

### `calibration.use_bias` / `calibration.use_dark` / `calibration.use_flat`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` (all three) |

**Purpose:** Enable per-frame-type calibration stages.

- **`use_bias`**: Subtracts the bias master (offset pedestal) from every light frame.
- **`use_dark`**: Subtracts the dark master (dark current) from every light frame.
- **`use_flat`**: Divides by the flat master normalized to median 1; corrects vignetting and dust shadows. The flats themselves are not bias- or dark-corrected by the code.

**Runtime behavior:** Each enabled stage requires at least one configured
source:
- directory input via `*_dir`
- or explicit master via `*_master`

### `calibration.bias_use_master` / `calibration.dark_use_master` / `calibration.flat_use_master`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` (all three) |

**Purpose:** Sets the order of the sources, not exclusivity. With `true` the master file from `*_master` is tried first and the directory `*_dir` on failure; with `false` the directory first, then the master. If only one of the two sources is set, it is used regardless of the switch. A master is read like a single frame and must have the size of the lights.

### `calibration.dark_already_bias_corrected`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Marks a master dark as already bias-corrected. When `false` and `use_bias: true`, the runner subtracts the bias from the dark internally before applying calibration so the light-frame offset is not removed twice.

### `calibration.dark_scale`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Scales the master dark to the lights before it is subtracted. A dark taken at another sensor temperature holds the same hot pixels and the same thermal structure at another strength and over- or under-corrects them; the rest is fixed on the sensor, and a slow drift smears it in the stack into large colour mottle and colour casts.

**Method:**

1. Per CFA parity plane the excess of a dark pixel is the dark minus its level and large scales (box mean of 31 px of the 5×5-median plane) minus its row and column median.
2. The lights' excess at the same pixel is the mean of up to 40 lights spread evenly over the session, each minus its 5×5 median, formed in two halves of the sample; the half nearer to zero counts (a star crosses a pixel in one half only).
3. The factor is the median ratio lights/dark over the pixels whose dark excess is 10 to 50 robust sigma.
4. Per plane the dark becomes its median level plus the factor times its deviation from it. The level (pedestal) is kept in full; hot pixels, thermal structure and the dark's pixel noise are scaled by the factor.

**Fallback:** With fewer than 8 readable lights (`skipped_few_lights`), fewer than 200 such hot pixels (`skipped_few_hot_pixels`) or a factor outside [0.05, 4] (`skipped_out_of_range`) the dark is left unchanged and the run reports a warning.

**When to switch it on:** when the master dark is not from the same night or was taken at another sensor temperature, for example from a smart telescope's dark library. If the dark is from the same night at a matching temperature, the switch measures a factor near 1 and changes little.

**Scope:** only the calibration of the reconstruction (`tile_compile_runner reconstruct`, SCAN_INPUT). The separate preprocess path (Raw Stack in the GUI) has its own dark subtraction and does not read the switch.

**Resume:** a resume whose `calibration.dark_scale` differs from the original run is refused (`DARK_SCALE_REQUIRES_NEW_RUN`); the scaled dark is part of the calibrated frames.

**Interactions:** Only with `use_dark: true`, after a bias correction of the dark if one applies. If the dark is not bias-corrected, fixed bias structure (row and column offsets) is scaled along; at the measured size of about 0.4 ADU that is negligible. A factor below 1 also shrinks the noise a dark from few frames adds; the gain of `calibration.sensor_pattern` then falls, and that correction may switch itself off with `skipped_low_gain`.

**Artifact:** `calibration.steps.dark.scale` in the SCAN_INPUT event: `status`, `scale` (factor applied), `measured` (measured ratio; 1 when not measured), `scale_pixels`, `light_samples`, `noise_sigma` (robust scatter of the dark's excess before scaling, ADU).

**Measured on M31 (DWARF II, 645 × 10 s, master dark from 10 frames of another day):** factor 0.277 on 20,027 hot pixels, so the dark was about 3.6 times too strong. Against the run with the unscaled dark, normalised to star flux (not a single-switch comparison: in the run with the unscaled dark the sensor pattern correction ran, in the scaled one it switched itself off at a gain of 4.1–4.2): in the linear stack coarse colour mottle (200–800 px) 21–22 % smaller, colour mottle at 24–200 px 7–8 % smaller, colour streaks along the drift 13–14 % smaller, luminance unchanged (±3 %); in the stretched final image coarse colour mottle 55 % smaller, colour mottle at 24–200 px 26–29 % smaller. A run without any dark reaches the same colour figures in the linear stack but keeps the pedestal of about 200 ADU in the image.

### `calibration.dark_auto_select`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Automatic dark selection by GAIN (absolute tolerance ±0.25), exposure time (`dark_match_exposure_tolerance_percent`) and optionally temperature (`dark_match_use_temp`). The reference is the median of the headers of the first up to 10 lights. If the lights lack gain or exposure values or no dark matches, all darks of the directory are averaged (warning). Applies only to darks from `darks_dir`, not to a loaded `dark_master`; with `false` all darks of the directory are always used.

### `calibration.dark_match_exposure_tolerance_percent`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | `0` |
| **Default** | `5.0` |

**Purpose:** Maximum allowed exposure mismatch for dark matching in percent.

### `calibration.dark_match_use_temp` / `calibration.dark_match_temp_tolerance_c`

| Property | Value |
|----------|-------|
| **Type** | boolean / number |
| **Default** | `false` / `2.0` |

**Purpose:** When `dark_match_use_temp=true`, `dark_auto_select` also considers the sensor temperature for dark matching (±`dark_match_temp_tolerance_c` °C).

### `calibration.bias_dir` / `calibration.darks_dir` / `calibration.flats_dir`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `""` (disabled) |

**Purpose:** Input directories for calibration stacks.

**Path check:** Configured (non-empty) paths are checked in the parameter window, at run start, and by the runner before the first phase. Relative paths resolve against the project root. If a directory is missing and `use_<type>=true`, the master file of the same type is used when it exists (warning). Without another source the run aborts before scanning – calibration data has no standard location. With `use_<type>=false` it is only a warning.

### `calibration.bias_master` / `calibration.dark_master` / `calibration.flat_master`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `""` (disabled) |

**Purpose:** Paths to precomputed master calibration files. With `*_use_master=true` the master takes precedence over the directory; otherwise it is the fallback when the directory yields no frames.

**Path check:** Configured (non-empty) paths are checked in the parameter window, at run start, and by the runner before the first phase. Relative paths resolve against the project root. If the master is missing and `use_<type>=true`, the directory of the same type is used when it exists (warning); otherwise the run aborts before scanning. With `use_<type>=false` it is only a warning.

**Darks:** If `darks_dir` exists but contains no matching files, `dark_master` is tried as the fallback, as for bias and flat; without a master SCAN_INPUT aborts with "no calibration frames found in <dir>".

### `calibration.pattern`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `"*.fit;*.fits;*.fts;*.fit.fz;*.fits.fz;*.fts.fz"` |

**Purpose:** Glob pattern used for calibration file discovery. Several patterns are separated by `;` or `,`; the search is not recursive.

---

### `calibration.flat_pattern`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `""` (then `calibration.pattern`) |

**Purpose:** Pattern for the flats in `flats_dir` alone, for example when the flats of several filters lie in one folder. Bias and dark files are still found by `calibration.pattern`. The run queue sets it per filter.

**Filter check:** Before calibrating, the runner compares the FITS header `FILTER` of the lights and of the flats used (or the flat master). Where they don't agree the run ends with `FLAT_FILTER_MISMATCH`; lights of several filters have no matching flats. A missing header gives a warning. The same are: `Luminance`/`L`, `Red`/`R`, `Green`/`G`, `Blue`/`B`, `H-alpha`/`HA`, `O3`/`OIII`, `S2`/`SII`; a bandwidth (`Ha 7nm`) is not looked at. Where lights and flats belong together under different names, make their `FILTER` headers agree. The raw stack checks the same.

---

### `calibration.sensor_pattern.*`

| Parameter | Type | Default | Range |
|-----------|------|---------|-------|
| `enabled` | boolean | `false` | |
| `segments` | integer | `3` | 1–64 |
| `min_frames_per_segment` | integer | `60` | >= 8 |
| `smooth_px` | number (sensor px) | `30` | 4–512 |
| `object_sigma` | number | `5` | > 0 |
| `star_radius_px` | number (sensor px) | `3` | > 0 |
| `max_shift_density` | number | `0.4` | (0, 0.5) |
| `min_gain` | number | `5` | >= 1 |
| `coarse` | boolean | `true` | |

**Purpose:** Removes the pattern that is fixed on the sensor, measured from the session's own lights, before registration. When the sky drifts slowly and mostly in one direction across the sensor (no real dithering, e.g. alt-az smart telescopes), such a pattern is not averaged away by the stack but smeared along the drift into streaks (walking noise). A master dark from few frames, taken on another day and at another temperature, matches it only in part and adds its own pixel noise.

**How it works:** After bias/dark/flat (it also runs alone; the frames are then copied to `outputs/calibrated` unchanged first), the calibrated frames are split in input order into `segments` time segments (fewer if a segment would hold less than `min_frames_per_segment`; the pattern changes over a night with temperature). Per segment:

1. **Motion test:** the offset of every frame relative to the session's first one (phase correlation of a downscaled, high-passed luminance proxy against a key frame that follows the session: when the response falls below 0.3, e.g. under field rotation, the previous frame becomes the key; a frame below 0.1 counts as not moved; a jump of more than 32 px against the previous frame is checked against that frame, because two bright objects can give the correlation a second peak). If one position holds more than `max_shift_density` of the frames within `star_radius_px`, stars would stay in the median: status `skipped_insufficient_motion`, the segment stays uncorrected.
2. **Temporal median** per pixel of the unregistered frames, each frame's level per CFA parity plane removed first (row bands within `runtime_limits.memory_budget`).
3. **Small scales:** per parity plane, the median minus a 3-sigma clipped box mean of `smooth_px`. **Masked to 0:** extended objects that the drift did not move out of the median (the scale of `4*smooth_px` above that of `20*smooth_px` by more than `object_sigma` robust sigma, dilated) and star residues (positive structures that survive a 3x3 median, > 5 sigma; single hot pixels do not survive it).
4. **Gain test:** the median of N frames carries noise `1.2533 * temporal_sigma / sqrt(N)`, which becomes a new fixed pattern. The segment is corrected only when the measured pattern variance is at least `min_gain` times that noise variance; otherwise status `skipped_low_gain`. The default 5 comes from four sessions: M31 (DWARF II, gain 23) and M42 (6–7) improved; IC434 (2.8–3.0; fine nebulosity, about 100 px of drift) came out with 3–6 % more noise and 4–7 % lower star S/N; a Canon session of 30 frames (1.4) stayed unchanged.

**Coarse scales (`coarse`):** a median of unmoved frames cannot tell structure above `smooth_px` from the sky; left in the frames, the drift smears it into wide, often coloured bands. It is therefore measured once for the whole session from the motion itself: per parity plane the frames are kept in coarse cells (8 sensor px), the sky is the median of the frames moved back by their measured offset, the pattern the median of the frames without the moved sky (two passes, starting without a pattern). Cells under a frame's star mask do not enter either median: the offsets are translations only, and under field rotation a star would otherwise leave a trace in the pattern. What the motion cannot tell apart (structure wider than the drift, a sky that stands still) thus stays in the sky and is not subtracted. The pattern's box mean of `smooth_px` (4-sigma clipped; not where the sky is brighter than 3 frame sigma or known for less than half of the frames) is added to every corrected segment. The sky found this way is also taken out of the segment's median before step 3: an extended object is then masked only where the model does not explain it (the object mask keeps its threshold at the scatter of the median before the subtraction; otherwise every faint halo would count as an object). Measured on M31 (DWARF II, 645 frames; segment 1 stacked against segment 2, the sky cancels): the masked share of the image, uncorrected before (the galaxy and the surroundings of bright stars), drops from 8.1–8.9 % to 0.7–1.3 %; in the faint sky of those zones the residual fixed pattern at pixel scale falls from 0.85 to 0.17 ADU. In the final image of the full run the colour mottle of the sky at 24–200 px is about 11 % smaller (standard deviation of R−G 0.00448 → 0.00398, of B−G 0.00481 → 0.00428) and the luminance streaks along the drift about 4 % (0.00308 → 0.00294); most of the mottle at these sizes is therefore not sensor-fixed pattern above `smooth_px`. A step of about 0.5 ADU between masked and corrected zones disappears as well (the pattern has a negative mean, from hot pixels of the master dark that are over-corrected). The cells of all frames take at most half of `runtime_limits.memory_budget`; otherwise only every n-th frame is used. `coarse_sigma` in the artifact is the RMS of the coarse part.

The pattern of every corrected segment is subtracted from each of its calibrated frames (header `SNSRPAT = T`) and written as `artifacts/sensor_pattern_seg<N>.fits`; `artifacts/sensor_pattern.json` (also in the SCAN_INPUT event, `calibration.steps.sensor_pattern`) lists every segment with status, shift density and spread, temporal sigma, pattern and estimator sigma, gain and masked fractions. Overall status: `ok` (at least one segment corrected), `none_applied`, `skipped_insufficient_frames`; RGB input: `skipped_color_mode`.

**Resume:** a resume whose `calibration.sensor_pattern` differs from the original run is refused (`SENSOR_PATTERN_REQUIRES_NEW_RUN`); the pattern is part of the calibrated frames. Only `tile_compile_runner reconstruct` applies it, not the separate `preprocess` command.

**Interactions:** With a dark, the pattern is measured after the dark and therefore also removes the dark's own pixel noise. Inside masked objects the sensor pattern stays. Hot pixels are mostly left to the dark and to `stacking.static_defect_map` (`stacking.per_frame_cosmetic_correction` also corrects per-frame outliers in NORMALIZATION).

**When it does not help:** guided sessions without drift or with only a few pixels of dither (the motion test refuses), short sessions (too few frames: the estimate's noise exceeds the pattern), fields filled by one object larger than the drift.

---

## 7. Normalization

Frame normalization settings.

### `normalization.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |
| **Constant** | Must be `true` |

**Purpose:** Normalization is **always enabled** (methodology requirement). Setting it to `false` makes the pipeline abort.

### `normalization.mode`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `background`, `median` |
| **Default** | `"background"` |

**Purpose:** Normalization method.

- **`background`** (recommended): 3-sigma clip mask, the median of the background pixels is the level `B`.
- **`median`**: the median of all pixels of the channel is the level `B` (fallback).

Both modes subtract one scalar level `B` per frame and channel and divide by the photometric scale `P`, i.e. `(I − B) / P`; no background surface is modelled. The `background` method estimates `B` from the pixels of a sigma-clipping mask and is therefore robust against stars and objects. For MONO data `median` currently also takes the median of the mask pixels; both modes are identical there.

### `normalization.per_channel`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Normalize channels independently for OSC data (MONO data are not affected, RGB input is rejected).

- **`true`** (recommended): each Bayer channel (R, G, B) is normalized separately; compensates channel-dependent background differences (e.g. light pollution).
- **`false`**: one level for all pixels.

### `normalization.photometric_scale`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `ensemble_star_flux` |
| **Values** | `ensemble_star_flux`, `exposure_ratio` |

**Purpose:** Photometric scale `P` per frame and channel (Methodik v3.3.9 §5.2 step 3).

- **`ensemble_star_flux`** (recommended): after registration a fixed star set is picked on the reference frame (hot pixels excluded, positions refined by centroid). Every registered frame measures their aperture flux per channel (aperture 1.8 × FWHM p90, local background from the annulus); frame scales and star fluxes are solved together by alternating medians and normalized to a median of 1. The normalized cache is divided by the scale and `P_*` in `artifacts/normalization.json` multiplied by it; per-frame details in `artifacts/photometric_scale.json`. Brings frames with another gain, filter or transparency onto one scale (M16: Astro-filter frames sat at 7 to 11 times the VIS frames after exposure normalization; drizzle rejection fell from 23.4 % to 3.7 %). With too few stars or measurable frames the exposure ratio stays (warning, `status: not_applied`).
- **`exposure_ratio`**: only `t_f / t_ref`; valid when every frame has the same optical throughput (earlier behaviour).

**Limit:** one factor per channel cannot match both the stellar continuum and emission lines when filters pass them differently; the calibration follows the stars.

---

## 8. Registration

Image registration settings.

### `registration.engine`

| Property | Value |
|----------|---------|
| **Type** | string (enum) |
| **Values** | `triangle_star_matching`, `star_similarity`, `hybrid_phase_ecc`, `robust_phase_ecc` |
| **Default** | `"triangle_star_matching"` |

**Purpose:** Selects the first stage of the per-frame registration cascade. If it fails, AKAZE features, Robust Phase+ECC and finally the identity follow; every candidate must improve the NCC over the identity.

| Engine | First stage |
|--------|-------------|
| **`triangle_star_matching`** | Triangle asterism matching, then the star-pair fallback when `enable_star_pair_fallback` is on. **Rotation-invariant**, ideal for Alt/Az |
| **`star_similarity`** | Currently identical to `triangle_star_matching` (the same code) |
| **`hybrid_phase_ecc`** | Currently runs only the triangle matching, without the star-pair stage; no Phase+ECC stage of its own runs |
| **`robust_phase_ecc`** | Phase correlation + ECC on LoG-preprocessed images (pyramid), no star detection. **For clouds/nebula**, removes gradients before correlation |

**Cascade:**

- `triangle_star_matching` / `star_similarity` with `registration.enable_star_pair_fallback=true`:
  Triangle Stars → Star Pairs → AKAZE Features → Robust Phase+ECC → Identity
- `triangle_star_matching` / `star_similarity` with `enable_star_pair_fallback=false`, and `hybrid_phase_ecc`:
  Triangle Stars → AKAZE Features → Robust Phase+ECC → Identity
- `robust_phase_ecc`:
  Robust Phase+ECC → AKAZE Features → Robust Phase+ECC → Identity

If the identity is already nearly perfect (NCC ≥ 1 − NCC improvement margin), it is accepted directly. If the cascade ends at the identity, the frame counts as unregistered and goes to the rescue stages (warp prediction from the field-rotation model, astrometric rescue). With `robust_phase_ecc` and `hybrid_phase_ecc`, `auto_engine` can switch to `triangle_star_matching` with `affine`.

### `registration.enable_star_pair_fallback`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Enable/disable the star-pair stage between triangle matching and AKAZE. It matches star-pair distances through a histogram with bin width `star_dist_bin_px` and runs only when triangle matching yields no accepted warp. Acts only with `engine` `triangle_star_matching` and `star_similarity`; with `hybrid_phase_ecc` and `robust_phase_ecc` the stage is not used.

Set to `false` to disable the star-pair stage for a stricter fallback policy: triangle matching is then followed directly by AKAZE, Robust Phase+ECC and the identity.

**Note (Strict v3.3.9):** Set `registration.enable_star_pair_fallback: false` for the strict profile.

**No warp chaining:** The current registration has no temporal chaining `i→(i-1)→ref` (`temporal_chain_transforms_enabled=false` in the diagnostics); unregistered frames are rescued directly against the reference: independently by seeded ECC against the master reference frame, then falling back to astrometry or the global transform model.

**Adaptive Star Detection (v3.2.3+, automatically active):** When fewer than max(4, `star_topk / 2`) stars are detected, a second detection pass with a lower threshold (2.5σ instead of 3.5σ) is automatically performed.

### `registration.allow_rotation`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Allow rotation in global registration (required for Alt/Az).

- **`true`** (recommended): similarity/Euclidean transform (translation + rotation + scale where applicable).
- **`false`**: translation only.

There is no rotation limit; more than 20° rotation is accepted too.

### `registration.transform_model`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `similarity`, `affine` |
| **Default** | `"similarity"` |

**Purpose:** Transform family of the global star/feature registration.

- **`similarity`**: translation + rotation + uniform scale.
- **`affine`**: additionally shear and separate axis scales.

When `registration.auto_engine` switches the engine to `triangle_star_matching`, `affine` is forced; the preprocess path always registers affine. The value actually used is recorded in `artifacts/global_registration.json` under `extra.diag.effective_transform_model`.

### `registration.auto_engine`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Probes a few frames before registration and switches to `triangle_star_matching` + `transform_model: affine` when needed. Applies only when `registration.engine` is `robust_phase_ecc` or `hybrid_phase_ecc`, `allow_rotation` is `true` and there are at least 3 frames. Two triggers:

1. Field rotation: the median measured rotation per frame is at or above `registration.auto_engine_rotation_threshold_deg` (Alt/Az mount).
2. ECC quality: ECC succeeds on fewer than half of the probe frames, or the median ECC correlation is below `registration.reject_cc_min_abs` (dominant bright object, little texture).

A switch shows as the warning `auto_engine: … overriding engine` in the run.

### `registration.auto_engine_rotation_threshold_deg`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `> 0` |
| **Default** | `0.05` |

**Purpose:** Rotation threshold in degrees per frame at which `registration.auto_engine` switches. `0.05` is about 0.6°/min with 5 s exposures: well above the residual rotation of an equatorial mount (< 0.01°/frame) and below any Alt/Az value.

### `registration.star_topk`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `3` |
| **Default** | `150` |

**Purpose:** Number of strongest stars used for star-based matching.

### `registration.star_min_inliers`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `2` |
| **Default** | `4` |

**Purpose:** Minimum inlier matches required for acceptance.

### `registration.star_inlier_tol_px`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | > 0 |
| **Default** | `4.0` |

**Purpose:** Inlier tolerance in pixels for transformed star matches, on the registration proxy (for OSC usually **half resolution**).

### `registration.star_dist_bin_px`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | > 0 |
| **Default** | `5.0` |

**Purpose:** Bin width in pixels (registration proxy) of the pair-distance histogram of the star-pair stage. Acts only when `enable_star_pair_fallback` is on and triangle matching has failed; there is no separate `star_similarity` method.

### `registration.reject_outliers`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Enable robust post-checks for implausible global warps (low cc, shift, reflection, scale, orientation). Outliers count as unregistered: they then get a warp predicted from the field-rotation model (checked with `model_prediction_max_residual_px`) or are rescued astrometrically; otherwise they drop out of the stack. With `false` there is no extra outlier check (diagnostics only); the scale limit of the sampling plan (see `reject_scale_min`/`reject_scale_max`) still applies. The orientation check compares each frame with the nearest anchor frames (cc ≥ min(0.35, 0.8 × median cc)) before and after it, each side on its own; a frame stays when it agrees with one side within 15°. Session boundaries and meridian flips are kept, isolated 90°/180° false matches are dropped.

### `registration.reject_cc_min_abs`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | 0 – 1 |
| **Default** | `0.25` |

**Purpose:** Absolute minimum correlation coefficient threshold.

### `registration.reject_shift_px_min`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `100.0` |

**Purpose:** Fixed minimum shift threshold (pixels) for rejection logic.

**Note:** The effective shift limit is `max(reject_shift_px_min, reject_shift_median_multiplier * median(shift_px))`, computed separately for normal frames and a 180° family (meridian flip). Frames with a larger shift count as unregistered (only with `reject_outliers`). For sessions with large drift the value should be above the largest real shift.

### `registration.model_prediction_max_residual_px`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | >=0 |
| **Default** | `0.7` |

**Purpose:** Limit for model-predicted warps (field-rotation model instead of a measured registration). A frame whose median matched-star residual on the registration proxy exceeds this many proxy pixels, or whose residual cannot be measured, is removed from the stack. `0` disables the check.

**Note:** For OSC the proxy is usually downsampled 2×, so 0.7 proxy px are about 1.4 px at full resolution. Directly registered frames typically sit at 0.07–0.1.

### `registration.reject_shift_median_multiplier`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `5.0` |

**Purpose:** Multiplier for robust shift threshold (`multiplier * median_shift`).

### `registration.reject_scale_min` / `registration.reject_scale_max`

| Property | Value |
|----------|-------|
| **Type** | number / number |
| **Default** | `0.92` / `1.08` |

**Purpose:** Allowed similarity scale range.

- With `reject_outliers`, warps with a scale outside `[reject_scale_min, reject_scale_max]` and reflection warps (`det < 0`) count as unregistered.
- Regardless of `reject_outliers`, the sampling plan drops every warp whose determinant lies outside `[reject_scale_min², reject_scale_max²]`.

----

### `registration.use_astrometry`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Last rescue stage of the registration, after the warp prediction from the field-rotation model: unregistered frames and frames with low CC (model-predicted ones too) are solved with ASTAP against the nearest anchor frame.

**Requirements:**
- ASTAP binary must be available (see `astrometry.astap_bin`)
- Local star catalog must be present (see `astrometry.astap_data_dir`)
- `astrometry.enabled` is **not** needed. If binary or catalog is missing, the stage is skipped without an error.

**Note:** Set to `false` for very bright stars (e.g., Capella) as ASTAP has issues with overexposed centers.

----

### `registration.enable_local_background_subtraction`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Enable local background subtraction before the registration's star detection (mean of a 31×31-pixel window, negative residues set to 0). Applies to the star stages and to the affine/local refinement; detection becomes slower.

**Recommended for:**
- Strong moonlight with gradients
- Bright background structures (nebulae, galaxies)
- Uneven background from flat correction errors

---

### `registration.affine_refinement_enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Default-enabled conservative per-frame affine fine registration after the normal global registration. It detects stars on the reference and already warped proxy, builds mutual nearest-neighbor matches, and fits a small affine correction with RANSAC. The correction is applied only when the inlier count and spatial coverage are sufficient, scale/shear/rotation/center displacement remain conservative, matched-star median and p90 residuals both improve without RMS regression, and NCC/overlap do not regress. Otherwise the original warp is preserved.

**Units and applicability:** All residual, match-radius, and center-displacement gates use proxy pixels (normally half-resolution for OSC). Frames below the internal p90 trigger, the reference frame, and frames without enough distributed stars are non-applicable and remain unchanged. Set it to `false` for an unrefined control or diagnostic run.

---

### `registration.smooth_local_refinement_enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Enable the default-gated smooth local per-frame correction after global registration and, when accepted, after affine refinement. Mutual nearest-neighbor star residuals fit a regularized 4x4 Gaussian inverse displacement field. A deterministic 25% held-out star set must improve in median, p90, and RMS; the full matched set, spatial coverage, maximum displacement, dense Jacobian/local-scale sampling, common-support NCC, and overlap must also pass.

**Units, limits, and interactions:** Residuals and the internal maximum displacement use proxy pixels; the displacement is scaled to full resolution during prewarp. Internal conservative limits include at least 32 matches, at least 24 training and 8 held-out stars, 15% convex-hull coverage, 1.5 proxy-pixel maximum displacement, Jacobian determinant 0.94–1.06, and local singular values 0.96–1.04. The model tapers to zero near the image boundary and is composed directly with the inverse global/affine map, avoiding a second full-resolution resampling. It currently applies only to MONO and to OSC with `registration.debayer_first: true` and a known Bayer pattern; OSC with `debayer_first: false` or an unknown pattern keeps the unchanged global/affine warp. Any failed gate, non-applicable frame, or exception preserves the unchanged global/affine warp. Per-frame evidence is written to `global_registration.json`. Set it to `false` for a global/affine-only control or diagnostic run.

---

### `registration.star_shift_radius_px`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `200.0` |
| **Minimum** | `10` |
| **Maximum** | `2000` |

**Purpose:** Search radius for the shift-consistency filter in `triangle_star_matching` (pixels on the proxy image at half resolution). After triangle voting, each star pair is checked against others to find how many imply a similar shift (within this radius). The cluster with the highest support becomes the anchor; all inconsistent pairs are discarded. The radius must cover the **maximum expected inter-frame shift**.

**When to adjust:**
- **Equatorial mount** with good tracking (small shifts): `60`
- **Alt/Az mount** (DWARF II, Seestar, multi-hour session): `200–400`
- **Very long Alt/Az session** (>4h, large shift range): `400–600`

> ⚠️ Too small a radius (e.g. 60 px on Alt/Az) causes false-match clusters to win the anchor vote over the real shift cluster → all frames fail triangle matching.

----

### `registration.debayer_first`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** OSC only. It used to demosaic OSC frames before the prewarp; that path was removed with the CFA forward drizzle, and the reconstruction always works on the raw CFA data. Today the switch only decides whether the local refinement (`registration.smooth_local_refinement_enabled`) may run on OSC data with a known Bayer pattern. With `false` OSC frames keep the global/affine warp; for MONO data the value has no effect. See §15.

---

## 8b. Dithering

### `dithering.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Mark session as dithered. Enables dither diagnostics (`detected_count`/`fraction`) from the measured global shifts in `global_registration.json`. Diagnostics only, no effect on the result.

### `dithering.min_shift_px`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | `0` |
| **Default** | `0.5` |

**Purpose:** Minimum shift of a frame relative to the reference frame (translation of its warp) in pixels to count it as dithered in the dither diagnostics.

---

## 9b. Chroma Denoise {#chroma-denoise}

Chroma (color) noise denoise for OSC data. Removes color noise blotches while preserving luma detail and star colors. Operates in a transformed color space (YCbCr or opponent) to isolate chroma from luma. Disabled by default (`enabled: false`); the examples below show it turned on. The `enabled` switches count only with `chroma_denoise.mode: manual` (the default; `auto` decides by the measured chroma noise excess and ignores them, `off` overrides them). With `apply_stage: post_pcc` the pass runs only when PCC runs: if `pcc.enabled` is off or there is no WCS, the chroma pass does not run and the image stays without chroma denoise.

### `chroma_denoise.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Enable chroma (color) noise denoise. Removes color noise blotches while preserving luma detail. Recommended for OSC data. Counts only with `chroma_denoise.mode: manual`.

### `chroma_denoise.color_space`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `ycbcr_linear`, `opponent_linear` |
| **Default** | `"ycbcr_linear"` |

**Purpose:** Color space transform used to isolate chroma channels. `ycbcr_linear` is the project-specific invertible 0.25/0.5/0.25 linear transform, not a Rec.601/Rec.709 encoding. `opponent_linear` uses an opponent color space which may perform better for certain sensors.

### `chroma_denoise.apply_stage`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `post_stack_linear`, `post_pcc` |
| **Default** | `"post_pcc"` |

**Purpose:** Single pipeline stage for chroma denoise. `post_stack_linear` runs on the linear post-stack image before BGE and PCC (after `luma_denoise`). `post_pcc` runs after photometric color calibration, catches noise re-amplified by PCC gains, and is the default; it does not run when PCC is off or no WCS exists.

### `chroma_denoise.protect_luma`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Enables luma-derived star, structure and extended-source masks. They reduce chroma denoise strength and exclude foreground from the large-scale-bias estimate. Linear luma is always preserved exactly.

### `chroma_denoise.luma_guard_strength`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `0 – 1` |
| **Default** | `0.75` |

**Purpose:** Strength of the protection-mask guard. 0 disables mask influence; 1 keeps original chroma in fully protected pixels.

### `chroma_denoise.blend.mode`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `chroma_only` |
| **Default** | `"chroma_only"` |

**Purpose:** Blending mode between original and denoised image. Currently only `chroma_only` is supported.

### `chroma_denoise.blend.amount`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `0 – 1` |
| **Default** | `0.85` |

**Purpose:** Blend fraction between original and denoised chroma. 0 = no denoise, 1 = full denoise. The effective share is `blend.amount` × the adaptation (see `adaptation_reference_excess`) × the auto scale (with `mode: auto`), at most 1, and is lowered in protected areas via `luma_guard_strength`.

### `chroma_denoise.star_protection.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Enable star protection mask for chroma denoise. Prevents color noise removal from degrading star colors and halos.

### `chroma_denoise.star_protection.threshold_sigma`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `> 0` |
| **Default** | `2.2` |

**Purpose:** Star mask: pixels whose luma lies more than `threshold_sigma` robust sigma above the image-wide sky median count as stars and are protected from chroma denoise. Lower values catch more and fainter stars. Only effective with `protect_luma: true`.

### `chroma_denoise.star_protection.dilate_px`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | `0 – 100` |
| **Default** | `2` |

**Purpose:** Dilation radius for star protection mask in pixels. Expands the protection zone around detected stars to cover halos; the mask edge is feathered with about a third of this radius. Recommended: 2–4.

### `chroma_denoise.structure_protection.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Enable structure protection for chroma denoise. Prevents denoise from blurring nebula edges, galaxy arms, and other fine structures.

### `chroma_denoise.structure_protection.gradient_percentile`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `0 – 100` |
| **Default** | `85` |

**Purpose:** Percentile threshold of the gradient magnitude (from luma and both chroma planes) for the structure mask. Regions with gradient above this percentile are protected from denoise; the threshold never falls below median + 3 robust sigma. Lower values protect more structure. Recommended: 85–90.

### `chroma_denoise.chroma_wavelet.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Enable wavelet-based chroma denoise. Decomposes chroma into wavelet levels and applies soft-thresholding to remove noise.

### `chroma_denoise.chroma_wavelet.levels`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | `1 – 8` |
| **Default** | `3` |

**Purpose:** Number of wavelet decomposition levels (Gaussian scales 0.75 × 2^level px). More levels capture larger-scale noise patterns; the coarsest remainder stays untouched, which is what `large_scale_bias` is for. Recommended: 3.

### `chroma_denoise.chroma_wavelet.threshold_scale`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `> 0` |
| **Default** | `1.25` |

**Purpose:** The threshold per level is `threshold_scale` × the robust noise sigma of that level, measured on unprotected pixels; it is further multiplied by the adaptation (0.8–1.4, see `adaptation_reference_excess`). Higher values remove more color noise but also more faint color structure.

### `chroma_denoise.chroma_wavelet.soft_k`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `> 0` |
| **Default** | `1.0` |

**Purpose:** Exponent of the shrinkage shape: gain = `max(0, 1 − (tau/|d|)^soft_k)` (tau = threshold, d = coefficient). 1 is standard soft thresholding; higher values pass coefficients above the threshold through unchanged sooner and approach a hard threshold. Recommended: 1.0.

### `chroma_denoise.chroma_bilateral.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Enable bilateral filter for chroma denoise. Edge-preserving smoothing of color channels — smooths color noise while keeping color edges intact.

### `chroma_denoise.chroma_bilateral.sigma_range`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `> 0`, `<= 20` |
| **Default** | `2.0` |

**Purpose:** Multiplier on the measured unprotected background chroma sigma used as the bilateral range sigma (further scaled by √adaptation). This is invariant to normalized versus ADU-valued inputs. Recommended: 2.0.

### `chroma_denoise.chroma_bilateral.sigma_spatial`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `> 0`, `<= 64` |
| **Default** | `1.2` |

**Purpose:** Spatial sigma (px) of the bilateral filter on the chroma planes, after the wavelet stage. Larger values smooth over larger areas and catch coarser color noise, but cost time and can pull color across edges.

### `chroma_denoise.extended_source_protection.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Protects extended smooth sources (galaxy disks, large nebulae, diffuse halos) from chroma denoising. Detection uses a heavily blurred luma map; pixels whose smoothed luma exceeds `sky_median + luma_sigma * sky_sigma` are blended back toward their original chroma. Enable whenever the field contains a galaxy or large nebula -- without it the wavelet threshold treats the object's smooth color excess as noise and erases it (observed as a green cast after stretching).

### `chroma_denoise.extended_source_protection.luma_sigma`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `1.0 – 5.0` |
| **Default** | `2.5` |

**Purpose:** Detection threshold in sky-sigma units above the smoothed sky median. Lower values protect more area (also faint halos); higher values protect only the brightest core. Keep the protected footprint small: protected pixels receive only `(1 - luma_guard_strength)` of the denoise and therefore keep near-raw chroma noise.

### `chroma_denoise.extended_source_protection.dilate_px`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | `0 – 100` |
| **Default** | `30` |

**Purpose:** Dilation radius (pixels) applied after detection to cover the object's faint outskirts and PSF halos. Keep it tight -- every protected sky pixel keeps near-raw chroma noise.

### `chroma_denoise.large_scale_bias.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Removes large-scale chroma bias (background color gradients wider than the coarsest wavelet level) before the wavelet/bilateral stages. Estimates a coarse block-median surface from unprotected pixels only, fills blocks without unprotected coverage via normalized-convolution fill, smooths it, and subtracts `strength` of its deviation from the surface's own global background median (the overall background chroma level is preserved; only spatial variation is flattened). The correction is faded out inside the protection mask, where the surface is only interpolated and may be contaminated by unprotected faint halo. Requires a sufficiently dilated `extended_source_protection` mask for large objects.

### `chroma_denoise.large_scale_bias.block_size`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | `>= 4` |
| **Default** | `32` |

**Purpose:** Grid cell size in pixels for the block-median bias estimate.

### `chroma_denoise.large_scale_bias.blur_sigma`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `>= 0` |
| **Default** | `24.0` |

**Purpose:** Gaussian sigma in pixels used to interpolate the block grid into a continuous surface. `0` disables smoothing.

### `chroma_denoise.large_scale_bias.strength`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `0 – 1` |
| **Default** | `1.0` |

**Purpose:** Fraction of the estimated bias deviation subtracted from the chroma planes.

---

## 9c. Luma Denoise {#luma-denoise}

Wavelet denoise of the luminance on the linear post-stack image, before `chroma_denoise` (at `post_stack_linear`), BGE and PCC. Off by default. Defaults from `configuration.hpp` (`LumaDenoiseConfig`); every key in detail: [A.4b Luma denoise](#a4b-luma-denoise).

| Key `luma_denoise.*` | Default | Meaning |
|---|---|---|
| `enabled` | `false` | Turns the luma wavelet denoise stage on (opt-in). |
| `luma_guard_strength` | `0.85` | Guard against detail loss, [0,1]. |
| `blend_amount` | `0.85` | Blend between original and denoised luma, [0,1]. |
| `star_protection.enabled` | `true` | Star mask keeps star cores and halos sharp. |
| `star_protection.threshold_sigma` | `6.0` | Detection threshold of the star mask (sigma). |
| `star_protection.dilate_px` | `8` | Growth radius of the star mask. |
| `star_protection.local_background_px` | `0` | Star cut against a local background (0 = image-wide sky median); 12 recommended for bright nebulae and galaxies. |
| `structure_protection.enabled` | `true` | Protects pixels with a steep local gradient. |
| `structure_protection.gradient_percentile` | `90` | Gradient cutoff of the structure mask. |
| `extended_source_protection.enabled` | `false` | Protects broad, diffuse nebulosity. |
| `extended_source_protection.luma_sigma` | `2.5` | Detection threshold above the sky (sigma). |
| `extended_source_protection.dilate_px` | `30` | Dilation after detection. |
| `wavelet.enabled` | `true` | Wavelet soft-threshold denoise. |
| `wavelet.levels` | `3` | Number of wavelet levels. |
| `wavelet.threshold_scale` | `1.5` | Threshold multiplier. |
| `wavelet.soft_k` | `1.0` | Shrinkage exponent; 1 is classic soft thresholding. |
| `wavelet.boost` | `0` | Amplifies detail clearly above the noise (0 = pure denoise). |
| `wavelet.local_noise` | `false` | Threshold per region at its own noise level. |
| `wavelet.noise_source` | `effective_support` | Noise scale of the thresholds: global, image or effective_support. |
| `bilateral.enabled` | `false` | Additional bilateral stage. |
| `bilateral.sigma_spatial` | `1.5` | Spatial sigma (px). |
| `bilateral.sigma_range` | `2.0` | Range sigma, multiple of the background luma sigma. |
| `sharpness_guard.enabled` | `false` | Backs off when stars get wider. |
| `sharpness_guard.max_fwhm_increase_pct` | `1.0` | Allowed FWHM increase (%). |
| `sharpness_guard.min_matched_stars` | `15` | Stars needed for the check. |
| `sharpness_guard.max_backoff_steps` | `2` | Back-off steps. |

---

## 10. Global Metrics

Global quality metrics.

### `global_metrics.weights.background`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `0.4` |

**Purpose:** Weight α for the background (median of the background pixels, robustly normalized) in the global quality index `Q_f = α·(-B̃_f) + β·(-σ̃_f) + γ·Ẽ_f` (plus the star terms below). A higher weight penalizes frames with moonlight, twilight or light pollution more strongly. Range 0–1.

**Constraint:** The sum of all `global_metrics.weights.*` (including `fwhm`, `roundness`, `star_count`, default `0` each) must be **1.0** (tolerance 0.001); `cfg.validate()` checks it. The three star weights act only when star measurements exist.

### `global_metrics.weights.noise`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `0.3` |

**Purpose:** Weight for noise penalty term in the global quality score. Higher values penalize noisy frames more strongly. Range 0–1. Recommended: 0.3.

### `global_metrics.weights.gradient`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `0.3` |

**Purpose:** Weight for structure/sharpness penalty term in the global quality score. Higher values favor frames with better sharpness/structure. Range 0–1. Recommended: 0.3.

### `global_metrics.clamp`

| Property | Value |
|----------|-------|
| **Type** | array [2 numbers] |
| **Default** | `[-3.0, 3.0]` |

**Purpose:** Clamp range for the composite global quality z-score before exponential weight mapping. Prevents extreme outliers from dominating. Recommended: [-3.0, 3.0].

### `global_metrics.adaptive_weights`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Optional adaptive weighting of the three metrics background, noise and gradient energy (methodology §5.3.3). When true, each metric gets a utility `max(corr(metric, consensus of the other two), 0)²`; the weights follow the utilities, clipped to `[0.1, 0.7]` and renormalized to the sum of the static weights. FWHM, roundness and star count are never adapted. Tied, degenerate or uninformative utilities keep the static weights. Uninformative means the largest utility is below `9/n` (the strongest correlation below `3/√n`, three standard errors of a correlation of unrelated series over `n` frames). Without this threshold, correlations around 0.08 in a homogeneous session (IC5070) moved 78 % of the weight onto one metric. When false, the fixed `global_metrics.weights` apply.

### `global_metrics.weight_exponent_scale`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `1.0` |

**Purpose:** Exponential scaling factor for global weight separation. Controls how strongly quality differences translate into weight differences via `W_f = exp(k * Q_f)`. Values > 1 increase separation (good frames get more weight), < 1 soften it. Range > 0. Recommended: 1.0.

### `global_metrics.noise_variance_weighting`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Values** | `capped`, `full`, `off` |
| **Default** | `capped` |

**Purpose:** Multiplies each frame's quality weight by its inverse noise variance in normalized units, `(median σ / σ_f)²`. σ is measured in `SOURCE_QUALITY_MAPS` on the photometrically scaled cache.

Background: the photometric scale (`normalization.photometric_scale`) lifts a frame taken through thin cloud to the common signal level, and its noise by the same factor. The quality index cannot see that: `z(σ)` and `z(E)` both grow with the noise and cancel, so such frames would otherwise land on the upper clamp. Frames are never dropped (methodology §1.2), only weighted.

- **`capped`**: lowers only frames noisier than the median frame
- **`full`**: also raises quieter frames; all weights are scaled down together so none exceeds 1
- **`off`**: plain quality index as before

---

## 14. Reconstruction

The `reconstruction:` block groups the parameters of the CFA forward-drizzle reconstruction with multiband fusion. Besides `quality.pyramid` it contains `drizzle.*` (kernel, pixfrac, chunking, memory budget), `clipping.*` (robust sample clipping), `coverage_gate.*` (coverage gates), and `multiband.*` (band fusion); the full field list is in `tile_compile.schema.yaml`.

### `reconstruction.quality.pyramid.*` — Local quality maps

Controls the Laplacian pyramid for the local quality maps (Source Quality Maps) that Forward Drizzle uses to weight every image region of the input frames by sharpness and SNR. Produced in the `SOURCE_QUALITY_MAPS` phase.

#### `reconstruction.quality.pyramid.scales`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | 1 – 8 |
| **Default** | `4` |

**Purpose:** Number of pyramid levels for the multi-scale analysis. More levels capture more spatial frequencies at the cost of compute time.

---

#### `reconstruction.quality.pyramid.base_window_px`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | 1 |
| **Default** | `4` |

**Purpose:** Radius `r` of the local measurement window (`(2r+1) × (2r+1)` pixels) for the quality-map statistics; it applies on every pyramid level to the image downscaled there. Smaller windows react more locally but are noisier.

---

#### `reconstruction.quality.pyramid.sharpness_weight`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | 0 |
| **Default** | `0.6` |

**Purpose:** Weight of the sharpness metric in the combined quality index `Q = sharpness_weight * Q_sharp + snr_weight * Q_snr`. Together with `snr_weight` it controls the relative importance of sharpness vs. SNR; the sum of both weights must be greater than 0.

---

#### `reconstruction.quality.pyramid.snr_weight`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | 0 |
| **Default** | `0.4` |

**Purpose:** Weight of the SNR metric in the combined quality index. Increase for heavily noisy data with large inter-frame quality spread.

---

#### `reconstruction.quality.pyramid.score_scale`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | >0 |
| **Default** | `1.8` |

**Purpose:** Scales the combined local quality score before the sigmoid. Higher values increase per-pixel quality-map selectivity so sharper frames are favored more strongly; the map remains bounded to `[0,1]`.

---

#### `reconstruction.quality.pyramid.artifact_sigma`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | >0 |
| **Default** | `3.0` |

**Purpose:** MAD multiplier for artifact detection. Pixels whose local deviation exceeds `artifact_sigma * MAD` are flagged as artifacts and receive reduced quality weight.

- **Higher (e.g. 7–10):** More tolerant of outliers — more pixels receive normal weight
- **Lower (e.g. 3–4):** More aggressive artifact suppression

---

#### `reconstruction.quality.pyramid.max_artifact_fraction`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | >0 – 1 |
| **Default** | `0.25` |

**Purpose:** Artifact fraction per measurement window at which the local quality reaches 0. The artifact factor of the quality map falls linearly with the fraction of flagged pixels (above `artifact_sigma`) in the window and reaches 0 at this fraction; windows are not discarded outright.

- **Increase (e.g. 0.30–0.40):** more tolerant of satellite trails, cloud residues or registration errors
- **Decrease:** stronger reaction to such artifacts

---

#### Further `reconstruction.*` keys

| Key | Type | Default | Purpose |
|-----|------|---------|---------|
| `reconstruction.common_overlap_required_fraction` | number | `1.0` | Fraction of the accepted dense frame footprints (`ceil(fraction × N)` frames) that must cover a pixel for it to belong to the analysis area `COMMON_OVERLAP`; effective range `(0, 1]` (`0` passes the config check but aborts in the coverage computation). Migrated from `stacking.common_overlap_required_fraction`. |
| `reconstruction.delete_source_cache_after_run` | boolean | `false` | Deletes the source/normalization cache after a successful run (disk space). |
| `reconstruction.diagnostics.level` | enum | `summary` | Diagnostics verbosity: `summary`, `full`. |
| `reconstruction.drizzle.internal_scale` | integer | `2` | Internal working scale of the drizzle grid (`1` or `2`). |
| `reconstruction.drizzle.output_scale` | integer | `1` | Output raster; only `1` (native grid). The delivered forward drizzle v2 path stores on the native output grid; `2` is not implemented and is refused when the configuration is validated, instead of when the drizzle run is planned (`FDV2_PROD_OUTPUT_SCALE_UNSUPPORTED`). |
| `reconstruction.drizzle.kernel` | enum | `square` | Drizzle kernel; currently only `square`. |
| `reconstruction.drizzle.pixfrac` | number | `0.8` | Drop-shrink factor of contributions `(0, 1]`. |
| `reconstruction.drizzle.robust_passes` | integer | `2` | Robust reprojection passes `[1, 6]` (migrated from `clip_iterations`). |
| `reconstruction.drizzle.min_clip_contributors` | integer | `5` | Minimum contributors before sigma/MAD clipping activates. |
| `reconstruction.drizzle.full_frame_estimator` | boolean | `false` | Pilot + full-frame estimator: the hash-selected reservoir frames (at most 64) define the clip bounds, then every frame's folded candidate is tested against them and accumulated, so all frames determine the value. Runs on CPU and CUDA and reads quality maps for all frames; without CUDA, FORWARD_DRIZZLE is about 25 times slower (the run warns); needs wide symmetric clip bounds (about `clip_sigma_low` = `clip_sigma_high` = 5) and `reconstruction.multiband.enabled`. Schema default `false`; the shipped `tile_compile.yaml` sets `true` (with clip 5/5 since 2026-12-14; with 4/4, M42, IC434 and M31 had 9-13 % more pixel noise in the linear stack and 1.5-2.5 % less star flux). |
| `reconstruction.drizzle.chunk_rows` | integer | `0` | `0` = budgeted stripes (<=256 rows); `>0` is budget-checked. |
| `reconstruction.drizzle.chunk_halo_rows` | integer | `-1` | Compatibility field without effect on the result; exact footprint enumeration needs no output halo. Allowed are `-1` (automatic) or values `>= 1`; `0` is rejected by the config check. |
| `reconstruction.drizzle.memory_budget_mb` | integer | `0` | MiB; `0` inherits `runtime_limits.memory_budget`. |
| `reconstruction.clipping.clip_sigma_low` / `clip_sigma_high` | number | `3.0` / `3.0` | MAD sigma thresholds of the robust contribution control. |
| `reconstruction.clipping.shared_frame_rejection` | boolean | `false` | Runs on both the CPU and CUDA backends. Reconciles the per-channel independent sigma-clip decisions across R/G/B: rejects a candidate frame in a channel that would otherwise have kept it, if enough other channels independently rejected it (see `shared_frame_rejection_consensus`). Addresses CFA-driven chroma noise (anti-correlated clip decisions across channels, since R/G/B are sampled from disjoint sensor pixels). A frame seen as a candidate by only one channel is left exactly as that channel's own clip decided. |
| `reconstruction.clipping.shared_frame_rejection_consensus` | number | `0.5` | `(0, 1]`. Threshold on the rejecting fraction of the channels that saw a frame as a candidate: only when that fraction strictly exceeds it does `shared_frame_rejection` reject the frame in every one of those channels (affects only candidates the channel itself would have kept). `1.0` effectively disables the consensus revision (bit-identical to `shared_frame_rejection: false`). |
| `reconstruction.clipping.bimodal_veto` | boolean | `false` | Runs on both the CPU and CUDA backends. After the asymmetric median/MAD clip pass converges, checks the accepted set for a coherent second population the ordinary bound alone did not separate from the majority (e.g. a subset of frames with a small but real registration/tracking offset at this exact pixel) -- more likely with wide `clip_sigma_low`/`clip_sigma_high`, which are deliberately loosened to preserve genuine signal variance and so also admit a coherent minority more readily. If the largest gap between consecutive accepted values exceeds `bimodal_veto_gap_sigma` times the pass's own MAD and splits off a minority side of at least 2 candidates holding less than half the accepted weight, that minority is dropped. Also refreshes the full-frame estimator's frozen pilot bounds when it fires, so the rejected population's non-pilot frames are not re-admitted later. |
| `reconstruction.clipping.bimodal_veto_gap_sigma` | number | `2.5` | `> 0`. Multiple of the clip pass's MAD the largest accepted-value gap must exceed before `bimodal_veto` treats the split as a coherent second population rather than ordinary spread. Lower values fire more readily. |
| `reconstruction.coverage_gate.min_frames` | integer | `2` | Minimum number of valid registered frames in total (not per channel). |
| `reconstruction.coverage_gate.min_supported_fraction` | number | `0.995` | Minimum fraction of the analysis area that every channel must support with enough samples `(0, 1]`. |
| `reconstruction.coverage_gate.min_channel_n_eff_floor` | number | `3.0` | Absolute lower bound of the effective sample count (10th percentile) per channel; the applied bound is the maximum of this value and `min_channel_n_eff_fraction × N`. |
| `reconstruction.coverage_gate.min_channel_n_eff_fraction` | number | `0.15` | Relative lower bound of the effective sample count (10th percentile) per channel, as a fraction of the number `N` of valid frames; the maximum with `min_channel_n_eff_floor` applies. |
| `reconstruction.coverage_gate.min_analysis_pixels` | integer | `1024` | Minimum number of analyzable pixels of the analysis area; below it the gate fails (`insufficient_analysis_support`). |
| `reconstruction.coverage_gate.max_internal_hole_area_px` | integer | `0` | Maximum connected area without sample coverage inside the overlap; `0` demands gap-free coverage. |
| `reconstruction.multiband.enabled` | boolean | `true` | Multiband fusion. The only production path (forward drizzle v2) requires it: with `false` FORWARD_DRIZZLE aborts with `FORWARD_DRIZZLE_V2_REQUIRES_MULTIBAND`, and `drizzle.full_frame_estimator` is already rejected by the config check. Leave it on. |
| `reconstruction.multiband.levels` | integer | `3` | Band levels `[1, 4]`; `>=2` requires `quality.pyramid.scales >= 2`. |
| `reconstruction.multiband.alpha_cap` | number | `1.0` | Upper bound of the blend alpha `[0, 1]`. |
| `reconstruction.multiband.fine_quality_exponent` / `medium_quality_exponent` | number | `4.0` / `2.0` | Quality exponents of the fine/medium band weights. |
| `reconstruction.multiband.min_quality_separation` / `full_quality_separation` | number | `0.05` / `0.20` | Quality separation thresholds of the band fusion. |
| `reconstruction.multiband.min_effective_samples` / `full_effective_samples` | number | `8.0` / `24.0` | N_eff thresholds for minimal/full band usage. |
| `reconstruction.multiband_validation.fwhm_ratio_max` | number | `0.95` | `> 0`; multiband median FWHM must be `<= x *` raw. |
| `reconstruction.multiband_validation.p90_fwhm_ratio_max` | number | `1.0` | `> 0`; multiband p90 FWHM vs. raw. |
| `reconstruction.multiband_validation.tail_ratio_max` | number | `1.1` | `> 0`; multiband star-tail metric vs. raw. |
| `reconstruction.multiband_validation.elongation_ratio_max` | number | `1.08` | `> 0`; multiband star elongation vs. raw. |
| `reconstruction.multiband_validation.background_rms_ratio_max` | number | `1.05` | `> 0`; background RMS vs. `drizzle_uniform` (raw veto and multiband promotion gate). Raise it when the sampled "background" contains real faint structure (e.g. a field-filling galaxy) whose higher RMS is signal, not noise. |
| `reconstruction.multiband_validation.seam_ratio_max` | number | `1.05` | `> 0`; seam contrast vs. `drizzle_uniform` at the support boundary. |
| `reconstruction.multiband_validation.min_stars_fwhm` | integer | `20` | `>= 0`; matched stars required for the FWHM metric. |
| `reconstruction.multiband_validation.min_stars_p90_tail_elongation` | integer | `30` | `>= 0`; matched stars for p90/tail/elongation metrics. |
| `reconstruction.multiband_validation.max_fwhm_ci_relative_width` | number | `0.1` | `> 0`; veto when the bootstrap 95% CI of the FWHM ratio is wider than this relative width. |

Fail-closed gates: if one of the `coverage_gate.*` gates fails, the run
aborts before FORWARD_DRIZZLE with `FORWARD_STAGE_COVERAGE_GATE_FAILED`;
`FORWARD_DRIZZLE` and `MULTIBAND` also abort in a controlled way when
confidence gates are not met.
When a multiband-validation gate rejects a candidate the run keeps the
`drizzle_uniform` control instead of failing.

---

## 15. Debayer

There is no standalone `debayer` config key.

- `OSC`: the CFA forward-drizzle reconstruction always works on the raw CFA data and puts the contribution of each sensor pixel into its R, G or B channel; there is no demosaicing step before the prewarp any more (the former path with `registration.debayer_first` was removed with the CFA forward drizzle).
- `registration.debayer_first` today only decides whether the local refinement (`registration.smooth_local_refinement_enabled`) may run on OSC data (see §8).
- `MONO`: no demosaicing.

---

## 16. Astrometry

Astrometry solving settings.

### `astrometry.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Enables the ASTROMETRY phase: plate solving of the finished image after stacking, writes a WCS. PCC and the annotated preview need this WCS. The astrometric rescue in registration does not depend on it (see `registration.use_astrometry`). Without a configured path and without a found ASTAP, ASTROMETRY ends as skipped (`astap_not_found`) and the run continues without a WCS.

**Fallback behaviour:** ASTAP is tried first. If its quad matcher does not
produce a WCS, the runner performs an offline near-solve against the
Siril/Gaia DR3 catalogue already installed for PCC. The RGB stack must contain
`RA`, `DEC`, `FOCALLEN`, and either `XPIXSZ` or `YPIXSZ`. The fallback produces
a linear TAN/CD WCS only; it does not create SIP distortion terms. If the local
Gaia catalogue is unavailable or the star match is not robust, the existing
`solve_failed` behaviour is retained.

### `astrometry.astap_bin`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `""` |

**Purpose:** Path to the ASTAP CLI. Empty means: `astap_cli`/`astap` is searched in the ASTAP data directory, then in `PATH` (on Windows also in the install folders).

**Path check:** Configured (non-empty) paths are checked in the parameter window, at run start, and by the runner before the first phase. If the file does not exist, the runner searches as for an empty value (data directory, `PATH`). If an ASTAP with a star catalog is found there, it is used with a warning; otherwise a run with `astrometry.enabled=true` aborts.

### `astrometry.astap_data_dir`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `""` |

**Purpose:** Path to ASTAP data directory (empty = default path: `~/.local/share/tile_compile/astap`, Windows `%LOCALAPPDATA%\tile_compile\astap`).

**Path check:** Configured (non-empty) paths are checked in the parameter window, at run start, and by the runner before the first phase. A non-existent directory (e.g. from a config written on another computer) is treated like an empty value: if the default location or `PATH` provides ASTAP with a star catalog (`.290`/`.291`/`.1476`), it is used with a warning. Otherwise a run with `astrometry.enabled=true` aborts; with only `registration.use_astrometry` on, just the astrometric rescue is skipped (warning).

### `astrometry.search_radius`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | `1` to `360` |
| **Default** | `180` |

**Purpose:** Search radius in degrees that ASTAP (`-r`) searches around the start position (`180` = blind solve). Values outside 1–360 fail config validation.

---

## 17. BGE (Background Gradient Extraction)

**NEW in v3.3** - Optional background gradient extraction before PCC (Methodology v3.3 §6.3)

BGE removes large-scale background gradients (light pollution, moonlight, airglow) **before** photometric color calibration to avoid color bias from spectrally non-uniform gradients.

**Implementation note:** Only `bge.method: classic` uses tile-quality data derived from the reconstructed image for sample selection/weighting (without these tile data classic BGE is skipped):
- `type` + `star_count`: star-dense STAR tiles are conservatively excluded or down-weighted.
- `fwhm`: scales effective star-mask dilation per tile.
- `quality_score`: applied as an additional tile-sample reliability factor.

**Key BGE parameters:**
- `bge.method`: Engine selector `none|classic|autobge|auto` (default: `none`). Sole on/off switch -- `none` disables BGE. `auto` measures the background gradient first and only runs AutoBGE when the gradient exceeds `auto_detect.gradient_threshold`.
- `bge.tile_weight_lambda_structure`: Lambda in tile reliability weight `w_t = exp(-lambda * structure_score_t) * (1 - masked_fraction_t)` (range `> 0`, default `1.0`)
- `bge.sample_quantile`: Tile background quantile (range `(0, 0.5]`, default `0.20`)
- `bge.min_valid_sample_fraction_for_apply`: Minimum valid tile-sample fraction required per channel before BGE apply (range `(0, 1]`, default `0.30`)
- `bge.min_valid_samples_for_apply`: Minimum absolute valid tile-sample count required per channel before BGE apply (minimum `1`, default `96`)
- `bge.fit.method`: Surface fitting method - `rbf`, `poly`, `spline`, `bicubic`, `modeled_mask_mesh` (default `rbf`)
- `bge.fit.robust_loss`: Robust IRLS loss - `huber` or `tukey` (default `huber`)
- `bge.fit.huber_delta`: transition point δ of the robust IRLS weighting (default `1.5`), for `huber` and for `tukey` (there as the cut-off)
- `bge.fit.rbf_phi`: RBF kernel - `multiquadric`, `thinplate`, `gaussian` (default `multiquadric`); only with `fit.method: rbf` (`spline` always uses `thinplate`): `multiquadric` `φ(d;μ) = √(d² + μ²)`, `thinplate` `φ(d) = d² log(d)`, `gaussian` `φ(d;μ) = exp(-d²/(2μ²))`
- `bge.autotune.enabled`: Deterministic test-adjust-test autotune (default `false`); only with `bge.method: classic` and not with `fit.method: modeled_mask_mesh`
- `bge.autotune.strategy`: `conservative|extended` (default `conservative`)
- `bge.autotune.max_evals`: hard cap for tested candidates (minimum `1`, default `24`)
- `bge.autotune.holdout_fraction`: deterministic CV split fraction of the valid grid cells (not sample points) held back for validation (range `[0.05, 0.50]`, default `0.25`)
- `bge.autotune.alpha_flatness`: objective weight for flatness term (minimum `0`, default `0.25`)
- `bge.autotune.beta_roughness`: objective weight for roughness term (minimum `0`, default `0.10`)

All parameters from `bge.tile_weight_lambda_structure` down (except `bge.structure_thresh_percentile`) act only with `bge.method: classic`.

**Recommendation:** Use `bge.method: auto` as the general production default — it skips BGE on flat fields (no gradient → no color corruption) and runs AutoBGE with extended-source exclusion on fields with real gradients. Use `none` to unconditionally skip, or `autobge` to unconditionally run.

### `bge.method`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Values** | `none`, `classic`, `autobge`, `auto` |
| **Default** | `none` |

**Purpose:** Selects the BGE engine. `none` disables BGE, `classic` uses the existing grid/tile BGE implementation (`bge.grid.*`, `bge.fit.*`, optionally `bge.autotune.*`; without tile data of the reconstruction BGE is skipped), `autobge` selects the two-stage poly+RBF AutoBGE implementation, and `auto` programmatically detects the background gradient and only triggers AutoBGE when the gradient amplitude exceeds `bge.auto_detect.gradient_threshold` — with an automatically derived extended-source exclusion mask so galaxy disks and large nebulae are excluded from the BGE fit. This is the sole on/off switch for BGE.

> **Migration note:** `bge.enabled` (a legacy boolean mirror of this field) has been removed. It could silently disagree with `bge.method` -- e.g. `enabled: false` next to a stale `method: classic` still ran BGE, because `method` was always authoritative whenever present. A config that still sets `bge.enabled` now fails to load with a validation error naming `bge.method`. Replace `enabled: true` with `method: classic` (or `autobge`), and `enabled: false` with `method: none`.

### `bge.auto_detect.gradient_threshold`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `0.01 – 0.5` |
| **Default** | `0.05` |

**Purpose:** Minimum relative gradient amplitude to trigger AutoBGE when `bge.method: auto`. The G channel is split into 64-px blocks; a plane is fitted through the block medians of the darker 70 %, and its span over the image divided by the sky median is the gradient amplitude. Values below this skip BGE. Recommended 0.03–0.10; smaller = more sensitive, larger = more conservative.

### `bge.auto_detect.extended_source_sigma`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `1 – 6` |
| **Default** | `3.0` |

**Purpose:** Detection threshold for extended sources in the block-median grid. Blocks exceeding `sky_median + N × sky_sigma` are excluded from the AutoBGE sample set, so the poly/RBF fit uses only real sky pixels. Recommended 2.5–4.0.

### `bge.auto_detect.extended_source_dilate_px`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | `0 – 200` |
| **Default** | `50` |

**Purpose:** Morphological dilation (pixels at full resolution) applied to the detected extended-source exclusion mask. Provides a safety margin around galaxy halos and nebula edges. Recommended 30–80.

### `bge.autobge.num_sample_points`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | `0 – 3000` |
| **Default** | `0` |

**Note:** The range checks of the `bge.autobge.*` values run for every `bge.method`; an out-of-range value is rejected with `none`/`classic` as well.

**Purpose:** Number of AutoBGE sample points. `0` lets the implementation derive a deterministic image-size-based count (~1 point per 800 downsampled pixels, clamped to 200–3000). Higher values produce denser spatial sampling but increase runtime. Recommended: `0` (auto) for most cases, `800–1500` for large images with complex gradients.

### `bge.autobge.poly_degree`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | `1 – 6` |
| **Default** | `2` |

**Purpose:** Degree of the first-stage polynomial fit. `2` = quadratic (captures broad gradients), `3` = cubic (captures complex asymmetric gradients). Higher degrees risk overfitting to image structure. Recommended: `2` for most datasets, `3` only for very strong asymmetric gradients.

### `bge.autobge.rbf_smooth`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `0 – 10` |
| **Default** | `2.0` |

**Purpose:** Smoothing term of the RBF interpolation in the second AutoBGE stage, which models the residuals after the polynomial fit; it is added to the diagonal of the multiquadric matrix. `0` interpolates the sample values exactly, larger values give a smoother residual model that follows local gradients less.

### `bge.autobge.downsample_scale`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | `1 – 8` |
| **Default** | `4` |

**Purpose:** Integer downscaling factor for the working image used in AutoBGE sampling and fitting. `4` = 4x downsample (16x fewer pixels). Higher values speed up computation but reduce spatial resolution of the background model. Range `1–8`. Recommended: `4` for full-resolution images, `2` for small images.

### `bge.autobge.patch_size`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | odd, `3 – 101` |
| **Default** | `35` |

**Purpose:** Odd edge length of the square patch in which every AutoBGE sample point measures the background, in pixels of the downscaled working image (`downsample_scale`). Larger patches are more robust against noise and stars but average over more structure.

### `bge.autobge.patch_estimator`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `median`, `sigma_clipped_median` |
| **Default** | `"sigma_clipped_median"` |

**Purpose:** Local background estimator for each sample patch, for placing the points and for the fit. `median` = median of the positive pixels. `sigma_clipped_median` = drops in a single pass all pixels outside median ± 3 sigma (from the MAD) and takes the median of the rest; more robust with many stars or cosmic rays.

### `bge.autobge.stretch_mode`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `none`, `linear`, `mtf` |
| **Default** | `"linear"` |

**Purpose:** Working-space transform used only for AutoBGE sampling/fitting; the model is then converted back to the original values. `none` works on the raw values. `linear` scales each channel linearly between the 1st and 99th percentile and is the conservative default because the later HyperMetric Stretch phase runs independently and BGE should preserve the additive linear-image contract. `mtf` is intended only for AutoBGE parity/experiments.

### `bge.autobge.stretch_target_median`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `0.01 – 0.99` |
| **Default** | `0.25` |

**Purpose:** Target median for the working-space stretch (only used when `stretch_mode=mtf`; no effect with `linear` and `none`). The median of each channel is stretched to this value in the working image before sample points are searched; higher values lift faint areas more.

### `bge.autobge.border_margin`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | `0 – 250` |
| **Default** | `10` |

**Purpose:** Border strip in pixels of the downscaled working image (`downsample_scale`) in which no AutoBGE sample points lie. Border pixels often contain stacking artifacts or vignetting. Increase for strong edge effects.

### `bge.autobge.bright_exclusion_fraction`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `0.01 – 0.99` |
| **Default** | `0.2` |

**Purpose:** Fraction of the brightest valid pixels of the working image on which no AutoBGE sample point may lie (`0.2` = the brightest 20 %). Higher values keep nebulae and galaxies out of the model more reliably but leave less sky to sample.

### `bge.autobge.gradient_descent_max_iters`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `1` |
| **Default** | `100` |

**Purpose:** Maximum steps in which each sample point moves to its darkest neighbour pixel until no neighbour is darker; it moves at most about half the point spacing from its start. Higher values find darker background spots but increase runtime. Range `1–500`. Recommended: `100`.

### `bge.autobge.random_seed`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Default** | `42` |

**Purpose:** Random seed for deterministic sample-point generation. Same seed + same image = identical results. Change to get alternative sample placements for comparison.

### `bge.autobge.normalize_between_stages`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** When true, the residual image after the polynomial stage is shifted by the difference of the patch medians at the sample points (working image minus residual). This keeps the residuals positive so the RBF stage finds enough valid sample points (values ≤ 0 are dropped in sampling). The shift is constant and does not change the shape of the model. Recommended: `true`.

### `bge.autobge.apply_guards`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** When true, AutoBGE compares per channel the background spread and the coarse plane slope before and after the correction, and the color spread of the background. If the spread or the color spread gets worse, the image stays unchanged; a worse slope discards the correction only when it does not at the same time align the background levels of the channels. With `false` every successfully fitted model is applied without this check. Recommended: `true`.

### `bge.autobge.mono_mode`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `rgb_duplicate`, `disabled` |
| **Default** | `"rgb_duplicate"` |

**Purpose:** Handling of mono images; AutoBGE detects a mono image by R, G and B being equal pixel by pixel. `rgb_duplicate` fits the model once on that channel and subtracts it from R, G and B; the image stays mono. `disabled` skips AutoBGE for mono images, the image stays uncorrected. Color images are not affected.

### `bge.autobge.user_sample_points`

| Property | Value |
|----------|-------|
| **Type** | array |
| **Default** | `[]` |

**Purpose:** Manual AutoBGE sample points in normalized image coordinates, each `[x, y]` or `{x, y}` with `x`, `y` in `[0, 1]`. They are always kept in the random selection and count towards `num_sample_points`, so the model honours chosen background locations. Coordinates outside `[0, 1]` are already rejected when the configuration is loaded; points inside the sampling mask (areas without data, `exclusion_polygons`, bright structure by `structure_thresh_percentile`, with `auto` extended objects) are dropped. Used only with `autobge` and `auto`. Empty = automatic sample points only.

### `bge.autobge.exclusion_polygons`

| Property | Value |
|----------|-------|
| **Type** | array of polygons |
| **Default** | `[]` |

**Purpose:** Manual exclusion areas for the AutoBGE sampling in normalized image coordinates. Each polygon is a list of points `[x, y]` or `{x, y}` with `x`, `y` in `[0, 1]`; a polygon with fewer than 3 points is rejected by the validation (with every `bge.method`). Used only with `autobge` and `auto`. Pixels inside a polygon give no background samples (e.g. extended nebulosity the automatic mask misses). The model itself is still applied to the whole image.

### `bge.tile_weight_lambda_structure`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `> 0` |
| **Default** | `1.0` |

**Purpose:** Only with `bge.method: classic`. Lambda in tile reliability weight `w_t = exp(-lambda * structure_score_t) * (1 - masked_fraction_t)`. Higher values down-weight structure-rich tiles more aggressively. Recommended: `1.0` for moderate fields, `2.0+` for dense nebulosity.

### `bge.sample_quantile`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `(0, 0.5]` |
| **Default** | `0.20` |

**Purpose:** Only with `bge.method: classic` and `sample_estimator: quantile`. Tile background quantile used to estimate robust background samples. Lower values (`0.10–0.15`) are more conservative, resistant to nebula contamination. `0.50` = median, suitable for heavily masked fields. Range `(0, 0.5]`.

### `bge.sample_estimator`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `quantile`, `sigma_clipped_median`, `sextractor_mode`, `biweight` |
| **Default** | `"quantile"` |

**Purpose:** Only with `bge.method: classic`. Estimator for a tile's background value.

- **`quantile`**: quantile `bge.sample_quantile` of the tile pixels (previous behaviour).
- **`sigma_clipped_median`**: median after sigma clipping.
- **`sextractor_mode`**: mode `2.5 · median − 1.5 · mean` after sigma clipping; if it differs from the median by more than 30 %, the median is used.
- **`biweight`**: biweight location.

With `bge.autotune.enabled: true` the configured estimator is compared with `quantile` and `sextractor_mode`, with `strategy: extended` with all four.

### `bge.min_sample_bg_value`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `>= 0` |
| **Default** | `1.0` |

**Purpose:** Only with `bge.method: classic`. Lower bound for tile background samples. Samples below it (e.g. nearly empty borders or artifacts) enter neither the global outlier test nor the cell aggregation.

### `bge.structure_thresh_percentile`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `0 – 1` |
| **Default** | `0.65` |

**Purpose:** Structure-threshold percentile, used by both engines. In classic BGE, the pixels of each tile whose local gradient lies above this percentile are dropped (pixel by pixel, not whole tiles); autotune tests values from `0.80`. In AutoBGE (`autobge`, `auto`), pixels whose brightness (luma) lies above this percentile get no sample points (`0.65` = the brightest 35 %). Lower values exclude more and protect better against nebulosity but leave fewer samples.

### `bge.min_tiles_per_cell`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `1` |
| **Default** | `3` |

**Purpose:** Only with `bge.method: classic`. Minimum number of valid tile samples required per BGE grid cell. Cells with fewer valid tiles trigger the `insufficient_cell_strategy`. Recommended: `3`.

### `bge.mask.star_dilate_px`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `0` |
| **Default** | `4` |

**Purpose:** Only with `bge.method: classic`. Star-mask dilation radius in pixels. Expands the exclusion zone around detected stars to prevent star halos from contaminating background samples; when the tile's FWHM is known, `round(0.25 × FWHM)` is added, at most 8 px. Recommended: `4–6` for typical seeing, `8–12` for wide-field with bright stars.

### `bge.mask.sat_dilate_px`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `0` |
| **Default** | `4` |

**Purpose:** Only with `bge.method: classic`. Saturation-mask dilation radius in pixels. Expands the exclusion zone around saturated pixels/cores. Recommended: `4–6`, increase for sensors with strong blooming.

### `bge.grid.N_g`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `1` |
| **Default** | `32` |

**Purpose:** Only with `bge.method: classic`. Target BGE grid density: cell size `G = max(2 × tile size, G_min_px, min(W,H) / N_g)`, capped at `G_max_fraction × min(W,H)`, but never below `max(2 × tile size, G_min_px)`. Higher values create finer grids for better gradient capture but require more samples per cell. Recommended: `32–36` for typical DSO images, `48+` for wide-field.

### `bge.grid.G_min_px`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `1` |
| **Default** | `64` |

**Purpose:** Only with `bge.method: classic`. Minimum pixel size of a BGE grid cell; takes precedence over the upper bound from `G_max_fraction`. Prevents cells from becoming too small on large images. Recommended: `56–64`.

### `bge.grid.G_max_fraction`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `(0, 1]` |
| **Default** | `0.25` |

**Purpose:** Only with `bge.method: classic`. Upper bound for grid-cell size as a fraction of `min(W,H)`. Prevents cells from becoming too large on small images; if the bound lies below `max(2 × tile size, G_min_px)`, that lower bound applies. Recommended: `0.25`.

### `bge.grid.insufficient_cell_strategy`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `discard`, `nearest`, `radius_expand` |
| **Default** | `"discard"` |

**Purpose:** Only with `bge.method: classic`. Strategy for grid cells with fewer than `min_tiles_per_cell` samples.

- **`discard`**: the cell is excluded from the fit (conservative; the model interpolates there).
- **`nearest`**: takes value and weight of the nearest valid cell.
- **`radius_expand`**: collects samples from rings of growing radius around the cell until `min_tiles_per_cell` is reached and takes their median.

`nearest` and `radius_expand` fill gaps (e.g. at the image border) but can carry values into areas without data of their own.

### `bge.fit.method`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `rbf`, `poly`, `spline`, `bicubic`, `modeled_mask_mesh` |
| **Default** | `"rbf"` |

**Purpose:** Only with `bge.method: classic`. Surface fitting method for the background model. `rbf` = Radial Basis Functions with IRLS (flexible, recommended for most gradients). `poly` = robust polynomial (order 2–3, broad smooth gradients, faster). `spline` = thin-plate RBF with λ ≥ 1e-4. `bicubic` = bicubic interpolation of the cell values without a fit. `modeled_mask_mesh` = segmentation- and mask-based mesh sky fit with bright-source modelling (recommended for large nebulae/foreground such as M31/M42).

### `bge.fit.irls_max_iterations`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `1` |
| **Default** | `10` |

**Purpose:** Only with `bge.method: classic`. Maximum IRLS (Iteratively Reweighted Least Squares) iterations. Higher values allow better convergence but increase runtime. Recommended: `10`.

### `bge.fit.irls_tolerance`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | `> 0` |
| **Default** | `1e-4` |

**Purpose:** Only with `bge.method: classic`. Convergence tolerance for IRLS: iteration stops when the coefficients change by at most `irls_tolerance` times their size. Recommended: `1e-4`.

### `bge.fit.polynomial_order`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Values** | `2`, `3` |
| **Default** | `2` |

**Purpose:** Polynomial order (only with `bge.method: classic` and `fit.method=poly`, and for the polynomial candidate of the autotune with `rbf`). `2` = quadratic (broad gradients, safe default). `3` = cubic (complex asymmetric gradients, higher overfitting risk). Recommended: `2`. The values `2`, `3` exist only in the schema; `config.cpp` does not check the value.

### `bge.fit.rbf_mu_factor`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | `> 0` |
| **Default** | `1.0` |

**Purpose:** Only with `bge.method: classic`. RBF shape parameter `μ = rbf_mu_factor × G` (grid spacing), only for the kernels `multiquadric` and `gaussian` (`thinplate` does not use μ). Controls the width of the basis functions. Higher values produce smoother surfaces. Recommended: `1.0–1.5`.

### `bge.fit.rbf_lambda`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | `> 0` |
| **Default** | `1e-6` |

**Purpose:** Start value of the RBF regularization λ, only with `fit.method` `rbf` or `spline` (there at least `1e-4`) and `bge.method: classic`. λ divided by the cell weight is added to the diagonal of the RBF matrix. The fit tries λ, 3λ, … up to 243λ (limited to 1e-8 to 0.1) and picks the largest λ whose error at the cells stays below max(0.15, 0.2 × spread of the cell values), otherwise the one with the smallest error.

### `bge.fit.rbf_epsilon`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | `> 0` |
| **Default** | `1e-10` |

**Purpose:** Only with `bge.method: classic`. Small offset in the thin-plate kernel: it computes `(d+ε)²·log(d+ε)` so the kernel stays finite at d = 0 (avoids log(0)). Only for the `thinplate` kernel (so also with `fit.method: spline`); `multiquadric` and `gaussian` do not use it. The default practically always fits.

### `bge.min_valid_sample_fraction_for_apply`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Range** | `(0.0, 1.0]` |
| **Default** | `0.30` |

**Purpose:** Only with `bge.method: classic`. Per-channel safety gate. If `valid_tile_samples / total_tile_samples` falls below this fraction, BGE is skipped for that channel. Prevents poor-quality correction from sparse sampling. Recommended: `0.25–0.30`.

### `bge.min_valid_samples_for_apply`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Minimum** | `1` |
| **Default** | `96` |

**Purpose:** Only with `bge.method: classic`. Absolute per-channel safety gate. If fewer than this many valid robust tile samples are available, BGE is skipped for that channel. Recommended: `96`.

### `bge.fit.robust_loss`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `huber`, `tukey` |
| **Default** | `"huber"` |

**Purpose:** Only with `bge.method: classic` (fits `rbf`, `spline`, `poly`). Robust loss function for IRLS fitting. `huber` gives residuals up to `huber_delta` full weight and larger ones the weight δ/|r| (moderate outlier rejection). `tukey` weights with (1 − (r/δ)²)² and gives residuals above `huber_delta` weight 0 (aggressive). Recommended: `huber`.

### `bge.fit.huber_delta`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | `> 0` |
| **Default** | `1.5` |

**Purpose:** Only with `bge.method: classic`. Transition point δ of the robust IRLS weighting, for `huber` and for `tukey` (there as the cut-off). The residual is the deviation of the cell value from the model in image units (not in sigma), so the effect depends on the data scale. Smaller δ = more outlier rejection, larger values bring the fit closer to least squares.

---

## 18. PCC

Photometric Color Calibration settings.

**Implementation note:** PCC reads no tile metrics; the former tile-based per-star weighting (v3.3.6) no longer exists in the single-method pipeline. Only `bge.method: classic` uses tile data of the reconstruction.

**Flow:** PCC runs after ASTROMETRY and BGE and needs a WCS. If `pcc.enabled` is off or there is no WCS, PCC is skipped and a `chroma_denoise` with `apply_stage: post_pcc` does not run. Whether HYPERMETRIC_STRETCH runs without a successful PCC is decided by `hypermetric_stretch.require_successful_pcc`.

### `pcc.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Enable/disable photometric color calibration. The aperture photometry of the stars in the stacked image is compared with catalog colors (Gaia/APASS); this gives channel gains for R and B relative to G. PCC needs a valid WCS (`astrometry.enabled`); without a WCS the phase ends as `skipped` (`no_wcs`), and `hypermetric_stretch.require_successful_pcc` decides whether the run fails.

**Note, defaults:** With the C++ defaults (`hypermetric_stretch.enabled: true`, `hypermetric_stretch.require_successful_pcc: true`, `pcc.enabled: false`, `astrometry.enabled: false`) an OSC run completes, but without PCC and without HMS: HYPERMETRIC_STRETCH is skipped with `reason: pcc_not_successful`, `pcc_reason: disabled`, and the output stays linear. For a calibrated, stretched image turn on `astrometry.enabled` and `pcc.enabled`; if PCC is on and fails (no WCS, no catalog stars, fit failed), the run fails with `require_successful_pcc: true`. With `require_successful_pcc: false` HMS stretches the uncalibrated RGB instead.

### `pcc.source`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `auto`, `siril`, `vizier_gaia`, `vizier_apass` |
| **Default** | `"auto"` |

**Purpose:** Source catalog/provider for PCC. `auto` first tries the local Siril Gaia catalog (`siril_catalog_dir`, otherwise Siril's default path), then VizieR Gaia DR3 online and finally VizieR APASS DR9. `siril` uses only the local catalog; `vizier_gaia` and `vizier_apass` query only that online service. The value is not validated: an unknown value acts like `auto`.

### `pcc.mag_limit`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `14.0` |

**Purpose:** Faint magnitude limit for PCC catalog star matching. Higher values include fainter stars. CAUTION: for small sensors or dense star fields, mag_limit > 15 can include stars below detection threshold. Range 1–22 (schema only; `config.cpp` does not check it). Recommended: 14.

### `pcc.mag_bright_limit`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `6.0` |

**Purpose:** Bright magnitude limit for PCC catalog star matching. Stars brighter than this are excluded (saturated stars give unreliable photometry). Range 0–15 (schema only; `config.cpp` does not check it). Recommended: 6.

### `pcc.aperture_radius_px`, `pcc.annulus_inner_px`, `pcc.annulus_outer_px`

| Key | Type | Default |
|-----|------|---------|
| `pcc.aperture_radius_px` | number | `8.0` |
| `pcc.annulus_inner_px` | number | `12.0` |
| `pcc.annulus_outer_px` | number | `18.0` |

**Purpose:** Aperture/annulus geometry for star photometry. `aperture_radius_px` is the photometric aperture radius, `annulus_inner_px` and `annulus_outer_px` define the sky annulus for local background estimation. Used when `radii_mode=fixed`.

### `pcc.min_stars`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Default** | `10` |

**Purpose:** Minimum number of matched catalog stars required for PCC to proceed. Below this, PCC is skipped. Range >= 3. Recommended: 10.

### `pcc.sigma_clip`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `2.5` |

**Purpose:** Sigma clipping threshold for PCC outlier rejection. Stars with residuals > sigma_clip × std are rejected. Range > 0. Recommended: 2.5.

### `pcc.background_model`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `median`, `plane` |
| **Default** | `"plane"` |

**Purpose:** Local sky-annulus background model for stellar photometry (`plane` recommended under gradients, fallback to `median` if plane fit fails).

### `pcc.max_condition_number`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | `>= 1.0` |
| **Default** | `3.0` |

**Purpose:** Upper bound for PCC matrix condition number; rejects numerically unstable solutions.

### `pcc.max_residual_rms`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | `> 0` |
| **Default** | `0.35` |

**Purpose:** Upper bound for robust fit residual RMS; rejects noisy/unstable PCC fits.

### `pcc.radii_mode`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Values** | `fixed`, `auto_fwhm` |
| **Default** | `"auto_fwhm"` |

**Purpose:** Radius handling mode. `auto_fwhm` derives aperture/annulus radii from seeing FWHM using the multipliers below.

### `pcc.aperture_fwhm_mult`, `pcc.annulus_inner_fwhm_mult`, `pcc.annulus_outer_fwhm_mult`, `pcc.min_aperture_px`

| Key | Type | Default |
|-----|------|---------|
| `pcc.aperture_fwhm_mult` | number (>0) | `1.8` |
| `pcc.annulus_inner_fwhm_mult` | number (>0) | `3.0` |
| `pcc.annulus_outer_fwhm_mult` | number (>0) | `5.0` |
| `pcc.min_aperture_px` | number (>0) | `4.0` |

**Purpose:** Parameters for FWHM-adaptive PCC radii (v3.3.6 §6.4.2), only with `radii_mode: auto_fwhm`:

- aperture radius = max(`min_aperture_px`, `aperture_fwhm_mult` · FWHM)
- inner annulus radius = max(aperture radius + 1, `annulus_inner_fwhm_mult` · FWHM)
- outer annulus radius = max(inner radius + 2, `annulus_outer_fwhm_mult` · FWHM)

### `pcc.siril_catalog_dir`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `""` |

**Purpose:** Local Siril Gaia catalog path for `pcc.source` `siril` and `auto` (empty = default path). The annotated preview (section 21) also reads its stars from there.

**Path check:** Configured (non-empty) paths are checked in the parameter window, at run start, and by the runner before the first phase. If the path holds no Siril Gaia catalog, the default location is used when it has one (warning). Otherwise `pcc.source: auto` queries VizieR online (warning, needs internet); `pcc.source: siril` aborts the run.

### `pcc.background_neutralization_mode`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `auto` |
| **Allowed Values** | `always`, `auto`, `off` |

**Purpose:** Controls post-PCC background neutralization independently of `chroma_strength` and matrix type. `always` forces neutral background offsets, `off` preserves the per-channel backgrounds, and `auto` fully neutralizes a spatially coherent global color cast while attenuating or skipping correction for locally varying nebulosity or field structure. Diagonal PCC gains are applied around each channel background and therefore do not neutralize it implicitly.

### `pcc.highlight_protection`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `auto` |
| **Allowed values** | `auto`, `off` |

**Purpose:** Protects saturated cores after the PCC apply. Pixels at the sensor's white level carry no colour: one channel is clipped (usually green first) while the others are still rising, and the PCC gains turn them into a colour cast, e.g. a magenta core (Canon M42: R x1.31, B x1.56 on a clipped G). `auto` finds the white level in the PCC input as a plateau near the top of each channel's histogram (top 1 %, 400 logarithmic bins; a bin with at least 30 pixels and 8x the median of the bins below it). At least two channels must agree within 3 %; a channel without a plateau of its own takes their median. When only one channel has a plateau, it holds for all channels if at least one other channel reaches it: at least 5 pixels within 3 % below the level and none more than 3 % above it (in a stack of shifted frames small clips often pile up in one channel only; M45: G plateau at 4061, R and B with maxima of 4086 and 4113). Pixels whose input reaches `highlight_knee` of the white level in any channel (5x5 maximum, then 5x5 mean, so that the transition lies outside the clipped area and does not flicker at its edge) are blended towards the colour `highlight_color` at the same Rec.709 luminance. A channel plateau with more pixels above it (above 1.02x the level) than on it (within 1 %) does not count: a clip has hardly anything above it. Without a plateau (no clipping, or a single channel that no other reaches) nothing changes. All pixels below the knee stay bit-identical, and so does `outputs/stacked_rgb.fits` before PCC. `off` disables the protection. The `PCC` phase reports `highlight_protection` (`off`, `no_white_level`, `applied`), `white_level`, `white_level_plateau_pixels` (pixels within 1 % of the level), `white_level_channels_reaching` (with a single plateau, the channels that reach it), `highlight_pixels` and `highlight_neutral_pixels`.

**Note:** The true colour of a clipped core cannot be measured. `ring` continues the measured colour of the unclipped surroundings (interpolation from neighbours, like a raw converter's highlight reconstruction); `neutral` sets grey. The protection is an optional post-PCC step in the sense of the methodology (feature-gated) and can be changed afterwards with a PCC resume.

### `pcc.highlight_knee`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `0.85` |
| **Range** | (0.5, 0.99) |

**Purpose:** Fraction of the white level at which `pcc.highlight_protection = auto` starts. The blend weight rises as a smoothstep from 0 at the knee to 1 at the white level (fully neutral). Lower values pull the transition further into the star's halo; higher values leave partly saturated pixels coloured.

### `pcc.highlight_color`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `ring` |
| **Allowed values** | `ring`, `neutral` |

**Purpose:** Target colour of `pcc.highlight_protection` above the knee. `ring` takes the chroma (R/Y, G/Y, B/Y after the PCC apply) of the unclipped pixels around the area, averaged in the smallest window (radius 4, 16, 64 or 256 pixels) in which they make up at least 5 %; a star keeps its colour, a nebula core that of the surrounding nebula. Pixels without such neighbours become neutral. `neutral` blends towards grey at the same luminance.

### `pcc.saturation_rule`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `percentile` |
| **Allowed values** | `percentile`, `white_level` |

**Purpose:** Which stars the PCC fit leaves out as saturated. A star is left out when the 3x3 maximum at its position reaches the threshold in at least one channel. `percentile` sets the threshold to 99.5 % of the channel's 99.9th percentile of the positive pixels. That number follows star density and nebulosity rather than saturation: in the measured stacks it lay between 0.4 % (M66) and 85 % (Canon) of the white level, and in star-poor fields it removes most bright stars. `white_level` sets it to `pcc.saturation_white_fraction` of the sensor's white level W.

**Where W comes from:** the value at which the raw lights clip, for each colour channel, minus the median of what calibration subtracted (master dark, and bias if used), in ADU. If PCC works on the BGE result, the background BGE removed (95th percentile per channel) is subtracted as well. Every step must be proven:

- All lights must have been taken alike: the same `INSTRUME`, `GAIN`, `OFFSET`, exposure and `BITPIX` in the run's record, as far as the headers name them. A header without such a key is not noticed.
- Up to 5 lights from the whole session are read (at least 3 must still be there). Each must match the SHA-256 the run recorded; a changed one ends the check.
- In each channel the highest values of these lights must agree within 0.2 %, and pixels must be piled up on them (within 0.1 %) with few in the 1 % below. On the end of a converter's range (2^n - 1 for 10 to 16 bits, also shifted into a wider word) 8 pixels in all lights together are enough, at least 4 times as many as below. On any other value it takes 100 pixels and 10 times as many as below.
- A channel whose stars do not reach the end of the converter's range takes it from a channel that does, unless its own pixels pile up below that end (8 pixels and 4 times as many as in the 1 % below): that is a clip of its own, and if it is too weak to be proven, or differs from light to light, the `percentile` rule applies. Without such a channel every channel needs a clip of its own.
- The level subtracted by calibration comes from the run's calibration record. Older runs without it are read from their explicit master dark, if that file is the recorded one: by its SHA-256, or where none was recorded by size and modification time. A dark that was copied or restored with a new time therefore counts as changed.
- At most 1 % of the frames may clip below the threshold at the stack's photometric scale. Long exposures among short ones do.

**Not applicable:** with a flat field (the white level then differs from pixel to pixel), with MONO or RGB input, in the standalone preprocessing, and in runs whose lights or master dark are gone or changed. In all these cases the `percentile` rule applies. The PCC event then has `saturation.rule = percentile` and the reason in `saturation.fallback_reason`, and a warning is logged. `tile_compile_cli pcc-run` has no run to read: it uses `white_level` only with a `--white-level` in the units of the image.

**Output:** the PCC event (`logs/run_events.jsonl`) holds `saturation` with the rule asked for and applied, thresholds per channel, `stars_rejected`, and for `white_level` the white level per channel and its evidence.

**Which one:** `percentile` is the default because the benefit of `white_level` is shown only for a star-poor field: in a recalculation on existing stacks the colour error of M66 fell from 6.1 to 3.6 % (R/G) and from 6.9 to 3.7 % (B/G); star-rich fields changed little. `white_level` lets in bright stars. If their cores were damaged by an earlier step, they shift the gains (seen on one M31 run made with an old cosmetic correction). The rule can be changed afterwards with a PCC resume. Without switching it on, the result stays bit-identical.

### `pcc.saturation_white_fraction`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `0.70` |
| **Range** | [0.30, 0.95] |

**Purpose:** Fraction of the white level from which `pcc.saturation_rule = white_level` leaves a star out. 0.50 and 0.70 selected nearly the same stars in all measured stacks; above 0.90 no margin to the visible onset of saturation is left. Without effect with `percentile`.

### `pcc.chroma_strength`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `1.0` |

**Purpose:** Scales the fitted channel gains towards 1: applied gain = `1 + chroma_strength · (gain − 1)`. Values below 1 leave part of the original color cast. Background neutralization (`background_neutralization_mode`) is independent of it.

### `pcc.k_max`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Default** | `3.2` |

**Purpose:** Upper bound of the PCC gains for R and B relative to the green channel; prevents extreme over-correction, e.g. with few or poorly measured stars. A capped gain leaves part of the color cast. Values below 1 act as 1. Independently of it, `max_condition_number` rejects fits whose gains differ too strongly.

---

## 19. HyperMetric Stretch

VeraLux HyperMetric Stretch (HMS) is an optional final RGB stretch phase after PCC. It reads the PCC RGB result and writes `outputs/stacked_rgb_hms.fits` by default. Without a successful PCC (PCC off or failed, or no WCS) `require_successful_pcc` decides whether HMS is skipped (output stays linear) or stretches the uncalibrated RGB.

**Note:** `hypermetric_stretch.enabled` defaults to `true`, `pcc.enabled` and `astrometry.enabled` to `false`. An OSC run with plain C++ defaults therefore ends without HMS (HYPERMETRIC_STRETCH `skipped`, `reason: pcc_not_successful`, `pcc_reason: disabled`); the run does not abort (see `pcc.enabled`).

| Key | Type | Default | Constraint |
|-----|------|---------|------------|
| `hypermetric_stretch.enabled` | boolean | `true` | |
| `hypermetric_stretch.require_successful_pcc` | boolean | `true` | |
| `hypermetric_stretch.mode` | string | `ready_to_use` | `ready_to_use`, `scientific` |
| `hypermetric_stretch.sensor_profile` | string | `rec709` | |
| `hypermetric_stretch.fallback_profile` | string | `rec709` | |
| `hypermetric_stretch.adaptive_anchor` | boolean | `true` | |
| `hypermetric_stretch.params_from_pre_denoise` | boolean | `true` | |
| `hypermetric_stretch.target_bg` | number | `0.15` | 0.05 - 0.50 |
| `hypermetric_stretch.protect_b` | number | `6.0` | >= 0.1 |
| `hypermetric_stretch.convergence_power` | number | `3.5` | 1.0 - 10.0 |
| `hypermetric_stretch.log_d_mode` | string | `auto` | `auto`, `fixed` |
| `hypermetric_stretch.fixed_log_d` | number | `2.0` | 0 - 7 |
| `hypermetric_stretch.fixed_color_strategy` | number | `0.0` | -1 - 1 |
| `hypermetric_stretch.color_grip` | number | `1.0` | 0 - 1 |
| `hypermetric_stretch.shadow_convergence` | number | `0.0` | >= 0 |
| `hypermetric_stretch.linear_expansion` | number | `0.0` | 0 - 1 |
| `hypermetric_stretch.highlight_ceiling_percentile` | number | `100.0` | 90 - 100 |
| `hypermetric_stretch.color_cast_correction.enabled` | boolean | `false` | Adaptive average-neutral green-cast correction after HMS (off by default). |
| `hypermetric_stretch.color_cast_correction.max_amount` | number | `1.0` | Upper limit of the automatic strength, (0, 1]. |
| `hypermetric_stretch.color_cast_correction.target_ratio` | number | `1.0` | Median G/((R+B)/2) on object pixels the correction aims for, (0.5, 1.5]. |
| `hypermetric_stretch.color_cast_correction.min_excess` | number | `1.02` | No change if the measured ratio is at or below this value, [1, 2] (protects green/teal objects). |
| `hypermetric_stretch.color_cast_correction.brightness_bins` | integer | `8` | Brightness classes of the object pixels, [1, 32]; the strength is chosen per class and interpolated over the pixel brightness (1 = one global strength). |
| `hypermetric_stretch.color_cast_correction.neutralize_sky` | boolean | `false` | Also shift G so the sky is neutral: `G += (sky R + sky B)/2 - sky G` (skipped above 25 % offset). |
| `hypermetric_stretch.color_cast_correction.object_sigma` | number | `3.0` | Object pixels: blurred luminance above sky + k sigma, (0, 50]; brightest 1 % excluded. |
| `hypermetric_stretch.local_contrast.enabled` | boolean | `false` | Local contrast ("clarity") on the stretched luma: lifts mid/large-scale detail that the global tone curve compresses while lifting the background to `target_bg`. |
| `hypermetric_stretch.local_contrast.radius_px` | number | `40` | Radius of the detail scale in pixels, (0, 256]. |
| `hypermetric_stretch.local_contrast.strength` | number | `0.6` | Strength of the boost, [0, 3]. |
| `hypermetric_stretch.local_contrast.local_noise_shrink` | boolean | `false` | Before the boost, soft-shrinks the detail of under-covered areas by their excess noise over the core: `t = detail_noise_k · sigma_d,core · sqrt(max(s² − 1, 0))`, with `s` from the coverage map (`outputs/effective_support.fits`, else from the local sky noise of the linear image before denoising). `sigma_d,core` is the robust noise of the detail on core sky pixels (`u >= 0.85`, outside nebulae, at most 3 sigma above the sky). In the fully covered core (`s = 1`) the result stays bit-identical; at under-covered edges amplified noise is not boosted further, strong real detail stays. `phase_end` reports `local_noise_shrink`, `support_source` and `detail_noise_core`. |
| `hypermetric_stretch.local_contrast.detail_noise_k` | number | `1.0` | Multiple of the excess noise that `local_noise_shrink` takes off the detail, (0, 10]. |
| `hypermetric_stretch.local_contrast.protect_highlights` | boolean | `true` | Soft-limits the brightening part to the headroom below white, `h = 1 − max(R,G,B)`: `d' = h·(1 − e^(−d/h))`. Small boosts stay nearly unchanged, a large one approaches the clip instead of crossing it; darkening is not limited. Without it a bright nebula core and the stars in it burn out: on M42 (2026-12-17) 0.121 % of the pixels were above 0.98 instead of 0.010 % without local contrast, with the protection 0.062 % at 98 % of the nebula contrast gain. Default: `true` (there was no protection before 2026-12-17). |
| `hypermetric_stretch.write_channels` | boolean | `false` | |
| `hypermetric_stretch.output_rgb` | string | `stacked_rgb_hms.fits` | non-empty |

`ready_to_use` follows the VeraLux GUI default with output scaling to `target_bg` and final soft clip; only there do `highlight_ceiling_percentile` and `local_contrast` act, and `color_grip`/`shadow_convergence` are derived from `fixed_color_strategy`. `scientific` is not linear: it applies the same hyperbolic stretch but skips the ready-to-use final scaling (output scaling, local contrast, soft clip), uses `color_grip` and `shadow_convergence` directly and allows `linear_expansion`.

**Key meanings:**

- `require_successful_pcc`: decides what HMS does when PCC did not run or did not succeed (`pcc_reason`: `disabled`, `no_wcs`, `no_catalog_stars`, `fit_failed`). `true` (default) skips HMS (HYPERMETRIC_STRETCH `skipped`, `reason: pcc_not_successful` with `pcc_reason`) and the output stays linear; a disabled PCC leaves the downstream successful, an enabled PCC that fails fails the run. `false` stretches the uncalibrated RGB (`input_stage: without_pcc:<pcc_reason>` in the phase end), and a PCC failure is not fatal. The separate preprocessing path (`tile_compile_runner preprocess`) always skips HMS without a successful PCC. A resume of historical runs can start HMS directly with existing PCC artifacts (`outputs/stacked_rgb_pcc.fits`) via `--from-phase HYPERMETRIC_STRETCH`.
- `sensor_profile` / `fallback_profile`: luminance weights with which VeraLux forms the luminance for anchor, log D and stretch from R, G and B. `fallback_profile` is evaluated only with `sensor_profile: auto` (accepted for compatibility, not in the schema enum). An unknown name in `sensor_profile` silently falls back to `rec709`, not to `fallback_profile`; an unknown name in `fallback_profile` likewise. The phase reports the chosen profile in `profile` and `profile_source`.
- `adaptive_anchor`: adaptive VeraLux anchor from the luminance histogram; with `false` the statistical anchor from the 0.5 % percentile of the channels is used.
- `target_bg`: target background for auto log D and the ready-to-use output scaling.
- `protect_b` / `convergence_power`: VeraLux stretches the luminance with `(asinh(D·x + b) − asinh(b)) / (asinh(D + b) − asinh(b))`, `D = 10^logD`. `protect_b` is the `b` of this curve: it shifts the stretch away from the shadows and spares stars and bright areas; with `log_d_mode: auto` log D is solved for `protect_b` and `target_bg`. `convergence_power` controls the color convergence to white: after the stretch the color ratios of each pixel are mixed towards white with the weight `k = L^convergence_power` (L = stretched luminance); larger values keep colors further into the bright areas.
- `fixed_color_strategy`: only in `ready_to_use`; there the value `s` replaces `color_grip` and `shadow_convergence`: `s > 0` gives `color_grip = 1 − 0.6·s` (more per-channel stretch, less color preservation everywhere), `s < 0` gives `shadow_convergence = 3·|s|` with `color_grip = 1` (per-channel stretch mainly in the shadows). The default `0` matches the Python slider default and keeps the color ratios fully. No effect in `scientific`.
- `color_grip`, `shadow_convergence`, `linear_expansion`: only in `scientific`. `color_grip` mixes the color-preserving result (weight `color_grip`) with the per-channel stretch (weight `1 − color_grip`). `shadow_convergence` multiplies `color_grip` per pixel by `L^shadow_convergence`: dark pixels go to the per-channel stretch, bright ones keep their color ratios; higher values extend the effect into the midtones, `0` switches it off. `linear_expansion` stretches the luminance linearly after the stretch so that the 0.001 percentile falls on 0 and the 99.999 percentile on 1, and mixes it in with this fraction.
- `output_rgb`: file name of the stretched RGB output (not a color space): a relative name lies under `outputs/` of the run directory, an absolute path is used as is; empty is not allowed. `write_channels: true` also writes `hms_R.fit`, `hms_G.fit`, `hms_B.fit` to `outputs/`.

**`highlight_ceiling_percentile`:** in `ready_to_use`, `adaptive_output_scaling` computes the final contrast scale as `min(contrast_scale, physical_scale)`, where `physical_scale` by default (`100`) is chosen so the **true brightest real pixel** never exceeds 1.0. On a target with one very bright, compact highlight (e.g. a nebula core), this caps the contrast of the **entire** frame far below what the rest of the image could otherwise use — on a real M42 run this left `physical_scale` at only ~0.6% of `contrast_scale`, even though `black_clip_percent`/`white_clip_percent` both stayed exactly `0.0`. A lower value (e.g. `99.9`) replaces the exact max pixel with a percentile, deliberately clipping a small, bounded fraction of the brightest pixels in exchange for materially more contrast in stars/highlight regions. Important: this only moves the top ~1-2% of the tone range — the median/background stays pinned exactly at `target_bg` (the final MTF match anchors it there regardless of the ceiling value). To also brighten the dark/mid-tone body (sky, faint nebulosity), raise `target_bg` as well — both levers are independent and additive, not alternatives.

The default is the explicit `rec709` profile. Concrete VeraLux profile names can be set directly. `auto` remains accepted for compatibility and uses `fallback_profile`, but it is no longer recommended as the default. The sensor profiles are defined in `tile_compile_cpp/src/image/hypermetric_stretch.cpp` in `profiles()`. Profile matching is normalized, so case, spaces, and punctuation are tolerated; the recommended YAML values are:

| YAML value | R | G | B |
|------------|---|---|---|
| `rec709` | 0.2126 | 0.7152 | 0.0722 |
| `Rec.709 (Recommended)` | 0.2126 | 0.7152 | 0.0722 |
| `Sony IMX571 (ASI2600/QHY268)` | 0.2944 | 0.5021 | 0.2035 |
| `Sony IMX455 (ASI6200/QHY600)` | 0.2987 | 0.5001 | 0.2013 |
| `Sony IMX410 (ASI2400)` | 0.3015 | 0.5050 | 0.1935 |
| `Sony IMX269 (Altair/ToupTek)` | 0.3040 | 0.5010 | 0.1950 |
| `Sony IMX294 (ASI294)` | 0.3068 | 0.5008 | 0.1925 |
| `Sony IMX533 (ASI533)` | 0.2910 | 0.5072 | 0.2018 |
| `Sony IMX676 (ASI676)` | 0.2880 | 0.5100 | 0.2020 |
| `Sony IMX585 (ASI585) - STARVIS 2` | 0.3431 | 0.4822 | 0.1747 |
| `Sony IMX662 (ASI662) - STARVIS 2` | 0.3430 | 0.4821 | 0.1749 |
| `Sony IMX678 (ASI678) - STARVIS 2` | 0.3426 | 0.4825 | 0.1750 |
| `Sony IMX415 (DWARF II)` | 0.2703 | 0.5405 | 0.1892 |
| `Sony IMX462 (ASI462)` | 0.3333 | 0.4866 | 0.1801 |
| `Sony IMX715 (ASI715)` | 0.3410 | 0.4840 | 0.1750 |
| `Sony IMX482 (ASI482)` | 0.3150 | 0.4950 | 0.1900 |
| `Sony IMX183 (ASI183)` | 0.2967 | 0.4983 | 0.2050 |
| `Sony IMX178 (ASI178)` | 0.2346 | 0.5206 | 0.2448 |
| `Sony IMX224 (ASI224)` | 0.3402 | 0.4765 | 0.1833 |
| `Canon EOS (Modern - 60D/600D/500D)` | 0.2600 | 0.5200 | 0.2200 |
| `Canon EOS (Legacy - 300D/40D/20D)` | 0.2450 | 0.5350 | 0.2200 |
| `Nikon DSLR (Modern - D5100/D7200)` | 0.2650 | 0.5100 | 0.2250 |
| `Nikon DSLR (Legacy - D3/D300/D90)` | 0.2500 | 0.5300 | 0.2200 |
| `Fujifilm X-Trans 5 HR` | 0.2800 | 0.5100 | 0.2100 |
| `Panasonic MN34230 (ASI1600)` | 0.2650 | 0.5250 | 0.2100 |
| `ZWO Seestar S50` | 0.3333 | 0.4866 | 0.1801 |
| `ZWO Seestar S30` | 0.2928 | 0.5053 | 0.2019 |
| `Narrowband HOO` | 0.5000 | 0.2500 | 0.2500 |
| `Narrowband SHO` | 0.3333 | 0.3400 | 0.3267 |

---

## 20. Stacking

In the forward-drizzle pipeline the classic stacking step is a
pass-through: the reconstructed image comes from FORWARD_DRIZZLE/MULTIBAND;
no stack methods, sigma clips or cluster weightings are executed anymore.
In the main run the static defect map (`stacking.static_defect_map.*`) and
the per-frame cosmetic correction (`stacking.per_frame_cosmetic_correction`)
of this block act, both in NORMALIZATION before normalization.

### `stacking.per_frame_cosmetic_correction`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `false` |

**Purpose:** Sigma-based hot-pixel correction **per frame before the warp**: in every frame, single pixels more than `per_frame_cosmetic_correction_sigma` robust sigma above the median (OSC per Bayer position) are replaced from their surroundings.

**Star protection (OSC):** The same-colour neighbours lie 2 px away; a sharp, undersampled star has little light left there, so its core would look like a hot pixel. A real hot pixel stands alone, a star also lights its direct neighbours of the other colours. If two or more of these 8 neighbours (each relative to the median of its Bayer plane and to the local level of the 5×5 ring) lie above max(3 σ, 20 % of the candidate's excess), the pixel is kept. Before v0.6.2 this protection was missing: on M31 (DWARF, 645 × 10 s) the brightest pixel of about half the stars in a single frame was replaced, about 15 % of the star flux was lost, and the stars in the stack were more than half again as wide (half-maximum width 2.8 → 4.4 px, annotation 4.67 → 5.35 px). Isolated hot pixels are still replaced.

**Main run:** In NORMALIZATION, after the static defect map and before normalization (CFA-aware for OSC); the result goes into the normalized-frame cache and so into everything read from it. The value is part of the sampling plan's defect identity; a resume with a changed value (or a changed sigma while it is on) is refused with `PER_FRAME_COSMETIC_REQUIRES_NORMALIZATION`, a new run from NORMALIZATION is needed.

**Preprocessing:** The separate preprocessing pipeline (`tile_compile_runner preprocess`, section 23) applies it in its own prewarp. For fixed hot and cold pixels also use `stacking.static_defect_map`.

---

### `stacking.per_frame_cosmetic_correction_sigma`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | >0 |
| **Default** | `5.0` |

**Purpose:** MAD-sigma threshold for `stacking.per_frame_cosmetic_correction`; acts only when that is on (in the main run and in `tile_compile_runner preprocess`). Lower values correct more pixels and can hit faint stars.

**Recommendation:** `5.0` (often suitable for OSC/Seestar/DWARF).

---

### `stacking.static_defect_map.*`

| Parameter | Type | Default | Range |
|-----------|------|---------|-------|
| `enabled` | boolean | `false` | – |
| `sigma_threshold` | number | `3.8` | > 0 |
| `min_presence_fraction` | number | `0.60` | (0, 1] |
| `isolation_ratio_min` | number | `4.0` | >= 1 |
| `isolation_ratio_slow_drift` | number | `8.0` | >= `isolation_ratio_min` |
| `min_drift_px` | number | `2.0` | > 0 |
| `min_frames` | integer | `8` | >= 3 |
| `max_probe_frames` | integer | `32` | `min_frames` to 255 |
| `max_defect_fraction` | number | `0.005` | (0, 0.25] |
| `max_defect_density` | number | `0.25` | (0, 1] |
| `correct_cold` | boolean | `true` | – |

**Purpose:** A static defect map in CFA sensor space. Before normalization up
to `max_probe_frames` pilot frames are read; for each pixel the residual
against its same-Bayer-parity neighbours (MONO: the 3x3 ring) is measured in
units of the robust parity noise, and its median over the frames is taken. A
pixel is listed as a defect when that median exceeds `sigma_threshold`
(against the noise floor of the median), it stands out in at least
`min_presence_fraction` of the frames, and it is clearly stronger than its
neighbours (`isolation_ratio_min`; `isolation_ratio_slow_drift` where the
drift is small). Where the drift between pilot frames stays below
`min_drift_px`, no hot pixels are searched for, since stars stand at the same
place there. Cold pixels are listed only with `correct_cold`, and never when
their surroundings look like dust.

Listed pixels are replaced in every frame right after reading by the median
of their unlisted same-parity neighbours. The list is capped at
`max_defect_fraction` of the pixels (the strongest stay); if a 32x32 block is
denser than `max_defect_density`, or more than four times
`max_defect_fraction` of the pixels stand out, the map is discarded (veto)
and nothing is corrected. Result and reasons are written to
`artifacts/static_defect_map.json` (the list in `static_defect_map.bin`);
`defect_map_hash` enters the sampling plan and the normalization cache. A
resume with a changed map is refused
(`STATIC_DEFECT_MAP_REQUIRES_NORMALIZATION`). Fewer than `min_frames` pilot
frames, RGB input or a frame over `runtime_limits.memory_budget` give a
`skipped_*` status without correction.

**Recommendation:** Turn it on when fixed single pixels are visible; it
catches hot and cold pixels fixed across the frames, the per-frame cosmetic
correction (`stacking.per_frame_cosmetic_correction`) outliers per frame.

---

## 21. Annotation

Annotated preview of the final image: `outputs/annotated_preview.jpg`, written at the end of `HYPERMETRIC_STRETCH` from the stretched RGB. It marks deep-sky objects (Messier, NGC, IC, Sh2) with their catalog diameter, the brightest stars with name and magnitude, and the faintest stars detected and verified against Gaia; beside the image a panel lists object, instrument, focal length, pixel size, frames (stacked of scanned), pixel scale, image size, field, centre (RA/Dec), rotation, background, noise sigma, FWHM, position check, the faintest verified star, PCC and highlight protection. Measurements come from the linear image before the stretch (luminance, 64 px background blocks, FWHM from second moments of stars with S/N > 30); the faintest stars only from the area every frame covers.

Every star shown is verified. A brightest star is listed only when the image has its core at the catalog position: the 3x3-smoothed image there is at least 10 sigma above the background and at least half the highest value within 12 px (a saturated core is a noisy plateau without a clean maximum); otherwise it is skipped and counted as `bright_unconfirmed`. A faint star is a detection (flux of the 9x9 box minus the level of the ring out to 13x13, S/N >= 5 against the flux noise measured on sky positions, which in a drizzled stack is about twice sigma times sqrt of the pixel count, because its noise is correlated) whose centroid lies within 2 px of a Gaia star and whose measured magnitude (zero point from stars with S/N >= 20 and G >= 9) agrees with the catalog within max(0.75, 3 x the zero point's scatter): a noise peak on a catalog star too faint to be seen fails. The same test on the inverted image of M42 and M45 verified no star. The panel shows the position check (rms of catalog minus centroid over the stars with S/N >= 20) and the faintest verified star; it shows no star count.

Needs a WCS (astrometry) and an RGB run (mono runs skip the RGB downstream phases and with them this step); without a WCS the step reports `no_wcs` and writes nothing. Gaia stars come from the local Siril Gaia catalog (`pcc.siril_catalog_dir`). That catalog ends at about G 15 and lacks stars brighter than about G 5.4, so the brightest stars also come from Siril's named-star list (V magnitudes) and the panel marks a faintest star at the catalog's end as `(catalog limit)`. Object and star names are read from Siril's installed catalogue (derived from OpenNGC; tile_compile ships no copy); without Siril the preview shows the Gaia stars and the panel only. The step never changes a FITS output and never fails the run: every problem is a status. The `HYPERMETRIC_STRETCH` phase reports `annotation` (status, output, noise, FWHM, position check, zero point, verified stars, unconfirmed bright stars, faintest verified magnitude, number of objects); `artifacts/annotation.json` adds the marked stars and objects. A resume from `HYPERMETRIC_STRETCH` (or earlier downstream phases) may change this section.

### `annotation.enabled`

| Property | Value |
|----------|-------|
| **Type** | boolean |
| **Default** | `true` |

**Purpose:** Writes the annotated preview. `false` skips it (the phase reports `off`).

### `annotation.output`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `annotated_preview.jpg` |

**Purpose:** File name of the JPEG; relative names are under `outputs/`. Must end in `.jpg`.

### `annotation.max_width`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | 800 - 8000 |
| **Default** | `2400` |
| **Units** | px |

**Purpose:** Width of the image part of the JPEG; larger images are reduced (the panel adds 36 % of it for a landscape image, 50 % for a portrait one).

### `annotation.bright_stars`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | 0 - 50 |
| **Default** | `12` |

**Purpose:** Number of brightest stars marked with name and magnitude.

### `annotation.faint_stars`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Range** | 0 - 50 |
| **Default** | `8` |

**Purpose:** Number of faintest verified stars marked with their Gaia G magnitude (position within 2 px and brightness consistent with the catalog).

### `annotation.object_catalog_dir`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `""` |

**Purpose:** Directory with Siril's catalogue CSVs (`messier.csv`, `ngc.csv`, `ic.csv`, `sh2.csv`, `stars.csv`). Empty: Siril's installation (Linux `/usr/share/siril/catalogue`, Flatpak, macOS `Siril.app`, Windows `Program Files\Siril`).

---

## 22. Runtime Limits

Runtime and resource limits.

### `runtime_limits.parallel_workers`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Default** | `4` |

**Purpose:** Maximum number of parallel worker threads for the parallel steps (among them registration, photometric scale, forward drizzle on the CPU).

**Note:** The value is an upper bound: per step the runner uses at most as many workers as there are CPU cores and tasks, and throttles I/O-heavy steps depending on the frame size. `runtime_limits.memory_budget` does not cap the number of workers.

### `runtime_limits.memory_budget`

| Property | Value |
|----------|-------|
| **Type** | integer |
| **Default** | `512` |
| **Units** | MiB |

**Purpose:** Memory budget in MiB for memory-intensive steps: start value of the memory plan of the forward-drizzle reconstruction (default for `reconstruction.drizzle.memory_budget_mb` when that is 0) and limit of the buffers of `calibration.sensor_pattern` and `stacking.static_defect_map`. It does not cap the number of workers. The separate preprocessing runner (section 23) uses it to size its frame batches.

**Autogrow:** The configured value is a starting point, not a hard ceiling. When the planned working set (e.g. retained registration proxies, source images, stripe scratch) does not fit, the memory planner raises the effective budget in 1 GiB steps while free RAM remains (capped at ~80% of currently available memory). Each increase is logged as a run warning. If the working set still does not fit at the headroom cap, the run keeps failing closed with `DRIZZLE_MEMORY_BUDGET`.

### `runtime_limits.hard_abort_hours`

| Property | Value |
|----------|-------|
| **Type** | number |
| **Minimum** | `> 0` |
| **Default** | `6.0` |

**Purpose:** Hard upper runtime limit in hours. There is no `0` for "no limit": validation requires a value > 0; there is no upper bound.

**Runtime behavior:** Checked after major phase boundaries in the main run and
resume path. Exceeding the limit aborts the run with
`runtime_limit_exceeded`.

### `runtime_limits.acceleration_backend`

| Property | Value |
|----------|-------|
| **Type** | string (enum) |
| **Default** | `auto` |
| **Valid values** | `auto`, `cpu`, `opencv_cuda`, `opencv_opencl`, `opencl`, `cuda`, `metal` |

**Purpose:** GPU acceleration backend. There are two accelerated phases: PREWARP (through OpenCV) and FORWARD_DRIZZLE (through the project's own CUDA kernel); all other phases always run on the CPU.

**Options:**
- `auto` (default): per phase, `cuda`, `opencv_cuda`, `opencv_opencl` and `cpu` are tried in this order; the first backend that the phase supports and the machine offers is taken.
- `opencv_cuda`: NVIDIA CUDA through OpenCV, PREWARP only (requires CUDA-enabled OpenCV build and NVIDIA GPU).
- `opencv_opencl` / `opencl` (the same choice): OpenCL through OpenCV, PREWARP only (requires OpenCL-enabled OpenCV build; works with AMD Radeon, Intel iGPU, NVIDIA GPUs).
- `cpu`: Disables GPU acceleration entirely.
- `cuda`: the project's own CUDA kernel, FORWARD_DRIZZLE only (requires a build with CUDA).
- `metal`: Metal backend for Apple Silicon, FORWARD_DRIZZLE only (requires a build with Metal). It computes in float32: results agree with the CPU within a tolerance, not bit for bit as with `cuda`; for mono data at `pixfrac: 1` single pixels can differ more because rounding decides the weighted median there. `auto` does not pick `metal`. Without a Metal build the choice falls back to the CPU (`metal_backend_not_built`); a device error restarts the phase on the CPU. A resume that switches between `metal` and another backend discards the existing bands and recomputes FORWARD_DRIZZLE.

**Hardware compatibility:**
- **NVIDIA GPUs:** Both `opencv_cuda` (recommended for best performance) and `opencv_opencl` work.
- **AMD GPUs (Radeon RX 470/480/570/580/590, Vega, RDNA):** Use `opencv_opencl` or `auto`.
- **Intel integrated GPUs:** Use `opencv_opencl` or `auto`.

**Build requirements:**
- CUDA backend: OpenCV built with `WITH_CUDA=ON` and modules `opencv2/core/cuda.hpp`, `opencv2/cudawarping.hpp`, `opencv2/cudaarithm.hpp`.
- OpenCL backend: OpenCV built with `WITH_OPENCL=ON` and module `opencv2/core/ocl.hpp`.

**Note:** A fixed backend that is missing (OpenCV modules, build or hardware) or that the phase does not support falls back to the CPU for that phase (reason in the log).

---

## 23. Raw Stack / Preprocessing {#raw-stack-preprocessing}

Raw Stack is a separate preprocessing process and is not part of the normal `tile_compile.yaml` main pipeline. Its configuration is used through the preprocessing API and the Raw Stack parameter editor:

- `GET /api/tools/preprocessing/defaults`
- `GET /api/tools/preprocessing/parameters`
- `PATCH /api/tools/preprocessing/parameters`
- `POST /api/tools/preprocessing/check`
- `POST /api/tools/preprocessing/run`

The process shares code and algorithms with Tile-Compile but does not appear in the normal Run Studio or the normal Parameter Studio.

### `preprocessing.mode`

| Property | Value |
|----------|-------|
| **Type** | string |
| **Default** | `linear_prestack` |
| **Values** | `linear_prestack` |

**Purpose:** Enables the classic linear pre-stack path without tile grid generation, tile reconstruction, synthetic frames, or state clustering.

### Input and CFA/Mono

| Parameter | Type | Default | Purpose |
|-----------|------|---------|---------|
| `lights_dir` | string | `""` | Light/raw input directory; in the GUI this is handled by the same controls as `Input & Scan`. |
| `lights_pattern` | string | `*` | File names of the lights as glob patterns, several with `;` between them, e.g. `light_*.fits;*.fit`; case matters. `*` takes all FITS files; other files never count. When none matches, the run stops in INPUT_SCAN. |
| `bias_dir`, `darks_dir`, `flats_dir`, `darkflats_dir` | string | `""` | Calibration directories. They act only with `calibration.use_<type>` on, `darkflats_dir` with `use_flat`. |
| `input_mode` | string | `auto` | `auto`, `cfa_osc`, `mono`. |
| `raw_formats` | string | `tile_compile` | Uses the same raw/FITS input scope as Tile-Compile. |
| `bayer_pattern` | string | `auto` | Header-derived Bayer pattern or explicit `RGGB`, `GBRG`, `GRBG`, `BGGR`. |
| `cfa_mode` | string | `tile_compile` | CFA/OSC handling through Tile-Compile logic. |
| `mono_mode` | string | `auto` | Mono path without forced RGB/Bayer assumptions. |
| `registration_reference` | string | `best_quality` | Reference frame selection. |

### `calibration.*`

| Parameter | Type | Default |
|-----------|------|---------|
| `calibration.use_bias` | boolean | `false` |
| `calibration.use_dark` | boolean | `false` |
| `calibration.use_flat` | boolean | `false` |
| `calibration.bias_use_master`, `dark_use_master`, `flat_use_master`, `darkflat_use_master` | boolean | `false` |
| `calibration.dark_auto_select` | boolean | `true` |
| `calibration.dark_scale` | boolean | `false` |
| `calibration.dark_match_use_temp` | boolean | `false` |
| `calibration.dark_match_exposure_tolerance_percent` | number | `8.0` |
| `calibration.dark_match_temp_tolerance_c` | number | `3.0` |
| `calibration.bias_master`, `dark_master`, `flat_master`, `darkflat_master` | string | `""` |
| `calibration.pattern` | string | `*.fit;*.fits;*.fts;*.fit.fz;*.fits.fz;*.fts.fz` |

These defaults come from the preprocessing contract (`web_backend_cpp/src/services/preprocessing_service.cpp`, `tile_compile_cpp/include/tile_compile/preprocessing/contract.hpp`) and deliberately differ from the main run in the dark tolerances: Raw Stack uses `8.0` % / `3.0` °C, `tile_compile.yaml` and `configuration.hpp` use `5.0` % / `2.0` °C (section 5). `calibration.sensor_pattern.*` is not part of the preprocessing contract; only `tile_compile_runner reconstruct` applies it (section 5).

### Quality and Stacking

| Parameter | Type | Default | Values |
|-----------|------|---------|--------|
| `quality_filter.mode` | string | `auto` | `auto`, `strict`, `relaxed`, `off` |
| `quality_filter.min_stars` | integer | `30` | >= 0 |
| `quality_filter.max_fwhm_sigma` | number | `2.0` | > 0 |
| `quality_filter.max_eccentricity` | number | `0.65` | 0 - 1 |
| `quality_filter.min_correlation` | number | `0.75` | 0 - 1 |
| `quality_filter.manual_overrides` | object | `{}` | Optional frame overrides by index or filename, e.g. `"0": {"include": false}`. |
| `rejection.method` | string | `sigma` | `sigma`, `median`, `winsor` |
| `rejection.low`, `rejection.high` | number | `3.0` | > 0 |
| `stacking.normalization` | string | `addscale` | `addscale`, `background`, `median`, `none` |
| `stacking.weighting` | string | `quality` | `quality`, `uniform` |
| `stacking.per_frame_cosmetic_correction` | boolean | `false` | Hot-pixel correction per frame before PREWARP; acts here and in the main run (in NORMALIZATION, section 20) |
| `stacking.per_frame_cosmetic_correction_sigma` | number | `5.0` | > 0 |

### Postprocess and HMS

| Parameter | Type | Default |
|-----------|------|---------|
| `postprocess.astrometry` | boolean | `true` |
| `postprocess.bge` | boolean | `true` |
| `postprocess.pcc` | boolean | `true` |
| `postprocess.hypermetric_stretch` | boolean | `true` |

HMS is enabled by default. Its detailed parameters match the normal Tile-Compile HMS contract and are only editable in the Raw Stack parameter editor:

| Parameter | Type | Default |
|-----------|------|---------|
| `hypermetric_stretch.require_successful_pcc` | boolean | `true` |
| `hypermetric_stretch.mode` | string | `ready_to_use` |
| `hypermetric_stretch.sensor_profile` | string | `rec709` |
| `hypermetric_stretch.fallback_profile` | string | `rec709` |
| `hypermetric_stretch.adaptive_anchor` | boolean | `true` |
| `hypermetric_stretch.params_from_pre_denoise` | boolean | `true` |
| `hypermetric_stretch.target_bg` | number | `0.15` |
| `hypermetric_stretch.protect_b` | number | `6.0` |
| `hypermetric_stretch.convergence_power` | number | `3.5` |
| `hypermetric_stretch.log_d_mode` | string | `auto` |
| `hypermetric_stretch.fixed_log_d` | number | `2.0` |
| `hypermetric_stretch.fixed_color_strategy` | number | `0.0` |
| `hypermetric_stretch.color_grip` | number | `1.0` |
| `hypermetric_stretch.shadow_convergence` | number | `0.0` |
| `hypermetric_stretch.linear_expansion` | number | `0.0` |
| `hypermetric_stretch.highlight_ceiling_percentile` | number | `100.0` |
| `hypermetric_stretch.local_contrast.enabled` | boolean | `false` |
| `hypermetric_stretch.local_contrast.radius_px` | number | `40` |
| `hypermetric_stretch.local_contrast.strength` | number | `0.6` |
| `hypermetric_stretch.local_contrast.local_noise_shrink` | boolean | `false` |
| `hypermetric_stretch.local_contrast.detail_noise_k` | number | `1.0` |
| `hypermetric_stretch.local_contrast.protect_highlights` | boolean | `true` |
| `hypermetric_stretch.write_channels` | boolean | `false` |
| `hypermetric_stretch.output_rgb` | string | `stacked_rgb_hms.fits` |

A raw stack has no coverage map: here `local_noise_shrink` takes the noise scale from the local sky noise of the linear HMS input (`support_source: local_sky_noise` in `hms_diagnostics.json`).

### Report

| Parameter | Type | Default |
|-----------|------|---------|
| `report.detailed` | boolean | `true` |
| `report.formats` | list | `[json, markdown, html]` |

Raw Stack writes report data under `artifacts/preprocess/`:

- `preprocessing_report.json`
- `preprocessing_report.md`
- `preprocessing_report.html`
- `frame_quality.csv`
- `rejected_frames.txt`
- `events.jsonl`
- `artifacts_manifest.json`

## Appendix A — Functional details for all options

This appendix provides a compact but explicit **runtime behavior** description for every configuration key.

### A.1 Pipeline / Output / Data

- `output.registered_dir`: target folder (under `runs/<run_id>/`) for registered frame outputs.
- `output.write_registered_frames`: writes per-frame registered FITS (`frame_NNNN.fits`, default off); increases IO and disk usage significantly.
- `data.image_width`, `data.image_height`: fallback values, used only when the FITS header gives no size.
- `data.color_mode`: fallback acquisition mode without a color hint in the header; runtime detection wins (warning on mismatch); `RGB` is rejected by SCAN_INPUT.
- `data.bayer_pattern`: CFA layout for OSC processing, only when the header names none; unknown values act like `auto`.

### A.2 Linearity / Calibration

- `linearity.enabled`: enables linearity diagnostics in scan/early validation.
- `linearity.max_frames`: sample size for linearity checks (tradeoff speed vs certainty).
- `linearity.min_overall_linearity`: minimum share of linear frames in the sample; below it a warning (no abort) and `below_min_overall_linearity` in the linearity artifact.
- `linearity.strictness`: threshold preset for robust distribution and clipping diagnostics.
- `calibration.use_bias`, `use_dark`, `use_flat`: activate master-frame correction stages.
- `calibration.bias_use_master`, `dark_use_master`, `flat_use_master`: order of the sources (master first, otherwise directory first; the other one is the fallback).
- `calibration.dark_auto_select`: automatic dark selection by gain, exposure (and optional temperature); without a match all darks.
- `calibration.dark_scale`: scales the master dark to the strength its hot pixels have in the lights (for a dark from another day or temperature); reconstruction only.
- `calibration.dark_match_exposure_tolerance_percent`: allowed exposure mismatch for dark matching.
- `calibration.dark_match_use_temp`: toggles temperature-aware dark matching.
- `calibration.dark_match_temp_tolerance_c`: allowed temperature mismatch when temp matching is active.
- `calibration.bias_dir`, `darks_dir`, `flats_dir`: source folders for calibration frame discovery.
- `calibration.bias_master`, `dark_master`, `flat_master`: explicit master calibration file paths.
- `calibration.pattern`: file glob for calibration frame loading.
- `calibration.sensor_pattern.*`: measures the sensor-fixed pattern from the lights (per time segment) and removes it before registration against walking noise; guarded by a motion and a gain test.

### A.3 Normalization / Registration / Dithering

- `normalization.enabled`: mandatory; `false` makes the pipeline abort.
- `normalization.mode`: estimate of the subtracted level (masked background median vs median of all pixels).
- `normalization.per_channel`: per-channel (OSC) normalization preserving channel balance.
- `registration.engine`: first stage of the cascade; then AKAZE, Robust Phase+ECC, identity.
- `registration.enable_star_pair_fallback`: enables/disables the extra non-normative star-pair stage after triangle matching.
- `registration.allow_rotation`: permits rotational components in global warps (required for Alt/Az).
- `registration.star_topk`: number of strongest stars used by star-based engines.
- `registration.star_min_inliers`: minimum accepted inlier correspondences.
- `registration.star_inlier_tol_px`: geometric tolerance for inlier acceptance.
- `registration.star_dist_bin_px`: distance histogram quantization of the star-pair stage.
- `registration.reject_outliers`: enables robust rejection of implausible warps after matching.
- `registration.reject_cc_min_abs`: absolute NCC floor in outlier logic.
- `registration.reject_shift_px_min`: absolute shift floor for shift-outlier rejection.
- `registration.model_prediction_max_residual_px`: limit for the median star residual of model-predicted warps; above it, or unmeasurable, the frame is dropped.
- `registration.reject_shift_median_multiplier`: relative shift threshold scale from median shift.
- `registration.reject_scale_min`, `reject_scale_max`: accepted similarity scale band.
- `registration.debayer_first`: OSC — allows the local refinement; no demosaicing step any more.
- `dithering.enabled`: enables dither diagnostics output in registration artifacts.
- `dithering.min_shift_px`: minimum shift relative to the reference frame to count as dither.

### A.4 Chroma denoise


- `chroma_denoise.enabled`: enables chroma-focused denoise (OSC path). Default: `false` (opt-in).
- `chroma_denoise.mode`: activation mode (`off` | `manual` | `auto`). Default: `manual` (controlled by `enabled`; `off` disables regardless of `enabled`). `auto` ignores `enabled` and scales `blend.amount` with the **chroma noise excess**: the measured `chroma_sigma / luma_sigma` ratio (high-pass sigma on valid pixels) divided by the ratio independent noise with the measured per-channel sigmas would give in this `color_space`. Excess `1` = independent channel noise, `< 1` = noise shared by the channels (little color noise), `> 1` = extra color noise (e.g. anti-correlated R/B noise from demosaicing). The excess depends neither on `color_space` nor on the per-channel gains (PCC) nor on the noise amplitude; since the stretch carries color relative to luminance, this ratio sets how visible color noise is. The sigma is a pixel-scale high-pass: large-scale color mottling (15-40 px) is not seen by the measurement. The JSON records `measured_chroma_to_luma_ratio`, `expected_chroma_to_luma_ratio`, `chroma_noise_excess`, `auto_mode_scale` and, on a skip, `skip_reason`.
- `chroma_denoise.auto_min_excess`: chroma noise excess at or below which `auto` skips the pass (`skip_reason: chroma_noise_below_threshold`, image unchanged). Dimensionless, `>= 0`. Default: `0.5` - provisional, not yet calibrated on a set of runs.
- `chroma_denoise.auto_full_excess`: chroma noise excess at or above which `auto` applies the full `blend.amount`; linear in between (`> auto_min_excess`). Default: `1.0` (independent channel noise gets full strength) - provisional, not yet calibrated.
- `chroma_denoise.adaptation_reference_excess`: chroma noise excess at which the wavelet threshold, bilateral range and blend stay as configured. `adaptation = clamp(excess / adaptation_reference_excess, 0.8, 1.4)`: wavelet threshold x adaptation, bilateral range x sqrt(adaptation), blend x adaptation (at most 1). Applies in `manual` and `auto`. `> 0`. Default: `1.0` (independent channel noise = configured strength). Replaces `adaptation_reference_ratio` (renamed on load), which read the raw ratio: independent channel noise gives about 1.9 there in `ycbcr_linear`, so nearly every run ran at 1.4. **Effect on results:** runs with ordinary noise (excess around 1) now run at 1.0 instead of 1.4 - with the defaults, blend 0.85 instead of 1.0 and wavelet threshold 2.5 instead of 3.5. JSON: `adaptation`.
- `chroma_denoise.preserve_luminance`: the luminance the pass keeps unchanged (`color_space` | `hms_profile`). `color_space` keeps the Y of `color_space` (0.25/0.5/0.25 in `ycbcr_linear`, 1/3 each in `opponent_linear`), the previous behaviour. HMS, however, stretches the luminance of `hypermetric_stretch.sensor_profile` (IMX415: 0.2703/0.5405/0.1892), so part of the chroma noise the pass moves ends up in the stretched luminance. `hms_profile` restores that luminance after the pass with one common offset per pixel (`(L_w(before) - L_w(after)) / sum(w)`); no channel difference changes, so the chroma stays exactly as denoised. Weights from the same lookup HMS uses (`auto` -> `fallback_profile`). JSON: `luminance_preserved`, `luminance_weights`. Default: `hms_profile` (since 2026-11-23; `color_space` was the behaviour before).
- `chroma_denoise.excess_from_pre_denoise`: measure the chroma noise excess (`mode: auto`, `adaptation`) on the image as it would be without the earlier denoise passes. `luma_denoise` lowers the luma noise alone, so measured on its output the excess reads as extra colour noise (M42: 0.97 -> 2.40). At `apply_stage: post_stack_linear` the pass measures on its input before `luma_denoise`; at `post_pcc` on the pre-denoise state rebuilt from the post-stack delta (see `hypermetric_stretch.params_from_pre_denoise`). Without that state the image is measured. JSON: `excess_source` (`image` | `pre_denoise`). Default: `true` (since 2026-11-23).
- `chroma_denoise.color_space`: chroma/luma transform (`ycbcr_linear` or `opponent_linear`).
- `chroma_denoise.apply_stage`: selects one supported stage: after the final linear stack or after PCC (`post_pcc` does not run when PCC is off or there is no WCS).
- `chroma_denoise.protect_luma`: protects luminance structures from chroma denoise side effects.
- `chroma_denoise.luma_guard_strength`: strength of luma protection mask.
- `chroma_denoise.star_protection.enabled`: star-mask protection for color cores/halos.
- `chroma_denoise.star_protection.threshold_sigma`: detection threshold for star mask creation.
- `chroma_denoise.star_protection.dilate_px`: star mask growth radius.
- `chroma_denoise.structure_protection.enabled`: edge/structure-aware chroma protection.
- `chroma_denoise.structure_protection.gradient_percentile`: gradient cutoff for structure mask.
- `chroma_denoise.chroma_wavelet.enabled`: enables wavelet-domain chroma attenuation.
- `chroma_denoise.chroma_wavelet.levels`: number of wavelet decomposition levels.
- `chroma_denoise.chroma_wavelet.threshold_scale`: wavelet threshold multiplier.
- `chroma_denoise.chroma_wavelet.soft_k`: exponent of the shrinkage shape `max(0, 1 − (τ/|d|)^soft_k)`; 1 is classic soft thresholding, higher values approach a hard threshold.
- `chroma_denoise.chroma_bilateral.enabled`: enables bilateral smoothing on chroma components.
- `chroma_denoise.chroma_bilateral.sigma_spatial`: spatial bilateral radius/strength.
- `chroma_denoise.chroma_bilateral.sigma_range`: color-distance bilateral selectivity.
- `chroma_denoise.chroma_guided.enabled`: luminance-guided Joint Guided Filter (32-bit float, `O(N)`) for chroma planes using `Y` as edge guide. Runs after the wavelet and bilateral passes and stops color bleeding across star and nebula edges; luminance stays unchanged (`Y_out == Y_in`), star color fringes can change. Default: `false` (off, so existing `chroma_denoise` configs give the same result).
- `chroma_denoise.chroma_guided.radius`: window radius in pixels for the guided filter box average (window size `2*radius+1`, range `[1, 64]`). Default: `4`.
- `chroma_denoise.chroma_guided.eps_sigma_scale`: regularization scale relative to measured luma noise sigma (`eps = (eps_sigma_scale * sigma_y)^2`, range `(0, 50]`, scale-invariant). Default: `2.0`.
- `chroma_denoise.blend.mode`: currently chroma-only blending mode.
- `chroma_denoise.blend.amount`: blend fraction between original and denoised chroma.
- `chroma_denoise.extended_source_protection.enabled`: protect extended smooth sources (galaxy disks, large nebulae) from chroma denoising. Enable whenever the field contains a galaxy or large nebula to prevent the wavelet threshold from erasing real object color.
- `chroma_denoise.extended_source_protection.luma_sigma`: detection threshold above sky background in sigma units (range 1.0–5.0). Lower values protect more area.
- `chroma_denoise.extended_source_protection.dilate_px`: dilation radius (pixels) after detection, to cover PSF halos.
- `chroma_denoise.large_scale_bias.enabled`: removes large-scale chroma bias (sky color gradients wider than the coarsest wavelet level) before the wavelet/bilateral stages.
- `chroma_denoise.large_scale_bias.block_size`: block size in pixels for the block-median bias-surface estimate (>= 4).
- `chroma_denoise.large_scale_bias.blur_sigma`: smoothing sigma in pixels that interpolates the block grid into a continuous surface (>= 0).
- `chroma_denoise.large_scale_bias.strength`: fraction of the estimated deviation subtracted ([0,1]; the global background median is preserved, only spatial variation is flattened). The estimate uses unprotected pixels only, and the correction is faded out inside the protection mask -- there the surface is only interpolated and may be contaminated by unprotected faint halo. Large extended sources therefore require a sufficiently dilated `extended_source_protection` mask.

### A.4b Luma denoise

Standalone luminance denoise stage on the linear RGB stack after the
reconstruction (after MULTIBAND), before `chroma_denoise` (`post_stack_linear`),
BGE and PCC (default: disabled). Addresses noise already present in the
reconstructed luminance signal -- unlike `chroma_denoise`, which only smooths
the color components.

- `luma_denoise.enabled`: enables the luma wavelet denoise stage. Default: `false` (opt-in).
- `luma_denoise.luma_guard_strength`: strength of the luma guard against detail loss ([0,1]).
- `luma_denoise.blend_amount`: blend fraction between original and denoised luma ([0,1]).
- `luma_denoise.star_protection.enabled`: star-mask protection so star cores/halos stay sharp.
- `luma_denoise.star_protection.threshold_sigma`: detection threshold for star mask creation.
- `luma_denoise.star_protection.dilate_px`: star mask growth radius.
- `luma_denoise.star_protection.local_background_px`: star cut against a local background instead of the image-wide sky median (pixels, `0` = image-wide). The background is a morphological opening with a square of side 2r+1 (lightly pre-smoothed, then smoothed at r/2); the cut is `threshold_sigma` above it, measured against the local noise (64 px blocks as for `wavelet.local_noise`). Only what is narrower than about 2r counts as a star: a bright nebula or galaxy core that clears the image-wide cut by its brightness alone is no longer protected wholesale and no longer stays an undenoised island; noisy stack edges do not turn into stars. r should exceed the radius of the largest star core; a saturated core wider than the opening leaves a ring, which is filled. The outer halo of bright stars is then denoised like smooth light. Measured on the ground-truth fixture (`tests/test_denoise_ground_truth.cpp`, a 10 sigma nebula core): structure error 0.55 instead of 0.83 sigma at r = 12 (0.52 without any star protection), stars unchanged (error 0.93 sigma, flux, FWHM, peak); protected share 5 % instead of 10 %. On real stacks the M31 and M42 cores and the noisy edges leave the star mask, while more faint stars enter it (protected share M42 0.20 -> 0.14, M31 0.24 -> 0.23, ic434a 0.08 -> 0.12). Recommended for bright nebulae and galaxies: `12`. Default: `0` (existing configurations give the same result).
- `luma_denoise.structure_protection.enabled`: edge/structure-aware protection of fine detail (e.g. faint nebula structure).
- `luma_denoise.structure_protection.gradient_percentile`: gradient cutoff for the structure mask.
- `luma_denoise.wavelet.enabled`: wavelet soft-threshold denoise.
- `luma_denoise.wavelet.levels`: number of wavelet decomposition levels.
- `luma_denoise.wavelet.threshold_scale`: wavelet threshold multiplier.
- `luma_denoise.wavelet.soft_k`: exponent of the shrinkage shape; 1 is classic soft thresholding.
- `luma_denoise.wavelet.boost`: amplifies (instead of only denoising) detail coefficients of every wavelet level that lie clearly above the noise floor. The gain `boost · max(0, 1 − 2τ/|d|)` (τ = `threshold_scale` · noise sigma of the level, with the local noise scale) is added to the denoise gain: 0 at `|d| = 2τ` and below, approaching `boost` for very large coefficients; coefficients near τ are never amplified. Most useful on coarse levels; on fine levels with weak per-pixel SNR keep it low or off (faint nebulosity at about 1.5 noise sigma per pixel cannot be boosted on fine scales without lifting the noise by the same factor). `>= 0`. Default: `0` (pure denoise). In the schema and the web UI's parameter list since 2026-12-19.
- `luma_denoise.wavelet.local_noise`: threshold each image region at its own noise level instead of one image-wide sigma per wavelet level (`true`/`false`). The local noise is estimated robustly (MAD) per 64 px block from the finest detail level of the sky pixels (valid and at most 3 robust sigma above the median); a bright nebula core does not count, since its structure and photon noise would read as noise (on a real M42 stack the Trapezium stars were smoothed that way), and a mostly bright block takes the median. The estimate is taken relative to the image-wide sigma, clamped to `[0.25, 4]` and interpolated bilinearly between blocks; a block with less than a quarter of valid pixels takes the median of the measured blocks. The same scale normalises the `structure_protection` gradient, which would otherwise protect the noisier region wholesale. Meant for stacks with uneven coverage (edges, mosaic seams, strong dither/rotation). Measured on the ground-truth fixture (`tests/test_denoise_ground_truth.cpp`, one image half at twice the noise): residual error on flat sky in the noisy half 0.39 instead of 0.62 of the local sigma; an evenly covered image reaches 0.36 and stays practically unchanged. The price: the quieter half is no longer smoothed with the image-wide threshold raised by the noisy half; its residual sky error rises from 0.29 to 0.36 of its sigma, the level of an evenly covered image. On real stacks with uneven coverage (ic434a mosaic, rotated M42) the high-pass sky noise of the noisiest tenth of the blocks falls to 0.22 instead of 0.44 / 0.39 of the input, the quietest third keeps 0.22 instead of 0.19; an evenly covered M31 stack barely changes. `bilateral` keeps the image-wide sigma, and so does `star_protection` unless `local_background_px` > 0 (that cut then measures its own local noise). If nothing can be measured the image-wide threshold applies. Default: `false` (existing configurations give the same result). On the finished IC434 image (ic434a, clip 5/5, luma + chroma on) the option cost instead: sky noise 0.0015 → 0.0017, nebula SNR 11.6 → 9.9, because the quieter regions, most of the sky, are smoothed less; it is therefore off again since 2026-12-14 (it was the default briefly from 2026-12-13).
- `luma_denoise.wavelet.noise_source`: source of the per-pixel noise scale of the thresholds: `global` (none), `image` (the local sky noise, as `local_noise`; `local_noise: true` selects it whatever this value says) or `effective_support` (from the stack's coverage map). `effective_support` reads `outputs/effective_support.fits`, the effective frame count `n_eff` per output pixel (minimum over the channels, written by the MULTIBAND step; older runs derive it from the v2 store on resume), relates it to the P90 of `n_eff` in the common overlap (`u`, smoothed at 8 px within the canvas) and sets `s = clamp(sqrt(0.85/u), 1, 4)`. In the fully covered core (`u >= 0.85`) `s` is exactly 1; all image-wide thresholds (`sigma_n`, the bilateral `sigma_noise`, the structure threshold `p`, the star cut) are taken as for `global` and only then applied with `s` at the edge. The sharpness guard is split: the core guard runs unchanged on the `global` result, an edge guard checks up to 60 stars in the under-covered areas (cut `10 sigma * s`) against the input and takes back only the edge surcharge (`s_step = 1 + (s-1)·0.5^k`), finally down to the `global` result. Beyond `guard_band_px` (in `artifacts/luma_denoise.json`) around `s > 1` the result is bit-identical to `global`. Without a coverage map the result is the `global` one (`noise_source_used: global_fallback`). On the synthetic test (an edge at three times the noise) the sky error at the edge falls from 0.0055 to 0.0033; at the thinnest edges (coverage below 0.2) of the 2026-12-16 stacks the sky noise fell to 0.34-0.57 instead of 0.69-0.90 of the input (IC434) and to 0.59-0.81 instead of 0.78-0.93 (M42). Default: `effective_support` (since 2026-12-17, before `global`).
- `luma_denoise.extended_source_protection.enabled`: protects diffuse nebulae/large galaxies from luma denoising, mirroring `chroma_denoise.extended_source_protection`. Default: `false`. Needed because neither `star_protection` (point sources only) nor `structure_protection` (steep local gradients only) covers broad, low-contrast but real nebulosity.
- `luma_denoise.extended_source_protection.luma_sigma`: detection threshold above sky background, in sigma. Recommended: 2.5.
- `luma_denoise.extended_source_protection.dilate_px`: dilation radius after detection. Recommended: 30.
- `luma_denoise.bilateral.enabled`: bilateral filter applied after the wavelet stage, mirroring `chroma_denoise.chroma_bilateral`. Default: `false`. The wavelet reconstruction always adds its coarsest approximation level back unmodified -- that residual carries real background noise no wavelet strength removes; bilateral targets it directly.
- `luma_denoise.bilateral.sigma_spatial`: spatial sigma. Recommended: 1.5; for background noise closer to a DWARF-onboard-style live-stack, 6-10.
- `luma_denoise.bilateral.sigma_range`: multiplier of the measured background luma sigma. Recommended: 2.0.
- `luma_denoise.sharpness_guard.enabled`: sharpness gate on matched star positions. Detects bright stars (`>= 10 sigma`, up to 120, 15x15 px patch) once on input `Y` and measures median FWHM and star peak at the same positions before and after blending. If FWHM rises by more than `max_fwhm_increase_pct` or the peak drops by more than `max(3 %, 3 x max_fwhm_increase_pct)`, `blend_amount` is halved (up to `max_backoff_steps`); if it still fails, the pass is rejected (image unchanged). Checks bright stars only, not faint extended detail. `guard_reason` in the JSON: `disabled`, `passed`, `insufficient_stars`, `fwhm_regression`, `star_peak_erosion`. Default: `false` (off, so existing `luma_denoise` configs give the same result).
- `luma_denoise.sharpness_guard.max_fwhm_increase_pct`: maximum allowed median FWHM increase in percent (`[0, 100]`). Default: `1.0`.
- `luma_denoise.sharpness_guard.min_matched_stars`: minimum number of stars measurable before and after (`>= 1`). Below it the gate rejects the pass (`guard_reason: insufficient_stars`, image unchanged), since a loss of sharpness cannot be excluded; disable the gate for fields with few stars. Default: `15`.
- `luma_denoise.sharpness_guard.max_backoff_steps`: number of blend-halving retry steps before fail-closed rejection (`[0, 10]`). Default: `2`.

Reconstruction is additive (`R_new = R + (Y_mix - Y)` etc., with the blended
luma `Y_mix = Y + blend_amount · (Y_denoised - Y)`, lowered further by the
protection masks), not
ratio-based -- a ratio reconstruction amplifies noise in faint/partially
protected regions and produces dark pixels/chroma fringing at star edges.

### A.5 Global metrics / Reconstruction

- `global_metrics.weights.background`, `noise`, `gradient`, `fwhm`, `roundness`, `star_count`: weighted terms composing the per-frame global quality score.
- `global_metrics.clamp`: hard bounds before exponential weight mapping.
- `global_metrics.adaptive_weights`: auto-adapts the weights of background, noise and gradient from their correlation with the consensus of the other two (default off).
- `global_metrics.weight_exponent_scale`: controls separation strength in `exp(k*Q)` mapping.
- `reconstruction.common_overlap_required_fraction`: coverage threshold for `COMMON_OVERLAP`.
- `reconstruction.delete_source_cache_after_run`: cache lifecycle after the run.
- `reconstruction.diagnostics.level`: diagnostics verbosity (`summary`/`full`).
- `reconstruction.drizzle.internal_scale`, `output_scale`: internal vs. output drizzle raster.
- `reconstruction.drizzle.kernel`, `pixfrac`: kernel and drop-shrink of forward-drizzle contributions.
- `reconstruction.drizzle.robust_passes`: robust reprojection passes.
- `reconstruction.drizzle.min_clip_contributors`: minimum contributors for sample clipping.
- `reconstruction.drizzle.full_frame_estimator`: all frames instead of only the reservoir determine the value (pilot clip bounds frozen, default off).
- `reconstruction.drizzle.chunk_rows`, `chunk_halo_rows`, `memory_budget_mb`: streaming/memory profile of the reprojector.
- `reconstruction.clipping.clip_sigma_low`, `clip_sigma_high`: MAD rejection thresholds.
- `reconstruction.clipping.shared_frame_rejection`, `shared_frame_rejection_consensus`: cross-channel consensus against anti-correlated CFA chroma noise (CPU and CUDA); see the §14 table above.
- `reconstruction.clipping.bimodal_veto`, `bimodal_veto_gap_sigma`: rejects a coherent minority population (e.g. a registration-drift-affected subset of frames) the ordinary wide clip bound alone admits; see the §14 table above.
- `reconstruction.coverage_gate.*`: fail-closed coverage/quality gates before FORWARD_DRIZZLE; a failed gate aborts the run (`FORWARD_STAGE_COVERAGE_GATE_FAILED`).
- `reconstruction.multiband.*`: band-fusion control (levels, alpha cap, quality/N_eff thresholds); `multiband.enabled: false` aborts FORWARD_DRIZZLE.
- `reconstruction.quality.pyramid.*`: local quality maps (see §14).

### A.6 Debayer / Astrometry / PCC / HMS / Stacking / Runtime

- There is no standalone `debayer` block and no demosaicing step before the prewarp; OSC is reconstructed as CFA (see §15).
- `astrometry.enabled`: enables the plate-solving phase ASTROMETRY after stacking (not the registration rescue).
- `astrometry.astap_bin`: ASTAP executable path.
- `astrometry.astap_data_dir`: ASTAP star catalog/data path.
- `astrometry.search_radius`: blind vs constrained solve radius.
- `pcc.enabled`: enables photometric color calibration (needs a WCS; without it `hypermetric_stretch.require_successful_pcc` decides about HMS).
- `pcc.source`: catalog/provider selection (`auto`: local Siril Gaia, VizieR Gaia DR3, VizieR APASS DR9).
- `pcc.mag_limit`, `mag_bright_limit`: star selection magnitude limits.
- `pcc.aperture_radius_px`, `annulus_inner_px`, `annulus_outer_px`: photometric aperture geometry.
- `pcc.min_stars`: minimum matched stars for stable PCC fit.
- `pcc.sigma_clip`: outlier rejection in PCC regression.
- `pcc.background_model`: local annulus background model.
- `pcc.max_condition_number`, `pcc.max_residual_rms`: matrix/fit stability limits.
- `pcc.radii_mode`, `pcc.aperture_fwhm_mult`, `pcc.annulus_inner_fwhm_mult`, `pcc.annulus_outer_fwhm_mult`, `pcc.min_aperture_px`: adaptive radius controls.
- `pcc.siril_catalog_dir`: local Siril catalog path override.
- `pcc.background_neutralization_mode`, `pcc.chroma_strength`, `pcc.k_max`, `pcc.highlight_protection`, `pcc.highlight_knee`, `pcc.highlight_color`, `pcc.saturation_rule`, `pcc.saturation_white_fraction`: optional PCC apply/background-neutralization controls.
- `hypermetric_stretch.enabled`: enables VeraLux HyperMetric Stretch after PCC (default on; without a successful PCC `require_successful_pcc` decides).
- `hypermetric_stretch.require_successful_pcc`: `true` skips HMS without a successful PCC (an enabled PCC that fails fails the run), `false` stretches the uncalibrated RGB and a PCC failure is not fatal.
- `hypermetric_stretch.mode`: `ready_to_use` with final scaling/soft clip or `scientific` (same hyperbolic stretch, without the ready-to-use polish).
- `hypermetric_stretch.sensor_profile`, `fallback_profile`: VeraLux luminance weights (`fallback_profile` only with `sensor_profile: auto`).
- `hypermetric_stretch.adaptive_anchor`, `target_bg`, `protect_b`, `convergence_power`: anchor, background target, and stretch controls.
- `hypermetric_stretch.params_from_pre_denoise`: HMS first stretches the pre-denoise state - the image as HMS would get it with every denoise pass off - and applies its derived parameters to the denoised image: input normalization, black-point anchor, `log D`, the channel floors, the scale and the midtone that pins the background to `target_bg`. The denoise passes then lower the noise only, not how bright the sky, the noise and the stars come out. Why: ready_to_use's output scaling places each channel floor a shared margin below its sky; the margin is bounded by the widest channel's sky-to-minimum span and so follows the extremes of the channel noise. Less noise narrows it, the sky lands lower before the MTF, and the MTF lifts it more steeply. Measured on IC434 (2026-11-22, chroma only, `auto`): margin -9 %, midtone 0.151 -> 0.137, visible luma noise +12 %, stars +2 % wider; with the switch: luma noise x1.000, star FWHM +-0 %. **Pre-denoise state:** the state right before the chroma pass at `post_pcc` (after PCC and the speckle suppressor). The post-stack passes (`luma_denoise`, `chroma_denoise` at `post_stack_linear`) run before BGE/PCC; their change (delta, after - before) is kept and taken out with PCC's linear part: BGE subtracts a background per channel, PCC is linear plus offsets in its `affine_diagonal` and `linear` modes, so the state = PCC output - J * delta. Not possible in the `attenuated` modes (`pre_denoise_post_stack: pcc_apply_nonlinear`); the reference then compensates only the chroma pass at `post_pcc`. For a PCC resume the delta is kept as `outputs/post_stack_denoise_delta_R.fit` (`luma_denoise` alone: one plane, the same in R, G, B) or `_{R,G,B}.fit`; every run of the post-stack passes removes older files. No effect without the pre-denoise state; HYPERMETRIC_STRETCH `phase_end` names the reason in `params_from_pre_denoise` (`used`, `disabled`, `denoise_inactive`, `denoise_not_applied`, `post_stack_denoise_not_compensated`, `reference_missing`, `reference_stretch_failed`, `reference_size_mismatch`), how the post-stack passes were taken out in `pre_denoise_post_stack` (`compensated`, `none`, `delta_missing`, `pcc_apply_nonlinear`, `delta_size_mismatch`, `from_saved_reference`) and the source in `params_source` (`pre_denoise_reference` | `image`). For a HYPERMETRIC_STRETCH-only resume the state is kept as `outputs/pcc_predenoise_{R,G,B}.fit`; every PCC run removes older files. The web UI's HMS preview uses these files too when they exist (opt out with `params_from_pre_denoise: false` in the preview parameters; diagnostic `params_source`). `color_cast_correction` and `local_contrast` (when on) still read the denoised image. Replaces `anchor_from_reference` (renamed on load), which took over only the anchor and had no effect on real data. Default: `true` (since 2026-11-23; no effect without a denoise pass).
- `hypermetric_stretch.log_d_mode`, `fixed_log_d`: automatic or fixed stretch strength.
- `hypermetric_stretch.fixed_color_strategy`, `color_grip`, `shadow_convergence`: color strategy and hybrid grip controls (`fixed_color_strategy` only in `ready_to_use`, `color_grip`/`shadow_convergence` only in `scientific`).
- `hypermetric_stretch.linear_expansion`: scientific-mode-only linear expansion.
- `hypermetric_stretch.highlight_ceiling_percentile`: percentile ceiling (instead of the true max pixel) for ready_to_use's highlight-protection scale; lower than 100 trades bounded clipping for more contrast, without moving the target_bg-pinned background.
- `hypermetric_stretch.write_channels`, `output_rgb`: HMS output controls.
- `annotation.enabled`, `annotation.output`, `annotation.max_width`, `annotation.bright_stars`, `annotation.faint_stars`, `annotation.object_catalog_dir`: annotated JPEG preview after HMS (objects, brightest and faintest verified stars, image data panel); needs a WCS, never fails the run (section 21).
- `stacking.per_frame_cosmetic_correction`, `per_frame_cosmetic_correction_sigma`: sigma-based per-frame hot-pixel correction, in the main run in NORMALIZATION before normalization and in `tile_compile_runner preprocess`.
- `stacking.static_defect_map.*`: static defect map in CFA sensor space (main run).
- `runtime_limits.parallel_workers`: upper bound for worker threads.
- `runtime_limits.memory_budget`: start value of the reconstruction's memory budget (grows in 1 GiB steps when needed); does not cap the number of workers.
- `runtime_limits.hard_abort_hours`: absolute runtime safety stop (> 0).
- `runtime_limits.acceleration_backend`: GPU backend; `opencv_*`/`opencl` PREWARP only, `cuda` FORWARD_DRIZZLE only.

## Forward Drizzle v2: streaming and memory budget

FORWARD_DRIZZLE exclusively uses the transactional v2 band path; there is no
method or environment-variable switch to the old producer. Source, quality and
launched-sample regions are band-bounded, one CPU/CUDA workspace is reused across
all bands, and MULTIBAND requires the published v2 store fail-closed. CUDA device
failures restart the entire unpublished phase on `cpu_v2`.

| Parameter | Units, range and default | Behavior |
|---|---|---|
| `reconstruction.drizzle.memory_budget_mb` | MiB, integer >=0, default 0 | 0 inherits `runtime_limits.memory_budget`; direct library calls use 512 MiB. Accounts for retained output/masks, one source plus transient load copy, stripe scratch and reserve. Available host/cgroup headroom can further reduce the budget. When undersized it autogrows in 1 GiB steps (logged as warnings) up to the headroom cap; see `runtime_limits.memory_budget`. |
| `reconstruction.drizzle.chunk_rows` | internal target rows, integer >=0, default 0 | Auto selects at most 256 rows within budget. Oversized explicit values fail; if one row cannot fit, allocation is rejected before large buffers are created. |
| `reconstruction.drizzle.chunk_halo_rows` | rows, integer `-1` or `>= 1`, default -1 | Compatibility field; `0` is rejected. Exact source-footprint enumeration includes droplets crossing stripe boundaries; CPU Uniform/coverage does not need duplicate output halo rows. |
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

The shared M3 Uniform/Raw library path additionally budgets one clipping candidate per frame, pixel and channel in the worst case, plus two output stripes. Its materializing wrapper also charges both complete outputs. A check after building candidate lists cannot replace this preflight. The current diagnostic profile store still materializes Uniform, but exports its planes without extra full-image copies.

The checked source-quality library path has an explicit MiB budget and preflights a conservative 128 bytes per source pixel plus source/load buffers, metadata and metric scratch. Large native images may fail early. The shared drizzle budget also includes the supplied dense per-source quality weight vector. Store commit schema 2 additionally binds normalized-cache and quality-plan hashes; older diagnostic stores are not accepted implicitly as checked predecessors. These library APIs do not enable pipeline resume.

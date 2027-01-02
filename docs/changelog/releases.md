# Release Notes

## v0.8.0 (2027-01-02)

**Stopped runs go on, the AI needs no key any more, and every button explains itself:**

- **A stopped run goes on from the phase it was in**, by one button. With the same values the picture becomes the same as without the break. Finished runs can be computed again from almost every phase, from `NORMALIZATION` on.
- **Sign in to the AI** with your ChatGPT plan (Go, Plus, Pro) or with OpenRouter, without typing a key. An API key works as before. The AI stays optional. Both ways are new and were tested against a simulated provider; if one doesn't work for you, please [report it](https://github.com/jeamy/tile_compile/issues) and use a key meanwhile.
- **Click something and ask:** turn on the sign with the stars, click a setting, a figure, a frame or a part of the picture, and ask about it.
- **Help:** the **?** at the top explains whatever you click and carries nothing out.
- **The HTML report is new:** the picture, one sentence and the facts on top, then what stood out and what to do. What nobody measured is no longer shown as 0.
- **New check, the alignment:** it tells when the stars of many frames don't meet, and what can help. A camera profile that doesn't fit your frames is noticed too.
- **Graphics card short of memory:** `FORWARD_DRIZZLE` computes in smaller bands on an NVIDIA card before it goes to the processor, which takes longer. The release packages compute this phase on the processor anyway, or on an Apple Silicon GPU.
- **Free space** is checked before a run starts.
- ASTAP and the Siril catalog can be chosen where they already are.
- **Fixed:** a run without colour calibration (PCC off) but with the stretch on was marked as failed at the very end. A resume with another memory budget ended with an error.

**What changes when you update:**

- Runs of older versions stay usable. To go on from `REGISTRATION` or `NORMALIZED_CACHE`, a run has to be computed with v0.8.0.
- A report made earlier keeps its old look; **Create HTML report** makes it anew.
- The reconstruction itself is unchanged. Only where the graphics card was short of memory can values differ by rounding, and in single pixels by more, as between graphics card and processor.

User guide: [English](../ui_user_guide_en.md), [German](../ui_user_guide_de.md). All changes: [detailed changelog](detailed_changelog.md).

## v0.7.1 (2027-01-01)

**The new web interface is at `/ui/` now, and the packages have a simpler name:**

- **Web interface:** `http://127.0.0.1:8080/ui/`, or just `http://127.0.0.1:8080/`. User guide: [English](../ui_user_guide_en.md), [German](../ui_user_guide_de.md).
- **Old interface (v3):** `http://127.0.0.1:8080/v3/`.
- **Fixed:** on a fresh table a tile that grew, as the lights do after their first scan, covered the tiles below it. They move down now.
- Clearer wording in several hints.

**What changes when you update:**

| Address | v0.7.0 | v0.7.1 |
|---|---|---|
| `/ui/` | old interface (v3) | **web interface** |
| `/v3/` | – | **old interface (v3)** |
| `/v4/` | web interface | leads to `/ui/` |

- Bookmarks and home screen icons with `/v4/` go on working. An icon may open with the browser's address bar now; put the page on the home screen anew to have it without. A bookmark of the old interface has to be changed to `/v3/`.
- **The packages are called `tile_compile_gui-…`** instead of `tile_compile_gui3-…`, as `tile_compile_gui-linux-v0.7.1.zip`. Scripts that download a fixed name have to be changed. Your installation in `~/tilecompile` stays and is updated.
- The Pi Roam plugin works with both versions.

The reconstruction itself is unchanged. What the web interface can do and how it is opened on a phone: see v0.7.0 below.

All changes: [detailed changelog](detailed_changelog.md).

## v0.7.0 (2027-01-01)

**A new interface for computer, tablet and phone, open in your own network:**

- **Web v4 is the start page.** All steps of the work stand on one table: lights, calibration, parameters, start, run monitor, statistics, comparison, live editor and the AI. Open `http://127.0.0.1:8080/`. User guide: [English](../web_v4_user_guide_en.md), [German](../web_v4_user_guide_de.md).
- **The table arranges itself:** on the first start all tiles are in sight, fitted to your window. Once you move one, your arrangement stays.
- **Made for the phone too:** there it opens on the flow of the work, step by step, and every step can be done by finger. On a tablet the open step stands beside the table. Put it on the home screen if you like.
- **Live editor:** before and after always one press away, steps taken back one by one, and the same picture on computer and phone without one overwriting the other.
- **Draw on the preview** of the background extraction: exclusion areas and sample points, by mouse or finger.
- **The old interface stays** at `http://127.0.0.1:8080/ui/`, with a link to the new one.
- **Nothing starts twice:** in web v4 a start, resume or deletion is carried out once, also when the connection breaks, you press again or two devices press at the same time.
- **Older versions of the config are kept** over a restart and can be taken back in web v4.
- Fixed in the old interface: *Reset* on the parameter page could save a broken config file; *Frames Minimum* had no effect; the plate solver's position and scale were not shown; the checks in the header showed fixed texts.

**What changes when you update:**

- **`start_backend.sh` and `start_backend.bat` are open to your network now** and print the addresses to open on a phone, for Wi-Fi and VPN. There is no login: everyone in these networks can start and delete runs and see the allowed folders. `--host 127.0.0.1` keeps it to this computer.
- **The release packages still answer this computer only.** Start them with `--host 0.0.0.0` to use your phone.
- **The start scripts are called `start_gui` now** (`start_gui.sh`, `.command`, `.bat`; Docker: `start_gui_docker`), without the 3. An update removes the old ones from the `tilecompile` folder; change a shortcut of your own.
- Keys and budget of the AI, MCP, granting folders, program paths and installations are done at the computer itself. Requests from the internet are refused; never forward the port on your router, use a VPN.
- **Other web pages can no longer call the backend.** If you have a page or a reverse proxy of your own, name it in `TILE_COMPILE_ALLOWED_ORIGINS` or `TILE_COMPILE_ALLOWED_HOSTS`. Programs such as `curl`, MCP clients and the Pi Roam plugin need no setting.
- **Docker:** config, values and granted folders are kept in `tmp/docker-data` (`DATA_DIR`). If you changed the config inside an older container, copy it out before the first start ([how](../reference/docker.md#what-survives-a-new-container)).
- New settings: `TILE_COMPILE_ALLOWED_HOSTS`, `TILE_COMPILE_ALLOWED_ORIGINS`, `TILE_COMPILE_UI_V4_DIR`, `TILE_COMPILE_PREVIEW_CACHE_MB` and, for Docker, `DATA_DIR` (see `docs/env.example`).

The reconstruction itself is the one of v0.6.3: the same lights and config give the same picture.

All changes: [detailed changelog](detailed_changelog.md).

## v0.6.3 (2026-12-31)

**The Apple Silicon package works again, Metal on Apple Silicon, safer handling of running runs, Live Image Editor keeps steps and picture together:**

- **Fixed, macOS Apple Silicon:** in v0.6.2 `tile_compile_runner` was killed at start (invalid code signature of the bundled libraries), so no run could start. Use v0.6.3.
- **Fixed, macOS (both packages):** built with OpenMP now; before, the runner's OpenMP loops ran on one thread.
- **New, `runtime_limits.acceleration_backend: metal`:** FORWARD_DRIZZLE on the GPU of an Apple Silicon Mac. It computes in float32 and agrees with the CPU within a tolerance, not bit for bit; `auto` does not pick it. On an M1 Max, FORWARD_DRIZZLE of 645 DWARF II frames of M31 took 238 s against 638 s on its CPU (one run each).
- Runs: one runner per run directory, a run goes on when the backend ends and is found again, broken-off runs are shown as such, and deleting or preprocessing no longer reaches into a directory that is in use. The filter queue (MONO) starts again and takes flats per filter.
- New `pcc.saturation_rule` (default unchanged): `white_level` leaves stars out of the PCC fit from the sensor's proven white level on.
- Live Image Editor: a failed write is reported, the edited picture is the run's result, and steps and picture stay together.
- Raw Stack: the calibration switches and the settings of the page take effect as written; a configured source that is not used is named before the start. Configurations that relied on a filled-in path switching its type on have to set `calibration.use_<type>`.
- AI: cache prices and price tiers, config revisions and run config snapshots.

All changes: [detailed changelog](detailed_changelog.md).

## v0.6.2 (2026-12-22)

> **Warning, macOS Apple Silicon:** in this version `tile_compile_runner` is killed at start (invalid code signature of the bundled libraries), so no run can start. Use v0.6.3 or later.

**Master dark scaled to the lights, sensor pattern above `smooth_px`, star cores kept by the per-frame cosmetic correction, wrong motion estimate fixed, AI chat formatting:**

- New `calibration.dark_scale` (off by default): for a master dark from another day or temperature. It measures at the dark's hot pixels how strong the dark is relative to the lights (up to 40 lights) and scales it before subtraction; the pedestal stays. On M31 with a 10-frame dark the factor was 0.28: coarse colour mottle 21–22 % smaller in the linear stack and 55 % in the stretched image; luminance structure changed by less than 5 %. Too few lights or hot pixels, or an implausible factor, leave the dark as it is with a warning; a resume with a changed value is refused (`DARK_SCALE_REQUIRES_NEW_RUN`).
- `calibration.sensor_pattern.coarse` (on by default): the sensor pattern correction also removes fixed pattern above `smooth_px`, measured once for the session from the motion of the sky; a sky model replaces the blanket object mask, so only about 1 % of the frame (before 8–9 % on M31) stays uncorrected. Stars are left out of the coarse stage, so field rotation leaves no dashes. On M31 colour mottle at 24–200 px about 11 % smaller in the stretched image (about 1 % in the linear stack), luminance streaks along the drift about 4 %.
- Fixed: two bright objects could give the motion estimate of the sensor pattern a false peak (443 px instead of 28 px on M31); a jump larger than 32 px is now checked against the previous frame.
- On M31 most of what the sensor pattern correction removed was the noise of the 10-frame dark: its gain falls from 23 to 3–4 without a dark or with `dark_scale`, and it then switches itself off. The practical examples say so now.
- AI chat: bold, code and headings of an answer are rendered; input tokens include cache reads and writes.
- Fixed: `stacking.per_frame_cosmetic_correction` replaced the cores of sharp stars as hot pixels on OSC data (it compared only with the same-colour neighbours 2 px away). Since v0.6.0 it acts in the main run, so runs with it on had wider stars: on M31 half-maximum width 4.3 instead of 2.8 px, annotation FWHM 5.35 instead of 4.66 px. A pixel whose direct neighbours of the other colours carry light now counts as a star and is kept; isolated hot pixels are still replaced.
- New command `tile_compile_runner compare --reference <run> --candidate <run> [--region x,y,w,h]`: compares two finished runs on the same matched stars (half-maximum and moment width, flux and peak loss) and on a common sky mask, lists the configuration differences and prints JSON.
- New diagnostics in `artifacts/`: `image_quality.json` (star widths after PCC), `cosmetic_correction.json` (pixels lowered and raised, star-like candidates kept, per frame) and `dark_scale.json` (spread of the ratios, factor per Bayer plane and per half of the night). They change no pixel.
- Windows build fixed (OpenCV 5 of MSYS2).
- GUI: the Explain panel of the Parameter page keeps paragraph breaks; `dark_scale` and `coarse` have full descriptions in German and English.

## v0.6.1 (2026-12-20)

> **Warning, macOS Apple Silicon:** in this version `tile_compile_runner` is killed at start (invalid code signature of the bundled libraries), so no run can start. Use v0.6.3 or later.

**Built-in AI layer and MCP server instead of the Node sidecar, AI chat as a column, Live Image Editor reworked, resume after a resume:**

- The AI now runs inside the C++ backend: page **Tools → AI & MCP** with permissions off / read / write (default read), offerings of the kind Anthropic or OpenAI-compatible (also local model servers), a key per offering, model choice from the provider's list, monthly budget and usage. Node.js is no longer needed to build or run the application.
- MCP server at `http://127.0.0.1:8080/mcp` with the same tools as the chat, plus the stdio bridge `tile_compile_mcp`; a write over MCP takes two calls (preview, then redemption). AI and MCP answer only on loopback.
- The AI chat is a column at the left edge that shares the width with the page, the Live Image Editor and dialogs; with the pointing tool (Alt+Z) a parameter, run, phase, log line, artifact, scan value, editor step, editor command or the editor's image becomes the subject of a question. When the AI is off or no model is usable, its buttons say so and lead to the settings.
- Live Image Editor: one list of commands instead of the dropdown, the applied steps as a list, presets below the commands, no chat input of its own. In write mode the AI edits the session, knows every operation with its ranges (black point, white point and gamma are `levels`) and can open a command's dialog with proposed values.
- Resume after a resume: a downstream resume is compared with the config the reused files were made with, so a BGE resume with changed `bge` values no longer blocks later PCC/HMS resumes.
- Confirmations and messages are dialogs in the app's look instead of the browser's own.
- Breaking: the Node sidecar `agent_service`, Jev, the AI recommendation views, the run chat and the routes `/api/ai/*` are removed. At the first start after the update an old PI database (below schema v10) and the old AI, Jev and memory data in the PI storage folder are deleted, not converted; keys are entered again per offering. Docker: `--env-file` and `--no-agent` are gone, new is `--bind` (default `127.0.0.1`).

## v0.6.0 (2026-12-20)

> **Warning, macOS Apple Silicon:** in this version `tile_compile_runner` is killed at start (invalid code signature of the bundled libraries), so no run can start. Use v0.6.3 or later.

**Sensor pattern against walking noise, configuration checked against the code, HMS without PCC abort, GUI texts for every parameter:**

- New `calibration.sensor_pattern` (off by default): measures the fixed sensor pattern from the session's own lights and subtracts it before registration, against walking noise; `min_gain` 5 skips sessions where it would not pay off.
- An OSC run no longer aborts when HMS is on but PCC or astrometry is off or fails: `hypermetric_stretch.require_successful_pcc` decides whether HMS is skipped or stretches the uncalibrated colours.
- `stacking.per_frame_cosmetic_correction` now also acts in the main run (hot pixels of every frame, before normalization), and `linearity.min_overall_linearity` warns when too few frames are linear.
- Configuration checked against the code: stricter validation (`bayer_pattern`, ranges), darks fall back to the dark master, OSC with GBRG and no colour hint runs as OSC, the CLI's schema is embedded at build time. Breaking: `registration.max_blind_chain_depth`, `registration.blind_chain_strong_anchor_cc`, `pcc.apply_attenuation` and `hypermetric_stretch.color_strategy` had no effect and are removed (migrated with a warning).
- GUI: label, tooltip and explanation for every parameter in German and English, a run monitor that follows the backend status, and live editor presets (bilateral, SCNR) without a model.
- Resume of a run started from the CLI works from HMS, PCC and BGE; launchers ask for Node.js >= 22.19 for the PI sidecar; `--version` reports the release version.
- Website [tile-compile.eibrain.org](https://tile-compile.eibrain.org/) with every phase on a real M42 run, and documentation brought in line with the code (commands, CLI options, example configs, luma denoise defaults).

## v0.5.4 (2026-12-18)

**Annotated preview with verified stars, PCC highlight protection for single-channel plateaus:**

- New `outputs/annotated_preview.jpg` after HMS (`annotation`, on by default, needs a WCS): deep-sky objects, the brightest stars with name and magnitude and the faintest stars, beside a panel with the main image data (instrument, frames, scale, field, centre, rotation, background, noise, FWHM, position check, PCC).
- Every star shown is verified: a bright star only where the image has its core at the catalog position, a faint star only when its position (2 px) and its measured brightness agree with Gaia. The same check on inverted images verifies no star. There is no star count: in a drizzled stack the noise is correlated, and most detections at a naive S/N 5 were noise.
- PCC highlight protection also catches a white level that only one channel shows as a plateau (pink star cores on M45); other tested stacks stay bit-identical.

## v0.5.3 (2026-12-18)

**Photometric scale per frame, registration fixes, static defect map, quieter stack edges, PCC highlight protection:**

- Every frame and channel is scaled from a fixed star ensemble after registration, so sessions with different exposure, optics or transparency stack at one level (M16 with two cameras: sky noise 0.52 -> 0.31). Frames through cloud lose weight by their noise variance; adaptive weights fall back to static ones when their correlations say nothing.
- Registration composes anchor warps in the right order (frames only an anchor could place are now found, others no longer sit pixels off) and no longer rejects frames right after a meridian flip.
- Optional static defect map in CFA sensor space repairs fixed hot and cold pixels in every frame.
- Denoise and HMS follow the real coverage: under-covered stack edges become much quieter while the core stays bit-identical; local contrast no longer burns out bright cores.
- Saturated star and nebula cores no longer turn magenta or violet after PCC: clipped pixels take the colour of their unclipped surroundings (`pcc.highlight_protection`, on by default).
- Breaking: `hypermetric_stretch.large_scale_contrast` is removed (migrated with a warning); `reconstruction.drizzle.output_scale` accepts only 1. Clip bounds 5/5 and new reference profiles for M42, M31 and IC434.
- Faster SOURCE_QUALITY_MAPS, PCC and SAMPLING_GEOMETRY with identical output, German report texts, and a macOS build fix. The Windows bundle is now built with MSYS2 UCRT64 (Windows 10 or later), and the PI sidecar uses `@earendil-works/pi-coding-agent` 1.10.0.

## v0.5.2 (2026-11-24)

**Pipeline denoise that keeps stars sharp, path checks before runs, code audit and frontend redesign:**

- Chroma denoise has a new `auto` mode that scales its strength on the measured colour noise excess. Luma denoise has an optional sharpness guard on bright stars.
- HMS now derives its stretch parameters from the image without denoise, the chroma pass keeps the luminance HMS stretches, and the excess is measured without the luma pass. All three are on by default: denoise no longer widens stars or steepens the stretch of the background in the final image. Without denoise the output is unchanged.
- Breaking: `chroma_denoise.adaptation_reference_ratio` is now `adaptation_reference_excess` (migrated), and the adaptation changes the result of runs with chroma denoise. `registration.prewarp_interpolation` and `registration.pre_debayer_method` were never used and are removed with a migration warning.
- Configured paths (calibration, ASTAP, Siril catalog) are checked before a run: a missing path falls back to a standard location with a warning, or blocks the start. ASTAP D-series catalogs are now recognized.
- New option `registration.model_prediction_max_residual_px` drops badly predicted frames from the stack; `hypermetric_stretch.local_contrast` is in the schemas, and every config doc example validates.
- Code audit of pipeline and backend with byte-identical output, a redesigned web frontend, better PI image denoise filters, and OpenCV builds chosen to match the CUDA toolkit.

## v0.5.1 (2026-11-05)

**PI decision trace, unified run assistant, and code cleanup:**

- PI/Jev state now lives in SQLite: memories, decision records, previews, Jev proposals, and stable run contexts. Moved runs can be relinked explicitly.
- Decision trace: LLM proposals, config applies, rejections, and memory reviews are recorded with validated reasons. Interrupted applies recover fail-closed.
- A global run assistant dock with stable per-run threads restores Jev cards, scan-analysis contexts, and guarded preview/resume handoffs.
- Run learning snapshots are kept independently of run artifacts, with a retention store (backup, restore, forget). Sidecar traffic logs are pruned after 30 days.
- The post-run advisor now measures BGE deltas, stretch clipping, and paired star shape. It supports external run directories, persistent dismissals, and a constrained Jev selection.
- Breaking: config keys that were parsed but never used were removed. Old configs are migrated with a warning.
- Reconstruction: unreachable registration-phase code was removed and forward-drizzle v2 store hashes are now stable. Parts of the CPU and CUDA paths are faster, with the same results.
- The PI sidecar now uses `@earendil-works/pi-coding-agent` 1.5.0. Same-origin API calls behind an HTTPS gateway were fixed, and a new IC434 AI example profile was added.

## v0.5.0 (2026-10-03)

**CFA Forward Drizzle v2 and the Jev decision layer:**

- Reconstruction was rebuilt as the gate-verified CFA Forward Drizzle + Multiband v2 path (dense scatter, bounded-reservoir sigma-clip, local warps, streaming multiband) with band-boundary resume and atomic commit. It is now the pipeline's single reconstruction method.
- Major forward-drizzle performance work: parallel SQM build, target-column windows, column-tiled CUDA store path, rectangle/seek-read quality maps, and reduced host-memory pressure.
- Registration gained a plausibility gate for model-predicted warps; colour pipeline gained opt-in average-neutral cast correction, optional sky neutralization, and scale-selective large-scale contrast in HMS.
- Jev decision service: verified provider protocol, protected-path candidate catalog, deterministic pre-rules, backend service plus agent_service adapter, and a Jev page with traffic panel, grouped recommendations and batch apply.
- Deterministic post-run advisor card whose apply prepares a new run or a resume; release policy v2, retrospective registry, matched-pair metrics, value grids and object-class support.
- Platform: Windows portability shims; macOS bundles now target macOS 15, pin `openssl@3`, and ship a minimal static OpenCV.

## v0.4.A (2026-08-24)

**Native local Gaia DR3 astrometry fallback and BGE draft compatibility:**

- ASTAP remains the primary solver. When it cannot produce a WCS, Tile Compile now solves locally against the PCC-installed Siril/Gaia DR3 catalogue, without starting Siril or using the network.
- The fallback combines triangle matching with pair-distance voting and similarity refinement for difficult wide-field stacks. It writes a linear TAN/CD WCS and is used by normal runs, preprocessing postprocess, and resumes.
- Astrometry events now identify the selected solver and record Gaia image/catalogue/inlier counts. A failed fallback records its specific error in `solve_failed` diagnostics.
- Stale browser drafts containing the removed `bge.enabled` key are migrated to `bge.method` before validate, save, save-as, or run start, preventing legacy localStorage drafts from failing validation indefinitely.

## v0.4.9 (2026-08-23)

**BGE `enabled` removal and UI/PI config sync fixes:**

- Removed the legacy `bge.enabled` boolean; `bge.method` (`none`/`classic`/`autobge`) is now the only on/off switch for background extraction. Configs still using `bge.enabled` fail validation with a clear pointer to `bge.method`.
- Fixed PI run-chat and Parameter-tab writes that set `bge.enabled` without updating `bge.method`, which silently left BGE inconsistent. They now write `bge.method` directly.
- The Parameter tab no longer discards unsaved edits when the user navigates away and back; it skips reloading `config.yaml` while a dirty draft is pending.
- Updated the `aqmh_tuning`, `bright_star`, and `M45_high_altitude_strong_rotation` example profiles to remove the obsolete `bge.enabled` key.

## v0.4.8 (2026-08-21)

**CUDA RGB fallback and GPU telemetry:**

- AQMH now starts the RGB CUDA session only after a successful GPU Luma/core pass; GPU fallbacks use the CPU RGB path directly.
- Specific CUDA fallback reasons, actual RGB CUDA usage, and runtime are recorded in the reconstruction artifacts.

## v0.4.7 (2026-08-19)

**CUDA fix, AQMH performance, PCC/HMS fixes, PI refactoring, and registration improvements:**

- **CUDA fix:** Restored 60% VRAM budget and made double-buffering adaptive — single-stream single-buffer is now the default, eliminating the performance regression where halved `chunk_rows` doubled chunk count for negligible overlap benefit.
- **AQMH performance:** Parallelized frame loading, accelerated sigma clipping with in-place Quickselect, SIMD vectorized quality map decoding, subsampled FWHM validation, and inlined uniform control averaging.
- **PCC/HMS:** Fixed photometric color calibration green-cast and channel balance issues; fixed HyperMetric Stretch application and preview glitches.
- **Registration:** Stronger anchor handling, improved cascade refinement, cached-star parameters for `triangle_star_matching` to avoid redundant star detection.
- **PI/AI:** Refactored backend PI routes with new context v2, parameter catalog, recommendation validator, and schema utils; expanded agent-service frame analysis and run chat.
- **Frontend:** Improved live image viewer, AI-Empfehlung page, and i18n updates.

## v0.4.6 (2026-08-08)

**AQMH quality, registration robustness, PI/AI integration, and Run Monitor improvements:**

- Improved AQMH reconstruction and registration with stronger confidence handling, safer candidate validation, raw-output preservation, structure-aware detail control, and better resume support.
- Updated the PI agent service to `@earendil-works/pi-coding-agent ^0.84.1` with Node.js `>=22.19.0`; improved streaming compatibility, AI analysis, run chat, and provider/auth handling.
- Added visible progress for AQMH diagnostics and fixed duplicated live-log entries in the v3 Run Monitor.
- Expanded Parameter Studio explanations, AQMH configuration/schema synchronization, build metadata, documentation, and regression coverage.

## v0.4.5 (2026-07-25)

**PI API key configuration bug fix:**

- Provider and model lists are reloaded immediately after saving an API key; a page refresh is no longer required.
- The status display now correctly recognises the sidecar status `auth_storage` and no longer incorrectly reports stored keys as missing.
- The API key input field is cleared after a successful save.

## v0.4.4 (2026-07-25)

**AQMH GPU and MAPS performance optimizations:**

- **Faster AQMH quality maps:** Psi upsampling and logarithmic accumulation were fused. In the native 64-frame A/B test, this hotspot decreased by 19.5% and total quality-map computation by 6.7%; all Q-map caches remained bit-identical.
- **Faster CUDA reconstruction:** The CUDA build now enables OpenMP for parallel host preparation. With identical chunk geometry, the reconstruction core decreased from 47.31 to 31.70 seconds (33.0%) in the native test; host preparation decreased from 30.33 to 14.46 seconds (52.3%).

## v0.4.3 (2026-07-24)

**macOS bug fix:**

- Fixed a segmentation fault (`exit 139`) during the registration phase on Intel Macs.
- OpenCV's process-global `cv::setNumThreads()` is no longer called concurrently from normalization, global-metrics, registration, or prewarp workers.
- On macOS, Tile Compile leaves OpenCV's GCD thread pool unchanged and uses its own application-level worker management.
- On other platforms, OpenCV's thread limit is now configured once outside the worker threads and restored safely after they finish.

## v0.4.2 (2026-07-24)

**PI Live Image Editor commands, editable AI proposals, and reusable timelines:**

Version 0.4.2 completes the interactive command and parameter workflow of the PI Live Image Editor. AI-assisted commands now provide editable proposals instead of silently committing dialog-based operations, while deterministic GUI tools remain fully usable without an AI provider.

**New image commands:**

- **Levels:** Black point, white point, and gamma with validated ranges and live preview.
- **Curves:** Graphical, AI-free spline editor. Click to add points, drag to move them, and double-click or right-click to remove internal points. The UI and backend use the same clamped Catmull-Rom spline.
- **Shadow Recovery:** Dedicated deterministic recovery operation with an AI-proposed starting strength.
- **Highlight Recovery:** Dedicated operation for reducing clipped or overly bright structures.
- **Color Balance:** Global RGB correction plus optional shadow, midtone, and highlight RGB controls.
- **Local Contrast:** Independent strength and radius controls.
- **Chroma Denoise:** Strength, structure protection, and Soft/Strong modes.
- **Crop:** Deterministic crop and rotated-crop workflow that remains correct after pan and zoom and never invokes AI.

**AI proposal and parameter workflow:**

Levels, shadow recovery, highlight recovery, color balance, local contrast, and chroma denoise use a proposal workflow:

1. The selected AI model analyses the request and proposes structured parameters.
2. The backend validates the proposal but does not change `live_edit.fits`.
3. A draggable parameter dialog opens above the unchanged image.
4. Parameter changes generate a debounced, non-persistent live preview.
5. **Apply** commits the operation; **Cancel** restores the canonical current image.

Explicit requests for shadows, highlights, levels, color balance, local contrast, and chroma noise are routed to their dedicated operation types. If an older model returns a generic or invalid operation, the backend substitutes a validated deterministic proposal instead of applying the wrong command.

The **Before/Current view** checkbox in each parameter dialog switches between the temporary preview and the unchanged current image. Preview requests never modify FITS data, history, or undo/redo state.

**Timeline, undo, and repeatability:**

- Exact pre/post pixel snapshots make undo and redo reliable for lossy or non-invertible operations such as threshold, crop, denoise, and CLAHE.
- `operation_history` stores the currently effective operation sequence.
- `edit_history` stores the complete timeline, including explicit undo and redo events.
- Chat entries containing operations can be clicked and reapplied with identical parameters after confirmation. This path does not invoke AI.
- The previous preview is retained after every committed operation and can be compared with the current preview.

**Timeline presets:**

- **Save as** creates a named JSON preset.
- **Save** overwrites the selected preset after confirmation.
- A themed dropdown selects presets.
- **Apply** executes the saved operations sequentially on the current run without AI.
- Presets are stored globally under `.pi_memory/presets` and include the effective operation sequence plus the complete edit timeline.

**Reliability and compatibility:**

- `live_edit.fits` remains the canonical working image.
- Reset recreates `live_edit.fits`, clears history after confirmation, and refreshes the preview.
- Preview rendering remains linear and consistent with the FITS working data.
- Rotated crop no longer depends on `cv::getRotationMatrix2D`, preserving compatibility with OpenCV 5 macOS builds.
- New frontend strings and dialogs are available in English and German.
- The Live Image Editor guide documents AI use, deterministic fallback behavior, dialogs, previews, curves, history, and presets.

## v0.4.1 (2026-07-23)

**PI Live Image Editor:**

- **Live Image Editor:** Non-destructive interactive editor for FITS output images. Chat-driven image operations in natural language with AI sidecar or local fallback parser. Operations include brightness, contrast, saturation, sharpen, denoise, bilateral filter, green removal, CLAHE, invert, vibrance, color temperature, unpurple, fixbanding, star desaturation, and dehaze.
- **Session persistence:** Working state saved as `outputs/live_edit.fits` after every operation. Chat and operation history persisted separately in PI storage. Resume after browser refresh or backend restart restores the exact editing state.
- **Undo/Redo:** Deterministic rebuild from original + operation stack — no pixel snapshots needed. Undo/Redo/Repeat all update the operation history and working FITS.
- **+/- Adjust:** Signed operations (brightness, contrast, saturation, vibrance, color temperature) support iterative +/- buttons with deterministic rebuild from the adjust base.
- **Repeat:** Non-adjustable operations (sharpen, denoise, etc.) offer a "repeat" button that reapplies the same parameters without calling the AI.
- **Before/After comparison:** Click the image or badge to toggle between the previous and current preview after each operation.
- **Reset with confirmation:** Restores the original source FITS, deletes chat/operation history, clears undo/redo, and refreshes the run preview immediately.
- **Export:** PNG and FITS export with display metadata (DATAMIN/DATAMAX/CTYPE3) for FITS viewer compatibility.
- **Linear preview rendering:** FITS previews for live-edit files use direct [0,1]→8-bit mapping without robust_range stretch or gamma, matching the editor preview exactly.
- **Run preview integration:** `live_edit.fits` preferred in run-image preview scoring; preview refreshes after editor close or reset.
- **Phase 2 operations:** Vibrance, color temperature, unpurple, fixbanding, star desaturation, and dehaze implemented in backend, fallback parser, AI system prompt, and frontend dropdown.
- **Image-adaptive fallback:** Local fallback parser derives conservative operation strengths from current image statistics (luminance quantiles, mean saturation) when no AI sidecar is available.

## v0.4.0 (2026-07-22)

**PI Run-Chat, AQMH v0.2.1 conformance, documentation reorganisation:**

- **PI Run-Chat:** New run-specific PI chat in Run Monitor and AI-Empfehlung page. The chat provides schema-validated, pipeline-aware recommendations with deterministic action-plan validation, resume-phase computation, and run-artifact context (config, diagnostics, validation, logs). Backend-side PI service with memory store, tool registry, action validator, and context builder. AI sidecar extended with run-chat service, provider rate limiting, and multi-model support.
- **AQMH v0.2.0 → v0.2.1:** Background-gradient penalty in global quality, registration-weight guard, adaptive low-frequency neutralisation, structure-masked detail blending, uniform-control validation gate. Code conformance audit (F-01 through F-10) with all findings resolved: raw AQMH immutability, uniform-control semantics, PSF-FWHM sharpness proxy, common-overlap validation masking, background-penalty invalidity handling, per-metric validation status, default reconciliation, sigmoid temperature extension.
- **Documentation reorganisation:** README shortened from 1560 to ~120 lines, content extracted into focused `docs/guides/`, `docs/reference/`, and `docs/changelog/` structures. MkDocs nav rebuilt with 8 top-level tabs. GitHub Pages landing page updated.
- **Post-stack output phase:** New `runner_phase_post_stack_output` module for cleaner output handling after stacking.
- **Resume hardening:** AQMH reconstruction resume now preserves raw vs. selected output separation. Common-overlap mask threaded through validation. Resume dependencies documented.
- **OpenCL sigma-clip:** OpenCL implementations for median/MAD/percentile and sigma-clipping in reconstruction and stacking paths.
- **CFA mosaic warp:** CFA-safe warp handling improved for OSC data.

## v0.3.B (2026-07-03)

- AutoBGE preview: manual sample points with persistence, guard rejection reasons in UI, HMS preview resume support
- HyperMetric Stretch preview modal added alongside BGE preview, with live parameter editing and preview image rendering.

## v0.3.A (2026-06-28)

- Bug fixes

## v0.3.9 (2026-06-27)

- GPU processing was optimized across PREWARP, AQMH, tile reconstruction, synthetic reconstruction, and stacking with dedicated worker streams and parallel RGB execution.

## v0.3.8 (2026-06-26)

- AutoBGE implementation: native C++ port of the AutoBGE Siril script (polynomial + RBF background model, smart sample point generation with gradient descent, two-stage fit). Based on the AutoBGE Siril script by Adrian Knagg-Baugh.
- AI update: `sky_gradient` metric added to scan-metrics for large-scale background gradient detection. BGE prompt rules updated with `sky_gradient`-based decision thresholds.

## v0.3.7 (2026-06-25)

- Bug fixes.

## v0.3.6 (2026-06-24)

- Bug fixes.

## v0.3.5 (2026-06-22)

**GUI v3 – New Web Frontend:**

- New web frontend (v3) with improved Parameter Studio, Run Monitor, and Input & Scan tab.
- "Save As" dialog with directory browser: save file to selectable directory and filename via modal dialog.
- Warning banner in Run Monitor prominently displays warnings and errors during runs.
- Calibration gain mismatch: Dark/Flat calibration with mismatched gain now produces a warning instead of aborting.

**Astrometry Fix:**

- YAML `~` (null) for `astap_bin` was incorrectly parsed as string "null", causing ASTAP not to be found. Fix: null values are correctly treated as empty string, allowing the default path to be used.

## v0.3.4 (2026-06-16)

- Bug fixes

## v0.3.3 (2026-06-16)

**PI – AI-assisted configuration recommendations:**

- New PI (Parameter Intelligence) module: AI analyses scan results and generates validated parameter recommendations directly in Parameter Studio.
- Frame quality metrics (FWHM, noise, background, roundness, star count) from `scan-metrics` are passed to the AI as measured facts.
- See [PI AI Recommendations](../guides/pi_ai.md) for full documentation.

## v0.3.2 (2026-06-13)

**AQMH-First as default:**

- Top-level `method` field as single source of truth for reconstruction method (AQMH or Classic Tile Compile).
- AQMH is now the default with no migration of existing runs. Missing `method` field automatically defaults to `aqmh`.
- Frontend shows AQMH as pre-selected method in Wizard, Dashboard, and Parameter Studio.
- Classic phases (LOCAL_METRICS, STATE_CLUSTERING, SYNTHETIC_FRAMES) are hidden for AQMH runs.
- Rollback mechanisms: `FORCE_CLASSIC=1` environment variable or `--force-classic` CLI flag.

## v0.3.0 (2026-06-09)

**AQMH as default reconstruction method:**

- AQMH (Adaptive Quality Map Harvesting) is now the default reconstruction path (`aqmh.enabled: true`).
- Classic TILE_RECONSTRUCTION is still available via `aqmh.enabled: false`.
- All example profiles updated with `aqmh:` block.
- Full AQMH parameter documentation added to configuration reference and practical examples.
- `k_artifact` default changed to `3.0`, `frac_artifact_max` default changed to `0.25`.

## v0.2.A (2026-05-26)

- Calibration Bug fixes

## v0.2.9 (2026-05-25)

**Raw Stack preprocessing pipeline:**

- New standalone Raw Stack UI: preprocessing from FITS light frames to final stacked image, separate from the Tile-Compile run studio.
- Pipeline covers: Calibration, CFA/Mono Prep, Registration, Quality Filtering, Stacking, Astrometry, BGE, PCC, HyperMetric Stretch.
- All parameters (sigma-clip, rejection, weighting, BGE, PCC, Astrometry, HMS) are taken from the Parameter Studio config — nothing is hardcoded.
- See [Raw Stack GUI](../guides/raw_stack_gui.md) for GUI documentation.

## v0.2.8 (2026-05-23)

- HMS Bug fixes

## v0.2.7 (2026-05-22)

**HMS:**

- Added VeraLux HyperMetric Stretch (HMS) as a post-PCC pipeline phase.

## v0.2.6 (2026-05-20)

**Build hardening & Frontend cleanup:**

- Hardened web_backend_cpp build with CUDA 13 + OpenCV 4.11 CUDA 13 configuration
- Frontend refactoring: centralized utilities in `src/utils.js`

## v0.2.5 (2026-04-26)

- Documentation system with MkDocs Material + Doxygen
- Configurable BGE sample estimators: `quantile`, `sigma_clipped_median`, `sextractor_mode`, and `biweight`
- BGE autotune now sweeps sample estimators and applies chroma/background-spread guards

## v0.2.4 (2026-04-25)

- Registration performance: anchor-promotion rounds now reuse the parallel worker pool and only retry unresolved frames whose nearest anchor changed after promotion.

## v0.2.3 (2026-04-24)

- More robust registration: deep-chain outlier rejection, doubled anchor density for large-N sessions, "hopping" sequential rescue, ASTAP plate-solving as fallback.

## v0.2.2 (2026-04-24)

- Hot/dead-pixel correction fixed (`cosmetic_correction_cfa`): defective pixels inside star regions were not corrected because `neighbor_threshold` was set too low.

## v0.2.1 (2026-04-23)

- Registration phase: NCC computation made more robust against background subtraction and hot pixels.

## v0.2.0 (2026-04-14)

- Registration for long Alt/Az sessions was expanded substantially: N-scaled multi-anchor reference selection, N-scaled anchor promotion, astrometric registration/rescue.

## v0.1.F (2026-04-07)

- TILE_RECONSTRUCTION performance: replaced the memory-driven worker reduction with frame sub-batching.

## v0.1.E (2026-04-06)

- Calibration/UI follow-up: dark+bias calibration now handles raw darks without double bias subtraction.

## v0.1.D (2026-04-04)

- Added `registration.auto_engine` (default: `true`): automatically detects strong field rotation.

## v0.1.C (2026-04-03)

- Stabilized tile reconstruction after the recent performance optimization rollout.

## v0.1.B (2026-03-31)

- Fixed the late PCC/output path semantics.

## v0.1.A (2026-03-29)

- Stabilized the late RGB/PCC output path after the `v3.3.9` rollout.

## v0.1.9 (2026-03-28)

- Promoted the `v3.3.9` methodology into the active reference state across code, frontend, and documentation.

## v0.1.8 (2026-03-25)

- Improved Linux packaging scripts to bundle all required shared libraries.

## v0.1.7 (2026-03-24)

- Fixed Linux AppImage packaging to export `TILE_COMPILE_INPUT_SEARCH_ROOTS`.

## v0.1.6 (2026-03-24)

- Reworked GUI2 queue/batch handling and run monitoring.

## v0.1.5 (2026-03-23)

- Stabilized `PREWARP` for OpenCL and extended GPU acceleration with OpenCL equivalents.

## v0.1.4 (2026-03-22)

- Added a real artifact-based `STACKING` resume path.

## v0.1.3 (2026-03-21)

- Added per-frame registration provenance and chain-depth tracking.

## v0.1.2 (2026-03-20)

- Fixed Alt/Az registration validation to score warps on the actual common overlap.

## v0.1.1 (2026-03-19)

- Improved GUI2 tool persistence and PCC save handling.

## v0.1.0 (2026-03-18)

- Fixed Astrometry/PCC tool path inputs being overwritten by backend defaults.

## v0.0.F (2026-03-17)

- Promoted the DSO tile-reconstruction methodology to `v3.3.8`.

## v0.0.E (2026-03-15)

- `assumptions.frames_min` is now used by the active C++ runner mode gate.

## v0.0.D (2026-03-15)

- Expanded `TILE_RECONSTRUCTION` boundary diagnostics.

## v0.0.C (2026-03-13)

- GUI2 parameter/config handling synchronized with the current C++ config schema.

## v0.0.B (2026-03-12)

- Added server-side persistence for the GUI2 UI draft state.

## v0.0.A (2026-03-12)

- Bugfixes

## v0.0.9 (2026-03-11)

- Added Linux AppImage generation to the GitHub Actions release workflow.

## v0.0.8 (2026-03-11)

- zero-copy COMMON_OVERLAP
- Scratch reuse in LOCAL_METRICS
- reduced lock contention in tile_weighted-OLA
- faster sigma-clip kernel
- parallel BGE autotune candidate evaluation

## v0.0.7 (2026-03-11)

- Supports: Linux x86_64 with `glibc >= 2.39`, macOS 15, Windows 10 x64+

## v0.0.6 (2026-03-11)

- Completed the productive migration to the Crow/C++ backend.

## v0.0.5 (2026-03-09)

- Promoted GUI2 as the recommended interface.

## v0.0.4 (2026-03-06)

- Fixed Alt/Az registration for datasets with large field rotation.

## v0.0.3 (2026-03-05)

- Improved BGE/PCC pipeline with clearer phase visibility, stronger guardrails.

## v0.0.2 (2026-02-16)

- First release with pre-built packages for Windows, Linux, and macOS.

## v0.0.1 (2026-02-15)

- First public release.

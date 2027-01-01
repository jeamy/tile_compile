# Old interface (v3)

This guide describes the practical workflow with the old web interface, called GUI3 in the text: from installation through scanning input data, adjusting parameters, to starting and monitoring a run.

> **Note:** The old interface is at `http://127.0.0.1:8080/v3/`. The current one is at `http://127.0.0.1:8080/ui/` and has its own [User Guide](ui_user_guide_en.md). If you use both side by side: when the old one saves the config, it does not check whether it was changed elsewhere in the meantime, and can write over that.

## Overview

GUI3 consists of three main areas:

| Tab | Sub-Tabs | Purpose |
|-----|----------|---------|
| **Processing** | Input & Scan, Parameter, Run Monitor | Main workflow: scan input, adjust parameters, start and monitor runs |
| **Tools** | Raw Stack, Astrometry, PCC, AI & MCP | Standalone tools for preprocessing, plate solving and color calibration; permissions and provider of the AI (section 9) |
| **History** | Run History | Browse, compare, and generate reports for completed runs |

---

## 1. Installation and Startup

### Release Bundle

1. Download the release ZIP from [GitHub Releases](https://github.com/jeamy/tile_compile/releases).
2. Extract and run the launcher:
   - **Linux**: `./start_gui.sh`
   - **macOS**: Double-click `start_gui.command` (or run `./start_gui.command` in Terminal)
   - **Windows**: Double-click `start_gui.bat`
3. On first launch, all application files are copied to `~/tilecompile/` (or `%USERPROFILE%\tilecompile\` on Windows).
4. The browser opens automatically at `http://127.0.0.1:8080/ui/`. For the interface of this guide open `http://127.0.0.1:8080/v3/`.

> **macOS note:** If Gatekeeper blocks the launcher: open `System Settings → Privacy & Security`, scroll down, and explicitly allow the blocked entry.

> **After installation:** The downloaded archive and extracted folder can be deleted. All files have been copied to your user directory. On updates, only application files are replaced — user data (runs, catalogs) is preserved.

---

## 2. Scanning Input (Input & Scan)

The first step is scanning the FITS input data.

### Steps

1. Select **Tab Processing → Sub-Tab Input & Scan**.
2. **Input folder**: Enter the path to the directory containing FITS light frames (e.g., `/data/M31/lights`).
3. **Output folder (Runs-Dir)**: Target directory for run outputs. A directory under `~/tilecompile/runs/` is suggested by default.
4. **Run name**: Optional name for the run folder (e.g., `M31_altaz_test`).
5. **Parameters**:
   - **Frames Minimum**: Minimum number of frames, otherwise the scan reports an error (default: 1).
   - **Max. frames in the run**: the run takes only the first frames by file name, for each filter of a queue; 0 = all. The scan always counts all of them.
   - **Color mode**: `OSC` (One-Shot-Color / Bayer) or `MONO`.
   - **Compute checksums**: Optional, for integrity verification.
6. **Calibration** (optional): Specify bias, dark, and flat folders and enable the respective checkboxes.
7. Click **Start Scan**.

### Scan Result

After completion, the scan result card shows:
- Number of frames found
- Resolution and color mode of the frames
- Frame sizes and checksums (if enabled)

### Run Queue (for MONO)

MONO users can add multiple input folders (L/R/G/B) via the Run Queue. Each queue entry is processed as a separate channel.
With a file pattern per filter (`*`, `?`) all filters may lie in one lights folder.

The queue's runs are named `<queue>/<filter>` and lie in `<runs_dir>/<queue>/<filter>`; the run list, the log and the
report name them so. Backend and runner have to be of the same state for this: only then does
`GET /api/app/constants` report `features: ["nested_run_id"]`.

**Flats per filter:** with `calibration.use_flat` and several filters every queue entry needs flats of its own
(`flats_dir`, `flat_master` or `flat_pattern` in the entry), else the start is refused with `FLAT_PER_FILTER_REQUIRED`.
Every queue row has the fields flat folder, flat master and flat pattern for this; the calibration panel still needs a
flats folder or master for its own check. The queue's name must not be
an existing run or folder; rows switched off are left out.

---

## 3. Adjusting Parameters (Parameter Studio)

> **Tip:** For your first steps and getting familiar with the interface, the default settings can be kept as-is. This step can be skipped.

After scanning, switch to the **Parameter** sub-tab.

### Loading Configuration

- **Load example config**: Choose one of the bundled example YAMLs via the configuration selector (e.g., `m42_dwarf2_full_frame.example.yaml` from `tile_compile_cpp/examples/`).
- **Empty configuration**: Start with default values.
- **Upload existing config**: Upload your own YAML file.

### Parameter Categories

The Parameter Studio is organized into categories:

| Category | Key Parameters |
|----------|---------------|
| **Data / Output** | `data.color_mode`, `data.bayer_pattern` (RGGB/BGGR/GBRG/GRBG), `output.*` |
| **Linearity / Calibration** | `linearity.*`; bias/dark/flat directories or masters, dark auto-selection, `calibration.sensor_pattern.*`, `calibration.dark_scale`, `calibration.flat_pattern` |
| **Normalization / Global metrics** | `normalization.*`, `global_metrics.*` (frame weights) |
| **Registration** | `registration.allow_rotation`, `registration.transform_model` (similarity/affine), `registration.engine`, `registration.use_astrometry` |
| **Dithering** | `dithering.*` |
| **Reconstruction** | `reconstruction.quality.pyramid.*` (local quality maps), `reconstruction.drizzle.*`, `reconstruction.multiband.*` |
| **Stacking** | `stacking.per_frame_cosmetic_correction`, `stacking.per_frame_cosmetic_correction_sigma`, `stacking.static_defect_map.*` |
| **Astrometry** | `astrometry.astap_bin`, `astrometry.astap_data_dir` |
| **BGE** | `bge.method` (sole on/off switch, "none" disables BGE), `bge.auto_detect.*`, `bge.fit.method`, `bge.autobge`, `bge.autotune` |
| **PCC** | `pcc.source` (auto/siril/vizier_gaia/vizier_apass), `pcc.mag_limit`, `pcc.saturation_rule` (percentile/white_level), `pcc.saturation_white_fraction`, `pcc.siril_catalog_dir` |
| **Chroma / Luma denoise** | `chroma_denoise.*`, `luma_denoise.*` |
| **HyperMetric Stretch** | `hypermetric_stretch.enabled`, `mode`, `sensor_profile`, `target_bg`, `protect_b`, `convergence_power`, `log_d_mode` |
| **Annotation** | `annotation.*` (annotated preview after the stretch) |
| **Runtime Limits** | `hard_abort_hours`, `acceleration_backend` |

### Workflow

1. Expand a parameter category and adjust values.
2. Click **Validate** to check the configuration against the schema.
3. On validation errors: review error messages and correct.
4. Click **Save** to save the configuration.

> **Tip:** For initial attempts, the default configuration works well (single method: CFA Forward Drizzle + Multiband). The most important adjustments are `registration.allow_rotation` (keep `true` for Alt/Az mounts) and `data.bayer_pattern` (cross-check with FITS headers).

### Explain Panel

Click on any parameter label to see a detailed explanation in the **Explain** panel on the right side of the grid. The panel shows the parameter's purpose, permitted range, default value, and interactions with other parameters.

### Presets

Use the **Preset** selector in the editor toolbar to load bundled example configurations. Click **Reload** to refresh the preset list and **Apply** to load the selected preset into the current draft.

### Asking the AI about a parameter

The **Point** button in the header (or Alt+Z) switches the pointing tool on. A click on a parameter opens a small window with questions about exactly this parameter, such as **What does this do?** or **Which value fits my data?**. In **write** mode the AI can propose a change to the configuration; it appears as a card that you confirm yourself. Permissions, provider and key are described in [section 9](#9-ai-mcp).

The former **AI Recommendations** tab with the AI analysis of the scan no longer exists.

### Situation Assistant

Below the parameter grid, the **Situation-Assistent** panel offers scenario-based quick adjustments:

1. Select one or more imaging scenarios (e.g., "Alt/Az mount", "Light pollution", "Short exposure").
2. The assistant calculates parameter deltas for each selected scenario.
3. Click **Apply** to merge the deltas into the current draft.
4. The changes appear immediately in the parameter grid and YAML diff.

---

## 4. Starting and Monitoring a Run (Run Monitor)

### Starting a Run

1. Switch from the **Parameter** sub-tab to **Run Monitor**, or click **Next ▶** directly from the Input & Scan tab.
2. In the Run Monitor, click **Start Run**.
3. The runner starts as a background process. The Run Monitor shows progress in real time.

### Run Monitor

The Run Monitor displays:

- **Current phase**: Which pipeline phase is running (SCAN_INPUT → CHANNEL_SPLIT → NORMALIZATION → REGISTRATION → … → PCC → HYPERMETRIC_STRETCH)
- **Phase progress**: Status of each phase (pending, running, ok, skipped, error)
- **Warnings and errors**: Prominently displayed in the warning banner
- **Run statistics**: Processed frames, estimated time remaining (if available)
- **Image preview**: Shows the latest output image (stacked, BGE, PCC, or HMS) during and after the run

Below the phase list, two tabs provide additional tools:

#### Resume Tab

The Resume tab contains the phase-based resume mechanism (see [Resume](#resume) below).

#### Live Log Tab

The Live Log tab shows real-time log output from the runner process, including phase events, warnings, and error messages.

#### Questions about the run

The former Run-Chat tab and the AI analysis after a run no longer exist. You ask questions about a run in the AI chat window (the **AI** button in the header or Alt+K). With the pointing tool (**Point**, Alt+Z) you add the run, a phase, a log line, an artifact or the run image as a reference; see [section 9](#9-ai-mcp).

### Aborting a Run

- Click **Stop** to abort the running run.

### Resume

After completion or an abort, a run can be resumed from a selected phase. The
existing run directory and its intermediate artifacts are reused.

1. In the phase list, click the phase from which processing should continue,
   for example `ASTROMETRY`, `BGE`, `PCC`, or `HYPERMETRIC_STRETCH`. `GLOBAL_QUALITY`
   and `FORWARD_DRIZZLE` are also entry points; they re-run the reconstruction from the
   kept intermediate data (the config must be unchanged).
2. The **Resume** section opens and shows the selected phase in a badge on the
   right.
3. Review the YAML in **Config YAML**. Use **Load current config** to restore
   the run configuration or select and load a stored **Config Revision**.
4. Click **Resume** in the Resume section.
5. GUI3 stores the selected configuration as a revision, starts the runner at
   the selected phase, and returns to live monitoring.

Phases before the selected resume point are not recomputed. Their existing
artifacts must therefore still be present and compatible with the selected
configuration.

> Common resume points: `ASTROMETRY` re-runs plate solving, `BGE` re-runs
> background extraction, `PCC` re-runs photometric color calibration, and
> `HYPERMETRIC_STRETCH` creates a new stretched output from the existing linear
> PCC result.

### Configuring HyperMetric Stretch During Resume

GUI3 provides an interactive HMS preview when `HYPERMETRIC_STRETCH` is selected
as the resume phase.

1. Click `HYPERMETRIC_STRETCH` in the phase list.
2. In the Resume section, click **Configure HMS**. The button is displayed
   immediately to the left of the **HyperMetric Stretch** phase badge.
3. Wait for the first preview. GUI3 normally uses
   `outputs/stacked_rgb_pcc.fits`. If that file is unavailable, it uses the
   complete `pcc_R.fit`, `pcc_G.fit`, and `pcc_B.fit` channel set.
4. Adjust the HMS parameters. A new proxy preview is calculated automatically
   after each valid change.
5. Inspect the preview, histogram, resolved source, calculated log D, anchor,
   and black/white clipping percentages.
6. Click **Apply & start resume** to write the displayed HMS values into the
   Resume YAML and immediately resume from `HYPERMETRIC_STRETCH`.

Use **Reset** to restore the values that were loaded when the dialog opened.
Use **Cancel** or the close button to discard changes without starting a
resume.

#### Preview Navigation

- Drag the image to pan.
- Use the mouse wheel to zoom.
- Double-click the image to fit it into the preview area.
- The RGB histogram is displayed below the image on a logarithmic scale.

The preview operates on a downsampled proxy with a maximum long edge of 1600
pixels. The final resume runs HMS on the full-resolution PCC data.

#### HMS Parameters

Hover over a parameter label or its information icon to see a description and
the permitted range.

| Parameter | Effect |
|-----------|--------|
| **Mode** | `Ready to use` applies display-oriented output scaling and highlight soft clipping. `Scientific` avoids those display-oriented finishing operations. |
| **Sensor profile** | Selects RGB luminance weights used for anchor calculation, automatic log D, star-pressure estimation, and output scaling. `Automatic` uses the fallback profile. |
| **Fallback profile** | Profile used when the primary profile is `Automatic`. An unknown explicit profile falls back to Rec.709 in the core. |
| **Adaptive anchor** | Derives the stretch anchor from image content instead of using the statistical anchor path. |
| **Target background** | Desired background brightness after stretching. Higher values produce a brighter background. |
| **Protect B** | Shapes the hyperbolic curve. Higher values compress and protect bright regions more strongly. |
| **Convergence power** | Controls how quickly RGB channels converge in brighter regions. |
| **log-D mode** | `Automatic` calculates the stretch strength from the proxy. `Fixed` enables the fixed log-D value. |
| **Fixed log D** | Manual logarithmic stretch strength. Higher values reveal faint structures more strongly. |
| **Fixed color strategy** | In ready-to-use mode, negative values increase shadow convergence; positive values reduce color grip. |
| **Color grip** | Controls preservation of the original color ratios in scientific mode. |
| **Shadow convergence** | Blends dark regions more strongly toward per-channel stretching in scientific mode. |
| **Linear expansion** | Adds low-end linear expansion in scientific mode. |

Numeric fields reject values outside their displayed ranges. An invalid value
does not start a preview and cannot be applied. If focus leaves such a field,
GUI3 limits it to the nearest allowed boundary.

#### Applying HMS Values

**Apply & start resume** changes only the known fields under
`hypermetric_stretch` in the currently loaded Resume YAML. Other configuration
sections remain unchanged. GUI3 then uses the normal Resume mechanism, which:

- snapshots the previous run configuration,
- creates a configuration revision,
- starts the runner with `--from-phase HYPERMETRIC_STRETCH`, and
- displays the new job in the Run Monitor.

The preview itself never modifies `config.yaml` or any FITS artifact. If no
complete PCC RGB artifact is available, the preview reports an error and no
resume is started.

### Configuring AutoBGE During Resume

Select `BGE` in the phase list and click **Configure BGE** to the left of the
BGE badge. The dialog uses `stacked_rgb_solve.fits`, with `stacked_rgb.fits` as
fallback, together with `canvas_mask.fits`. It never uses an already
BGE-corrected image as input.

The dialog provides **Original**, **Corrected**, and **Background** views. Drag
to pan, use the mouse wheel to zoom, and double-click to fit the image. Colored
overlay points show the samples used by AutoBGE.

All AutoBGE controls include tooltips and enforce their valid ranges. Important
controls include sample count, polynomial degree, RBF smoothing, downsample
scale, patch size and estimator, working-space transform, bright exclusion,
random seed, and safety guards.

To exclude real dark structures such as dark nebulae from background sampling:

1. Click **Draw exclusion**.
2. Click at least three vertices on the image.
3. Double-click to close the polygon and recalculate the preview.
4. Use **Clear exclusions** to remove all polygons.

Exclusions affect sample selection only; they never blank pixels in the output.
They are stored as normalized coordinates in
`bge.autobge.exclusion_polygons`, so the full-resolution resume uses the same
regions.

#### Adding Manual Sample Points

In addition to the automatic sample points, manual points can be placed to
force specific dark background regions into the model:

1. Click **Add points**. The cursor changes to a crosshair.
2. Click on the desired locations in the image. Each click adds a point.
   Points are displayed as white circles with a red outline.
3. Click **Add points** again or double-click to exit point mode.
4. Use **Clear points** to remove all manual points.

Manual points are always included in the sample set and bypass random
downselection. They are stored as normalized float coordinates `[0..1]` under
`bge.autobge.user_sample_points` in the YAML, making them
resolution-independent. Saved points are automatically loaded when reopening
the dialog or resuming.

#### Guard Rejection Reasons

When the safety guards reject the preview, the status line shows the specific
rejection reason along with an actionable hint. Typical reasons are:

| Reason | Meaning | Recommended Action |
|--------|---------|-------------------|
| **Flatness worsened** | The background model is less flat after correction | Lower `poly_degree`, raise `rbf_smooth`, or draw exclusion polygons around structures |
| **Background chroma worsened** | The color distribution in the background has degraded | Raise `rbf_smooth`, lower `poly_degree`, or add more manual points on dark background |
| **Slope worsened** | The gradient in the background model has degraded | Place manual points on the faint gradient, raise `num_sample_points`, or lower `rbf_smooth` |

Additionally, the info line below the image shows which channels (R, G, B)
were rejected. If `apply_guards` is disabled, the preview can be applied
despite rejection — this is not recommended.

Click **Apply & start resume** to set `bge.method: autobge`, update the AutoBGE
configuration in the Resume YAML, and resume from `BGE`. **Reset** restores the
parameters, polygons, and manual points loaded when the dialog opened. Preview
calculations do not modify FITS files or `config.yaml`.

---

## 5. Viewing Results

### Output Files

After completion, results are located under `<runs_dir>/<run_name>/`:

```
runs/<run_id>/
├── outputs/
│   ├── stacked.fits              # Linear sum image
│   ├── reconstructed_L.fit       # MONO reconstruction
│   ├── stacked_rgb.fits          # OSC RGB
│   ├── stacked_rgb_solve.fits    # WCS solved
│   ├── stacked_rgb_bge.fits      # After BGE (before PCC)
│   ├── stacked_rgb_pcc.fits      # After PCC
│   ├── stacked_rgb_hms.fits      # After HyperMetric Stretch (optional)
│   └── annotated_preview.jpg     # Annotated preview with objects, stars, image data (needs WCS)
├── artifacts/
│   ├── report.html               # Diagnostic report (self-contained, inline SVG)
│   ├── stats.json                # Report summary JSON
│   ├── normalization.json
│   ├── global_registration.json
│   ├── bge.json
│   └── ...
├── logs/
│   └── run_events.jsonl          # Event timeline
└── config.yaml                   # Run configuration snapshot
```

### Diagnostic Report (report.html)

An HTML diagnostic report can be generated via the Run Monitor or Run History:

- **Run Monitor**: Click **Generate Stats**.
- **Run History**: Select a run and generate report.
- **Backend**: `POST /api/runs/<run_id>/stats`

The report includes:
- Normalization/background trends
- Global quality distributions and weights
- Registration drift/CC/rotation
- Reconstruction support/coverage heatmaps
- BGE diagnostics
- Validation metrics
- Pipeline timeline and frame-usage funnel

### Live Image Editor

Open the **Live Editor** from the **Latest image** panel in Run Monitor, or click the image preview. The editor creates and updates a separate `live_edit.fits` working file, so the source FITS remains unchanged.

It provides deterministic image operations, live parameter previews, **Apply**/**Cancel**, undo/redo, repeat, before/current comparison, PNG/FITS export, and the AI chat column beside it. See the full [Live Image Editor guide](guides/live_image_editor_en.md) for the workflow, storage behavior, supported operations, and the role of the AI.

---

## 6. Setting Up Astrometry and PCC

Astrometry (plate solving) and PCC (photometric color calibration) are optional phases that require external data.

### ASTAP (for Astrometry / WCS Plate Solving)

1. **Install ASTAP**: Download the binary from [https://www.hnsky.org/astap.htm](https://www.hnsky.org/astap.htm).
2. **Download star database**: At minimum D50 (for deep-sky) or G18 (for wide-field).
3. **Configure in GUI3**:
   - Tab **Tools → Sub-Tab Astrometry**
   - **ASTAP CLI**: Path to the `astap` binary (e.g., `/usr/local/bin/astap`)
   - **Star Database Dir**: Path to the catalog directory (e.g., `/usr/local/share/astap`)
   - Click **Detect ASTAP** to verify the installation.
   - Alternatively: use **Install CLI** and **Download Catalog** directly from the GUI.

> ASTAP catalogs can also be downloaded directly via GUI3 (Tools → Astrometry → Download Catalog).
> A catalog counts as installed only once it is unpacked completely and its archive is deleted. After an interruption a
> new download continues. Redirects are followed to https addresses only. No checksum is verified: SourceForge publishes
> only MD5 for these files, no SHA-256 sum and no signature.

### Local Gaia DR3 Catalog (for PCC and astrometry fallback)

1. **Catalog data**: The Siril Gaia DR3 XP sampled catalog is required for photometric color calibration and is also the offline fallback catalog for astrometry.
2. **Configure in GUI3**:
   - Tab **Tools → Sub-Tab PCC**
   - **Catalog Dir**: Path to the catalog directory (default: `~/.local/share/siril/siril_cat1_healpix8_xpsamp/`)
   - Click **Download Missing** to download missing catalog chunks (48 chunks, ~2 GB total).
   - The download runs in the background with a progress indicator.

> If the catalog has already been downloaded by [Siril](https://siril.org/), the same folder can be reused.

If ASTAP cannot return a WCS, Tile Compile performs the fallback natively; it
does not start Siril and does not use the network. The stack must contain
`RA`, `DEC`, `FOCALLEN`, and `XPIXSZ` or `YPIXSZ`. The resulting WCS is linear
TAN/CD (without SIP distortion terms).

3. **PCC parameters** (in Parameter Studio):
   - `pcc.source`: `auto` (recommended), `siril`, `vizier_gaia`, or `vizier_apass`
   - `pcc.mag_limit`: Magnitude limit for stars (default: 14.0)
   - `pcc.siril_catalog_dir`: Path to the Siril catalog (if different from default)

### When Catalogs Are Missing

If ASTAP or the local Gaia catalog are not installed:
- Core reconstruction (registration, Forward Drizzle, multiband) still works.
- Astrometry can use either a successful ASTAP solve or the local Gaia fallback; PCC needs the local Gaia catalog (or its configured online source).
- A phase without an available applicable solver/catalog will be marked as `skipped` or fail, depending on configuration.
- BGE (Background Gradient Extraction) works independently of external catalogs.

---

## 7. Raw Stack (Standalone Preprocessing)

The **Raw Stack** sub-tab (under Tools) offers separate linear preprocessing of FITS lights up to a finished stack, independent from the Tile Compile Run Studio.

Pipeline steps:
1. Input Scan
2. Calibration (Bias/Dark/Flat)
3. CFA/Mono Prep
4. Reference Selection
5. Registration
6. Quality Analysis
7. Frame Filtering
8. Stacking (Sigma-Clip/Median/Winsor)
9. Astrometry (optional)
10. BGE (optional)
11. PCC (optional)
12. HyperMetric Stretch (optional)
13. Report

> Detailed documentation: [docs/raw_stack_gui_en.md](raw_stack_gui_en.md)

---

## 8. Run History

Under **Tab History → Sub-Tab Run History**, completed runs can be browsed:

- List of all runs with status, date, frame count
- View run details (configuration, phase status, artifacts)
- Generate reports
- Compare runs
- Open run directory in file manager

---

## 9. AI & MCP

tile_compile has a built-in AI and an MCP server. Both see the same things and
may do the same things; you decide what that is. Without AI the program works
as before.

### Permissions

**Tab Tools → Sub-Tab AI & MCP** sets what the AI and MCP may do:

| Mode | Meaning |
| --- | --- |
| **off** | No AI, no MCP. No request goes to a provider. |
| **read** (default) | The AI sees runs, logs, the config, the scan and images and explains them. It changes nothing. |
| **write** | The AI may also propose changes. You confirm every single one yourself. |

The environment variable `TILE_COMPILE_KI_MODUS` caps the mode from outside.
The AI and MCP are reachable only when the program listens on this computer
(127.0.0.1).

### Provider and key

On the same page you set up **offerings**. An offering is an access to a provider: **Anthropic** or **OpenAI-compatible**. Local model servers are OpenAI-compatible too, for example with the address `http://127.0.0.1:11434/v1`; such an offering can work without a key. Under **What the chat window works with** you choose offering and model.

You enter the key per offering (**Set key**). It is then stored in a file of your user account and is valid only for the address of this offering; the page only shows whether one is present. Instead of entering it, you can hand it to the program in the environment: `ANTHROPIC_API_KEY` for an Anthropic offering or `TILE_COMPILE_KI_<NAME>_KEY` for any offering (`<NAME>` is the offering's identifier in capitals). A variable that is set takes precedence.

**Check connection** sends a short probe. Under **Costs** you find the prices per model, the month's usage and an optional monthly budget; once the budget is reached, the AI no longer answers.

The card **PI storage location** on the same page sets the folder that holds PI memories, run learning data, the AI's conversations and the usage log.

Requests to a provider cost money and send the content the question refers to
(log lines, config, downscaled images) to that provider. Without a usable
offering the program answers itself with what it knows about a place.

### Chat window

The **AI** button in the header or **Alt+K** opens the chat window. It stays
open when you change pages. The AI shows which tools it calls; a click on a
call shows the details. Earlier conversations are in the window's list and can
be searched and deleted.

### Pointing at a place

The **Point** button or **Alt+Z** switches the pointing tool on (Escape
switches it off). A click on a parameter, a run, a phase, a log line, an
artifact, the run image or a scan value opens a small window with questions
about exactly that place. The click does not operate the place. **Continue in
the chat** takes the place into the chat window.

### Confirming proposals (write mode)

When the AI wants to change something, a **card** appears in the chat. It
shows what would happen: for a config change the difference line by line, for
a run what is started, resumed or stopped, for the Live Editor which file is
written.

- **Apply** runs exactly this action once. The result is then shown in the
  card.
- **Dismiss** closes the card without effect.
- A card is valid for 30 minutes. It is also no longer valid when its target
  has changed in the meantime (the config was saved differently, the run has
  another status, the image in the Live Editor was edited further) or when you
  set the mode to read or off. The card then says so and nothing happens.

The AI cannot confirm a card itself. Editing steps in the Live Editor
(brightness, contrast, undo) take effect without a card because they can be
undone; exporting a file needs a card.

Config revisions and runs created this way carry the origin `ki` or `mcp`.

### Connecting your own AI client over MCP

An MCP client on the same computer (for example Claude Code) gets the same
tools as the chat window. The page **AI & MCP** shows the address and a
ready-made command to copy, for Claude Code:

```bash
claude mcp add --transport http tile-compile http://127.0.0.1:8080/mcp
```

For clients that can only start a local program (stdio), the package contains
the bridge `tile_compile_mcp` next to the backend
(`web_backend_cpp/build/tile_compile_mcp`):

```bash
claude mcp add tile-compile -- /path/to/web_backend_cpp/build/tile_compile_mcp --port 8080
```

The bridge only forwards. It does not start tile_compile; when the program is
not running, it tells the client. When the setup requires a token (Docker), it
reads it from the environment variable `TILE_COMPILE_MCP_TOKEN`.

In write mode nothing takes effect immediately over MCP either: the first call
of a tool that changes something returns a preview, which the client shows
you. Only when you agree does the client redeem it with a second call. The
same rules apply to preview and redemption as to a card.

The server brings four prompts: `config_fuer_scan`, `lauf_analysieren`,
`fehler_erklaeren` and `parameter_erklaeren`.

### Log

Every tool call by the AI and over MCP is recorded on this computer: which
tool, when, on which way, with which result, and for a change, which preview
it belongs to. Keys are not in it.

### After the update: old AI data

The former AI integration (the Node sidecar `agent_service`, the "AI & API" card, the "AI Recommendations" view, the AI analysis after a run, Jev, the run chat) has been removed. Node.js is no longer needed to run the application.

On the first start after the update the backend deletes the old PI and AI data:

- the old PI database `pi_store_v2.sqlite` (any version below 10) and, together with it, whatever else is in the PI storage folder (Live Editor sessions, timeline presets, backups). The new database starts empty; nothing is carried over.
- in the PI storage folder the folders `context_chat/`, `run_chat/` and `pi_decisions/`, the files of the removed Jev (`jev_decisions_settings.json` with the Jev key, `jev_decisions.log`), `pi_agent_traffic.log`, `memories.jsonl` and `shadow_predictions.jsonl`,
- `ai_scan_config.json` and the folder `.ai_analyses/` in the backend's runtime directory, plus `.tile_compile/pi_model_capabilities.json` in the project directory,
- in every run folder `artifacts/pi_run_chat_history.json` and `artifacts/pi_outcome_recorded.json`,
- the old entries of the interface in `ui_state.json` and in the browser's storage.

Kept are: `scan_metrics_cache/`, all other files of the run folders (images, caches, provenance, metrics), `ki_gespraeche/` and `ki_verbrauch.jsonl`.

What was deleted and what was left is in the backend log (lines with `[KI Altbestand]`) and under `GET /api/ki/altbestand`.

The program does not delete old keys everywhere. You can remove by hand:

- in `~/.pi/agent/auth.json` the entries you once saved on the former "AI & API" card. The file belongs to the pi agent; other pi programs on the computer share it.
- in the `.env` in the project directory the provider variables that only the removed sidecar read (for example `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`) and its settings (`AI_SCAN_*`, `AI_AGENT_*`). `ANTHROPIC_API_KEY` is still read when the variable is set in the backend's environment.

The new AI reads neither `~/.pi/agent/auth.json` nor the old provider variables.

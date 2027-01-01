# Typical Workflow

The whole work is done in the web interface at `http://127.0.0.1:8080/ui/`, on computer, tablet or phone:

1. **Lights** — choose the folder of FITS lights and press **Scan**. The scan finds frames, resolution and colour mode.
2. **Calibration** and **Parameters** — optional: add dark, bias and flat, choose a situation or load a preset. Key parameters: registration (rotation, transform model), reconstruction (`internal_scale`/`output_scale`, `pixfrac`, coverage gate, multiband), cache retention, Bayer pattern. There is no reconstruction-method selector — every run uses CFA forward drizzle + multiband.
3. **Run monitor** — press **New run**, read the check, **Start now**, and follow the phases. A run can be stopped and resumed from a phase.
4. **Statistics** and **Live editor** — look at the result and its checks, edit and export the picture.

After completion: Results are in `runs/<run_id>/outputs/`. Generate a diagnostic report in **Statistics**.

Full guide: [User Guide](../ui_user_guide_en.md) · Old interface (v3), at `/v3/`: [GUI3 User Guide](../gui3_user_guide_en.md) · Method: [CFA Forward Drizzle + Multiband](cfa_forward_drizzle_pipeline_en.md)

## Pipeline Phases

Reconstruction is CFA forward drizzle + multiband — see
[CFA Forward Drizzle + Multiband](cfa_forward_drizzle_pipeline_en.md) for the
detail. The active phase order:

| Phase | Description |
|----|-------|
| SCAN_INPUT | Input discovery, mode detection, linearity check, disk-space precheck |
| CHANNEL_SPLIT | Channel metadata (Bayer pattern, CFA origin) — no materialized split |
| NORMALIZATION | Per-channel background `B` and scale `P` estimation |
| REGISTRATION | Cascaded global registration |
| NORMALIZED_CACHE | Normalized CFA source cache (metadata-tagged) |
| SAMPLING_GEOMETRY | Sampling plan, direct channel support / `n_eff` / hole coverage, **coverage gate** |
| COMMON_OVERLAP | Common valid-data overlap across accepted frames |
| SOURCE_QUALITY_MAPS | Per-frame source quality maps (pyramid) |
| GLOBAL_QUALITY | Global per-frame quality weights |
| FORWARD_DRIZZLE | CFA forward drizzle → transactional U/R/F/M profile store (CPU or CUDA) |
| MULTIBAND | À-trous fusion to `X_out`, three-way candidate selection, per-channel delivery |
| STACKING | Linear stacking pass-through marker |
| ASTROMETRY | Plate solving / WCS |
| BGE | Optional RGB background gradient extraction before PCC |
| PCC | Photometric color calibration |
| HYPERMETRIC_STRETCH | Optional VeraLux HyperMetric Stretch after PCC |

> The *Process Flow* documents describe the current CFA Forward Drizzle +
> Multiband pipeline, phase by phase.

## Registration Cascade (Fallback Strategy)

| Stage | Method | Typical use case |
|-------|--------|------------------|
| 1 | Primary engine (`triangle_star_matching`) | Normal star-rich frames |
| 2 | Trail endpoint registration | Star trails / rotation-heavy data |
| 3 | AKAZE feature matching | General feature fallback |
| 4 | Robust phase+ECC | Clouds/nebulosity with larger transforms |
| 5 | Hybrid phase+ECC | Weak star matching cases |
| 6 | Identity fallback | Last resort (CC=0, frame retained) |

## Configuration

- Main config file: `tile_compile.yaml`
- Schemas: `tile_compile.schema.json`, `tile_compile.schema.yaml`
- Reference document: [Configuration Reference](../configuration_reference_en.md)
- Practical examples: [Configuration Examples & Best Practices](../configuration_examples_practical_en.md)

### Example profiles

Complete standalone example configs are available under `tile_compile_cpp/examples/`.

- `m42_dwarf2_full_frame.example.yaml`, `m31_dwarf2_full_frame.example.yaml`, `ic434_dwarf2_full_frame.example.yaml` — full-frame DWARF II runs (placeholder paths); the `.demo.yaml` variants carry the paths of the reference machine
- `m42_dwarf2_full_frame_luma.example.yaml`, `m31_dwarf2_full_frame_luma.example.yaml` — the same with luma denoise
- `mono.example.yaml` — MONO data
- `reconstruction_tuning.example.yaml` — drizzle/multiband tuning on top of `tile_compile.yaml`
- `forward_drizzle_streaming.example.yaml` — forward-drizzle streaming (diagnostics)
- `ic434_AI.yaml` — an IC 434 config written with the AI assistant

See also: [Examples README](https://github.com/jeamy/tile_compile/blob/master/tile_compile_cpp/examples/README.md) for the intended use case and tuning focus of each profile.

## Binary Releases (GUI3)

Pre-built GUI3 release bundles are published via [GitHub Releases](https://github.com/jeamy/tile_compile/releases).

Each bundle contains:

- GUI3 frontend (`web_frontend_v3/`)
- Crow backend (`web_backend_cpp/`)
- native C++ tools (`tile_compile_runner`, `tile_compile_cli`, `tile_compile_web_backend`, and the MCP stdio bridge `tile_compile_mcp`)
- launchers for Linux, macOS, and Windows

At runtime, GUI3 uses the local Crow/C++ backend as the process adapter for the C++ runner/CLI.

## Quickstart

### GUI3

Development start from repository root (requires [building from source](../getting_started/installation.md)):

```bash
./start_backend.sh
```

Then open:

```text
http://127.0.0.1:8080/
```

Release bundle start:

- Linux: `start_gui.sh`
- macOS: `start_gui.command`
- Windows: `start_gui.bat`

The launcher copies the bundled payload into a per-user install directory, starts the Crow backend in the foreground, and opens the browser to the local GUI3 URL.

**Installation and update behavior:**

- On first start, the launcher copies all application files to `~/tilecompile/` (Linux/macOS) or `%USERPROFILE%\tilecompile\` (Windows).
- After the first successful start, you can safely delete the downloaded package archive and extracted folder—all data has been copied to your user directory.
- On updates, only the application files (`web_frontend_v3/`, `web_backend_cpp/`, `tile_compile_cpp/`) are replaced; an `agent_service/` folder left by an older package is removed. Your user data (configurations, runs, ASTAP catalog, PCC database) remains untouched.

macOS install note:

- On macOS 15.x (including Sequoia 15.1), Gatekeeper may no longer offer the older right-click override path for unknown developers. If `start_gui.command` or other scripts are blocked, open `System Settings -> Privacy & Security`, scroll to the bottom, and explicitly allow the blocked `start_gui.command` there before starting it again.

Minimum OS versions for the current GUI3 release bundles:

- Linux: x86_64 Linux with `glibc >= 2.39` (Ubuntu 24.04 or equivalent is the safe baseline for the current CI-built ZIPs)
- macOS: macOS 15
- Windows: Windows 10 x64 or newer

Notes:

- macOS release bundles are built with an explicit deployment target and are intended to run from macOS 15 upward.
- Linux bundles do not bundle `glibc`, so older distributions than the current build baseline are not guaranteed to work.
- Node.js is not needed. The AI layer and the MCP server are part of the backend; see [AI & MCP](pi_ai.md).

## Paper Example Data Sources

- M31 lights source for the paper example run (10 GB): [M31 lights](https://wolke.eibrain.org/index.php/s/Z88dmWizEJYjwBe) 
- M31 run source for the paper example run (20 GB): [M31 run](https://wolke.eibrain.org/index.php/s/tfSycSNEzdL7jje)

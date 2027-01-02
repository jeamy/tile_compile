# Tile-Compile

**High-quality astronomical image reconstruction from short-exposure deep-sky datasets.**

!!! tip "Website"
    [tile-compile.eibrain.org](https://tile-compile.eibrain.org/) shows every phase of the pipeline on a real M42 run, with animations from the run's own data, the GUI, short films and 30 raw frames to try as one zip (German and English).

---

## What is Tile-Compile?

Tile-Compile is a scientific-grade image stacking pipeline designed for astrophotography. It reconstructs high-quality images from multiple light frames through:

- **CFA Forward Drizzle + Multiband** — The pipeline's single reconstruction method: CFA-aware forward drizzle with quality maps and a robust sigma clip, then multiband fusion. It runs on the CPU, on CUDA, or on the GPU of an Apple Silicon Mac (Metal), and can resume from any band boundary.
- **Advanced Registration** — Cascaded global + sequential alignment with a plausibility gate and astrometric fallback
- **Background Gradient Extraction (BGE)** — Remove light pollution gradients
- **Photometric Color Calibration (PCC)** — Accurate color using reference stars
- **HyperMetric Stretch (HMS)** — VeraLux-based post-PCC stretch
- **Web interface** — The whole workflow in the browser, on computer, tablet and phone
- **Resumable** — A stopped run goes on from the phase it was in; a finished one can be computed again from almost any phase with other values
- **Built-in AI and MCP server** — Click something and ask: about parameters, runs, logs, scan values and pictures, with a ChatGPT plan, OpenRouter or an API key; changes the AI proposes appear as cards you confirm yourself. An MCP server gives your own AI client the same tools. Optional; the program works without it. See [AI & MCP](guides/pi_ai.md).
- **Live Image Editor** — Non-destructive FITS editing after a run, with live preview, undo/redo, repeatable operations, and a chat for free-text commands

Designed for smart telescope data (DWARF, Seestar, ZWO SeeStar, etc.) but works with any FITS input.

## Quick Start

### Download

```bash
# Linux (with the browser interface)
curl -L -o tile_compile.zip \
  https://github.com/jeamy/tile_compile/releases/latest/download/tile_compile_gui-linux-v0.8.0.zip
unzip tile_compile.zip && cd tile_compile_gui-linux-v0.8.0

# Start (browser opens automatically)
./start_gui.sh  # http://127.0.0.1:8080/ui/
```

Also available: [macOS](getting_started/installation.md), [Windows](getting_started/installation.md), or [build from source](reference/build.md).

### Typical Workflow

1. **Lights** — Choose the folder of FITS lights and scan it; calibration frames are optional
2. **Parameters** — Keep the defaults, choose a situation or load a preset
3. **Run monitor** — Start the run and follow its phases
4. **Statistics** and **Live editor** — Look at the result and its checks, edit and export the picture

## Find the right documentation

### New users

Start with the [Quick Start](getting_started/quickstart.md) (English) or [Schnellstart](getting_started/quickstart_de.md) (German). The [User Guide](ui_user_guide_en.md) walks through scanning, parameters, running a stack, and viewing and editing results step by step, on computer and phone. If you prefer German, use the [Benutzerhandbuch](ui_user_guide_de.md).

Recommended path:

1. Download or install tile_compile.
2. Scan a folder of FITS light frames.
3. Keep the example configuration for the first run.
4. Start and monitor the run.
5. Look at the result in **Statistics** and edit it in the **Live editor**.

### Experienced users

Use the [workflow guide](guides/workflow.md), [configuration reference](configuration_reference_en.md), and [practical examples](configuration_examples_practical_en.md). The **Professional & Technical** section in the site navigation contains phase internals, data flow, resume contracts, and methodology documents.

### Documentation map

The online help is intentionally split into four levels:

- **Start Here** — installation, quick start, and the complete GUI walkthrough.
- **Workflows & Tools** — day-to-day processing, Raw Stack, PI, and Live Image Editor.
- **Configuration** — beginner configuration, full parameter reference, and examples.
- **Professional & Technical** — algorithms, phase artifacts, data flow, resume dependencies, and normative methodology.

### Getting Started

- [Quick Start](getting_started/quickstart.md)
- [Installation](getting_started/installation.md)
- [CLI Reference](reference/cli.md)
- [Configuration](getting_started/configuration.md)

### User Guides

- [User Guide (EN)](ui_user_guide_en.md)
- [Benutzerhandbuch (DE)](ui_user_guide_de.md)
- [Workflow & Pipeline Phases](guides/workflow.md)
- [CFA Forward Drizzle + Multiband](guides/cfa_forward_drizzle_pipeline_en.md)
- [Raw Stack GUI](raw_stack_gui_en.md) — not optimized, retained for legacy reasons
- [AI & MCP (EN)](guides/pi_ai.md) / [KI & MCP (DE)](guides/pi_ai_de.md)
- [Live Image Editor (EN)](guides/live_image_editor_en.md)
- [Live Image Editor (DE)](guides/live_image_editor_de.md)
- Old interface (v3): [user guide (EN)](gui3_user_guide_en.md) / [(DE)](gui3_user_guide_de.md), [PI workflow (EN)](PI/pi_workflow_gui3_en.md) / [(DE)](PI/pi_workflow_gui3.md)

### Configuration

- [Configuration Reference (EN)](configuration_reference_en.md)
- [Configuration Reference (DE)](configuration_reference.md)
- [Practical Examples (EN)](configuration_examples_practical_en.md)
- [Practical Examples (DE)](configuration_examples_practical_de.md)

### Reference

- [Build from Source](reference/build.md)
- [Docker](reference/docker.md)
- [Outputs & Artifacts](reference/outputs.md)
- [Calibration & External Tools](reference/calibration.md)
- [Project Structure](reference/project_structure.md)

### Methodology

- [Forward-Drizzle v2 Target Architecture (DE)](forward_drizzle_v2_zielarchitektur_2026-09-12_de.md)
- [CFA Forward-Drizzle and Multiband as the Single Method — Implementation Plan (DE)](AQMH/aqmh_cfa_forward_drizzle_multiband_implementierungsplan_de.md)
- [Process Flow](process_flow/phase_0_overview.md)

#### Historical records (superseded methods)

- [AQMH Methodology v0.2.1](AQMH/aqmh_methodik_en_v0.2.1.md)
- [TBQR Methodology v3.3.9 (EN)](v3/tile_basierte_qualitatsrekonstruktion_methodik_v_3.3.9_en.md)

### Changelog

- [Release Notes](changelog/releases.md)
- [Detailed Changelog](changelog/detailed_changelog.md)

---

*[View on GitHub](https://github.com/jeamy/tile_compile)*

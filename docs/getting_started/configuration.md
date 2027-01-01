# Configuration

The pipeline is configured via `tile_compile.yaml`.

## Key Sections

- `data` — input handling, frame limits
- `normalization` — background/scale estimation
- `registration` — alignment engine, anchor strategy, prewarp refinements
- `dithering` — dithering diagnostics gate
- `global_metrics` — global frame-weight computation
- `reconstruction` — the reconstruction core: `drizzle.*` (kernel, pixfrac,
  chunking, memory budget), `clipping.*`, `coverage_gate.*`, `multiband.*`,
  `quality.pyramid.*`, `diagnostics.*`
- `astrometry` — plate solving
- `bge` — background gradient extraction
- `pcc` — photometric color calibration; `saturation_rule` (`percentile`, or `white_level` with `saturation_white_fraction`) sets which stars count as saturated
- `hypermetric_stretch` — final non-linear stretch
- `stacking` — per-frame cosmetic correction
- `runtime_limits` — memory, time, worker limits, acceleration backend

There is no `method` section — CFA Forward Drizzle + Multiband is the only
method. A top-level `method:` key is rejected fail-closed; legacy blocks
(`aqmh`, `pipeline`, `tile`, `local_metrics`, `synthetic`, …) are stripped
with a migration warning. `tile_compile_cli migrate-config <in> <out>`
writes a cleaned file.

## GPU backend

```yaml
runtime_limits:
  acceleration_backend: auto  # auto | cuda | metal | opencv_cuda | opencv_opencl | cpu
  parallel_workers: 8
  memory_budget: 2048
```

`auto` prefers CUDA, then OpenCL, then CPU. It never picks `metal` (Apple Silicon, FORWARD_DRIZZLE in float32, results within a tolerance of the CPU): set it explicitly. FORWARD_DRIZZLE has CUDA
acceleration for the geometry/gather hot paths; the CPU path is the
bit-exactness reference and always remains available as fallback.
REGISTRATION remains CPU-only. The effective choice is written to
`artifacts/acceleration_context.json` and shown in live progress logs.

## Schema

Validate with:

```bash
./tile_compile_cli validate-config --path tile_compile.yaml
```

Get schema:

```bash
./tile_compile_cli get-schema
```

## Examples

See `tile_compile_cpp/examples/` for scenario-specific configs:

- `m42_dwarf2_full_frame.example.yaml` / `m31_…` / `ic434_…` — DWARF II full frame (Alt/Az, rotation)
- `m42_dwarf2_full_frame_luma.example.yaml` / `m31_…_luma` — with luma denoise
- `mono.example.yaml` — monochrome workflow
- `reconstruction_tuning.example.yaml` — reconstruction.* tuning reference
- `forward_drizzle_streaming.example.yaml` — streaming diagnostics

The [examples README](https://github.com/jeamy/tile_compile/blob/master/tile_compile_cpp/examples/README.md) describes each file.

## Parameters in the browser

The step **Parameters** of the interface offers:

- Presets and templates of your own
- Situations (Alt/Az, rotation, bright stars, few frames, gradient and more) with suggested values
- A check by the backend before saving

More: [User Guide](../ui_user_guide_en.md#step-3-parameters-and-situations).

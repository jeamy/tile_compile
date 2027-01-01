# Quick Start

## Installation

### Option 1: Pre-built Binaries (Fastest)

Download from [GitHub Releases](https://github.com/jeamy/tile_compile/releases):

```bash
# Linux (with the browser interface)
curl -L -o tile_compile.zip \
  https://github.com/jeamy/tile_compile/releases/latest/download/tile_compile_gui-linux-v0.7.1.zip
unzip tile_compile.zip
cd tile_compile_gui-linux-v0.7.1

# Start (browser opens automatically)
./start_gui.sh  # http://127.0.0.1:8080/ui/
```

### Option 2: Build from Source

```bash
# Clone repository
git clone https://github.com/jeamy/tile_compile.git
cd tile_compile

# Build C++ pipeline
cd tile_compile_cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)

# Optional: Web backend (from tile_compile_cpp/build)
cd ../../web_backend_cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)
```

## Workflow in the browser

1. **Lights** — choose the folder of FITS lights and press **Scan**
2. **Calibration** and **Parameters** — optional: add dark, bias and flat, choose a situation or load a preset
3. **Run monitor** — press **New run**, read the check, **Start now**, follow the phases
4. **Statistics** and **Live editor** — look at the result and its checks, edit and export the picture; all files are in `runs/<run_id>/outputs/`

Full guide, also for phone and tablet: [User Guide](../ui_user_guide_en.md)

When `runtime_limits.acceleration_backend: auto` is used, live progress entries
show the effective execution resources, for example:

```text
PREWARP | progress (50%) | cpu_workers=8 gpu=yes backend=opencv_cuda
REGISTRATION | progress (50%) | cpu_workers=8 gpu=no backend=cpu
```

The GPU is optional; `gpu=no` for REGISTRATION is expected. Verify all selected
phase backends in `runs/<run_id>/artifacts/acceleration_context.json`.

## CLI First Run

```bash
./tile_compile_cpp/build/tile_compile_runner \
  reconstruct \
  --config tile_compile_cpp/tile_compile.yaml \
  --input-dir /path/to/lights \
  --runs-dir ./runs
```

## Resume a Run

```bash
./tile_compile_cpp/build/tile_compile_runner \
  resume-reconstruction \
  --run-dir runs/<run_id> \
  --from-phase PCC
```

See [CLI Reference](cli_reference.md) for all commands.

# Installation

## Option 1: Pre-built Binaries (Recommended)

Download ready-to-use binaries from [GitHub Releases](https://github.com/jeamy/tile_compile/releases):

### GUI3 (Browser Interface — Recommended)

| Platform | Download |
|----------|----------|
| Linux x86_64 (zip) | `tile_compile_gui-linux-v{version}.zip` |
| macOS Apple Silicon | `tile_compile_gui-macos-apple-v{version}.zip` |
| macOS Intel | `tile_compile_gui-macos-intel-v{version}.zip` |
| Windows x64 | `tile_compile_gui-windows-v{version}.zip` |

Up to v0.7.0 the names begin with `tile_compile_gui3-`.

### Linux

```bash
# Download latest release
curl -L -o tile_compile.zip \
  https://github.com/jeamy/tile_compile/releases/latest/download/tile_compile_gui3-linux-v0.7.0.zip

# Extract
unzip tile_compile.zip
cd tile_compile_gui3-linux-v0.7.0

# Start GUI3 (browser opens automatically)
./start_gui.sh  # http://127.0.0.1:8080/
```

### macOS

```bash
# Apple Silicon
curl -L -o tile_compile.zip \
  https://github.com/jeamy/tile_compile/releases/latest/download/tile_compile_gui3-macos-apple-v0.7.0.zip

# Or Intel
curl -L -o tile_compile.zip \
  https://github.com/jeamy/tile_compile/releases/latest/download/tile_compile_gui3-macos-intel-v0.7.0.zip

unzip tile_compile.zip
cd tile_compile_gui3-macos-*/
./start_gui.command  # Browser opens automatically
```

> **macOS note:** If Gatekeeper blocks the launcher: `System Settings → Privacy & Security`, scroll down and allow the blocked entry.

### Windows

1. Download `tile_compile_gui3-windows-v0.7.0.zip`
2. Extract to desired location
3. Run:
   ```cmd
   start_gui.bat
   :: Browser opens automatically at http://127.0.0.1:8080/
   ```

> **First launch:** All application files are copied to `~/tilecompile/` (or `%USERPROFILE%\tilecompile\` on Windows). The downloaded archive can be deleted afterwards. On updates, only application files are replaced — user data (runs, catalogs) is preserved.

> Step-by-step guide: [Web v4 User Guide](../web_v4_user_guide_en.md). Old interface: [GUI3 User Guide](../gui3_user_guide_en.md)

---

## Option 2: Build from Source

### Prerequisites

- C++20 compiler (GCC 13+, Clang 16+, MSVC 2022+ 17.8+)
- CMake 3.21+
- OpenCV 4.x
- CFITSIO
- yaml-cpp
- Eigen3
- nlohmann/json
- spdlog (optional)
- CLI11 (optional)
- Catch2 (optional, for tests)

---

## Linux

### Ubuntu / Debian

```bash
sudo apt update
sudo apt install -y build-essential cmake git \
  libopencv-dev libcfitsio-dev libyaml-cpp-dev \
  libeigen3-dev nlohmann-json3-dev libspdlog-dev \
  libcli11-dev catch2
```

### Fedora / RHEL / Rocky / AlmaLinux

```bash
sudo dnf install -y gcc gcc-c++ cmake git \
  opencv-devel cfitsio-devel yaml-cpp-devel \
  eigen3-devel nlohmann-json-devel spdlog-devel \
  cli11-devel catch2-devel
```

> **Fedora note:** `nlohmann-json-devel` is in the standard repos since Fedora 38. On older releases install via `pip install nlohmann-json` or build from source.

### Arch / Manjaro

```bash
sudo pacman -S base-devel cmake git \
  opencv cfitsio yaml-cpp eigen nlohmann-json \
  spdlog cli11 catch2
```

---

## Build Pipeline

```bash
cd tile_compile_cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)
ctest --output-on-failure
```

### GPU acceleration requirements

GPU acceleration is optional. CPU-only builds remain fully supported. Select
the runtime backend with `runtime_limits.acceleration_backend` (`auto`,
`opencv_cuda`, `opencv_opencl`, or `cpu`). `auto` tries CUDA, then OpenCL, and
finally CPU.

For NVIDIA CUDA, OpenCV must be built with `core/cuda`, `cudawarping`,
`cudaarithm`, and `cudafilters`; installing a CUDA toolkit next to a CPU-only
OpenCV package is not sufficient. For OpenCL, OpenCV must expose `core/ocl` and
the host must provide a working OpenCL ICD/runtime.

| Phase | CUDA | OpenCL | Accelerated operation |
|---|---:|---:|---|
| `SOURCE_QUALITY_MAPS` | Yes | Yes | Local-variance / pyramid filters for the quality maps |
| `FORWARD_DRIZZLE` | Yes | No | Geometry leaf-corner/target-gather batches and dense scatter for the chunked gather |

`REGISTRATION` remains CPU-only; all other phases run on CPU. The CPU path
is the bit-exactness reference and the guaranteed fallback. Runtime logs
expose `cpu_workers`, `gpu`, and `backend`.

### CUDA 13 with OpenCV CUDA 13

An OpenCV-CUDA build records the CUDA version it was compiled with and, by
itself, accepts only that exact toolkit. `cmake/TileCompileOpenCV.cmake`
(used by `tile_compile_cpp` and `web_backend_cpp`) handles this automatically:

- it reads the toolkit version from `nvcc` (`/usr/local/cuda` unless
  `CUDA_TOOLKIT_ROOT_DIR`, `CUDA_NVCC_EXECUTABLE` or `TILE_COMPILE_NVCC_EXECUTABLE`
  name another), and `nvcc` does not need to be on `PATH`;
- a `TILE_COMPILE_OPENCV_DIR` or `OpenCV_DIR` environment variable is taken as
  is; otherwise it checks `/opt/opencv-4.11-cuda<major>`,
  `~/.local/opencv-cuda<major>-4.11`, `~/.local/opencv-cuda-4.11` and
  `~/.local/opencv-cuda`, prefers the one built for exactly the installed
  toolkit, and else takes the first one of the same major version; candidates
  built for another major version are skipped with a status line;
- a newer toolkit of the same major version is accepted (CUDA minor-version
  compatibility), for example OpenCV built against CUDA 13.0 with the CUDA 13.5
  toolkit. CMake then prints
  `OpenCV was built against CUDA 13.0; using CUDA 13.5 (same major version, minor-version compatible)`.
  An older toolkit or another major version is not bridged.

With OpenCV in `/opt/opencv-4.11-cuda13` or `~/.local/opencv-cuda13-4.11` and
`/usr/local/cuda` pointing to CUDA 13.5, no paths are needed. An existing
build directory keeps an `OpenCV_DIR` it chose itself only until the next
configure, so a toolkit upgrade picks the matching OpenCV again:

```bash
rm -rf tile_compile_cpp/build
cmake -S tile_compile_cpp -B tile_compile_cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build tile_compile_cpp/build -j$(nproc)
```

Explicit paths still take precedence, for example
`-DOpenCV_DIR=/opt/opencv-4.11-cuda13/lib64/cmake/opencv4 -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-13.5`.

The configuration summary should show:

```text
TILE_COMPILE_ENABLE_CUDA: ON
TILE_COMPILE_WITH_CUDA: ON
CUDA nvcc: /usr/local/cuda/bin/nvcc
OpenCV: 4.11.0
```

At runtime, `artifacts/acceleration_context.json` records the detected device
and the selected backend for every supported phase. This is the authoritative
way to distinguish a real GPU path from a controlled CPU fallback.

If CMake reports an unsuitable CUDA version, remove the build directory before
reconfiguring so stale `CUDA_*` cache entries cannot point to an older toolkit.

Install to system:

```bash
sudo cmake --install .
```

---

## Docker

Pre-built environment, no host dependencies needed:

```bash
./tile_compile_cpp/scripts/docker_compile_and_run.sh build-image
./tile_compile_cpp/scripts/docker_compile_and_run.sh run-shell
```

Inside the container:

```bash
./tile_compile_runner reconstruct --config tile_compile.yaml --input-dir /mnt/input --runs-dir /mnt/runs
```

---

## Web Backend (Optional, for development)

The GUI3 release bundle includes a pre-built backend. To build the backend manually:

```bash
cd web_backend_cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)

# Start backend
../../start_backend.sh
```

Open http://127.0.0.1:8080/

---

## Documentation Tools (Optional)

Required only for building the documentation site.

### Python tools (all platforms)

```bash
pip install mkdocs mkdocs-material mike
```

### Doxygen + Graphviz

| Distro | Command |
|--------|---------|
| Ubuntu/Debian | `sudo apt install doxygen graphviz` |
| Fedora/RHEL | `sudo dnf install doxygen graphviz` |
| Arch | `sudo pacman -S doxygen graphviz` |
| macOS | `brew install doxygen graphviz` |
| Windows | `choco install doxygen.portable graphviz` |

### Generate documentation

```bash
# C++ API (Doxygen)
cd tile_compile_cpp
doxygen Doxyfile

# Full site (MkDocs)
cd ..
mkdocs serve    # http://127.0.0.1:8000
mkdocs build    # output: site/
```

---

## Verification

```bash
# Check executables
./tile_compile_runner --help
./tile_compile_cli --help

# Validate config
./tile_compile_cli validate-config --path tile_compile.yaml

# Quick scan
./tile_compile_cli scan /path/to/lights --frames-min 30
```

For the full workflow (scan, parameters, run, results), see the [Web v4 User Guide](../web_v4_user_guide_en.md).

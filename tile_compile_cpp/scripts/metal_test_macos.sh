#!/bin/bash
# Build and test the Metal backend on an Apple Silicon Mac.
#
#   scripts/metal_test_macos.sh            build, then run the Metal tests
#   scripts/metal_test_macos.sh --all      build, then run the whole suite
#
# Needs Xcode (the Metal compiler is not part of the Command Line Tools) and,
# from Homebrew: cmake ninja pkg-config eigen cfitsio yaml-cpp nlohmann-json
# catch2 libomp openssl@3. Nothing is installed; missing tools are reported.
# A minimal static OpenCV (the release workflow's options) is built once into
# TC_WORK (default ~/tile_compile_metal).
set -euo pipefail

SRC="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${TC_WORK:-$HOME/tile_compile_metal}"
JOBS="${TC_JOBS:-$(sysctl -n hw.ncpu)}"
export PATH="/opt/homebrew/bin:$PATH"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
export MACOSX_DEPLOYMENT_TARGET=15.0

[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo "needs an Apple Silicon Mac" >&2; exit 1; }
xcrun --find metal >/dev/null || { echo "no Metal compiler under $DEVELOPER_DIR" >&2; exit 1; }
command -v brew >/dev/null || { echo "Homebrew not found" >&2; exit 1; }
missing=()
for f in cmake ninja pkgconf eigen cfitsio yaml-cpp nlohmann-json catch2 libomp openssl@3; do
  brew list --versions "$f" >/dev/null 2>&1 || missing+=("$f")
done
if ((${#missing[@]})); then
  echo "missing Homebrew packages: brew install ${missing[*]}" >&2
  exit 1
fi

mkdir -p "$WORK"
if [[ ! -f "$WORK/opencv-install/lib/cmake/opencv4/OpenCVConfig.cmake" ]]; then
  [[ -d "$WORK/opencv-src" ]] || git clone --depth 1 --branch 4.12.0 \
    https://github.com/opencv/opencv.git "$WORK/opencv-src"
  cmake -S "$WORK/opencv-src" -B "$WORK/opencv-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$WORK/opencv-install" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 -DBUILD_SHARED_LIBS=OFF \
    -DBUILD_LIST=core,imgproc,imgcodecs,calib3d,features2d,flann,photo,video,gapi \
    -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF \
    -DBUILD_opencv_apps=OFF -DBUILD_DOCS=OFF -DBUILD_opencv_python3=OFF \
    -DBUILD_JAVA=OFF -DWITH_CUDA=OFF -DWITH_OPENCL=OFF -DWITH_OPENCLAMDFFT=OFF \
    -DWITH_OPENCLAMDBLAS=OFF -DWITH_FFMPEG=OFF -DWITH_VTK=OFF -DWITH_QT=OFF \
    -DWITH_GTK=OFF -DWITH_PROTOBUF=OFF -DBUILD_PROTOBUF=OFF \
    -DWITH_OBSENSOR=OFF -DWITH_IPP=OFF -DWITH_EIGEN=OFF -DWITH_OPENEXR=OFF \
    -DWITH_AVIF=OFF -DWITH_IMGCODEC_HDR=ON -DWITH_IMGCODEC_PFM=ON \
    -DWITH_IMGCODEC_PXM=ON
  cmake --build "$WORK/opencv-build" -j"$JOBS"
  cmake --install "$WORK/opencv-build"
fi

cmake -S "$SRC" -B "$SRC/build-metal" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTS=ON -DTILE_COMPILE_ENABLE_METAL=ON -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
  -DOpenCV_DIR="$WORK/opencv-install/lib/cmake/opencv4" \
  -DOPENSSL_ROOT_DIR="$(brew --prefix openssl@3)" \
  -DOpenMP_ROOT="$(brew --prefix libomp)"
cmake --build "$SRC/build-metal" --target tile_compile_runner tests -j"$JOBS"

if [[ "${1:-}" == "--all" ]]; then
  "$SRC/build-metal/tests"
else
  "$SRC/build-metal/tests" "[metal-parity]"
fi

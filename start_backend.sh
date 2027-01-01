#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"

BUILD_DIR_DEFAULT="${PROJECT_ROOT}/web_backend_cpp/build"
BUILD_DIR="${BUILD_DIR:-${BUILD_DIR_DEFAULT}}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
BACKEND_BIN="${BACKEND_BIN:-}"
CPP_BUILD_DIR_DEFAULT="${PROJECT_ROOT}/tile_compile_cpp/build"
CPP_BUILD_DIR="${CPP_BUILD_DIR:-${CPP_BUILD_DIR_DEFAULT}}"
# The default toolkit is whatever /usr/local/cuda points to. OpenCV is left to
# CMake (cmake/TileCompileOpenCV.cmake picks the OpenCV-CUDA build whose CUDA
# major version matches that toolkit); TILE_COMPILE_OPENCV_DIR overrides it.
DEFAULT_CUDA_ROOT="/usr/local/cuda"
DEFAULT_CUDA_NVCC="${DEFAULT_CUDA_ROOT}/bin/nvcc"
TILE_COMPILE_OPENCV_DIR="${TILE_COMPILE_OPENCV_DIR:-${OpenCV_DIR:-}}"
TILE_COMPILE_CUDA_TOOLKIT_ROOT_DIR="${TILE_COMPILE_CUDA_TOOLKIT_ROOT_DIR:-${CUDA_TOOLKIT_ROOT_DIR:-}}"
if [[ -z "${TILE_COMPILE_CUDA_TOOLKIT_ROOT_DIR}" && -d "${DEFAULT_CUDA_ROOT}" ]]; then
  TILE_COMPILE_CUDA_TOOLKIT_ROOT_DIR="${DEFAULT_CUDA_ROOT}"
fi
TILE_COMPILE_CUDA_NVCC_EXECUTABLE="${TILE_COMPILE_CUDA_NVCC_EXECUTABLE:-${CUDA_NVCC_EXECUTABLE:-}}"
if [[ -z "${TILE_COMPILE_CUDA_NVCC_EXECUTABLE}" && -x "${DEFAULT_CUDA_NVCC}" ]]; then
  TILE_COMPILE_CUDA_NVCC_EXECUTABLE="${DEFAULT_CUDA_NVCC}"
fi
CLI_BIN="${TILE_COMPILE_CLI:-}"
RUNNER_BIN="${TILE_COMPILE_RUNNER:-}"
CONFIG_PATH_DEFAULT="${PROJECT_ROOT}/tile_compile_cpp/tile_compile.yaml"
CONFIG_PATH="${TILE_COMPILE_CONFIG:-${CONFIG_PATH_DEFAULT}}"
SCHEMA_PATH_DEFAULT="${PROJECT_ROOT}/tile_compile_cpp/tile_compile.schema.yaml"
SCHEMA_PATH="${TILE_COMPILE_SCHEMA:-${SCHEMA_PATH_DEFAULT}}"
PRESETS_DIR_DEFAULT="${PROJECT_ROOT}/tile_compile_cpp/examples"
PRESETS_DIR="${TILE_COMPILE_PRESETS_DIR:-${PRESETS_DIR_DEFAULT}}"
UI_DIR_DEFAULT="${PROJECT_ROOT}/web_frontend_v3"
UI_DIR="${TILE_COMPILE_UI_DIR:-${UI_DIR_DEFAULT}}"
RUNS_DIR_DEFAULT="${PROJECT_ROOT}/runs"
RUNS_DIR="${TILE_COMPILE_RUNS_DIR:-${RUNS_DIR_DEFAULT}}"
ALLOWED_ROOTS_DEFAULT="${PROJECT_ROOT}:${RUNS_DIR}:${PROJECT_ROOT}/tmp"
ALLOWED_ROOTS="${TILE_COMPILE_ALLOWED_ROOTS:-${ALLOWED_ROOTS_DEFAULT}}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
NETWORK="${TILE_COMPILE_NETWORK:-}"
DO_BUILD="1"

usage() {
  cat <<EOF
Usage: $(basename "$0") [options] [-- <extra backend args>]

Options:
  --host <host>         Backend bind host (default: ${HOST})
  --port <port>         Backend port (default: ${PORT})
  --network [address]   Let paired phones and tablets in from the network, listening on
                        this address (default: 0.0.0.0, all). See docs/reference/access.md
  --build-dir <path>    CMake build directory (default: ${BUILD_DIR_DEFAULT})
  --cpp-build-dir <p>   C++ core build directory (default: ${CPP_BUILD_DIR_DEFAULT})
  --backend-bin <path>  Backend binary path (default: <build-dir>/tile_compile_web_backend)
  --build-type <type>   CMake build type (default: ${BUILD_TYPE})
  --runs-dir <path>     Runs directory (default: ${RUNS_DIR_DEFAULT})
  --no-build            Skip cmake configure/build step
  -h, --help            Show this help

Env overrides:
  HOST, PORT, TILE_COMPILE_NETWORK, BUILD_DIR, CPP_BUILD_DIR, BUILD_TYPE, BACKEND_BIN,
  TILE_COMPILE_CLI, TILE_COMPILE_RUNNER,
  TILE_COMPILE_CONFIG, TILE_COMPILE_SCHEMA,
  TILE_COMPILE_PRESETS_DIR, TILE_COMPILE_UI_DIR,
  TILE_COMPILE_RUNS_DIR, TILE_COMPILE_ALLOWED_ROOTS,
  TILE_COMPILE_OPENCV_DIR, TILE_COMPILE_CUDA_TOOLKIT_ROOT_DIR,
  TILE_COMPILE_CUDA_NVCC_EXECUTABLE
EOF
}

EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)
      HOST="$2"; shift 2;;
    --port)
      PORT="$2"; shift 2;;
    --network)
      NETWORK=1
      if [[ $# -gt 1 && "$2" != -* ]]; then HOST="$2"; shift; else HOST="0.0.0.0"; fi
      shift;;
    --build-dir)
      BUILD_DIR="$2"; shift 2;;
    --cpp-build-dir)
      CPP_BUILD_DIR="$2"; shift 2;;
    --backend-bin)
      BACKEND_BIN="$2"; shift 2;;
    --build-type)
      BUILD_TYPE="$2"; shift 2;;
    --runs-dir)
      RUNS_DIR="$2"; shift 2;;
    --no-build)
      DO_BUILD="0"; shift;;
    -h|--help)
      usage; exit 0;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break;;
    *)
      EXTRA_ARGS+=("$1")
      shift;;
  esac
done

# Resolve binary paths after argument parsing so --build-dir/--cpp-build-dir
# overrides are reflected (avoids silently starting a stale default-dir binary).
if [[ -z "${BACKEND_BIN}" ]]; then
  BACKEND_BIN="${BUILD_DIR}/tile_compile_web_backend"
fi
if [[ -z "${CLI_BIN}" ]]; then
  CLI_BIN="${CPP_BUILD_DIR}/tile_compile_cli"
fi
if [[ -z "${RUNNER_BIN}" ]]; then
  RUNNER_BIN="${CPP_BUILD_DIR}/tile_compile_runner"
fi

if [[ -L "${RUNS_DIR}" && ! -e "${RUNS_DIR}" ]]; then
  echo "[backend] Runs directory path is a broken symlink: ${RUNS_DIR}" >&2
  echo "[backend] Fix the symlink target or start with --runs-dir <directory>." >&2
  exit 1
fi

if [[ -e "${RUNS_DIR}" && ! -d "${RUNS_DIR}" ]]; then
  echo "[backend] Runs directory path exists but is not a directory: ${RUNS_DIR}" >&2
  exit 1
fi

mkdir -p "${RUNS_DIR}"

if [[ "${DO_BUILD}" == "1" ]]; then
  mkdir -p "${CPP_BUILD_DIR}"
  CPP_CMAKE_ARGS=(
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}"
  )
  if [[ "$(uname -s)" == "Darwin" ]] && command -v brew >/dev/null 2>&1; then
    _BREW_PREFIX="$(brew --prefix)"
    CPP_CMAKE_ARGS+=("-DCMAKE_PREFIX_PATH=${_BREW_PREFIX}")
  fi
  if [[ -n "${TILE_COMPILE_OPENCV_DIR}" ]]; then
    CPP_CMAKE_ARGS+=("-DOpenCV_DIR=${TILE_COMPILE_OPENCV_DIR}")
  fi
  if [[ -n "${TILE_COMPILE_CUDA_TOOLKIT_ROOT_DIR}" ]]; then
    CPP_CMAKE_ARGS+=("-DCUDA_TOOLKIT_ROOT_DIR=${TILE_COMPILE_CUDA_TOOLKIT_ROOT_DIR}")
  fi
  if [[ -n "${TILE_COMPILE_CUDA_NVCC_EXECUTABLE}" ]]; then
    CPP_CMAKE_ARGS+=("-DCUDA_NVCC_EXECUTABLE=${TILE_COMPILE_CUDA_NVCC_EXECUTABLE}")
  fi

  echo "[backend] Configuring C++ core in ${CPP_BUILD_DIR}"
  cmake -S "${PROJECT_ROOT}/tile_compile_cpp" -B "${CPP_BUILD_DIR}" "${CPP_CMAKE_ARGS[@]}"
  echo "[backend] Building tile_compile_runner and tile_compile_cli"
  cmake --build "${CPP_BUILD_DIR}" --parallel "$(nproc 2>/dev/null || sysctl -n hw.logicalcpu)" --target tile_compile_runner tile_compile_cli

  echo "[backend] Configuring C++ backend in ${BUILD_DIR}"
  BACKEND_CMAKE_ARGS=(-DCMAKE_BUILD_TYPE="${BUILD_TYPE}")
  if [[ "$(uname -s)" == "Darwin" ]] && command -v brew >/dev/null 2>&1; then
    BACKEND_CMAKE_ARGS+=("-DCMAKE_PREFIX_PATH=${_BREW_PREFIX}")
  fi
  cmake -S "${PROJECT_ROOT}/web_backend_cpp" -B "${BUILD_DIR}" "${BACKEND_CMAKE_ARGS[@]}"
  # Only what the start needs: the tests are targets of the same tree.
  echo "[backend] Building tile_compile_web_backend and tile_compile_mcp"
  cmake --build "${BUILD_DIR}" --parallel "$(nproc 2>/dev/null || sysctl -n hw.logicalcpu)" --target tile_compile_web_backend tile_compile_mcp
fi

if [[ ! -x "${BACKEND_BIN}" ]]; then
  echo "[backend] Binary not found or not executable: ${BACKEND_BIN}" >&2
  exit 1
fi
if [[ ! -x "${RUNNER_BIN}" ]]; then
  echo "[backend] Runner binary not found or not executable: ${RUNNER_BIN}" >&2
  exit 1
fi
if [[ ! -x "${CLI_BIN}" ]]; then
  echo "[backend] CLI binary not found or not executable: ${CLI_BIN}" >&2
  exit 1
fi

export TILE_COMPILE_PROJECT_ROOT="${PROJECT_ROOT}"
export TILE_COMPILE_HOST="${HOST}"
export TILE_COMPILE_PORT="${PORT}"
export TILE_COMPILE_NETWORK="${NETWORK}"
export TILE_COMPILE_CLI="${CLI_BIN}"
export TILE_COMPILE_RUNNER="${RUNNER_BIN}"
export TILE_COMPILE_CONFIG="${CONFIG_PATH}"
export TILE_COMPILE_SCHEMA="${SCHEMA_PATH}"
export TILE_COMPILE_PRESETS_DIR="${PRESETS_DIR}"
export TILE_COMPILE_UI_DIR="${UI_DIR}"
export TILE_COMPILE_RUNS_DIR="${RUNS_DIR}"
export TILE_COMPILE_ALLOWED_ROOTS="${ALLOWED_ROOTS}"
export TILE_COMPILE_OPENCV_DIR="${TILE_COMPILE_OPENCV_DIR}"
export TILE_COMPILE_CUDA_TOOLKIT_ROOT_DIR="${TILE_COMPILE_CUDA_TOOLKIT_ROOT_DIR}"
export TILE_COMPILE_CUDA_NVCC_EXECUTABLE="${TILE_COMPILE_CUDA_NVCC_EXECUTABLE}"

BACKEND_CMD=(
  "${BACKEND_BIN}"
)

if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
  BACKEND_CMD+=("${EXTRA_ARGS[@]}")
fi

echo "[backend] Starting: ${BACKEND_CMD[*]}"
if [[ "${HOST}" == "0.0.0.0" ]]; then
  echo "[backend] UI: http://127.0.0.1:${PORT}/ui/ (pair phones and tablets: http://127.0.0.1:${PORT}/pair/)"
else
  echo "[backend] UI: http://${HOST}:${PORT}/ui/"
fi
"${BACKEND_CMD[@]}"

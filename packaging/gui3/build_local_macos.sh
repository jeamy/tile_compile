#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

TAG="${TAG:-local}"
ARTIFACT_PREFIX="${ARTIFACT_PREFIX:-tile_compile_gui3-macos}"
BUILD_TYPE="${BUILD_TYPE:-Release}"
BUILD_SUFFIX="${BUILD_SUFFIX:-build-gui3-release}"
PORT="${PORT:-8080}"
MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"
GUI3_PACKAGE_DEBUG="${GUI3_PACKAGE_DEBUG:-0}"
GUI3_MACOS_SMOKE_TIMEOUT_SECONDS="${GUI3_MACOS_SMOKE_TIMEOUT_SECONDS:-240}"
SKIP_BUILD=0
SKIP_SMOKE=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --tag <tag>            Bundle tag suffix (default: ${TAG})
  --artifact-prefix <p>  Bundle/artifact prefix (default: ${ARTIFACT_PREFIX})
  --build-type <type>    CMake build type (default: ${BUILD_TYPE})
  --build-suffix <name>  Build dir suffix (default: ${BUILD_SUFFIX})
  --port <port>          Smoke-test port (default: ${PORT})
  --macos-target <ver>   macOS deployment target (default: ${MACOSX_DEPLOYMENT_TARGET})
  --skip-build           Skip configure/build
  --skip-smoke           Skip smoke test
  -h, --help             Show this help

Environment overrides:
  TAG, ARTIFACT_PREFIX, BUILD_TYPE, BUILD_SUFFIX, PORT, MACOSX_DEPLOYMENT_TARGET,
  GUI3_PACKAGE_DEBUG, GUI3_MACOS_SMOKE_TIMEOUT_SECONDS
  GUI3_RUNNER_CMAKE_ARGS  extra CMake arguments for tile_compile_cpp
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tag) TAG="$2"; shift 2 ;;
    --artifact-prefix) ARTIFACT_PREFIX="$2"; shift 2 ;;
    --build-type) BUILD_TYPE="$2"; shift 2 ;;
    --build-suffix) BUILD_SUFFIX="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --macos-target) MACOSX_DEPLOYMENT_TARGET="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --skip-smoke) SKIP_SMOKE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

RUNNER_BUILD_DIR="${PROJECT_ROOT}/tile_compile_cpp/${BUILD_SUFFIX}"
BACKEND_BUILD_DIR="${PROJECT_ROOT}/web_backend_cpp/${BUILD_SUFFIX}"
ARTIFACTS_DIR="${PROJECT_ROOT}/artifacts"
BUNDLE_DIR="${PROJECT_ROOT}/bundle"
BUNDLE_NAME="${ARTIFACT_PREFIX}-${TAG}"
ROOT="${BUNDLE_DIR}/${BUNDLE_NAME}"
PAYLOAD="${ROOT}/payload"

require_cmd() {
  local cmd="$1"
  local hint="$2"
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "[gui3-package] Missing required command: ${cmd}" >&2
    echo "[gui3-package] ${hint}" >&2
    exit 1
  fi
}

preflight_macos() {
  if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "[gui3-package] This script must be run on macOS." >&2
    exit 1
  fi

  local macos_major
  macos_major="$(sw_vers -productVersion | awk -F. '{print $1}')"

  require_cmd xcode-select "Install Xcode Command Line Tools with: xcode-select --install"
  if ! xcrun --find clang++ >/dev/null 2>&1; then
    echo "[gui3-package] No macOS C++ compiler found." >&2
    echo "[gui3-package] Install Xcode Command Line Tools with: xcode-select --install" >&2
    exit 1
  fi

  require_cmd cmake "Install CMake, for example with: brew install cmake"
  require_cmd ninja "Install Ninja, for example with: brew install ninja"
  require_cmd pkg-config "Install pkg-config, for example with: brew install pkg-config"
  require_cmd otool "Xcode Command Line Tools are required."
  require_cmd install_name_tool "Xcode Command Line Tools are required."
  require_cmd codesign "Xcode Command Line Tools are required."
  require_cmd ditto "macOS system tool 'ditto' is required."
  require_cmd python3 "Install Python 3, for example with: brew install python"

  # The bundled asio 1.28 is not compatible with OpenSSL 4 (OpenSSL 4 removed
  # OPENSSL_VERSION_NUMBER, so asio falls back to its pre-1.1 code path).
  # Prefer Homebrew's openssl@3 for both CMake projects unless the caller
  # already selected an OpenSSL via OPENSSL_ROOT_DIR.
  if command -v brew >/dev/null 2>&1 && [[ -z "${OPENSSL_ROOT_DIR:-}" ]]; then
    local openssl3_prefix
    openssl3_prefix="$(brew --prefix openssl@3 2>/dev/null || true)"
    if [[ -n "${openssl3_prefix}" && -d "${openssl3_prefix}" ]]; then
      export OPENSSL_ROOT_DIR="${openssl3_prefix}"
      echo "[gui3-package] Using OPENSSL_ROOT_DIR=${OPENSSL_ROOT_DIR}"
    fi
  fi

  if [[ "${macos_major}" -lt 13 ]]; then
    if ! pkg-config --exists opencv4; then
      echo "[gui3-package] OpenCV is not available via the default Homebrew formula on macOS 12." >&2
      echo "[gui3-package] Homebrew currently requires newer macOS releases for its opencv formula." >&2
      echo "[gui3-package] Use macOS 15 for the Homebrew-based path, or provide a working local OpenCV installation with pkg-config metadata." >&2
      exit 1
    fi
  fi
}

build_all() {
  # AppleClang finds Homebrew's keg-only libomp only when told where it is;
  # without it the runner's OpenMP loops run on one thread. collect_macos_libs
  # puts the dylib into the bundle.
  local runner_args=()
  if command -v brew >/dev/null 2>&1 && brew list --versions libomp >/dev/null 2>&1; then
    runner_args+=("-DOpenMP_ROOT=$(brew --prefix libomp)")
  else
    echo "[gui3-package] libomp not installed: building without OpenMP (brew install libomp)" >&2
  fi
  local extra=()
  read -r -a extra <<< "${GUI3_RUNNER_CMAKE_ARGS:-}"
  runner_args+=(${extra[@]+"${extra[@]}"})

  cmake -S "${PROJECT_ROOT}/tile_compile_cpp" -B "${RUNNER_BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET}" \
    -DBUILD_TESTS=OFF \
    ${runner_args[@]+"${runner_args[@]}"}
  cmake --build "${RUNNER_BUILD_DIR}" -j"$(sysctl -n hw.ncpu)"

  cmake -S "${PROJECT_ROOT}/web_backend_cpp" -B "${BACKEND_BUILD_DIR}" -G Ninja \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DCMAKE_OSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET}" \
    -DBUILD_TESTS=OFF \
    -DTILE_COMPILE_BACKEND_STATIC_STDLIB=OFF
  cmake --build "${BACKEND_BUILD_DIR}" -j"$(sysctl -n hw.ncpu)"
}

collect_macos_libs() {
  local root_target="$1"
  local seen_file=""
  local deps_file=""
  local queue=()
  local queue_len=0
  local index=0
  local target=""
  local dep=""
  local resolved=""
  local name=""
  local dst=""

  seen_file="$(mktemp)"
  queue[0]="$root_target"
  queue_len=1

  while [[ "${index}" -lt "${queue_len}" ]]; do
    target="${queue[${index}]}"
    index=$((index + 1))
    if grep -Fqx -- "$target" "$seen_file"; then
      continue
    fi
    if [[ "${GUI3_PACKAGE_DEBUG}" == "1" ]]; then
      echo "[gui3-package] scanning ${target}"
    fi
    printf '%s\n' "$target" >> "$seen_file"

    deps_file="$(mktemp)"
    macos_list_deps "$target" > "$deps_file"
    while IFS= read -r dep || [[ -n "$dep" ]]; do
      name="$(basename "$dep")"
      case "$dep" in
        /usr/lib/*|/System/*) continue ;;
      esac
      if macos_should_skip_bundle_dep "$dep" "$name"; then
        continue
      fi
      resolved="$(resolve_macos_dep_path "$target" "$dep" || true)"
      [[ -n "$resolved" && -f "$resolved" ]] || continue
      dst="${PAYLOAD}/tile_compile_cpp/lib/${name}"
      if [[ ! -f "$dst" ]]; then
        cp "$resolved" "$dst"
        chmod u+w "$dst" || true
      fi
      if ! grep -Fqx -- "$resolved" "$seen_file"; then
        queue[${queue_len}]="$resolved"
        queue_len=$((queue_len + 1))
      fi
    done < "$deps_file"
    rm -f "$deps_file"
    deps_file=""
  done

  rm -f "$seen_file"
}

macos_list_deps() {
  local target="$1"
  otool -L "$target" | tail -n +2 | awk '{print $1}'
}

macos_should_skip_bundle_dep() {
  local dep="$1"
  local name="$2"
  case "$name" in
    libc++*.dylib|libc++abi*.dylib|libstdc++*.dylib|libclang_rt*.dylib|libobjc.A.dylib)
      return 0
      ;;
  esac
  case "$dep" in
    */lib/clang/*)
      return 0
      ;;
  esac
  return 1
}

macos_bundle_ref_for_target() {
  local target="$1"
  local name="$2"
  local target_dir=""
  target_dir="$(cd "$(dirname "$target")" && pwd)"
  case "$target_dir" in
    "${PAYLOAD}/tile_compile_cpp/lib")
      printf '%s\n' "@loader_path/${name}"
      ;;
    "${PAYLOAD}/tile_compile_cpp/build")
      printf '%s\n' "@loader_path/../lib/${name}"
      ;;
    "${PAYLOAD}/web_backend_cpp/build")
      printf '%s\n' "@loader_path/../../tile_compile_cpp/lib/${name}"
      ;;
    *)
      printf '%s\n' "@loader_path/${name}"
      ;;
  esac
}

expand_macos_special_path() {
  local source="$1"
  local candidate="$2"
  local source_dir
  source_dir="$(cd "$(dirname "$source")" && pwd)"
  case "$candidate" in
    @loader_path/*)
      printf '%s\n' "${source_dir}/${candidate#@loader_path/}"
      ;;
    @executable_path/*)
      printf '%s\n' "${source_dir}/${candidate#@executable_path/}"
      ;;
    *)
      printf '%s\n' "$candidate"
      ;;
  esac
}

macos_rpaths_for_target() {
  local target="$1"
  local raw_rpaths=""
  local rpath=""
  raw_rpaths="$(
    otool -l "$target" \
      | awk '
          $1 == "cmd" && $2 == "LC_RPATH" { want = 1; next }
          want && $1 == "path" { print $2; want = 0 }
        '
  )"
  while IFS= read -r rpath; do
    [[ -n "$rpath" ]] || continue
    expand_macos_special_path "$target" "$rpath"
  done <<< "$raw_rpaths"
}

resolve_macos_dep_path() {
  local source="$1"
  local dep="$2"
  local expanded=""
  local name=""
  local source_dir=""
  local resolved_rpaths=""
  local rpath=""

  case "$dep" in
    /usr/lib/*|/System/*)
      return 0
      ;;
  esac

  expanded="$(expand_macos_special_path "$source" "$dep")"
  if [[ "$expanded" = /* && -f "$expanded" ]]; then
    printf '%s\n' "$expanded"
    return 0
  fi

  name="$(basename "$dep")"
  resolved_rpaths="$(macos_rpaths_for_target "$source")"
  while IFS= read -r rpath; do
    [[ -n "$rpath" ]] || continue
    expanded="$(expand_macos_special_path "$source" "$rpath")/${name}"
    if [[ -f "$expanded" ]]; then
      printf '%s\n' "$expanded"
      return 0
    fi
  done <<< "$resolved_rpaths"

  source_dir="$(cd "$(dirname "$source")" && pwd)"
  if [[ -f "${source_dir}/${name}" ]]; then
    printf '%s\n' "${source_dir}/${name}"
    return 0
  fi

  return 1
}

verify_macos_bundle_refs() {
  local target=""
  local dep=""
  local bad=0
  local targets_file=""
  local deps_file=""

  targets_file="$(mktemp)"
  find "${PAYLOAD}" -type f \( -perm -111 -o -name "*.dylib" -o -name "*.so*" \) -print > "$targets_file"

  while IFS= read -r target || [[ -n "$target" ]]; do
    [[ -n "$target" ]] || continue
    deps_file="$(mktemp)"
    macos_list_deps "$target" > "$deps_file"
    while IFS= read -r dep || [[ -n "$dep" ]]; do
      local name=""
      case "$dep" in
        /usr/lib/*|/System/*|@loader_path/*|@executable_path/*)
          continue
          ;;
      esac
      if [[ "$dep" == @rpath/* ]]; then
        name="$(basename "$dep")"
        if ! macos_should_skip_bundle_dep "$dep" "$name" && [[ ! -f "${PAYLOAD}/tile_compile_cpp/lib/${name}" ]]; then
          echo "[gui3-package] Missing bundled @rpath dependency in ${target}: ${dep}" >&2
          bad=1
        fi
        continue
      fi
      if [[ "$dep" == /opt/homebrew/* || "$dep" == /usr/local/opt/* || "$dep" == /usr/local/Cellar/* ]]; then
        name="$(basename "$dep")"
        if ! macos_should_skip_bundle_dep "$dep" "$name" && [[ ! -f "${PAYLOAD}/tile_compile_cpp/lib/${name}" ]]; then
          echo "[gui3-package] Missing bundled Homebrew dependency in ${target}: ${dep}" >&2
          bad=1
        fi
      fi
    done < "$deps_file"
    rm -f "$deps_file"
    deps_file=""
  done < "$targets_file"

  rm -f "$targets_file"

  if [[ "$bad" != "0" ]]; then
    echo "[gui3-package] Bundle verification failed." >&2
    exit 1
  fi
}

rewrite_macos_bundle_refs() {
  local targets_file=""
  local deps_file=""
  local target=""
  local dep=""
  local name=""
  local bundled=""
  local new_ref=""

  targets_file="$(mktemp)"
  find "${PAYLOAD}" -type f \( -perm -111 -o -name "*.dylib" -o -name "*.so*" \) -print > "$targets_file"

  while IFS= read -r target || [[ -n "$target" ]]; do
    [[ -n "$target" ]] || continue

    if [[ "$target" == "${PAYLOAD}/tile_compile_cpp/lib/"*".dylib" ]]; then
      name="$(basename "$target")"
      install_name_tool -id "@loader_path/${name}" "$target"
    fi

    deps_file="$(mktemp)"
    macos_list_deps "$target" > "$deps_file"
    while IFS= read -r dep || [[ -n "$dep" ]]; do
      [[ -n "$dep" ]] || continue
      case "$dep" in
        /usr/lib/*|/System/*|@loader_path/*|@executable_path/*)
          continue
          ;;
      esac
      name="$(basename "$dep")"
      bundled="${PAYLOAD}/tile_compile_cpp/lib/${name}"
      if [[ ! -f "$bundled" ]]; then
        continue
      fi
      new_ref="$(macos_bundle_ref_for_target "$target" "$name")"
      if [[ "$dep" != "$new_ref" ]]; then
        install_name_tool -change "$dep" "$new_ref" "$target"
      fi
    done < "$deps_file"
    rm -f "$deps_file"
    deps_file=""
  done < "$targets_file"

  rm -f "$targets_file"
}

# install_name_tool voids the code signature, and Apple Silicon kills a process
# that loads such a file (SIGKILL, "Code Signature Invalid"). Sign everything
# again, ad hoc, libraries first.
sign_macos_bundle() {
  local f
  for f in "${PAYLOAD}/tile_compile_cpp/lib/"*.dylib \
      "${PAYLOAD}/tile_compile_cpp/build/"tile_compile_* \
      "${PAYLOAD}/web_backend_cpp/build/"tile_compile_*; do
    [[ -f "$f" ]] || continue
    otool -h "$f" >/dev/null 2>&1 || continue
    codesign --force --sign - "$f"
    codesign --verify --strict "$f"
  done
}

# The smoke test starts the backend only; the runner has to start as well.
check_macos_bundle_starts() {
  local bin
  for bin in tile_compile_runner tile_compile_cli; do
    if ! "${PAYLOAD}/tile_compile_cpp/build/${bin}" --version >/dev/null; then
      echo "[gui3-package] Bundled ${bin} does not start" >&2
      exit 1
    fi
  done
}

assemble_bundle() {
  rm -rf "${ROOT}"
  mkdir -p "${ARTIFACTS_DIR}" "${PAYLOAD}/tile_compile_cpp/build" "${PAYLOAD}/tile_compile_cpp/lib" "${PAYLOAD}/web_backend_cpp/build"
  cp "${PROJECT_ROOT}/packaging/gui3/start_gui3.sh" "${ROOT}/start_gui3.sh"
  cp "${PROJECT_ROOT}/packaging/gui3/start_gui3.command" "${ROOT}/start_gui3.command"
  chmod +x "${ROOT}/start_gui3.sh" "${ROOT}/start_gui3.command"
  cp -a "${PROJECT_ROOT}/web_frontend_v3" "${PAYLOAD}/"
  if [[ -f "${PROJECT_ROOT}/web_frontend_v4/index.html" ]]; then cp -a "${PROJECT_ROOT}/web_frontend_v4" "${PAYLOAD}/"; fi
  # Doku fuer das KI-Werkzeug tc_doku und die MCP-Ressource tc://doku/<kennung>
  mkdir -p "${PAYLOAD}/web_backend_cpp/docs"
  cp "${PROJECT_ROOT}/docs/"web_v4_user_guide_*.md "${PROJECT_ROOT}/docs/"gui3_user_guide_*.md "${PROJECT_ROOT}/docs/"configuration_reference*.md "${PROJECT_ROOT}/docs/"configuration_examples_practical_*.md "${PROJECT_ROOT}/docs/"raw_stack_gui_*.md "${PAYLOAD}/web_backend_cpp/docs/"
  cp -a "${PROJECT_ROOT}/tile_compile_cpp/examples" "${PAYLOAD}/tile_compile_cpp/"
  cp "${PROJECT_ROOT}/tile_compile_cpp/tile_compile.yaml" "${PAYLOAD}/tile_compile_cpp/"
  cp "${PROJECT_ROOT}/tile_compile_cpp/tile_compile.schema.yaml" "${PAYLOAD}/tile_compile_cpp/"
  cp "${PROJECT_ROOT}/tile_compile_cpp/tile_compile.schema.json" "${PAYLOAD}/tile_compile_cpp/"
  cp "${RUNNER_BUILD_DIR}/tile_compile_runner" "${PAYLOAD}/tile_compile_cpp/build/"
  cp "${RUNNER_BUILD_DIR}/tile_compile_cli" "${PAYLOAD}/tile_compile_cpp/build/"
  cp "${BACKEND_BUILD_DIR}/tile_compile_web_backend" "${PAYLOAD}/web_backend_cpp/build/"
  cp "${BACKEND_BUILD_DIR}/tile_compile_mcp" "${PAYLOAD}/web_backend_cpp/build/"
  echo "[gui3-package] Collecting macOS runtime libraries"
  collect_macos_libs "${PAYLOAD}/tile_compile_cpp/build/tile_compile_runner"
  collect_macos_libs "${PAYLOAD}/tile_compile_cpp/build/tile_compile_cli"
  collect_macos_libs "${PAYLOAD}/web_backend_cpp/build/tile_compile_web_backend"
  collect_macos_libs "${PAYLOAD}/web_backend_cpp/build/tile_compile_mcp"
  find "${PAYLOAD}/tile_compile_cpp/lib" -type f \( \
      -name "libc++*.dylib" -o \
      -name "libc++abi*.dylib" -o \
      -name "libstdc++*.dylib" -o \
      -name "libclang_rt*.dylib" \) -delete
  echo "[gui3-package] Rewriting macOS bundled library references"
  rewrite_macos_bundle_refs
  printf '%s\n' "${TAG}" > "${PAYLOAD}/.gui3-release-tag"
  echo "[gui3-package] Verifying bundled library references"
  verify_macos_bundle_refs
  echo "[gui3-package] Signing bundled binaries (ad hoc)"
  sign_macos_bundle
  check_macos_bundle_starts
  ditto -c -k --sequesterRsrc --keepParent "${ROOT}" "${ARTIFACTS_DIR}/${BUNDLE_NAME}.zip"
}

smoke_test() {
  local root="${ROOT}"
  local backend_bin="${PAYLOAD}/web_backend_cpp/build/tile_compile_web_backend"
  local lib_dir="${PAYLOAD}/tile_compile_cpp/lib"

  echo "[gui3-package] Smoke test: otool -L backend"
  otool -L "${backend_bin}" || true
  echo "[gui3-package] Smoke test: otool -L runner"
  otool -L "${PAYLOAD}/tile_compile_cpp/build/tile_compile_runner" || true

  echo "[gui3-package] Smoke test: direct binary load check"
  local dyld_path="${lib_dir}"
  if [[ -d "${PAYLOAD}/web_backend_cpp/lib" ]]; then
    dyld_path="${dyld_path}:${PAYLOAD}/web_backend_cpp/lib"
  fi
  DYLD_LIBRARY_PATH="${dyld_path}" \
    TILE_COMPILE_PROJECT_ROOT="${PAYLOAD}" \
    TILE_COMPILE_UI_DIR="${PAYLOAD}/web_frontend_v3" \
    TILE_COMPILE_HOST="127.0.0.1" \
    TILE_COMPILE_PORT="$((PORT + 1))" \
    TILE_COMPILE_RUNS_DIR="/tmp/gui3_smoke_runs" \
    TILE_COMPILE_CLI="${PAYLOAD}/tile_compile_cpp/build/tile_compile_cli" \
    TILE_COMPILE_RUNNER="${PAYLOAD}/tile_compile_cpp/build/tile_compile_runner" \
    TILE_COMPILE_CONFIG="${PAYLOAD}/tile_compile_cpp/tile_compile.yaml" \
    TILE_COMPILE_SCHEMA="${PAYLOAD}/tile_compile_cpp/tile_compile.schema.yaml" \
    TILE_COMPILE_PRESETS_DIR="${PAYLOAD}/tile_compile_cpp/examples" \
    "${backend_bin}" >/tmp/out_gui3_bincheck.txt 2>&1 &
  local bin_pid=$!
  sleep 3
  if kill -0 "${bin_pid}" 2>/dev/null; then
    echo "[gui3-package] Binary started OK (pid=${bin_pid}), stopping..."
    kill "${bin_pid}" 2>/dev/null || true
    wait "${bin_pid}" 2>/dev/null || true
  else
    wait "${bin_pid}" 2>/dev/null || true
    local bin_exit=$?
    echo "[gui3-package] Binary exited early with code ${bin_exit}"
  fi
  cat /tmp/out_gui3_bincheck.txt 2>/dev/null || true
  echo "[gui3-package] Smoke test: direct binary load check done"
  pkill -f tile_compile_web_backend 2>/dev/null || true

  export HOME="${PROJECT_ROOT}/smoke-home-macos"
  export TILE_COMPILE_GUI3_NO_BROWSER=1
  export TILE_COMPILE_GUI3_PORT="${PORT}"
  rm -rf "${HOME}"
  mkdir -p "${HOME}"
  export SMOKE_START_SCRIPT="${root}/start_gui3.sh"
  bash "${root}/start_gui3.sh" >/tmp/out_gui3_smoke_macos.txt 2>&1 &
  local start_pid=$!
  trap 'kill "${start_pid}" 2>/dev/null || true; pkill -f tile_compile_web_backend 2>/dev/null || true' EXIT

  # Early-exit diagnostic: check if start_gui3.sh crashed within 15s
  sleep 15
  if ! kill -0 "${start_pid}" 2>/dev/null; then
    wait "${start_pid}" 2>/dev/null || true
    local start_exit=$?
    echo "[gui3-package] start_gui3.sh exited early with code ${start_exit}" >&2
    echo "=== start_gui3.sh output ===" >&2
    cat /tmp/out_gui3_smoke_macos.txt >&2 || true
    echo "=== end output ===" >&2
    exit 1
  fi
  echo "[gui3-package] start_gui3.sh still running after 15s, polling API..."

  START_PID_ENV="${start_pid}" \
    SMOKE_TIMEOUT_SECONDS="${GUI3_MACOS_SMOKE_TIMEOUT_SECONDS}" \
    python3 - <<'PY'
import json
import os
import sys
import time
from urllib.request import Request, urlopen

port = os.environ["TILE_COMPILE_GUI3_PORT"]
state_url = f"http://127.0.0.1:{port}/api/app/state"
validate_url = f"http://127.0.0.1:{port}/api/config/validate"
start_pid = os.environ.get("START_PID_ENV", "")
timeout_seconds = int(os.environ.get("SMOKE_TIMEOUT_SECONDS", "240"))
deadline = time.time() + timeout_seconds
last_check = 0
last_error = None
while time.time() < deadline:
    try:
        with urlopen(state_url, timeout=2) as resp:
            data = json.load(resp)
            assert isinstance(data, dict)
            break
    except Exception as exc:
        last_error = exc
        # Every 10s, check if start_gui3.sh is still alive
        if time.time() - last_check > 10:
            last_check = time.time()
            if start_pid:
                try:
                    os.kill(int(start_pid), 0)
                except ProcessLookupError:
                    print("ERROR: start_gui3.sh process has exited!", file=sys.stderr)
                    try:
                        with open("/tmp/out_gui3_smoke_macos.txt") as f:
                            print(f.read(), file=sys.stderr)
                    except Exception:
                        pass
                    raise SystemExit("backend smoke test failed - start_gui3.sh exited")
                except PermissionError:
                    pass
        time.sleep(1)
else:
    try:
        with open("/tmp/out_gui3_smoke_macos.txt") as f:
            print(f.read(), file=sys.stderr)
    except Exception:
        pass
    if last_error is not None:
        print(f"Last API error: {last_error!r}", file=sys.stderr)
    raise SystemExit(
        f"backend smoke test failed after {timeout_seconds}s"
    )

payload = json.dumps({"yaml": "pipeline:\n  mode: production\nnormalization:\n  enabled: true\n"}).encode("utf-8")
req = Request(validate_url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
with urlopen(req, timeout=10) as resp:
    result = json.load(resp)
    assert isinstance(result, dict)
    assert "ok" in result
PY
  python3 "${PROJECT_ROOT}/packaging/gui3/check_web_pages.py" "${PORT}"
  kill "${start_pid}" 2>/dev/null || true
  wait "${start_pid}" 2>/dev/null || true
  pkill -f tile_compile_web_backend 2>/dev/null || true
  trap - EXIT
}

main() {
  preflight_macos
  echo "[gui3-package] Using macOS deployment target ${MACOSX_DEPLOYMENT_TARGET}"
  [[ "${SKIP_BUILD}" == "1" ]] || build_all
  assemble_bundle
  [[ "${SKIP_SMOKE}" == "1" ]] || smoke_test
  echo "[gui3-package] Created ${ARTIFACTS_DIR}/${BUNDLE_NAME}.zip"
}

main

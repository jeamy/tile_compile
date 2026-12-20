#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${SCRIPT_DIR}"

# Load .env for default values (INPUT_DIR, RUNS_DIR, HOST_PORT, etc.)
if [[ -f "${PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${PROJECT_ROOT}/.env"
  set +a
fi

IMAGE_TAG="${IMAGE_TAG:-tile-compile-web-backend:ubuntu24.04}"
CONTAINER_NAME="${CONTAINER_NAME:-tile-compile-web-backend}"
HOST_PORT="${HOST_PORT:-8080}"
INPUT_DIR="${INPUT_DIR:-${PROJECT_ROOT}/tmp/docker-input}"
RUNS_DIR="${RUNS_DIR:-${PROJECT_ROOT}/tmp/docker-runs}"
ASTAP_DATA_DIR="${ASTAP_DATA_DIR:-${PROJECT_ROOT}/tmp/docker-astap}"
SIRIL_CATALOG_DIR="${SIRIL_CATALOG_DIR:-${PROJECT_ROOT}/tmp/docker-siril}"
EXTRA_ALLOWED_ROOTS="${EXTRA_ALLOWED_ROOTS:-}"
ENV_FILE="${ENV_FILE:-}"
NO_AGENT="${NO_AGENT:-0}"
# Address on the host the port is published on. 127.0.0.1 keeps the backend
# (which has no login) off the LAN and is the condition for the built-in KI
# and /mcp. 0.0.0.0 opens it to the LAN and switches both off.
DOCKER_BIND="${TILE_COMPILE_DOCKER_BIND:-127.0.0.1}"
KI_DIR="${KI_DIR:-${PROJECT_ROOT}/tmp/docker-ki}"
MCP_TOKEN_FILE="${MCP_TOKEN_FILE:-${PROJECT_ROOT}/.tile_compile_mcp_token}"
DRY_RUN="${TILE_COMPILE_DOCKER_DRY_RUN:-0}"

# Resolve .env: explicit --env-file > root .env
if [[ -z "${ENV_FILE}" ]]; then
  ENV_FILE="${PROJECT_ROOT}/.env"
fi

usage() {
  cat <<EOF
Usage: $(basename "$0") [options]

Options:
  --image-tag <tag>        Docker image tag (default: ${IMAGE_TAG})
  --name <name>            Container name (default: ${CONTAINER_NAME})
  --port <port>            Host port mapped to container 8080 (default: ${HOST_PORT})
  --bind <address>         Host address the port is published on (default: ${DOCKER_BIND});
                           anything but 127.0.0.1 switches the built-in KI and /mcp off
  --input-dir <path>       Host input data directory mount (default: ${INPUT_DIR})
  --runs-dir <path>        Host runs output directory mount (default: ${RUNS_DIR})
  --extra-root <path>      Additional allowed root inside container at /data/extra
  --env-file <path>        Path to .env file with API keys (default: ${ENV_FILE})
  --no-agent               Disable PI AI sidecar in container
  --no-build               Skip docker build
  --dry-run                Print the docker run command and start nothing
  -h, --help               Show this help

Environment overrides:
  IMAGE_TAG, CONTAINER_NAME, HOST_PORT, INPUT_DIR, RUNS_DIR,
  EXTRA_ALLOWED_ROOTS, ENV_FILE, NO_AGENT, TILE_COMPILE_DOCKER_BIND,
  KI_DIR (settings, keys and conversations of the KI), TILE_COMPILE_MCP_TOKEN
  (default: generated once into ${MCP_TOKEN_FILE})
EOF
}

DO_BUILD=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --image-tag) IMAGE_TAG="$2"; shift 2 ;;
    --name) CONTAINER_NAME="$2"; shift 2 ;;
    --port) HOST_PORT="$2"; shift 2 ;;
    --bind) DOCKER_BIND="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; DO_BUILD=0; shift ;;
    --input-dir) INPUT_DIR="$2"; shift 2 ;;
    --runs-dir) RUNS_DIR="$2"; shift 2 ;;
    --extra-root) EXTRA_ALLOWED_ROOTS="$2"; shift 2 ;;
    --env-file) ENV_FILE="$2"; shift 2 ;;
    --no-agent) NO_AGENT=1; shift ;;
    --no-build) DO_BUILD=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

# KI and /mcp only when the port is published on the host's loopback
# (docs/api/ki_mcp_contract_de.md, section 8).
KI_FLAGS=()
if [[ "${DOCKER_BIND}" == "127.0.0.1" ]]; then
  if [[ -z "${TILE_COMPILE_MCP_TOKEN:-}" ]]; then
    if [[ ! -s "${MCP_TOKEN_FILE}" ]]; then
      (umask 077 && head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "${MCP_TOKEN_FILE}")
      echo "[docker] MCP token written to ${MCP_TOKEN_FILE}"
    fi
    chmod 600 "${MCP_TOKEN_FILE}"
    TILE_COMPILE_MCP_TOKEN="$(cat "${MCP_TOKEN_FILE}")"
  fi
  export TILE_COMPILE_MCP_TOKEN
  KI_FLAGS=(
    -v "${KI_DIR}:/data/ki"
    --add-host=host.docker.internal:host-gateway
    -e TILE_COMPILE_KI_CONTAINER=1
    -e TILE_COMPILE_PUBLIC_PORT="${HOST_PORT}"
    -e TILE_COMPILE_KI_CONFIG_DIR=/data/ki/config
    -e TILE_COMPILE_KI_DATA_DIR=/data/ki/data
    # By name only: the value comes from the environment and stays out of the process list.
    -e TILE_COMPILE_MCP_TOKEN
  )
  # Provider keys from the environment or .env reach the backend by name only:
  # ANTHROPIC_API_KEY and TILE_COMPILE_KI_<NAME>_KEY (one per offering).
  while IFS= read -r key_name; do
    [[ -n "${!key_name}" ]] && KI_FLAGS+=(-e "${key_name}")
  done < <(compgen -e | grep -E '^(ANTHROPIC_API_KEY|TILE_COMPILE_KI_[A-Z0-9_]+_KEY)$' || true)
  echo "[docker] KI and /mcp enabled (port published on 127.0.0.1 only)"
else
  echo "[docker] Port published on ${DOCKER_BIND}: built-in KI and /mcp are off"
fi

if [[ "${DRY_RUN}" != "1" ]]; then
  mkdir -p "${INPUT_DIR}" "${RUNS_DIR}" "${ASTAP_DATA_DIR}" "${SIRIL_CATALOG_DIR}"
  if [[ ${#KI_FLAGS[@]} -gt 0 ]]; then mkdir -p "${KI_DIR}"; fi
fi

if [[ "${DO_BUILD}" == "1" ]]; then
  echo "[docker] Building ${IMAGE_TAG}"
  docker build -t "${IMAGE_TAG}" -f "${PROJECT_ROOT}/docker/ubuntu24.04/Dockerfile" "${PROJECT_ROOT}"
fi

if [[ "${DRY_RUN}" != "1" ]] && docker ps -a --format '{{.Names}}' | grep -qx "${CONTAINER_NAME}"; then
  echo "[docker] Removing existing container ${CONTAINER_NAME}"
  docker rm -f "${CONTAINER_NAME}" >/dev/null
fi

ALLOWED_ROOTS="/opt/tile_compile:/data/input:/data/runs:/data/astap:/data/siril:/tmp"
MOUNT_EXTRA=()
if [[ -n "${EXTRA_ALLOWED_ROOTS}" ]]; then
  if [[ "${DRY_RUN}" != "1" ]]; then mkdir -p "${EXTRA_ALLOWED_ROOTS}"; fi
  MOUNT_EXTRA=(-v "${EXTRA_ALLOWED_ROOTS}:/data/extra")
  ALLOWED_ROOTS="${ALLOWED_ROOTS}:/data/extra"
fi

# Build env-file and agent flags
ENV_FILE_FLAGS=()
if [[ -f "${ENV_FILE}" ]]; then
  echo "[docker] Mounting .env from ${ENV_FILE}"
  ENV_FILE_FLAGS+=(
    -v "${ENV_FILE}:/opt/tile_compile/.env:ro"
  )
else
  echo "[docker] WARNING: .env not found at ${ENV_FILE} – sidecar will run without API keys"
fi
AGENT_FLAGS=()
if [[ "${NO_AGENT}" == "1" ]]; then
  AGENT_FLAGS=(-e TILE_COMPILE_AI_AGENT_AUTOSTART=0)
  echo "[docker] PI AI sidecar disabled"
fi

RUN=(docker run -d)
if [[ "${DRY_RUN}" == "1" ]]; then RUN=(echo docker run -d); fi

echo "[docker] Starting ${CONTAINER_NAME} on http://127.0.0.1:${HOST_PORT}/ui/"
"${RUN[@]}" \
  --name "${CONTAINER_NAME}" \
  -p "${DOCKER_BIND}:${HOST_PORT}:8080" \
  -v "${INPUT_DIR}:/data/input" \
  -v "${RUNS_DIR}:/data/runs" \
  -v "${ASTAP_DATA_DIR}:/data/astap" \
  -v "${SIRIL_CATALOG_DIR}:/data/siril" \
  "${MOUNT_EXTRA[@]}" \
  "${ENV_FILE_FLAGS[@]}" \
  "${AGENT_FLAGS[@]}" \
  "${KI_FLAGS[@]}" \
  -e TILE_COMPILE_DOCKER_BIND="${DOCKER_BIND}" \
  -e TILE_COMPILE_PROJECT_ROOT="/opt/tile_compile" \
  -e TILE_COMPILE_HOST="0.0.0.0" \
  -e TILE_COMPILE_PORT="8080" \
  -e TILE_COMPILE_ALLOWED_ROOTS="${ALLOWED_ROOTS}" \
  -e TILE_COMPILE_RUNS_DIR="/data/runs" \
  -e TILE_COMPILE_INPUT_DIR="/data/input" \
  -e TILE_COMPILE_ASTAP_DATA_DIR="/data/astap" \
  -e TILE_COMPILE_SIRIL_CATALOG_DIR="/data/siril" \
  -e TILE_COMPILE_UI_DIR="/opt/tile_compile/web_frontend_v3" \
  -e TILE_COMPILE_CONFIG="/opt/tile_compile/tile_compile_cpp/tile_compile.yaml" \
  -e TILE_COMPILE_SCHEMA="/opt/tile_compile/tile_compile_cpp/tile_compile.schema.yaml" \
  -e TILE_COMPILE_PRESETS_DIR="/opt/tile_compile/tile_compile_cpp/examples" \
  -e TILE_COMPILE_CLI="/opt/tile_compile/tile_compile_cpp/build/tile_compile_cli" \
  -e TILE_COMPILE_RUNNER="/opt/tile_compile/tile_compile_cpp/build/tile_compile_runner" \
  "${IMAGE_TAG}" | { if [[ "${DRY_RUN}" == "1" ]]; then cat; else cat >/dev/null; fi; }

if [[ "${DRY_RUN}" == "1" ]]; then exit 0; fi

echo "[docker] Container logs:"
docker logs --tail 30 "${CONTAINER_NAME}" || true
echo "[docker] Open: http://127.0.0.1:${HOST_PORT}/ui/"

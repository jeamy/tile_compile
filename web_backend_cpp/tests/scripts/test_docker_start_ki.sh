#!/usr/bin/env bash
# Die Docker-Start-Skripte veroeffentlichen auf 127.0.0.1 und schalten den Container-Modus der
# KI nur dann ein (docs/api/ki_mcp_contract_de.md, Abschnitt 8). Startet kein Docker.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

fail() { echo "FAIL: $1" >&2; exit 1; }

run_script() {
  # Keine .env des Checkouts, kein Token aus der Umgebung des Aufrufers.
  env -u TILE_COMPILE_NETWORK -u TILE_COMPILE_PUBLIC_ADDRESSES -u TILE_COMPILE_MCP_TOKEN -u TILE_COMPILE_DOCKER_BIND -u HOST_PORT \
    ENV_FILE="${WORK}/keine.env" DATA_DIR="${WORK}/data" MCP_TOKEN_FILE="${WORK}/token" KI_DIR="${WORK}/ki" \
    INPUT_DIR="${WORK}/in" RUNS_DIR="${WORK}/runs" ASTAP_DATA_DIR="${WORK}/astap" SIRIL_CATALOG_DIR="${WORK}/siril" \
    bash "${REPO_ROOT}/start_gui3_docker.sh" --dry-run --port 18123 "$@"
}

# Vorgabe: Loopback, Container-Modus, Token aus der Datei, Wert nicht in der Ausgabe.
out="$(run_script)"
grep -q -- '-p 127.0.0.1:18123:8080' <<<"${out}" || fail "default publishes on 127.0.0.1"
grep -q -- '-e TILE_COMPILE_KI_CONTAINER=1' <<<"${out}" || fail "default enables container mode"
grep -q -- '-e TILE_COMPILE_PUBLIC_PORT=18123' <<<"${out}" || fail "published port is passed"
grep -q -- '-e TILE_COMPILE_MCP_TOKEN ' <<<"${out}" || fail "token is passed by name"
grep -q -- '--add-host=host.docker.internal:host-gateway' <<<"${out}" || fail "host gateway is set"
grep -q -- "-v ${WORK}/ki:/data/ki" <<<"${out}" || fail "KI volume is mounted"
[[ -s "${WORK}/token" ]] || fail "token file is written"
[[ "$(stat -c '%a' "${WORK}/token")" == "600" ]] || fail "token file has mode 600"
token="$(cat "${WORK}/token")"
[[ ${#token} -ge 32 ]] || fail "token is long enough"
if grep -q -- "${token}" <<<"${out}"; then fail "token value must not be printed"; fi

# Keys der Anbieter gehen nur dem Namen nach in den Container, und nur, wenn sie gesetzt sind.
# (Das Skript liest auch die .env des Checkouts; ein Key von dort darf vorkommen, sein Wert nie.)
if grep -q -- 'TILE_COMPILE_KI_LOKAL_KEY' <<<"${out}"; then fail "no offering key without a value"; fi
out="$(ANTHROPIC_API_KEY=sk-schein-docker TILE_COMPILE_KI_LOKAL_KEY=sk-schein-zwei TILE_COMPILE_KI_LEER_KEY= run_script)"
grep -q -- '-e ANTHROPIC_API_KEY ' <<<"${out}" || fail "anthropic key is passed by name"
grep -q -- '-e TILE_COMPILE_KI_LOKAL_KEY ' <<<"${out}" || fail "offering key is passed by name"
if grep -q -- 'TILE_COMPILE_KI_LEER_KEY' <<<"${out}"; then fail "an empty key is not passed"; fi
if grep -q -- 'sk-schein' <<<"${out}"; then fail "key values must not be printed"; fi
out="$(ANTHROPIC_API_KEY=sk-schein-docker TILE_COMPILE_KI_LOKAL_KEY=sk-schein-zwei run_script --network)"
if grep -qE -- '-e (ANTHROPIC_API_KEY|TILE_COMPILE_KI_LOKAL_KEY)' <<<"${out}"; then fail "LAN must not pass provider keys"; fi

# Ein zweiter Start behaelt das Token.
run_script >/dev/null
[[ "$(cat "${WORK}/token")" == "${token}" ]] || fail "token is kept across starts"

# Was ein `docker rm` ueberleben muss, liegt im Datenordner.
grep -q -- "-v ${WORK}/data:/data/app" <<<"${out}" || fail "the data folder is mounted"
for part in TILE_COMPILE_RUNTIME_DIR=/data/app/runtime TILE_COMPILE_ALLOWED_ROOTS_FILE=/data/app/runtime/allowed_roots TILE_COMPILE_CONFIG=/data/app/config/tile_compile.yaml; do
  grep -q -- "-e ${part}" <<<"${out}" || fail "the script sets ${part}"
  grep -q -- "${part/=/: }" "${REPO_ROOT}/docker/ubuntu24.04/docker-compose.yml" || fail "compose sets ${part}"
  grep -q -- "-e ${part/=/=\"}\"" "${REPO_ROOT}/start_gui3_docker.bat" || fail "bat sets ${part}"
done

# Die Config kommt beim ersten Start aus dem Image und folgt ihm, bis jemand sie aendert.
entry() {
  TILE_COMPILE_BACKEND_BIN=/bin/true TILE_COMPILE_DEFAULT_CONFIG="${WORK}/image.yaml" TILE_COMPILE_CONFIG="$1" \
    bash "${REPO_ROOT}/docker/ubuntu24.04/entrypoint.sh" >/dev/null
}
kept="${WORK}/app/config/tile_compile.yaml"
echo "a: 1" > "${WORK}/image.yaml"; entry "${kept}"
[[ "$(cat "${kept}")" == "a: 1" ]] || fail "the config comes from the image"
echo "a: 2" > "${WORK}/image.yaml"; entry "${kept}"
[[ "$(cat "${kept}")" == "a: 2" ]] || fail "an untouched config follows the image"
echo "mine: 1" > "${kept}"; echo "a: 3" > "${WORK}/image.yaml"; entry "${kept}"
[[ "$(cat "${kept}")" == "mine: 1" ]] || fail "a changed config stays"
entry "${WORK}/image.yaml"
[[ ! -e "${WORK}/image.yaml.from_image" ]] || fail "a container without the data folder is left as it was"

# Ohne Zugangsschutz wird nichts ins Netz veroeffentlicht.
if run_script --bind 0.0.0.0 >/dev/null 2>&1; then fail "--bind 0.0.0.0 alone must not start"; fi
grep -q -- '-e TILE_COMPILE_CONTAINER=1' <<<"${out}" || fail "the backend knows that it is in a container"

# LAN: nur mit Kopplung, kein Container-Modus, kein Token.
out="$(run_script --network 192.168.7.7)"
grep -q -- '-p 192.168.7.7:18123:8080' <<<"${out}" || fail "an address can be chosen"
grep -q -- '-e TILE_COMPILE_PUBLIC_ADDRESSES=192.168.7.7' <<<"${out}" || fail "and is offered to phones"
out="$(run_script --network)"
grep -q -- '-e TILE_COMPILE_NETWORK=1' <<<"${out}" || fail "the access control is on"
grep -q -- '-e TILE_COMPILE_PUBLIC_PORT=18123' <<<"${out}" || fail "published port is passed"
grep -q -- '-p 0.0.0.0:18123:8080' <<<"${out}" || fail "LAN publishes on 0.0.0.0"
if grep -q -- 'TILE_COMPILE_KI_CONTAINER' <<<"${out}"; then fail "LAN must not enable container mode"; fi
if grep -q -- 'TILE_COMPILE_MCP_TOKEN' <<<"${out}"; then fail "LAN must not pass a token"; fi
grep -q -- '-e TILE_COMPILE_DOCKER_BIND=0.0.0.0' <<<"${out}" || fail "bind address is passed to the backend"

# Compose und Windows-Skript: dieselbe Freigabe.
compose="${REPO_ROOT}/docker/ubuntu24.04/docker-compose.yml"
grep -q -- '"${TILE_COMPILE_DOCKER_BIND:-127.0.0.1}:${HOST_PORT:-8080}:8080"' "${compose}" || fail "compose publishes on 127.0.0.1"
grep -q -- 'TILE_COMPILE_DOCKER_BIND: "${TILE_COMPILE_DOCKER_BIND:-127.0.0.1}"' "${compose}" || fail "compose passes the bind address"
if grep -qE -- '^\s*-\s*"\$\{HOST_PORT' "${compose}"; then fail "compose has an open port mapping"; fi
bat="${REPO_ROOT}/start_gui3_docker.bat"
grep -q -- '-p "%TILE_COMPILE_DOCKER_BIND%:%HOST_PORT%:8080"' "${bat}" || fail "bat publishes on the bind address"
if grep -q -- '-p "%HOST_PORT%:8080"' "${bat}"; then fail "bat has an open port mapping"; fi

echo "ok"

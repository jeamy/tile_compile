# Docker

The Docker image bundles the C++ backend, runner, CLI and the web frontend (v3). The KI layer and the
MCP server are part of the backend; the image contains no Node.js.
The entrypoint script (`docker/ubuntu24.04/entrypoint.sh`) starts the backend.

## Quick start

**Linux / macOS:**
```bash
./start_gui3_docker.sh
```
Open: http://127.0.0.1:8080/ui/

**Windows:**
```cmd
start_gui3_docker.bat
```

## Input data and run output

Host directories are mounted into the container:

| Mount | Host (default) | Container path | Purpose |
|-------|----------------|----------------|---------|
| Input | `./tmp/docker-input` | `/data/input` | FITS light frames |
| Runs | `./tmp/docker-runs` | `/data/runs` | Run output, artifacts, logs |
| Extra | `--extra-root <path>` | `/data/extra` | Additional allowed root |

Place your FITS files in `./tmp/docker-input/` (or specify a custom path with `--input-dir`).
In the GUI, enter `/data/input` as the input directory and `/data/runs` as the runs directory.

```bash
# Custom input directory
./start_gui3_docker.sh --input-dir /path/to/my/fits --runs-dir /path/to/runs
```

## Options

```bash
./start_gui3_docker.sh --help
```

| Option | Description | Default |
|--------|-------------|---------|
| `--image-tag <tag>` | Docker image tag | `tile-compile-web-backend:ubuntu24.04` |
| `--name <name>` | Container name | `tile-compile-web-backend` |
| `--port <port>` | Host port → container 8080 | `8080` |
| `--input-dir <path>` | Host input data mount | `./tmp/docker-input` |
| `--runs-dir <path>` | Host runs output mount | `./tmp/docker-runs` |
| `--no-build` | Skip `docker build` | (build by default) |
| `--extra-root <path>` | Additional allowed root at `/data/extra` | — |

## `.env` file

The `.env` file in the project root provides the Docker mount paths and, by name, the keys of the KI
(`ANTHROPIC_API_KEY`, `TILE_COMPILE_KI_<NAME>_KEY`) and `TILE_COMPILE_MCP_TOKEN`.
Copy `.env.example` to `.env` and fill in your settings:

```bash
cp .env.example .env
# Edit .env – set INPUT_DIR, RUNS_DIR and, if the KI is used, a key
```

The start scripts read the file on the host and hand the variables they need to the container;
the file itself is not mounted. KI and `/mcp` are enabled in the container only when the port is
published on `127.0.0.1` (see `docs/api/ki_mcp_contract_de.md`, section 8).

Docker-relevant settings in `.env`:

| Variable | Description | Default if unset |
|----------|-------------|------------------|
| `INPUT_DIR` | Host directory with FITS light frames (mounted to `/data/input`) | `./tmp/docker-input` |
| `RUNS_DIR` | Host directory for run output (mounted to `/data/runs`) | `./tmp/docker-runs` |
| `ASTAP_DATA_DIR` | Host directory with ASTAP binary and star catalog (mounted to `/data/astap`) | `./tmp/docker-astap` |
| `SIRIL_CATALOG_DIR` | Host directory with Siril/PCC Gaia catalog (mounted to `/data/siril`) | `./tmp/docker-siril` |
| `HOST_PORT` | Host port mapped to container 8080 | `8080` |
| `IMAGE_TAG` | Docker image tag | `tile-compile-web-backend:ubuntu24.04` |
| `CONTAINER_NAME` | Container name | `tile-compile-web-backend` |
| `EXTRA_ALLOWED_ROOTS` | Additional host path mounted at `/data/extra` | — |

CLI arguments (`--input-dir`, `--runs-dir`, etc.) override `.env` values.

## Docker Compose (alternative)

Instead of the start scripts, you can use `docker compose`:

```bash
# Run from project root – --env-file is required for volume interpolation
docker compose --env-file .env -f docker/ubuntu24.04/docker-compose.yml up -d --build
docker compose --env-file .env -f docker/ubuntu24.04/docker-compose.yml logs -f
docker compose --env-file .env -f docker/ubuntu24.04/docker-compose.yml down
```

`--env-file .env` enables variable interpolation (`INPUT_DIR`, `RUNS_DIR`, `HOST_PORT`) from the root `.env`.
The `env_file` directive in the compose file additionally injects API keys into the container.

## GUI paths inside the container

| GUI field | Container path | Source |
|-----------|----------------|--------|
| Input directory | `/data/input` | Mount of `INPUT_DIR` (host) |
| Runs directory | `/data/runs` | Auto-filled from backend env (`TILE_COMPILE_RUNS_DIR`) |

The runs directory is auto-populated in the GUI. The input directory must be entered manually (`/data/input`).

## Container architecture

```
entrypoint.sh
  └── C++ backend (tile_compile_web_backend)  →  0.0.0.0:8080
        (web UI, REST API, KI layer and /mcp)
```

## Advanced: CLI-only Docker (legacy)

For running just the C++ runner inside a container (without backend/UI), the legacy script is still available:

```bash
./tile_compile_cpp/scripts/docker_compile_and_run.sh build-image
./tile_compile_cpp/scripts/docker_compile_and_run.sh run-app -- run \
  --config /mnt/config/tile_compile.yaml \
  --input-dir /mnt/input \
  --runs-dir /workspace/tile_compile_cpp/runs
```

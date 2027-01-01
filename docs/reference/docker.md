# Docker

The Docker image bundles the C++ backend, runner, CLI and the web interface (`/ui/`) with the old interface (v3, `/v3/`). The KI layer and the
MCP server are part of the backend; the image contains no Node.js.
The entrypoint script (`docker/ubuntu24.04/entrypoint.sh`) starts the backend.

## Quick start

**Linux / macOS:**
```bash
./start_gui_docker.sh
```
Open: http://127.0.0.1:8080/ (the old interface (v3): http://127.0.0.1:8080/v3/)

**Windows:**
```cmd
start_gui_docker.bat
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
./start_gui_docker.sh --input-dir /path/to/my/fits --runs-dir /path/to/runs
```

## Options

```bash
./start_gui_docker.sh --help
```

| Option | Description | Default |
|--------|-------------|---------|
| `--image-tag <tag>` | Docker image tag | `tile-compile-web-backend:ubuntu24.04` |
| `--name <name>` | Container name | `tile-compile-web-backend` |
| `--port <port>` | Host port → container 8080 | `8080` |
| `--bind <address>` | Host address the port is published on; anything but `127.0.0.1` switches the built-in KI and `/mcp` off | `127.0.0.1` |
| `--input-dir <path>` | Host input data mount | `./tmp/docker-input` |
| `--runs-dir <path>` | Host runs output mount | `./tmp/docker-runs` |
| `--no-build` | Skip `docker build` | (build by default) |
| `--extra-root <path>` | Additional allowed root at `/data/extra` | — |
| `--dry-run` | Print the `docker run` command and start nothing (`start_gui_docker.sh` only) | — |

The options `--env-file` and `--no-agent` of earlier versions no longer exist: the scripts read the `.env` in the project root, and there is no separate agent process to switch off.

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
| `DATA_DIR` | Host directory for what has to survive a new container, see below (mounted to `/data/app`) | `./tmp/docker-data` |
| `HOST_PORT` | Host port mapped to container 8080 | `8080` |
| `IMAGE_TAG` | Docker image tag | `tile-compile-web-backend:ubuntu24.04` |
| `CONTAINER_NAME` | Container name | `tile-compile-web-backend` |
| `EXTRA_ALLOWED_ROOTS` | Additional host path mounted at `/data/extra` | — |

CLI arguments (`--input-dir`, `--runs-dir`, etc.) override `.env` values.

## What survives a new container

The start scripts remove the old container at each start. Kept on the host are the runs, the KI's folder (`KI_DIR`) and the
data folder (`DATA_DIR`):

- `config/tile_compile.yaml`: the shared config. It is taken from the image at the first start and follows the image's until
  you change it; `tile_compile.yaml.from_image` tells which one that was.
- `runtime/`: versions of the config, values and orders of the web interface, granted folders, previews.

Before this folder existed, all of that was lost with the container. To keep a config you have changed in a container of an
older version, copy it before you start the new one:

```bash
mkdir -p tmp/docker-data/config
docker cp tile-compile-web-backend:/opt/tile_compile/tile_compile_cpp/tile_compile.yaml tmp/docker-data/config/
```

With a `docker run` of your own nothing changes unless you mount `/data/app` and set `TILE_COMPILE_RUNTIME_DIR`,
`TILE_COMPILE_ALLOWED_ROOTS_FILE` and `TILE_COMPILE_CONFIG` as `start_gui_docker.sh --dry-run` shows them.

## Docker Compose (alternative)

Instead of the start scripts, you can use `docker compose`:

```bash
# Run from project root – --env-file is required for volume interpolation
docker compose --env-file .env -f docker/ubuntu24.04/docker-compose.yml up -d --build
docker compose --env-file .env -f docker/ubuntu24.04/docker-compose.yml logs -f
docker compose --env-file .env -f docker/ubuntu24.04/docker-compose.yml down
```

`--env-file .env` enables variable interpolation (`INPUT_DIR`, `RUNS_DIR`, `HOST_PORT`) from the root `.env`.
The `env_file` directive in the compose file additionally hands the variables of `.env` to the backend in the container.
Unlike the start scripts, compose does not generate an MCP token: KI and `/mcp` are enabled only when `TILE_COMPILE_MCP_TOKEN` is set in `.env`.

## Phones, tablets and other computers

Started with `start_backend.sh`, the backend listens on all addresses of the computer and prints them: open one on the phone,
at home over Wi-Fi or anywhere over your VPN. There is no login: **everyone in these networks can start and delete runs and
see the allowed folders**, and Wi-Fi doesn't encrypt http. `--host 127.0.0.1` keeps it to this computer. In Docker the port is
published on `127.0.0.1` unless you use `--bind 0.0.0.0`.

- Requests from public addresses are refused (`403 PUBLIC_ADDRESS`). That is a safety net and may not see through Docker or a
  proxy: never forward the port on your router.
- Done at the computer itself only, whether you open `http://127.0.0.1` there or one of its own addresses: keys, provider and budget of the KI, MCP,
  granting folders, program paths and installations (`403 OWN_MACHINE_ONLY`). Through a proxy, or in a container published
  beyond `127.0.0.1`, nobody counts as the computer itself. A proxy on the same computer that adds no `X-Forwarded-For` or
  similar header can't be told from it.

## Host names, reverse proxy, other web pages

The backend refuses requests that other web sites send through your browser (`403`, code `HOST_NOT_ALLOWED` or
`ORIGIN_NOT_ALLOWED`). Without any setting it answers under `localhost`, under every address and under the
name of the computer (also as `name.local`, `name.fritz.box` or in Tailscale), on any published port, and to programs such as
`curl`, the MCP bridge or the server of the Pi plugin.

| Variable | Needed for | Example |
|----------|------------|---------|
| `TILE_COMPILE_ALLOWED_HOSTS` | another host name, as of a reverse proxy. Names without port, comma separated | `tile.example.org` |
| `TILE_COMPILE_ALLOWED_ORIGINS` | a page served elsewhere that calls the backend: a dev server, a proxy that replaces the `Host` header. Full origins, comma separated | `http://localhost:5173` |

Set them in `.env` (the start scripts and compose pass them on) or in the environment of `start_backend.sh`. A reverse
proxy should hand on the original `Host` header; then only `TILE_COMPILE_ALLOWED_HOSTS` is needed. When a request is
refused, the backend's log names the variable and the value that would allow it. `/api/ki/*` and
`/ws/ki` answer the backend's own page only, whatever is listed here.

## KI and MCP in the container

The KI layer and the MCP server run inside the backend. In a container they are enabled only when all of
the following hold (contract `docs/api/ki_mcp_contract_de.md`, section 8); otherwise `/mcp`, `/api/ki/*`
and `/ws/ki` answer 404:

- **Port published on `127.0.0.1`.** This is the default of the start scripts and of the compose file
  (`TILE_COMPILE_DOCKER_BIND`). With `--bind 0.0.0.0` the GUI is reachable from the LAN and KI and MCP
  are off.
- **Token.** `/mcp` accepts a request only with `Authorization: Bearer <token>`. The token is
  `TILE_COMPILE_MCP_TOKEN`. If the variable is not set, the start scripts generate one once and store it
  in `.tile_compile_mcp_token` in the project root (Linux/macOS: mode 600). The token is handed to the
  container by name, so it does not appear in the process list.
- **Container mode.** The start scripts and the compose file set `TILE_COMPILE_KI_CONTAINER=1` and
  `TILE_COMPILE_PUBLIC_PORT` (the host port, used to check `Host` and `Origin`).

**Volume.** Settings, stored keys, conversations and the usage log of the KI are kept on the host in
`./tmp/docker-ki` (`KI_DIR`), mounted at `/data/ki`, so they survive `docker rm`. Inside the container
`TILE_COMPILE_KI_CONFIG_DIR=/data/ki/config` and `TILE_COMPILE_KI_DATA_DIR=/data/ki/data` point there.

**Keys.** Enter a key on the page **AI & MCP** (it is stored in the volume), or set `ANTHROPIC_API_KEY` or
`TILE_COMPILE_KI_<NAME>_KEY` in `.env` or in the environment. `start_gui_docker.sh` and
`start_gui_docker.bat` pass every such variable that is set; the compose file passes `ANTHROPIC_API_KEY` (for
further offerings add a line to `docker-compose.yml`).

**Connecting an MCP client on the host.** Over HTTP, with the token in the header:

```bash
export TILE_COMPILE_MCP_TOKEN="$(cat .tile_compile_mcp_token)"
claude mcp add --transport http tile-compile http://127.0.0.1:8080/mcp \
  --header "Authorization: Bearer $TILE_COMPILE_MCP_TOKEN"
```

Without `--scope user` the entry applies only to the folder in which the command is run; add
`--scope user` after `claude mcp add` to have the server in every folder. A Claude Code session that is
already running sees it after a restart or after `/mcp`.

For clients that can only start a local program (stdio), the bridge `tile_compile_mcp` runs on the host,
not in the container. It comes with the release package and with a source build
(`web_backend_cpp/build/tile_compile_mcp`); the Docker image does not provide it for the host. It reads
the token from `TILE_COMPILE_MCP_TOKEN` and connects to loopback only:

```bash
TILE_COMPILE_MCP_TOKEN="$(cat .tile_compile_mcp_token)" /path/to/tile_compile_mcp --port 8080
```

**Local models.** A model server on the host (Ollama, LM Studio) is reachable from the container as
`host.docker.internal`; the start scripts and the compose file add this host name. Set up an
OpenAI-compatible offering with an address such as `http://host.docker.internal:11434/v1`. A key is sent
over `http://` only to loopback addresses, so such an offering must work without a key.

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

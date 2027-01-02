# REST API Reference

The GUI2 backend (`web_backend_cpp`) exposes a REST API via Crow.

## Base URL

```
http://localhost:8080
```

## Endpoints

### System

- `GET /api/system/info` — backend version, capabilities
- `GET /api/system/health` — health check

### Jobs

- `POST /api/jobs/run` — start pipeline run
- `POST /api/jobs/resume` — resume existing run
- `GET /api/jobs` — list jobs
- `GET /api/jobs/:id` — job status
- `DELETE /api/jobs/:id` — cancel job

### Who is answered

Requests of other web sites are refused on every route, also WebSocket upgrades, `GET` and requests without a
preflight: `403 HOST_NOT_ALLOWED` for a `Host` that is neither an address, `localhost`, the computer's name, the bound name nor listed in
`TILE_COMPILE_ALLOWED_HOSTS`; `403 ORIGIN_NOT_ALLOWED` for an `Origin` other than the backend's own page or one of
`TILE_COMPILE_ALLOWED_ORIGINS`, and for `Sec-Fetch-Site: cross-site` or `same-site` without one. Programs send neither
header and need no setting. Only a listed origin gets CORS headers. See `docs/reference/docker.md`.

### Only at the computer itself

Other devices at home and in the VPN may use every route without a login, except what decides over the computer: `403
OWN_MACHINE_ONLY` for keys, settings, models and checks of the KI, `/mcp`, `fs/grant-root`, `fs/open`, installations and catalog
downloads, and for a request that names a program path (`astap_bin`, `astap_cli`, `astap_data_dir`) other than the saved
config's, a `run_dir` that is no run, or a config file that isn't YAML (`details.field`). `GET /api/app/constants` tells with
`own_machine` whether the asking browser is the computer's own. Requests from public addresses: `403 PUBLIC_ADDRESS`.

### Pages

`/ui/` is the web interface, `/v3/` the old interface (v3); `/` leads to `/ui/`, and so does `/v4/`, the address of v0.7.0.
`/ui/i18n/<language>.json` is a fixed address for the labels and help of the parameters, read by the Pi Roam plugin too.

### Shared values, orders, events

`order_id` in the JSON body of any request with an effect makes it an order that is carried out only once, also after a
lost answer or a crash. Values with a version: `/api/app/state/v4`; orders: `/api/orders`; events over
`/api/ws/system?events=1`. All of it: `docs/api/v4_state_orders_de.md`.

### Previews

`edge=480|960|1600|2400` gives the longest edge of a picture, as JPEG with an `ETag`: `docs/api/v4_previews_de.md`.

`POST /api/runs/space` takes the body of a start and tells what it would want free and what is free, before anything is
written: `docs/api/run_space_de.md`. Where a run can be resumed: `docs/api/resume_entries_de.md`.

### Runs

`:id` is the whole id of a run, or its path. The beginning of an id stands for no run: `404 NOT_FOUND`. An id that names several directories (in the runs folder, started with a `runs_dir` of its own, or opened before by `run_dir`) is refused with `409 RUN_ID_AMBIGUOUS` and `details.run_dirs`; with `run_dir` the directory alone decides.

- `GET /api/runs` — list runs. `status` is the same in the list, `/status`, the live channel and `/api/app/state`: `running` or `pending` only while a job or a runner process works in the directory; `cancelled` after a stop this backend knows of; `aborted` for a run or resume without an end on which nothing works; else `completed` or `failed`. `has_result_image` tells of a picture also when a later resume was broken off. A runner of the command line without `--run-id` is found by the event log it holds open; if that can't be read, every run without an end in its `--runs-dir` counts as computed (`process_unknown_run`). A log without an end that was written within the last 10 minutes (`TILE_COMPILE_RUN_LOG_RECENT_S`, 0 switches it off) counts as computed too, perhaps by a container or another machine (`activity: log_recent`), but not after an end or a stop this backend knows of. Reading writes nothing into a run
- `GET /api/runs/:id` — run details
- `GET /api/runs/:id/status` — phases, progress and state; optional `run_dir` for a run outside the default runs folder. A run or resume goes on when the backend ends: a new backend on the same port finds its process, reports it as `running` and refuses a second one with `RUN_ACTIVE`. Stop it with its `run_dir`. The items of a queue that had not begun are not started any more
- `GET /api/runs/:id/logs` — run logs
- `GET /api/runs/:id/artifacts` — artifact list
- `GET /api/runs/:id/report` — quality report
- `POST /api/runs/start` — start a run or a queue; `max_frames` takes only the first frames by file name, of each run of a queue (0 or none: all); `409 RUN_ACTIVE` when something already works in one of the target directories. Answers `job_id`, `run_id` and `run_dir` (of a queue: its first run)
  - Queue entry: `{filter, input_dir, pattern?, enabled?, flats_dir?, flat_master?, flat_pattern?}`. `enabled: false` leaves the entry out. The flat fields go into that run's config: `flat_master` alone, or `flats_dir` and/or `flat_pattern` (the pattern alone keeps the config's `flats_dir`).
  - A single run is refused before anything is written where a run or folder of its name exists (`RUN_TARGET_EXISTS`, 409; with a start claim `RUN_CONFIG_SNAPSHOT_CONFLICT`), and with more than one input folder (`MULTIPLE_INPUT_DIRS`, 400, `details.input_dirs`)
  - Refused before anything is written: `FLAT_PER_FILTER_REQUIRED` (400, `details.filters`; `use_flat` with several filters and an entry without flats), `FLAT_SPEC_INVALID` (400), `QUEUE_PATTERN_NO_MATCH` (400, `details.filter/pattern/input_dir`), `QUEUE_DUPLICATE_ID` (400, `details.run_id`), `QUEUE_ALL_DISABLED` (400), `QUEUE_TARGET_EXISTS` (409, `details.run_dir`; the queue's folder or a run of it exists and is not a queue's)
- `POST /api/runs/:id/resume` — resume from `from_phase`, with `dry_run` only checked; `409 RUN_ACTIVE` while a job or a runner process works in the run's directory, before `config.yaml` is replaced. `error.details` names `reason` (`job_active`, `job_stopping`, `process_running`, `process_unknown_run`, `log_recent`, `being_deleted`), `job_id`, `job_type`, `pid` and `run_dir`
- `POST /api/runs/:id/stop` — stops the job with exactly this id or directory. A runner without a job of this backend is ended only when it works in exactly the run's directory. Optional: `run_dir` in the body or `runs_dir` in the query, then the directory alone decides; `403 PATH_NOT_ALLOWED` outside the allowed roots. The id `pending` stands for the only active run. Answers `ok: true` with `cancelled_jobs` and `killed_pids`; `ok: false` with `reason: RUN_NOT_ACTIVE` when the run isn't active; `404` for an unknown run; `409 RUN_STOP_AMBIGUOUS` when several active runs match. Nothing is ended unless `ok` is `true`
- `POST /api/runs/:id/delete` — delete the run's files; `409 RUN_ACTIVE` while something works in its directory or below, `409 MOUNT_INSIDE_RUN` with `details.mount_points` when a drive or folder is mounted in it. Links are removed, never followed; `409 RUN_DIR_IS_LINK` with `details.target` when the run directory is a link itself

### Config

- `POST /api/config/validate` — validate config YAML; returns `ok`, `errors`, `warnings` and `path_issues` (configured paths missing on this machine, each with `key`, `status`, `fallback`, `blocking`, `message`)
- `GET /api/config/revisions/:id` — one revision of the list with its text (`config`). The list of the shared config's versions is kept in `config_revisions.json` of the runtime folder, at most 200, the oldest fall away; the same text twice in a row is one version. What stands in a config file before the backend writes over it is kept too (`source: found_on_disk`), so a change made outside is not lost. A damaged list is put aside and begins anew. Ids have the form `cfg_<time>_<n>`
- `POST /api/config/save`, `POST /api/config/patch` with `persist`, `POST /api/config/revisions/:id/restore` and `POST /api/runs/:id/config-revisions/:revision/restore` write a config; `409 RUN_ACTIVE` when the file lies in the directory of a run that is being computed or resumed. The shared config stays writable: a run works on its own copy
- `POST /api/config/suggest` — parameter suggestions
- `GET /api/config/schema` — config schema

### File Browser

- `GET /api/files/list` — list directory
- `GET /api/files/grant` — request path access
- `POST /api/fs/grant-root` — allows a folder; answers its resolved `path`. `403 ROOT_NOT_GRANTABLE` for the file system's root, system folders, and `/home`, `/mnt`, `/media`, `/run/media`, `/Volumes` as a whole, also through a link. Folders below the last five may be granted. Such an entry granted earlier stays in force; the backend warns of it as it starts
- `POST /api/files/scan` — scan for frames

### PCC

- `POST /api/pcc/run` — run photometric calibration
- `POST /api/pcc/apply` — apply calibration matrix

For detailed endpoint parameters, see `web_backend_cpp/src/routes/`.

## Changelog

### Unreleased

- **Changed, the config that comes along (`tile_compile_cpp/tile_compile.yaml`):** the folders of ASTAP and the Siril catalog are empty, so the standard folders count, instead of folders of the developer's computer. `pcc.source` is `auto`: the local Siril catalog first, online where there is none; with `siril` a run without the catalog couldn't start. `astrometry.search_radius` is 180, the whole sky. A config you have saved keeps its values.

### (2027-01-02)

**v0.8.0 — stopped runs go on, sign in to the AI, help everywhere, a clearer report:**

- **New, sign in to the AI without typing a key:** with a ChatGPT plan (Go, Plus, Pro; *Continue with ChatGPT*), whose questions count towards the plan, or with OpenRouter, which gives a key of its own and fills in the prices. Only on the computer itself; the sign-in then counts for all devices. Access data is kept like the keys (`ki_keys.json`, 0600) and never shown. Contract: `docs/api/ki_konto_v1_de.md` (`ki_konto` in `api_features`). The steps for asking in Claude Code, Claude Desktop, Codex or the ChatGPT app with one's own plan are in the settings.
- **New, click something and ask:** with the sign of the AI on, a click on a setting, figure, frame, phase, log entry or picture area opens a window with ready questions. The click itself asks no model. Values the AI suggests become open changes, editor steps are seen before they are applied. Contract: `docs/api/ki_klick_v1_de.md` (`ki_klick`).
- **New, help mode:** the **?** at the top explains whatever is clicked, in plain words, and carries nothing out.
- **New, free space before a start:** *New run* shows what a run needs at least and what is free, by the runner's own rule, and blocks a start that would end right at the beginning (`POST /api/runs/space`, `docs/api/run_space_de.md`, `run_space`).
- **New in the web interface:** ASTAP's and the Siril catalog's place can be chosen and shows what was found. The compute unit shown is the one that really worked. A sensor pattern that wasn't applied says why. A run that failed after its stacked picture says that the picture is ready and what is missing.
- **Fixed in the web interface:** the folder and the pattern of a filter's flats, filled in quickly one after the other, no longer undo each other. A MONO run that ended with its stacked picture is shown as finished.
- **New in the report:** an inexact alignment stands out (the stars off by more than one pixel at the median, and more than half of the used frames weighed less for it), with what to do. A camera profile of the stretch that isn't the camera's (the headers name another one, or the frames are larger than its sensor) is noted in the card of the stretch, as it hardly changes the picture. The web interface holds the same rules.
- **Changed, the HTML report of a run (`artifacts/report.html`) tells what happened in this run:** the picture, one sentence and the facts on top, then what stood out and what to do, then short cards. Technical figures, files and events are folded under *For experts*. German and English say the same.
- **Fixed, values in the report:** the compute unit is the one that really worked, not the one planned at the start; frames left out no longer count among the weights; factors for the alignment are no longer called residuals; areas are shares of the picture instead of counts in a finer raster; figures nobody measured (background trials, Gaia stars, channels 0/0) say *not measured* or are left out, never 0; limits are those of the run's config; of a resumed run the last pass counts, and the card says so. Raw as the chosen version is the normal outcome and no warning.
- **New, a stopped run goes on from the phase it was in:** `SAMPLING_GEOMETRY` and `SOURCE_QUALITY_MAPS` are entries of a resume too. What the phases before left is checked first, then what the broken phase left is removed; with the same config the result is the same as without the break. A run stopped in `COMMON_OVERLAP` goes on from `SAMPLING_GEOMETRY`.
- **New, every phase whose predecessors are there is an entry:** `NORMALIZATION`, `REGISTRATION` and `NORMALIZED_CACHE` too, from the calibrated frames or the lights themselves. `REGISTRATION` and `NORMALIZED_CACHE` need a file (`cache/normalized_frames/unscaled.json`) that runs write from this version on; of older ones, and once the frames were scaled by the stars, `NORMALIZATION` is the entry. The normalized frames of a run that fails in the registration are kept for that.
- **New, changed values count from an earlier entry on:** `reconstruction` from `SAMPLING_GEOMETRY`, `registration` from `REGISTRATION`, `normalization` and `stacking` from `NORMALIZATION`. What a run's files were made with is noted in `artifacts/reconstruction_state.json`, and later resumes are compared with that.
- **Fixed:** a resume with other frame weights or another memory budget ended with `FDV2_DRIVER_STORE_CORRUPT`, also without any change where the run had raised its memory budget.
- **New, `GET /api/runs/<id>/resume-entries`** tells where a run can be entered and what is missing elsewhere (`docs/api/resume_entries_de.md`, `resume_entries` in `api_features`). Runner and backend read one table of it.
- **Changed, `FORWARD_DRIZZLE` stays on the graphics card when memory is short there:** if the card has too little free memory for the planned bands, the phase tries bands of half and then of a quarter of the height, and only then goes to the processor. Each of these steps is a warning in the log, with the memory needed and the memory free, and stands in `artifacts/forward_drizzle.json` (`acceleration`: `band_rows`, `band_count`, `device_memory_shortages`). A resume goes on with the band height its store was begun with, so finished bands are kept. Another band height gives the same masks and contributor counts; the values differ by rounding, and in single pixels the clipping can decide the other way, as between graphics card and processor.
- **Fixed:** a run stopped in `GLOBAL_QUALITY`, `FORWARD_DRIZZLE` or later could not be resumed from there by the backend, as it waited for a note the runner writes only at a run's end.
- **Fixed, OSC run without PCC:** with `pcc.enabled: false` and HMS on (`require_successful_pcc: true`, the default) a run computed everything and then ended as failed (`filesystem error: cannot get file size … stacked_rgb_hms.fits`), because the runner measured the image the skipped HMS had not written. It ends well now, as the configuration reference says; `final_output` in the checkpoint names the last image there is (`stacked_rgb_bge.fits`, else `stacked_rgb.fits`), and a warning in the log says so. A stretched image of an earlier pass is no longer taken for this pass's result. Nothing computed changes.

### (2027-01-01)

**v0.7.1 — the web interface at `/ui/`, the old one at `/v3/`:**

- **Changed, addresses of the pages:** the web interface that v0.7.0 brought at `/v4/` is at **`/ui/`** now, and the old interface (v3) moved from `/ui/` to **`/v3/`**. `/` leads to `/ui/`, and to `/v3/` where the web interface isn't installed. `/v4` and everything below it lead to the same place at `/ui/`, with their query, so bookmarks and home screen icons of v0.7.0 go on working. Bookmarks of the old interface at `/ui/` open the new one.
- **Fixed address `/ui/i18n/<language>.json`:** labels and help of the parameters come from `web_frontend_v3/i18n` as before. The web interface and every version of the Pi Roam plugin read them there. The API, its paths with `v4`, the folders and the variables are unchanged.
- Scripts, launchers, the printed addresses, the link *New interface* of the old interface and its dashboard links follow. The documentation calls the two *web interface* and *old interface (v3)*; the user guide is [here](../ui_user_guide_en.md), German [here](../ui_user_guide_de.md). The AI reads it as `ui` (`tc_doku`, `tc://doku/ui`; `web_v4` in v0.7.0).
- **Changed, names of the release packages:** the files and the folder in them are called `tile_compile_gui-<platform>-v<version>` instead of `tile_compile_gui3-…`, as `tile_compile_gui-linux-v<version>.zip`, `tile_compile_gui-linux-x86_64-v<version>.AppImage`, `tile_compile_gui-macos-apple-v<version>.zip`, `tile_compile_gui-macos-intel-v<version>.zip` and `tile_compile_gui-windows-v<version>.zip`. Scripts that download a package under its fixed name, also by `releases/latest/download/`, have to be changed. The packages up to v0.7.0 keep their names; the install folder `~/tilecompile` and the variables `TILE_COMPILE_GUI3_*` are unchanged.
- **Fixed, web interface** (from `pi-roam-tile-compile` 0.7.7): on a fresh table a tile that grew after the first click, as the lights after a scan, covered those below it; they are pushed down. Hints name the old interface only where something is done there.
- **Building packages:** the smoke tests end only the backend they started, by its process number with its children and with a time limit, no longer every backend on the computer by name. They check `/`, `/ui/`, `/v3/`, `/v4/` and the texts of the parameters.

### (2027-01-01)

**v0.7.0 — web v4, a page for computer, tablet and phone:**

- **New, web v4 at `/v4/`:** the table of the [Pi Roam plugin](https://github.com/jeamy/pi-roam-tile-compile) as a web page of its own, served by the backend and without Pi Roam (`web_frontend_v4/`, built there, MIT; the licenses of its packages are in `LICENSES.txt`). It is the start page: `/` leads to `/v4/` where the bundle is installed and to `/ui/` otherwise. The old interface v3 stays at `/ui/` and has a link *New interface*. Scripts, launchers and the addresses the backend prints lead to the start page.
- **Phone and tablet:** a phone opens on the flow of the work, all steps in one line, with the table one switch away; on a tablet the open step stands beside the table. Light or dark and German or English are kept on the device, and the page can be put on the home screen. It reads anew when the device wakes.
- **The table arranges itself:** as long as nobody has moved a tile, it opens tidied up, with all tiles in sight and in the columns that fit the window, and follows when the window changes. Arranged by hand, the tiles stay where they are. *Tidy* uses the shape of the window.
- **Live editor of v4:** *Before / after* beside the picture, also after a crop, a reload and on another device; holding the picture shows it unedited. Steps of the AI are marked and taken back one by one. Of two devices one edits at a time, the other looks on and can take over without losing a step.
- **BGE and HMS previews of v4:** exclusion areas and sample points are drawn by mouse, finger or keys; histogram per colour channel.
- **More in v4:** several light folders computed one after the other without filters, queue rows switched off without removing them, a run's files and log, older versions of the config as changes, a draft saved as a preset, a resume with a config text that is checked and shown as what it changes, and the AI beside every view.
- User guide of v4: [English](../web_v4_user_guide_en.md), [German](../web_v4_user_guide_de.md); the AI reads it too (`tc_doku`, `tc://doku/web_v4`). Plan, list of functions and findings: `docs/web_v4_*_2027-01-01_de.md`.

**Open in the own network, closed to other web pages:**

- **Changed, `start_backend.sh` and `start_backend.bat` listen on all interfaces** (before: `127.0.0.1`) and print one address for each network, Wi-Fi and VPN told apart. There is no login: everyone in these networks can start and delete runs and see the allowed folders. `--host 127.0.0.1` keeps it to the computer. The launchers of the release packages still listen on `127.0.0.1` and take `--host 0.0.0.0` now; Docker publishes on `127.0.0.1` as before.
- **At the computer itself only** (`403 OWN_MACHINE_ONLY`), by `127.0.0.1` or by its own Wi-Fi or VPN address: keys, provider, models and budget of the AI, `/mcp`, granting folders, opening a folder, program paths (`astap_bin`, `astap_cli`, `astap_data_dir`), installations and catalog downloads. From other devices a `run_dir` has to be a run, and a config file YAML. Through a proxy, or in a container published beyond `127.0.0.1`, nobody counts as the computer itself. `own_machine` in `GET /api/app/constants` tells which it is. The AI's stored keys are read out by no route.
- **Requests from public addresses are refused** (`403 PUBLIC_ADDRESS`).
- **Other web pages are shut out** on every route, WebSockets, `GET` and forms included: `403 ORIGIN_NOT_ALLOWED`, and `403 HOST_NOT_ALLOWED` for a host name that isn't the computer's (DNS rebinding). No answer carries `Access-Control-Allow-Origin: *` any more, and a page on another port of the same computer is foreign too. Addresses, `localhost` and the name of the computer work by themselves; `TILE_COMPILE_ALLOWED_HOSTS` and `TILE_COMPILE_ALLOWED_ORIGINS` let others in, and the log names the setting when it refuses. v3 calls the backend that served it on any port; before, it went to 8080.
- The AI answers other devices at home as well, from the backend's own page only.

**Orders, values and events for web v4** (contract: `docs/api/v4_state_orders_de.md`):

- An `order_id` in the JSON body makes a request an order that is written to the disk before it is carried out, and carried out once: also after a lost answer, a crash or a second press. `expected` and `claims` keep two devices from starting the same plan twice. `GET /api/orders`, `GET /api/orders/:id`, `POST /api/orders/:id/release`. Requests without `order_id` are handled as before.
- Shared values with a version: `GET /api/app/state/v4`, `PUT /api/app/state/v4/:name` (`409 STATE_CONFLICT` with the present value). Changes come as events, also over `/api/ws/system?events=1`. `api_features` in `GET /api/app/constants` names what the backend can do.
- A damaged `orders.jsonl` is kept aside and told. Orders whose number can still be read count as `unclear`; while others may be missing, no unknown number is carried out or called unknown (`ORDER_HISTORY_DAMAGED`). A plan used up stays used up when only the orders got to the disk, whatever the numbers are.
- A 5xx of a route makes its order `unclear` instead of `refused`; a stop that ended nothing is `refused` and uses no plan up. Every answer to an order names its `order_state`. An order whose route hangs for more than an hour can be released by hand with `force`.
- A body that names an `order_id` and is no JSON object is refused, the key is found with escapes as well. Folders that can't be read, or belong to a second backend, answer 503 instead of looking empty. Old answers go while the backend runs, short-lived values `hold.*` are swept, and the files are readable by their owner alone.
- JSON nested without end is refused (`JSON_TOO_DEEP`) instead of ending the backend.

**Pictures in the size of the screen** (`docs/api/v4_previews_de.md`):

- `edge=480|960|1600|2400` for results, artifacts, the BGE and HMS previews and the live editor: JPEG with an `ETag`, made once, kept in memory (64 MB) and in the runtime folder (512 MB, `TILE_COMPILE_PREVIEW_CACHE_MB`), never in a run. `GET /api/pi/live-image-chat/image` is new; the editing routes take `edge` and `image: false`. Raw artifacts carry an `ETag` too.

**Config, updates and Docker:**

- The list behind `GET /api/config/revisions` was in memory and began empty with each start. It is kept in the runtime folder now (at most 200), with what stood in a file before the backend wrote over it, and `GET /api/config/revisions/:id` answers a version's text. Ids are `cfg_<time>_<n>`.
- **Docker:** a data folder (`DATA_DIR`, default `tmp/docker-data`) holds the shared config, its versions, values, orders and granted folders over a new container. The config comes from the image at the first start and follows the image's until it is changed. A config changed inside an older container has to be copied out before the first start of the new one ([Docker](../reference/docker.md)).
- **Changed, the start scripts are called `start_gui.sh`, `.command`, `.bat`, `.ps1` and `start_gui_docker.sh`, `.bat`** (before: `start_gui3…`). An update removes the old ones from the `tilecompile` folder.
- **Release packages:** an update keeps the backend's runtime folder; it lay among the app files and was deleted with them. All packages and the image hold `web_frontend_v4`, and the smoke tests open `/`, `/v4/` and `/ui/`.
- New variables: `TILE_COMPILE_ALLOWED_HOSTS`, `TILE_COMPILE_ALLOWED_ORIGINS`, `TILE_COMPILE_UI_V4_DIR`, `TILE_COMPILE_PREVIEW_CACHE_MB`, and for the Docker scripts `DATA_DIR`.

**Old interface (v3) and command line:**

- **Fixed, Reset on the parameter page:** it took the backend's whole answer (`config`, `ok`, `yaml`) for the config, and saving wrote that as the config file. It takes the config now, as an unsaved draft; a preset counts as unsaved as well, so that leaving the page keeps it.
- **`save-config`, `POST /api/config/save`:** a text no run could read a setting from is refused (`CONFIG_NOT_A_CONFIG`, 400; exit code 3): no YAML, no mapping, a config wrapped in a key `config`, no known section. The old file stays. Unfinished drafts are saved as before.
- **Input & Scan:** *Frames Minimum* takes effect (default 1; it was sent under a wrong name). *Max. frames in the run* goes to the runner (`max_frames` of `POST /api/runs/start`, `--max-frames`). File pattern and sort order had no counterpart and are gone; a pattern belongs to a row of the queue. So are bit depth and filter in the scan result and *Downsample* of the plate solve.
- **Header:** the fixed texts *Run ready* and *Guardrails OK* are replaced by the state of the backend's checks. The calibration check reads the saved config; it was always pending.
- **Plate solve page:** right ascension, declination and scale of a solution are shown; they were read under wrong names.
- **AI tool `tc_scan`, part `metriken`:** without computed figures per frame it answers `NO_SCAN_METRICS` and names the way to have them (`POST /api/scan/metrics`) instead of denying the scan; figures of another folder than the last scan say so.

**Documentation:**

- Warnings about the Apple Silicon packages of v0.6.0 to v0.6.2; Metal, flats per filter and the PCC saturation rule named where they were missing; `mono.example.yaml` shows `flat_pattern`; the READMEs point to the Pi Roam plugin.

### (2026-12-31)

**v0.6.3 — runs, their directories and the backend:**

- One runner per run directory: a second one is refused, and a stop ends exactly the run that is named. A run is taken by its whole id, never by its beginning; an id that names two directories is refused.
- A run goes on when the backend ends and is found again after a restart. Its status is told by the jobs in its own directory; a broken-off run or resume is shown as such, also in the report, and the run monitor says when a run is still active, a stop ended nothing or files are being deleted.
- While a run is computed its config is kept as it is, the PCC tool and a new preprocessing stay out of its directory, and a run that a runner or a machine computes without telling which is left alone.
- Deleting a run directory is refused while something is mounted in it; no folder that opens the whole system or every drive is granted, and allowed roots with control characters are refused.
- Run output stays off the memory disk, with its event log apart from it.
- AI: config revisions and run config snapshots; prices of the prompt cache and prices that depend on the length of a request, with the tiers shown.
- A change of the input selection no longer keeps the old run directory.

**Metal backend for Apple Silicon (FORWARD_DRIZZLE):**

- **`acceleration_backend: metal` (new):** the v2 band kernel runs on the Apple GPU (scatter, fold, pilot barrier, finalize). float32, within a tolerance of the CPU; `auto` does not pick it. A resume that switches between `metal` and another backend recomputes FORWARD_DRIZZLE. Needs a build with Xcode's Metal compiler; the Apple Silicon release package is built with it.
- **Fixed, macOS Apple Silicon package:** `tile_compile_runner` was killed at start (code signature invalid): the packaging step rewrites the bundled library paths and did not sign the files again, so no run could start. They are signed ad hoc now, and the build fails if the bundled runner does not start.
- **Fixed, macOS release packages:** they were built without OpenMP, so the runner's OpenMP loops ran on one thread. The build now uses Homebrew's `libomp` and bundles it.
- **Fixed on macOS:** the drizzle memory budget did not know the free memory and could grow without bound; the RSS figures of the run report were 0 or in bytes instead of KiB.

**Run queue (MONO filters) starts again:**

- **Fixed:** the queue names each filter's run `<queue>/<filter>`, which the runner refused with `FORWARD_RUN_INVALID_ID`, so no filter started. The runner takes exactly this form, each part of letters, digits, `.`, `_` and `-` and never `.` or `..`; a resume goes on under the whole id, and the report and post-run evaluation name it. A filter named `..` no longer leaves the queue's directory.
- **Flats per filter:** a queue with `use_flat` and several filters needs each entry's own `flats_dir`, `flat_master` or `flat_pattern` (`FLAT_PER_FILTER_REQUIRED`). New `calibration.flat_pattern` (default empty = `calibration.pattern`). The runner ends a run whose lights and flats name different `FILTER`s (`FLAT_FILTER_MISMATCH`), also a single run.
- **Fixed:** a queue no longer writes into an existing run or folder of its name (`QUEUE_TARGET_EXISTS`), two entries of one name, a pattern without a file and switched-off entries are settled before the start, and a resume of a queue's run outside the default folder names the right runs directory. The web page switches new queue rows on.
- **Fixed:** a single run under the name of an existing run or folder no longer replaces its `config.yaml` before the runner refuses (`RUN_TARGET_EXISTS`); several `input_dirs` without a queue are refused (`MULTIPLE_INPUT_DIRS`) instead of computing the first alone. The flat filter check knows `O3`/`OIII`, `S2`/`SII`, ignores a bandwidth, and also guards the raw stack.
- **`GET /api/app/constants`:** `features` holds `nested_run_id` when the configured runner reports it itself (`tile_compile_runner --version --json`). Backend and runner have to be rebuilt.

- **`pcc.saturation_rule` (new, default `percentile` = unchanged, bit-identical):** `white_level` leaves stars out of the PCC fit from `pcc.saturation_white_fraction` (0.70) of the sensor's white level on, instead of from the image's 99.9th percentile on. The white level is, per colour channel, the clip level of the raw lights minus the level calibration subtracted and the background BGE removed; it is proven from the run's records and lights, never estimated: the files must be the recorded ones (SHA-256, for older master darks size and time), all lights taken alike, and the clip a pile of pixels on one value. Where that is not possible the percentile rule applies, with the reason in the PCC event and a warning.
- **PCC event:** new field `saturation` (rule asked for and applied, thresholds, stars rejected, evidence of the white level). The calibration record of SCAN_INPUT holds the median subtracted by bias and dark (`median_subtracted`).
- **Fixed, PCC tool without a result:** `tile_compile_cli pcc-run` wrote its `[PCC]` log to stdout before the JSON, so the backend could not read it and the job had no `data.result` (stars, residual). The log now goes to stderr and stdout holds the JSON alone. A failed PCC job names the reason from the result as its error instead of the first log lines.
- **Fixed, ASTAP catalogs:** an archive left from a broken download, or one unpacked in part, counted as an installed catalog, also for `/retry`. A catalog is installed once its files are unpacked and the archive is gone; it is unpacked into a folder of its own first. An archive that was loaded completely is unpacked on the next download instead of failing with HTTP 416, and a damaged zip is loaded anew. Downloads of the tools follow redirects to https only. SourceForge publishes only MD5 sums for these files, no SHA-256 and no signature: no checksum is verified.
- **Raw Stack, calibration switches:** `calibration.use_<type>` switches a type on, for its folder and its master file alike, and `calibration.<type>_use_master` chooses between the two. Before, any folder or master path that was filled in switched its type on, and a master won over the folder. Configurations that relied on that have to set the switches; a warning names every source that is set but not used.
- **Raw stack page:** file pattern, method and both sigmas are sent under the names the runner reads and are checked first; they had no effect before, nor had the calibration folders. The methods are the runner's: `sigma`, `winsor`, `median` (`average` never existed there). New config key `lights_pattern` (default `*`: all FITS files, as before).
- **Raw Stack, `hypermetric_stretch.output_rgb`:** a file name only. A path was followed out of the run's folder and could replace any file; it is refused now, by the backend and by the runner.
- **Raw Stack, unused calibration:** a source that is set but not used is told, with the switch behind it: by the new `POST /api/tools/preprocessing/check` (runner: `preprocess --check`), which the raw stack page asks before each start, in the answer of `/run`, as a warning in the log, in `path_check.json` and in `unused_sources` of the CALIBRATION phase. `output_rgb` also refuses the names of the run's own images.
- **ASTAP catalogs:** after unpacking, every archive of that catalog is removed, also one of another platform. A complete catalog that is loaded anew stays installed until the new files are there.
- **Failed jobs:** without a result, the job's error is the end of its stderr, not the beginning; the PCC page shows the job's error before its log.
- **Main run, calibration:** when the chosen source of a master fails and the other one is used, the log warns with both paths and the reason. What is used has not changed.
- **Run provenance:** `run_provenance.json` records `BITPIX` of every light. The checksum over the list (`input_manifest.sha256`) therefore differs from that of older runs made from the same lights; the SHA-256 of each light does not.
- **`tile_compile_cli pcc-run`:** `--saturation-rule`, `--saturation-white-fraction` and `--white-level`; the result holds `saturation`.

**Live Image Editor — a failed write is told, and the edited file is the run's result:**

- **Fixed, working copy:** a write of `outputs/live_edit.fits` that failed (full disk, permissions, an error on closing) was reported as saved, and the list of steps moved on without its image. The copy is now written beside the old one, read back and then exchanged; steps and copy are saved together or not at all. The answers of the editing routes, now also of `reset`, carry `persisted: false` with `LIVE_EDIT_WRITE_FAILED` or `LIVE_SESSION_PERSIST_FAILED`, `close` refuses with that code and keeps the session, and the editor shows the reason. Exports and presets are exchanged the same way; a failed FITS export answers `EXPORT_FAILED`.
- **Fixed, choice of the image:** `create` picked by file name and folder order and could open a single channel (`pcc_R.fit`, `hms_B.fit`) or a stretched image older than the last resume. It now takes the result the run log names, refuses with `RESULT_AMBIGUOUS` (409) or `RESULT_MISSING` (404) instead of guessing, and names the opened file in `result_file` and `result_source`.
- A damaged `live_edit.fits` no longer keeps the editor from opening: it is made anew from the saved steps (`LIVE_EDIT_REBUILT`), and the damaged file is kept.
- **Fixed, older picture taken for the new result:** after a resume the editor went on with the working copy of the earlier result and showed and exported it as the new one. Steps and copy now carry the content hash of the file they were made on. When it is not the present result, or unknown as for every copy made before this version, `create` answers `409 LIVE_EDIT_CHOICE_REQUIRED` and the editor asks: apply the steps to the present result, go on with the saved picture, or begin afresh.
- **Fixed, copy and steps of different states:** two editors of one run, or two steps at the same time, could leave the steps of one beside the image of the other. Changes to a run are now made one after the other, copy and list carry the same revision, an editor that is behind gets `409 LIVE_SESSION_OUTDATED`, and a crash between the two exchanges is noticed and repaired from the steps.
- **Fixed, more than 100 steps:** only the last 100 were saved, and a copy made anew from them was wrong. All are saved now.
- **Opening large pictures:** the steps of a saved copy are no longer computed again when the editor opens, and no session waits for the computing of another. A session with steps that could not be saved is kept until they are, or refused beside with `LIVE_EDIT_MEMORY`. The earlier copies (`.old`) are listed with their size and can be deleted one by one.
- The working copy, steps, exports and presets are flushed to the disk before they replace the old file; what a crash left half written is removed when the editor opens.

### (2026-12-22)

**v0.6.2 — per-frame cosmetic correction no longer eats star cores, Windows build (2026-12-22):**

- **Fixed, `stacking.per_frame_cosmetic_correction` (OSC):** the CFA correction compared each pixel only with its same-colour neighbours 2 px away. A sharp, undersampled star has little light left there, so its core looked like a hot pixel and was replaced by the local median. Since v0.6.0 the switch acts in the main run (NORMALIZATION), so every run with it on had wider stars. Now a candidate with two or more of its 8 direct neighbours (the other colours, 1 px away; each relative to the median of its Bayer plane and the local level of the 5×5 ring) above max(3 σ, 20 % of the candidate's excess) counts as a star and is kept. Isolated hot pixels are still replaced (99.7–100 % of those above 8 σ on an M31 frame, as before).
- **Measured on M31 (DWARF II, 645 × 10 s):** on a single calibrated frame (346 extended stars above 15 σ), before the fix the brightest pixel of 38–55 % of the stars was replaced and the median flux loss within 7×7 px was 13–19 % for stars below 300 σ, after it 0–3 % and 0 %. In the stack, the run with the correction on had stars more than half again as wide as the run with it off (half-maximum width 4.31 against 2.78 px on the same 1,180 stars; annotation FWHM 5.35 against 4.66 px). The run with it off matches the run of 2026-12-19, made before the switch acted in the main run (2.75 px, 4.67 px). The test that required a compact 3×3 peak to be flattened now requires it to be kept; a new test keeps sharp Gaussian stars on a noisy CFA background and corrects two hot pixels.
- **`tile_compile_runner compare` (new):** `--reference <run> --candidate <run> [--region x,y,width,height]` reads two finished runs and prints JSON. It takes the same PCC stage from both (`pcc_predenoise` if both have it, else `pcc`), matches the stars by WCS (mutual nearest within 2 px) and reports the half-maximum and moment widths, aperture and peak losses relative to the median flux ratio, the ten largest losses with coordinates, sky structure at 24–200 px and 200–800 px on a common mask, the configuration differences and the diagnostics of both runs. Pixel scales that differ by more than 1 % are refused. Exit code 0 measured, 2 too few matches, 1 error. On the M31 runs it gives the half-maximum medians of the separate measurement script (2.778 px with the correction off, 2.807 px with the v0.6.2 code).
- **Diagnostics (new, no pixel changes):** `artifacts/image_quality.json` after a successful PCC (`halfmax_area_v1`: 13×13 window, ring background, fourfold bilinear sampling), also as `star_profiles` in `annotation.json`; `artifacts/cosmetic_correction.json` with pixels examined, lowered and raised and star-like hot candidates per frame; `artifacts/dark_scale.json` with the spread of the ratios, factor and pixel count per CFA parity and per chronological half. The runner still applies one factor per session.
- **Windows build:** OpenCV 5 of MSYS2 has no comma initializer for `cv::Mat_`; the shift matrix of the sensor pattern is set element by element.

**v0.6.2 — master dark scaled to the lights (2026-12-22):**

- **`calibration.dark_scale` (default off):** a master dark from another day or temperature holds hot pixels and thermal structure at another strength than the lights; subtracted as it is, it leaves a rest fixed on the sensor that a slow drift smears into large colour mottle and colour casts. With `dark_scale` the strength is measured at the dark's hot pixels of 10 to 50 sigma (median ratio of the lights' excess, from up to 40 lights in two halves so that stars do not enter, to the dark's excess), and per CFA parity plane the dark becomes its median level plus that factor times its deviation. With fewer than 8 lights, fewer than 200 such pixels or a factor outside [0.05, 4] the dark stays as it is and the run warns. Artifact: `calibration.steps.dark.scale`. A resume with a changed `dark_scale` is refused (`DARK_SCALE_REQUIRES_NEW_RUN`). Reconstruction only; the separate preprocess/raw-stack path does not read it. In the GUI the Explain panel of the parameter page shows the full description (it now keeps paragraph breaks).
- **Measured on M31 (DWARF II, 645 × 10 s, master dark from 10 frames):** factor 0.277, so the dark was 3.6 times too strong. Against the run with the unscaled dark, normalised to star flux: coarse colour mottle (200–800 px) 21–22 % smaller in the linear stack and 55 % in the stretched final image, colour mottle at 24–200 px 7–8 % and 26–29 %, luminance unchanged (±3 %). A run without any dark reaches the same colour figures in the linear stack; dropping only the dark's pixel noise (tried, not kept) did not.
- **Sensor pattern, what its gain on M31 was:** with the unscaled 10-frame dark the pattern correction measured a gain of 23; without a dark it measures 3.0, with the scaled dark 4.1–4.2, and switches itself off (`min_gain: 5`). Most of what it removed on M31 was the dark's own noise. The practical examples say so now.

### (2026-12-21)

**v0.6.2 — sensor pattern: coarse scales and no blanket object mask, wrong motion estimate fixed, AI chat formatting (2026-12-21):**

- **Sensor pattern, coarse scales (`calibration.sensor_pattern.coarse`, default on):** the correction removed only structure below `smooth_px`; fixed pattern above it stayed and was smeared by the drift into wide, coloured bands, and a larger `smooth_px` made it worse because sky entered the pattern. The scales above `smooth_px` are now measured once for the session from the motion itself (sky and pattern separated in coarse cells, each frame placed by its measured offset) and added to every corrected segment. Cells under a frame's star mask enter neither the sky nor the pattern (the offsets are translations only; under field rotation stars left bright dashes in the pattern and, through the fill of border cells, a bar at the image border in a first full run), and border cells a segment never saw are filled from the sky without compact sources. Measured on M31 (DWARF II, 645 frames, full run against the run before the change): in the final image the colour mottle of the sky at 24–200 px is about 11 % smaller (standard deviation of R−G 0.00448 → 0.00398, of B−G 0.00481 → 0.00428), the luminance streaks along the drift about 4 % (0.00308 → 0.00294). Most of the mottle at these sizes is therefore not sensor-fixed pattern above `smooth_px`. `artifacts/sensor_pattern.json` names the RMS of the coarse part as `coarse_sigma`.
- **Sensor pattern, object mask:** the sky found by the coarse stage is taken out of each segment's median before the small scales are measured, so an extended object is masked only where the model does not explain it. Before, 8–9 % of the M31 frame (the galaxy and the surroundings of bright stars) stayed entirely uncorrected; now about 1 %. In the faint sky of those zones the residual pattern at pixel scale fell from 0.85 to 0.17 ADU, and a hot cluster that had left a trail next to the core is removed.
- **Fixed: wrong motion in `sensor_pattern.json`.** Two bright objects can give the phase correlation a second peak at their separation; when it won once, every later offset of the segment carried the jump (M31, segment 1: `shift_spread_px` 443 instead of 28). A jump of more than 32 px against the previous frame is now checked against that frame. The offsets of all segments share one origin.
- **AI chat:** bold, code and headings of an answer are rendered instead of shown as `**` and backticks; the input tokens of an answer include what was read from or written to the cache.

### (2026-12-20)

**v0.6.1 — built-in KI layer and MCP server, old AI integration removed, AI chat column, Live Image Editor with one command list, resume after a resume (2026-12-20):**

- **Removed:** the Node sidecar `agent_service` (port 3001) with its start, Docker, package and release parts; the routes `/api/ai/*`, `/api/scan/analysis*`, `/api/runs/<id>/completion-analysis`, `/api/pi/run-chat` and the Jev and decision-record routes; in the GUI the "AI Recommendations" view of the Parameter page, the AI analysis card and the Jev advice in the Run Monitor, the Jev pages and settings, the assistant dock with the run chat, and the Tools sub-tab "AI & API".
- **New: KI layer in the C++ backend.** Page **Tools → AI & MCP**: permissions `aus` / `lesen` / `schreiben` (off / read / write, default read; `TILE_COMPILE_KI_MODUS` caps it), offerings of the kind Anthropic or OpenAI-compatible (including local model servers), a key per offering, model choice, monthly budget and usage, and the PI storage location card. A global chat window (Alt+K) and a pointing tool (Alt+Z) for questions about a parameter, run, phase, log line, artifact or scan value. Write actions (config change, start, resume or stop of a run, Live Editor export) appear as cards the person confirms; the AI cannot confirm them.
- **New: MCP server** at `http://127.0.0.1:8080/mcp` with the same tools as the chat window, plus the stdio bridge `tile_compile_mcp`. Over MCP a write takes two calls (preview, then redemption). KI and MCP answer only on loopback; in Docker only with the port published on `127.0.0.1` and the token `TILE_COMPILE_MCP_TOKEN`.
- **Live Image Editor:** the editor has no chat input of its own; questions and requests go to the AI chat column beside it (in read mode the AI only proposes in text, in write mode it edits the session through its tool). Structured commands (the list **Commands**) work without a model. The text parser for free text is no longer reachable from the page.
- **AI texts follow the interface language:** the help of a parameter in the pointing tool, in local answers and from `tc_parameter_erklaeren` comes from the interface texts (German by default, English on request) instead of the English schema description; local answers and their hints exist in both languages; the data of a place is shown with names instead of field keys.
- **AI & MCP page:** models are chosen from the list the provider reports (`POST /api/ki/modelle`) or entered by hand, shown as removable chips; saving no longer jumps to the top of the page; the usage table names the offering when one model was used through two offerings.
- **Live Image Editor, steps:** the editor lists the applied steps above its chat; with the pointing tool (button in the editor or Alt+Z) a step can be chosen and the AI asked about it (reference `live:<session>:<index>`); the pointing tool and its window now lie above the editor. A command and the image itself can be pointed at (references `live:<session>:befehl` and `live:<session>:bild`), so the pointing tool has targets before the first step. The command dropdown is replaced by one list **Commands** (grouped as before): a click runs the command, with the pointing tool on it asks about it; the editor's Point button opens the list. The window of a command shows its help text at once; the two list headers stay usable while the tool is on. The page's files are served with `Cache-Control: no-cache`.
- **AI chat as a column:** the chat window is a column at the left edge that shares the width with the page, the Live Image Editor and dialogs instead of covering them; a handle at the left edge (and the header button, Alt+K) opens and closes it from everywhere. While the editor is open, a question in the chat carries the editor's image as its reference, and the editor reloads image and steps after the answer. New tool operation `tc_live_editor` `befehl`: the AI lets the editor run one of its commands like a click, which also opens that command's dialog with live preview. The dialog can open with values the AI proposes (`werte`). The tool description now lists every operation with its parameters and ranges (black point, white point and gamma are `levels`), so a stated value is carried out instead of asked back. The presets stand below the command list.
- **AI not active, hint:** when the AI is switched off or no offering with a model (and key) is usable, the AI buttons (chat button, the handle, both Point buttons, Alt+K, Alt+Z) show a dialog that says what is missing, with **Cancel** and **To the settings**. The Point button is no longer hidden while the AI is off.
- **Dialogs in the app's look:** confirmations, messages and the preset name prompt (Live Image Editor: reset, repeat, save and overwrite preset; run archive: exclude, relink, delete run files) are dialogs of the app instead of the browser's own.
- **Resume after a resume:** a downstream resume is compared with the config the reused files were made with, not with the run-start config. A BGE resume with changed `bge` values therefore no longer blocks later PCC/HMS resumes with `FORWARD_STAGE_CONFIG_SCOPE_MISMATCH` (runner and web backend). Recorded in `artifacts/downstream_state.json`; derived from the event log and config revisions for older runs. After an aborted resume, or when PCC wrote no new result, a later entry is refused with `FORWARD_STAGE_DOWNSTREAM_STATE_INCOMPLETE` and the message names the phase to resume from.
- **MCP command:** the AI & MCP page offers the command with `--scope user` and says that without it the entry applies only to the folder in which the command is run, and that a running Claude Code session sees the server only after a restart or `/mcp`.
- **AI & MCP page, more settings:** the effort field of an OpenAI-compatible offering (`effort_feld`), eager tool-input streaming of an Anthropic offering (`eager_input_streaming`) and the two cache prices of a model can be set on the page (before: only in the settings file). With the English interface the error texts of the KI layer are shown in English (by error code).
- **Fixed: "No AI offering is chosen" although one is shown as chosen.** After an offering was deleted and created again (new id, e.g. `anthropic_2`), the choice still named the old id; the page showed the first offering as selected, the chat answered locally. The backend now moves such a choice to the first offering and its first model when settings are read or saved.
- **Resume failed, message:** the Run Monitor shows the runner's reason first and only counts the `[CONFIG-MIGRATION] WARN` lines instead of printing them before it.
- **Removed:** the old local answerer `POST /api/pi/assistant/ask` with its module (`pi_assistant`); local answers come from the KI layer. `/api/pi/assistant/capabilities`, `/run-context` and `/select-context` remain. 629 interface texts that no code used any more were removed from `i18n/de.json` and `i18n/en.json`.
- **Docs site:** `mkdocs build --strict` passes again: the two working analyses whose links point at source files (`pipeline_optimierungsanalyse_2026-12-08_de.md`, `pipeline_entrauschung_analyse_und_umsetzung_2026-12-13_de.md`) are kept out of the site, one dead mockup link is plain text; the Jev evidence documents moved to `docs/PI/attic/`, and `web_backend_cpp/config/pi_decisions/` points at the archived paths.
- **Pointing tool window:** larger (560 px wide, grows to the lower edge of the page), the answer always has room, the window can be moved by its head and resized at its corner, the data of the place folds away after the first question; on narrow screens it is a sheet at the bottom edge.
- **After a code review (2026-12-20):** the retention category `conversations` and the 90-day maintenance now cover the KI conversations (`ki_gespraeche/`); the docs for `tc_doku` are shipped in the Docker image and the packages, and MCP offers them as `tc://doku/<id>`; the Linux release of the second workflow ships `tile_compile_mcp`, the Windows packages ship the CA bundle next to the backend; HMS/BGE preview images go to the model at 1600 px at most and count against the budget; the pointing tool is hidden while the KI is off and shows the local data of a place when no offering is usable; the mode select does not offer what the environment forbids, and the MCP card warns about write mode without a token; the run history shows whether the KI or an MCP client started, resumed or stopped a run; `start_gui3_docker.bat` passes every `TILE_COMPILE_KI_<NAME>_KEY`.
- **Old data deleted at the first start after the update:** the PI database `pi_store_v2.sqlite` below schema v10 and, together with it, everything else in the PI storage folder (Live Editor sessions, timeline presets, backups); there the folders `context_chat/`, `run_chat/`, `pi_decisions/` and the files `memories.jsonl`, `shadow_predictions.jsonl`, `jev_decisions_settings.json` (it holds the Jev key), `jev_decisions.log`, `pi_agent_traffic.log`; `ai_scan_config.json` and `.ai_analyses/` in the backend's runtime directory; `.tile_compile/pi_model_capabilities.json`; in every run folder `artifacts/pi_run_chat_history.json` and `artifacts/pi_outcome_recorded.json`; the old keys in `ui_state.json` and in the browser's local storage. **Kept:** `scan_metrics_cache/`, all other run files (images, caches, provenance, metrics), `pi_models/`, `ki_gespraeche/`, `ki_verbrauch.jsonl`. The report is at `GET /api/ki/altbestand` and in the backend log (lines `[KI Altbestand]`).
- **Database schema v10, no migration:** an older PI database is deleted, not converted; the new one starts empty (memories and run learning data of older versions are not carried over). The tables of Jev, decision records, analysis contexts and assistant events are gone.
- **Keys:** a key is now set per offering on the page AI & MCP and stored in `ki_keys.json` in the user's configuration directory (Linux `$XDG_CONFIG_HOME/tile_compile`), or taken from the environment: `ANTHROPIC_API_KEY` for an Anthropic offering, `TILE_COMPILE_KI_<NAME>_KEY` for any offering; the environment takes precedence. Old keys are not read any more and can be deleted by hand: the entries in `~/.pi/agent/auth.json` saved from the old "AI & API" card (the file belongs to the pi agent and is shared with other pi programs), and in the project's `.env` the provider variables only the sidecar read (`OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY` and the others of the old `.env.example`) with its settings (`AI_SCAN_*`, `AI_AGENT_*`, `TILE_COMPILE_AI_AGENT_AUTOSTART`). `ANTHROPIC_API_KEY` is still read.
- **Docker:** the start scripts no longer know `--env-file` and `--no-agent`; new are `--bind` (default `127.0.0.1`) and the KI volume `./tmp/docker-ki`. The image contains no Node.js.
- **Node.js is no longer needed** to build or run the application.
- **Without replacement:** the interface for managing memories (review, export, import, dedupe; the routes `/api/pi/memories*` remain) and the audit list (`/api/pi/audit` remains), the AI recommendation views (ask in the chat window instead), Jev, and the traffic views of raw provider requests (usage and the tool log replace them: `/api/ki/verbrauch`, `/api/ki/ereignisse`).
- **Docs:** user guides, Live Image Editor guides, the AI & MCP guide, PI workflow, Docker and build reference follow the new layer; superseded plans moved to `docs/PI/attic/`; `scripts/pruefe_doku_ki.sh` checks that active documentation no longer points to the old integration. Specification: `docs/api/ki_mcp_contract_de.md`.

**v0.6.0 — Sensor pattern against walking noise, configuration checked against the code, HMS without PCC abort, per-frame cosmetics in the main run, GUI texts for every parameter, website and docs:**

**Resume of a CLI-started run, website and docs (2026-12-19/20):**

- **Resume after a CLI start:** a run started outside the GUI has no `run_start` config revision; the GUI saves the original as `resume_previous_config` before writing the resume config, so an HMS/PCC/BGE resume failed with `FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH`. The runner now also accepts a recorded revision whose sha256 equals the run provenance.
- **Website** [tile-compile.eibrain.org](https://tile-compile.eibrain.org/): every phase on a real M42 run, the GUI, films and 30 raw frames to try; linked from the READMEs and these docs.
- **Node.js check of the launchers** (`start_backend.sh/.bat`, `packaging/gui3/start_gui3.sh/.ps1`) asks for >= 22.19, as `agent_service/package.json` does (it checked >= 20; an older Node then failed inside the sidecar).
- **Version:** the CMake projects (runner, CLI, web backend) carry the release version (0.6.0) instead of 1.0.0, so `--version` matches the releases.
- **Docs brought in line with the code:** runner subcommands `reconstruct` / `resume-reconstruction` in the quick start and installation, the short CLI reference rewritten, `migrate-config`, `scan-metrics`, `--version` and the `pcc-run` options in the CLI reference, the GUI guide's parameter categories and phase order, the example config lists, Node.js >= 22.19 for the AI sidecar, a luma denoise section with its defaults in the configuration reference, the Raw Stack pages in the navigation.

**PCC/HMS without abort, dead keys removed, linearity threshold and per-frame cosmetics in the main run (2026-12-19):**

- **HMS without a successful PCC:** an OSC run no longer aborts with `FORWARD_HMS_REQUIRES_ASTROMETRY_AND_PCC` when `hypermetric_stretch.enabled` is on but `pcc.enabled` or `astrometry.enabled` is off. `hypermetric_stretch.require_successful_pcc` now decides: `true` (default) skips HMS (HYPERMETRIC_STRETCH `skipped`, `reason: pcc_not_successful`, `pcc_reason` `disabled`, `no_wcs`, `no_catalog_stars` or `fit_failed`); a disabled PCC leaves the downstream successful, an enabled PCC that fails still fails the run. `false` stretches the uncalibrated RGB (`input_stage: without_pcc:<reason>`) and a PCC failure is not fatal. The separate `preprocess` command still always skips HMS without a successful PCC.
- **Removed keys:** `registration.max_blind_chain_depth`, `registration.blind_chain_strong_anchor_cc`, `pcc.apply_attenuation` and `hypermetric_stretch.color_strategy` had no effect (no blind chain goes deeper than one step, the PCC fit is always diagonal, `color_strategy: auto` used `fixed_color_strategy` as well). The legacy migration strips them with a warning. The HMS preview dialog has no colour strategy select any more; `fixed_color_strategy` is disabled there unless `mode` is `ready_to_use`.
- **`linearity.min_overall_linearity`** is evaluated: when the sampled share of linear frames (`overall_linearity`) is below it, the run warns (no abort; flagged frames are still rejected one by one) and writes `below_min_overall_linearity` to the linearity artifact.
- **`stacking.per_frame_cosmetic_correction`** (and `_sigma`) now also acts in the main run: a sigma-based hot-pixel correction of every frame in NORMALIZATION, after the static defect map and before normalization (CFA-aware for OSC), so it reaches the normalized-frame cache. It is part of the sampling plan's defect identity; a resume with a changed value (or a changed sigma while it is on) is refused with `PER_FRAME_COSMETIC_REQUIRES_NORMALIZATION`.
- **`bge.autobge.*` range checks** run for every `bge.method`, not only for `autobge`/`auto`; an out-of-range value fails when it is written.

**GUI and live editor (2026-12-19):**

- **Texts for every parameter:** all 323 schema parameters have a label, tooltip and explain text in German and English (380 keys added); every existing text was checked against the code and 726 were corrected (stated defaults, the old registration cascade, switches without effect).
- **Run monitor status:** the monitor follows the backend status; a resume ends on `run_end`, a stale browser state can no longer pin a run at "running", and runs outside the runs folder report their directory and status.
- **Live editor:** structured preset commands without a model, edge-preserving bilateral filter, SCNR (green removal), message keys for backend summaries, a banner for an expired session, localized strings.

**Sensor pattern from the lights (walking noise):**

- **`calibration.sensor_pattern.enabled`** (new, off by default). Measures the pattern fixed on the sensor from the session's own calibrated lights and subtracts it from every light before registration. When the sky drifts slowly and mostly in one direction across the sensor (alt-az smart telescopes without dithering), the stack does not average such a pattern away but smears it along the drift into streaks; a master dark from few frames, taken on another day and at another temperature, matches it only in part and adds its own pixel noise. Per time segment (`segments`, 3; at least `min_frames_per_segment`, 60): the per-pixel temporal median of the unregistered frames (each frame's level per CFA parity plane removed), only scales below `smooth_px` (30 sensor px), extended objects (`object_sigma`) and star residues masked to zero. A segment is corrected only when the sky moved enough (no position holds more than `max_shift_density` 0.4 of the frames within `star_radius_px` 3) and when the pattern variance is at least `min_gain` (5) times the noise the median itself adds; otherwise it stays unchanged with status `skipped_insufficient_motion` or `skipped_low_gain`. Runs with or without bias/dark/flat; RGB input is skipped. Artifacts: `artifacts/sensor_pattern.json`, `artifacts/sensor_pattern_seg<N>.fits`; corrected frames carry `SNSRPAT = T`. The motion test measures offsets against a key frame that follows the session (field rotation decorrelates frames far apart). On M31 (DWARF II, 645 x 10 s, the master dark of 10 frames, all three segments applied: shift density 0.07/0.20/0.12, gain 23) the streak amplitude of the finished image fell by 40 % (variance by 64 %), its sky noise by 11 % and star S/N rose by 10 % (each measured on its own pixel grid), core, disk and colour unchanged; about a third of the streak amplitude remains. On a Canon session of 30 frames (one segment of at least 16) the gain test refused (gain 1.37), the result is bit-identical to the run without it. On M42 (610 x 10 s, gain 6-7, about 570 px of drift) noise fell by 2-3 %; on IC434 (359 x 15 s, gain 2.8-3.0 under the first default of 2) noise rose by 3-6 % and star S/N fell by 4-7 %, so `min_gain` defaults to 5, which skips it.

**Configuration checked against the code (2026-12-19):**

- **Stricter validation:** `data.bayer_pattern` must be `auto`, `RGGB`, `BGGR`, `GRBG` or `GBRG` (case-insensitive; empty and the old `NONE` still mean `auto`), a typo no longer acts like `auto`. `astrometry.search_radius` must be 1–360, `bge.fit.polynomial_order` 2 or 3, `reconstruction.common_overlap_required_fraction` in (0, 1] (0 used to pass validation and then failed in the coverage step), `luma_denoise.wavelet.boost` >= 0.
- **Darks:** a `darks_dir` that exists but holds no matching darks now falls back to `dark_master`, as bias and flat always did; before, the run aborted.
- **OSC with `bayer_pattern: GBRG`** and no colour hint in the FITS header now runs as OSC with GBRG; before, it was taken for the old default and run as MONO.
- **`luma_denoise.wavelet.boost`** is written when a config is saved (it used to be dropped) and is in the schema and the GUI.
- **Schema:** the CLI hands out `tile_compile.schema.json` embedded at build time instead of a stale hand-kept copy or a file looked up from the working directory. Schema descriptions, the configuration reference (DE/EN) and the GUI texts of all parameters and of the live image editor were checked against the code; tests hold the schema defaults to the C++ defaults, the YAML schema to the JSON one, and every stated default in a text to the schema.
- **Multiband validation** reasons name the configured limits (`fwhm_ratio_max`, `min_stars_p90_tail_elongation`) instead of the defaults.

### (2026-12-18)

**v0.5.4 — Annotated preview with verified stars, PCC highlight protection for single-channel plateaus:**

**PCC highlight protection:**

- A white level seen as a plateau in one channel only now counts when another channel reaches it (at least 5 pixels within 3 % below it, none more than 3 % above it); the level then holds for all channels. In a stack of shifted frames small clips often pile up in one channel only: on M45 (Dwarf II) G showed a plateau at 4061 while R and B reached 4086 and 4113 without one, and the pink cores (R/G 1.78) now match their halo (R/G 0.89, 411 pixels). Canon, M42, IC434, IC5070, M31 and M16 stay bit-identical. The PCC phase reports `white_level_channels_reaching`.

**Annotated preview:**

- **`annotation.enabled: true`** (new section, on by default). At the end of `HYPERMETRIC_STRETCH` the runner writes `outputs/annotated_preview.jpg`: the stretched image with deep-sky objects (Messier, NGC, IC, Sh2; circles of their catalog diameter), the brightest stars with name and magnitude and the faintest stars detected and verified against Gaia, beside a panel with object, instrument, focal length, pixel size, frames (stacked of scanned), pixel scale, field, centre, rotation, background, noise sigma, FWHM, position check, faintest verified star, PCC and highlight protection. Every star shown is verified: a brightest star only where the image has its core at the catalog position (at least 10 sigma and half the highest value within 12 px; saturated cores are noisy plateaus), a faint star only when its centroid lies within 2 px of a Gaia star and its measured magnitude (zero point from stars with S/N >= 20) agrees with the catalog. Its S/N uses the flux noise measured on sky positions: the drizzled stack's noise is correlated, an aperture's noise is 2 to 3.7 times sigma times the root of its pixel count, and a count of detections at sigma-based S/N 5 was mostly noise (on M42 the inverted image gave 9069 of 11080), so the panel shows no star count. The same verification on the inverted image of M42 and M45 verified no star. Measured on the linear image before the stretch; the faintest stars only where every frame covers the image. Gaia comes from the local Siril catalog (ends at about G 15, marked as the catalog limit; the brightest stars come from Siril's named-star list); object and star names from Siril's installed catalogue (derived from OpenNGC, not shipped). Labels avoid each other and the markers. Without a WCS the step reports `no_wcs`; it never changes a FITS output and never fails the run. The HMS phase reports `annotation`, `artifacts/annotation.json` lists the marked stars and objects; resumes from HMS or earlier downstream phases may change the section. Keys: `output`, `max_width`, `bright_stars`, `faint_stars`, `object_catalog_dir`. On M45 (Dwarf II): Alcyone V 2.87 to Asterope, NGC1432/1435, IC349, position check 0.52 px rms, faintest verified G 12.64; on M42: Hatysa V 2.77, c Ori, tet01 Ori C, M42, M43, NGC1973/75/77, NGC1980, NGC1999, Sh2-279, position check 0.48 px rms, faintest verified G 15.00 (catalog limit). PCC and HMS FITS stay bit-identical.

### (2026-12-18)

**v0.5.3 — Photometric scale per frame, registration fixes, static defect map, support-aware denoise at the stack edges, PCC highlight protection:**

**Photometric scale and frame weights:**

- **`normalization.photometric_scale: ensemble_star_flux`** (new default; Methodik §5.2 step 3a). After registration the photometric scale of every frame and channel is measured from a fixed star set of the reference frame (median flux ratio), so sessions with different exposure, optics or transparency stack at one signal level. The cache is rescaled by 1/s, the background and noise of `normalization.json` by s; `artifacts/photometric_scale.json` lists scale, star count and residual per frame. `exposure_ratio` keeps t_f/t_ref. On M16 with two cameras mixed the sky noise fell from 0.52 to 0.31 (S/sigma 117 -> 136).
- **`global_metrics.noise_variance_weighting: capped`** (new default). The global weight is multiplied by (median sigma / sigma_f)^2 on the scaled frames, clamped at 1: frames through cloud, which the scale brings up together with their noise, lose weight instead of reaching the upper clamp (M42: their share fell from 17.7 % to 2.4 %). `full` also raises quieter frames and was worse on M16; `off` keeps the plain quality index.
- **Adaptive global weights** fall back to the static weights when the predictive utility is uninformative: the strongest correlation must reach 3/sqrt(n) (utility 9/n, Methodik §5.3.3 point 3). On IC5070 utilities of 0.007, 0 and 0 had put 78 % of the weight on the background metric (sky noise 0.560 -> 0.542, the value before the photometric scale); with 30 Canon frames the static weights lowered the sky noise by 2 %.
- A resume after the photometric step no longer fails on the normalization predecessor check (the normalization id is recomputed after the cache is sealed).

**Registration:**

- **Anchor warps composed in the right order.** Both warps are inverse maps; the reversed order gave an NCC near 0 for every non-master anchor, so frames only an anchor could place (the 180-degree-rotated group of M16) stayed unresolved and others were placed several pixels off. M42: 103 of 610 frames move by more than 1 px (frames 110-118 cc 0.63-0.78 -> 0.97); no frame gets a lower correlation.
- **Orientation consensus for the outlier rule**, meridian-flip aware: per side the median deviation over the full window and over the run of anchors up to the first jump of more than 15 degrees between neighbours, the smaller one counts. Frames right after a flip are no longer rejected (Canon frames 2 and 3, cc 0.97).

**Static defect map (`stacking.static_defect_map`, off by default):**

- Fixed hot and cold pixels are found in CFA sensor space from pilot frames before normalization (same-parity residuals in units of the robust parity noise, their temporal median, drift between frames, isolation and dust tests, cap and veto) and repaired in every frame right after reading. Artifacts `static_defect_map.json/.bin`; the map hash enters the sampling plan, a resume with a changed map is refused. The report shows it in a card of its own.

**Denoise and HMS at the stack edges:**

- **`outputs/effective_support.fits`**: the minimum effective frame count n_eff over the channels, written by MULTIBAND (derived from the store for older runs).
- **`luma_denoise.wavelet.noise_source: effective_support`** (new default): after the global pass an edge pass scales the thresholds with s = clamp(sqrt(0.85/u), 1, 4) from the coverage map; the fully covered core stays bit-identical, the under-covered edges become much quieter. Without a coverage map the result is the global one (`global_fallback`).
- **`hypermetric_stretch.local_contrast.local_noise_shrink`**: soft shrink of the local-contrast detail where support is low; **`local_contrast.protect_highlights`** (default on) soft-limits the brightening boost to the headroom, so a bright core and its stars no longer burn out (M42: 0.121 % of the pixels above 0.98 -> 0.062 %, at 98 % of the contrast gain).
- **`luma_denoise.star_protection.local_background_px`**: the star cut is made against a local background, so a bright nebula or galaxy core is no longer protected like a star. `luma_denoise.wavelet.local_noise` exists for stacks with uneven coverage and is off by default (it cost signal on IC434 and M42).
- `support_noise_check`: a read-only check that a run's store n_eff predicts the noise of its fused image (IC434: correlation 0.95).

**PCC highlight protection:**

- **`pcc.highlight_protection: auto`** (new default) with `pcc.highlight_knee: 0.85` and `pcc.highlight_color: ring`. A core in which one channel clips at the white level has no true colour; the PCC gains turned it into a cast (Canon M42 core magenta: R x1.31, B x1.56 on a clipped G). The white level is found in the PCC input as a plateau near the top of each channel's histogram (at least two channels agreeing within 3 %, not more pixels above it than on it). Pixels from the knee upwards take, at their luminance, the chroma of the unclipped pixels around the clipped area (`ring`) or grey (`neutral`). Away from clipped areas, and without a plateau, the image stays bit-identical; the PCC phase reports the white level and the pixels changed.
- Measured: Canon M42 core (R+B)/2G 1.255 -> 1.095 (surrounding nebula 1.14), saturation 0.246 -> 0.124; the violet discs in the star cores of IC434 and M42 and the pink core in M31 are gone; M16 byte-identical.

**Defaults and profiles:**

- Clip bounds 5/5 in `tile_compile.yaml` (4/4 gave 9-13 % more pixel noise and cut 1.5-2.5 % of the star flux). The M42, M31 and IC434 example profiles use the settings of their reference runs (pixfrac 1, clip 5/5, luma and chroma denoise), which the current code reproduces bit for bit.
- **Breaking:** `hypermetric_stretch.large_scale_contrast` is removed (amount 2 burnt the M42 core into the clip); the legacy migration strips it with a warning. `reconstruction.drizzle.output_scale` accepts only 1 at validation (the forward drizzle v2 path stores on the native grid and failed only after registration before).

**Performance (identical outputs):**

- SOURCE_QUALITY_MAPS: blocked vertical box-filter passes and exact radix median selection (2838 -> 1982 CPU-s on IC434a; full run 2186 -> 1611 s wall). PCC speckle suppressor row-parallel (132 -> 47 s). SAMPLING_GEOMETRY: CUDA coverage gather on the frame's column window into page-locked planes (375 -> 243 s). No duplicate coverage spools or source quality map copies.
- CPU and CUDA agree where they differed: the CPU pilot barrier keeps its post-veto accepted set like the device; weighted Hazen percentiles sort stably like the device.

**Report, GUI and fixes:**

- German report texts for the source-quality hints, the multiband selection reasons and the reconstruction-products note; keys with `< > & "` now match the escaped HTML. The HMS preview has the local_contrast fields and honours `highlight_ceiling_percentile`.
- GUI labels and help (de/en) for `normalization.photometric_scale`, `global_metrics.noise_variance_weighting` and the three highlight keys.
- macOS backend build fix (Apple Silicon v0.5.2: `to_string` on the 128-bit file clock count).
- The PI sidecar (`agent_service`) uses `@earendil-works/pi-coding-agent` 1.10.0 (was 1.6.0); none of the breaking changes of 1.7-1.10 touch its API use (in-memory sessions, resource loader, model runtime), and its 76 tests pass.
- Small OpenCV matrices are set element by element instead of with the comma initializer, which OpenCV 5.1 no longer has.
- The Windows bundle is built in MSYS2 UCRT64 instead of MINGW64, whose repository no longer carries opencv, cfitsio, yaml-cpp and nlohmann-json; it needs Windows 10 or later (or the Universal C Runtime).

### (2026-11-24)

**v0.5.2 — Pipeline denoise that keeps stars sharp, path checks before runs, code audit and frontend redesign:**

**Pipeline denoise (`chroma_denoise`, `luma_denoise`, HMS):**

- **`chroma_denoise.mode: off | manual | auto`.** `auto` scales the blend on the chroma noise excess: the measured chroma/luma ratio divided by the ratio that independent channel noise would give in the chosen colour space. Excess 1 means ordinary independent channel noise, below 1 shared noise, above 1 extra colour noise. At or below `auto_min_excess` (0.5) the pass is skipped, from `auto_full_excess` (1.0) on it runs at the full blend, linear in between. Both thresholds are provisional and not yet calibrated. An optional guided filter (`chroma_guided`) is available.
- **Adaptation on the excess.** The strength adaptation now follows the same excess (`adaptation = clamp(excess / adaptation_reference_excess, 0.8, 1.4)`). Before, it read the raw ratio, so independent channel noise almost always ended at 1.4. `adaptation_reference_ratio` is migrated to `adaptation_reference_excess` when a config is loaded. **This changes the result** of every run with chroma denoise and ordinary noise (1.0 instead of 1.4).
- **`luma_denoise.sharpness_guard`** (default off) measures FWHM and peak of bright stars before and after the pass, backs off the strength in steps and rejects the pass if the FWHM still grows more than `max_fwhm_increase_pct` (1 %).
- **`hypermetric_stretch.params_from_pre_denoise`** (replaces `anchor_from_reference`, migrated): HMS derives every parameter (anchor, output scaling, MTF midtone) from the state without denoise and applies it to the denoised image. The post-stack passes are taken out through PCC's linear part (`PCCResult::applied_linear`), before the speckle suppressor. The delta is kept in `outputs/post_stack_denoise_delta_*.fit` for a PCC resume, the state in `outputs/pcc_predenoise_*.fit` for an HMS-only resume; the backend HMS preview uses it as well.
- **`chroma_denoise.preserve_luminance: hms_profile`** restores, after the chroma pass, exactly the luminance HMS stretches (sensor profile weights instead of Y = 0.25/0.5/0.25), so colour noise no longer leaks into the stretched luminance.
- **`chroma_denoise.excess_from_pre_denoise`** measures the excess on the image without the luma pass. The luma pass had inflated it (M42 2.40 instead of 0.97, M31 1.93 instead of 0.97, IC434 2.68 instead of 0.98).
- **Defaults.** The three switches `preserve_luminance: hms_profile`, `excess_from_pre_denoise: true` and `params_from_pre_denoise: true` are on by default. Without a denoise pass the output stays byte-identical (verified on copies of M42, M31 and IC434). With them, luma + chroma leave the star FWHM of the final image unchanged where it grew before (M42 +9.5 %, IC434 +4.45 %).
- **Diagnostics.** `phase_end` of HYPERMETRIC_STRETCH reports `output_scaling`, `params_source` and `pre_denoise_post_stack`; the chroma stats report `excess_source`, `luminance_preserved`, `auto_mode_scale` and the excess; the report shows the auto and guard diagnostics.
- **Measured on IC434** (`ic434a_20261123_203422`, resumed from BGE, final image against the run with everything on): denoise off gives ×2.1 luma pixel noise and ×3.1–3.3 colour pixel noise with the same mottling and stars 0.65 % narrower; the three switches off give more mottling than no denoise at all (×1.13–1.17), colour mottling +42–62 % and stars 2.4 % wider. The control run with the original config is byte-identical.

**Config cleanup:**

- **Breaking: removed config keys.** `registration.prewarp_interpolation` (the prewarp always interpolates cubic) and `registration.pre_debayer_method` (no demosaic step read it) were parsed and validated but never passed on. The legacy migration strips both with a `[CONFIG-MIGRATION] WARN`; they were removed from schema, examples, `tile_compile.yaml`, docs and the JEV screening arms.
- **New option `registration.model_prediction_max_residual_px`** (default 0.7 proxy px): model-predicted frames whose median star residual exceeds it, or cannot be measured, are left out of the stack.
- **`hypermetric_stretch.local_contrast`** (parsed and used before) is now in `tile_compile.schema.json`/`.yaml` and the config reference.
- **Doc examples.** Snippets with `bge.enabled` (rejected by the parser) and `pre_debayer_method: linear` (never a valid value) were fixed; every YAML block of the config docs now loads and validates. The example configs set the denoise switches explicitly, and the README and practical guides explain them.

**Path checks before runs:**

- **New library check (`config/path_check`).** Every non-empty configured path that does not exist (calibration masters and directories, ASTAP, Siril catalog) is reported. If a standard location or another source of the same data exists, the run warns and uses it; if the run needs the data and nothing replaces it, the check blocks. Calibration has no standard location.
- **ASTAP paths** are resolved in the library (`astrometry/astap_paths`). A configured but missing `astap_data_dir` falls back to the per-user default, like an empty one. `is_astap_available` now also accepts D-series catalogs (`.1476`); before, the registration astrometric rescue never ran with D05/D20/D50/D80.
- **Where it runs:** `validate-config` returns a separate `path_issues` array and accepts `--project-root` (also `/api/config/validate`); the Parameter window shows a path-check panel; run start checks the effective YAML (blocking issues stop the start, warnings go to the run-warning banner); the runner checks before the first phase of reconstruct, both resume paths and preprocess.

**Code audit (tile_compile_cpp, web_backend_cpp):**

- Calibration frame discovery and averaging are shared in `runner_shared` (double sum, NaN skipped per pixel); the two post-stack denoise blocks are one function.
- `end_pilot()` with OpenMP and stack storage, source cache LRU hit check and full-row reads, exception propagation in `parallel_for_indices`, EINTR retry in the disk cache store, atomic FITS RGB writes.
- The drizzle profile store and its manifest were removed. The CUDA clip parity harness moved from `tile_compile_lib` to the tests target.
- An M31 comparison run (645 frames) gave byte-identical FITS and drizzle band output before and after these changes.
- Backend: shared helpers instead of copies (base64url, `/proc` scan and process-group termination, run event file lookup, ISO time parsing, FITS plane reading, catalog archive extraction), audit security fixes and an origin guard.

**Frontend (web_frontend_v3):**

- **Redesign** of tokens, base, layout, components and page CSS and of the run dashboard.
- Shared yaml-scalar and canvas-zoom helpers for the BGE/HMS previews, `ApiClient.wsUrl()`, an AI traffic component, page lifecycle and image blob utilities.

**PI image operations (web backend):**

- `chroma_denoise` smooths the chroma with a guided filter on the luminance, keeps the luminance and protects stars and fine structure with a smooth mask (3–8 σ above the sky, Sobel edges).
- The luminance `denoise` is a 3-scale B3-spline à-trous wavelet soft threshold in 32-bit float, weakened under the same mask. 8-bit input is converted and returned as before.

**Build and docs:**

- `cmake/TileCompileOpenCV.cmake` picks the OpenCV build whose CUDA major version matches the toolkit, for both CMake projects. An automatically resolved choice is re-evaluated on the next configure instead of sticking like an explicit `-DOpenCV_DIR`.
- The generated Doxygen HTML is no longer tracked or published (about 7,800 files / 91 MB that no page linked to); the API page explains how to generate it locally.
- **Validation:** tile_compile_cpp 525/525; web_backend_cpp 34/35 (`run_start_naming` fails as before); jev_screening 24 OK; web_frontend_v3 9/9.

### (2026-11-05)

**v0.5.1 — PI decision trace, unified run assistant, and code-review cleanup:**

**PI decision trace and persistence:**

- **SQLite storage.** PI memories and decision records moved to one SQLite database (`PiDatabase`), with a one-time import of the old JSONL files. The decision-record store adds an overlay, redaction, and compaction. Jev persistence, preview routes, and a user reason catalog run on the same storage.
- **Stable run contexts.** Run contexts are keyed by a stable `run_uid`. A context whose run directory moved can be relinked explicitly instead of being matched by guesswork.
- **Decision write points:**
  - Each persisted scan-AI analysis records one `llm_proposal`.
  - Scan-AI and preview applies record a `config_apply` linked through `parent_decision_id`.
  - `POST /api/pi/proposals/<id>/reject` records a `config_reject` with optional catalog-validated reasons. Rejection is idempotent. An applied proposal cannot be rejected (409), and applying a rejected proposal is refused with `PROPOSAL_REJECTED`.
  - Memory reviews are recorded with validated reasons.
  - Recording is best effort: a failure is reported as `decision_record_written=false` and does not fail an apply that already saved.
- **Apply intent and recovery.** An apply first writes an intent containing the pre-write config hash, then the saved hash and path. Repeating an interrupted apply reconciles against the config on disk, fail-closed:
  - If the config is unchanged, the preview returns to pending.
  - If the config was already saved, the apply completes once (`recovered=true`).
  - Anything else returns `PREVIEW_RECOVERY_REQUIRED` (409).
- **Replay linkage.** Proposals now link to the runs they produced (M5). Jev batch applies carry full provenance, and lock handling is complete.

**Retention and run learning archive:**

- **Run learning snapshots** are kept independently of run artifacts. The history page shows retained run archives and offers guarded file deletion.
- **`PiRetentionStore`** applies a fixed v1 policy to previews, raw Jev parts, user text, and idle conversations. It also provides:
  - confirmed forget of a run and reset of a category, both leaving content-free tombstones;
  - managed SQLite backups that expire after 14 days;
  - a confirmed restore that reconciles the external deletion journal before it replaces the active database.

  WAL checkpoint and VACUUM failures are reported as failed maintenance.
- **Sidecar traffic logs** (prompt and response text) are pruned to 30 days. Lines with a missing or invalid timestamp are dropped.
- **Domain isolation.** Learning models are now strictly separated by domain.

**Unified run assistant:**

- **Global dock.** A run assistant dock is available on every page, with stable UID-scoped threads.
- **Restored state.** Durable Jev cards and persisted scan-analysis contexts come back after a reload.
- **Shared handoffs.** Guarded preview cards and the Resume draft handoff are shared with the dock.

**Post-run advisor:**

- **New measurements.** The advisor reports measured BGE deltas, stretch clipping, and paired post-run star shape. The star metric uses the same paired-aperture method as the comparison metric.
- **Jev selection.** A constrained post-run Jev selection was added, and suggestion dismissals now persist.
- **External run directories.** Advice resolves external run paths and aliases consistently, and the measurement evidence is rendered in the UI.

**Code-review cleanup (tile_compile_cpp):**

- **Breaking: removed config keys.** These keys were parsed but never read. Legacy config migration strips them with a `[CONFIG-MIGRATION] WARN`:
  - `output.crop_to_nonzero_bbox`
  - `data.linear_required`
  - `reconstruction.keep_profile_cache_after_run`
  - `reconstruction.clipping.{min_fraction,min_n_eff,guard_fallback}`
  - `reconstruction.diagnostics.{preview_forward_drizzle_uniform,persist_forward_drizzle_uniform_store}`
  - `registration.blind_chain_drift_threshold_px`

  Schema JSON/YAML, docs DE/EN, examples, the backend catalog, and i18n were updated together.
- **Unreachable code removed.** The registration-phase tail never ran in production because it was always called with `registration_only=true`. It covered SAMPLING_GEOMETRY, PREWARP, and the uniform preview/store after the early return. The tail, its helpers, and about 40 other dead functions and types were removed. Production coverage still comes from the parallel forward-stage SAMPLING_GEOMETRY.
- **Duplicates merged:**
  - `denoise_common` helpers
  - `resolve_astap_paths`
  - the PCC masked RGB loop
  - `core::read_stdin_text`
  - image config structs, now aliased to the config structs
- **Stable forward-drizzle v2 resume hashes.** Struct padding is zeroed before store hashing, on CPU finalize and in CUDA `d_init_record`. Resume checkpoint hashes are now reproducible.
- **CPU performance:** parallel FD v2 finalize and parallel multiband and AutoBGE hot loops. The CPU polygon clip is split into a per-column and a per-row step (`polygon_clip_columns` / `polygon_clipped_rows_area`); the result is bit-identical to `polygon_rectangle_intersection_area`. New diagnostics fields: `v2_finalize_seconds`, `v2_cpu_scatter_seconds`, `v2_cpu_fold_seconds`.
- **CUDA:**
  - clip header with bit-exact early-outs
  - separate test-harness translation unit
  - contiguous planes with a row window
  - pinned staging buffers
  - `DevBuf` RAII
  - non-blocking coverage stream
  - `-lineinfo`
- **Fixed example.** `forward_drizzle_streaming.example.yaml` is valid again.
- **Validation:**
  - CPU and CUDA suites: 507/507 each, including 18 CUDA parity cases (cleanup commit). After the merge of the CPU polygon-clip change, the suite in the default build passes 508/508.
  - All 13 example configs validate.
  - Backend ctest: 31/32. The failing test is `run_start_naming`, a fixture problem in an untouched route.
  - An IC434 run on real data with the old config: registration and SAMPLING_GEOMETRY are identical to the earlier result, and forward-drizzle raw, uniform, and reconstructed outputs are bit-identical wherever both are finite.

**Platform, frontend, and examples:**

- **PI sidecar.** `agent_service` now pins `@earendil-works/pi-coding-agent` 1.5.0 (previously `^0.87.1`). Sidecar typecheck and 76/76 sidecar tests pass.
- **HTTPS gateway fix.** Pages served over HTTPS now use relative `/api` paths. Before, behind the HTTPS workspace gateway, the API client switched to `http://<host>:8080` and the browser blocked those requests as mixed content. That broke features such as the directory picker.
- **New example.** An IC434 AI example profile was added under `tile_compile_cpp/examples/`.

### (2026-10-03)

**v0.5.0 — CFA Forward Drizzle v2 production cutover and the Jev decision layer:**

**Reconstruction (CFA-aware-Forward-Drizzle):**

- The CFA Forward Drizzle + Multiband reconstruction was rebuilt as the gate-verified v2 line and cut over to production: frozen affine gate-0 reference, isolated oracle prototypes, dense scatter for affine warps, a bounded-reservoir sigma-clip estimator, the gate-6 prototype kernel, gate-8 local warps, and gate-9 streaming multiband fusion. It is now the pipeline's single reconstruction method.
- Band-fold input amplification was eliminated, band boundaries resume with an atomic commit, and fixed CUDA buffers now leave explicit device headroom.
- A pilot and a full-frame estimator were added for the CPU and CUDA forward-drizzle paths.
- Forward-drizzle performance and I/O: parallel GLOBAL_QUALITY/SQM build, source-X bounding plus an O3 race fix, a dense-footprint coverage path, target-column windows in the stripe enumerator and accumulate path, a column-tiled CUDA store path, Q rectangle views with seek-read of the compact quality-map binary, a per-band record memo, and the run-internal source block-check index. The STACKING phase now passes downstream data through instead of re-encoding it.
- Registration gained a plausibility gate that rejects implausible model-predicted warps.
- Colour pipeline: opt-in adaptive average-neutral colour-cast correction with brightness-dependent strength, optional sky neutralization (`neutralize_sky`), and scale-selective large-scale contrast in the HyperMetric Stretch (`large_scale_contrast`), tuned via star exclusion and sigma-scaled margins and enabled by default for the M42-class example profiles.
- New full-frame DWARF II example profiles for M42, M31, and IC434 plus luma_denoise variants; the shipped M42 `target_bg` was aligned with the config default.

**Jev decision layer (jev-ki):**

- Verified Jev provider protocol end-to-end (OpenRouter via `/api/alpha/decisions`) with contract schemas, a field inventory (281 leaves, 47 protected), and the protected-paths candidate catalog.
- Added the pre-run `pi_decision_state` builder, deterministic pre-rules, candidate validation, `resolve_decision`, and a separate Jev outcome store/recorder.
- `agent_service` gained a Jev decisions adapter (independent HTTP client, strict validation); the backend exposes the `pi_decision_service` routes and an eval harness.
- Frontend Jev page: Jev settings card, a dedicated Jev traffic panel, on-demand scan metrics with restart/force, plain-language reasons and a clear "Jev was not asked" state, one question per candidate group with selectable recommendations and apply-batch, `candidate_facts` passed to the provider, a Check-status button, and a global AI/Jev on-off switch. Jev save conflicts now state that the on-disk config changed instead of overwriting.
- Evaluation framework: frozen release policy v2 with a retrospective registry and replay tooling, matched-star pair metrics (nearest-maximum matching with alignment and geometry fit), a determinism check, effect-size screening docs, table-driven candidates (sensor profile, `set_pixfrac`, `set_clip_sigmas`), and a recorded rejection of `enable_adaptive_weights`.
- Scope v2 decisions: protected paths reduced to hard gates and user-domain values, value grids in the candidate catalog, object class as a user statement, and a retention rule for evaluation runs.
- Post-run advisor: deterministic read-only advice with a shared resume-scope table, the `/api/pi/post-run/advice` route, a run-monitor card, and apply that prepares a new run or a resume.

**Platform and packaging:**

- Windows portability: `_mkgmtime` for event timestamp parsing, `GetProcessMemoryInfo` for RSS metrics, open/fsync durability shims in the geometry cache, and `std::clock` for MinGW geometry stats.
- macOS release packaging now targets macOS 15 on the `macos-15` runners, pins `openssl@3`, and builds a minimal static OpenCV instead of the Homebrew formula.

### (2026-08-24)

**v0.4.A — Native local Gaia DR3 astrometry fallback and BGE draft compatibility:**

- **Astrometry fallback:** ASTAP remains the primary plate solver. If its quad matcher returns no valid WCS, the runner now performs an in-process, offline near-solve against the local Siril/Gaia DR3 catalogue already installed for PCC. It never starts Siril and makes no network request.
- **Robust wide-field matching:** The native solver detects up to 2,000 image stars, queries the local Gaia catalogue from the approximate pointing and optical scale, tries both image orientations, and supplements the existing triangle match with pair-distance voting plus a similarity-fit refinement. This covers stacks whose image-star brightness order differs from Gaia's magnitude order.
- **WCS and pipeline coverage:** A successful local solution is persisted as a standard linear TAN/CD WCS sidecar and is available from the normal pipeline, raw-preprocessing postprocess, and resume paths. The fallback needs `RA`, `DEC`, `FOCALLEN`, and `XPIXSZ` or `YPIXSZ`; it intentionally does not estimate SIP distortion terms.
- **Astrometry diagnostics:** Phase events record `solver: local_gaia_dr3`, image/catalogue/inlier star counts, and reflection state on success. If both solvers fail, `local_gaia_error` and the same counters are retained in the `solve_failed` event and resume error instead of leaving the Gaia attempt invisible in the Run Monitor diagnostics.
- **BGE draft migration:** Browser drafts saved before the removal of `bge.enabled` are migrated at every outgoing configuration boundary (validation, save, save-as, and run start). `bge.enabled: false` becomes `bge.method: none`; an enabled legacy draft preserves a non-`none` method or uses `classic`. The cleaned draft is written back to browser state so stale localStorage data cannot cause a persistent validation loop.

### (2026-08-23)

**v0.4.9 — `bge.enabled` removal, PI/UI config sync fixes:**

- **Breaking config change:** Removed the legacy `bge.enabled` boolean. `bge.method` (`none`/`classic`/`autobge`) is now the sole on/off switch for BGE -- `bge.enabled` could silently disagree with `bge.method` (whichever a given writer set last won unpredictably; `method` was always authoritative once present, so e.g. `enabled: false` next to a stale `method: classic` still ran BGE). A config that still sets `bge.enabled` now fails to load with a validation error naming `bge.method`. Removed from the JSON/YAML schema (both the embedded `get-schema` output and the checked-in `tile_compile.schema.json`/`.yaml` reference copies), the `Config`/`BGEConfig` struct, and all serialization/artifact/JSON-catalog references; runtime reads now compute `method != "none"` inline where the boolean is still needed downstream (e.g. `image::BGEConfig::enabled`, artifact `"enabled"`/`"requested"` fields, which keep their existing external key names).
- **Root cause found and fixed:** The PI "faint_nebula" run-chat recommendation and the Parameter tab's `bge.enabled` field both used to write `enabled` without touching `method`, silently producing exactly this inconsistent state. The PI hint now sets `bge.method: none` directly; the frontend's generic `setConfigValue()` now centrally translates any incoming legacy `bge.enabled` write (from old PI memory replay, action-plan re-application, etc.) into the equivalent `bge.method` write instead of leaving a dead key that the backend would reject on save.
- **Parameter tab data-loss fix:** The Parameter tab discarded unsaved edits whenever the user navigated away and back (e.g. Parameter → Run Monitor → Parameter), because the page is torn down and rebuilt on every sub-tab switch and unconditionally re-fetched `config.yaml` from disk. It now skips the reload while there is an unsaved (`dirty`) draft.
- Updated three example configs (`aqmh_tuning`, `bright_star`, `M45_high_altitude_strong_rotation`) that still carried the legacy field -- two of them had `enabled: false` next to `method: autobge`, i.e. were already silently running AutoBGE despite the `enabled: false` they shipped with.

### (2026-08-21)

**v0.4.8 — CUDA RGB fallback and GPU telemetry:**

- **CUDA fix:** The AQMH RGB CUDA session now starts only when the preceding Luma/core pass has successfully confirmed GPU usage. After a GPU fallback, the slow or failing RGB CUDA attempt is skipped and the CPU path is used directly.
- **Fallback diagnostics:** CUDA fallbacks now record specific reasons, including invalid input, exceeded frame limits, insufficient VRAM, failed CUDA calls, and failed chunk-buffer allocations.
- **Telemetry:** Reconstruction artifacts and phase metrics record the fallback reason, whether the RGB CUDA session was actually used, and its runtime.

### (2026-08-19)

**v0.4.7 — CUDA double-buffering fix, AQMH performance, PCC/HMS fixes, PI refactoring, and registration improvements:**

**CUDA reconstruction fix:**

- Fixed GPU performance regression caused by mandatory double-buffering: the device-budget was halved from 60% to 30% of free VRAM, which halved `chunk_rows` and doubled the chunk count. Since CUDA kernel time dominated (>99% of pipeline time), the overlap benefit was negligible while overhead doubled. The fix restores 60% VRAM budget, allocates one buffer set first with retry, then optionally attempts a second set for double-buffering only when VRAM is sufficient. Single-stream single-buffer mode is the default; double-buffering remains available as an adaptive fallback for GPUs with ample VRAM.
- Fixed `triangle_star_matching` header/definition mismatch: the header declaration in `global_registration.hpp` had 9 parameters while the definition in `global_registration.cpp` had 11 (two additional cached-star pointers). Default arguments were incorrectly duplicated in the definition. Header now declares all 11 parameters with defaults; definition no longer repeats defaults.

**AQMH reconstruction performance:**

- Parallelized chunk frame loading with OpenMP across frames using dynamic scheduling for I/O overlap.
- Accelerated sigma clipping with in-place Quickselect median/MAD selection and stack buffers, eliminating per-iteration allocations.
- Vectorized quality map decoding with SIMD and optimized bilinear upsampling coordinate lookups.
- Subsampled large canvases during FWHM validation to reduce post-processing overhead.
- Inlined uniform control averaging into the reconstruction loop to avoid a separate pass.

**PCC and HMS fixes:**

- Fixed photometric color calibration issues affecting green cast and channel balance in stacked output.
- Fixed HyperMetric Stretch glitches affecting stretch application and preview rendering.
- Added PCC detail header with auxiliary metadata for calibration diagnostics.

**Registration improvements:**

- Reworked `runner_phase_registration.cpp` with stronger anchor handling, improved cascade refinement, and safer fallback behavior for difficult sessions.
- Added `triangle_star_matching` cached-star parameters to avoid redundant star detection across registration attempts.
- Updated registration process flow documentation.

**PI and AI services:**

- Refactored backend PI routes and AI route handling: `ai_routes.cpp` simplified, new `pi_context_v2.cpp`, `pi_parameter_catalog.cpp`, `pi_recommendation_validator.cpp`, and `pi_schema_utils.cpp` added for structured recommendation validation.
- Added PI context protocol compression plan documentation.
- Expanded agent-service frame analysis and run-chat services with improved streaming and context handling.
- Added `pi_image_ops` test coverage and fake CLI fixture for backend tests.

**Frontend:**

- Improved live image viewer with enhanced preview lifecycle and drag detection.
- Updated AI-Empfehlung page with refined run-chat UI and recommendation display.
- Added CSS component styles and updated i18n strings in both German and English.

**Configuration and schema:**

- Updated `tile_compile.schema.json`, `tile_compile.schema.yaml`, and `tile_compile.yaml` with new and revised parameter defaults.
- Updated configuration reference and practical examples documentation in both English and German.
- Removed obsolete sharpness example profiles (`sharpness_100_cubic`, `sharpness_100_cubic_affine`, `sharpness_100_cubic_affine_local`, `sharpness_100_lanczos4`, `sharpness_100_linear`).
- Updated `aqmh_tuning.example.yaml` with current parameter set.

**Documentation:**

- Added AQMH reconstruction optimization documentation (`docs/AQMH/attic/aqmh_reconstruction_optimierung_de.md`; archived 2026-09-10).
- Updated registration process flow documentation (`docs/process_flow/phase_1_registration.md`).
- Removed obsolete M31 stacked RGB comparison document.

### (2026-08-08)

**v0.4.6 — AQMH reconstruction quality, registration robustness, PI/AI integration, and run-monitor improvements:**

**AQMH reconstruction and registration:**

- Replaced order-dependent neighboring-frame registration chains with `independent_global_consensus_v2`: fixed anchors are independently solved against the master reference, and every ordinary frame evaluates up to five nearest fixed anchors plus the master in the same global coordinate system. Direct selection now requires at least two transforms agreeing in wrapped angle, scale, and transformed center/corners, or one strong candidate that is clearly superior in global NCC. Ambiguous frames remain unresolved for frame-independent master ECC, astrometry, or the global model; valid direct-global source selections cannot be replaced by temporal transforms, recovered frames cannot propagate transforms, and registration artifacts record the exact gates and aggregate consensus decisions.
- Improved global registration for long or difficult sessions with stronger anchor handling, cascade refinement, affine refinement, smooth local refinement, confidence checks, and safer fallback behavior.
- Added registration-confidence weighting and chain-depth penalties so uncertain or indirectly registered frames contribute less aggressively to AQMH reconstruction.
- Extended AQMH reconstruction candidate handling with immutable raw-AQMH output, uniform-control comparison, adaptive low-frequency neutralisation, structure-masked detail candidates, and validation against both the uniform control and raw baseline.
- Added and aligned AQMH reconstruction controls for asymmetric sigma clipping, structure masks, registration-weight guards, RGB/debayer-first processing, and sequential RGB memory handling.
- Improved AQMH diagnostics and reconstruction artifacts, including raw/selected output separation, validation metadata, cache/backend information, and safer resume dependencies.
- Added regression coverage for AQMH quality maps, reconstruction, validation, debayering, registration cascades, linearity, and GPU/CPU-related behavior.

**Progress, logging, and Run Monitor:**

- AQMH diagnostics now reports visible progress while processing frame/block diagnostics and while writing diagnostic artifacts; the existing `AQMH_DIAGNOSTICS` phase remains resumable and is shown correctly in the v3 Run Monitor.
- Fixed repeated live-log entries caused by periodically reloading the same run-log tail. The frontend now appends only new or non-overlapping log lines.
- Improved phase, progress, warning, and run-status handling during normal runs and resume operations, including restored phase state after reload.
- Added clearer runtime/build and acceleration information for reconstruction and registration phases.

**PI and AI services:**

- Updated `@earendil-works/pi-coding-agent` to `^0.84.1` and raised the agent-service Node.js requirement to `>=22.19.0`.
- Updated the agent-service lockfile with Node 22 and adapted streaming handling to the `0.84.x` delta-only `message_update` event format.
- Expanded AI prompt and provider handling, frame analysis, run chat, model/auth status, and provider payload support.
- Added backend AI/PI routes and run-analysis context handling for configuration, diagnostics, validation artifacts, logs, and resumable phase recommendations.

**Frontend and configuration:**

- Expanded the v3 Parameter Studio with AQMH explanations, parameter guidance, validation-aware controls, calibration controls, and aligned English/German translations.
- Synchronized AQMH configuration defaults, schemas, examples, practical configuration documentation, and methodology references.
- Added build-information generation and runtime version/build metadata to the CMake and runner setup.
- Added sharpness and registration comparison profiles and documented the related M31/AQMH evaluation results.

### (2026-07-25)

**v0.4.5 — PI API key configuration bug fix:**

- Corrected the PI sidecar/frontend status contract: the frontend recognises `auth_storage` as a stored API key and no longer incorrectly displays it as missing.
- After **Save Key**, the UI immediately reloads providers, models, and key status. The sidecar activates the key during saving, so a browser refresh is no longer necessary.
- The API key input field is cleared after a successful save for safety and clarity.

**v0.4.4 — AQMH GPU and MAPS performance optimizations:**

- **AQMH_MAPS:** Bilinear Psi upsampling and logarithmic accumulation were fused into one pass, eliminating the large intermediate upsample matrix.
- **MAPS runtime:** In the native 64-frame A/B test, Psi upsampling/accumulation decreased by 19.5% and total quality-map computation by 6.7%. All 64 Q-map cache files remained bit-identical.
- **CUDA reconstruction:** The CUDA build now links `OpenMP::OpenMP_CUDA`, so the parallel host-preparation loops are compiled and executed with OpenMP.
- **Reconstruction runtime:** In the controlled native 64-frame test with identical chunk geometry, the reconstruction core decreased from 47.31 to 31.70 seconds (33.0%). Host preparation decreased from 30.33 to 14.46 seconds (52.3%).
- **Telemetry:** AQMH artifacts now record separate MAPS-stage timings as well as CUDA host preparation, H2D, kernel, D2H, result commit, and summed worker timings.
- **Regression:** Raw AQMH FITS remained bit-identical with identical `chunk_rows` (0 of 8,507,400 pixels differ). The full suite passed 240 of 241 test cases; the only skipped CUDA unit test had no CUDA-device access in the sandbox process.

### (2026-07-24)

**v0.4.2 — PI Live Image Editor command suite and reusable editing workflows:**

**New GUI commands and deterministic image operations:**

- **Levels:** Added `levels` with validated `black` (`0…1`), `white` (`0…1`), and `gamma` (`0.1…5`) parameters. Black/white ordering is enforced in backend validation and frontend controls.
- **Curves:** Added the GUI-only `curves` operation with 2–32 control points. The editor displays a gamma-style graph, supports click-to-add, drag-to-move, and double-click/right-click removal, and uses the same clamped Catmull-Rom spline in frontend and backend. Curves is excluded from the AI operation prompt.
- **Shadow Recovery:** Added `shadow_recovery` with strength `0…1`.
- **Highlight Recovery:** Added `highlight_recovery` with strength `0…1`. Explicit highlight/spitzlicht requests are routed to the dedicated dialog even when an AI model proposes generic brightness plus recovery operations.
- **Color Balance:** Added global red/green/blue correction plus optional shadow, midtone, and highlight RGB adjustments with luminance-weighted deterministic application.
- **Local Contrast:** Added `local_contrast` with strength `0…1` and radius `0.5…10`.
- **Chroma Denoise:** Added `chroma_denoise` with strength, structure protection, and `soft`/`strong` modes.
- **Crop:** Added deterministic axis-aligned and rotated crop operations. Screen-to-image coordinate conversion remains correct after zoom and pan; crop bounds remain inside the visible image area. Crop bypasses the AI sidecar.

**AI proposal and parameter dialogs:**

- Dialog-based commands are validated but no longer applied by `POST /api/pi/live-image-chat`. The endpoint returns `requires_confirmation` and structured proposed operations.
- Dedicated command-intent routing normalises levels, shadow, highlight, color-balance, local-contrast, and chroma-noise requests. Wrong, legacy, multi-operation, or invalid model responses are replaced by safe deterministic suggestions.
- Added `POST /api/pi/live-image-chat/preview-operation` for non-persistent previews calculated from a clone of the current FITS image.
- Added debounced preview requests, stale-response rejection, pointer lifecycle guards, and validation-aware parameter ranges.
- Parameter and curve dialogs use a shared symmetric theme, can be dragged by their header, and are constrained to the visible browser area.
- Added **Before/Current view** checkbox. Disabling it displays the unchanged canonical current image; enabling it displays the current temporary preview.
- **Apply** commits the operation through the deterministic backend. **Cancel** invalidates pending preview work and restores `currentImageSrc` without changing FITS, history, or undo/redo.

**Timeline, history, and presets:**

- Replaced inverse/rebuild-only undo assumptions with exact pre/post pixel snapshots for every operation. Threshold, crop, denoise, CLAHE, and other lossy operations now undo exactly.
- Added persistent `edit_history` alongside the active `operation_history`. Apply, adjust, undo, and redo actions are recorded explicitly.
- Added `POST /api/pi/live-image-chat/reapply`. Clickable chat entries can execute their stored operation parameters again without AI.
- Added global timeline presets under `.pi_memory/presets`. Backend routes list, create, overwrite, and atomically apply presets. The frontend provides themed selection, **Save**, **Save as**, overwrite confirmation, and **Apply**.
- Presets store the effective operation sequence plus the complete edit timeline and can be applied to any run.

**Preview, reset, compatibility, and documentation:**

- Retained the previous committed preview for click-based Before/Current comparison.
- Reset recreates the canonical `live_edit.fits`, removes stale derived previews, clears chat/edit/undo/redo history after confirmation, and updates the run preview.
- Replaced `cv::getRotationMatrix2D` with an equivalent explicit affine matrix for OpenCV 5/macOS compatibility.
- Added and aligned English/German UI strings for commands, parameter controls, dialogs, previews, presets, crop, comparison, and repeat actions.
- Expanded the English and German Live Image Editor guides with AI proposal semantics, deterministic fallback, live preview, curves, history, and presets.
- Added spline-operation regression coverage and retained complete Live Image Session test coverage.

### (2026-07-23)

**v0.4.1 — PI Live Image Editor:**

**Live Image Editor (backend `web_backend_cpp/`, frontend `web_frontend_v3/`, sidecar `agent_service/`):**

- **Non-destructive editor:** Interactive image editor operating on a canonical working copy (`outputs/live_edit.fits`) derived from the immutable source FITS. The source FITS is never modified. All operations are applied to in-memory float CV_32F BGR data and persisted after each change.
- **Chat-driven operations:** Users issue natural-language commands (e.g. "helle das Bild auf", "erhoehe den Kontrast"). When the PI AI sidecar is available, the request is forwarded with a JPEG vision preview and recent operation history. The AI returns structured operations with parameters. The backend validates and applies them locally. When no sidecar is available, a local fallback parser selects the operation from keywords and derives conservative strengths from image statistics (luminance quantiles, mean saturation).
- **Phase 1 operations:** brightness (midtones/shadows/highlights), contrast, saturation, sharpen (unsharp mask), denoise (Non-Local Means), bilateral filter, green removal (rmgreen), CLAHE (local contrast), threshold, invert, reset.
- **Phase 2 operations:** vibrance, color_temperature, unpurple, fixbanding, star_desaturation, dehaze. Implemented in `pi_image_ops.cpp`, fallback parser, AI system prompt (`liveImageChatService.ts`), and frontend dropdown (`FEATURE_PHASE = 2`).
- **+/- Adjust:** Signed operations (brightness, contrast, saturation, vibrance, color_temperature) support iterative +/- buttons. The adjust mechanism rebuilds deterministically from `original_fits` + base operations + N × adjust_step, ensuring exact reproducibility without accumulating floating-point drift. `adjust_base_size` captures the undo-stack depth at the time `set_adjust_step` is called.
- **Repeat:** Non-adjustable operations offer a "repeat" button (`POST /api/pi/live-image-chat/repeat`) that reapplies the last operation with identical parameters without calling the AI. The repeated operation enters the undo stack and operation history.
- **Undo/Redo:** Deterministic rebuild from `original_fits` + undo_stack entries — no pixel snapshots needed, even for non-invertible operations (CLAHE, bilateral, denoise, threshold). `operation_history` mirrors the current undo_stack at all times. Undo decrements `adjust_count` for adjust-source entries; redo increments it.
- **Before/After comparison:** The previous preview image is retained after each operation. Clicking the image or the VORHER/AKTUELL badge toggles between the previous and current state. Drag detection prevents accidental toggle during pan.
- **Reset with confirmation:** `window.confirm` dialog before reset. Reset copies the original source FITS to `live_edit.fits`, deletes the chat history file, clears undo/redo/operation_history/chat_history, removes stale derived PNG/JPEG previews, and triggers an immediate run-preview refresh via the `onClose` callback.
- **Session persistence and resume:** `live_edit.fits` is the canonical working state. Chat and operation history are persisted in `.pi_memory/live_image_chat/<run_id>_<hash>.json`. On resume (`POST /api/pi/live-image-chat/create`): if `live_edit.fits` exists, it is loaded directly; if only history exists, operations are replayed once and the working FITS is materialized. `LiveImageSessionStore::create` accepts separate `original` and `current` matrices. `persist_live_session` deletes the history file when both histories are empty (post-reset).
- **Linear preview rendering:** `render_fits_preview_png` and `render_fits_preview_png_for_pi` detect `live_edit`/HMS/PCC filenames and render with direct `[0,1]→[0,255]` mapping — no `robust_range` stretch, no gamma. `linear_float_to_u8` helper replaces per-pixel lambda. `render_float_bgr_to_bgr8` and `render_float_planes_to_bgr8` use the same mapping. This ensures the run preview, editor preview, and exported FITS all agree.
- **FITS export metadata:** `write_float_bgr_to_fits` now writes `DATAMIN=0.0`, `DATAMAX=1.0`, and `CTYPE3=RGB` headers so FITS viewers can apply the correct display range.
- **Run preview integration:** `scoreArtifact` in `run-image-preview.js` prefers `live_edit.fits` (score 250) over HMS (score 100). `openLiveEditor` helper passes a refresh callback so the run preview reloads after editor close or reset. A "Live Editor" button is shown next to the artifact path.
- **Session eviction:** `evict_expired(1800, 5)` called on create to enforce 30-minute timeout and max 5 sessions.
- **AI sidecar:** `liveImageChatService.ts` system prompt updated with Phase 2 operation schemas, adjustable vs. repeatable distinction (signed operations → adjustable; one-sided operations → not adjustable; sharpen → repeatable). `repeatable` field added to AI response schema. Operation history trimmed to last 10 entries for prompt context.
- **Frontend:** `live-image-viewer.js` expanded with before/after comparison, repeat button, drag-vs-click detection, `beginOperation`/`commitOperation`/`cancelOperation` lifecycle for preview management. `FEATURE_PHASE` raised to 2. Preset commands reorganized (localContrast and colorDenoise removed from presets; Phase 2 commands added). Chat history restored on resume regardless of `resumed` flag.
- **i18n:** New strings for `confirmReset`, `compareBefore`/`compareAfter`, `repeat`/`repeatDone`, Phase 2 command labels and help texts, `ui.button.live_editor` — in both `de.json` and `en.json`.
- **Documentation:** `docs/guides/live_image_editor_de.md` (58 lines) covering working image, preview rendering, operations, AI usage, and export. `docs/PI/pi_live_image_chat_plan.md` updated to reflect implementation status (Phase 1-2), `live_edit.fits` persistence, deterministic undo/redo without snapshots, reset with confirmation, and resume from working FITS.
- **Tests:** `test_pi_live_image_session.cpp` expanded with operation_history mirror assertions after undo/redo, sharpen +/- rebuild test, reset operation test (clears stacks and chat history), and repeat operation test.

### (2026-07-22)

**v0.4.0 — PI Run-Chat, AQMH v0.2.1 conformance, documentation reorganisation:**

**PI Run-Chat (branch `piai2`, PRs #56 and #57):**

- **Run-specific PI chat:** New run chat in Run Monitor and AI-Empfehlung page. The chat provides schema-validated, pipeline-aware recommendations with deterministic action-plan validation, resume-phase computation, and run-artifact context (config, diagnostics, validation, logs).
- **Backend PI service:** New C++ PI service layer in `web_backend_cpp/` with `pi_routes.cpp` (2357 lines), `pi_memory_store.cpp` (947 lines), `pi_tool_registry.cpp` (373 lines), `pi_action_validator.cpp` (201 lines), `pi_context_builder.cpp` (99 lines), `pi_assistant.cpp` (98 lines), `pi_action_plan.cpp` (80 lines), `pi_ai_request_builder.cpp` (112 lines), and `pi_storage_paths.cpp` (134 lines). New tests: `test_pi_routes.cpp`, `test_pi_memory_store.cpp`, `test_pi_action_plan.cpp`.
- **AI sidecar extensions:** `runChatService.ts` (162 lines) for run-specific chat, `providerRateLimit.ts` (106 lines) for rate limiting, `providerPayload.ts` (70 lines) for multi-provider payload formatting, `piExtensions.ts` (47 lines), `modelService.ts` expanded (+487 lines) for multi-model support, `frameAnalysisService.ts` expanded (+257 lines), `trafficLog.ts` expanded (+118 lines).
- **Frontend integration:** `ai-empfehlung.js` expanded (+1142 lines) with run-chat UI, `run-monitor.js` expanded (+1191 lines) with chat panel and run-image preview, new `run-image-preview.js` component (164 lines), `input-scan.js` updated (+34 lines), `run-history.js` updated (+26 lines).
- **PI documentation:** New `docs/PI/pi_workflow_gui3.md` (53 lines), PI recommendations docs expanded (+45/+47 lines EN/DE). Implementation plans (`pi_run_chat_empfehlungs_chat_datenplan.md`, `pi_integration_architektur_tile_compile_plan.md`) moved to `docs/PI/attic/`.
- **Design principle:** The PI AI may interpret and prioritise, but schema validity, action-plan validity, and resume-phase computation are deterministically validated in the backend. The AI receives config paths, schema constraints, artifact diagnostics, and pipeline phase context to prevent plausible-but-wrong recommendations (e.g. recommending `stretch.star_pressure` which is a diagnostic value, not a config parameter).

**AQMH v0.2.0 → v0.2.1 conformance audit:**

- **F-01 (Raw AQMH immutability):** `AqmhReconstructionPhaseResult` now carries `raw_output` separately from the selected `output`. Raw output is persisted to `outputs/aqmh_reconstructed_raw.fit` before neutralisation/detail-candidate selection. Resume applies the same artifact contract.
- **F-02 (Uniform control semantics):** `compute_aqmh_uniform_control` now separately accumulates the arithmetic mean of finite, reconstruction-support and frame-mask-valid registered samples. Does not inspect Q-map values, global weights, cherry-pick selection, or sigma-clipping. Emits per-pixel validity mask; validation intersects with common overlap.
- **F-03 (PSF-FWHM sharpness proxy):** Methodology formally permits `1/wfwhm` as a post-v0.2.1 cross-infrastructure extension when star metrics are available. AQMH-map `g_sharp` remains the reference/default and fallback. `global_sharpness_source` artifact field added (`"laplacian_variance"` or `"psf_wfwhm_inverted"`).
- **F-04 (Validation mask):** AQMH maps and reconstruction retain reconstruction support for output coverage. Map summaries, diagnostics, all candidate/control/raw validation comparisons, and resume validation now receive a separate common-overlap mask. Non-common pixels excluded from noise, seam, FWHM, star detection, tail, and elongation measurements.
- **F-05 (Background-penalty invalidity):** `calculate_frame_metrics` now accepts optional `frame_valid_mask`. Quadrant medians for sky-gradient only consider bg_mask AND frame-valid pixels. Quadrants with no valid pixels → NaN. `sky_gradient` set to NaN when `background <= 0` or fewer than four valid quadrants.
- **F-06 (Per-metric validation status):** `validation_comparison_json` now emits per-metric status entries (`background_rms`, `fwhm`, `seam_score`, `tail11_abs`, `elongation`), each with `status` (pass/fail/not_applicable), `reason`, `value`, `control`, `regression`, and `threshold`. All four comparison call sites pass the validation config.
- **F-07 (Default reconciliation):** Methodology now distinguishes v0.2.1 reference defaults from current operating defaults: global quality (`g_floor` 0.05→0.03, `g_w_sharp` 0.6→0.55, `g_w_snr` 0.4→0.30, `g_w_background_penalty` 0.3→0.25), structure mask (`low_q` 0.70→0.40, `high_q` 0.97→0.90, `sigma` 2→4), validation thresholds (widened to reduce false rejections).
- **F-08 (Sigmoid temperature):** `g_k_scale` and score clipping `[-8, 8]` formally documented as post-v0.2.1 extension. Formula: `G_f = g_floor + (1 - g_floor) * sigmoid(clamp(g_k_scale * score_f, -8, 8))`. v0.2.1 reference uses implicit scale 1.0 and no clipping.
- **F-09 (Registration guard):** Positive finding — implementation conforms to §4.3. Section 9.4 documentation inconsistency corrected.
- **F-10 (Core invariants):** Positive finding — accumulator rejects invalid pixels, zero maps don't fall back to unweighted mean, separate common and reconstruction masks derived.
- **Methodology documents updated:** `aqmh_methodik_en_v0.2.1.md` (+303 lines) and `aqmh_methodik_de_v0.2.1.md` (+300 lines) with all conformance resolutions, post-v0.2.1 extensions, and default reconciliation.
- **Conformance report:** `docs/AQMH/attic/aqmh_v0.2.1_code_conformance_report.md` (274 lines) documents all findings and resolutions.
- **AQMH tests:** `test_aqmh_validation.cpp` expanded (+226 lines), `test_aqmh_config.cpp` (+21 lines), `test_aqmh_reconstruction.cpp` (+34 lines).

**Runner and pipeline changes:**

- **Post-stack output phase:** New `runner_phase_post_stack_output.cpp` (333 lines) and `.hpp` (120 lines) for cleaner output handling after stacking.
- **Resume hardening:** `runner_resume.cpp` expanded (+554 lines) — AQMH reconstruction resume preserves raw vs. selected output separation, common-overlap mask threaded through validation, resume dependencies documented in `docs/process_flow/resume_dependencies_en.md` (+63 lines) and `_de.md` (+66 lines).
- **Runner shared utilities:** New `runner_shared.cpp` (159 lines) and `.hpp` (32 lines).
- **Pipeline rework:** `runner_pipeline.cpp` (+247 lines), `runner_phase_aqmh_reconstruction.cpp` (+523 lines), `runner_preprocess.cpp` (+55 lines).
- **OpenCL sigma-clip:** OpenCL implementations for median/MAD/percentile and sigma-clipping in reconstruction and stacking paths.
- **CFA mosaic warp:** CFA-safe warp handling improved for OSC data in prewarp phase.
- **AQMH reconstruction core:** `aqmh_reconstruction.cpp` (+99 lines), `aqmh_validation.cpp` (+199 lines), `aqmh_sigma_clip.cpp` (+27 lines), `aqmh_quality_map.cpp` (+16 lines), `aqmh_global_quality.cpp` (+10 lines).

**Documentation reorganisation:**

- **README shortened:** `README.md` from 1560 to ~120 lines, `README_de.md` from 1564 to ~120 lines. Both now contain only overview, quick start, and categorised links.
- **New docs structure:** `docs/guides/` (aqmh_overview, workflow, pi_ai, raw_stack_gui), `docs/reference/` (build, cli, docker, outputs, calibration, project_structure), `docs/changelog/` (releases.md + detailed_changelog.md).
- **MkDocs nav rebuilt:** 8 top-level tabs (Home, Getting Started, User Guides, Configuration, Methodology, Reference, Changelog, API Reference). AQMH v0.2.1 methodology and all process flow phases included.
- **GitHub Pages landing page:** `docs/index.md` rewritten as proper landing page with feature overview, quick start, and categorised documentation links.
- **`docs/about.md` updated** with current feature list and tech stack.
- **PI doc link fixes:** Broken links to old `aqmh_methodik_en.md` fixed in `pi_ai_recommendations_en.md` and `pi_ki_empfehlungen_de.md`.
- **Process flow docs updated:** `phase_4_local_metrics.md` (+276 lines), `phase_5_tile_reconstruction.md` (+319 lines), `phase_6_clustering.md` (+247 lines), `phase_8_aqmh_extensions.md` (+48 lines), `README_en.md` (+213 lines), `README_de.md` (+224 lines).
- **Configuration docs updated:** `configuration_reference_en.md` (+114 lines), `configuration_reference.md` (+118 lines), `configuration_examples_practical_en.md` (+38 lines), `_de.md` (+38 lines).
- **AQMH v0.2.0 Zenodo paper:** New paper bundle in `docs/AQMH/zenodo-0.2.0/` with LaTeX, plots from real run artifacts, and JSON summary.

**Other:**

- `AGENTS.md` (182 lines) added — repository-wide coding standards, build/test instructions, architecture boundaries, and workflow rules.
- `.env.example` expanded (+55 lines) with new PI and Docker variables.
- `agent_service/package.json` updated with new dependencies for run-chat, rate limiting, and multi-model support.

### (2026-07-13)

**AQMH v0.2.0/v0.2.1 implementation (`v0.2.1`):**

- **AQMH pipeline finalized:** Added the complete Adaptive Quality Map Harvesting pipeline (`AQMH_MAPS`, `AQMH_RECONSTRUCTION`, `AQMH_DIAGNOSTICS`) with configuration blocks for `pyramid`, `storage`, `cherry_pick`, `global_quality`, `reconstruction`, `validation`, and `diagnostics`.
- **Global quality weighting:** Per-frame global weights `G_f` are computed from sharpness and SNR summaries via robust z-score sigmoid normalization; `g_floor`, `g_w_sharp`, and `g_w_snr` control the weight distribution.
- **Background-gradient penalty (`v0.2.1`):** Added `aqmh.global_quality.g_w_background_penalty` so frames with strong large-scale sky gradients receive lower global weights.
- **Registration robustness:** NCC computation in `try_method` now clamps negative background values and applies a Gaussian blur before correlation, preventing hot pixels from collapsing NCC for sub-pixel shifts. The near-identity bypass now requires `ncc_identity > 0.7` to avoid false accepts on frames far from the reference.
- **Registration weight guard (`v0.2.1`):** Added `registration_weight_guard`, `registration_weight_floor`, `registration_cc_floor`, `registration_cc_full`, `registration_sequential_factor`, `registration_predicted_factor`, `registration_chain_depth_penalty`, and `registration_chain_depth_max_penalty` to dampen per-pixel weights based on registration correlation and sequential-chain depth.
- **Adaptive neutralization:** AQMH reconstruction evaluates raw, low-frequency-neutralized, structure-masked, and optional control-blend candidates. Every selected candidate must pass against both the uniform control and the immutable raw AQMH baseline; otherwise raw AQMH is preserved.
- **Diagnostics controls:** Added master switch `aqmh.diagnostics.enabled` plus `level`, `per_frame_blocks`, `heatmaps`, `regions`, `format`, and `binary_block_size_px`.
- **Bayer pattern auto detection:** `data.bayer_pattern` default changed to `auto`; FITS header keys `BAYERPAT` and `COLORTYP` now take precedence, with the configured value used only as fallback.
- **Documentation sync:** Updated English and German `configuration_reference` documents with all new AQMH v0.2.1 parameters, correct defaults, and runtime behavior; example configs now use `bayer_pattern: auto` and `memory_budget: 4096`.

### (2026-07-03)

**AutoBGE preview improvements, HMS preview, resume support (`v0.3.B`):**

- **Manual sample points in AutoBGE preview:** Users can now add, clear, and persist manual sample points directly in the BGE preview modal. Points are stored as normalized float coordinates `[0..1]` in the YAML config (`bge.autobge.user_sample_points`), making them resolution-independent. Points survive modal reopenings and resume operations. Manual points are always included in the sample set, bypassing random downselection.
- **Guard rejection reasons in UI:** The BGE preview now displays detailed guard rejection reasons (flatness worsened, background chroma worsened, slope worsened, etc.) with per-channel breakdown and actionable hints. Localization keys added for all guard reasons and hints in both EN and DE.
- **HMS preview:** HyperMetric Stretch preview modal added alongside BGE preview, with live parameter editing and preview image rendering.
- **Resume support:** BGE and HMS preview modals integrate with the resume workflow — applying changes patches the YAML config and triggers a resume from the relevant phase.
- **Frontend formatting:** `bge-preview.js` reformatted for human readability with proper indentation and line breaks.

### (2026-06-27)

**GPU performance optimizations (`v0.3.9`):**

- Added centralized per-worker CUDA stream management across PREWARP, AQMH quality maps, tile and synthetic reconstruction, STACKING, resume, and the preprocessing pipeline.
- Added streaming CUDA acceleration for AQMH_RECONSTRUCTION; frame count no longer determines VRAM usage, with automatic CPU fallback for Cherry-Pick mode or CUDA errors.
- Reduced synchronization and allocation overhead through batched OSC/CFA warps, cached per-worker AQMH CUDA filters, and concurrent RGB-channel stacking.
- Removed the obsolete global OpenCV/OpenCL mutex and added CPU-worker, GPU-usage, and backend information to live progress logs.

### (2026-06-26)

**AutoBGE implementation, AI update (`v0.3.8`):**

- **AutoBGE:** Native C++ implementation of the AutoBGE background gradient extraction, ported from the AutoBGE Siril script (© Adrian Knagg-Baugh, 2025). Two-stage polynomial + RBF background model with smart sample point generation and gradient descent to dimmest local spot. Integrated as `bge.method=autobge` alongside the existing `classic` BGE path.
- **AI update:** New `sky_gradient` metric in `scan-metrics` measures large-scale background gradient (quadrant median diff / overall median), separate from `gradient_energy` (local pixel-scale Sobel). The AI sidecar prompt now uses `sky_gradient` with decision thresholds (≥0.05 → recommend BGE; 0.02–0.05 → moderate; <0.02 → negligible) to provide accurate BGE recommendations. BGE rules updated: prefer `classic` over `autobge`, `poly` over `rbf`, `extended` autotune strategy for nebulosity.

### (2026-06-22)

**GUI v3, calibration improvements, astrometry fix (`v0.3.5`):**

- **New web frontend (v3):** Improved Parameter Studio, Run Monitor, and Input & Scan tab with modern UI components.
- **"Save As" dialog with directory browser:** Modal dialog to select directory and filename for saving config files. Backend `/api/config/presets` now returns subdirectories (`is_dir` field) alongside YAML files.
- **Calibration gain mismatch:** Dark/Flat calibration with mismatched gain now produces a warning instead of aborting the run. `select_dark_inputs` falls back to all available darks when no exact match is found.
- **Warning banner in Run Monitor:** Warnings and errors from the runner are prominently displayed in a dedicated banner during runs.
- **Astrometry fix:** YAML `~` (null) for `astap_bin` was incorrectly parsed as string `"null"` by yaml-cpp, causing `fs::exists("null")` to fail and ASTAP to be reported as "not found". Fix: `IsNull()` check added before parsing `astap_bin` and `astap_data_dir` in `config.cpp`, so null values are treated as empty string and the default path (`astap_data_dir/astap_cli`) is used.

### (2026-06-20)

**PCC fix, AI prompt enhancements, build and smoke test corrections (`v0.3.4`):**

- **PCC green cast fix:** Restored the missing `if (!matrix_is_diagonal)` guard in the adaptive damping logic in `run_pcc` (`photometric_color_cal.cpp`). Without this guard, damping was applied even for diagonal matrices, causing a green cast in the stacked image. The fix ensures damping is only applied for non-diagonal matrices. Validated across multiple test runs (k3-glm, k6-fix) confirming correct PCC matrix and no green cast.
- **AI prompt enhancements:** Enhanced the AI sidecar prompt in `frameAnalysisService.ts` with stricter rules and session context. The AI now receives session geometry (mount type, field rotation estimate, session duration) alongside scan metrics, enabling more context-aware recommendations.
- **Session geometry in `cli_main.cpp`:** Extended FITS header reading to extract RA/DEC and compute session geometry (mount type detection, approximate field rotation from session duration and declination). This data is forwarded to the AI sidecar for analysis.
- **`ai_routes.cpp` fix:** Fixed a bug where `base_config` was stored as a raw string instead of a parsed JSON object. Added `session_geometry` to the analysis context sent to the AI sidecar.
- **Parameter tuning validation:** Conducted systematic comparison runs (k2, k3-glm, k4, k5, k6-fix, m31-classic, m31-default, m31-cl1) to validate PCC fix and identify optimal parameters: `weight_exponent_scale` (1.2 vs 1.5), `chroma_strength` (0.7–0.9), `apply_attenuation` (true/false), `background_neutralization_mode` (auto/always). Results confirmed the PCC fix across all configurations.
- **Windows build fix:** `timegm` is a GNU extension not available under MinGW. Replaced with `#ifdef _WIN32` → `_mkgmtime` / `#else` → `timegm` in `cli_main.cpp` for cross-platform compatibility.
- **Linux smoke test fix:** Smoke tests in `release-tile-compile-gui2.yml` hung for 1h+ because `kill` only terminated the bash script, not the backend process. Applied the following fixes:
  - Set `TILE_COMPILE_AI_AGENT_AUTOSTART=0` (prevents agent service from starting)
  - Used `setsid` + `kill -- -PID` for process group cleanup
  - Added `pkill -f tile_compile_web_backend` as fallback cleanup
- **macOS smoke test fix:** Applied the same fixes in `build_local_macos.sh`. Replaced `setsid` (Linux-only) with `python3` + `os.setsid()` since `setsid` is not available on macOS.

### (2026-06-16)

**PI – AI-assisted configuration recommendations (`v0.3.3`):**

- Implemented the PI (Parameter Intelligence) module: the AI sidecar receives the full scan result, frame quality metrics aggregate (`scan_metrics`: FWHM, noise, background, roundness, star count), all relevant configuration parameters with descriptions, and the complete schema constraints (`min`, `max`, `enum`) — and produces validated, data-driven configuration recommendations.
- `scan_metrics` are now forwarded from the backend to the AI sidecar in both POST and SSE analysis routes (`ai_routes.cpp`).
- `config_schema` sent to the sidecar now includes `minimum` and `maximum` from the JSON schema; the AI prompt formats these as `min:`/`max:` per parameter line and contains an explicit rule: values MUST stay within `[min, max]`.
- Per-update validation in `validate_updates_against_schema()`: if the combined patch fails schema validation, each update is tested individually and cumulatively; only the offending updates are rejected with `config_validation_failed` — valid recommendations are no longer discarded.
- `start_backend.sh`: agent_service sidecar is rebuilt automatically via `npm run build` whenever any `.ts` source file is newer than `dist/server.js`; `npm install` runs automatically if `node_modules` is missing or `package.json` changed.
- Traffic log: `prompt_length` diagnostic entry added before the prompt log to verify which sections are present in the prompt without relying on the truncated log output.
- Full documentation: [docs/PI/pi_ai_recommendations_en.md](../PI/attic/pi_ai_recommendations_en.md)

### (2026-06-13)

**AQMH-First Implementation:**
- Top-level `method` field as single source of truth: `method: aqmh` or `method: classic_tile_compile`.
- Config normalization: Missing `method` automatically defaults to `aqmh`, `aqmh.enabled` is derived from it.
- Schema validation for `method` field with enum values `aqmh` and `classic_tile_compile`.
- Frontend: `currentMethod()` API, AQMH as default in Wizard, Dashboard, Parameter Studio.
- Run Monitor: Classic phases are hidden for AQMH (`LOCAL_METRICS`, `STATE_CLUSTERING`, `SYNTHETIC_FRAMES`).
- Rollback: `FORCE_CLASSIC=1` environment variable and `--force-classic` CLI flag.
- BGE: `tile_metrics_source` set to `aqmh_output` for AQMH runs.
- Reports: Standalone AQMH section with quality map heatmaps.
- History: Method tags for filtering and comparison.
- Documentation: [AQMH First Frontend Transition Plan v0.3.0](../AQMH/attic/aqmh_first_frontend_transition_plan.md)

### (2026-06-09)

**Switch to AQMH as default reconstruction method:**
- AQMH (Adaptive Quality Map Harvesting) is now the default reconstruction path. Set `aqmh.enabled: false` to revert to classic TILE_RECONSTRUCTION.
- Normative specification: [AQMH Methodology v0.1.0](../AQMH/aqmh_methodik_en_v0.2.1.md)
- All example YAML profiles updated with `aqmh:` configuration block.
- Full AQMH parameter documentation added to configuration reference and practical examples.
- `k_artifact` implementation default changed to `3.0`, `frac_artifact_max` to `0.25`.
- Main READMEs restructured; classic TBQR documentation preserved in `README_classic_tile_compile_en.md` / `README_classic_tile_compile_de.md`.

### (2026-05-25)

**Raw Stack preprocessing pipeline (`v0.2.8`):**

- Added a new standalone Raw Stack page in GUI2 for end-to-end preprocessing of FITS light frames through to a stacked and post-processed image, running fully separately from the normal Tile-Compile run studio.
- The pipeline covers all phases: Calibration (Bias/Dark/Flat), CFA/Mono Prep, Registration, Quality Analysis, Frame Filtering, Stacking (Sigma/Median/Winsor), Astrometry (ASTAP), Background Gradient Extraction (BGE), Photometric Color Calibration (PCC), and HyperMetric Stretch.
- All configurable parameters (sigma-clip, rejection method, stacking weighting, BGE, PCC, Astrometry, and HyperMetric Stretch) are taken directly from the Parameter Studio configuration — no hardcoded values.
- Output scaling correctly restores background and scale after stacking to produce accurate pixel values.
- Raw Stack UI cleanup: removed Run Monitor button, added full i18n coverage for all labels and buttons.
- See [docs/raw_stack_gui_en.md](../raw_stack_gui_en.md) for the full GUI reference.

### (2026-05-22) 

**implementationHMS:**
- Added VeraLux HyperMetric Stretch (HMS) as a post-PCC pipeline phase.
- HMS now defaults to enabled in the C++ config defaults, `tile_compile.yaml`, and all example YAML profiles.
- The default mode is `ready_to_use`, using adaptive anchor, Auto LogD, target background `0.2`, and output `outputs/stacked_rgb_hms.fits`.
- `mode: scientific` is implemented for controlled stretch output without ready-to-use final scaling/soft clip and with optional `linear_expansion`.
- Resume supports rerunning HMS directly via `--from-phase HYPERMETRIC_STRETCH` for historical runs with existing PCC artifacts.

### (2026-05-20) 

**Build hardening & Frontend cleanup:**
- Fixed RunnerFrameCache build errors: implemented missing `try_load_normalized` and `store_normalized` methods
- Migrated both C++ projects to C++20 (GCC 13+, Clang 16+)
- Hardened web_backend_cpp build with CUDA 13 + OpenCV 4.11 CUDA 13 configuration
- Backend route_utils: fixed incomplete AppState type errors, hardened path validation
- Frontend refactoring: centralized utilities in `src/utils.js` (escapeHtml, getMessage, getStorageJson, humanizeControlId, etc.)
- Migrated shell.js, parameter-studio-page.js, and tooltips.js to ES6 modules with shared utils.js imports
- Eliminated duplicate I18N functions across frontend scripts (message(), textFor(), activeLocale(), getLocale())
- Removed dead code: `param_editor_index.json` (36KB unused duplicate)
- Updated documentation: unified C++20 requirements, release URLs updated to v0.2.5

### (2026-04-26)

**Documentation system and BGE robustness (`v0.2.5`, 2026-04-26):**

- Added professional documentation system using MkDocs Material with Doxygen integration for C++ API reference
- Updated all GitHub Releases documentation with correct binary filenames (tile_compile_gui2-linux-v0.2.4.zip, etc.)
- Added comprehensive installation instructions for pre-built binaries on Ubuntu/Debian, Fedora/RHEL, and Arch/Manjaro
- Restructured navigation with separate User Guide, Configuration, Methodology, and API Reference sections
- Added configurable `bge.sample_estimator` support in YAML configs, schema files, and Parameter Studio (`quantile`, `sigma_clipped_median`, `sextractor_mode`, `biweight`)
- Extended BGE autotune so it can compare sample estimators and penalize or reject flat models when background/chroma spread indicates a real gradient
- Extended RGB chroma guards across BGE methods, including conservative fallbacks for imbalanced per-channel correction surfaces
- Updated `ic434_background_gradient.example.yaml` with robust RBF/`sextractor_mode` settings for IC434-like red/green background gradients
- Added `docs/reconstruction_audit_2026-04-26.md` with the reconstruction audit checklist and implementation notes
- Hardened reconstruction fallback helpers against mismatched frame/tile shapes and missing or invalid tile weights
- Reworked `reconstruct_tiles_parallel()` to use tile-sized temporary OLA buffers instead of full-frame scratch matrices per tile/sub-batch
- Updated reconstruction memory budgeting so it accounts for global overlap-add accumulators plus per-worker tile scratch
- Removed ineffective reconstruction scheduler/config dead code, including the unused GPU batch field, unused `make_hann_1d()` API, and non-functional underutilization detector

### (2026-04-25)

**Registration performance: parallel anchor-promotion retries (`v0.2.4`):**

- Fixed the direct-registration anchor-promotion loop so promoted-anchor retry passes use the configured parallel registration worker pool instead of falling back to a single-threaded `reg_worker()` call.
- Promotion rounds now build a targeted retry list and only revisit unresolved frames whose nearest active anchor is one of the newly promoted anchors, avoiding repeated full 325-frame passes when the anchor set changes.
- Registration progress now reports the actual job count and worker count for each pass, and `global_registration.json` diagnostics include `reg_promotion_retry_frames` for future runtime analysis.

### (2026-04-24)

**Registration robustness: deep-chain rejection + adaptive anchors + hopping rescue + astrometric fallback (`v0.2.3`):**

- Reject chain-validated frames with `chain_depth > max_blind_chain_depth` and `cc < reject_cc_min_abs` as `deep_chain_low_cc` outliers instead of accepting them; this prevents drift from long sequential chains through cloudy blocks.
- Increased adaptive active-anchor target from `min(21, max(3, (N+59)/60))` to `min(32, max(4, (N+29)/30))`, doubling anchor density for large-N sessions (e.g., 325 frames now use ~12 anchors instead of ~6).
- "Hopping" sequential rescue: when the direct neighbor has low CC or cannot anchor a blind chain, search up to 5 frames (for refine) or 8 frames (for rescue) in each direction for a better anchor with CC > 0.3–0.4, dramatically reducing chain depth in scattered-cloud conditions.
- Astrometric rescue moved to run *after* model-based warp prediction (Section 4b), so ASTAP can now also rescue frames that only have interpolated `model_*` provenances; added `weak_model` condition to `should_try_astrometry` so low-CC model frames are eligible for plate-solving.

### (2026-04-24)

**Hot/dead-pixel correction fix + registration code quality (`v0.2.2`):**

- Fixed `cosmetic_correction_cfa` silently skipping defective pixels inside star regions: `neighbor_threshold` was set to `0.5 × global_threshold`, so star-halo pixels (which sit well above that low bar) were counted as "hot neighbours" and blocked correction of genuine hot pixels nearby. The threshold is now raised to the full global hot-pixel threshold, so only pixels that are themselves hot-pixel candidates count as hot neighbours.
- Added `extreme_outlier` bypass: pixels exceeding `local_median + 5 × local_floor` are replaced unconditionally regardless of neighbourhood support. No real star-PSF pixel reaches that level relative to its same-colour neighbours.
- Added dead/cold-pixel correction: `global_candidate_cold` (`< median − σ_threshold × σ`) and `cold_outlier` (`< local_median − local_floor`) are now also replaced with the local same-colour median.
- All three fixes operate on the raw CFA mosaic before warping and require no dark frames.
- Diagnostic keys in `global_reg_extra` moved into a `diag` sub-object (4.2); downstream-facing keys remain at top level.
- Section headers added to `run_phase_registration_prewarp` to mark the seven major processing phases (4.1).

### (2026-04-23)

**Registration NCC robustness + near-identity guard (`v0.2.1`):**

- NCC computation in `try_method` now clamps negative values and applies a Gaussian blur (σ=1.5) before computing `ncc_identity_overlap` and `ncc_warped`. Raw normalized proxy images carry negative background values and hot pixels that caused NCC to collapse from ~0.88 to ~0.05 for sub-pixel shifts, triggering false near-identity rejections.
- Near-identity bypass condition strengthened with an `ncc_identity > 0.7` guard: a near-zero warp is only accepted as a valid near-identity result when the frame is already close to the reference, preventing false bypasses for frames that simply failed to find a shift.

### (2026-04-14)

**Registration v0.2.0: multi-anchor scaling + astrometric registration/rescue:**

- Global registration no longer relies on rigid `1/3/5` reference buckets. It now uses an N-scaled anchor selection with roughly one requested anchor per 80 frames, forced to odd anchor counts and currently capped at 15.
- Anchor promotion after strong direct matches now scales with `N` as well: the active-anchor target is roughly one anchor per 60 frames, while per-round promotions and the number of extra direct passes grow in a controlled way for long sessions.
- This reduces the classic late-reference failure mode on long Alt/Az datasets, because early and late parts of the sequence can attach directly to nearer temporal anchors instead of being forced through one distant master frame.
- Astrometric registration/rescue in the runner was upgraded in practice: ASTAP-based solves are no longer limited to `cc <= 0`, but can also replace weak or deeply chained results, using the nearest active anchor as the astrometric reference basis.
- New registration telemetry was added to `global_registration.json`, including `requested_ref_frames`, `active_ref_frames`, `reg_target_active_anchor_count`, `reg_promote_limit_per_round`, `reg_max_direct_anchor_rounds`, `reg_direct_anchor_rounds`, and `reg_source_counts`.
- Added the new example profile [tile_compile_cpp/examples/m104.example.yaml](https://github.com/jeamy/tile_compile/blob/master/tile_compile_cpp/examples/m104.example.yaml) for the concrete problem class "Alt/Az, somewhat stronger rotation, poor seeing, weight better frames more strongly"; the DE/EN practical examples and `docs/process_flow/phase_1_registration.md` (since replaced by `phase_2_registration_geometry.md`) were updated to match the current registration flow.

### (2026-04-07)

**TILE_RECONSTRUCTION performance: sub-batch stacking replaces worker reduction (`v0.1.F`):**

- Replaced the memory-budget-driven worker reduction in TILE_RECONSTRUCTION with frame sub-batching. Previously, a 2 GB memory budget capped OSC runs at 3 parallel workers (instead of the configured 8) because the peak RAM estimate assumed all frames loaded simultaneously per worker. Workers now always run at the configured `parallel_workers` count; the budget controls the sub-batch size (frames per batch) instead. For the reference run (610 frames, 475 tiles, 8 workers, 2 GB budget) this yields ~3 batches of ~205 frames each — same quality, ~2.7× faster TILE_RECONSTRUCTION.
- `tile_boundary_diagnostics_enabled` added to `runtime_limits` (default: `false`). Boundary diagnostics are now opt-in; the previous default of always running them added ~5–10 % overhead per production run.
- `tile_grid.json` now includes `estimated_reconstruction_time_s` (calibrated estimate based on tile count, frame count, and worker count) and `coverage_filtered_tiles`.
- `runtime_limits.json` now includes `tile_analysis_to_stack_ratio`; a warning is logged when the ratio exceeds 10.
- `phase_end` event for TILE_RECONSTRUCTION now includes `duration_s`.
- web_backend_cpp code-quality fixes: consolidated three duplicate `utc_now_iso()` implementations into a shared header, fixed SIGKILL being sent on every polling cycle after SIGTERM (now waits ~3 s), fixed FD leak on `fork()` failure, fixed sequential stdout/stderr read deadlock in `run_subprocess()`, and reduced `prune_locked()` call frequency from every mutation to terminal-state transitions only.

### (2026-04-06)

**Calibration fix + Parameter Studio reorganization (`v0.1.E`):**

- Fixed the bias/dark calibration path: when bias and dark are both enabled, a raw dark is now bias-corrected internally before being applied to lights, preventing double subtraction of the bias pedestal.
- Added the new config field `calibration.dark_already_bias_corrected` across runner, schema, docs, defaults, example configs, and GUI2 so pre-bias-corrected master darks can be marked explicitly.
- Reorganized Parameter Studio: selecting a category such as `registration` or `calibration` now shows exactly one consolidated section; missing schema parameters are injected into that same block instead of being rendered in a separate section editor above it.

### (2026-04-05)

**Calibration guardrails and backend persistence for calibration paths:**

- Updated GUI2 calibration-path handling so disabling a calibration stage removes its paths from the active config immediately and re-enabling restores the previously used paths from backend UI state, without using browser storage.
- Added extra calibration guardrails, including warnings for obvious gain mismatches between light frames and calibration files.

### (2026-04-04)

**Auto-engine for Alt/Az field rotation + registration failure fix (`v0.1.D`):**

- Added `registration.auto_engine` (default: `true`): probes a small set of frames before registration starts and automatically overrides the engine to `triangle_star_matching` + `transform_model: affine` when a rotation-blind engine (`robust_phase_ecc`, `hybrid_phase_ecc`) is configured but strong field rotation is detected. Threshold: `auto_engine_rotation_threshold_deg` (default: `0.05°/frame`, covers Alt/Az at any exposure time while staying well below EQ residual rotation).
- Fixed a complete registration failure mode: `engine: robust_phase_ecc` with `allow_rotation: true` on Alt/Az datasets produced NCC ≈ 0 for all frames, causing 469/470 frames to fall back to identity transform (`model_nearest_copy`) with no actual alignment.
- Updated `tile_compile.yaml` default engine to `triangle_star_matching` and `reject_cc_min_abs` to `0.05`.
- Propagated new config fields to all schemas, example configs, and documentation.

### (2026-04-03)

**Tile-reconstruction stabilization after recent optimization rollout (`v0.1.C`):**

- Stabilized tile reconstruction after the recent performance optimization rollout, with follow-up fixes and analysis focused on visible tile-seam artifacts in the final reconstruction output.

### (2026-03-29)

**RGB/PCC output-path stabilization after the `v3.3.9` rollout (`v0.1.A`):**

- Reworked the visible RGB output stretch so it operates luminance-aware and keeps chroma stable instead of exaggerating small background channel offsets into large blue/gray edge bands.
- Added `pcc.background_neutralization_mode = always|auto|off` with a new auto guard that attenuates or suppresses background neutralization when the measured "background" behaves like diffuse field signal rather than neutral sky.
- Synchronized the new PCC control through schema, defaults, reference docs, and all example configurations so the runtime, documentation, and example surface now expose the same behavior.

### (2026-03-28)

**Implementation and rollout of the `v3.3.9` methodology (`v0.1.9`):**

- Moved the key `v3.3.9` methodology changes into the active runtime path: linear reconstruction core without the old pre-OLA tile normalization, cleaner BGE/PCC semantics, more robust support/seam handling, and updated guards/diagnostics.
- Updated the frontend and configuration surface to the current schema/methodology baseline so new `v3.3.9` parameters are exposed more consistently in Parameter Studio and related documentation.
- Refreshed the process-flow, reference, and comparison documents for `v3.3.9`, and additionally hardened Crow/C++ web-backend startup so failures now report a clear fatal error instead of producing a core dump.

### (2026-03-24)

**AppImage packaging fix + file browser navigation enhancement (`v0.1.7`):**

- Fixed Linux AppImage packaging in `packaging/gui2/start_gui2.sh` to export `TILE_COMPILE_INPUT_SEARCH_ROOTS` environment variable, resolving directory scanning failures in packaged releases where relative paths could not be resolved.
- Enhanced GUI2 file browser (`web_frontend/tooltips.js`) to always display parent directory (..) navigation even when the parent path is not yet granted, showing a lock icon (🔒) for restricted paths and triggering the permission grant dialog on click for seamless upward navigation.
- Updated backend file listing route (`web_backend_cpp/src/routes/system_routes.cpp`) to return `parent_allowed` flag alongside `parent` path, enabling frontend to distinguish between accessible and restricted parent directories.

**GUI2 batch/queue run-monitor refresh + docs update (`v0.1.6`):**

- Reworked the GUI2 Run Monitor for queue/batch runs: queue entries now appear as tabs, redundant duplicate batch/filter rows were removed, and top-level batch/structure summary visibility was corrected again for queued runs.
- Enabled batch-targeted post-run actions in the Run Monitor so `Generate Stats`, stats-folder opening, and report opening can operate on the currently selected finished batch tab instead of only the active root/current run.
- Changed unnamed queue-root naming from date-only to `YYYYMMDD_HHMM`, making batch-root directories less collision-prone and aligning the dashboard/wizard path hints with the actual behavior.
- Expanded the EN/DE step-by-step guides with explicit batch/queue usage notes, including the primary MONO multi-filter use case and Run Monitor tab behavior.

### (2026-03-23)

**OpenCL expansion for `PREWARP`, `TILE_RECONSTRUCTION`, and `STACKING` (`v0.1.5`):**

- Stabilized the OpenCL `PREWARP` path for multi-threaded execution by guarding OpenCV OpenCL/T-API access and forcing explicit host copies where needed.
- Extended `tile_compile_cpp/src/core/acceleration.cpp` with OpenCL equivalents for the previously CUDA-only `TILE_RECONSTRUCTION` and `STACKING` paths, including sigma-clipping and overlap-add accumulation/normalization.

### (2026-03-22)

**Real `STACKING` resume + synthetic OLA seam fix (`v0.1.4`):**

- Implemented a true artifact-based `STACKING` resume path in `tile_compile_cpp/apps/runner_resume.cpp`, so `resume --from-phase STACKING` now rebuilds the stacked outputs directly from existing `synthetic_*.fit` plus `canvas_mask.fits` and continues with later phases instead of triggering an in-place full rerun.
- Fixed one overlap-add accumulation failure mode in `tile_compile_cpp/src/core/acceleration.cpp`: zero/invalid tile pixels no longer add Hann weights to `weight_sum`. This removes that specific darkening path, but residual internal seams/lines may still have other causes.

### (2026-03-21)

**Registration provenance/depth diagnostics + resume status visibility (`v0.1.3`):**

- Extended `tile_compile_cpp/apps/runner_phase_registration.cpp` so each frame now carries explicit registration provenance (`direct_global`, `sequential_rescue`, `temporal_rescue`, modeled variants, etc.) plus `chain_depth`, and writes that information into `global_registration.json`.
- Tightened blind sequential chaining: weak `sequential_rescue` frames no longer act as effectively unlimited anchors; anchor reuse is now capped by chain depth unless correlation is strong enough.
- Added aggregate registration diagnostics such as source counts, maximum observed chain depth, and blocked blind-chain-anchor attempts to the registration artifact metadata.
- Fixed GUI2/backend resume status handling so the monitor subtitle and phase state update immediately after `resume`, including the case where the runner has started but the next `resume_start` event has not yet been written to the run log.

### (2026-03-20)

**Registration/field-rotation stabilization for long Alt/Az sessions (`v0.1.2`):**

- Fixed global registration validation in `tile_compile_cpp/` so NCC comparisons are computed only on the actual valid overlap mask of the warped frame instead of on the cropped full-frame canvas. This prevents correct larger-rotation warps from being rejected just because rotated corners fall outside the fixed proxy image.
- Applied the same overlap-masked NCC validation to temporal rescue chaining, so neighbor-to-reference rescue no longer fails for the same cropped-canvas reason.
- Reworked global registration outlier CC filtering for long rotating runs: the `low_cc` reject gate now uses the configured absolute minimum directly instead of a run-global median/MAD threshold that incorrectly rejected many geometrically plausible edge frames.
- Fixed field-rotation model prediction outside the span of real registrations: tail/head frames no longer use unstable local polynomial extrapolation and instead fall back to bounded bridge-style edge prediction, preventing the severe fan-out / wedge artifacts seen on the M66 Alt/Az regression run.

### (2026-03-19)

**GUI2 tool persistence/PCC UX, backend memory guards, and BGE autotune speed-up:**

- Hardened `web_backend_cpp/` against OOM-prone API/tool paths with capped subprocess/stdout capture, bounded scan/report payload retention, streamed event-file inspection, and retained-job limits plus environment-configurable defaults documented for GUI2.
- Added `packaging/gui2/.env.example` and documented the new backend runtime limit environment variables used by GUI2 launchers.
- Fixed GUI2 frontend/backend asset serving and route behavior so `/ui` and direct asset paths resolve reliably instead of producing 404s.
- Improved Astrometry/PCC tool UX: persistent in-progress download state across page switches, corrected download progress calculation, automatic PCC WCS prefill from matching files, and automatic PCC parameter import from a run `config.yaml` with visible traceability in the UI/log.
- Reworked PCC output handling in GUI2 so `Run PCC` writes to a temporary result, `Save Corrected` uses a styled in-app save dialog, copies the RGB result plus `_R/_G/_B` sidecar files from the temp output, and works consistently across Linux/macOS/Windows temp directories.
- Fixed standalone PCC fallback behavior when `canvas_mask` is missing by using a safe full-image fallback instead of aborting the tool run.
- Added BGE phase timing diagnostics to `bge.json` and optimized the real hotspot in `tile_compile_cpp/`: autotune prep now reuses prepared tile analysis across quantile candidates, reducing measured BGE wall time on the IC434 reference run from about `472s` to about `181s` without adding new full-frame memory pressure.

### (2026-03-18)

- Fixed Astrometry data directory input not being respected when user manually changes the path - now uses `shouldKeepAstapSelection` logic to preserve user input.
- Added server-side persistence for Astrometry and PCC tool parameters via UI state API - settings survive server restarts.
- Improved catalog download intelligence: Astrometry catalogs skip download if already installed, PCC Siril only downloads missing chunks.
- Enhanced archive extraction robustness for macOS `.pkg`, Linux `.deb`, and Windows `.exe` formats with better error messages and validation.
- Fixed macOS release bundle library issues by explicitly bundling GCC runtime libraries (`libgcc_s`, `libgfortran`, `libquadmath`, `libgomp`) and preserving `libstdc++` for Homebrew-compiled dependencies.

### (2026-03-17)

**Methodology `v3.3.8` + GUI2 run-name reset (`v0.0.F`):**

- Added new normative methodology documents `docs/v3/tile_basierte_qualitatsrekonstruktion_methodik_v_3.3.8_en.md` and `docs/v3/tile_basierte_qualitatsrekonstruktion_methodik_v_3.3.8_de.md`.
- Corrected the method specification so it matches the active runtime for operating-mode thresholds, shared-core channel semantics, neighborhood-aware local metric normalization, sigma-clipped tile reconstruction, and affine post-OLA photometric restoration.
- Fixed GUI2 so a changed input directory clears the shared `run_name` across dashboard, wizard, and input-scan.
- Added a short macOS 15 / Sequoia install note for Gatekeeper-blocked `start_gui2.command` launch.
- Changed ASTAP `d80` downloads from the invalid shared ZIP assumption to the real upstream platform packages: Linux `.deb`, macOS `.pkg`, Windows `.exe`.

### (2026-03-15)

**Assumptions runtime/config synchronization (`v0.0.E`):**

- `assumptions.frames_min` is now used by the active C++ runner mode gate instead of the old hardcoded minimum-frame threshold.
- `assumptions.reduced_mode_cluster_range` now affects reduced-mode clustering directly, so the exposed config field is no longer parser-only drift.
- Removed dead assumptions fields from the active config surface: `pipeline_profile`, `frames_optimal`, and `exposure_time_tolerance_percent`.
- Synchronized active C++ config code, generated schemas, example YAMLs, GUI2 Assumptions/Parameter Studio, and DE/EN docs to the remaining runtime-relevant assumptions fields.

### (2026-03-15)

**Boundary diagnostics deepening + GUI2 run-field synchronization:**

- Extended `TILE_RECONSTRUCTION` diagnostics so `tile_reconstruction.json` now exposes raw and normalized tile-boundary metrics separately, plus `tile_norm_bg_r/g/b` and `tile_norm_scale` for direct normalization analysis.
- Corrected tile-boundary analysis to exclude masked `COMMON_OVERLAP` / canvas-invalid zones instead of counting them as valid zero-valued samples.
- Updated the methodology/process/reference/practical docs to reflect the read-only raw/normalized boundary diagnostics and the common-canvas-mask requirement.
- Added `run_name` and `runs_dir` editing to Input&Scan and unified both fields across dashboard, wizard, and input-scan via the shared GUI2 stored state.

### (2026-03-13)

**GUI2 config/studio sync + tile-boundary diagnostics update:**

- Removed the ineffective `stacking.tile_seam_harmonization.*` experiment from the active C++ config surface and replaced it with read-only tile-boundary diagnostics in `TILE_RECONSTRUCTION`.
- Synchronized config code, generated schemas, example configs, and DE/EN reference docs with the active C++ config surface.
- Reworked Parameter Studio so parameter inventory, defaults, ranges, tooltips, and filtering are driven from the current schema/default config instead of stale manual lists.
- Extended GUI2 live-log and run-monitor behavior, including richer phase details, resume config editing/template flows, stored config revisions, and corrected phase status after successful resume.

### (2026-03-12)

**Server-side GUI2 UI-state persistence:**

- Added persistent backend storage plus API access for the GUI2 UI draft state so frontend UX state no longer depends primarily on local browser storage.
- Migrated the major UX-relevant frontend parameters to the shared server-backed UI state, including run naming, preset synchronization, config drafts, validation state, dirty state, queues, and tool path/input settings.
- Restored and synchronized additional tool result state across reloads where useful, while keeping purely ephemeral runtime display state non-persistent.

### (2026-03-11)

**Crow/C++ runtime, release packaging, and PCC update:**

- Finalized the productive GUI2 path around the Crow/C++ backend, including integrated C++ report generation and aligned frontend/backend report handling.
- Updated release packaging, local build/start scripts, and GitHub workflows for Linux, macOS, and Windows, including the documented GUI2 bundle OS baselines.
- Added Linux AppImage creation to the GitHub Actions release workflow so releases now include a portable Linux artifact alongside the ZIP bundle.
- Added date-aware run-directory naming and aligned route/websocket handling plus backend tests for the new naming behavior.
- Reworked PCC background-noise handling and connected UI/report updates so current PCC diagnostics are exposed more consistently in the GUI.

### (2026-03-09)

**GUI2 release + i18n refresh:**

- Promoted the web-based GUI2 stack (`web_frontend/` + `web_backend_cpp/`) to the recommended UI path and updated the top-level docs accordingly.
- Added the dedicated GUI2 release workflow and launcher packaging for Linux, macOS, and Windows under `.github/workflows/release-tile-compile-gui2.yml` and `packaging/gui2/`.
- Expanded frontend localization coverage and parameter-studio translations, with matching backend config contract updates and tests.
- Moved the earlier Qt6 GUI/build-script path into `legacy/` to separate the maintained GUI2 route from the legacy desktop implementation.

### (2026-03-10)

**Python elimination in the productive GUI2 path:**

- Switched GUI2 runtime, packaging, Docker, and CI to the Crow/C++ backend.
- Removed the productive Python dependency for stats/report generation; this now runs via the integrated C++ backend path and CLI support.
- Updated the repository structure and GUI2 documentation to reflect `web_backend_cpp/` as the maintained backend implementation.

### (2026-03-05, later update)

**Strict/Practical runtime unification + verification:**

- Unified the image-processing runtime core path for `assumptions.pipeline_profile: strict|practical`.
- Removed strict-only execution branches in the hot path:
  - no strict-only pre-registration order path,
  - no strict-only reduced/full gate override (`max(200, threshold)`),
  - no strict-only tile re-normalization branch,
  - no strict-only channel re-weighting branch in OSC tile stacking.
- Registration no longer force-overrides `registration.enable_star_pair_fallback=false` in strict mode.
- Updated config reference docs (EN/DE) so profile text matches current runtime behavior.
- Added A/B evidence run pair (`max_frames=80`) confirming same core flow with only minor numeric fit variance.

### (2026-03-05)

**Performance and throughput optimization (large datasets, 1000+ frames):**

- Added adaptive worker selection per phase with I/O-aware caps based on sampled frame size and task count.
- `DiskCacheFrameStore` now uses persistent memory-mapped frame views with rewrite invalidation, reducing repeated open/mmap/unmap overhead for tile access.
- Removed the global PREWARP store mutex so frame-cache writes can proceed concurrently.
- `GLOBAL_METRICS` now runs in a parallel worker pool with thread-safe progress and error aggregation.
- `TILE_RECONSTRUCTION` overlap-add switched from a single global lock to row-stripe locking to reduce contention.
- In OSC tile reconstruction, each valid frame tile is debayered once and cached as R/G/B planes for reuse across channel stacks.
- `LOCAL_METRICS` now skips globally invalid tiles before extraction and limits heavy full-matrix artifact writes for large production runs.

### (2026-03-03)

**Methodology alignment (v3.3.6 strict profile):**

- Added `assumptions.pipeline_profile: practical|strict` to switch between compatibility mode and strict normative behavior.
- In `strict` profile, REGISTRATION/PREWARP is executed before CHANNEL_SPLIT/NORMALIZATION/GLOBAL_METRICS.
- In `strict` profile, reduced/full gating enforces full mode only from `N >= 200`.
- In `strict` profile, phase-7 tile normalization before OLA is always enabled.
- PCC `auto_fwhm` now falls back deterministically to `FWHM=0` when seeing is unavailable.
- Added `registration.enable_star_pair_fallback` (default `true`); strict profile disables it to match the normative cascade order.
- Updated config schema/sample config and v3 reference docs (DE/EN) for these settings.

**BGE/PCC configuration and docs alignment:**

- Restored user-facing BGE fit parameters `bge.fit.robust_loss` and `bge.fit.huber_delta`.
- Added user-facing BGE apply guards `bge.min_valid_sample_fraction_for_apply` and `bge.min_valid_samples_for_apply`.
- Re-enabled parse/serialize/schema support for these keys in the runtime config surface.
- Runner mapping now forwards the configured values (no internal forced override).
- BGE config artifacts in both pipeline and resume paths include `robust_loss` and `huber_delta` again.
- Updated BGE/PCC docs and practical examples (DE/EN) to match current behavior and active parameter set.

### (2026-02-26)

**BGE Phase Visibility / Comparison Outputs:**

- BGE is now emitted as a dedicated pipeline enum phase (`BGE=15`) between `ASTROMETRY` and `PCC`.
- GUI phase progress now shows BGE explicitly, including BGE substep progress updates.
- Added explicit pre-PCC output `outputs/stacked_rgb_bge.fits` for direct BGE-only vs BGE+PCC comparison.
- Configuration docs/examples updated for v3.3.6 option set:
  - `bge.autotune.*` (`enabled`, `strategy`, `max_evals`, `holdout_fraction`, `alpha_flatness`, `beta_roughness`)
  - `pcc.background_model`
  - `pcc.max_condition_number`, `pcc.max_residual_rms`
  - `pcc.radii_mode`
  - `pcc.aperture_fwhm_mult`, `pcc.annulus_inner_fwhm_mult`, `pcc.annulus_outer_fwhm_mult`, `pcc.min_aperture_px`

### (2026-02-25)

**Registration / Canvas / Color-Correctness Fixes:**

- **Bayer parity-safe offsets in registration/prewarp path**: Canvas offsets are now handled consistently to preserve CFA parity across expanded/cropped canvases.
- **Output scaling origin fixes**: Scaling calls now use the correct tile/debayer offsets where required, preventing R/G parity mismatches after crop/canvas transforms.
- **Common-overlap and canvas handling clarified** in process-flow docs and aligned with the current phase model.

**PCC (Photometric Color Calibration) Improvements:**

- **Robust log-chromaticity fit** implemented for PCC matrix estimation (instead of the older proportion-only approach).
- **Guardrails on channel scales** added to avoid extreme global color casts.
- **Aperture annulus contamination filter (IQR gate)** added to reject unstable star measurements in nebulous/gradient-heavy fields.

**Documentation Refresh:**

- `docs/process_flow/*` updated to the current production pipeline state, including `PREWARP`, `COMMON_OVERLAP`, canvas/offset propagation, and current enum phase ordering.

**BGE (Background Gradient Extraction):**

- Added optional pre-PCC BGE stage that directly subtracts modeled background from RGB channels.
- `bge.method` is the active selector: `none` (default), `classic`, or `autobge`; legacy `bge.enabled` remains compatibility-only when `method` is absent.
- Added foreground-aware BGE fit method `modeled_mask_mesh` for difficult fields with large diffuse objects (e.g. M31/M42) to reduce color-cloud artifacts before PCC.
- Added `artifacts/bge.json` with per-channel diagnostics (tile samples, grid cells, residual statistics).
- Extended report generation to include a dedicated BGE section with summary plots and residual analysis.

### (2026-02-19)

**Calibration Fixes:**

- **GUI dark calibration propagation fixed**: If `use dark` is enabled and either **Darks dir** or **Dark master** is set, these values are now merged into the effective runtime config and applied by the runner. This fixes cases where dark calibration appeared enabled in the GUI but was not present in the run config (`use_dark: false`, empty dark paths).

### (2026-02-17)

**New Registration Features for Alt/Az Mounts Near Pole:**

- **Temporal-Smoothing Registration**: For field rotation, automatically uses neighbor frames (i-1, i+1) for registration when direct registration to reference fails. Chained warps: `i→(i-1)→ref` or `i→(i+1)→ref`. Useful for continuous field rotation (Alt/Az near pole) and clouds/nebula.

- **Adaptive Star Detection**: When too few stars are detected (< topk/2), automatically performs a second pass with lower threshold (2.5σ instead of 3.5σ). This improves star detection in clouds, nebula, or weak frames.

- **New Registration Engine**: `robust_phase_ecc` with LoG gradient preprocessing, optimized for frames with strong nebulae/clouds.

**Field Rotation Support:**

- **Canvas Expansion for Alt/Az Mounts**: Output canvas is now automatically expanded to contain all rotated frames. Previously, stars at the edges were cropped when using Alt/Az mounts near the pole. The bounding box of all warped frames is computed and the canvas is resized accordingly. Log output shows expansion: `"Field rotation detected: expanding canvas from WxH to W'xH'"`.

**Documentation:**

- **New**: [Practical Configuration Examples & Best Practices](../configuration_examples_practical_en.md) - Comprehensive guide with use cases for different focal lengths, seeing conditions, mount types, and camera setups (DWARF, Seestar, DSLR, Mono CCD). Includes parameter recommendations based on methodology v3.3.4.

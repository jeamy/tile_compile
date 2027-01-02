# CLI Reference

Short overview; every command and option in detail: [CLI Reference (full)](../reference/cli.md).

## tile_compile_runner

Pipeline execution:

```bash
tile_compile_runner reconstruct \
  --config <path> \
  --input-dir <path> \
  --runs-dir <path>
```

Resume:

```bash
tile_compile_runner resume-reconstruction \
  --run-dir <path> \
  --from-phase <PHASE>
```

Raw preprocessing (separate pipeline):

```bash
tile_compile_runner preprocess --config <preprocess.json> --runs-dir <path>
# --check runs nothing: it reports missing paths and unused calibration sources
```

Options of `reconstruct`:
- `--max-frames <n>` — limit frames (0 = no limit)
- `--dry-run` — validate without full processing
- `--run-id <id>` — custom run ID
- `--project-root <path>` — project root directory
- `--stdin` — read the config from stdin (with `--config -`)

`--version [--json]` prints the build information.

The runner emits these phases in order: `SCAN_INPUT`, `CHANNEL_SPLIT`,
`NORMALIZATION`, `REGISTRATION`, `NORMALIZED_CACHE`, `SAMPLING_GEOMETRY`,
`COMMON_OVERLAP`, `SOURCE_QUALITY_MAPS`, `GLOBAL_QUALITY`, `FORWARD_DRIZZLE`,
`MULTIBAND`, `STACKING` (a pass-through), `ASTROMETRY`, `BGE`, `PCC`,
`HYPERMETRIC_STRETCH`. Resume entry points are `NORMALIZATION`, `REGISTRATION`,
`NORMALIZED_CACHE`, `SAMPLING_GEOMETRY`,
`SOURCE_QUALITY_MAPS`, `GLOBAL_QUALITY`, `FORWARD_DRIZZLE`, `ASTROMETRY`, `BGE`, `PCC` and `HYPERMETRIC_STRETCH`
(`HMS` is an alias); details in the [full reference](../reference/cli.md#resume-mode).

GPU selection is configured in YAML, not with a runner flag:

```yaml
runtime_limits:
  acceleration_backend: auto
```

Inspect `artifacts/acceleration_context.json` or the live log fields
`cpu_workers`, `gpu`, and `backend` to confirm the effective backend.

## tile_compile_cli

Config:
- `get-schema` — print JSON schema
- `dump-default-config` — default config as JSON
- `load-config <path>` — load YAML
- `save-config <path> [--stdin]` — save YAML
- `validate-config (--path P | --yaml Y | --stdin) [--project-root R] [--strict-exit-codes]` — validate
- `migrate-config <in> <out>` — rewrite a legacy config (removes keys such as `method:`)

Run inspection:
- `list-runs <dir>`
- `get-run-status <dir>`
- `get-run-logs <dir> [--tail N]`
- `list-artifacts <dir>`

Input:
- `scan <dir> [--frames-min N] [--with-checksums]`
- `scan-metrics <dir>`

FITS:
- `fits-stats <path>`

PCC:
- `pcc-run <in.fits> <out.fits> --wcs <wcs.fits> [--source siril|vizier_gaia|vizier_apass] [...]`
  (without `--source`: Siril catalogue, then Gaia, then APASS)
- `pcc-apply <in.fits> <out.fits> [--r X] [--g Y] [--b Z]`

GUI state:
- `load-gui-state [--path <file>]`
- `save-gui-state [--path <file>] [--stdin | <JSON>]`

`--version [--json]` prints the build information.

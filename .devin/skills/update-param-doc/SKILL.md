---
name: update-param-doc
description: Keep schema, configuration docs, examples, GUI texts and the published docs site (jeamy.github.io/tile_compile) in step whenever a config parameter is added, changed, renamed, removed, or its default changes; also when a CLI command/option, a phase or a runner subcommand changes.
---

When a parameter is added, modified (meaning, range, default) or deleted/obsolete, update all of the
following in the same change, so everything has the same state:

1. **Code side of the parameter**
   - `tile_compile_cpp/include/tile_compile/config/configuration.hpp` (struct + default),
     `tile_compile_cpp/src/io/config.cpp` (parse, validate, `to_yaml`).
   - Removed keys: the migration in `legacy_config_migration.cpp` (so `tile_compile_cli migrate-config`
     strips them) and a note in configuration reference §1 ("Removed legacy keys").

2. **Schema**
   - `tile_compile_cpp/tile_compile.schema.yaml` and `tile_compile_cpp/tile_compile.schema.json`
     (description, type, range, default = the C++ default).

3. **Configuration documentation** (EN and DE together)
   - `docs/configuration_reference_en.md` and `docs/configuration_reference.md` (section of the key,
     its default, the table of contents if a section is new; appendix entries).
   - `docs/configuration_examples_practical_en.md` and `docs/configuration_examples_practical_de.md`.
   - `docs/getting_started/configuration.md` / `configuration_de.md` if examples or sections change.
   - GUI guide parameter categories: `docs/gui3_user_guide_en.md` / `docs/gui3_user_guide_de.md`.
   - GUI texts of the parameter: `web_frontend_v3/i18n/en.json` and `web_frontend_v3/i18n/de.json`
     (`param.<key>.label` / description).
     These files also feed the web interface (`/ui/`) and the Pi Roam plugin: both read labels and help from
     `/ui/i18n/<language>.json`, and types, ranges and defaults from the backend's schema. A new or
     changed parameter therefore needs no build of the web interface. Keep these files even if v3 is retired.
   - The web interface and the plugin (source: repository `pi-roam-tile-compile`, MIT; never copy text or code
     from here into it) need a change there only when a parameter is renamed or removed that they
     name themselves (`git grep '<key>'` in that repository: main parameters, situations, checks,
     previews, calibration, programs), or when it needs a view of its own. Then
     `npm run build:web` there and its `dist/web/` into `web_frontend_v4/` here.

4. **Examples**
   - `tile_compile_cpp/tile_compile.yaml` and every `tile_compile_cpp/examples/*.yaml` that sets or
     should set the key; `tile_compile_cpp/examples/README.md`.
   - Check that every example still loads: `tile_compile_cli validate-config --path <file>`.

5. **CLI, phases, subcommands** (when those change)
   - A new, renamed or removed phase also needs its German and English name in
     `pi-roam-tile-compile` (`git grep HYPERMETRIC_STRETCH` shows the places), then a build of v4.
   - `docs/reference/cli.md` (full) and `docs/getting_started/cli_reference.md` (short),
     `docs/getting_started/quickstart*.md`, `installation*.md`, `docs/guides/workflow*.md`.

6. **Changelog**
   - An entry under `### (unreleased)` in `docs/changelog/detailed_changelog.md`.

7. **Publish the docs site** (https://jeamy.github.io/tile_compile/, mkdocs, `gh-pages` branch)
   - Build check: `mkdocs build -d <scratch dir>`; no new warnings for the edited pages.
   - Commit (stage explicit paths only; other sessions keep files in `docs/`), push master.
   - Deploy from a clean worktree of the pushed commit, so untracked files in `docs/` are never
     published:
     ```bash
     W=$(mktemp -d)/docwt
     git worktree add --detach "$W" <commit>
     (cd "$W" && mkdocs gh-deploy --remote-name origin --remote-branch gh-pages \
        --message "Deployed <commit> with MkDocs version: $(mkdocs --version | awk '{print $3}')")
     git worktree remove --force "$W"
     ```
   - Verify the changed page on jeamy.github.io once GitHub Pages has built (curl for the new text).

8. **Website** (https://tile-compile.eibrain.org, `website/www`): only if the change alters something
   the site states (a phase, a default it quotes, a command). Publish with `website/deploy/publish.sh`.

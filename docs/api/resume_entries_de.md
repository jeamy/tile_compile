# Vertrag: Einstiege eines Laufs

Erkennbar an `resume_entries` in `api_features` (`GET /api/app/constants`). `resume_from` in derselben Antwort nennt alle
Phasen, die ein Einstieg sein können, in der Reihenfolge der Pipeline.

`GET /api/runs/<id>/resume-entries?run_dir=<Ordner>` sagt für einen Lauf, ab welcher er wirklich fortgesetzt werden kann.
Die Route liest nur. `run_dir` ist freiwillig wie bei den anderen Routen eines Laufs.

```json
{"run_id": "m31", "run_dir": "/data/runs/m31",
 "entries": [{"phase": "SAMPLING_GEOMETRY", "feasible": true, "reason": "", "missing": ""},
             {"phase": "FORWARD_DRIZZLE", "feasible": false, "reason": "geometry_missing",
              "missing": "artifacts/forward_drizzle_checkpoint.json"}]}
```

- `reason`: was aus den Phasen davor fehlt. `run_scope_unsupported`, `scan_missing`, `calibrated_frames_missing`,
  `lights_missing` (`missing` ist dann der ganze Pfad), `unscaled_frames_missing`, `registration_missing`, `normalization_missing`,
  `normalized_source_cache_missing`, `geometry_missing`, `quality_maps_missing`, `quality_plan_missing`,
  `stacked_image_missing`, `pcc_image_missing`.
- `missing`: die erste Datei, die fehlt oder nicht die festgehaltene Größe hat, unterhalb des Laufordners.
- Geprüft werden Vorhandensein und Größe, keine Inhalte; die prüft der Runner beim Öffnen. Nicht eingerechnet sind eine
  geänderte Config und eine nicht beendete Fortsetzung der Nachbearbeitung: Das sagt `POST /api/runs/<id>/resume` mit
  `dry_run`. Dort steht derselbe Grund in `error.details.reason`, mit `missing` und `feasible_phases`.

Die Tabelle steht an einer Stelle, `tile_compile_cpp/include/tile_compile/core/resume_entries.hpp`; Runner und Backend
benutzen sie beide.

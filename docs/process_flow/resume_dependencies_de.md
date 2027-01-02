# Resume-Abhängigkeiten

Dieses Dokument beschreibt den implementierten Resume-Vertrag des aktuellen
Single-Method-Runners (`tile_compile_runner resume-reconstruction`).
Legacy-Run-Layouts und Legacy-Cache-Pfade liegen außerhalb dieses
Vertrags.

## Grundregel

Ein Resume ist nur sicher, wenn jeder Input der Zielphase als valides
Artefakt oder Cache vorliegt. `config.yaml` im Run-Verzeichnis ist immer
erforderlich, und `artifacts/run_provenance.json` muss zum Run passen.

Der Runner validiert **fail-closed**: fehlende Artefakte,
Hash-Mismatches oder nicht unterstützte Phasen brechen mit einem Fehler
ab — es gibt keinen stillen Teil-Fallback.

## Unterstützte Einstiegspunkte

`resume-reconstruction --from-phase` akzeptiert zwei Gruppen von Phasen
(Groß-/Kleinschreibung egal; `HMS` ist ein Alias für
`HYPERMETRIC_STRETCH`):

### Rekonstruktions-Resume

| Angeforderte Phase | Mechanismus | Mindest-Abhängigkeiten | Was läuft |
|---|---|---|---|
| `NORMALIZATION` | Direktes Resume | `SCAN_INPUT` im Protokoll beendet; `outputs/calibrated/` vollständig oder, ohne Kalibrierung, die Lights an ihrem Platz in ihrer Größe | Löscht zuerst alles, was ab hier entsteht; dann NORMALIZATION und alles Folgende. CHANNEL_SPLIT hat keinen eigenen Einstieg |
| `REGISTRATION` | Direktes Resume | alles obige plus `normalization.json`, `global_metrics.json` und die normalisierten Frames vor dem Sternabgleich: `cache/normalized_frames/unscaled.json` mit allen Frames | REGISTRATION und alles Folgende |
| `NORMALIZED_CACHE` | Direktes Resume | alles obige plus `registration_sampling.json` und `global_registration.json` | NORMALIZED_CACHE und alles Folgende |
| `SAMPLING_GEOMETRY` | Direktes Resume, auch eines in dieser Phase, in `COMMON_OVERLAP` oder später abgebrochenen Laufs | Config-Abschnitte wie bei `GLOBAL_QUALITY`, `registration_sampling.json`, `global_registration.json`, `normalization.json` und ein abgeschlossener `cache/normalized_frames/` (sein Manifest wird zuletzt geschrieben) mit allen Frames in voller Größe | Löscht zuerst Checkpoint, Geometrie-Dateien, `forward_drizzle_geometry/` und `cache/source_quality_maps/`, fertig oder halbfertig; dann SAMPLING_GEOMETRY, COMMON_OVERLAP, SOURCE_QUALITY_MAPS und alles Folgende |
| `SOURCE_QUALITY_MAPS` | Direktes Resume | alles obige plus der Checkpoint vom Ende von `COMMON_OVERLAP` mit seinen Geometrie-Dateien | Löscht zuerst `cache/source_quality_maps/`; dann SOURCE_QUALITY_MAPS, GLOBAL_QUALITY und alles Folgende |
| `GLOBAL_QUALITY` | Direktes Resume | `config.yaml` byte-identisch zur Run-Start-Config (sha256 in `run_provenance.json`), `registration_sampling.json`, `sampling_geometry.json`, `forward_common_overlap.json`, Geometrie-Dateien + `forward_drizzle_geometry/`-Cache (bei lokalen Warps), `cache/source_quality_maps/`, `source_quality_plan.json`, `cache/normalized_frames/` | GLOBAL_QUALITY, FORWARD_DRIZZLE, MULTIBAND, STACKING-Marker, alle aktivierten Downstream-Phasen |
| `FORWARD_DRIZZLE` | Direktes Resume | alles obige plus `forward_drizzle_checkpoint.json` (Geometrie-Hash + protokollierte Artefaktgrößen müssen stimmen) und konsistenter `forward_drizzle_v2/`-Store | FORWARD_DRIZZLE (ab Checkpoint), MULTIBAND, alle aktivierten Downstream-Phasen |

NORMALIZED_CACHE ändert die Frames an Ort und Stelle. `unscaled.json` entsteht am Ende von NORMALIZATION und verschwindet
vor der ersten Änderung; danach, und bei Läufen von vor dieser Datei, ist NORMALIZATION der nächste frühere Einstieg. Mit
`normalization.photometric_scale` ohne Sternabgleich bleibt sie.

Eine geänderte Config darf von der abweichen, mit der die wiederverwendeten Dateien entstanden sind, nur in Abschnitten,
die ab dem Einstieg neu gerechnet werden: `reconstruction` bis `SAMPLING_GEOMETRY`, `registration` und `dithering` bis
`REGISTRATION`, `normalization` und `stacking` bei `NORMALIZATION`. Womit sie entstanden sind, hält
`artifacts/reconstruction_state.json` fest, sobald ein Resume mit einer anderen als der Run-Start-Config rechnet.
Spätere Einstiege lassen `data`, `calibration`, `registration` und andere Abschnitte davor passieren, ohne Wirkung.

Ein Lauf, der abgebrochen und ab einer dieser Phasen fortgesetzt wird, ergibt mit derselben Config dieselben Bilder wie
einer ohne Abbruch. Was welcher Einstieg braucht, steht an einer Stelle im Code,
`tile_compile_cpp/include/tile_compile/core/resume_entries.hpp`; Runner und Backend lesen sie beide, und
`GET /api/runs/<id>/resume-entries` nennt sie für einen Lauf (`docs/api/resume_entries_de.md`).

### Downstream-Resume

Diese Einstiegspunkte nutzen ausschließlich die persistierten
Rekonstruktions-Outputs und lassen die M1–M3-Vorläufer (Sampling-Geometrie,
Forward Drizzle) unangetastet:

| Angeforderte Phase | Mindest-Abhängigkeiten | Änderbare Config-Sektionen | Was läuft |
|---|---|---|---|
| `ASTROMETRY` | `outputs/stacked_rgb.fits` oder `stacked_rgb_solve.fits` | `astrometry`, `bge`, `pcc`, `chroma_denoise`, `luma_denoise`, `hypermetric_stretch`, `annotation`, `runtime_limits` | ASTROMETRY, BGE, PCC, HYPERMETRIC_STRETCH (soweit aktiviert) |
| `BGE` | wie oben | `bge`, `pcc`, `chroma_denoise`, `luma_denoise`, `hypermetric_stretch`, `annotation`, `runtime_limits` | BGE, PCC, HYPERMETRIC_STRETCH |
| `PCC` | wie oben; bei `bge.method != "none"` zusätzlich konsistentes `stacked_rgb_bge_linear.fits` | `pcc`, `chroma_denoise`, `hypermetric_stretch`, `annotation`, `runtime_limits` | PCC, HYPERMETRIC_STRETCH |
| `HYPERMETRIC_STRETCH` | wie oben plus `outputs/stacked_rgb_pcc.fits` (lineares HMS-Input) | `hypermetric_stretch`, `annotation`, `runtime_limits` | HYPERMETRIC_STRETCH |

Für Downstream-Resume wird die Config **abschnittsweise** mit der Config
verglichen, mit der die wiederverwendeten Dateien erzeugt wurden: die des
letzten erfolgreichen Laufs oder Resumes. Nach einem BGE-Resume mit
geänderter `bge`-Sektion gilt also diese als Bezug für spätere PCC- und
HMS-Resumes, nicht mehr die Run-Start-Config. Nur die in der Tabelle
erlaubten Sektionen dürfen abweichen. Jede andere Änderung wird mit `FORWARD_STAGE_CONFIG_SCOPE_MISMATCH` abgelehnt — so
kann z.B. der HMS-Editor `hypermetric_stretch.*` ändern, ohne die
persistierten PCC-/Rekonstruktions-Artefakte zu invalidieren.

Den Bezug hält jeder Resume in `artifacts/downstream_state.json` fest:
`config_yaml` (Config-Text vom Beginn des Resumes) und
`latest_resume_phase`, die späteste Phase, ab der nur zusammenpassende
Dateien wiederverwendet werden. Sie wird vor dem ersten Schreiben auf die
Einstiegsphase gesenkt und erst nach Erfolg wieder angehoben. Bricht ein
BGE-Resume ab, ist deshalb erst wieder ab `BGE` (oder früher) ein Resume
möglich; hat PCC kein neues `stacked_rgb_pcc.fits` geschrieben (aus,
übersprungen, fehlgeschlagen), bleibt es bei `PCC`. Ein späterer Einstieg
wird mit `FORWARD_STAGE_DOWNSTREAM_STATE_INCOMPLETE` abgelehnt, die Meldung
nennt die mögliche Phase. Ist die Datei unlesbar, geht nur `ASTROMETRY`.
Für Läufe ohne diese Datei leitet der Runner den Stand aus
`logs/run_events.jsonl` und den Revisionen in `artifacts/config_revisions/`
ab, sonst gilt die Run-Start-Config. `stacking.static_defect_map` und
`stacking.per_frame_cosmetic_correction` sowie
`calibration.sensor_pattern` und `calibration.dark_scale` werden immer mit
dem Run-Start verglichen.

`MULTIBAND` ist kein Resume-Einstiegspunkt; es läuft immer zusammen mit
FORWARD_DRIZZLE erneut. Jeder andere Phasenname wird mit
`FORWARD_STAGE_UNSUPPORTED_RESUME_PHASE` abgelehnt.

## Cache-Abhängigkeiten

| Cache | Erzeugt von | Benötigt für Resume |
|---|---|---|
| `cache/normalized_frames` | NORMALIZATION (+ NORMALIZED_CACHE-Seal) | Rekonstruktions-Einstiegspunkte (Quell-LRU speist den Gather) |
| `cache/source_quality_maps` | SOURCE_QUALITY_MAPS | Rekonstruktions-Einstiegspunkte (Sample-Gewichte) |
| `artifacts/forward_drizzle_geometry` | SAMPLING_GEOMETRY | Rekonstruktions-Einstiegspunkte, wenn lokale Warp-Modelle existieren; bei rein-affinen Läufen komplett übersprungen |

`reconstruction.delete_source_cache_after_run: true` löscht
`cache/source_quality_maps` und `cache/normalized_frames` am Run-Ende —
ein **Rekonstruktions-Resume** ist dann unmöglich; Downstream-Resume aus
den persistierten Outputs funktioniert weiterhin.
Der v2-Bandspeicher wird immer behalten (Resume-Vorgaenger).

## Beim Resume beachtete Environment-Overrides

- `TC_FORWARD_DRIZZLE_MEMORY_BUDGET_MB` — überschreibt
  `reconstruction.drizzle.memory_budget_mb`, ohne den Checkpoint zu
  invalidieren (der committed Store ist budget-invariant und auf dem
  CPU-Pfad bit-exakt).

## Unsichere Annahmen

- Eine nicht unterstützte Phase anzufordern degradiert **nicht** zu einem
  Vollrerun; sie schlägt fehl.
- Ein Phase-Event ersetzt kein benötigtes Artefakt — der Checkpoint
  verifiziert Artefakt-Bytegrößen und den Coverage-Geometrie-Hash.
- `STACKING` und `MULTIBAND` sind keine Resume-Einstiegspunkte.
  `ASTROMETRY`, `BGE`, `PCC`, `HYPERMETRIC_STRETCH` sind Downstream-
  Einstiegspunkte: sie benötigen die persistierten Rekonstruktions-Outputs
  und erlauben nur Änderungen in den Downstream-Config-Sektionen.
- Eine `config.yaml`, die außerhalb des erlaubten Scopes von der
  Run-Start-Config abweicht (bzw. deren sha256 bei Rekonstruktions-Resume
  nicht mehr zu `run_provenance.json` passt), bricht das Resume ab.

## Quellen

- `tile_compile_cpp/apps/runner_forward_drizzle.cpp`
  (`run_forward_drizzle_stages`, Resume-Validierung)
- `tile_compile_cpp/apps/runner_pipeline.cpp`
- `web_backend_cpp/include/services/run_inspector.hpp`
  (`RESUME_FROM_PHASES`)

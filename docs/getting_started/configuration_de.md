# Konfiguration

Die Pipeline wird über `tile_compile.yaml` konfiguriert.

## Wichtige Abschnitte

- `data` — Eingabehandling, Frame-Limits
- `normalization` — Hintergrund-/Skalierungsschätzung
- `registration` — Ausrichtungs-Engine, Anker-Strategie, Prewarp-Verfeinerungen
- `dithering` — Dithering-Diagnose-Gate
- `global_metrics` — globale Frame-Gewichtung
- `reconstruction` — der Rekonstruktionskern: `drizzle.*` (Kernel, Pixfrac,
  Chunking, Speicherbudget), `clipping.*`, `coverage_gate.*`, `multiband.*`,
  `quality.pyramid.*`, `diagnostics.*`
- `astrometry` — Plate Solving
- `bge` — Hintergrund-Gradienten-Extraktion
- `pcc` — Photometric Color Calibration; `saturation_rule` (`percentile` oder `white_level` mit `saturation_white_fraction`) legt fest, welche Sterne als gesättigt gelten
- `hypermetric_stretch` — finale nichtlineare Streckung
- `stacking` — Per-Frame-Kosmetik-Korrektur
- `runtime_limits` — Speicher, Zeit, Worker-Limits, Acceleration-Backend

Es gibt keinen `method`-Abschnitt — CFA Forward Drizzle + Multiband ist die
einzige Methode. Ein Top-Level-`method:`-Key wird fail-closed abgelehnt;
Legacy-Blöcke (`aqmh`, `pipeline`, `tile`, `local_metrics`, `synthetic`, …)
werden mit Migrations-Warnung gestrippt. `tile_compile_cli migrate-config
<in> <out>` schreibt eine bereinigte Datei.

## GPU-Backend

```yaml
runtime_limits:
  acceleration_backend: auto  # auto | cuda | metal | opencv_cuda | opencv_opencl | cpu
  parallel_workers: 8
  memory_budget: 2048
```

`auto` bevorzugt CUDA, dann OpenCL, dann CPU. `metal` (Apple Silicon, FORWARD_DRIZZLE in float32, Ergebnisse innerhalb einer Toleranz zur CPU) wählt es nie: ausdrücklich setzen. FORWARD_DRIZZLE hat
CUDA-Beschleunigung für die Geometrie-/Gather-Hotpaths; der CPU-Pfad ist
die Bit-Exaktheits-Referenz und bleibt immer als Fallback verfügbar.
REGISTRATION bleibt CPU-only. Die effektive Wahl wird in
`artifacts/acceleration_context.json` geschrieben und in Live-Fortschritts-
Logs angezeigt.

## Schema

Validieren mit:

```bash
./tile_compile_cli validate-config --path tile_compile.yaml
```

Schema abrufen:

```bash
./tile_compile_cli get-schema
```

## Beispiele

Siehe `tile_compile_cpp/examples/` für szenariospezifische Konfigurationen:

- `m42_dwarf2_full_frame.example.yaml` / `m31_…` / `ic434_…` — DWARF II, volles Bild (Alt/Az, Feldrotation)
- `m42_dwarf2_full_frame_luma.example.yaml` / `m31_…_luma` — mit Luma-Entrauschung
- `mono.example.yaml` — Mono-Workflow
- `reconstruction_tuning.example.yaml` — reconstruction.*-Tuning-Referenz
- `forward_drizzle_streaming.example.yaml` — Streaming-Diagnose

Das [Beispiel-README](https://github.com/jeamy/tile_compile/blob/master/tile_compile_cpp/examples/README.md) beschreibt jede Datei.

## Parameter im Browser

Der Schritt **Parameter** der Oberfläche bietet:

- Presets und eigene Vorlagen
- Situationen (Alt/Az, Rotation, helle Sterne, wenige Frames, Gradient und mehr) mit vorgeschlagenen Werten
- Prüfung durch das Backend vor dem Speichern

Mehr dazu: [Benutzerhandbuch](../ui_user_guide_de.md#schritt-3-parameter-und-situationen).

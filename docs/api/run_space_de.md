# Vertrag: Freier Platz vor dem Start

Erkennbar an `run_space` in `api_features` (`GET /api/app/constants`).

Ein Lauf prüft am Ende von `SCAN_INPUT`, ob am Ort der Läufe mindestens das Vierfache seiner Frames frei ist, und endet
sonst dort mit `insufficient_disk_space`. `POST /api/runs/space` nennt dieselben Zahlen vorher. Die Route liest nur. Die
Regel steht an einer Stelle, `tile_compile_cpp/include/tile_compile/core/run_space.hpp`; Runner und Backend benutzen sie
beide.

Der Körper ist der von `POST /api/runs/start`; gebraucht werden `input_dir` oder `queue`, `runs_dir`, `config_yaml`,
`color_mode` und `max_frames`. Ausgeschaltete Einträge der Warteschlange zählen nicht.

```json
{"runs_dir": "/data/runs", "measured_at": "/data", "available_bytes": 25000000000,
 "items": [{"input_dir": "/data/m31", "pattern": "", "frames": 300, "input_bytes": 5000000000,
            "calibrated_bytes": 0, "required_bytes": 20000000000}]}
```

- `measured_at`: der Ausgabeordner, oder der nächste vorhandene darüber, solange es ihn nicht gibt.
- `available_bytes`: für den Benutzer des Backends frei; `null`, wenn das System es nicht sagt. Dann prüft auch der Runner
  nicht.
- `required_bytes`: je Lauf, was vor dem Start frei sein muss. Mit Bias, Dark, Flat oder `calibration.sensor_pattern`
  schreibt der Runner vor der Prüfung kalibrierte Kopien mit 4 Byte je Pixel (`calibrated_bytes`, nach der Größe des ersten
  Frames). Sie belegen dann schon Platz und zählen anstelle der Lights: zusammen das Fünffache der Kopien.
- Es ist das Mindeste, kein Versprechen: Ein Lauf kann mehr brauchen.
- **Warteschlange:** Die Läufe rechnen nacheinander, und jeder prüft für sich. Liegt `required_bytes` eines Eintrags über
  `available_bytes`, endet die Warteschlange spätestens dort. Was die Läufe davor belegen, ist nicht eingerechnet.

Fehler: 400 `BAD_REQUEST` ohne Lights, `PATH_NOT_FOUND`; 403 `PATH_NOT_ALLOWED`.

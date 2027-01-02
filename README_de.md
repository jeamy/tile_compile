# Tile-Compile

Tile-Compile ist ein Toolkit für hochwertige astronomische Bildrekonstruktion aus Kurzzeitbelichtungs-Deep-Sky-Datensätzen. Die Rekonstruktionsmethode ist **CFA Forward Drizzle + Multiband**: Jedes kalibrierte Quellsample wird über die gemessene Registrierungsgeometrie vorwärts in ein super-aufgelöstes Ausgaberaster abgebildet — bei OSC-Daten direkt aus den Bayer-(CFA-)Samples, ohne Debayering-Schritt — und über Frequenzbänder zum finalen linearen Bild fusioniert.

Es gibt genau eine Methode. AQMH und Classic Tile-Compile wurden entfernt; ein `method:`-Key in einer Konfigurationsdatei wird fail-closed abgelehnt (`tile_compile_cli migrate-config` bereinigt Legacy-Configs). Die historischen AQMH-/TBQR-Methodikdokumente unter `docs/AQMH/` und `docs/v3/` bleiben als Records erhalten.

> **Hinweis:** Dies ist experimentelle Software, die primär für die Verarbeitung von Bildern von Smart-Teleskopen entwickelt wurde (z.B. DWARF, Seestar, ZWO SeeStar, usw.). Obwohl sie für die allgemeine astronomische Bildverarbeitung konzipiert ist, wurde sie für die spezifischen Eigenschaften und Herausforderungen von Smart-Teleskop-Daten optimiert.

**Website:** [tile-compile.eibrain.org](https://tile-compile.eibrain.org/?lang=de) zeigt jede Phase der Pipeline an einem echten M42-Lauf, mit Animationen aus den Daten des Laufs, der GUI, kurzen Filmen und 30 Rohbildern zum Ausprobieren als Zip (Deutsch und Englisch).

## Schnellstart

### Im Browser

Pre-built Bundle von [GitHub Releases](https://github.com/jeamy/tile_compile/releases) herunterladen, oder aus dem Quellcode bauen (siehe [Installation](docs/getting_started/installation_de.md)) und aus dem Repository starten:

```bash
./start_backend.sh
```

Dann öffnen: http://127.0.0.1:8080/ui/

Die Seite ist auch für Telefon und Tablet gemacht: Die Adressen dafür nennt das Backend beim Start. Das **?** oben erklärt, was du anklickst, und eine freiwillige KI beantwortet Fragen dazu (mit ChatGPT-Abo, OpenRouter oder API-Key). Ein gestoppter Lauf rechnet ab der Phase weiter, in der er war. Die alte Oberfläche liegt unter http://127.0.0.1:8080/v3/.

Release-Bundle starten:

- Linux: `start_gui.sh`
- macOS: `start_gui.command`
- Windows: `start_gui.bat`

### CLI

```bash
./tile_compile_runner reconstruct \
  --config tile_compile.yaml \
  --input-dir /pfad/zu/lights \
  --runs-dir /pfad/zu/runs \
  --project-root /pfad/zu/tile_compile
```

### Docker

```bash
./start_gui_docker.sh
```

Öffnen: http://127.0.0.1:8080/ui/

## Pi-Roam-Plugin

[**Tile Compile für Pi Roam**](https://github.com/jeamy/pi-roam-tile-compile) ist ein Plugin, das tile_compile auf eine Fläche verbundener Kacheln bringt: Lights wählen und scannen, Config bearbeiten, Läufe starten und verfolgen, auswerten und vergleichen, Ergebnisse bearbeiten. Es arbeitet über ein laufendes tile_compile-Backend, das du selbst startest, neben dessen Weboberfläche.

```bash
pi-roam plugin install git:github.com/jeamy/pi-roam-tile-compile
```

## GPU-Beschleunigung

Jede GPU ist optional; jede Phase hat einen CPU-Weg.

- **NVIDIA (CUDA):** FORWARD_DRIZZLE und, mit einem OpenCV mit CUDA, PREWARP. Braucht einen Build aus dem Quellcode. Hat die Karte zu wenig freien Speicher, rechnet die Phase dort in kleineren Bändern, bevor sie auf die CPU geht.
- **AMD / Intel / NVIDIA (OpenCL):** PREWARP, sofern OpenCV OpenCL anbietet.
- **Apple Silicon (Metal):** FORWARD_DRIZZLE, gewählt mit `runtime_limits.acceleration_backend: metal`. Im macOS-Paket für Apple Silicon enthalten. Die Ergebnisse stimmen mit der CPU innerhalb einer Toleranz überein.

Details: [Aus dem Source bauen](docs/reference/build.md).

## Dokumentation

Vollständige Dokumentation: **[https://jeamy.github.io/tile_compile/](https://jeamy.github.io/tile_compile/)**

### Erste Schritte

- [Schnellstart](docs/getting_started/quickstart.md)
- [Installation](docs/getting_started/installation.md)
- [CLI-Referenz](docs/reference/cli.md)
- [Konfiguration](docs/getting_started/configuration.md)

### Benutzerhandbücher

- [Benutzerhandbuch (DE)](docs/ui_user_guide_de.md) — Die ganze Arbeit Schritt für Schritt, an Rechner, Tablet und Telefon
- [User Guide (EN)](docs/ui_user_guide_en.md)
- [Workflow & Pipeline-Phasen](docs/guides/workflow.md) — Typischer Workflow, Phasentabelle, Registrierungskaskade
- [Raw Stack GUI](docs/raw_stack_gui_de.md) — Eigenständige Vorverarbeitungs-Pipeline (nicht optimiert, nur aus historischen Gründen vorhanden)
- [KI & MCP](docs/guides/pi_ai_de.md) — Eingebaute KI-Schicht (Chatfenster, Zeige-Werkzeug, bestätigte Schreibaktionen) und MCP-Server
- [Live Image Editor (DE)](docs/guides/live_image_editor_de.md) — Nicht-destruktive FITS-Bearbeitung, Preview, Undo/Redo, Wiederholen und wie Freitext von der KI oder dem eingebauten Textparser gedeutet wird
- Alte Oberfläche (v3): [DE](docs/gui3_user_guide_de.md), [EN](docs/gui3_user_guide_en.md)

### Forward-Drizzle-Pipeline

- [CFA Forward Drizzle + Multiband (DE)](docs/guides/cfa_forward_drizzle_pipeline_de.md) — Funktionsweise, Kandidaten, Hauptparameter
- [CFA Forward Drizzle + Multiband (EN)](docs/guides/cfa_forward_drizzle_pipeline_en.md) — Englische Variante
- [Process Flow](docs/process_flow/) — Phasenweise Implementierungsdokumente (DE/EN)
- [Forward-Drizzle-v2-Zielarchitektur (DE)](docs/forward_drizzle_v2_zielarchitektur_2026-09-12_de.md) — Normatives Designdokument

### Konfiguration

- [Konfigurationsreferenz (DE)](docs/configuration_reference.md)
- [Konfigurationsreferenz (EN)](docs/configuration_reference_en.md)
- [Praxisbeispiele (DE)](docs/configuration_examples_practical_de.md)
- [Praxisbeispiele (EN)](docs/configuration_examples_practical_en.md)
- Beispielprofile: `tile_compile_cpp/examples/`

### Referenz

- [Aus dem Source bauen](docs/reference/build.md) — Build-Anforderungen, GPU-Beschleunigung, Paketinstallation
- [Docker](docs/reference/docker.md) — Container bauen, ausführen und konfigurieren
- [CLI-Befehle](docs/reference/cli.md) — Runner, Scan, Config, Resume, Report-Generierung
- [Outputs & Artifacts](docs/reference/outputs.md) — Run-Output-Verzeichnisstruktur
- [Kalibrierung & externe Tools](docs/reference/calibration.md) — Bias/Dark/Flat, ASTAP, Siril-Katalog
- [Projektstruktur](docs/reference/project_structure.md) — Repository-Layout und Komponenten

### Methodik (historische Records)

- [CFA-Forward-Drizzle-+Multiband-Implementierungsplan (DE)](docs/AQMH/aqmh_cfa_forward_drizzle_multiband_implementierungsplan_de.md) — der Plan, dem der Single-Method-Cutover folgt
- [AQMH-Methodik v0.2.1](docs/AQMH/aqmh_methodik_en_v0.2.1.md) — abgelöste Methode, als Record erhalten
- [TBQR-Methodik v3.3.9 (DE)](docs/v3/tile_basierte_qualitatsrekonstruktion_methodik_v_3.3.9_de.md) — Classic Tile-Compile, als Record erhalten
- [TBQR-Methodik v3.3.9 (EN)](docs/v3/tile_basierte_qualitatsrekonstruktion_methodik_v_3.3.9_en.md)

### Changelog

- [Release Notes](docs/changelog/releases.md)
- [Detailliertes Changelog](docs/changelog/detailed_changelog.md)

### Weitere Sprachen

- [English README](README.md)

## Attribution

Dieses Projekt wurde mit Unterstützung von Windsurf-Devin, Kiro, Antigravity, GPT, Claude, Codex, *** erstellt. Babysitting by a human in a virtual environment.

Die HyperMetric Stretch (HMS) Phase basiert auf dem VeraLux HyperMetric Stretch Siril-Skript:

- (c) 2025 Riccardo Paterniti — VeraLux - HyperMetric Stretch — GPL-3.0-or-later — Version 1.5.2

Die AutoBGE (Background Gradient Extraction) Phase basiert auf dem AutoBGE Siril-Skript:

- (c) Adrian Knagg-Baugh from Franklin Marek SAS code (2025) — GPL-3.0-or-later — Version 2.0.2

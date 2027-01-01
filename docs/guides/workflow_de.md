# Typischer Ablauf

Die ganze Arbeit geschieht in der Oberfläche unter `http://127.0.0.1:8080/ui/`, an Rechner, Tablet oder Telefon:

1. **Lights** — Ordner mit FITS-Lights wählen und **Scannen** drücken. Der Scan erkennt Frames, Auflösung und Farbmodus.
2. **Kalibrierung** und **Parameter** — freiwillig: Dark, Bias und Flat angeben, eine Situation wählen oder ein Preset laden. Wichtige Parameter: Registration (Rotation, Transformationsmodell), Rekonstruktion (`internal_scale`/`output_scale`, `pixfrac`, Coverage-Gate, Multiband), Cache-Retention, Bayer-Pattern. Es gibt keine Auswahl der Rekonstruktionsmethode — jeder Lauf verwendet CFA-Forward-Drizzle + Multiband.
3. **Run-Monitor** — **Neuer Lauf** drücken, Prüfung lesen, **Jetzt starten** und die Phasen verfolgen. Ein Lauf lässt sich stoppen und ab einer Phase fortsetzen.
4. **Statistik** und **Live-Editor** — Ergebnis und Prüfpunkte ansehen, Bild bearbeiten und exportieren.

Nach Abschluss: Ergebnisse liegen in `runs/<run_id>/outputs/`. Diagnosebericht in der **Statistik** erzeugen.

Vollständige Anleitung: [Benutzerhandbuch](../ui_user_guide_de.md) · Alte Oberfläche (v3), unter `/v3/`: [GUI3 Benutzerhandbuch](../gui3_user_guide_de.md) · Methode: [CFA-Forward-Drizzle + Multiband](cfa_forward_drizzle_pipeline_de.md)

## Pipeline-Phasen

Die Rekonstruktion ist CFA-Forward-Drizzle + Multiband — Details in
[CFA-Forward-Drizzle + Multiband](cfa_forward_drizzle_pipeline_de.md). Die
aktive Phasenreihenfolge:

| Phase | Beschreibung |
|----|-------|
| SCAN_INPUT | Input-Erkennung, Moduserkennung, Linearitätsprüfung, Speicherplatz-Precheck |
| CHANNEL_SPLIT | Kanal-Metadaten (Bayer-Pattern, CFA-Origin) — kein materialisierter Split |
| NORMALIZATION | Kanalweise Background `B` und Scale `P` |
| REGISTRATION | Kaskadierte globale Registrierung |
| NORMALIZED_CACHE | Normalisierter CFA-Quellcache (mit Metadaten) |
| SAMPLING_GEOMETRY | Sampling-Plan, direkte Kanal-Coverage / `n_eff` / Loch-Abdeckung, **Coverage-Gate** |
| COMMON_OVERLAP | Gemeinsamer gültiger Daten-Overlap über die akzeptierten Frames |
| SOURCE_QUALITY_MAPS | Frame-weise Quell-Qualitätskarten (Pyramide) |
| GLOBAL_QUALITY | Globale frame-weise Qualitätsgewichte |
| FORWARD_DRIZZLE | CFA-Forward-Drizzle → transaktionaler U/R/F/M-Profilspeicher (CPU oder CUDA) |
| MULTIBAND | À-trous-Fusion zu `X_out`, Drei-Wege-Kandidatenauswahl, Auslieferung je Kanal |
| STACKING | Lineares-Stacking-Pass-through-Marker |
| ASTROMETRY | Plate Solving / WCS |
| BGE | Optionale RGB-Hintergrund-Gradient-Extraktion vor PCC |
| PCC | Photometrische Farbkalibrierung |
| HYPERMETRIC_STRETCH | Optionaler VeraLux HyperMetric Stretch nach PCC |

> Die *Process-Flow*-Dokumente beschreiben die aktuelle CFA-Forward-Drizzle-+
> Multiband-Pipeline, Phase für Phase.

Detaillierte Phasen-Dokumentation: [Process Flow](../process_flow/phase_0_overview.md)

## Registrierungs-Kaskade (Fallback-Strategie)

| Stufe | Methode | Typischer Anwendungsfall |
|-------|---------|--------------------------|
| 1 | Primäre Engine (`triangle_star_matching`) | Normale sternreiche Frames |
| 2 | Trail-Endpoint-Registrierung | Sternspuren / rotationsreiche Daten |
| 3 | AKAZE-Feature-Matching | Allgemeiner Feature-Fallback |
| 4 | Robuste Phase+ECC | Wolken/Nebel mit größeren Transformationen |
| 5 | Hybride Phase+ECC | Schwache Stern-Matching-Fälle |
| 6 | Identity-Fallback | Letzter Ausweg (CC=0, Frame behalten) |

## Konfiguration

- Haupt-Konfigurationsdatei: `tile_compile.yaml`
- Schemas: `tile_compile.schema.json`, `tile_compile.schema.yaml`
- Referenzdokument: [Konfigurationsreferenz](../configuration_reference.md)
- Praktische Beispiele: [Konfigurationsbeispiele & Best Practices](../configuration_examples_practical_de.md)

### Beispielprofile

Vollständige eigenständige Beispiel-Configs liegen unter `tile_compile_cpp/examples/`.

- `m42_dwarf2_full_frame.example.yaml`, `m31_dwarf2_full_frame.example.yaml`, `ic434_dwarf2_full_frame.example.yaml` — DWARF-II-Läufe mit vollem Bild (Platzhalterpfade); die `.demo.yaml`-Varianten tragen die Pfade der Referenzmaschine
- `m42_dwarf2_full_frame_luma.example.yaml`, `m31_dwarf2_full_frame_luma.example.yaml` — dasselbe mit Luma-Entrauschung
- `mono.example.yaml` — MONO-Daten
- `reconstruction_tuning.example.yaml` — Drizzle-/Multiband-Tuning auf Basis von `tile_compile.yaml`
- `forward_drizzle_streaming.example.yaml` — Forward-Drizzle-Streaming (Diagnose)
- `ic434_AI.yaml` — eine IC-434-Config, mit dem KI-Assistenten erstellt

Siehe auch: [Examples README](https://github.com/jeamy/tile_compile/blob/master/tile_compile_cpp/examples/README.md) für den vorgesehenen Anwendungsfall und Abstimmungsschwerpunkt jedes Profils.

## Binary-Releases (GUI3)

Vorgefertigte GUI3-Release-Bundles werden über [GitHub Releases](https://github.com/jeamy/tile_compile/releases) veröffentlicht.

Jedes Bundle enthält:

- GUI3-Frontend (`web_frontend_v3/`)
- Crow-Backend (`web_backend_cpp/`)
- Native C++-Tools (`tile_compile_runner`, `tile_compile_cli`, `tile_compile_web_backend` und die MCP-stdio-Brücke `tile_compile_mcp`)
- Launcher für Linux, macOS und Windows

Zur Laufzeit verwendet GUI3 das lokale Crow/C++-Backend als Prozess-Adapter für den C++-Runner/CLI.

## Schnellstart

### GUI3

Entwicklungsstart vom Repository-Root (erfordert [Bau aus dem Quellcode](../getting_started/installation_de.md)):

```bash
./start_backend.sh
```

Dann öffnen:

```text
http://127.0.0.1:8080/
```

Release-Bundle-Start:

- Linux: `start_gui.sh`
- macOS: `start_gui.command`
- Windows: `start_gui.bat`

Der Launcher kopiert die gebündelten Dateien in ein benutzerspezifisches Installationsverzeichnis, startet das Crow-Backend im Vordergrund und öffnet den Browser mit der lokalen GUI3-URL.

**Installations- und Update-Verhalten:**

- Beim ersten Start kopiert der Launcher alle Anwendungsdateien nach `~/tilecompile/` (Linux/macOS) oder `%USERPROFILE%\tilecompile\` (Windows).
- Nach dem ersten erfolgreichen Start kann das heruntergeladene Paketarchiv und der entpackte Ordner sicher gelöscht werden — alle Daten wurden ins Benutzerverzeichnis kopiert.
- Bei Updates werden nur die Anwendungsdateien (`web_frontend_v3/`, `web_backend_cpp/`, `tile_compile_cpp/`) ersetzt; ein Ordner `agent_service/` aus einem älteren Paket wird entfernt. Benutzerdaten (Konfigurationen, Runs, ASTAP-Katalog, PCC-Datenbank) bleiben unangetastet.

macOS-Installationshinweis:

- Auf macOS 15.x (inklusive Sequoia 15.1) bietet Gatekeeper möglicherweise nicht mehr den älteren Rechtsklick-Override-Pfad für unbekannte Entwickler. Wenn `start_gui.command` oder andere Skripte blockiert werden, `Systemeinstellungen → Datenschutz & Sicherheit` öffnen, nach unten scrollen und die blockierte `start_gui.command` dort explizit erlauben, bevor sie erneut gestartet wird.

Mindest-Betriebssystemversionen für die aktuellen GUI3-Release-Bundles:

- Linux: x86_64 Linux mit `glibc >= 2.39` (Ubuntu 24.04 oder äquivalent ist die sichere Basis für die aktuellen CI-gebauten ZIPs)
- macOS: macOS 15
- Windows: Windows 10 x64 oder neuer

Hinweise:

- macOS-Release-Bundles sind mit einem expliziten Deployment-Target gebaut und sollen ab macOS 15 laufen.
- Linux-Bundles bündeln keine `glibc`, daher werden ältere Distributionen als die aktuelle Build-Basis nicht garantiert unterstützt.
- Node.js wird nicht gebraucht. Die KI-Schicht und der MCP-Server sind Teil des Backends; siehe [KI & MCP](pi_ai_de.md).

## Paper-Beispieldaten

- M31-Lights für das Paper-Beispiel (10 GB): [M31 Lights](https://wolke.eibrain.org/index.php/s/Z88dmWizEJYjwBe)
- M31-Run für das Paper-Beispiel (20 GB): [M31 Run](https://wolke.eibrain.org/index.php/s/tfSycSNEzdL7jje)

# Alte Oberfläche (v3)

Dieses Handbuch beschreibt den praktischen Workflow mit der alten Weboberfläche, im Text GUI3 genannt: von der Installation über den Scan der Eingabedaten, die Parametereinstellung bis zum Start und Monitoring eines Runs.

> **Hinweis:** Die alte Oberfläche liegt unter `http://127.0.0.1:8080/v3/`. Die jetzige liegt unter `http://127.0.0.1:8080/ui/` und hat ein eigenes [Benutzerhandbuch](ui_user_guide_de.md). Wer beide nebeneinander benutzt: Die alte prüft beim Speichern der Config nicht, ob sie inzwischen an anderer Stelle geändert wurde, und kann das überschreiben.

## Übersicht

GUI3 besteht aus drei Hauptbereichen:

| Tab | Sub-Tabs | Zweck |
|-----|----------|------|
| **Processing** | Input & Scan, Parameter, Run Monitor | Hauptworkflow: Eingabe scannen, Parameter einstellen, Run starten und überwachen |
| **Tools** | Raw Stack, Astrometry, PCC, KI & MCP | Eigenständige Werkzeuge für Vorverarbeitung, Plate Solving und Farbkalibrierung; Rechte und Anbieter der KI (Abschnitt 9) |
| **History** | Run History | Abgeschlossene Runs durchsuchen, vergleichen und Reports generieren |

---

## 1. Installation und Start

### Release-Bundle

1. Release-ZIP von [GitHub Releases](https://github.com/jeamy/tile_compile/releases) herunterladen.
2. Entpacken und den Starter ausführen:
   - **Linux**: `./start_gui.sh`
   - **macOS**: Doppelklick auf `start_gui.command` (oder `./start_gui.command` im Terminal)
   - **Windows**: Doppelklick auf `start_gui.bat`
3. Beim ersten Start werden alle Anwendungsdateien nach `~/tilecompile/` (bzw. `%USERPROFILE%\tilecompile\`) kopiert.
4. Der Browser öffnet sich automatisch auf `http://127.0.0.1:8080/ui/`. Für die Oberfläche dieses Handbuchs `http://127.0.0.1:8080/v3/` öffnen.

> **macOS-Hinweis:** Falls Gatekeeper den Starter blockiert: `Systemeinstellungen → Datenschutz & Sicherheit` öffnen und den blockierten Eintrag explizit erlauben.

> **Nach der Installation:** Das heruntergeladene Archiv und der entpackte Ordner können gelöscht werden. Alle Dateien wurden in das Benutzerverzeichnis kopiert. Bei Updates werden nur Anwendungsdateien ersetzt — Benutzerdaten (Runs, Kataloge) bleiben erhalten.

---

## 2. Eingabe scannen (Input & Scan)

Der erste Schritt ist das Scannen der FITS-Eingabedaten.

### Schritte

1. **Tab Processing → Sub-Tab Input & Scan** auswählen.
2. **Eingabeordner** wählen: Pfad zum Verzeichnis mit den FITS-Light-Frames angeben (z.B. `/data/M31/lights`).
3. **Ausgabeordner (Runs-Dir)** wählen: Zielverzeichnis für Run-Outputs. Standardmäßig wird ein Verzeichnis unter `~/tilecompile/runs/` vorgeschlagen.
4. **Run Name** vergeben: Optionaler Name für den Run-Ordner (z.B. `M31_altaz_test`).
5. **Parameter einstellen**:
   - **Frames Minimum**: Mindestanzahl Frames, sonst meldet der Scan einen Fehler (Standard: 1).
   - **Max. Frames im Lauf**: Der Lauf nimmt nur die ersten Frames nach Dateiname, bei einer Warteschlange je Filter; 0 = alle. Der Scan zählt immer alle.
   - **Farbmodus**: `OSC` (One-Shot-Color / Bayer) oder `MONO`.
   - **Checksummen berechnen**: Optional, für Integritätsprüfung.
6. **Kalibrierung** (optional): Bias-, Dark- und Flat-Ordner angeben und die jeweiligen Checkboxen aktivieren.
7. **Scan starten** klicken.

### Scan-Ergebnis

Nach Abschluss zeigt die Scan-Result-Karte:
- Anzahl gefundener Frames
- Auflösung und Farbmodus der Frames
- Frames-Größen und Checksummen (falls aktiviert)

### Run-Queue (für MONO)

MONO-Nutzer können mehrere Eingabeordner (L/R/G/B) über die Run-Queue hinzufügen. Jede Queue-Eingabe wird als separater Kanal verarbeitet.
Mit einem Dateimuster je Filter (`*`, `?`) dürfen alle Filter im selben Lights-Ordner liegen.

Die Läufe der Queue heißen `<queue>/<filter>` und liegen in `<runs_dir>/<queue>/<filter>`; unter diesem Namen erscheinen
sie in der Laufliste, im Protokoll und im Bericht. Backend und Runner müssen dafür denselben Stand haben: nur dann meldet
`GET /api/app/constants` `features: ["nested_run_id"]`.

**Flats je Filter:** Mit `calibration.use_flat` und mehreren Filtern braucht jeder Queue-Eintrag eigene Flats (`flats_dir`,
`flat_master` oder `flat_pattern` im Eintrag), sonst wird der Start mit `FLAT_PER_FILTER_REQUIRED` abgelehnt. Jede
Queue-Zeile hat dafür die Felder Flat-Ordner, Flat-Master und Flat-Muster. Die Angabe unter „Kalibrierung“ bleibt
nötig, wenn keine Zeile einen Ordner oder Master nennt. Der Name der Queue
darf kein vorhandener Lauf oder Ordner sein; ausgeschaltete Zeilen (`off`) werden ausgelassen.

---

## 3. Parameter einstellen (Parameter Studio)

> **Hinweis:** Für die ersten Schritte und zum Kennenlernen der Umgebung können die Default-Einstellungen übernommen werden. Dieser Schritt kann übersprungen werden.

Nach dem Scan wechseln Sie zum Sub-Tab **Parameter**.

### Konfiguration laden

- **Beispielkonfiguration laden**: Über den Konfigurations-Selector eine der mitgelieferten Beispiel-YAMLs wählen (z.B. `m42_dwarf2_full_frame.example.yaml` aus `tile_compile_cpp/examples/`).
- **Leere Konfiguration**: Mit Default-Werten starten.
- **Bestehende Konfiguration hochladen**: Eine eigene YAML-Datei hochladen.

### Parameter-Kategorien

Das Parameter Studio ist in Kategorien gegliedert:

| Kategorie | Wichtige Parameter |
|-----------|-------------------|
| **Data / Output** | `data.color_mode`, `data.bayer_pattern` (RGGB/BGGR/GBRG/GRBG), `output.*` |
| **Linearity / Calibration** | `linearity.*`; Bias/Dark/Flat-Ordner oder Master, Dark-Auswahl, `calibration.sensor_pattern.*`, `calibration.dark_scale`, `calibration.flat_pattern` |
| **Normalization / Global metrics** | `normalization.*`, `global_metrics.*` (Bildgewichte) |
| **Registration** | `registration.allow_rotation`, `registration.transform_model` (similarity/affine), `registration.engine`, `registration.use_astrometry` |
| **Dithering** | `dithering.*` |
| **Reconstruction** | `reconstruction.quality.pyramid.*` (lokale Qualitätskarten), `reconstruction.drizzle.*`, `reconstruction.multiband.*` |
| **Stacking** | `stacking.per_frame_cosmetic_correction`, `stacking.per_frame_cosmetic_correction_sigma`, `stacking.static_defect_map.*` |
| **Astrometry** | `astrometry.astap_bin`, `astrometry.astap_data_dir` |
| **BGE** | `bge.method` (einziger Ein/Aus-Schalter, "none" schaltet BGE ab), `bge.auto_detect.*`, `bge.fit.method`, `bge.autobge`, `bge.autotune` |
| **PCC** | `pcc.source` (auto/siril/vizier_gaia/vizier_apass), `pcc.mag_limit`, `pcc.saturation_rule` (percentile/white_level), `pcc.saturation_white_fraction`, `pcc.siril_catalog_dir` |
| **Chroma / Luma Denoise** | `chroma_denoise.*`, `luma_denoise.*` |
| **HyperMetric Stretch** | `hypermetric_stretch.enabled`, `mode`, `sensor_profile`, `target_bg`, `protect_b`, `convergence_power`, `log_d_mode` |
| **Annotation** | `annotation.*` (beschriftete Vorschau nach dem Stretch) |
| **Runtime Limits** | `hard_abort_hours`, `acceleration_backend` |

### Workflow

1. Parameter-Kategorie aufklappen und Werte anpassen.
2. **Validate** klicken, um die Konfiguration gegen das Schema zu prüfen.
3. Bei Validierungsfehlern: Fehlermeldungen beachten und korrigieren.
4. **Save** klicken, um die Konfiguration zu speichern.

> **Tipp:** Für erste Versuche ist die Default-Konfiguration bereits gut brauchbar (einzelne Methode: CFA Forward Drizzle + Multiband). Die wichtigsten Anpassungen sind `registration.allow_rotation` (bei Alt/Az-Montierung auf `true` belassen) und `data.bayer_pattern` (mit den FITS-Headern abgleichen).

### Explain-Panel

Klick auf einen Parameternamen zeigt im **Explain**-Panel rechts neben dem Grid eine detaillierte Erklärung: Zweck, zulässiger Bereich, Default-Wert und Zusammenhänge mit anderen Parametern.

### Presets

Über den **Preset**-Selector in der Editor-Symbolleiste können mitgelieferte Beispielkonfigurationen geladen werden. **Reload** aktualisiert die Preset-Liste, **Apply** lädt das ausgewählte Preset in den aktuellen Draft.

### Die KI zu einem Parameter fragen

Der Knopf **Zeigen** in der Kopfzeile (oder Alt+Z) schaltet das Zeige-Werkzeug ein. Ein Klick auf einen Parameter öffnet ein kleines Fenster mit Fragen zu genau diesem Parameter, etwa **Was bewirkt das?** oder **Welcher Wert passt zu meinen Daten?**. Im Modus **schreiben** kann die KI eine Änderung der Config vorschlagen; sie erscheint als Karte, die du selbst bestätigst. Rechte, Anbieter und Key stehen in [Abschnitt 9](#9-ki-mcp).

Den früheren Tab **AI Empfehlung** mit der KI-Analyse des Scans gibt es nicht mehr.

### Situation-Assistent

Unter dem Parameter-Grid bietet das Panel **Situation-Assistent** szenariobasierte Schnellanpassungen:

1. Ein oder mehrere Aufnahme-Szenarien auswählen (z.B. "Alt/Az-Montierung", "Lichtverschmutzung", "Kurzbelichtung").
2. Der Assistent berechnet Parameter-Deltas für jedes gewählte Szenario.
3. **Apply** übernimmt die Deltas in den aktuellen Draft.
4. Die Änderungen erscheinen sofort im Parameter-Grid und im YAML-Diff.

---

## 4. Run starten und überwachen (Run Monitor)

### Run starten

1. Vom Sub-Tab **Parameter** auf **Run Monitor** wechseln, oder direkt vom Input & Scan-Tab auf **Next ▶** klicken.
2. Im Run Monitor auf **Run starten** klicken.
3. Der Runner wird als Hintergrundprozess gestartet. Der Run Monitor zeigt den Fortschritt in Echtzeit.

### Run Monitor

Der Run Monitor zeigt:

- **Aktuelle Phase**: Welche Pipeline-Phase gerade läuft (SCAN_INPUT → CHANNEL_SPLIT → NORMALIZATION → REGISTRATION → … → PCC → HYPERMETRIC_STRETCH)
- **Phasen-Fortschritt**: Status jeder Phase (pending, running, ok, skipped, error)
- **Warnungen und Fehler**: Prominent angezeigt im Warnungs-Banner
- **Run-Statistiken**: Verarbeitete Frames, verbleibende Zeit (falls verfügbar)
- **Bildvorschau**: Zeigt das aktuellste Ausgabebild (Stack, BGE, PCC oder HMS) während und nach dem Run

Unter der Phasenliste bieten zwei Tabs weitere Werkzeuge:

#### Resume-Tab

Der Resume-Tab enthält die phasenbasierte Resume-Funktion (siehe [Resume](#resume-fortsetzen) unten).

#### Live-Log-Tab

Der Live-Log-Tab zeigt Echtzeit-Logausgaben des Runner-Prozesses, inklusive Phasen-Events, Warnungen und Fehlermeldungen.

#### Fragen zum Run

Den früheren Run-Chat-Tab und die KI-Analyse nach dem Run gibt es nicht mehr. Fragen zu einem Run stellst du im Chatfenster der KI (Knopf **KI** in der Kopfzeile oder Alt+K). Mit dem Zeige-Werkzeug (**Zeigen**, Alt+Z) nimmst du den Run, eine Phase, eine Logzeile, ein Artefakt oder das Run-Bild als Bezug dazu; siehe [Abschnitt 9](#9-ki-mcp).

### Run abbrechen

- **Stop** klicken, um den laufenden Run abzubrechen.

### Resume (Fortsetzen)

Nach Abschluss oder Abbruch kann ein Run ab einer gewählten Phase fortgesetzt
werden. Das bestehende Run-Verzeichnis und seine Zwischenartefakte werden
wiederverwendet.

1. In der Phasenliste die Phase anklicken, ab der die Verarbeitung fortgesetzt
   werden soll, beispielsweise `ASTROMETRY`, `BGE`, `PCC` oder
   `HYPERMETRIC_STRETCH`. Auch `GLOBAL_QUALITY` und
   `FORWARD_DRIZZLE` sind Einstiegspunkte; sie rechnen die Rekonstruktion aus den
   aufbewahrten Zwischendaten neu (die Config muss unverändert sein).
2. Der Abschnitt **Resume** öffnet sich und zeigt die gewählte Phase rechts als
   Badge an.
3. Die YAML unter **Config YAML** prüfen. Mit **Aktuelle Config laden** kann die
   Run-Konfiguration wiederhergestellt werden. Alternativ kann eine gespeicherte
   **Config-Revision** gewählt und geladen werden.
4. Im Resume-Abschnitt auf **Resume** klicken.
5. GUI3 speichert die gewählte Konfiguration als Revision, startet den Runner
   ab der gewählten Phase und kehrt zur Live-Überwachung zurück.

Phasen vor dem gewählten Resume-Punkt werden nicht neu berechnet. Ihre
vorhandenen Artefakte müssen deshalb weiterhin vorhanden und mit der gewählten
Konfiguration kompatibel sein.

> Häufige Resume-Punkte: `ASTROMETRY` führt das Plate Solving erneut aus, `BGE`
> berechnet die Hintergrundextraktion neu, `PCC` wiederholt die photometrische
> Farbkalibrierung und `HYPERMETRIC_STRETCH` erzeugt aus dem vorhandenen
> linearen PCC-Ergebnis eine neue gestreckte Ausgabe.

### HyperMetric Stretch beim Resume konfigurieren

Wenn `HYPERMETRIC_STRETCH` als Resume-Phase gewählt ist, stellt GUI3 eine
interaktive HMS-Vorschau bereit.

1. In der Phasenliste `HYPERMETRIC_STRETCH` anklicken.
2. Im Resume-Abschnitt auf **HMS konfigurieren** klicken. Der Button befindet
   sich unmittelbar links neben dem Badge **HyperMetric Stretch**.
3. Auf die erste Vorschau warten. GUI3 verwendet normalerweise
   `outputs/stacked_rgb_pcc.fits`. Ist diese Datei nicht vorhanden, wird der
   vollständige Kanalsatz `pcc_R.fit`, `pcc_G.fit` und `pcc_B.fit` verwendet.
4. Die HMS-Parameter anpassen. Nach jeder gültigen Änderung wird automatisch
   eine neue Proxy-Vorschau berechnet.
5. Vorschau, Histogramm, verwendete Quelle, berechnetes log D, Anker sowie
   Schwarz- und Weiß-Clipping prüfen.
6. **Übernehmen & Resume starten** klicken. Dadurch werden die angezeigten
   HMS-Werte in die Resume-YAML geschrieben und der Run unmittelbar ab
   `HYPERMETRIC_STRETCH` fortgesetzt.

**Zurücksetzen** stellt die Werte wieder her, die beim Öffnen des Dialogs
geladen wurden. **Abbrechen** oder der Schließen-Button verwirft die Änderungen,
ohne einen Resume zu starten.

#### Navigation in der Vorschau

- Bild ziehen, um den Ausschnitt zu verschieben.
- Mit dem Mausrad zoomen.
- Das Bild doppelt anklicken, um es in den Vorschaubereich einzupassen.
- Unter dem Bild wird das RGB-Histogramm logarithmisch dargestellt.

Die Vorschau verwendet einen verkleinerten Proxy mit maximal 1600 Pixeln an der
langen Kante. Der abschließende Resume führt HMS auf den PCC-Daten in voller
Auflösung aus.

#### HMS-Parameter

Wenn der Mauszeiger über einem Parameternamen oder seinem Info-Symbol steht,
zeigt ein Tooltip die Wirkung und den zulässigen Bereich an.

| Parameter | Wirkung |
|-----------|---------|
| **Modus** | `Anzeigefertig` führt eine darstellungsorientierte Ausgabeskalierung und weiches Highlight-Clipping aus. `Wissenschaftlich` lässt diese abschließenden Darstellungsschritte aus. |
| **Sensorprofil** | Wählt die RGB-Luminanzgewichte für Ankerberechnung, automatische log-D-Bestimmung, Star-Pressure-Schätzung und Ausgabeskalierung. `Automatisch` verwendet das Fallback-Profil. |
| **Fallback-Profil** | Wird verwendet, wenn das primäre Profil auf `Automatisch` steht. Ein unbekanntes explizites Profil fällt im Core auf Rec.709 zurück. |
| **Adaptiver Anker** | Bestimmt den Stretch-Anker aus dem Bildinhalt statt über den statistischen Ankerpfad. |
| **Zielhintergrund** | Gewünschte Hintergrundhelligkeit nach dem Stretch. Höhere Werte erzeugen einen helleren Hintergrund. |
| **Schutz B** | Formt die hyperbolische Kurve. Höhere Werte komprimieren und schützen helle Bereiche stärker. |
| **Konvergenz-Power** | Steuert, wie schnell die RGB-Kanäle in helleren Bereichen konvergieren. |
| **log-D-Modus** | `Automatisch` berechnet die Stretch-Stärke aus dem Proxy. `Fest` aktiviert den festen log-D-Wert. |
| **Fester log D** | Manuelle logarithmische Stretch-Stärke. Höhere Werte machen schwache Strukturen stärker sichtbar. |
| **Feste Farbstrategie** | Im Modus `Anzeigefertig` erhöhen negative Werte die Schattenkonvergenz; positive Werte verringern den Farbgriff. |
| **Farbgriff** | Steuert im wissenschaftlichen Modus, wie stark die ursprünglichen Farbverhältnisse erhalten bleiben. |
| **Schattenkonvergenz** | Blendet dunkle Bereiche im wissenschaftlichen Modus stärker zum kanalweisen Stretch über. |
| **Lineare Expansion** | Fügt im wissenschaftlichen Modus eine lineare Expansion am unteren Ende hinzu. |

Numerische Felder akzeptieren keine Werte außerhalb ihrer angezeigten Bereiche.
Ein ungültiger Wert startet keine Vorschau und kann nicht übernommen werden.
Verlässt der Fokus ein solches Feld, begrenzt GUI3 den Wert auf die
nächstgelegene zulässige Grenze.

#### HMS-Werte übernehmen

**Übernehmen & Resume starten** ändert ausschließlich die bekannten Felder
unter `hypermetric_stretch` in der aktuell geladenen Resume-YAML. Andere
Konfigurationsabschnitte bleiben unverändert. Anschließend verwendet GUI3 den
normalen Resume-Mechanismus. Dieser:

- sichert die vorherige Run-Konfiguration,
- erstellt eine Config-Revision,
- startet den Runner mit `--from-phase HYPERMETRIC_STRETCH` und
- zeigt den neuen Job im Run Monitor an.

Die Vorschau selbst verändert weder `config.yaml` noch FITS-Artefakte. Ist kein
vollständiges PCC-RGB-Artefakt vorhanden, meldet die Vorschau einen Fehler und
es wird kein Resume gestartet.

### AutoBGE beim Resume konfigurieren

In der Phasenliste `BGE` wählen und links neben dem BGE-Badge auf
**BGE konfigurieren** klicken. Der Dialog verwendet `stacked_rgb_solve.fits`
und ersatzweise `stacked_rgb.fits` zusammen mit `canvas_mask.fits`. Ein bereits
BGE-korrigiertes Bild wird niemals erneut als Eingang verwendet.

Der Dialog bietet die Ansichten **Original**, **Korrigiert** und
**Hintergrund**. Ziehen verschiebt das Bild, das Mausrad zoomt und ein
Doppelklick passt das Bild an den Vorschaubereich an. Farbige Punkte markieren
die von AutoBGE verwendeten Samples.

Alle AutoBGE-Parameter besitzen Tooltips und erzwingen ihre zulässigen
Wertebereiche. Dazu gehören Sample-Anzahl, Polynomgrad, RBF-Glättung,
Downsample-Faktor, Patch-Größe und -Schätzer, Arbeitsraumtransformation,
Helligkeitsausschluss, Zufalls-Seed und Schutzprüfungen.

So werden echte dunkle Strukturen wie Dunkelnebel von der Hintergrundabtastung
ausgeschlossen:

1. **Ausschluss zeichnen** anklicken.
2. Mindestens drei Eckpunkte im Bild setzen.
3. Das Polygon mit einem Doppelklick schließen und die Vorschau neu berechnen.
4. **Ausschlüsse löschen** entfernt alle Polygone.

Ausschlüsse beeinflussen nur die Sample-Auswahl und löschen niemals Pixel der
Ausgabe. Sie werden als normalisierte Koordinaten unter
`bge.autobge.exclusion_polygons` gespeichert, sodass der Resume in voller
Auflösung dieselben Bereiche verwendet.

#### Manuelle Sample-Points setzen

Zusätzlich zu den automatischen Sample-Points können manuelle Punkte gesetzt
werden, um gezielt dunkle Hintergrundbereiche für die Modellierung zu
erzwingen:

1. **Punkte hinzufügen** anklicken. Der Cursor wechselt auf ein Fadenkreuz.
2. Auf die gewünschten Stellen im Bild klicken. Jeder Klick fügt einen Punkt
   hinzu. Punkte werden als weiße Kreise mit rotem Rand dargestellt.
3. Ein erneuter Klick auf **Punkte hinzufügen** oder ein Doppelklick beendet
   den Punktmodus.
4. **Punkte löschen** entfernt alle manuellen Punkte.

Manuelle Punkte werden immer in den Sample-Satz aufgenommen und umgehen die
zufällige Downselection. Sie werden als normalisierte Float-Koordinaten
`[0..1]` unter `bge.autobge.user_sample_points` in der YAML gespeichert und
sind damit auflösungsunabhängig. Beim Wiederöffnen des Dialogs oder bei einem
Resume werden gespeicherte Punkte automatisch geladen.

#### Guard-Ablehnungsgründe

Wenn die Schutzprüfungen (Guards) die Vorschau ablehnen, zeigt die
Statuszeile den konkreten Ablehnungsgrund zusammen mit einem
Lösungshinweis an. Typische Gründe sind:

| Grund | Bedeutung | Empfohlene Maßnahme |
|-------|-----------|---------------------|
| **Ebenheit verschlechtert** | Das Hintergrundmodell ist nach der Korrektur unebener als vorher | `poly_degree` verringern, `rbf_smooth` erhöhen, Ausschlusspolygone um Strukturen ziehen |
| **Hintergrund-Chroma verschlechtert** | Die Farbverteilung im Hintergrund hat sich verschlechtert | `rbf_smooth` erhöhen, `poly_degree` verringern, mehr manuelle Punkte auf dunklem Hintergrund setzen |
| **Steigung verschlechtert** | Der Gradient im Hintergrundmodell hat sich verschlechtert | Manuelle Punkte auf den dunklen Gradienten setzen, `num_sample_points` erhöhen, `rbf_smooth` verringern |

Zusätzlich wird unter dem Bild angezeigt, welche Kanäle (R, G, B) jeweils
abgelehnt wurden. Wenn `apply_guards` deaktiviert ist, kann die Vorschau
trotz Ablehnung übernommen werden — dies wird jedoch nicht empfohlen.

**Übernehmen & Resume starten** setzt `bge.method: autobge`, aktualisiert die
AutoBGE-Werte in der Resume-YAML und setzt den Run ab `BGE` fort.
**Zurücksetzen** stellt Parameter, Polygone und manuelle Punkte vom
Öffnungszeitpunkt wieder her. Preview-Berechnungen verändern weder FITS-Dateien
noch `config.yaml`.

---

## 5. Ergebnisse ansehen

### Ausgabedateien

Nach Abschluss liegen die Ergebnisse unter `<runs_dir>/<run_name>/`:

```
runs/<run_id>/
├── outputs/
│   ├── stacked.fits              # Lineares Summenbild
│   ├── reconstructed_L.fit       # MONO-Rekonstruktion
│   ├── stacked_rgb.fits          # OSC-RGB
│   ├── stacked_rgb_solve.fits    # Mit WCS gelöst
│   ├── stacked_rgb_bge.fits      # Nach BGE (vor PCC)
│   ├── stacked_rgb_pcc.fits      # Nach PCC
│   ├── stacked_rgb_hms.fits      # Nach HyperMetric Stretch (optional)
│   └── annotated_preview.jpg     # Beschriftete Vorschau: Objekte, Sterne, Bilddaten (braucht WCS)
├── artifacts/
│   ├── report.html               # Diagnosebericht (self-contained, inline SVG)
│   ├── stats.json                # Report-Zusammenfassung
│   ├── normalization.json
│   ├── global_registration.json
│   ├── bge.json
│   └── ...
├── logs/
│   └── run_events.jsonl          # Event-Timeline
└── config.yaml                   # Run-Snapshot der Konfiguration
```

### Diagnosebericht (report.html)

Über den Run Monitor oder die Run History kann ein HTML-Diagnosebericht generiert werden:

- **Run Monitor**: Button **Stats erstellen** klicken.
- **Run History**: Run auswählen und Report generieren.
- **Backend**: `POST /api/runs/<run_id>/stats`

Der Bericht enthält:
- Normalisierungs-/Hintergrund-Trends
- Globale Qualitätsverteilungen und Gewichte
- Registrierungs-Drift/CC/Rotation
- Tile- und Rekonstruktions-Heatmaps
- BGE-Diagnostik
- Validierungsmetriken (inkl. Tile-Pattern-Indikatoren)
- Pipeline-Zeitachse und Frame-Usage-Funnel

### Live Image Editor

Den **Live Editor** im Bereich **Letztes Bild** des Run Monitors öffnen oder auf die Bild-Preview klicken. Der Editor erzeugt und aktualisiert eine getrennte Arbeitsdatei `live_edit.fits`; das Quell-FITS bleibt unverändert.

Er bietet deterministische Bildoperationen, Live-Previews für Parameter, **Anwenden**/**Abbrechen**, Undo/Redo, Wiederholen, Vorher/Aktuell-Vergleich, PNG-/FITS-Export und daneben die Spalte des KI-Chats. Der vollständige Ablauf, die Speicherung, unterstützte Operationen und die Rolle der KI stehen im [Live-Image-Editor-Handbuch](guides/live_image_editor_de.md).

---

## 6. Astrometry und PCC einrichten

Astrometrie (Plate Solving) und PCC (Photometrische Farbkalibrierung) sind optionale Phasen, die externe Daten benötigen.

### ASTAP (für Astrometry / WCS Plate Solving)

1. **ASTAP installieren**: Binary von [https://www.hnsky.org/astap.htm](https://www.hnsky.org/astap.htm) herunterladen.
2. **Sterndatenbank herunterladen**: Mindestens D50 (für Deep-Sky) oder G18 (für Weitwinkel).
3. **In GUI3 einrichten**:
   - Tab **Tools → Sub-Tab Astrometry**
   - **ASTAP CLI**: Pfad zum `astap`-Binary (z.B. `/usr/local/bin/astap`)
   - **Star Database Dir**: Pfad zum Katalogverzeichnis (z.B. `/usr/local/share/astap`)
   - **Detect ASTAP** klicken, um die Installation zu prüfen.
   - Alternativ: **Install CLI** und **Download Catalog** direkt über die GUI.

> Die ASTAP-Kataloge können auch direkt über die GUI3 heruntergeladen werden (Tools → Astrometry → Download Catalog).
> Ein Katalog gilt erst als installiert, wenn er vollständig entpackt und sein Archiv gelöscht ist. Nach einem Abbruch
> setzt ein erneuter Download fort. Weiterleitungen werden nur auf https-Adressen befolgt. Eine Prüfsumme wird nicht
> geprüft: SourceForge veröffentlicht für diese Dateien nur MD5, keine SHA-256-Summe und keine Signatur.

### Lokaler Gaia-DR3-Katalog (für PCC und Astrometrie-Fallback)

1. **Katalogdaten**: Der Siril Gaia DR3 XP sampled catalog wird für die photometrische Farbkalibrierung benötigt und dient auch als Offline-Fallback für die Astrometrie.
2. **In GUI3 einrichten**:
   - Tab **Tools → Sub-Tab PCC**
   - **Catalog Dir**: Pfad zum Katalogverzeichnis (Standard: `~/.local/share/siril/siril_cat1_healpix8_xpsamp/`)
   - **Download Missing** klicken, um fehlende Katalog-Chunks herunterzuladen (48 Chunks, insgesamt ~2 GB).
   - Der Download erfolgt im Hintergrund mit Fortschrittsanzeige.

> Falls der Katalog bereits von [Siril](https://siril.org/) heruntergeladen wurde, kann derselbe Ordner wiederverwendet werden.

Falls ASTAP keine WCS liefert, führt Tile Compile den Fallback nativ aus; Siril
wird nicht gestartet und es findet keine Netzabfrage statt. Der Stack benötigt
`RA`, `DEC`, `FOCALLEN` sowie `XPIXSZ` oder `YPIXSZ`. Die erzeugte WCS ist
linear TAN/CD und enthält keine SIP-Verzerrungsterme.

3. **PCC-Parameter** (im Parameter Studio):
   - `pcc.source`: `auto` (empfohlen), `siril`, `vizier_gaia` oder `vizier_apass`
   - `pcc.mag_limit`: Grenzgröße für Sterne (Standard: 14.0)
   - `pcc.siril_catalog_dir`: Pfad zum Siril-Katalog (falls abweichend)

### Wenn Kataloge fehlen

Wenn ASTAP oder der lokale Gaia-Katalog nicht installiert sind:
- Die Kernrekonstruktion (Registrierung, Forward Drizzle, Multiband) funktioniert weiterhin.
- Astrometrie kann entweder einen erfolgreichen ASTAP-Solve oder den lokalen Gaia-Fallback verwenden; PCC benötigt den lokalen Gaia-Katalog (oder seine konfigurierte Online-Quelle).
- Eine Phase ohne verfügbaren passenden Löser/Katalog wird je nach Konfiguration als `skipped` markiert oder schlägt fehl.
- BGE (Background Gradient Extraction) funktioniert unabhängig von externen Katalogen.

---

## 7. Raw Stack (eigenständige Vorverarbeitung)

Der Sub-Tab **Raw Stack** (unter Tools) bietet ein separates lineares Preprocessing von FITS-Lights bis zum fertigen Stack, unabhängig vom Tile-Compile-Run-Studio.

Pipeline-Schritte:
1. Input Scan
2. Calibration (Bias/Dark/Flat)
3. CFA/Mono Prep
4. Reference Selection
5. Registration
6. Quality Analysis
7. Frame Filtering
8. Stacking (Sigma-Clip/Median/Winsor)
9. Astrometry (optional)
10. BGE (optional)
11. PCC (optional)
12. HyperMetric Stretch (optional)
13. Report

> Detaillierte Dokumentation: [docs/raw_stack_gui_de.md](raw_stack_gui_de.md)

---

## 8. Run History

Unter **Tab History → Sub-Tab Run History** können abgeschlossene Runs durchsucht werden:

- Liste aller Runs mit Status, Datum, Frame-Anzahl
- Run-Details einsehen (Konfiguration, Phasen-Status, Artefakte)
- Reports generieren
- Runs vergleichen
- Run-Verzeichnis im Dateimanager öffnen

---

## 9. KI & MCP

tile_compile hat eine eingebaute KI und einen MCP-Server. Beide sehen dasselbe
und dürfen dasselbe; was sie dürfen, legst du fest. Ohne KI arbeitet das
Programm unverändert.

### Rechte

Unter **Tab Tools → Sub-Tab KI & MCP** steht, was KI und MCP dürfen:

| Modus | Bedeutung |
| --- | --- |
| **aus** | Keine KI, kein MCP. Es geht keine Anfrage an einen Anbieter. |
| **lesen** (Vorgabe) | Die KI sieht Läufe, Logs, Config, Scan und Bilder und erklärt sie. Sie ändert nichts. |
| **schreiben** | Die KI darf zusätzlich Änderungen vorschlagen. Jede einzelne bestätigst du selbst. |

Die Umgebungsvariable `TILE_COMPILE_KI_MODUS` begrenzt den Modus von außen.
KI und MCP sind nur erreichbar, wenn das Programm auf diesem Rechner lauscht
(127.0.0.1).

### Anbieter und Key

Auf derselben Seite richtest du **Angebote** ein. Ein Angebot ist ein Zugang zu einem Anbieter: **Anthropic** oder **OpenAI-kompatibel**. OpenAI-kompatibel sind auch lokale Modellserver, zum Beispiel mit der Adresse `http://127.0.0.1:11434/v1`; ein solches Angebot kann ohne Key arbeiten. Unter **Womit das Chatfenster arbeitet** wählst du Angebot und Modell.

Den Key trägst du je Angebot ein (**Key setzen**). Er liegt dann in einer Datei deines Benutzerkontos und gilt nur für die Adresse dieses Angebots; die Seite zeigt nur, ob einer vorhanden ist. Statt ihn einzutragen, kannst du ihn dem Programm in der Umgebung mitgeben: `ANTHROPIC_API_KEY` für ein Anthropic-Angebot oder `TILE_COMPILE_KI_<NAME>_KEY` für ein beliebiges Angebot (`<NAME>` ist die Kennung des Angebots in Großbuchstaben). Eine gesetzte Variable hat Vorrang.

**Verbindung prüfen** schickt eine kurze Probe. Unter **Kosten** stehen die Preise je Modell, der Verbrauch des Monats und ein optionales Monatsbudget; ist das Budget erreicht, antwortet die KI nicht mehr.

Die Karte **PI-Speicherort** auf derselben Seite legt den Ordner fest, in dem PI-Memories, Run-Lerndaten, die Gespräche der KI und das Verbrauchsprotokoll liegen.

Anfragen an einen Anbieter kosten Geld und schicken die Inhalte, auf die sich
die Frage bezieht (Logzeilen, Config, verkleinerte Bilder), an diesen Anbieter.
Ohne nutzbares Angebot antwortet das Programm selbst mit dem, was es zu einer Stelle weiß.

### Chatfenster

Der Knopf **KI** in der Kopfzeile oder **Alt+K** öffnet das Chatfenster. Es
bleibt beim Wechsel der Seiten offen. Die KI zeigt, welche Werkzeuge sie
aufruft; ein Klick auf einen Aufruf zeigt die Einzelheiten. Frühere Gespräche
stehen in der Liste des Fensters und lassen sich durchsuchen und löschen.

### Auf eine Stelle zeigen

Der Knopf **Zeigen** oder **Alt+Z** schaltet das Zeige-Werkzeug ein (Escape
schaltet es aus). Ein Klick auf einen Parameter, einen Lauf, eine Phase, eine
Logzeile, ein Artefakt, das Lauf-Bild oder einen Scan-Wert öffnet ein kleines
Fenster mit Fragen zu genau dieser Stelle. Der Klick bedient die Stelle dabei
nicht. **Im Chat fortsetzen** nimmt die Stelle in das Chatfenster mit.

### Vorschläge bestätigen (Modus schreiben)

Will die KI etwas ändern, erscheint im Chat eine **Karte**. Sie zeigt, was
geschehen soll: bei einer Config-Änderung den Unterschied Zeile für Zeile, bei
einem Lauf, was gestartet, fortgesetzt oder gestoppt wird, beim Live Editor,
welche Datei geschrieben wird.

- **Anwenden** führt genau diese Aktion einmal aus. Das Ergebnis steht danach
  in der Karte.
- **Verwerfen** schließt die Karte ohne Wirkung.
- Eine Karte gilt 30 Minuten. Sie gilt auch nicht mehr, wenn sich ihr Ziel
  inzwischen geändert hat (die Config wurde anders gespeichert, der Lauf hat
  einen anderen Status, das Bild im Live Editor wurde weiter bearbeitet) oder
  wenn du den Modus auf lesen oder aus gestellt hast. Dann sagt die Karte das
  und es geschieht nichts.

Die KI kann eine Karte nicht selbst bestätigen. Bearbeitungsschritte im Live
Editor (heller, Kontrast, Rückgängig) wirken ohne Karte, weil sie sich
zurücknehmen lassen; der Export einer Datei braucht eine Karte.

Config-Revisionen und Läufe, die so entstanden sind, tragen die Herkunft `ki`
oder `mcp`.

### Einen eigenen KI-Client über MCP verbinden

Ein MCP-Client auf demselben Rechner (zum Beispiel Claude Code) bekommt
dieselben Werkzeuge wie das Chatfenster. Die Seite **KI & MCP** zeigt die
Adresse und einen fertigen Befehl zum Kopieren, für Claude Code etwa:

```bash
claude mcp add --transport http tile-compile http://127.0.0.1:8080/mcp
```

Für Clients, die nur ein lokales Programm starten können (stdio), liegt im
Paket die Brücke `tile_compile_mcp` neben dem Backend
(`web_backend_cpp/build/tile_compile_mcp`):

```bash
claude mcp add tile-compile -- /pfad/zu/web_backend_cpp/build/tile_compile_mcp --port 8080
```

Die Brücke reicht nur weiter. Sie startet kein tile_compile; läuft das
Programm nicht, meldet sie das dem Client. Verlangt der Betrieb ein Token
(Docker), liest sie es aus der Umgebungsvariablen `TILE_COMPILE_MCP_TOKEN`.

Im Modus schreiben wirkt auch über MCP nichts sofort: Der erste Aufruf eines
Werkzeugs, das etwas ändert, liefert eine Vorschau, die dir der Client zeigt.
Erst wenn du zustimmst, löst der Client sie mit einem zweiten Aufruf ein. Für
Vorschau und Einlösung gelten dieselben Regeln wie für eine Karte.

Der Server bringt vier Vorlagen (Prompts) mit: `config_fuer_scan`,
`lauf_analysieren`, `fehler_erklaeren` und `parameter_erklaeren`.

### Protokoll

Jeder Werkzeugaufruf der KI und über MCP wird auf diesem Rechner
mitgeschrieben: welches Werkzeug, wann, auf welchem Weg, mit welchem Ergebnis,
und bei einer Änderung, zu welcher Vorschau sie gehört. Keys stehen nicht
darin.

### Nach dem Update: alte KI-Daten

Die frühere KI-Integration (der Node-Sidecar `agent_service`, die Karte „AI & API“, die Ansicht „AI Empfehlung“, die KI-Analyse nach dem Run, Jev, der Run-Chat) ist entfernt. Node.js wird zum Betrieb nicht mehr gebraucht.

Beim ersten Start nach dem Update löscht das Backend die alten PI- und KI-Daten:

- die alte PI-Datenbank `pi_store_v2.sqlite` (jede Version unter 10) und, zusammen mit ihr, was sonst im PI-Speicherordner liegt (Live-Editor-Sitzungen, Timeline-Presets, Backups). Die neue Datenbank beginnt leer; es wird nichts übernommen.
- im PI-Speicherordner die Ordner `context_chat/`, `run_chat/` und `pi_decisions/`, die Dateien des entfernten Jev (`jev_decisions_settings.json` mit dem Jev-Key, `jev_decisions.log`), `pi_agent_traffic.log`, `memories.jsonl` und `shadow_predictions.jsonl`,
- `ai_scan_config.json` und den Ordner `.ai_analyses/` im Laufzeitverzeichnis des Backends, dazu `.tile_compile/pi_model_capabilities.json` im Projektverzeichnis,
- in jedem Run-Ordner `artifacts/pi_run_chat_history.json` und `artifacts/pi_outcome_recorded.json`,
- die alten Einträge der Oberfläche in `ui_state.json` und im Speicher des Browsers.

Es bleiben: `scan_metrics_cache/`, alle übrigen Dateien der Run-Ordner (Bilder, Caches, Provenienz, Messwerte), `ki_gespraeche/` und `ki_verbrauch.jsonl`.

Was gelöscht wurde und was liegen blieb, steht im Log des Backends (Zeilen mit `[KI Altbestand]`) und unter `GET /api/ki/altbestand`.

Alte Keys löscht das Programm nicht überall. Von Hand entfernen kannst du:

- in `~/.pi/agent/auth.json` die Einträge, die du früher auf der Karte „AI & API“ gespeichert hast. Die Datei gehört dem pi-Agenten; andere pi-Programme auf dem Rechner benutzen sie mit.
- in der `.env` im Projektverzeichnis die Anbieter-Variablen, die nur der entfernte Sidecar las (zum Beispiel `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, `GEMINI_API_KEY`), und seine Einstellungen (`AI_SCAN_*`, `AI_AGENT_*`). `ANTHROPIC_API_KEY` wird weiter gelesen, wenn die Variable in der Umgebung des Backends gesetzt ist.

Die neue KI liest weder `~/.pi/agent/auth.json` noch die alten Anbieter-Variablen.

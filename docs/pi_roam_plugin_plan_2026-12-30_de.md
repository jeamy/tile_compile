# Plan: tile_compile als Pi-Roam-Plugin

**Stand:** umgesetzt; das Plugin liegt unter <https://github.com/jeamy/pi-roam-tile-compile>. Der Text darunter ist der Plan vom 30.12.2026,
Angaben wie „in Arbeit“ gelten für diesen Tag.  
**Mockup:** `docs/mockups/pi_roam_plugin_mockup.html` (interaktiv, startet und speichert nichts; Beispielbild künstlich)

## 1. Ziel

Ein Pi-Roam-Plugin bildet die Oberfläche von `web_frontend_v3` als Arbeitstisch mit verbundenen Tiles ab.
Es läuft neben der bestehenden Oberfläche und benutzt dasselbe Backend auf `http://127.0.0.1:8080`.

- `web_frontend_v3` und die Pipeline bleiben unverändert.
- Das Plugin startet kein Backend. Ist keins erreichbar, zeigt der Tisch das an und versucht es weiter.
- Das Plugin bekommt ein eigenes Git-Repo mit eigener Version, öffentlich unter <https://github.com/jeamy/pi-roam-tile-compile>.

## 2. Bedienung

Der Tisch ist eine freie Fläche: verschieben, zoomen, Tiles anordnen, einklappen und groß öffnen. Jede Verbindung
hat eine Farbe nach dem, was sie trägt. Ein Klick darauf zeigt, was zuletzt übergeben wurde.

| Tile | Inhalt | Heute in v3 | Backend |
| --- | --- | --- | --- |
| Lights | Ordner, Muster, Objekt, Farbmodus, Scan-Ergebnis, bei MONO die Filter-Queue | Input & Scan | `/api/scan*`, `/api/jobs/<id>`, `/api/fs/*` |
| Kalibrierung | Bias, Dark, Flat als Ordner oder Master, Abgleich mit den Lights | Kalibrierung | Config-Block `calibration` |
| Parameter | Suche, wichtige Werte, Situationen, Vorschläge, Hilfe, Versionen, Presets | Parameter | `/api/config/*` |
| Run-Monitor | Start, Stop, Phasen, Protokoll, Fortsetzen, BGE- und HMS-Vorschau | Run Monitor | `/api/runs/*`, `/api/ws/runs/<id>` |
| Live-Editor | Bild, Regler, Befehle, Schritte, Vorher/Nachher, Export | Live Image Editor | `/api/pi/live-image-chat/*` |
| Statistik | Verlauf je Frame, Auswahl Raw/Uniform/Multiband, Phasendauer, Vergleich | Stats, Report | `/api/runs/<id>/artifacts/view`, `/stats` |
| Läufe | Liste, öffnen, für den Vergleich auswählen | Run History | `/api/runs` |
| Werkzeuge | Astrometrie, PCC, Raw Stack | Tools | `/api/tools/*` |
| Agent | Fragen zum Lauf, Vorschläge | KI-Chat | Pi-Sitzung, Lesewerkzeuge über `/mcp` |

Auf dem Handy stehen dieselben Tiles untereinander in der Reihenfolge des Ablaufs. Die freie Fläche gibt es dort nicht.

### Was über die Verbindungen läuft

| Von | Nach | Inhalt | Wirkung |
| --- | --- | --- | --- |
| Lights | Kalibrierung | Belichtung, Gain, Bayer-Muster, Bildgröße | Abgleich; fehlende Angaben werden genannt, nicht geraten |
| Lights | Parameter | Farbmodus, Anzahl, Belichtung | Grundlage der Vorschläge |
| Kalibrierung | Parameter | `calibration.*` | beide bearbeiten denselben Entwurf |
| Parameter | Run-Monitor | Config-Entwurf | Abweichung vom gezeigten Lauf wird sichtbar, die Linie gestrichelt |
| Run-Monitor | Live-Editor | Ergebnisbild | wird angeboten; offene Schritte bleiben |
| Run-Monitor | Statistik | Messwerte | füllen sich, sobald eine Phase ihre Datei schreibt |
| Werkzeuge | Live-Editor | gelöstes oder farbkalibriertes Bild | lässt sich öffnen |
| Läufe | Statistik | Auswahl | bestimmt den Vergleich |
| Agent | Parameter | Vorschlag | wartet auf einen Klick |

Regel: Eine Verbindung darf Anzeigen und Vorschläge auslösen. Sie startet nie einen Lauf und speichert nie eine Config.

In der ersten Version sind die Verbindungen fest. Frei ziehbare lohnen sich erst, wenn es mehrere Tiles einer Art
gibt, zum Beispiel zwei Parametersätze für denselben Lichtordner.

### Parameter-Tile

Das Schema hat 322 Parameter. Alle haben schon einen Standardwert, eine Kurzhilfe und eine ausführliche Erklärung
auf Deutsch in `web_frontend_v3/i18n/de.json`. Das Plugin übernimmt diese Texte und schreibt keine zweiten.

- **Klein:** sechs wichtige Werte, Suche und Situationen. Die Kurzhilfe steht direkt am gewählten Wert.
- **Groß:** Gruppen, Liste und Hilfe nebeneinander. Die Suche findet Name, Pfad und Hilfetext.
- **Eingabe nach Typ:** Schalter, Auswahl, Zahl mit den Grenzen aus dem Schema, Pfadauswahl.
- **Vorschläge nennen ihre Quelle:** Standard, letzter Lauf, Situation, Preset, Abgleich mit den Lights, Agent.
- Ein Vorschlag ist nie schon übernommen. Offene Änderungen sind einzeln und gesammelt rücknehmbar.

Die sechs wichtigen Werte im Mockup sind meine Auswahl und noch zu bestätigen.

## 3. Aufbau

```mermaid
flowchart LR
  B["Browser: Tisch und Tiles"] <-->|"Pi-Roam-Verbindung"| S["Plugin-Server"]
  B <-->|"Bilder über Plugin-Route"| S
  A["Agent der Sitzung"] --> S
  S <-->|"HTTP, WebSocket, MCP"| T["tile_compile_web_backend :8080"]
  V["web_frontend_v3"] <--> T
```

Der Browser spricht nie selbst mit Port 8080. Vom Handy oder einem anderen Rechner aus wäre `127.0.0.1` das falsche
Gerät, und auf einer HTTPS-Seite würde der Browser den HTTP-Aufruf blockieren.

| Datei | Aufgabe |
| --- | --- |
| `contract.ts` | Tisch als eigene Dingart, Zustand, Methoden, Rechte |
| `store.ts` | Anordnung, Config-Entwurf, Auswahl des Laufs |
| `backend/` | typisierter Zugriff auf HTTP, WebSocket und MCP |
| `flow.ts` | reine Regeln: was eine Änderung bei welchem Tile auslöst |
| `server.ts` | Methoden, Bildroute, eine geteilte Laufverbindung je Tisch |
| `worker.ts` | Werkzeuge für Agenten |
| `web.tsx`, `grid/`, `tiles/` | Fläche, Linien und je ein Ordner pro Tile |

- **Kurowire ist nur die Vorlage** für die Bedienung. Das Plugin läuft eigenständig und setzt Kurowire nicht voraus.
  Übernommener Code (MIT) bekommt einen Lizenzhinweis.
- **Kein allgemeiner Proxy:** Nur einzeln benannte Aufrufe sind erreichbar. Die Backend-Adresse ändert nur ein Besitzer des Pi.
- **Bilder** laufen über eine Plugin-Route mit derselben Rechteprüfung wie der Tisch.

### Rechte

| Recht | Umfang |
| --- | --- |
| Lesen | Tisch, Läufe, Bilder, Statistik |
| Bearbeiten | Entwurf, Scan, Config speichern, Live-Editor |
| Läufe steuern | Start, Stop, Fortsetzen, Werkzeugläufe |
| Verwalten | Ordner freigeben, Lauf löschen |
| Besitzer des Pi | Backend-Adresse |

Agenten lesen und legen Vorschläge ab. Start, Fortsetzen, Stop und Löschen brauchen jedes Mal die Bestätigung einer
Person. Das entspricht der Regel in `AGENTS.md`.

## 4. Zwei Oberflächen zugleich

Das ist der heikelste Teil. Geprüft am Code von heute:

| Lage | Befund | Lösung im Plugin |
| --- | --- | --- |
| Beide speichern die Config | `/api/config/save` prüft auf Wunsch `expected_source_sha256` und antwortet mit 409 `CONFIG_SOURCE_CHANGED` | immer mitschicken; bei 409 beide Stände zeigen. `/api/config/patch` mit `persist` hat diese Prüfung nicht und wird nicht zum Speichern benutzt |
| v3 speichert ohne Prüfung | v3 kann einen Stand des Plugins überschreiben | das Backend legt beim Speichern eine Version an; das Plugin meldet die fremde Änderung |
| Ungespeicherte Entwürfe | v3 hält sie im `localStorage` des Browsers | nicht übertragbar; geteilt wird nur, was gespeichert ist |
| Aktueller Lauf | gilt im Backend für alle | das Plugin merkt sich seinen Lauf selbst und nennt immer Kennung und Ordner |
| Letzter Scan | `/api/scan/latest` gilt für alle | Ergebnis nur übernehmen, wenn es zum eigenen Scan-Job gehört |
| Lauf in v3 gestartet | – | erscheint im Tile „Läufe“ und lässt sich öffnen |

Weitere Punkte:

- `phase-list.js` nennt 15 Phasen. Der M66-Lauf vom 27.12. meldet zusätzlich `STACKING` zwischen `MULTIBAND` und
  `ASTROMETRY`. Das Plugin zeigt auch Phasen, die es nicht kennt.
- `GET /api/runs/<id>/status` schreibt bei fertigen Läufen: Es legt `artifacts/pi_outcome_recorded.json` an und kann die
  Lernhistorie ergänzen. Das Plugin benutzt die Route deshalb nicht und liest den Status über den Lauf-WebSocket.
- Fortsetzen geht ab `GLOBAL_QUALITY`, `FORWARD_DRIZZLE`, `ASTROMETRY`, `BGE`, `PCC` und `HYPERMETRIC_STRETCH`. Ob es
  für einen Lauf wirklich geht, entscheidet das Backend.
- `/mcp` ist nur über Loopback offen oder im Container mit Token. Ist es zu, fehlen die Lesewerkzeuge des Agenten,
  der Rest läuft.

## 5. Umsetzung in Schritten

Jeder Schritt ist für sich nutzbar und wird abgenommen, bevor der nächste beginnt.

| Schritt | Umfang | Hängt ab von | Fertig, wenn |
| --- | --- | --- | --- |
| 1. Grundgerüst | Repo, Dingart, Rechte, Backend-Adapter, Zustand „nicht erreichbar“ | – | Tests gegen ein nachgestelltes Backend laufen; der Browser ruft Port 8080 nie auf |
| 2. Tisch, nur lesend | Fläche, Linien, Läufe, Run-Monitor, Statistik | 1 | ein in v3 gestarteter Lauf zeigt dieselben Phasen, auch nach dem Neuladen |
| 3. Eingabe | Lights, Kalibrierung, Parameter, Speichern | 2 | alle 322 Parameter sind bearbeitbar; der 409-Fall verliert nichts |
| 4. Läufe steuern | Start, Stop, Fortsetzen, MONO-Queue, BGE- und HMS-Vorschau | 3 | Start-Anfrage entspricht der von v3; Doppelklick startet nur einmal |
| 5. Live-Editor | Bild, Befehle, Schritte, Zuschneiden, Kurven, Export | 2 | gleiche Schritte ergeben dasselbe Bild wie in v3 |
| 6. Werkzeuge | Astrometrie, PCC, Raw Stack | 4 | jede Funktion der v3-Seiten ist erreichbar oder hier als ausgelassen vermerkt |
| 7. Agent | Lesen, Vorschläge, Start mit Bestätigung | 4 | ohne Klick ändert sich weder Config noch Lauf |
| 8. Abschluss | Handy, Tastatur, Deutsch und Englisch, README | 5 bis 7 | Abgleichsliste mit v3 vollständig |

### Auswertung nach dem Lauf (beauftragt am 30.12.2026)

Mockup: `docs/mockups/pi_roam_plugin_auswertung_mockup.html`. Der HTML-Bericht des Backends entsteht aus JSON-Dateien,
die nach dem Lauf schon da sind. Das Plugin liest sie direkt und zeigt die Auswertung von selbst, sobald der Lauf
endet, ohne etwas in den Laufordner zu schreiben.

- **Zusammenfassung:** Ergebnisbild, Kennzahlen gegen einen Vergleichslauf, Prüfpunkte mit Messwert und Schwelle.
- **Frame-Metriken:** alle Kurven mit gemeinsamem Zeiger; aussortierte Frames markiert, mit Grund.
- **Pipeline-Phasen:** je Phase Dauer und Ergebnis, dazu Zahl und Grund aussortierter Frames.
- **Sprache:** sachliche, technische Titel mit Größe, Wert und Einheit. Keine wertenden oder erzählenden Überschriften.
- **HTML-Bericht** nur auf Klick: `POST /api/runs/<id>/stats` schreibt `report.html` und `stats.json` und ergänzt die
  Lernhistorie.
- **Berichtigung zum Mockup:** Das Gewicht im Ergebnis ist `g_eff` aus `source_quality_plan.json`, nicht `global_weight`.
  Die 119 Frames fielen weg, weil Sterne ihre vorhergesagte Lage nicht bestätigten (111 nicht messbar, 8 über dem
  Grenzwert). Die CC-Ablehnung in der Registrierung ist nicht der Ausschlussgrund.
- **Prüfpunkte, „prüfen“ ab:** aussortierte Frames über 10 %; Sterne im PCC-Fit (`stars_matched`) unter dem Standard von `pcc.min_stars` (10);
  PCC-Residuum über dem Standard von `pcc.max_residual_rms` (0,35); verwendete Frames mit FWHM über dem 1,5-Fachen des
  Laufmedians mit mehr als 1 % des Gewichts; Phasen mit Fehler oder Abbruch.
- **Messgrenze der FWHM:** `global_metrics.json` enthält nahe 14,26 px keine Sternbreite, sondern den Wert eines 21 px
  breiten Ausschnitts ohne Sternprofil. Solche Frames werden gekennzeichnet; liegt der Laufmedian dort, ist die Messung
  nicht aussagekräftig. Grundlage der Grenzwerte: 187 Läufe mit 11 Objekten.
- Prüfpunkte folgen festen Regeln mit genannten Grenzwerten. Eine Ursache wird nur genannt, wenn sie in den Daten steht.

### Fortsetzen (beauftragt am 30.12.2026, Teil von Schritt 4)

Statt YAML zu bearbeiten, geht man von den geänderten Parametern aus. Das Plugin leitet ab, ab welcher Phase sie wirken.

- **Einstieg:** Klick auf eine Phase im Run-Monitor oder „Auf diesen Lauf anwenden“ im Parameter-Tile.
- **Grundlage ist die Config des Laufs**, nicht die gemeinsame Config. Übernommen werden nur ausgewählte Änderungen.
- **Vor dem Start sichtbar:** Phasen, die neu laufen und die erhalten bleiben; wirksame und wirkungslose Änderungen;
  Dateien, die ersetzt werden; Ergebnis der Prüfung durch das Backend (`dry_run`, schreibt nichts).
- **Ausgelöst wird nur per Klick mit Bestätigung.** Das Backend verhindert zwei gleichzeitige Fortsetzungen eines Laufs
  nicht, deshalb prüft das Plugin vorher Jobs und Laufstatus und sperrt den Knopf.

### Voller Funktionsumfang (Vorgabe vom 30.12.2026)

Das Plugin soll alle Funktionen von `web_frontend_v3` haben. Stand:

| Funktion | Stand |
| --- | --- |
| Lights, Scan, Kalibrierung, Parameter, Speichern, Presets | fertig (0.2.0) |
| Run-Monitor, Protokoll mit Abbruchgrund, Statistik, Vergleich | fertig (0.3.x) |
| Fortsetzen, Stoppen | in Arbeit |
| Neuen Lauf starten, MONO-Queue, Lauf löschen, HTML-Bericht erzeugen, Ordner freigeben | in Arbeit |
| Live-Editor | in Arbeit |
| BGE- und HMS-Vorschau | nach Fortsetzen |
| Astrometrie, PCC, Raw Stack mit Katalogen und Downloads | danach |
| Config-Versionen | offen: Das Backend liefert den Text alter Versionen nicht |
| KI-Chat mit Modellauswahl, Bezügen, Vorschlagskarten und Kosten; Lernhistorie | in Arbeit, über die KI-Schicht des Backends |

**Risiken nach Gewicht:** Schritt 4 startet echte Läufe und ist am folgenreichsten. Schritt 5 hat die meiste
Bedienlogik (`live-image-viewer.js` hat 1842 Zeilen). Schritt 3 hängt am Schema: Eine Änderung dort darf das Plugin
nicht brechen, deshalb lädt es Schema und Werte zur Laufzeit.

**Hilfetexte:** Das Backend liefert die v3-Dateien unter `/ui/`. Das Plugin liest die Texte dort zur Laufzeit und
kopiert sie nicht, weil tile_compile unter GPL-3 steht und das Plugin unter MIT. Fehlen sie, zeigt es die Beschreibung
aus dem Schema.

**Prüfung:** Server- und Komponententests des Plugins, dazu Browsertests am Rechner und in Handybreite. Tests
benutzen ein nachgestelltes Backend. Ein echter Lauf wird nur auf ausdrücklichen Auftrag gestartet.

## 6. Entscheidungen

- **Aufbau:** eigener Tisch, unabhängig von Kurowire (30.12.2026).
- **Repo:** auf GitHub öffentlich (30.12.2026).
- **Mockup:** abgenommen (30.12.2026).
- **KI:** Der KI-Chat des Backends wird eingebunden, verknüpft mit Config, Statistik und Ergebnissen (30.12.2026).
- Weil das Repo öffentlich ist, enthält es keine lokalen Pfade, Aufnahmen oder Laufdaten. Tests benutzen erfundene Daten.

## 7. Zum Mockup

Phasendauern, Frame-Verläufe, Parameterwerte, Hilfetexte und der Vergleich stammen aus zwei M66-Läufen vom 26. und
27.12.2026 und aus dem Repo. Simuliert sind der Laufablauf und die Bildregler. Der Editor rechnet im Plugin über das
Backend, nicht im Browser.

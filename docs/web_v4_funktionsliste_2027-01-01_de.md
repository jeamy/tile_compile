# Web v4: Funktionsliste v3 gegen Plugin

Stand 01.01.2027, gehört zu Phase 0 des [Plans für Web v4](web_v4_plan_2027-01-01_de.md). Verglichen am Quelltext:

| | Stand | Pfade in diesem Dokument beginnen bei |
|---|---|---|
| v3 | tile_compile `8bf456b2` | `web_frontend_v3/js/` |
| Plugin | `pi-roam-tile-compile` 0.6.6, `2ff4e85` | Wurzel des Plugins |
| Backend | tile_compile `8bf456b2` | `web_backend_cpp/src/` |

Wie gelesen wurde:

- Jede Angabe stammt aus dem Quelltext, die Zeilen sind nach dem Schreiben noch einmal gegen ihn geprüft. Folgerungen, die niemand ausprobiert hat, stehen mit „vermutlich“ da.
- „fehlt“ heißt: weder die Funktion noch der Aufruf der zugehörigen Route kommt im Quelltext vor.
- Am laufenden Backend wurden nur lesende Anfragen gestellt. Die Oberflächen selbst wurden nicht durchgeklickt.
- Die Zeilennummern gelten für die genannten Stände.

**Zahlen:** 159 Kombinationen aus Methode und Pfad im Backend (ohne die Auslieferung der Dateien). v3 benutzt 96 davon, das Plugin 83, keine der beiden Oberflächen 53. Die vollständige Zuordnung steht in [Abschnitt 5](#5-alle-routen).

## 1. Was v3 kann und das Plugin nicht

### 1.1 Übernehmen

| Nr. | Funktion | in v3 | im Plugin | Grund |
|---|---|---|---|---|
| L1 | **Ältere Config-Versionen** ansehen und zurückholen (gemeinsame Config) | `pages/parameter.js:60`, `pages/parameter.js:972` | fehlt, bewusst: `backend/config.ts:4` | In v3 der einzige Weg zurück nach einem falschen Speichern. Nicht wie v3 sofort in die Datei schreiben, sondern als Änderungen in den Entwurf laden. Braucht den Text alter Versionen vom Backend (Plan, Abschnitt 5, Punkt 7) |
| L2 | **Config-Versionen eines Laufs** beim Fortsetzen laden | `pages/run-monitor.js:91`, `pages/run-monitor.js:1262` | fehlt | Nach mehreren Fortsetzungen die Werte eines früheren Versuchs wiederholen. Den Text liefert das Backend schon heute (`routes/runs_routes.cpp:1994`) |
| L3 | **Config unter eigenem Namen speichern** | `pages/parameter.js:688` | fehlt; Vorlagen lassen sich nur laden (`tiles/parameters.tsx:323`) | Ohne das gibt es keine eigenen Vorlagen. In v4 als „Als Vorlage speichern“ im Ordner der Vorlagen, vorhandener Name nur nach Rückfrage |
| L4 | **Alles auf Vorgaben zurücksetzen** | `pages/parameter.js:891` | fehlt; nur je Parameter (`tiles/param.tsx:143`) | Sauberer Neuanfang. Als Änderungen in den Entwurf, mit „vorher → nachher“. In v3 vermutlich fehlerhaft, siehe 1.4 |
| L5 | **Ausschlussflächen und Messpunkte zeichnen** in der BGE-Vorschau | `components/bge-preview.js:660`, `components/bge-preview.js:715` | fehlt; vorhandene Listen aus der Config werden nur verwendet (`preview/params.ts:55`) | Große Nebel ausschließen geht sonst nur, indem man Koordinaten als Text eintippt |
| L6 | **Histogramm je Farbkanal** in BGE- und HMS-Vorschau | `components/bge-preview.js:305`, `components/hms-preview.js:135` | fehlt | Abgeschnittene Tiefen und Lichter sieht man dort zuerst. Lässt sich im Browser aus dem Vorschaubild rechnen, kein Backend nötig; auch im Live-Editor nützlich |
| L7 | **Liste der gescannten Frames** mit Kamera, Belichtung, Gain, Temperatur | `components/scan-result-card.js:63` | fehlt; nur Spannweiten (`tiles/lights.tsx:337`) | Zeigt, welcher Frame aus der Reihe fällt. Die Daten kommen schon mit dem Scan |
| L8 | **Protokoll Zeile für Zeile** und als Datei sichern | `components/log-viewer.js:23`, `components/log-viewer.js:167` | teilweise: Fehler und Warnungen gruppiert, Verlauf, Suche, einzelnes Ereignis roh (`tiles/protocol.tsx:92`, `tiles/protocol.tsx:380`); Gesamtansicht und Sichern fehlen | Für Fehlerberichte braucht man das Protokoll als Datei. Stufenfilter und Pause von v3 ersetzt das Plugin durch Reiter und Mitlaufen nur am Listenende |
| L9 | **Dateien eines Laufs** auflisten und öffnen | `pages/run-history.js:236` | fehlt; gelesen wird die Liste nur intern (`feed.ts:839`) | Zugang zu allen Ergebnissen und Messdateien; am Telefon der einzige. Ersetzt auch das Live-Dashboard und das Öffnen des Ordners |
| L10 | **Frühere Bearbeitungsstände löschen** (`live_edit.fits.<Zeit>.old`) | `components/live-image-viewer.js:687`, `components/live-image-viewer.js:718` | fehlt; zeigt nur Anzahl und Größe (`editor/large.tsx:200`) | Jede Datei ist so groß wie das Ergebnis, sie sammeln sich unbemerkt an |
| L11 | **KI im Live-Editor fragen**: zum Bild, zu einem Schritt, zu einem Befehl | `components/live-image-viewer.js:575`, `components/live-image-viewer.js:594`, `ki/chat.js:94` | vorbereitet, aber ohne Knopf: `ai/subjects.ts:25` | Der Bezug ist im Plugin schon gebaut. Offen ist nur, ob die KI auch Befehle auslösen darf (Frage 3) |
| L12 | **KI-Karte „Bild exportieren“** ausführen | `ki/strom.js:90` | gesperrt, nur verwerfen: `ai/acting.ts:54` | Wie bei Start, Fortsetzen und Stoppen: Karte öffnet den eigenen Export mit Rückfrage |
| L13 | **KI zu Scan-Werten, beliebigen Dateien und Archiveinträgen** fragen, dazu fertige Fragen je Stelle | `components/scan-result-card.js:7`, `pages/run-history.js:233`, `components/run-learning-archive.js:127`, `ki/zeigen.js:74` | fehlt; „KI fragen“ gibt es bei Parameter, Entwurf, Prüfung, Frame, Phase, Protokolleintrag, Vergleich und Ergebnisbild (`ai/tile.tsx:217`) | Kleine Ergänzung an vorhandenen Knöpfen; fertige Fragen sparen am Telefon das Tippen |
| L14 | **KI-Chat neben jeder Ansicht**, jederzeit auf- und zuklappbar | `ki/chat.js:216`, `main.js:151` | fehlt; das Gespräch ist eine eigene Großansicht (`ai/tile.tsx:123`) | Am Rechner sieht man sonst nie Antwort und Parameter zugleich. Am Telefon reicht der eigene Schritt |
| L15 | **Zeile der Warteschlange abschalten**, ohne sie zu löschen | `components/queue-editor.js:110` | fehlt; nur alle oder genau ein Filter (`tiles/launch.tsx:227`) | Häufiger Fall: ein Filter ist fertig, zwei sollen noch laufen |
| L16 | **Herkunft eines Laufs**: von der KI oder über MCP ausgelöst, mit Liste der Aktionen | `pages/run-history.js:157`, `pages/run-history.js:166` | fehlt | Man muss sehen können, was die KI angestoßen hat. Das Feld `ki_herkunft` steht schon in der Liste der Läufe |
| L17 | **Bericht jedes der beiden verglichenen Läufe** öffnen, Status beider nebeneinander | `pages/run-history.js:520`, `pages/run-history.js:488` | fehlt; Bericht nur für den gezeigten Lauf (`tiles/statistics.tsx:279`) | Zwei Knöpfe und eine Zeile in der Tabelle |
| L18 | **Lernarchiv:** verschobenen Lauf neu verknüpfen, bekannte Pfade, Schnappschuss als Datei, Vorschaubild | `components/run-learning-archive.js:142`, `components/run-learning-archive.js:200`, `components/run-learning-archive.js:37`, `components/run-learning-archive.js:175` | fehlt; Liste, Schnappschüsse und Ausschluss sind da (`ai/learning.tsx:15`) | Nach dem Verschieben eines Laufordners ist die Verknüpfung sonst nur über die API zu reparieren |
| L19 | **PI-Speicherort** anzeigen und setzen | `pages/ki-mcp.js:36` | fehlt | Nur hier einstellbar. In v4 nur am eigenen Rechner (Plan, Abschnitt 6) |
| L20 | **MCP-Anschluss:** Adresse, fertiger Befehl zum Kopieren, Hinweis auf Token, Warnung bei Schreibrecht ohne Token | `pages/ki-mcp.js:396` | fehlt | Eigene KI-Clients lassen sich sonst nur mit Blick ins Handbuch anschließen. Gehört in die Einstellungen von v4, im Plugin entbehrlich |
| L21 | **Raw Stack vom Backend prüfen lassen**, bevor er startet | `pages/raw-stack.js:111`, `utils/raw-stack-start.js:54` | fehlt; das Plugin prüft nach eigenen Regeln (`tools/plan.ts:44`) | Die Prüfung des Backends kennt die Regeln des Runners, zum Beispiel Angaben, die sich nicht auswirken |
| L22 | **Sprache und Hell/Dunkel** umschalten | `components/header.js:38`, `components/header.js:60` | kommt von Pi Roam, nicht vom Plugin | v4 hat kein Pi darunter und braucht beides in der eigenen Hülle |

### 1.2 Lux fragen

| Nr. | Funktion | in v3 | im Plugin | Vorschlag und Folge |
|---|---|---|---|---|
| F1 | **Mehrere Ordner nacheinander rechnen, auch ohne Filter** (zum Beispiel mehrere OSC-Nächte) | `components/queue-editor.js:10`: Zeile ohne Filter erlaubt, unabhängig vom Farbmodus | fehlt; die Warteschlange gibt es nur bei MONO (`tiles/lights.tsx:138`) | **Übernehmen.** Das Backend vergibt für Zeilen ohne Filter eigene Namen (`routes/runs_routes.cpp:1206`); im Betrieb nicht ausprobiert. Mit eingeschalteten Flats verlangt es auch dort Flats je Zeile (`routes/runs_routes.cpp:1090`). Ohne die Funktion startet man jede Nacht von Hand |
| F2 | **Config des Laufs als freier Text** beim Fortsetzen bearbeiten | `pages/run-monitor.js:82` | fehlt; einzelne Werte mit „wirkt ab Phase“ (`tiles/resume.tsx:245`) | **Weglassen.** Die Einzelwerte sind sicherer und sagen, was nichts bewirkt. Wer ganze Blöcke einfügen will, verliert diesen Weg; KI-Karten mit eigener Config bleiben dann ebenfalls gesperrt (`ai/acting.ts:60`) |
| F3 | **KI löst im Live-Editor selbst einen Befehl aus** | `components/live-image-viewer.js:860` | bewusst nicht ausgeführt: `ai/ask.ts:153` | **Nur vorausfüllen:** Der Befehl öffnet sich mit den Werten der KI, angewendet wird von Hand |
| F4 | **Ordner auf dem Rechner öffnen** (Dateimanager) | `utils/stats-utils.js:8` | fehlt | **Weglassen,** wenn L9 kommt. Es öffnet immer am Rechner des Backends, am Telefon also am falschen Gerät, in einem Container vermutlich gar nicht |
| F5 | **Stelle für 15 Minuten für einen MCP-Client freigeben** | `ki/zeigen.js:241` | fehlt | **Weglassen,** wenn Lux es nicht benutzt. Betrifft nur die Arbeit mit einem eigenen KI-Client neben der Oberfläche |

### 1.3 Weglassen

| Nr. | Funktion | in v3 | Grund |
|---|---|---|---|
| W1 | Zeige-Werkzeug (Alt+Z): auf eine Stelle klicken und die KI fragen | `ki/zeigen.js:304` | Das Plugin hat feste Knöpfe „KI fragen“. Ein Modus, der alle Klicks abfängt, passt nicht zur Fingerbedienung |
| W2 | Lauf „als aktuell setzen“ | `pages/run-history.js:298` | Im Plugin wählt ein Druck den gezeigten Lauf (`tiles/runs.tsx:86`). Start und Fortsetzen setzen den aktuellen Lauf des Backends ohnehin (`routes/runs_routes.cpp:1887`). Folge: Das KI-Werkzeug `tc_status` nennt als aktuellen Lauf den zuletzt gestarteten oder fortgesetzten, nicht den gerade angesehenen |
| W3 | Live-Dashboard als eigene Seite | `pages/run-monitor.js:40` | Run-Monitor und Statistik zeigen dasselbe lesbarer; die Rohwerte der Messdateien deckt L9 ab |
| W4 | Anzeigen „Scan, Config, Cal, BGE/PCC“ in der Leiste | `components/guardrail-badges.js:13` | Sie gelten dem letzten Scan irgendeiner Oberfläche und der gespeicherten Config. Das Plugin nennt Unerfülltes im Startplan (`start-plan.ts:274`) |
| W5 | Fertige Befehle mit festen Werten und „+/−“ danach im Live-Editor | `components/live-image-viewer.js:119`, `components/live-image-viewer.js:1495` | Regler mit Vorschau leisten dasselbe genauer; „Noch einmal“ gibt es (`editor/large.tsx:354`) |
| W6 | ASTAP- und Siril-Ordner der Werkzeuge still in die Config eines neuen Laufs schreiben | `pages/run-monitor.js:918`, `pages/run-monitor.js:921` | Eine Änderung, die niemand sieht. Im Plugin stehen diese Pfade in der Config und ändern sich nur dort |
| W7 | Vorschläge M1 bis M110 und NGC 1 bis 7840 beim Objektnamen | `pages/input-scan.js:31` | Nur Tipphilfe. Der Objektname geht in den Scan ein; beim Start liest ihn das Backend nicht |
| W8 | Prüfsummen beim Scan | `pages/input-scan.js:214` | Werden berechnet, aber nirgends angezeigt; das Plugin schickt fest „aus“ (`backend/scan.ts:61`) |
| W9 | Tastenkürzel 1/2/3, Pfeile, Strg+Umschalt+D und +L | `main.js:148` | Gehören zur Reiterstruktur von v3. Der Tisch hat eigene Tasten (`grid/stage.tsx:208`) |

### 1.4 In v3 vorhanden, aber ohne Wirkung

Diese Felder und Anzeigen gibt es in v3, sie bewirken oder zeigen aber nichts. Sie sind **keine Lücken** des Plugins.

| Stelle in v3 | Befund |
|---|---|
| Dateimuster, Max. Frames, Sortierung (`pages/input-scan.js:147`, `pages/input-scan.js:193`, `pages/input-scan.js:198`) | Der Scan liest sie nicht (`routes/scan_routes.cpp:116`), der Start schickt sie nicht mit (`pages/run-monitor.js:948`). Ein Muster wirkt nur in einer Zeile der Warteschlange |
| Frames Minimum (`pages/input-scan.js:271`) | v3 schickt `frame_min`, das Backend liest `frames_min`. Es gilt immer 1. Im Plugin wirkt das Feld (`tiles/lights.tsx:117`) |
| Downsample beim Plate Solve (`pages/astrometry.js:61`) | Steht nicht in der Anfrage (`pages/astrometry.js:153`) |
| „Run ready“ und „Guardrails OK“ im Kopf (`components/header.js:21`) | Fester Text, immer grün |
| Anzeige „Cal“ (`components/guardrail-badges.js:9`) | Das Backend sucht die Kalibrierung in den Daten des Scans (`routes/scan_routes.cpp:482`), dort legt sie niemand ab. Bleibt auf „ausstehend“ |
| Bittiefe, Filter, Kalibrierung und Guardrails im Scan-Ergebnis (`components/scan-result-card.js:28`, `components/scan-result-card.js:33`) | Die Antwort von `/api/scan/latest` enthält diese Felder nicht |
| Block „Stats“ mit SQM und SNR bei einem Lauf (`pages/run-history.js:200`) | v3 fragt mit GET, die Route gibt es nur mit POST (`routes/runs_routes.cpp:2624`). Der Block erscheint nie |
| Phase, Erstellt und Dauer bei einem Lauf (`pages/run-history.js:208`) | Die Statusantwort heißt `current_phase` und nennt weder Anlagezeit noch Dauer (`routes/runs_routes.cpp:1940`). Es steht immer „—“ |
| Zurücksetzen auf Vorgaben (`pages/parameter.js:894`) | Das Backend antwortet mit `config`, `ok` und `yaml`; v3 nimmt die ganze Antwort als Config. Das Formular zeigt danach vermutlich richtige Werte, weil es auf die Vorgaben des Schemas zurückfällt; Speichern schriebe vermutlich eine falsche Datei. Nicht ausprobiert |

## 2. Was nur das Plugin kann

| Bereich | Funktion | im Plugin |
|---|---|---|
| Tisch | Freie Fläche mit zehn Kacheln: verschieben, falten, aufräumen, zoomen, mit Tasten bedienbar | `grid/stage.tsx:76` |
| Tisch | Leitungen zeigen, was zuletzt zwischen zwei Kacheln floss | `grid/wires.tsx:31`, `flow.ts:17` |
| Tisch | Gemeinsamer Stand: alle am Tisch sehen dieselben Werte, auch nach Neuladen | `contract.ts:291` |
| Tisch | Mehrere Tische mit eigener Backend-Adresse | `table-settings.tsx:10` |
| Tisch | Sagt, wann das Backend zuletzt geantwortet hat, und versucht es selbst wieder | `table-view.tsx:514` |
| Rechte | Abgestuft: ansehen, bearbeiten, Admin, Besitzer | `server.ts:310`, `server.ts:231` |
| Lights | Rückfrage, bevor neben einem rechnenden Lauf gescannt wird | `tiles/lights.tsx:258` |
| Lights | Warnung, wenn das Scan-Ergebnis zu anderen Ordnern gehört | `tiles/lights.tsx:300` |
| Kalibrierung | Dark gegen Lights prüfen: Belichtung, Gain, Temperatur, mit Herkunft jedes Werts | `tiles/calibration.tsx:174` |
| Kalibrierung | Vorschlag, das Dark zu skalieren | `tiles/calibration.tsx:243` |
| Kalibrierung | Sagt, wie viele Filter eigene Flats haben | `tiles/calibration.tsx:89` |
| Parameter | Vorschläge je Parameter: Vorgabe, Wert des gezeigten Laufs, Wert je Situation | `tiles/param.tsx:128` |
| Parameter | Vorschläge aus dem Scan: wenige Frames, Farbmodus, Bayer-Muster | `tiles/parameters.tsx:287` |
| Parameter | Gruppen „Wichtige“, „Abweichend“, „Geändert“ | `tiles/parameters.tsx:60` |
| Parameter | Werte des gezeigten Laufs in den Entwurf laden | `tiles/parameters.tsx:368` |
| Parameter | Widersprüche zwischen Situationen mit beiden Werten zur Wahl | `tiles/parameters.tsx:259` |
| Parameter | Jede Änderung einzeln zurücknehmen | `tiles/param.tsx:110` |
| Parameter | Erkennt, wenn jemand anderes gespeichert hat, und lässt je Wert wählen | `tiles/save-panel.tsx:197` |
| Parameter | Speichert nur die geänderten Werte, Kommentare und Reihenfolge bleiben | `config/yaml.ts:47` |
| Parameter | Anderes Programm in der Config (ASTAP) erst nach Bestätigung | `tiles/programs.tsx:10` |
| Start | Startplan: Dateien je Ordner, Unterschiede zum letzten Lauf über denselben Ordner, Hindernisse, was sonst rechnet | `tiles/launch.tsx:31`, `tiles/launch.tsx:326` |
| Start | Wahl, ob mit dem Entwurf oder der gespeicherten Config | `tiles/launch.tsx:307` |
| Start | Einen Filter allein rechnen | `tiles/launch.tsx:238` |
| Start | Genau einmal senden; ohne Antwort suchen statt wiederholen, Freigabe durch einen Menschen | `send-once.ts:228`, `tiles/resume.tsx:480` |
| Warteschlange | Stand je Filter und „Warteschlange stoppen“ | `tiles/launching.tsx:88`, `tiles/launching.tsx:138` |
| Fortsetzen | Sagt je Änderung, ab welcher Phase sie wirkt und welche einen neuen Lauf braucht | `tiles/resume.tsx:245` |
| Fortsetzen | Zeigt neu gerechnete Phasen mit letzter Dauer und die ersetzten Dateien | `tiles/resume.tsx:390` |
| Stoppen | Rückfrage mit dem, was endet, auch bei einem Prozess ohne Auftrag | `tiles/run-control.tsx:136` |
| Löschen | Zeigt Größe, fremde Dateien, Lights; Name muss eingetippt werden | `tiles/launching.tsx:263` |
| Ordner | Zeigt vor der Freigabe, wohin ein Pfad wirklich führt | `tiles/launching.tsx:460` |
| Protokoll | Warum ein Lauf endete, mit Quelle und Ende der Fehlerausgabe | `tiles/ending.tsx:92` |
| Protokoll | Gleiche Meldungen gruppiert, bekannte Meldungen in eigenen Worten | `tiles/protocol.tsx:213`, `known-messages.ts:13` |
| Protokoll | Hinweis auf neue Fehler seit dem letzten Öffnen | `tiles/protocol.tsx:419` |
| Statistik | Kennzahlen neben einem Vergleichslauf, der nach Regel gewählt und benannt wird | `tiles/statistics.tsx:211`, `tiles/statistics.tsx:204` |
| Statistik | Prüfungen mit Wert, Grenze und Quelle | `tiles/check-list.tsx:38`, `checks.ts:89` |
| Statistik | Kurven je Frame (FWHM, Hintergrund, Sterne, Korrelation, Gewicht) unter einem Zeiger | `tiles/frame-metrics.tsx:97` |
| Statistik | Phasen mit Ergebniswerten; ausgelassene Frames nach Grund | `tiles/pipeline.tsx:11` |
| Statistik | Kandidaten der Rekonstruktion im Vergleich | `tiles/comparison.tsx:14` |
| Vergleich | Unterschiede der beiden Configs | `tiles/comparison.tsx:203` |
| Vergleich | Zwei Ergebnisbilder mit Trennlinie | `tiles/comparison.tsx:72` |
| Vorschau | Vorher/Nachher mit Trennlinie, Schieberegler, Messwerte je Kanal, Abweichungen vom echten Lauf | `preview/view.tsx:289`, `preview/view.tsx:358`, `preview/view.tsx:216` |
| Vorschau | Versuchte Werte in den Entwurf oder ins Fortsetzen übernehmen | `preview/view.tsx:174`, `preview/view.tsx:183` |
| Live-Editor | Befehle „Schwellwert“ und „CLAHE“ | `editor/operations.ts:66`, `editor/operations.ts:124` |
| Live-Editor | Vorschau bei jedem Befehl außer Zuschneiden; Original und Bearbeitung mit Trennlinie | `editor/panel.tsx:160`, `editor/large.tsx:44` |
| Live-Editor | Jeden früheren Schritt noch einmal anwenden; Schritte überleben einen Neustart des Backends | `editor/large.tsx:348`, `editor/notes.tsx:246` |
| Live-Editor | Warnt, wenn jemand anderes dieselbe Bearbeitung geändert hat, und lässt wählen | `editor/notes.tsx:157` |
| Live-Editor | Zeigt Speicherbedarf und bearbeitete Datei; nennt den Dateinamen vor dem Export | `editor/large.tsx:212`, `editor/saving.tsx:123` |
| Werkzeuge | Jeder Auftrag zeigt vorher, was geschrieben, ersetzt oder geladen wird | `tools/order.tsx:130` |
| Werkzeuge | Laufende Aufträge abbrechen; abgebrochene Downloads fortsetzen | `tools/order.tsx:301`, `tools/order.tsx:335` |
| Werkzeuge | Sternkatalog für ASTAP wählen; Suchradius; Bildfeld in der Lösung | `tools/astrometry.tsx:133`, `tools/astrometry.tsx:34`, `tools/astrometry.tsx:182` |
| Werkzeuge | PCC mit allen Parametern; Faktoren und Matrix im Ergebnis | `tools/pcc.tsx:157`, `tools/pcc.tsx:209` |
| Werkzeuge | Raw Stack: Scan, alle Parametergruppen, Phasen, Bericht, Ergebnis direkt zum Plate Solve | `tools/stack.tsx:47`, `tools/stack.tsx:251`, `tools/stack.tsx:259` |
| KI | Kosten und Budget immer sichtbar; Schätzung vor dem Senden | `ai/panels.tsx:24`, `ai/composer.tsx:243` |
| KI | Zeigt vor dem Senden, was mitgeht | `ai/composer.tsx:220` |
| KI | Einzelne Werte einer Karte in den Entwurf übernehmen | `ai/card.tsx:161` |
| KI | Karten für Start, Fortsetzen und Stoppen öffnen den normalen Bogen und nennen Abweichungen | `ai/acting-card.tsx:39`, `ai/acting-card.tsx:253` |
| KI | Preise aus der Modell-Liste von Pi, mit Stufen für große Anfragen | `ai/prices-part.tsx:28` |

Zwei Punkte davon hängen an Pi und brauchen in v4 einen Ersatz: die Rechte (Plan, Abschnitt 6) und „genau einmal senden“ (Plan, Abschnitt 5, Punkt 3). Die Preise aus Pi entfallen in v4; dort bleibt die Eingabe von Hand.

## 3. Backend-Routen, die keine Oberfläche benutzt

53 Kombinationen. „Intern“ heißt: KI-Werkzeuge oder MCP rufen die Route im Backend selbst auf (`services/werkzeuge/lesewerkzeuge.cpp:30`, `services/werkzeuge/schreibwerkzeuge.cpp:589`); sie darf also nicht entfallen.

| Gruppe | Routen | Bemerkung |
|---|---|---|
| System und Oberflächenstand | `GET /api/app/ui-state` (`routes/app_state_routes.cpp:183`)<br>`POST /api/app/ui-state` (`routes/app_state_routes.cpp:190`)<br>`GET /api/health` (`routes/system_routes.cpp:123`)<br>`GET /api/version` (`routes/system_routes.cpp:128`) | `ui-state` ist für v4 vorgesehen. `health` und `version` eignen sich für Überwachung und Einstellungen. |
| Config | `POST /api/config/patch` (`routes/config_routes.cpp:371`)<br>`POST /api/runs/<id>/config-revisions/<id>/restore` (`routes/runs_routes.cpp:2682`) | `patch` speichert, ohne fremde Änderungen zu prüfen; das Plugin meidet es bewusst. Wiederherstellen in einem Lauf ist für L2 nicht nötig. |
| KI und MCP | `GET /api/ki/ereignisse` (`routes/mcp_routes.cpp:97`)<br>`GET /api/ki/altbestand` (`routes/ki_routes.cpp:97`)<br>`POST /mcp` (`routes/mcp_routes.cpp:70`) | `/mcp` ist für fremde KI-Clients gedacht und braucht keine Oberfläche. Die beiden anderen dienen der Auskunft. |
| Alter Assistent: Kontext, Werkzeugliste, Grundcodes | `GET /api/pi/context` (`routes/pi_routes.cpp:1532`)<br>`GET /api/pi/tools` (`routes/pi_routes.cpp:1538`)<br>`POST /api/pi/tools/call` (`routes/pi_routes.cpp:1544`) **intern**<br>`GET /api/pi/assistant/capabilities` (`routes/pi_routes.cpp:1688`)<br>`GET /api/pi/assistant/run-context` (`routes/pi_routes.cpp:1694`)<br>`POST /api/pi/assistant/select-context` (`routes/pi_routes.cpp:1706`)<br>`GET /api/pi/active-context` (`routes/pi_routes.cpp:2364`)<br>`GET /api/pi/reason-codes` (`routes/pi_routes.cpp:2370`) | Reste der früheren KI-Anbindung, bis auf den internen Werkzeugaufruf. |
| Aufbewahrung: Fristen, Sicherung, Wiederherstellung, Vergessen | `GET /api/pi/retention` (`routes/pi_routes.cpp:1558`)<br>`POST /api/pi/retention/maintenance` (`routes/pi_routes.cpp:1568`)<br>`POST /api/pi/retention/backup` (`routes/pi_routes.cpp:1583`)<br>`POST /api/pi/retention/restore` (`routes/pi_routes.cpp:1598`)<br>`POST /api/pi/retention/reset` (`routes/pi_routes.cpp:1618`)<br>`POST /api/pi/retention/run/<id>/forget` (`routes/pi_routes.cpp:1645`) | Der Wartungsdienst im Backend läuft ohne Oberfläche. Von Hand auslösen, sichern und vergessen nur über die API. |
| Erinnerungen der KI (Memories), Lernmodell, Prüfliste | `GET /api/pi/memories` (`routes/pi_routes.cpp:1728`) **intern**<br>`GET /api/pi/memories/export` (`routes/pi_routes.cpp:1760`)<br>`GET /api/pi/memories/index` (`routes/pi_routes.cpp:1771`)<br>`GET /api/pi/memories/auto-promotion-shadow` (`routes/pi_routes.cpp:1784`)<br>`GET /api/pi/param-model/shadow-predictions` (`routes/pi_routes.cpp:1799`)<br>`POST /api/pi/memories/import` (`routes/pi_routes.cpp:1821`)<br>`POST /api/pi/memories/dedupe` (`routes/pi_routes.cpp:1839`)<br>`POST /api/pi/memories/<id>/review` (`routes/pi_routes.cpp:1852`)<br>`POST /api/pi/memories/<id>/outcome` (`routes/pi_routes.cpp:1878`)<br>`POST /api/pi/memories/<id>/promote` (`routes/pi_routes.cpp:1973`)<br>`POST /api/pi/memories/evaluate-run` (`routes/pi_routes.cpp:2009`)<br>`POST /api/pi/memories/resume-feedback` (`routes/pi_routes.cpp:2100`)<br>`POST /api/pi/memories/retrieve` (`routes/pi_routes.cpp:2205`)<br>`GET /api/pi/audit` (`routes/pi_routes.cpp:2225`) | Die frühere Oberfläche dafür ist entfallen. Das Backend schreibt und liest weiter; prüfen und freigeben geht nur über die API. |
| Änderungspläne (Vorschau und Anwenden von Config-Vorschlägen) | `POST /api/pi/action-plans/validate` (`routes/pi_routes.cpp:2380`)<br>`POST /api/pi/action-plans/preview` (`routes/pi_routes.cpp:2390`) **intern**<br>`GET /api/pi/action-plans/previews/<id>` (`routes/pi_routes.cpp:2416`)<br>`POST /api/pi/action-plans/previews/<id>/dismiss` (`routes/pi_routes.cpp:2424`) **intern**<br>`POST /api/pi/action-plans/apply` (`routes/pi_routes.cpp:2436`) **intern** | Unterbau der KI-Karten. Nicht entfernen. |
| Live-Editor | `GET /api/pi/live-image-chat/old-copies` (`routes/pi_routes.cpp:3380`) | Die Liste der früheren Stände kommt schon mit dem Öffnen der Sitzung; die Route ist für L10 nützlich. |
| Werkzeuge | `GET /api/tools/preprocessing/defaults` (`routes/preprocessing_routes.cpp:169`)<br>`PATCH /api/tools/preprocessing/parameters` (`routes/preprocessing_routes.cpp:188`)<br>`GET /api/tools/preprocessing/report` (`routes/preprocessing_routes.cpp:505`)<br>`POST /api/tools/astrometry/catalog/cancel` (`routes/tools_routes.cpp:1267`)<br>`POST /api/tools/pcc/siril/cancel` (`routes/tools_routes.cpp:1429`) | Das Plugin bricht über `POST /api/jobs/<id>/cancel` ab, v3 bietet kein Abbrechen von Downloads. |
| Scan: Qualität und Kennzahlen | `GET /api/scan/quality` (`routes/scan_routes.cpp:340`) **intern**<br>`POST /api/scan/metrics` (`routes/scan_routes.cpp:345`)<br>`GET /api/scan/metrics/latest` (`routes/scan_routes.cpp:402`) **intern** | Siehe „Auffällig“. |
| WebSockets für Aufträge und System | `WS /api/ws/jobs/<id>` (`routes/ws_routes.cpp:575`)<br>`WS /api/ws/system` (`routes/ws_routes.cpp:593`) | Beide Oberflächen fragen Aufträge wiederholt ab. Für v4 nützlich: weniger Anfragen, besonders am Telefon. |

**Auffällig:**

- **Scan-Kennzahlen werden nie berechnet.** Nur `POST /api/scan/metrics` erzeugt sie, und niemand ruft das auf; in v3 steht es ungenutzt in `api/endpoints.js:23`. Das KI-Werkzeug `tc_scan` mit dem Teil „metriken“ findet deshalb nichts. Entweder bekommt v4 dafür einen Knopf am Scan, oder der Teil entfällt im Werkzeug.
- **`/api/app/ui-state` benutzt v3 nicht.** v3 merkt sich seinen Stand nur im Browser (`state/store.js:13`). Der Plan nennt in Abschnitt 2 auch `ui-state` für v3; das trifft auf den heutigen Stand nicht zu. Für v4 ist die Route damit frei.
- **Erinnerungen und Aufbewahrung haben keine Oberfläche mehr.** Prüfen, freigeben, sichern, wiederherstellen und einen Lauf vergessen geht nur über die API. Vorschlag: nicht Teil von v4, als eigenes Thema entscheiden (Frage 6).
- **Die Version des Backends zeigt keine Oberfläche.** Vorschlag: in v4 unter Einstellungen anzeigen (`GET /api/version`), das hilft bei Fehlerberichten.

Außerdem stehen in `api/endpoints.js:63` und `api/endpoints.js:53` zwei weitere Adressen, die v3 nirgends aufruft.

## 4. Alle Funktionen nach Bereich

In der Spalte „Bemerkung“ verweisen L, F, W und 1.4 auf Abschnitt 1. „gleich“ heißt: dieselbe Funktion, wenn auch anders dargestellt.

### 4.1 Rahmen und Navigation

| Funktion | in v3 | im Plugin | Backend-Route | Bemerkung |
|---|---|---|---|---|
| Seiten und Reiter | `main.js:21` | `table-frame.tsx:94`, `grid/stage.tsx:76` | – | Reiter gegen Tisch mit Leiste |
| Sprache wechseln | `components/header.js:38` | fehlt (Pi Roam) | – | L22 |
| Hell/Dunkel | `components/header.js:60` | fehlt (Pi Roam) | – | L22 |
| Statusanzeigen im Kopf | `components/header.js:20` | `table-frame.tsx:146` | – | v3: fester Text (1.4). Plugin: echte Verbindung |
| Guardrail-Anzeigen | `services/guardrail-service.js:7` | `start-plan.ts:274` | `GET /api/guardrails` | W4 |
| Tastenkürzel | `main.js:148` | `grid/stage.tsx:208` | – | W9 |
| Meldungen | `main.js:217` | an Ort und Stelle, z. B. `tiles/launching.tsx:48` | – | Plugin zeigt den Ausgang neben dem Knopf |
| Ordner und Dateien wählen | `components/path-picker-modal.js:62` | `tiles/folder-picker.tsx:12` | `GET /api/fs/roots`, `GET /api/fs/list` | gleich |
| Ordner freigeben | `components/path-picker-modal.js:45` | `tiles/launching.tsx:385` | `POST /api/fs/grant-root` | Plugin zeigt vorher das Ziel, nur Besitzer |
| Adresse des Backends | – (eigene Herkunft) | `table-settings.tsx:10` | – | nur Plugin; in v4 nicht nötig |

### 4.2 Lights, Scan und Warteschlange

| Funktion | in v3 | im Plugin | Backend-Route | Bemerkung |
|---|---|---|---|---|
| Eingabeordner | `pages/input-scan.js:140` | `tiles/lights.tsx:89` | `GET /api/fs/list` | gleich |
| Ausgabeordner | `pages/input-scan.js:152` | `tiles/lights.tsx:44` | `GET /api/app/state`, `GET /api/fs/roots` | gleich |
| Name des Laufs | `pages/input-scan.js:161` | `tiles/lights.tsx:56` | `POST /api/runs/start` | v3 leitet ihn aus dem Ordner ab (`pages/input-scan.js:60`) |
| Objektname | `pages/input-scan.js:169` | `tiles/lights.tsx:103` | `POST /api/scan` | Vorschlagsliste: W7 |
| Farbmodus | `pages/input-scan.js:206` | `tiles/lights.tsx:111` | `POST /api/runs/start` | im Plugin der Config-Wert `data.color_mode` |
| Dateimuster, Max. Frames, Sortierung | `pages/input-scan.js:147` | fehlt | – | ohne Wirkung (1.4) |
| Frames Minimum | `pages/input-scan.js:188` | `tiles/lights.tsx:117` | `POST /api/scan` | in v3 ohne Wirkung (1.4) |
| Prüfsummen | `pages/input-scan.js:214` | fehlt | `POST /api/scan` | W8 |
| Scan starten | `pages/input-scan.js:257` | `tiles/lights.tsx:237` | `POST /api/scan`, `GET /api/jobs/<id>` | v3 liest das Ergebnis aus `/api/scan/latest`, das Plugin aus seinem eigenen Auftrag |
| Scan-Ergebnis | `components/scan-result-card.js:13` | `tiles/lights.tsx:289` | `GET /api/scan/latest` | Plugin zeigt zusätzlich Spannweiten, Fehler und Warnungen |
| Frame-Liste | `components/scan-result-card.js:63` | fehlt | `GET /api/scan/latest` | L7 |
| Warteschlange: Zeile hinzufügen, entfernen | `components/queue-editor.js:39`, `components/queue-editor.js:121` | `tiles/lights.tsx:228`, `tiles/lights.tsx:221` | `POST /api/runs/start` | Plugin nur bei MONO: F1 |
| Filter, Ordner und Muster je Zeile | `components/queue-editor.js:71` | `tiles/lights.tsx:188` | `POST /api/runs/start` | gleich; im Plugin auch Ordnerwahl |
| Flats je Filter: Ordner, Master, Muster | `components/queue-editor.js:132` | `tiles/filter-flat.tsx:12` | `POST /api/runs/start` | gleich |
| Zeile an/aus | `components/queue-editor.js:110` | fehlt | `POST /api/runs/start` | L15 |

### 4.3 Kalibrierung

| Funktion | in v3 | im Plugin | Backend-Route | Bemerkung |
|---|---|---|---|---|
| Bias, Dark, Flat ein/aus | `components/calibration-panel.js:75` | `tiles/calibration.tsx:61` | – | v3 führt eigene Werte und schreibt sie beim Start in die Config (`pages/run-monitor.js:1546`); im Plugin sind es Config-Werte |
| Quelle Ordner oder Master | `components/calibration-panel.js:81` | `tiles/calibration.tsx:74` | `GET /api/fs/list` | gleich |
| Muster für Flats | nur je Filter (`components/queue-editor.js:134`) oder als Parameter | `tiles/calibration.tsx:85` | – | |
| Dark-Prüfung, Skalierung | fehlt | `tiles/calibration.tsx:174`, `tiles/calibration.tsx:219` | – | nur Plugin |

### 4.4 Parameter und Config

| Funktion | in v3 | im Plugin | Backend-Route | Bemerkung |
|---|---|---|---|---|
| Alle Parameter nach Schema | `pages/parameter.js:264` | `tiles/parameters.tsx:62` | `GET /api/config/schema`, `GET /api/config/defaults` | gleich |
| Kategorien | `pages/parameter.js:188` | `tiles/parameters.tsx:122` | – | Plugin mit eigenen Gruppen |
| Suche in Namen und Hilfe | `pages/parameter.js:34` | `config/groups.ts:19` | – | gleich |
| Unpassende BGE-Parameter ausblenden | `pages/parameter.js:256` | `config/groups.ts:48` | – | Plugin kann sie einblenden |
| Erklärung zum Parameter | `pages/parameter.js:426` | `tiles/param.tsx:169` | `/ui/i18n/<sprache>.json` | Plugin liest die Texte von v3: Bei einer Ablösung von v3 müssen sie bleiben |
| Situationen | `components/situation-assistant.js:78` | `tiles/parameters.tsx:232` | – | gleiche acht Situationen und Werte |
| Vorlage laden | `pages/parameter.js:989` | `tiles/parameters.tsx:357` | `GET /api/config/presets`, v3 auch `POST /api/config/presets/apply` | v3 ersetzt den ganzen Entwurf, Plugin lädt als Änderungen |
| Prüfen | `pages/parameter.js:630` | `tiles/save-panel.tsx:84` | `POST /api/config/validate` | gleich |
| Fehlende Pfade anzeigen | `pages/parameter.js:612` | `tiles/save-panel.tsx:151` | `POST /api/config/validate` | v3 schon beim Öffnen, Plugin beim Prüfen und Starten |
| Unterschiede zeigen | `pages/parameter.js:566` | `tiles/save-panel.tsx:178` | – | gleich |
| Speichern | `pages/parameter.js:677` | `tiles/save-panel.tsx:79` | `POST /api/config/save` | v3 speichert, ohne fremde Änderungen zu prüfen |
| Speichern unter | `pages/parameter.js:688` | fehlt | `POST /api/config/save`, `GET /api/config/presets` | L3 |
| Auf Vorgaben zurücksetzen | `pages/parameter.js:891` | fehlt | `GET /api/config/defaults` | L4 |
| Config-Versionen | `pages/parameter.js:952` | fehlt | `GET /api/config/revisions`, `POST …/restore` | L1 |

### 4.5 Starten, Stoppen, Fortsetzen

| Funktion | in v3 | im Plugin | Backend-Route | Bemerkung |
|---|---|---|---|---|
| Lauf starten | `pages/run-monitor.js:889` | `tiles/launch.tsx:108` | `POST /api/runs/start` | v3 sofort, Plugin mit Plan und Bestätigung |
| Pfade vor dem Start prüfen | `pages/run-monitor.js:1517` | `tiles/launch.tsx:383` | `POST /api/config/validate` | gleich |
| Warteschlange verfolgen | `pages/run-monitor.js:1434` (Zeile im Protokoll) | `tiles/launching.tsx:88` | `WS /api/ws/runs/<id>`, `GET /api/jobs/<id>` | |
| Stoppen | `pages/run-monitor.js:1007` | `tiles/run-control.tsx:136` | v3 `POST /api/runs/<id>/stop`, Plugin meist `POST /api/jobs/<id>/cancel` | v3 ohne Rückfrage |
| Phase zum Fortsetzen wählen | `pages/run-monitor.js:1169` | `tiles/run-control.tsx:48`, `tiles/resume.tsx:330` | Plugin `GET /api/app/constants` | v3 hat eine feste Liste (`components/phase-list.js:42`) |
| Machbarkeit prüfen | `pages/run-monitor.js:1136` | `tiles/resume.tsx:72` | `POST /api/runs/<id>/resume` (Probelauf) | gleich |
| Config als Text bearbeiten, Sprungmarken | `pages/run-monitor.js:82`, `pages/run-monitor.js:384` | fehlt | `GET /api/runs/<id>/config` | F2 |
| Config-Version des Laufs laden | `pages/run-monitor.js:1262` | fehlt | `GET /api/runs/<id>/config-revisions`, `…/<id>` | L2 |
| Fortsetzen | `pages/run-monitor.js:1030` | `tiles/resume.tsx:149` | `POST /api/runs/<id>/resume` | Plugin mit Bestätigung |
| ASTAP-/Siril-Ordner in die Config schreiben | `pages/run-monitor.js:918` | fehlt | – | W6 |

### 4.6 Vorschauen

| Funktion | in v3 | im Plugin | Backend-Route | Bemerkung |
|---|---|---|---|---|
| BGE: Parameter probieren | `components/bge-preview.js:9` | `preview/view.tsx:248` | `POST /api/runs/<id>/bge-preview` | gleiche Parameter |
| BGE: Original, Korrigiert, Hintergrund | `components/bge-preview.js:631` | `preview/view.tsx:289` | `POST /api/runs/<id>/bge-preview` | Plugin zusätzlich geteilt |
| BGE: Punkte und Flächen zeichnen | `components/bge-preview.js:715` | fehlt | `POST /api/runs/<id>/bge-preview` | L5 |
| BGE: Messpunkte anzeigen | `components/bge-preview.js:239` | `preview/view.tsx:345` | – | gleich |
| BGE: Ablehnung mit Grund | `components/bge-preview.js:489` | `preview/view.tsx:368` | – | gleich |
| HMS: Parameter probieren | `components/hms-preview.js:9` | `preview/params.ts:30` | `POST /api/runs/<id>/hme-preview` | Plugin zusätzlich `params_from_pre_denoise` |
| Histogramm | `components/hms-preview.js:135` | fehlt | – | L6 |
| Übernehmen und fortsetzen | `components/bge-preview.js:778` | `preview/view.tsx:183` | `POST /api/runs/<id>/resume` | v3 startet sofort |

### 4.7 Run-Monitor und Protokoll

| Funktion | in v3 | im Plugin | Backend-Route | Bemerkung |
|---|---|---|---|---|
| Angaben zum Lauf | `pages/run-monitor.js:49` | `tiles/monitor.tsx:83` | v3 `GET /api/runs/<id>/status`, Plugin `WS /api/ws/runs/<id>` | In v3 kommt die Frame-Zahl aus dem letzten Scan, nicht aus dem Lauf (`pages/run-monitor.js:547`) |
| Phasen mit Fortschritt | `components/phase-list.js:100` | `tiles/monitor.tsx:133` | `WS /api/ws/runs/<id>` | Plugin mit Dauer je Phase |
| Warnungen gesammelt | `pages/run-monitor.js:1496` | `tiles/protocol.tsx:213` | `GET /api/runs/<id>/logs` | Plugin gruppiert und zählt |
| Protokoll live | `components/log-viewer.js:11` | `tiles/protocol.tsx:299` | `GET /api/runs/<id>/logs` | L8 |
| Filter nach Stufe | `components/log-viewer.js:56` | `tiles/protocol.tsx:121` | – | Reiter statt Filter |
| Suche | `components/log-viewer.js:44` | `tiles/protocol.tsx:135` | – | gleich |
| Pause | `components/log-viewer.js:30` | `tiles/protocol.tsx:154` | – | Plugin hält an, sobald man hochrollt |
| Sichern als Datei | `components/log-viewer.js:167` | fehlt | – | L8 |
| Live-Dashboard | `pages/run-monitor.js:40` | fehlt | `GET /api/runs/<id>/status`, `…/artifacts`, `…/artifacts/view` | W3 |
| Letztes Bild | `components/run-image-preview.js:102` | `tiles/picture.tsx:18` | `GET /api/runs/<id>/image-preview`, `…/artifacts/raw/<path>` | v3 zeigt den bearbeiteten Stand zuerst, Plugin das Ergebnis |
| Bericht erzeugen | `pages/run-monitor.js:1681` | `tiles/launching.tsx:173` | `POST /api/runs/<id>/stats` | gleich |
| Bericht öffnen | `utils/stats-utils.js:22` | `tiles/statistics.tsx:279` | `GET /api/runs/<id>/artifacts/raw/<path>`, v3 auch `…/stats/status` | Im Plugin ohne Skripte, also ohne Sprachwechsel im Bericht |
| Ordner öffnen | `utils/stats-utils.js:8` | fehlt | `POST /api/fs/open` | F4 |

### 4.8 Läufe, Statistik, Vergleich

| Funktion | in v3 | im Plugin | Backend-Route | Bemerkung |
|---|---|---|---|---|
| Liste der Läufe | `pages/run-history.js:95` | `tiles/runs.tsx:17` | `GET /api/runs` | gleich; Plugin aktualisiert selbst |
| Hinweis „Ergebnisbild vorhanden“ | `pages/run-history.js:136` | `tiles/runs.tsx:51` | `GET /api/runs` | gleich |
| Herkunft KI/MCP | `pages/run-history.js:157` | fehlt | `GET /api/runs` | L16 |
| Einzelheiten eines Laufs | `pages/run-history.js:177` | `tiles/statistics.tsx:98` | `GET /api/runs/<id>/status`, Plugin Dateien des Laufs | Felder ohne Wert in v3: 1.4 |
| Dateien des Laufs | `pages/run-history.js:289` | fehlt | `GET /api/runs/<id>/artifacts`, `…/view` | L9 |
| Als aktuell setzen | `pages/run-history.js:298` | `tiles/runs.tsx:86` | `POST /api/runs/<id>/set-current` | W2; Plugin nur am Tisch |
| Löschen | `components/run-artifact-actions.js:19` | `tiles/launching.tsx:214` | `POST /api/runs/<id>/delete` | Plugin: nur Besitzer, Name eintippen |
| Zwei Läufe vergleichen | `pages/run-history.js:458` | `tiles/comparison.tsx:124` | v3 `GET …/status`, `…/logs`; Plugin Messdateien und `…/config` | v3: Status, Dauer, Frames. Plugin: Messwerte, Config, Bilder. L17 |
| Auswertung, Prüfungen, Frame-Kurven | fehlt (nur im Bericht) | `tiles/statistics.tsx:156` | `GET /api/runs/<id>/artifacts/view` | nur Plugin |

### 4.9 Live-Editor

| Funktion | in v3 | im Plugin | Backend-Route (`/api/pi/live-image-chat…`) | Bemerkung |
|---|---|---|---|---|
| Öffnen, Sitzung fortsetzen | `components/live-image-viewer.js:1360` | `editor/large.tsx:102` | `/create`, Plugin auch `/history` | gleich |
| Wahl bei älterem Stand | `components/live-image-viewer.js:661` | `editor/notes.tsx:48` | `/create` | gleich |
| Rückgängig, Wiederholen, Zurücksetzen | `components/live-image-viewer.js:1543`, `components/live-image-viewer.js:1567`, `components/live-image-viewer.js:1590` | `editor/large.tsx:221`, `editor/large.tsx:229`, `editor/large.tsx:237` | `/undo`, `/redo`, `/reset` | gleich |
| Befehle | `components/live-image-viewer.js:119` | `editor/operations.ts:39` | v3 Hauptroute und `/reapply`, Plugin `/reapply` | Alle Operationen von v3 sind da; Plugin zusätzlich Schwellwert und CLAHE |
| +/− und „Noch einmal“ | `components/live-image-viewer.js:1495`, `components/live-image-viewer.js:1516` | nur „Noch einmal“: `editor/large.tsx:348` | `/adjust`, `/repeat`, `/reapply` | W5 |
| Startwerte aus dem Bild | `components/live-image-viewer.js:146` | `editor/panel.tsx:147` | Hauptroute mit `suggest` | gleich |
| Vorschau vor dem Anwenden | `components/live-image-viewer.js:1260` | `editor/panel.tsx:160` | `/preview-operation` | v3 nur bei Dialogbefehlen |
| Gradationskurven | `components/live-image-viewer.js:969` | `editor/curves.tsx:15` | `/reapply` | gleich |
| Zuschneiden und Drehen | `components/live-image-viewer.js:1636` | `editor/crop-frame.tsx:32`, `editor/large.tsx:386` | `/reapply` | gleich |
| Vorher/Nachher, Zoom | `components/live-image-viewer.js:500` | `editor/large.tsx:164`, `editor/viewer.tsx:56` | – | Plugin auch geteilt |
| Hilfe zum Befehl | `components/live-image-viewer.js:886` | `editor/panel.tsx:143` | – | gleich |
| Liste der Schritte | `components/live-image-viewer.js:580` | `editor/large.tsx:336` | `/state` | gleich |
| Vorlagen | `components/live-image-viewer.js:1308`, `components/live-image-viewer.js:1318` | `editor/saving.tsx:12` | `/presets`, `/save`, `/save-as`, `/apply` | gleich |
| Export PNG und FITS | `components/live-image-viewer.js:1615` | `editor/saving.tsx:88` | `/export` | gleich |
| Frühere Stände löschen | `components/live-image-viewer.js:718` | fehlt | `/old-copies/delete` | L10 |
| KI fragen | `components/live-image-viewer.js:377` | fehlt | `POST /api/ki/bezug` | L11 |
| KI löst Befehl aus | `components/live-image-viewer.js:860` | fehlt | `WS /ws/ki` | F3 |

### 4.10 Werkzeuge

| Funktion | in v3 | im Plugin | Backend-Route (`/api/tools/…`) | Bemerkung |
|---|---|---|---|---|
| ASTAP suchen | `pages/astrometry.js:91` | `tools/astrometry.tsx:98` | `astrometry/detect` | v3 schon beim Öffnen |
| ASTAP installieren | `pages/astrometry.js:122` | `tools/astrometry.tsx:129` | `astrometry/install-cli` | Plugin nur Besitzer |
| Sternkatalog laden | `pages/astrometry.js:132` | `tools/astrometry.tsx:154` | `astrometry/catalog/download` | Plugin mit Wahl; v3 meldet „heruntergeladen“, sobald der Auftrag angenommen ist |
| Plate Solve | `pages/astrometry.js:142` | `tools/astrometry.tsx:50` | `astrometry/solve` | Downsample in v3 ohne Wirkung (1.4) |
| Gelöstes Bild speichern | `pages/astrometry.js:183` | `tools/astrometry.tsx:207` | `astrometry/save-solved` | gleich |
| Siril-Katalog prüfen, Fehlendes laden | `pages/pcc.js:106`, `pages/pcc.js:125` | `tools/pcc.tsx:115` | `pcc/siril/status`, `pcc/siril/download-missing` | Ordner des Katalogs: in v3 eigenes Feld (`pages/pcc.js:52`), im Plugin der Config-Wert |
| Online-Kataloge prüfen | `pages/pcc.js:212` | `tools/pcc.tsx:151` | `pcc/check-online` | gleich |
| PCC rechnen | `pages/pcc.js:231` | `tools/pcc.tsx:81` | `pcc/run` | v3 vier Parameter, Plugin alle |
| Korrigiertes Bild speichern | `pages/pcc.js:281` | `tools/pcc.tsx:234` | `pcc/save-corrected` | gleich |
| Raw Stack rechnen | `pages/raw-stack.js:96` | `tools/stack.tsx:113` | `preprocessing/run`, `…/status` | v3: Verfahren, Sigma, Kalibrierung. Plugin: alle Gruppen |
| Raw Stack: Prüfung des Backends | `pages/raw-stack.js:111` | fehlt | `preprocessing/check` | L21 |
| Raw Stack abbrechen | `pages/raw-stack.js:130` | `tools/orders.ts:24` | `preprocessing/cancel` | gleich |
| Raw Stack: Scan, Parameter, Bericht | fehlt | `tools/stack.tsx:85`, `tools/stack.tsx:251` | `preprocessing/scan`, `preprocessing/parameters` | nur Plugin |

### 4.11 KI, MCP und Lernarchiv

| Funktion | in v3 | im Plugin | Backend-Route | Bemerkung |
|---|---|---|---|---|
| Fragen, Antwort mitlesen, abbrechen | `ki/strom.js:266` | `ai/composer.tsx:171`, `ai/composer.tsx:162` | `WS /ws/ki` | Plugin: Eingabetaste sendet nicht |
| Chat neben der Seite | `ki/chat.js:216` | fehlt | – | L14 |
| Gespräche suchen, öffnen, löschen, neu | `ki/chat.js:159`, `ki/chat.js:146` | `ai/panels.tsx:203`, `ai/tile.tsx:184` | `/api/ki/gespraeche…` | v3 löscht ohne Rückfrage |
| KI zu einer Stelle fragen | `ki/zeigen.js:124` | `ai/tile.tsx:217` | `POST /api/ki/bezug` | W1, L13 |
| Daten der Stelle ohne Modell zeigen | `ki/zeigen.js:57` | `ai/composer.tsx:220` | `POST /api/ki/bezug` | gleich |
| Fertige Fragen | `ki/zeigen.js:74` | fehlt | – | L13 |
| Für MCP freigeben | `ki/zeigen.js:241` | fehlt | `POST /api/ki/bezug/<id>/freigabe` | F5 |
| Karte mit Config-Werten | `ki/strom.js:90` | `ai/card.tsx:46` | `/api/ki/karten/<id>…` | Plugin: auch einzeln in den Entwurf |
| Karte Start, Fortsetzen, Stoppen | `ki/strom.js:94` | `ai/acting-card.tsx:39` | v3 `…/anwenden`, Plugin die normalen Routen | Mit eigener Config gesperrt: F2 |
| Karte Bild exportieren | `ki/strom.js:94` | gesperrt (`ai/acting.ts:54`) | `…/anwenden` | L12 |
| Rechte der KI | `pages/ki-mcp.js:147` | `ai/settings.tsx:94` | `PUT /api/ki/einstellungen` | gleich |
| Anbieter, Modelle, Key, Verbindungsprobe | `pages/ki-mcp.js:165` | `ai/settings.tsx:215`, `ai/settings.tsx:410`, `ai/settings.tsx:492`, `ai/settings.tsx:543` | `/api/ki/key/<id>`, `/modelle`, `/pruefen` | gleich |
| Modell und Gründlichkeit wählen | `pages/ki-mcp.js:317` | `ai/panels.tsx:101` | `PUT /api/ki/einstellungen` | gleich |
| Grenzen, Budget, Preise, Verbrauch | `pages/ki-mcp.js:353`, `pages/ki-mcp.js:343` | `ai/settings.tsx:160`, `ai/settings.tsx:122`, `ai/prices-part.tsx:28` | `GET /api/ki/verbrauch` | Plugin kann auch Preisstufen setzen |
| MCP anschließen | `pages/ki-mcp.js:396` | fehlt | `GET /api/ki/einstellungen` | L20 |
| PI-Speicherort | `pages/ki-mcp.js:36` | fehlt | `GET`/`POST /api/pi/storage` | L19 |
| Lernarchiv: Liste, Schnappschüsse, ausschließen | `components/run-learning-archive.js:42` | `ai/learning.tsx:15` | `/api/pi/run-learning…` | gleich |
| Lernarchiv: neu verknüpfen, Pfade, Datei, Vorschaubild | `components/run-learning-archive.js:142` | fehlt | `/api/pi/run-contexts/<id>…`, `…/preview` | L18 |

## 5. Alle Routen

Je Route die erste Aufrufstelle. „–“ heißt: kein Aufruf. Bei v3 kommen die Aufrufe von `run_dashboard.html` nicht eigens vor; sie benutzt Status, Dateiliste und Dateiansicht.

| Route | Backend | v3 | Plugin | intern |
|---|---|---|---|---|
| `GET /api/app/constants` | `routes/app_state_routes.cpp:213` | – | `backend/launch.ts:87` |  |
| `GET /api/app/state` | `routes/app_state_routes.cpp:91` | `pages/input-scan.js:39` | – | ja |
| `GET /api/app/ui-events` | `routes/app_state_routes.cpp:225` | – | `backend/traces.ts:251` |  |
| `GET /api/app/ui-state` | `routes/app_state_routes.cpp:183` | – | – |  |
| `POST /api/app/ui-state` | `routes/app_state_routes.cpp:190` | – | – |  |
| `GET /api/config/current` | `routes/config_routes.cpp:161` | `state/config-state.js:141` | `backend/config.ts:41` | ja |
| `GET /api/config/defaults` | `routes/config_routes.cpp:156` | `pages/parameter.js:894` | `backend/config.ts:29` | ja |
| `POST /api/config/patch` | `routes/config_routes.cpp:371` | – | – |  |
| `GET /api/config/presets` | `routes/config_routes.cpp:279` | `pages/parameter.js:739` | `backend/config.ts:52` |  |
| `POST /api/config/presets/apply` | `routes/config_routes.cpp:312` | `pages/parameter.js:994` | – |  |
| `GET /api/config/revisions` | `routes/config_routes.cpp:332` | `pages/parameter.js:954` | – |  |
| `POST /api/config/revisions/<id>/restore` | `routes/config_routes.cpp:340` | `pages/parameter.js:976` | – |  |
| `POST /api/config/save` | `routes/config_routes.cpp:228` | `pages/parameter.js:831` | `backend/config.ts:114` |  |
| `GET /api/config/schema` | `routes/config_routes.cpp:151` | `state/config-state.js:127` | `backend/config.ts:27` | ja |
| `POST /api/config/validate` | `routes/config_routes.cpp:182` | `pages/run-monitor.js:1520` | `backend/config.ts:91` | ja |
| `POST /api/fs/grant-root` | `routes/system_routes.cpp:218` | `components/path-picker-modal.js:45` | `backend/launch.ts:252` |  |
| `GET /api/fs/list` | `routes/system_routes.cpp:161` | `components/path-picker-modal.js:131` | `backend/launch.ts:48` |  |
| `POST /api/fs/open` | `routes/system_routes.cpp:253` | `utils/stats-utils.js:16` | – |  |
| `GET /api/fs/roots` | `routes/system_routes.cpp:139` | `components/path-picker-modal.js:241` | `backend/launch.ts:78` |  |
| `GET /api/guardrails` | `routes/scan_routes.cpp:426` | `services/guardrail-service.js:9` | `backend/launch.ts:93` | ja |
| `GET /api/health` | `routes/system_routes.cpp:123` | – | – |  |
| `GET /api/jobs` | `routes/jobs_routes.cpp:12` | – | `backend/launch.ts:153` |  |
| `GET /api/jobs/<id>` | `routes/jobs_routes.cpp:21` | `pages/run-monitor.js:1097` | `backend/launch.ts:161` |  |
| `POST /api/jobs/<id>/cancel` | `routes/jobs_routes.cpp:28` | – | `backend/resume.ts:149` |  |
| `GET /api/ki/altbestand` | `routes/ki_routes.cpp:97` | – | – |  |
| `POST /api/ki/bezug` | `routes/ki_routes.cpp:191` | `components/run-learning-archive.js:131` | `ai/calls.ts:325` |  |
| `POST /api/ki/bezug/<id>/freigabe` | `routes/ki_routes.cpp:213` | `ki/zeigen.js:245` | – |  |
| `GET /api/ki/einstellungen` | `routes/ki_routes.cpp:99` | `ki/chat.js:60` | `ai/calls.ts:47` |  |
| `PUT /api/ki/einstellungen` | `routes/ki_routes.cpp:99` | `pages/ki-mcp.js:136` | `ai/calls.ts:162` |  |
| `GET /api/ki/ereignisse` | `routes/mcp_routes.cpp:97` | – | – |  |
| `GET /api/ki/gespraeche` | `routes/ki_routes.cpp:168` | `ki/chat.js:164` | `ai/calls.ts:276` |  |
| `DELETE /api/ki/gespraeche/<id>` | `routes/ki_routes.cpp:177` | `ki/chat.js:190` | `ai/calls.ts:304` |  |
| `GET /api/ki/gespraeche/<id>` | `routes/ki_routes.cpp:177` | `ki/chat.js:139` | `ai/calls.ts:293` |  |
| `GET /api/ki/karten/<id>` | `routes/ki_routes.cpp:225` | `ki/strom.js:123` | `ai/calls.ts:351` |  |
| `POST /api/ki/karten/<id>/anwenden` | `routes/ki_routes.cpp:225` | `ki/strom.js:102` | `ai/calls.ts:362` |  |
| `POST /api/ki/karten/<id>/verwerfen` | `routes/ki_routes.cpp:225` | `ki/strom.js:102` | `ai/calls.ts:370` |  |
| `DELETE /api/ki/key/<id>` | `routes/ki_routes.cpp:110` | `pages/ki-mcp.js:296` | `ai/calls.ts:214` |  |
| `PUT /api/ki/key/<id>` | `routes/ki_routes.cpp:110` | `pages/ki-mcp.js:182` | `ai/calls.ts:214` |  |
| `POST /api/ki/modelle` | `routes/ki_routes.cpp:130` | `pages/ki-mcp.js:97` | `ai/calls.ts:221` |  |
| `POST /api/ki/pruefen` | `routes/ki_routes.cpp:144` | `pages/ki-mcp.js:196` | `ai/calls.ts:235` |  |
| `GET /api/ki/verbrauch` | `routes/ki_routes.cpp:159` | `pages/ki-mcp.js:427` | `ai/calls.ts:248` |  |
| `POST /api/pi/action-plans/apply` | `routes/pi_routes.cpp:2436` | – | – | ja |
| `POST /api/pi/action-plans/preview` | `routes/pi_routes.cpp:2390` | – | – | ja |
| `GET /api/pi/action-plans/previews/<id>` | `routes/pi_routes.cpp:2416` | – | – |  |
| `POST /api/pi/action-plans/previews/<id>/dismiss` | `routes/pi_routes.cpp:2424` | – | – | ja |
| `POST /api/pi/action-plans/validate` | `routes/pi_routes.cpp:2380` | – | – |  |
| `GET /api/pi/active-context` | `routes/pi_routes.cpp:2364` | – | – |  |
| `GET /api/pi/assistant/capabilities` | `routes/pi_routes.cpp:1688` | – | – |  |
| `GET /api/pi/assistant/run-context` | `routes/pi_routes.cpp:1694` | – | – |  |
| `POST /api/pi/assistant/select-context` | `routes/pi_routes.cpp:1706` | – | – |  |
| `GET /api/pi/audit` | `routes/pi_routes.cpp:2225` | – | – |  |
| `GET /api/pi/context` | `routes/pi_routes.cpp:1532` | – | – |  |
| `POST /api/pi/live-image-chat` | `routes/pi_routes.cpp:2782` | `components/live-image-viewer.js:1464` | `editor/calls.ts:213` | ja |
| `POST /api/pi/live-image-chat/adjust` | `routes/pi_routes.cpp:3104` | `components/live-image-viewer.js:1500` | – |  |
| `POST /api/pi/live-image-chat/close` | `routes/pi_routes.cpp:3456` | `components/live-image-viewer.js:1397` | `editor/calls.ts:250` |  |
| `POST /api/pi/live-image-chat/create` | `routes/pi_routes.cpp:2556` | `components/live-image-viewer.js:1364` | `editor/calls.ts:135` |  |
| `POST /api/pi/live-image-chat/export` | `routes/pi_routes.cpp:3236` | `components/live-image-viewer.js:1619` | `editor/calls.ts:241` | ja |
| `GET /api/pi/live-image-chat/history` | `routes/pi_routes.cpp:3415` | – | `editor/calls.ts:124` |  |
| `GET /api/pi/live-image-chat/old-copies` | `routes/pi_routes.cpp:3380` | – | – |  |
| `POST /api/pi/live-image-chat/old-copies/delete` | `routes/pi_routes.cpp:3392` | `components/live-image-viewer.js:723` | – |  |
| `GET /api/pi/live-image-chat/presets` | `routes/pi_routes.cpp:3287` | `components/live-image-viewer.js:1310` | `editor/calls.ts:220` |  |
| `POST /api/pi/live-image-chat/presets/apply` | `routes/pi_routes.cpp:3352` | `components/live-image-viewer.js:1434` | `editor/calls.ts:198` |  |
| `POST /api/pi/live-image-chat/presets/save` | `routes/pi_routes.cpp:3331` | `components/live-image-viewer.js:1334` | `editor/calls.ts:236` |  |
| `POST /api/pi/live-image-chat/presets/save-as` | `routes/pi_routes.cpp:3306` | `components/live-image-viewer.js:1323` | `editor/calls.ts:232` |  |
| `POST /api/pi/live-image-chat/preview-operation` | `routes/pi_routes.cpp:3087` | `components/live-image-viewer.js:1266` | `editor/calls.ts:204` |  |
| `POST /api/pi/live-image-chat/reapply` | `routes/pi_routes.cpp:3052` | `components/live-image-viewer.js:1086` | `editor/calls.ts:182` | ja |
| `POST /api/pi/live-image-chat/redo` | `routes/pi_routes.cpp:3155` | `components/live-image-viewer.js:1572` | `editor/calls.ts:191` | ja |
| `POST /api/pi/live-image-chat/repeat` | `routes/pi_routes.cpp:3017` | `components/live-image-viewer.js:1521` | – |  |
| `POST /api/pi/live-image-chat/reset` | `routes/pi_routes.cpp:3178` | `components/live-image-viewer.js:1595` | `editor/calls.ts:195` |  |
| `GET /api/pi/live-image-chat/state` | `routes/pi_routes.cpp:3427` | `components/live-image-viewer.js:607` | `editor/calls.ts:160` | ja |
| `POST /api/pi/live-image-chat/undo` | `routes/pi_routes.cpp:3132` | `components/live-image-viewer.js:1549` | `editor/calls.ts:188` | ja |
| `GET /api/pi/memories` | `routes/pi_routes.cpp:1728` | – | – | ja |
| `POST /api/pi/memories/<id>/outcome` | `routes/pi_routes.cpp:1878` | – | – |  |
| `POST /api/pi/memories/<id>/promote` | `routes/pi_routes.cpp:1973` | – | – |  |
| `POST /api/pi/memories/<id>/review` | `routes/pi_routes.cpp:1852` | – | – |  |
| `GET /api/pi/memories/auto-promotion-shadow` | `routes/pi_routes.cpp:1784` | – | – |  |
| `POST /api/pi/memories/dedupe` | `routes/pi_routes.cpp:1839` | – | – |  |
| `POST /api/pi/memories/evaluate-run` | `routes/pi_routes.cpp:2009` | – | – |  |
| `GET /api/pi/memories/export` | `routes/pi_routes.cpp:1760` | – | – |  |
| `POST /api/pi/memories/import` | `routes/pi_routes.cpp:1821` | – | – |  |
| `GET /api/pi/memories/index` | `routes/pi_routes.cpp:1771` | – | – |  |
| `POST /api/pi/memories/resume-feedback` | `routes/pi_routes.cpp:2100` | – | – |  |
| `POST /api/pi/memories/retrieve` | `routes/pi_routes.cpp:2205` | – | – |  |
| `GET /api/pi/param-model/shadow-predictions` | `routes/pi_routes.cpp:1799` | – | – |  |
| `GET /api/pi/reason-codes` | `routes/pi_routes.cpp:2370` | – | – |  |
| `GET /api/pi/retention` | `routes/pi_routes.cpp:1558` | – | – |  |
| `POST /api/pi/retention/backup` | `routes/pi_routes.cpp:1583` | – | – |  |
| `POST /api/pi/retention/maintenance` | `routes/pi_routes.cpp:1568` | – | – |  |
| `POST /api/pi/retention/reset` | `routes/pi_routes.cpp:1618` | – | – |  |
| `POST /api/pi/retention/restore` | `routes/pi_routes.cpp:1598` | – | – |  |
| `POST /api/pi/retention/run/<id>/forget` | `routes/pi_routes.cpp:1645` | – | – |  |
| `GET /api/pi/run-contexts/<id>` | `routes/pi_routes.cpp:2298` | `components/run-learning-archive.js:197` | – |  |
| `POST /api/pi/run-contexts/<id>/relink` | `routes/pi_routes.cpp:2306` | `components/run-learning-archive.js:147` | – |  |
| `GET /api/pi/run-learning` | `routes/pi_routes.cpp:2237` | `components/run-learning-archive.js:66` | `ai/calls.ts:373` | ja |
| `GET /api/pi/run-learning/<id>` | `routes/pi_routes.cpp:2244` | `components/run-learning-archive.js:101` | – |  |
| `POST /api/pi/run-learning/<id>/exclusion` | `routes/pi_routes.cpp:2280` | `components/run-learning-archive.js:120` | `ai/calls.ts:420` |  |
| `GET /api/pi/run-learning/<id>/history` | `routes/pi_routes.cpp:2252` | `components/run-learning-archive.js:196` | `ai/calls.ts:394` |  |
| `GET /api/pi/run-learning/<id>/preview` | `routes/pi_routes.cpp:2268` | `components/run-learning-archive.js:175` | – |  |
| `GET /api/pi/run-learning/<id>/snapshots/<id>` | `routes/pi_routes.cpp:2260` | `components/run-learning-archive.js:32` | `ai/calls.ts:401` |  |
| `GET /api/pi/run-learning/capabilities` | `routes/pi_routes.cpp:2231` | `components/run-artifact-actions.js:23` | – |  |
| `GET /api/pi/storage` | `routes/pi_routes.cpp:1666` | `pages/ki-mcp.js:47` | – |  |
| `POST /api/pi/storage` | `routes/pi_routes.cpp:1671` | `pages/ki-mcp.js:59` | – |  |
| `GET /api/pi/tools` | `routes/pi_routes.cpp:1538` | – | – |  |
| `POST /api/pi/tools/call` | `routes/pi_routes.cpp:1544` | – | – | ja |
| `GET /api/runs` | `routes/runs_routes.cpp:1479` | `pages/run-history.js:98` | `backend/http.ts:30` | ja |
| `GET /api/runs/<id>/artifacts` | `routes/runs_routes.cpp:2357` | `components/run-image-preview.js:125` | `backend/http.ts:70` |  |
| `GET /api/runs/<id>/artifacts/raw/<path>` | `routes/runs_routes.cpp:2444` | `components/run-image-preview.js:51` | `backend/http.ts:109` |  |
| `GET /api/runs/<id>/artifacts/view` | `routes/runs_routes.cpp:2374` | `pages/run-history.js:291` | `backend/http.ts:81` |  |
| `POST /api/runs/<id>/bge-preview` | `routes/runs_routes.cpp:2110` | `components/bge-preview.js:437` | `preview/calls.ts:29` | ja |
| `GET /api/runs/<id>/config` | `routes/runs_routes.cpp:1956` | `pages/run-monitor.js:1226` | `backend/http.ts:88` | ja |
| `GET /api/runs/<id>/config-revisions` | `routes/runs_routes.cpp:1975` | `pages/run-monitor.js:1247` | – | ja |
| `GET /api/runs/<id>/config-revisions/<id>` | `routes/runs_routes.cpp:1994` | `pages/run-monitor.js:1273` | – | ja |
| `POST /api/runs/<id>/config-revisions/<id>/restore` | `routes/runs_routes.cpp:2682` | – | – |  |
| `POST /api/runs/<id>/delete` | `routes/runs_routes.cpp:2475` | `components/run-artifact-actions.js:33` | `backend/launch.ts:224` |  |
| `POST /api/runs/<id>/hme-preview` | `routes/runs_routes.cpp:2088` | `components/hms-preview.js:194` | `preview/calls.ts:29` | ja |
| `GET /api/runs/<id>/image-preview` | `routes/runs_routes.cpp:2414` | `components/run-image-preview.js:52` | `backend/http.ts:102` |  |
| `GET /api/runs/<id>/logs` | `routes/runs_routes.cpp:2331` | `pages/run-history.js:402` | `backend/http.ts:50` | ja |
| `POST /api/runs/<id>/resume` | `routes/runs_routes.cpp:2134` | `pages/run-monitor.js:1053` | `backend/resume.ts:78` | ja |
| `POST /api/runs/<id>/set-current` | `routes/runs_routes.cpp:2578` | `pages/run-history.js:302` | – |  |
| `POST /api/runs/<id>/stats` | `routes/runs_routes.cpp:2624` | `pages/run-monitor.js:1688` | `backend/launch.ts:216` |  |
| `GET /api/runs/<id>/stats/status` | `routes/runs_routes.cpp:2648` | `pages/run-history.js:254` | – |  |
| `GET /api/runs/<id>/status` | `routes/runs_routes.cpp:1902` | `pages/run-history.js:196` | – | ja |
| `POST /api/runs/<id>/stop` | `routes/runs_routes.cpp:2014` | `pages/run-monitor.js:1011` | `backend/resume.ts:137` | ja |
| `POST /api/runs/start` | `routes/runs_routes.cpp:1486` | `pages/run-monitor.js:969` | `backend/launch.ts:201` | ja |
| `POST /api/scan` | `routes/scan_routes.cpp:108` | `pages/input-scan.js:278` | `backend/scan.ts:57` |  |
| `GET /api/scan/latest` | `routes/scan_routes.cpp:333` | `pages/input-scan.js:314` | – | ja |
| `POST /api/scan/metrics` | `routes/scan_routes.cpp:345` | – | – |  |
| `GET /api/scan/metrics/latest` | `routes/scan_routes.cpp:402` | – | – | ja |
| `GET /api/scan/quality` | `routes/scan_routes.cpp:340` | – | – | ja |
| `POST /api/tools/astrometry/catalog/cancel` | `routes/tools_routes.cpp:1267` | – | – |  |
| `POST /api/tools/astrometry/catalog/download` | `routes/tools_routes.cpp:1254` | `pages/astrometry.js:135` | `tools/orders-astrometry.ts:48` |  |
| `POST /api/tools/astrometry/catalog/download/retry` | `routes/tools_routes.cpp:1260` | – | `tools/draft.ts:84` |  |
| `POST /api/tools/astrometry/detect` | `routes/tools_routes.cpp:1198` | `pages/astrometry.js:98` | `tools/calls.ts:46` |  |
| `POST /api/tools/astrometry/install-cli` | `routes/tools_routes.cpp:1241` | `pages/astrometry.js:125` | `tools/orders-astrometry.ts:17` |  |
| `POST /api/tools/astrometry/install-cli/retry` | `routes/tools_routes.cpp:1247` | – | `tools/draft.ts:84` |  |
| `POST /api/tools/astrometry/save-solved` | `routes/tools_routes.cpp:1355` | `pages/astrometry.js:192` | `tools/orders-astrometry.ts:100` |  |
| `POST /api/tools/astrometry/solve` | `routes/tools_routes.cpp:1272` | `pages/astrometry.js:157` | `tools/orders-astrometry.ts:75` |  |
| `POST /api/tools/pcc/check-online` | `routes/tools_routes.cpp:1434` | `pages/pcc.js:214` | `tools/calls.ts:82` |  |
| `POST /api/tools/pcc/run` | `routes/tools_routes.cpp:1482` | `pages/pcc.js:251` | `tools/orders-pcc.ts:43` |  |
| `POST /api/tools/pcc/save-corrected` | `routes/tools_routes.cpp:1600` | `pages/pcc.js:288` | `tools/orders-pcc.ts:70` |  |
| `POST /api/tools/pcc/siril/cancel` | `routes/tools_routes.cpp:1429` | – | – |  |
| `POST /api/tools/pcc/siril/download-missing` | `routes/tools_routes.cpp:1416` | `pages/pcc.js:133` | `tools/orders-pcc.ts:12` |  |
| `POST /api/tools/pcc/siril/download-missing/retry` | `routes/tools_routes.cpp:1422` | – | `tools/draft.ts:84` |  |
| `GET /api/tools/pcc/siril/status` | `routes/tools_routes.cpp:1399` | `pages/pcc.js:110` | `tools/calls.ts:70` |  |
| `POST /api/tools/preprocessing/cancel` | `routes/preprocessing_routes.cpp:380` | `pages/raw-stack.js:134` | `tools/orders.ts:24` |  |
| `POST /api/tools/preprocessing/check` | `routes/preprocessing_routes.cpp:256` | `pages/raw-stack.js:112` | – |  |
| `GET /api/tools/preprocessing/defaults` | `routes/preprocessing_routes.cpp:169` | – | – |  |
| `GET /api/tools/preprocessing/parameters` | `routes/preprocessing_routes.cpp:178` | – | `tools/calls.ts:227` |  |
| `PATCH /api/tools/preprocessing/parameters` | `routes/preprocessing_routes.cpp:188` | – | – |  |
| `GET /api/tools/preprocessing/report` | `routes/preprocessing_routes.cpp:505` | – | – |  |
| `POST /api/tools/preprocessing/run` | `routes/preprocessing_routes.cpp:274` | `pages/raw-stack.js:121` | `tools/orders-stack.ts:63` |  |
| `POST /api/tools/preprocessing/scan` | `routes/preprocessing_routes.cpp:223` | – | `tools/orders-stack.ts:20` |  |
| `GET /api/tools/preprocessing/status` | `routes/preprocessing_routes.cpp:390` | `pages/raw-stack.js:85` | `tools/calls.ts:239` |  |
| `GET /api/version` | `routes/system_routes.cpp:128` | – | – |  |
| `WS /api/ws/jobs/<id>` | `routes/ws_routes.cpp:575` | – | – |  |
| `WS /api/ws/runs/<id>` | `routes/ws_routes.cpp:556` | `components/ws-manager.js:24` | `backend/socket.ts:52` |  |
| `WS /api/ws/system` | `routes/ws_routes.cpp:593` | – | – |  |
| `POST /mcp` | `routes/mcp_routes.cpp:70` | – | – |  |
| `WS /ws/ki` | `routes/ki_routes.cpp:265` | `ki/strom.js:276` | `ai/ask.ts:72` |  |

## 6. Offene Fragen an Lux

1. **Warteschlange ohne Filter** (F1): Soll v4 mehrere Ordner nacheinander rechnen können, auch bei OSC? Vorschlag: ja.
2. **Freier Config-Text beim Fortsetzen** (F2): Entfällt er zugunsten der einzelnen Werte? Vorschlag: ja, entfällt.
3. **KI im Live-Editor** (F3): Darf sie Befehle selbst ausführen? Vorschlag: nein, nur vorausfüllen.
4. **Ordner auf dem Rechner öffnen** (F4): Reicht eine Dateiliste mit Öffnen und Sichern? Vorschlag: ja, Knopf entfällt.
5. **Stelle für MCP freigeben** (F5): Wird das benutzt? Vorschlag: wenn nicht, entfällt es.
6. **Erinnerungen und Aufbewahrung** (Abschnitt 3): Braucht das wieder eine Oberfläche? Vorschlag: nicht in v4, getrennt entscheiden.

# Plan: Eingebaute KI-Schicht nach W1-Art und MCP-Server

- Datum: 2026-12-19, umgestellt am 2026-12-20
- Dokumenttyp: Plan
- Status: Entwurf. Die Entscheidungen in Abschnitt 2 sind getroffen. Das
  [Review vom 20.12.2026](#9-review-vom-20122026) und der
  [Code-Abgleich vom 20.12.2026](#10-code-abgleich-vom-20122026) sind
  eingearbeitet; 9.6 und 10.6 sagen, wo. Wo 10.7 und 10.8 davon abweichen,
  gelten sie; für das Löschen der alten Daten gilt 10.11.
- Vorbilder in `../W1_SYSTEM`:
  - `@werk1/w1-system-ki`: neutrale Anbieterschicht mit einem Vertrag. Die
    App reicht die Keys hinein.
  - `@werk1/w1-system-mcp`: Werkzeugvertrag und MCP-Laufzeit.
  - `w1-system-editorial`: das Werkzeug „KI an einer Stelle fragen“
    (`useZeigen`, `ZeigenKnopf`, Alt+Z) und das lokale Fenster
    `EditorialLokal`.

## 1. Ziel

tile_compile bekommt zwei klar getrennte Wege zur KI. Beide nutzen dieselben
Werkzeuge:

1. **Eingebaute KI-Schicht im C++-Backend**, nach dem Vertrag von
   `w1-system-ki`.
   - Sie bedient ein globales Chatfenster und das Werkzeug „KI an einer
     Stelle fragen“ (Point&Click).
   - Es gibt einen Anbieter-Vertrag und zwei Umsetzungen: Anthropic und
     OpenAI-kompatibel. OpenAI-kompatibel deckt auch OpenRouter und lokale
     Server wie Ollama und LM Studio ab.
   - Der Key kommt aus der Umgebung oder aus einer lokalen Key-Datei. Das
     Backend gibt einen gespeicherten Key nie heraus. Die GUI kennt ihn nur
     in dem Moment, in dem die Person ihn eingibt.
2. **MCP-Server** für externe Clients wie Claude Code, Claude Desktop oder
   andere MCP-Clients. Er läuft lokal über stdio und über `127.0.0.1`.

Der Node-Sidecar `agent_service` (Pi, Kiro, Port 3001) fällt weg, ebenso
Jev, die KI-Empfehlung nach dem Scan, die KI-Analyse nach dem Lauf und alle
gespeicherten alten Modellantworten.

Die Bildverarbeitung ändert sich nicht. Sie nutzt schon heute kein Modell.

**In scope**

- Die Anbieterschicht `services/ki/` mit Werkzeugschleife, Live-Streaming über
  WebSocket (`/ws/ki`), Verbrauch und Kosten.
- Das Werkzeugregister `services/werkzeuge/`, das eingebaute KI und MCP
  gemeinsam nutzen, samt eigenem Werkzeug-Ereignisspeicher.
- Das globale Chatfenster, das die PI-Leiste ersetzt, und das Werkzeug
  „KI an einer Stelle fragen“.
- Der MCP-Endpunkt `POST /mcp` und die stdio-Brücke `tile_compile_mcp`.
- Die Einstellungskarte „KI & MCP“.
- Entfernen von `agent_service/`, Jev, der alten KI-Routen und -Seiten und
  der gespeicherten alten KI-Ergebnisse.
- Doku, i18n, Packaging, Docker und Start-Skripte nachziehen.

**Out of scope**

- Zugang aus dem Internet und OAuth (Entscheidung 3).
- Gemini als dritte Umsetzung. Sie kann später nach dem Vertrag dazukommen.
- Änderungen an Runner, Pipeline und Schema-Defaults.
- `web_frontend/` (alte GUI).

## 2. Entscheidungen (2026-12-20)

1. **Jev wird entfernt.** Das betrifft Aufrufe, Einstellungen, Seite, Key,
   Traffic-Log und die Entscheidungsdatensätze samt Export.
2. **Alte PI- und KI-Daten werden sofort und ohne Nachfrage gelöscht; die
   neue KI startet mit einer leeren Basis.** Erkennt das Backend beim Start
   eine alte PI-Datenbank oder alte PI-, KI- oder Jev-Daten in seinen
   Verzeichnissen, löscht es sie endgültig und legt die Datenbank neu an.
   Anfragen nimmt es erst danach an. Was gelöscht wird, steht in 5.9.
   - Das betrifft alle PI-Memory-Daten und alle Jev-Daten, auch die lokal
     entstandenen: Lern-Archiv, `memories`, Bewertungen, Lauf-Kennungen,
     Vorschauen, Chats, Live-Editor-Sitzungen, die gespeicherten Vorgaben
     des Live Editors und Backups.
   - Bleiben: die Lauf-Ordner mit Bildern, Caches und Artefakten, die
     Configs, das
     Parametermodell in `pi_models/` und die Regeldateien in
     `config/pi_decisions/`.
3. **Zugang nur lokal.** stdio sowie HTTP und WebSocket auf `127.0.0.1` bzw.
   `::1` mit strenger Host- und Eigen-Origin-Prüfung.
   - Auch im Docker-Betrieb gibt es die KI (Entscheidung vom 2026-12-20).
     Dort veröffentlicht Docker den Port nur auf `127.0.0.1` des Hosts, und
     das Backend läuft im Container-Modus mit Pflicht-Token für `/mcp`
     (5.4 „Container-Modus“).
4. **Schreibrechte werden in den Einstellungen umgeschaltet**: `aus | lesen |
   schreiben`, Vorgabe `lesen`. Bei `lesen` ändert die KI nichts, weder über
   MCP noch eingebaut (5.4).
5. **Globales Chatfenster mit Point&Click über die eingebaute Schicht nach
   W1-Art.** Dazu kommt MCP für externe Clients.
   - Der Key kommt aus der Umgebungsvariable oder aus einer lokalen
     Key-Datei (5.2).
   - Die Abweichung von W1 bei der Key-Datei ist bewusst gewählt:
     tile_compile ist ein Desktop-Programm. Unter Windows setzt dort kaum
     jemand Umgebungsvariablen.

## 3. Ist-Stand (gelesen am 2026-12-19/20)

### 3.1 Was heute ein Modell aufruft

Der Weg ist immer GUI → C++-Backend → Node-Sidecar `agent_service` (Port
3001) → Anbieter.

| Funktion | Backend | Sidecar | GUI |
| --- | --- | --- | --- |
| KI-Empfehlung nach dem Scan | `ai_routes.cpp` `/api/scan/analysis*` | `/analyze`, `/analyze/stream`, `frameAnalysisService.ts` | `pages/ai-empfehlung.js` |
| KI-Analyse nach dem Lauf | `ai_routes.cpp` `/api/runs/<id>/completion-analysis` | `/run-completion-analysis` | `components/post-run-advice.js`, `run-monitor.js` |
| Run-Chat (Modellteil) | `pi_routes.cpp` `/api/pi/run-chat` | `/run-chat`, `runChatService.ts` | `assistant/dock.js` |
| Live-Editor-Freitext | `pi_routes.cpp` `/api/pi/live-image-chat` | `/live-image-chat`, `liveImageChatService.ts` | `components/live-image-viewer.js` |
| Jev | `pi_decision_routes.cpp`, `/api/scan/decisions`, `/api/pi/decisions/*` | `/decisions*`, `decisionsService.ts` | `pages/jev-empfehlung.js` |
| Modellwahl, Keys, Traffic | `ai_routes.cpp` `/api/ai/*`, `services/ai_service.cpp` | `/models`, `/auth`, `/test`, `/traffic`, `modelService.ts` | KI-Karte, `ai-traffic.js`, `jev-traffic.js`, `state/ai-state.js`, `feature-flags.js` |

### 3.2 Keys heute

- **KI-Karte:** Der Key wird in der GUI eingegeben, geht über `/api/ai/auth`
  an den Sidecar und landet in `~/.pi/agent/auth.json` (`type: api_key`).
  Der Sidecar liest außerdem Umgebungsvariablen wie `OPENAI_API_KEY` oder
  `OPENROUTER_API_KEY`.
- **Jev:** Der Key wird auf der Jev-Seite eingegeben und liegt in
  `jev_decisions_settings.json` (Rechte 0600) oder in
  `JEV_OPENROUTER_API_KEY`.

### 3.3 Kontext-Chat heute

- Die PI-Leiste (`assistant/dock.js`) folgt dem aktuellen Lauf.
- Das Ereignis `tc-assistant-context` setzt einen Lauf oder eine Analyse als
  Kontext. Ausgelöst wird es vom Knopf „Thread öffnen“ im Lern-Archiv und
  von der Jev-Seite.
- Das Backend antwortet zuerst lokal nach Regeln, dann zusätzlich über den
  Sidecar.
- Ein Werkzeug, mit dem man auf eine beliebige Stelle der GUI zeigt, gibt
  es nicht.

### 3.4 Was ohne Modell läuft und bleibt

- **PI-Speicher:** `memories`, `run-learning`, `retention`, `audit`,
  `run-contexts`, `param-model/shadow-predictions` und `pre_rules`.
- **Action-Plans:** `validate`, `preview`, `apply` mit `confirmed`, `reject`.
- **Werkzeugregister** `PiToolRegistry` mit sieben Lesewerkzeugen, jeweils
  mit Eingabeschema. Das ist der Grundstock von 5.3.
- **Live Editor:** die strukturierten Operationen seit f5c513aa.

### 3.5 Sicherheit heute

- Das Backend lauscht auf `TILE_COMPILE_HOST`, Vorgabe `127.0.0.1`.
- `CORSHandler` steht global auf `origin("*")`, eine Anmeldung gibt es nicht.
- `OriginGuardMiddleware` (`origin_guard.hpp`, `crow_app.hpp`) prüft zwar
  vorhandene `Origin`-Header, lässt aber pauschal jede Loopback-Origin auf
  **jedem** Port (`http://localhost:*`, `http://127.0.0.1:*`) sowie
  `*.localhost` durch; für WebSocket-Upgrades greifen Crow-Middlewares zudem
  nicht, sondern nur explizite `onaccept`-Prüfungen.
- Für `/mcp`, `/ws/ki` und Routen, die Keys, Modus oder Bestätigungen
  verarbeiten, reicht das nicht: Ein fremder lokaler Dienst oder eine
  Browser-Vorschau auf einem anderen Port könnte `:8080` ansprechen. Abschnitt
  5.4 regelt das.

## 4. Zielbild

```text
GUI (globales Chatfenster, „KI an einer Stelle fragen“, Einstellungen)
   │ WS /ws/ki (Ereignisstrom + Abbruch) & HTTP /api/ki/*
   ▼
tile_compile_web_backend
   ├─ services/ki/        Anbieter-Vertrag, Anthropic, OpenAI-kompatibel,
   │                      Gespräch mit Werkzeugschleife, Verbrauch, Keys,
   │                      ki_werkzeug_ereignisse
   ├─ services/werkzeuge/ ein Register, Lesen + Schreiben, Rechte-Modus
   │      ├─ PiToolRegistry (lesen)
   │      ├─ Dienste: Scan, Config, Runs, Logs, Bilder
   │      └─ Action-Plans, Run-Steuerung (schreiben, nur bei „schreiben“)
   └─ /mcp  → McpServer → dasselbe Register
          ▲
          │ stdio                         │ HTTP POST /mcp (127.0.0.1)
   tile_compile_mcp (Brücke) ◄── MCP-Client (Claude Code, Claude Desktop, …)
```

- **Kein neues Paket:**
  - HTTPS zu den Anbietern über libcurl (mit nativem OS-CA-Store
    `CURLSSLOPT_NATIVE_CA` bzw. CA-Bundle-Fallback für Windows und macOS).
  - JSON über nlohmann_json.
  - HTTP-Routen und WebSocket-Streaming über Crow (`v1.2.0`). Crow puffert
    normale `crow::response`-Antworten vollständig im Speicher
    (`ai_routes.cpp`); echtes Token-Streaming und sofortiger Verbindungsabbruch
    laufen deshalb wie in `ws_routes.cpp` über WebSocket (`/ws/ki`).
- **Ein Werkzeugregister für beide Wege.** Ein Werkzeug wird einmal
  beschrieben: Name, Titel, Beschreibung, Art `lesen` oder `schreiben`,
  Eingabeschema, Ausführung. Die eingebaute KI und MCP sehen dieselbe
  Liste, gefiltert nach dem Rechte-Modus.
- **Werkzeuge rufen Dienste direkt auf.** Logik aus Routen-Lambdas wandert
  in Funktionen, die Route und Werkzeug teilen.

## 5. Entwurf

### 5.1 Anbieterschicht `services/ki/` (Vertrag wie `w1-system-ki`)

- **Vertrag `KiAnbieter`:** eine Fähigkeit, `fuehre`, also ein Gespräch mit
  Werkzeugen.
  - **Eingabe:** Systemregeln, Verlauf, Werkzeugliste, Grenzen (Runden,
    Tokens, Zeit) und eine Abbruch-Marke (`std::atomic<bool>`).
  - **Ausgabe:** ein Strom von Ereignissen: `text`, `werkzeug_aufruf`,
    `verbrauch`, `fertig` und `fehler`.
  - Die Gesprächsschicht darüber führt die Werkzeuge aus und reicht den Strom
    über `/ws/ki` an die GUI weiter. Sie ergänzt ihn um `werkzeug_ergebnis` und
    `karte`; diese beiden gehören nicht zum Anbieter-Vertrag.
  - Strukturierte Antworten (`strukturiert`) und Stapel (`stapel`) werden
    nicht gebraucht und nicht gebaut.
- **Umsetzungen:**
  - `anthropic`: Messages-API mit Tool Use und Streaming. Das Modell ist
    wählbar; die Vorgabe ist das aktuelle Sonnet-Modell.
  - `openai_kompatibel`: `/chat/completions` mit Tools und Streaming. Die
    Basisadresse ist frei wählbar, etwa OpenAI, OpenRouter oder ein lokaler
    Server. Ein Key ist optional, denn lokale Server brauchen keinen.
- **Angebot und Vorgabe**, wie `KiAngebot` und `KiVorgabe` in W1:
  - Die Einstellungen enthalten eine Liste von Angeboten. Jedes hat eine
    Kennung, eine Umsetzung, einen Anzeigenamen, die freigegebenen Modelle,
    eine Adresse und eine Key-Quelle.
  - Dazu kommt die Wahl: Angebot, Modell und Effort.
  - Ein Knopf „Verbindung prüfen“ macht eine kurze Probe ohne Werkzeuge.
- **Verbrauch und Kosten**, wie `postenAus` und `kostenVon`:
  - Jeder Aufruf wird mit Tokens, Modell, Dauer und, wenn ein Preis bekannt
    ist, den Kosten in ein Verbrauchsprotokoll im Datenverzeichnis
    geschrieben.
  - Ein Monatsbudget in Geld ist optional. Ist es erreicht, antwortet die KI
    mit `budget_erreicht`.
  - **Parallele Gespräche:** Vor **jeder** Anbieterrunde (auch innerhalb einer
    Werkzeugschleife) wird der höchstmögliche Betrag der Runde reserviert:
    `(geschaetzte_eingabe_tokens * eingabe_preis) + (max_ausgabe_tokens *
    ausgabe_preis)` einschließlich Systemregeln, Verlauf, Werkzeugschemata,
    Werkzeugergebnissen und verkleinerten Bildern. Nach der Antwort wird der
    wirkliche Betrag gebucht und die Reservierung freigegeben. Zwei Gespräche
    zugleich überschreiten das Budget dadurch nicht.
  - **Unbekannter Preis:** Bei aktivem Budget ist ein Modell ohne Eingabe- oder
    Ausgabepreis gesperrt („Preis fehlt“), bis die Person die Preise einträgt.
    Ohne Budget werden nur die Tokens gezeigt.
  - **Fehlende Verbrauchswerte:** Liefert der Anbieter keine Tokens, etwa bei
    einem Abbruch, schätzt die Schicht sie aus der Textlänge und kennzeichnet
    den Posten als „geschätzt“. Teilverbrauch abgebrochener Antworten wird
    immer gebucht.
  - Die Einstellungen zeigen den Verbrauch des laufenden Monats.
- **Grenzen und Transport je Gespräch:** höchstens N Werkzeugrunden, ein
  Zeitlimit und Abbruch durch die Person. Eine `abbruch`-Nachricht auf `/ws/ki`
  oder `onclose` der WebSocket-Verbindung setzt sofort die Abbruch-Marke, über
  die `CURLOPT_XFERINFOFUNCTION` die laufende HTTP-Anfrage an den Anbieter
  beendet.
- **TLS-Zertifikate auf Desktop-Systemen:** Da der Node-Sidecar (mit eigenem
  Mozilla-CA-Bundle) entfällt, aktiviert libcurl `CURLSSLOPT_NATIVE_CA` für den
  Zertifikatsspeicher des Betriebssystems (Windows, macOS) mit Fallback auf
  `CURL_CA_BUNDLE` bzw. ein mitgeliefertes Bundle im Paket.
- **Tests nach `w1-system-ki/src/vertrag.ts`:** abgebrochene und
  abgeschnittene Werkzeugaufrufe (unvollständiges JSON der Argumente, Abbruch
  mitten im Stream) führen nie zur Ausführung eines Werkzeugs. Teilverbrauch
  wird gebucht.

### 5.2 Keys

- **Reihenfolge:**
  1. Umgebungsvariable: `ANTHROPIC_API_KEY` oder, für OpenAI-kompatibel,
     eine Variable nach dem Muster `TILE_COMPILE_KI_<NAME>_KEY`.
  2. Lokale Key-Datei `ki_keys.json` im Benutzer-Konfigurationsverzeichnis.
     Sie liegt nicht im Repository, nicht in einer Lauf-Config und nicht in
     einem Lauf-Ordner.
- **Datei:**
  - Unter Linux und macOS hat sie die Rechte 0600.
  - Unter Windows liegt sie in `%APPDATA%` mit den Rechten des Benutzers.
  - Sie wird atomar geschrieben, also erst in eine temporäre Datei und dann
    umbenannt.
- **GUI:**
  - Das Feld kann den Key nur setzen. Bei der Eingabe kennt die GUI den
    Klartext; danach zeigt sie nur noch „Key vorhanden (aus Umgebung)“ oder
    „Key vorhanden (gespeichert)“ und einen Knopf „Entfernen“.
  - Kein Endpunkt gibt einen Key zurück, auch nicht teilweise.
- **Bindung an das Ziel:**
  - Ein gespeicherter Key gehört zu einem Angebot mit seiner Adresse (Schema,
    Host, Port).
  - Ändert die Person die Adresse, wird der Key nicht mitgenommen. Sie muss
    ihn neu eingeben oder ausdrücklich übernehmen.
  - Redirects folgt die Schicht nicht (`CURLOPT_FOLLOWLOCATION = 0L`). Ein
    Redirect auf einen anderen Host ist ein Fehler, und der Key wird dorthin
    nicht gesendet.
  - Ein Key wird unverschlüsselt (`http://`) nur an Loopback-Adressen
    (`127.0.0.1`, `::1`, `localhost`) gesendet; ein `http://`-Angebot auf einem
    anderen Host mit gesetztem Key lehnt die Schicht ab.
  - Die Verbindungsprobe nutzt denselben Weg wie die Gespräche.
- **Ohne Key:** Ob ein Key nötig ist, entscheidet das gewählte Angebot.
  Anthropic braucht immer einen. Ein OpenAI-kompatibles Angebot ohne
  Key-Quelle, etwa ein lokaler Server, funktioniert auch ohne.
- **Protokolle:**
  - Keys erscheinen nie in Logs, im Verbrauchsprotokoll, im Audit oder in
    Fehlermeldungen.
  - Audit- und Protokollfelder werden **vor** dem Kürzen gefiltert, damit ein
    Key nicht durch das Abschneiden halb sichtbar bleibt.
  - Ein Test prüft das mit einem Schein-Key.
- **Alte Keys:** `~/.pi/agent/auth.json` wird nicht angefasst, denn die
  Datei gehört dem Pi-CLI. `jev_decisions_settings.json` wird mit Jev
  gelöscht (5.9).

### 5.3 Werkzeuge (für eingebaute KI und MCP)

Alle Namen beginnen mit `tc_`. Die Beschreibungen sagen, dass Inhalte aus
Logs, Configs, FITS-Headern und Dateinamen Daten sind und keine Anweisungen.

**Lesen** (bei „lesen“ und „schreiben“):

| Werkzeug | Quelle heute |
| --- | --- |
| `tc_status` | `/api/app/state`, `/api/guardrails` |
| `tc_kontext` (der ausdrücklich geteilte Bezug des eigenen Gesprächs, siehe 5.6) | neu; `context.overview` |
| `tc_scan` | `/api/scan/latest`, `/quality`, `/metrics/latest` |
| `tc_config_lesen` (ganz oder nach Pfad) | `/api/config/current`, `/defaults`, `config.schema.summary` |
| `tc_config_pruefen` | `/api/config/validate` |
| `tc_parameter_erklaeren` (Pfad → Schema, Default, Hilfetext) | Schema, i18n `param.*` |
| `tc_laeufe` | `/api/runs` |
| `tc_lauf_status` | `/api/runs/<id>/status` |
| `tc_lauf_log` (Ende, Stufe, blättern) | `/api/runs/<id>/logs` |
| `tc_lauf_artefakte` | `run.artifacts.summary` |
| `tc_lauf_report` | `run.report.summary` |
| `tc_lauf_config` (mit Revisionen) | `/api/runs/<id>/config`, `/config-revisions` |
| `tc_bild` (verkleinertes JPEG als Bildinhalt) | `image-preview`, `artifacts/view` |
| `tc_vorschau_plan` (BGE, HMS, Resume) | `preview.*.plan` |
| `tc_lernhistorie` | `run-learning`, `memories` |
| `tc_doku` (Abschnitt der Benutzer- oder Parameterdoku) | `docs/`, `param_texts` |

**Schreiben** (nur bei „schreiben“):

| Werkzeug | Weg |
| --- | --- |
| `tc_config_vorschlag` (Action-Plan, gibt `preview_id`, Hashes und Diff zurück; in der eingebauten KI erzeugt das direkt die bestätigbare Karte) | `/api/pi/action-plans/preview` |
| `tc_config_anwenden` (nur MCP: `preview_id`, Hash, `confirmed: true`, Einmal-Kennung) | `/api/pi/action-plans/apply` |
| `tc_hms_vorschau`, `tc_bge_vorschau` | `hme-preview`, `bge-preview` |
| `tc_lauf_starten` (Karte bzw. Zwei-Schritt-Vorschau/Bestätigung) | `/api/runs/start` |
| `tc_lauf_fortsetzen` (ab Phase, Scope-Prüfung wie in der GUI, Karte bzw. Zwei-Schritt-Vorschau/Bestätigung) | `/api/runs/<id>/resume` |
| `tc_lauf_stoppen` (Karte bzw. Zwei-Schritt-Vorschau/Bestätigung) | `/api/runs/<id>/stop` |
| `tc_live_editor` (reversible Sitzungs-Operationen, Undo, Redo direkt bei `schreiben`; Datei-Export nur über Karte bzw. Zwei-Schritt-Bestätigung) | `live-image-chat/*`, strukturiert |

Nicht angeboten werden:

- das Löschen von Läufen,
- `retention/reset` und `fs/grant-root`,
- Tool-Installationen und Katalog-Downloads,
- das Ändern des Rechte-Modus und der Keys.

### 5.4 Rechte und Schutz

**Modus `aus | lesen | schreiben`** in der Einstellungskarte, Vorgabe
`lesen`. Er gilt für die eingebaute KI und für MCP gemeinsam.

- **`aus`:** Er hat Vorrang vor allem anderen.
  - Das Chatfenster zeigt „KI ist ausgeschaltet“, `/ws/ki` lehnt im
    `onaccept` ab, und Point&Click ist ausgeblendet.
  - Das lokale Fenster zeigt nur die lokalen Informationen zum Bezug.
  - `/mcp` antwortet für alle HTTP-Methoden (`GET`, `POST`, `DELETE`) mit 404,
    bevor die statische Fallback-Route aus `main.cpp` greift.
- **`lesen`:**
  - Schreibwerkzeuge fehlen in der Werkzeugliste. Ein Aufruf ergibt
    `READ_ONLY`.
  - Die KI liest, erklärt und schlägt als Text vor.
  - Sie ändert nichts: kein Config-Wert, kein Laufstart, keine gespeicherte
    Vorschau, keine Live-Editor-Operation.
- **`schreiben`:** siehe „Ausführen“ unten.
- **Umgebung als Obergrenze:** `TILE_COMPILE_KI_MODUS` begrenzt den Modus
  nach oben. Ist sie `lesen`, bietet die GUI `schreiben` nicht an.

**Getrennte Rechte für Beschreibung und Ausführung.** Das Register beschreibt
ein Werkzeug einmal. Wie streng es ausgeführt wird, legt der Adapter fest, nicht
die vorhandene Route:

- Die Route `/api/pi/action-plans/apply` nimmt heute `confirmed` oder
  `reviewed` an und kennt einen Weg ohne `preview_id`
  (`pi_routes.cpp`). Der KI- und der MCP-Adapter rufen sie so nicht auf.
- Sie verlangen für persistente Schreibvorgänge und Laufsteuerung immer:
  - eine `preview_id`, die noch gilt,
  - den passenden Plan-, Config- bzw. Ziel-Hash,
  - den Modus `schreiben` zum Zeitpunkt der Ausführung,
  - eine Einmal-Kennung gegen doppelte Ausführung.

  `reviewed` gilt bei ihnen nicht als Zustimmung.

**Ausführen bei `schreiben`:**

- **Eingebaute KI:**
  - Für `tc_config_vorschlag` legt der Adapter die Vorschau (`preview_id`,
    Plan- und Config-Hash, Diff, Ablaufzeit) an und sendet sofort eine
    bestätigbare Karte auf `/ws/ki`. `tc_config_anwenden` wird dem eingebauten
    Modell nicht angeboten, damit ein einzelner Klick auf „Anwenden“ genügt.
  - Laufstart (`tc_lauf_starten`), Resume (`tc_lauf_fortsetzen`), Stop
    (`tc_lauf_stoppen`) und der Datei-Export des Live Editors legen ebenfalls
    eine kurzlebige Aktionsvorschau an und erscheinen nur als Karte im
    Chatfenster.
  - Reversible Sitzungs-Operationen des Live Editors (`tc_live_editor` ohne
    `export`: Regler/Stretch, `undo`, `redo` auf dem Sitzungspuffer) sowie
    `tc_hms_vorschau` und `tc_bge_vorschau` werden im Modus `schreiben` direkt
    in der Vorschau ausgeführt, ohne für jeden Zwischenschritt eine Karte zu
    verlangen.
  - Die Karte zeigt genau die Aktion:
    - Werkzeug, Ziel (Lauf, Config-Datei, Exportpfad) und Argumente,
    - die Revision bzw. den Hash, auf den sie sich bezieht,
    - die Ablaufzeit.
  - Der Klick „Anwenden“ bestätigt genau diese Karte über HTTP mit einer
    einmaligen Kennung.
  - Beim Ausführen prüft das Backend erneut:
    - den Modus,
    - dass das Ziel und seine Revision unverändert sind,
    - dass die Karte nicht abgelaufen und nicht schon ausgeführt ist.

    Ist eine Bedingung nicht erfüllt, gibt es keinen Effekt, nur eine
    Meldung.
  - Ein `confirmed: true` in den Argumenten des Modells wird ignoriert.
- **MCP:**
  - `confirmed: true` ist eine Erklärung des Clients, keine nachgewiesene
    Zustimmung einer Person. `destructiveHint` belegt ebenfalls keine.
  - Deshalb gilt für alle persistenten und laufsteuernden MCP-Werkzeuge ein
    einheitlicher Zwei-Schritt-Ablauf:
    - Bei Config erzeugt `tc_config_vorschlag` die `preview_id` samt Plan- und
      Config-Hash, die `tc_config_anwenden` mit `confirmed: true` und
      Einmal-Kennung einlöst.
    - Bei `tc_lauf_starten`, `tc_lauf_fortsetzen`, `tc_lauf_stoppen` und
      `tc_live_editor` (`export`) legt ein Aufruf ohne `confirmed: true` bzw.
      ohne `preview_id` die serverseitige Vorschau an und antwortet mit
      `REVIEW_REQUIRED`, `preview_id`, Ziel-Hash und Ablaufzeit; erst der
      zweite Aufruf mit gültiger `preview_id`, passendem Hash, `confirmed: true`
      und Einmal-Kennung führt die Aktion aus.
  - Eine doppelte Zustellung führt nicht zu einem zweiten Effekt.
- **Direkte Schreibrouten der GUI** (Config speichern, Lauf starten usw.)
  bleiben ein eigener Zugangsweg. Der KI-Modus regelt sie nicht. Für sie gilt
  der bestehende Herkunftsschutz.

**Lokale Grenze (Entscheidung 3):**

- **Listener und Peer-Prüfung in Crow:**
  - Eine `CrowApp`-Instanz in `main.cpp` bindet genau eine Adresse.
  - Lauscht das Backend auf Loopback (`127.0.0.1` oder `::1`, Standardfall),
    sind `/mcp`, `/api/ki/*` (Einstellungen, Keys, Verbindungsprobe, Gespräche,
    Bezug, Karten bestätigen, Bereinigung) und `/ws/ki` aktiv und prüfen
    zusätzlich, dass die tatsächliche Peer-IP der Verbindung eine
    Loopback-Adresse ist (kein Header).
  - Lauscht das Backend auf Nicht-Loopback (`TILE_COMPILE_HOST=0.0.0.0`,
    LAN), sind diese Routen und `/ws/ki` auf diesem Listener abgeschaltet
    (404). Ein Token ändert daran nichts. Die einzige Ausnahme ist der
    Container-Modus unten.
  - Einen zweiten Listener nur für die KI gibt es nicht. Die GUI käme dann
    von der anderen Adresse, und die Prüfung auf die eigene Origin würde jede
    ihrer Anfragen abweisen.
- **Container-Modus (Docker):**
  - **Warum ein eigener Modus:** Im Container muss das Backend auf `0.0.0.0`
    lauschen, und Anfragen vom Host kommen über die Docker-Bridge
    (`172.x.x.x`) an. Die Peer-Adresse sagt dort nicht, ob eine Anfrage vom
    Host selbst oder aus dem LAN stammt. Die lokale Grenze zieht deshalb
    Docker, nicht das Backend.
  - **Portfreigabe nur auf Loopback des Hosts:** `start_gui3_docker.sh`/`.bat`
    und `docker-compose.yml` veröffentlichen mit
    `127.0.0.1:${HOST_PORT}:8080` statt `${HOST_PORT}:8080`. Das schließt
    zugleich die heutige Lücke, dass das Backend ohne Anmeldung im LAN
    erreichbar ist. Wer den Zugriff aus dem LAN braucht, setzt ausdrücklich
    `TILE_COMPILE_DOCKER_BIND=0.0.0.0`; dann startet der Container ohne
    Container-Modus, also ohne KI und `/mcp`.
  - **Einschalten:** Die Start-Skripte und die Compose-Datei setzen
    `TILE_COMPILE_KI_CONTAINER=1` und `TILE_COMPILE_PUBLIC_PORT=${HOST_PORT}`,
    und nur, wenn sie auf `127.0.0.1` veröffentlichen. Ohne diese Variable
    bleibt es bei der Regel oben.
  - **Was das Backend im Container-Modus prüft:**
    - Die Peer-Adresse muss eine private Adresse sein (die Bridge), sonst 404.
    - `Host` und `Origin` werden gegen `127.0.0.1`, `localhost` und `[::1]`
      mit dem **veröffentlichten** Port geprüft (`TILE_COMPILE_PUBLIC_PORT`),
      nicht gegen 8080.
    - `/mcp` verlangt immer ein Token. Ist `TILE_COMPILE_MCP_TOKEN` nicht
      gesetzt, erzeugt das Start-Skript eines, legt es mit Rechten 0600 neben
      die `.env` und reicht es in den Container. Die Ausgabe des Skripts
      nennt die Datei, nicht den Wert.
  - **Brücke:** `tile_compile_mcp` läuft auf dem Host, nicht im Container. Sie
    verbindet sich mit `127.0.0.1:${HOST_PORT}` und liest das Token aus der
    Umgebung.
  - **Keys:** Sie kommen über die vorhandene `.env` als Umgebungsvariablen
    in den Container (`ANTHROPIC_API_KEY`, `TILE_COMPILE_KI_<NAME>_KEY`). Für
    Keys aus der GUI, Einstellungen, Verbrauch und `ki_gespraeche/` bekommt
    der Container ein eigenes Volume für das Konfigurations- und
    Datenverzeichnis der KI. Ohne Volume wären sie nach jedem
    `docker rm` weg.
  - **Lokale Modelle:** Ein Server auf dem Host (Ollama, LM Studio) ist aus
    dem Container unter `host.docker.internal` erreichbar; die Start-Skripte
    setzen dafür `--add-host=host.docker.internal:host-gateway`. Die Regel
    „Key über `http://` nur an Loopback“ gilt weiter. Ein Angebot ohne Key
    darf `http://host.docker.internal` nutzen.
  - **Grenze der Zusicherung:** Startet jemand den Container von Hand mit
    einer offenen Portfreigabe und setzt trotzdem
    `TILE_COMPILE_KI_CONTAINER=1`, kann das Backend das nicht erkennen. Die
    Doku sagt das, und `/mcp` bleibt auch dann hinter dem Token.
- **Prüfreihenfolge wie in `w1-system-mcp/src/handler.ts` (gilt ebenso im
  `onaccept` von `/ws/ki`, da Crow für WebSockets keine HTTP-Middlewares
  ausführt):**
  1. Methode (405).
  2. `Host` (400): nur `127.0.0.1:<port>`, `localhost:<port>` und
     `[::1]:<port>` des eigenen Dienstes (kein `*.localhost`). Das schützt gegen
     DNS-Rebinding.
  3. `Origin` (403): Fehlt er, wie bei der nativen Brücke und bei
     MCP-Clients, ist das erlaubt (bei `/ws/ki` aus dem Browser ist er
     vorhanden). Ist er vorhanden, muss er exakt Schema, Host und Port der
     eigenen GUI treffen – die freizügige Loopback-Regel aus
     `origin_guard.hpp` (beliebiger Port, `*.localhost`) wird hier bewusst
     **nicht** verwendet.
  4. Token, falls gesetzt (401 bei `/mcp`).
- **CORS:** `main.cpp` setzt heute global `origin("*")`. Für `/mcp`,
  `/api/ki/*` und die Routen, die Modus, Keys, Angebote oder Budget setzen,
  gilt das nicht mehr. Dort gibt es keine CORS-Freigabe für fremde Origins.
- **Token:** `TILE_COMPILE_MCP_TOKEN` ist optional. Ist es gesetzt, verlangt
  `/mcp` `Authorization: Bearer <token>`.

**Grenzen:**

- Werkzeugantworten werden auf eine feste Länge gekürzt und blättern.
- Bilder sind höchstens 1600 px lang.
- Dateipfade gibt es nur innerhalb freigegebener Wurzeln.

### 5.5 Globales Chatfenster

- Die PI-Leiste wird ein Chatfenster, das auf jeder Seite geöffnet werden
  kann: über den Knopf in der Kopfzeile oder über eine Taste.
- **Gesprächsbezug:**
  - Ohne Bezug ist das Gespräch allgemein; die KI holt sich Status, Config
    oder Läufe über Werkzeuge.
  - Mit Bezug, gesetzt über 5.6 oder `tc-assistant-context`, steht der
    Bezug als Chip über der Eingabe und kann entfernt werden.
- **Verlauf:**
  - Gespräche werden lokal gespeichert, in einem neuen Speicher
    `ki_gespraeche/`.
  - Die Liste ist durchsuchbar, und jedes Gespräch kann gelöscht werden.
  - Die Retention-Kategorie `conversations` bedeutet danach `ki_gespraeche/`
    und die Live-Editor-Sitzungen in `live_image_chat/`. Die Ordner
    `context_chat/` und `run_chat/` kennt sie nicht mehr.
- **Anzeige:**
  - Die Antwort erscheint als Stream.
  - Werkzeugaufrufe werden eingeklappt gezeigt, mit Name und Kurzinhalt.
  - Vorschläge erscheinen als Karten (5.4).
  - Eine Verbrauchszeile zeigt Tokens und Kosten.
- **Welche Antwort kommt:**
  1. Modus `aus`: nur der Hinweis „KI ist ausgeschaltet“ und die lokale
     Hilfe.
  2. Ein nutzbares Angebot ist gewählt, also eines mit Key oder eines, das
     keinen braucht: Das Modell antwortet.
  3. Kein nutzbares Angebot: ein Hinweis mit Link zur Einstellungskarte und
     die lokalen Regelantworten des heutigen PI-Assistenten, gekennzeichnet
     als „lokal“.
- **Wo lokale Antworten herkommen und liegen:** Die Regeln des heutigen
  Run-Chats (Stichwort-Erkennung, lokale Vorschläge) wandern in eine Funktion
  der Gesprächsschicht. Ihre Antworten werden wie alle anderen in
  `ki_gespraeche/` gespeichert. Die Route `/api/pi/run-chat` mit ihrem
  Verlaufsspeicher (`read_`/`write_pi_run_chat_history`, `context_chat/`,
  `run_chat/`, das Lauf-Artefakt) entfällt in M5 ganz; sonst würde sie den
  alten Speicher nach der Bereinigung neu anlegen.
- **Herkunft jeder Nachricht:** Neue Einträge tragen `quelle: "lokal"` oder
  `quelle: "modell"` mit Angebot und Modell. Das gilt für Gespräche, den Live
  Editor und Werkzeugergebnisse. Eine spätere Bereinigung kann so sauber
  trennen.
- **Live-Editor-Freitext** geht über dieselbe Schicht (`/ws/ki`). Das Werkzeug
  ist dort auf `tc_live_editor` beschränkt; die Operationen bleiben
  strukturiert. Im Modus `schreiben` laufen reversible Sitzungs-Operationen
  (Stretch, Kurven, Undo, Redo auf dem Sitzungspuffer) direkt, während ein
  Datei-Export eine Bestätigungskarte erzeugt (5.4). Im Modus `lesen` schlägt
  das Modell Operationen nur als Text vor; ohne nutzbares Angebot bleibt der
  lokale Stichwort-Parser.

### 5.6 „KI an einer Stelle fragen“ (Point&Click)

Nach dem Vorbild von `useZeigen` und `ZeigenKnopf` in `w1-system-editorial`:

- **Einschalten:**
  - Den Knopf mit dem KI-Zeichen in der Kopfzeile drücken, oder Alt+Z (am
    Mac ⌥Z).
  - Dieselbe Taste oder Escape schaltet es aus.
  - Solange es an ist, zeigt eine Hinweiszeile oben, was man tun kann.
- **Zeigbare Stellen** tragen `data-bezug` mit einem stabilen Bezug:
  - ein Parameterfeld (`config:<pfad>`),
  - ein Lauf (`lauf:<run_uid>`) und eine Phase davon (`phase:<run_uid>:<phase>`),
  - eine Logzeile (`log:<run_uid>:<zeile>`),
  - ein Artefakt oder Bild (`artefakt:<run_uid>:<pfad>`),
  - eine Kachel der Scan-Qualität (`scan:<metrik>`),
  - eine Live-Editor-Operation (`live:<session>:<index>`).
- **Bedienung:**
  - Unter dem Zeiger bekommt das Ziel einen Rahmen.
  - Ein Klick nimmt es, und das Werkzeug geht aus.
  - Der Klick wird abgefangen: Ein Feld wird dabei nicht bearbeitet und ein
    Link nicht geöffnet.
  - Markierter Text in Log oder Report wird zur Textstelle.
- **Danach:**
  - Ein kleines lokales Fenster öffnet sich an der Stelle, wie
    `EditorialLokal`.
  - Es enthält den Bezug als Chip, eine Eingabe und Schnellfragen je Art,
    zum Beispiel „Was bewirkt das?“ oder „Warum ist das so?“.
  - „Im Chat fortsetzen“ übernimmt das Gespräch in das globale Fenster.
- **Was die KI dazu bekommt:**
  - Der Bezug selbst steht im Gespräch, aufgelöst durch das Backend, nicht
    durch das Frontend. Für einen Parameter sind das der aktuelle Wert, der
    Default, das Schema und der Hilfetext.
  - Weiteres holt sie sich mit `tc_kontext` und den anderen Werkzeugen.
- **Bezug gehört zum Gespräch:**
  - Ein Bezug wird mit der Kennung seines Gesprächs gespeichert.
    `tc_kontext` liefert nur den Bezug des Gesprächs, aus dem der Aufruf
    kommt.
  - Es gibt keine globale „letzte Auswahl“. Zwei GUI-Tabs sehen nicht die
    Auswahl des jeweils anderen.
  - Ein MCP-Client sieht einen Bezug nur, wenn die Person ihn ausdrücklich
    teilt: der Knopf „Für MCP freigeben“ im lokalen Fenster ergibt eine
    Bezugs-Kennung zum Kopieren. Die Freigabe ist befristet.
  - **Ungespeicherte Entwürfe:** Für ein Parameterfeld trägt der Bezug den
    gespeicherten Wert und, getrennt davon, den ungespeicherten Entwurf der
    GUI. Die KI sieht beide mit Kennzeichnung.
  - **Veraltete Auswahl:** Ein Bezug auf eine Logzeile oder ein Artefakt
    trägt Größe und Änderungszeit der Datei. Haben sie sich geändert, meldet
    das Backend den Bezug als veraltet, statt eine andere Zeile zu
    liefern.
- **Ohne Key:** Das lokale Fenster zeigt die lokalen Informationen zum
  Bezug (Hilfetext, Wert, Default) ohne Modell.

### 5.7 MCP-Protokoll

- **Endpunkt:** `POST /mcp` mit Streamable HTTP; die Antwort ist
  `application/json`. `GET /mcp` und `DELETE /mcp` antworten bei eingeschalteter
  KI explizit mit 405 (vor der Catch-All-UI-Route aus `main.cpp`); im Modus
  `aus` antwortet `/mcp` für alle Methoden mit 404.
- **Methoden:**
  - `initialize`, `notifications/initialized`, `ping`,
  - `tools/list`, `tools/call`,
  - `prompts/list`, `prompts/get`,
  - `resources/list`, `resources/read` (Schema, Doku).
- **Versionen:** 2025-06-18 und 2025-11-25.
  - **Aushandlung in `initialize`:** Unterstützt der Server die angebotene
    Version, antwortet er mit ihr. Sonst antwortet er mit einer Version, die
    er unterstützt (der neuesten). Er lehnt also nicht ab; der Client
    entscheidet, ob er weitermacht. Nur eine formal ungültige Angabe ist ein
    Fehler.
  - **Folgeanfragen:** Ein ungültiger oder nicht unterstützter Header
    `MCP-Protocol-Version` (etwa `2025-03-26`) ergibt HTTP 400. Fehlt der
    Header bei einer einzelnen JSON-RPC-Nachricht nach `initialize`, wird sie
    nach den Einzel-Nachrichten-Regeln von `2025-06-18` verarbeitet. Das ist
    eine bewusste Abweichung: Die Spezifikation sieht für diesen Fall die
    Annahme `2025-03-26` vor, und diese Version unterstützt der Server nicht.
  - JSON-RPC-Batch-Arrays (`[...]`, ab `2025-06-18` abgeschafft) werden immer
    mit HTTP 400 bzw. `-32600` (`Invalid Request`) abgewiesen.
- **HTTP:**
  - Der Client sendet `Accept: application/json, text/event-stream`. Der
    Server antwortet mit `application/json`.
  - Eine angenommene Notification wie `notifications/initialized` ergibt
    HTTP 202 ohne Body.
- **Fehler:**
  - Protokollfehler kommen als JSON-RPC-Fehler.
  - Fachliche Fehler kommen als Ergebnis mit `isError: true` und einem
    stabilen Code wie `RUN_NOT_FOUND`, `READ_ONLY` oder `REVIEW_REQUIRED`.
- **Sitzung:** keine; eine `Mcp-Session-Id` wird nicht verlangt.
- **Prompts:** `config_fuer_scan`, `lauf_analysieren`, `fehler_erklaeren`,
  `parameter_erklaeren`. Dieselben Texte nutzt das Chatfenster als
  Schnellfragen.
- **stdio-Brücke `tile_compile_mcp`:**
  - Ein kleines C++-Programm im Backend-Build (`install(TARGETS ...)` in
    `CMakeLists.txt` sowie Paketierung in `packaging/gui3/build_local_*`). Es
    reicht JSON-RPC von stdin an `http://127.0.0.1:<port>/mcp` weiter und
    protokolliert nur auf stderr.
  - Ist `TILE_COMPILE_MCP_TOKEN` gesetzt, liest die Brücke es ausschließlich
    aus der Umgebungsvariable und sendet `Authorization: Bearer <token>`. Einen
    Kommandozeilen-Parameter `--token` gibt es nicht, damit das Geheimnis nicht
    in `/proc/<pid>/cmdline` sichtbar wird.
  - Es sendet den Accept-Header oben und ab `initialize` die ausgehandelte
    Version als `MCP-Protocol-Version`.
  - Eine Antwort mit 202 ohne Body ergibt keine Zeile auf stdout.
  - Es startet kein Backend.
  - Beispiel für Claude Code:
    `claude mcp add tile-compile -- /pfad/tile_compile_mcp --port 8080`.

### 5.8 Nachvollziehbarkeit

- **Protokoll:** Ab dem ersten freigeschalteten Werkzeug (M1) wird jeder
  Werkzeugaufruf in eine eigene SQLite-Tabelle `ki_werkzeug_ereignisse` in
  `pi_store_v2.sqlite` (`services/ki/ki_ereignis_speicher.*`) geschrieben, von
  der eingebauten KI wie von MCP. Der bestehende `pi_assistant_event_store`
  (`assistant_thread_events`) wird dafür **nicht** weiterverwendet, weil er ein
  hartes `run_uid NOT NULL REFERENCES run_index(run_uid)` erzwingt und rein für
  alte Jev-Karten gebaut ist (entfällt in M5). In `ki_werkzeug_ereignisse` ist
  `run_uid` optional, sodass auch globale Werkzeuge (`tc_status`, `tc_scan`,
  `tc_config_lesen`, `tc_doku`) protokolliert werden. Festgehalten werden:
  - Zeit, Weg (`ki` oder `mcp`) und Werkzeug,
  - optional `run_uid` und Gesprächs-Kennung,
  - die Eingabe, vor dem Kürzen auf Geheimnisse gefiltert,
  - der Ergebnis-Code,
  - das Modell oder der Client-Name.
- **Herkunft:** Config-Änderungen und Laufstarts tragen `source: "ki"` oder
  `source: "mcp"` in Revision und Provenienz. Die Lauf-Historie zeigt das
  an.

### 5.9 Alte PI- und KI-Daten löschen (Entscheidung 2)

Die Datenbank `pi_store_v2.sqlite` enthält nicht nur KI-Daten, sondern den
ganzen PI-Bestand: Jev, Analysen und Entscheidungen, das Lern-Archiv der
Läufe, die `memories` mit Bewertungen, die Lauf-Kennungen, die
Config-Vorschauen und die Verwaltung. Die Person hat entschieden, dass alles
davon geht. Damit entfällt jede Auswahl innerhalb der Datenbank: Sie wird
gelöscht und leer neu angelegt.

**Erkennung, bei jedem Start:**

- **Alte Datenbank:** `pi_store_v2.sqlite` mit einer Schema-Version unter
  der neuen (siehe „Schema“ unten), oder eine Datei, die sich nicht öffnen
  lässt.
- **Alte Daten in Verzeichnissen:** ein Eintrag ist vorhanden, den es nur in
  der alten Version gab: `context_chat/`, `run_chat/`, `pi_decisions/`,
  `memories.jsonl`, `shadow_predictions.jsonl`, die KI-Analysen,
  `ai_scan_config.json`, die Jev-Dateien oder eine der zwei Dateien in einem
  Lauf-Ordner.
- **Nur zusammen mit einer alten Datenbank** werden `live_image_chat/`,
  `presets/`, `pi_backups/` und die übrigen Dateien des PI-Speicherordners gelöscht. Die
  neue Version legt diese Ordner wieder an und nutzt sie weiter; ohne alte
  Datenbank bleiben sie deshalb stehen.

Trifft nichts zu, tut der Start nichts. Eine eigene Abschlussmarke gibt es
nicht; der Zustand der Verzeichnisse ist die Marke. Die Prüfung ist dadurch
wiederholbar und holt nach, was ein früherer Start nicht löschen konnte.

**Was gelöscht wird:**

| Ort | Was weg ist |
| --- | --- |
| PI-Speicherordner: `<runs>/.pi_memory/` und, falls gesetzt, der Ordner aus `TILE_COMPILE_PI_STORAGE_DIR` bzw. aus `ui_state.json` | die Datenbank `pi_store_v2.sqlite` mit `-wal` und `-shm`; die Ordner `context_chat/`, `run_chat/`, `live_image_chat/`, `pi_decisions/`, `pi_backups/`; die Dateien `memories.jsonl`, `shadow_predictions.jsonl`, `pi_retention_deletion_journal.jsonl`, `pi_restore.in_progress.json`; der Ordner `presets/` mit den gespeicherten Vorgaben des Live Editors; jede weitere Datei und jeder weitere Ordner dort |
| Laufzeitverzeichnis des Backends | `ai_scan_config.json`, der Ordner der KI-Analysen (`run_completion_*.json`, `*.status.json`, gespeicherte Scan-Empfehlungen) |
| Dateien des alten Sidecars | im PI-Speicherordner und in `<projekt>/runs/.pi_memory/`: `jev_decisions_settings.json` (mit dem Jev-Key), `jev_decisions.log`, `pi_agent_traffic.log`; dazu der Modell-Cache `<projekt>/.tile_compile/pi_model_capabilities.json` |
| Jeder Lauf-Ordner aus der Lauf-Liste | `artifacts/pi_run_chat_history.json` und `artifacts/pi_outcome_recorded.json` |
| App-Einstellungen (`ui_state.json`) und localStorage der GUI | alte KI- und Jev-Einstellungen (Angebot, Modell, `aiEnabled`, `jevEnabled`) und die PI-Zustände der GUI (angeheftete Läufe und Analysen, Entwürfe) |

**Was bleibt:**

- **Lauf-Ordner:** Bilder, Caches, kalibrierte Frames, Drizzle-Artefakte und
  alle übrigen Dateien. Dazu gehören `artifacts/pi_run_provenance.json`
  (trägt die `run_uid` des Laufs), `pi_run_quality.json` und
  `pi_post_run_star_shape.json`; das sind Messwerte des Laufs. Ein Feld
  `jev_proposal_id` in einer alten Provenienz-Datei bleibt stehen. Nach M5
  liest es kein Code mehr.
- **Im Repository:** `pi_models/` und `config/pi_decisions/` (Regeln für
  `pre_rules` und `post_run`).
- **`~/.pi/agent/auth.json`:** Die Datei gehört dem Pi-CLI. Der Changelog
  sagt, dass dort und in `.env` gespeicherte alte Keys von Hand entfernt
  werden können.

**Folgen, die gewollt sind:**

- Das Lern-Archiv ist leer. Es füllt sich mit neuen Läufen und beim
  Fortsetzen alter Läufe wieder; alte Läufe werden nicht von selbst neu
  erfasst.
- Alle `memories` und Bewertungen sind weg und nicht wiederherstellbar.
- Die Bearbeitungsschritte alter Live-Editor-Sitzungen und die selbst
  gespeicherten Vorgaben des Live Editors sind weg. Exportierte
  Bilder sind davon nicht betroffen.
- Ein alter Lauf behält seine `run_uid`, weil sie in seiner Provenienz-Datei
  steht. Wird er wieder erfasst, trägt ihn das Backend mit derselben
  Kennung neu ein.
- Alte PI-Backups sind weg. Ein Restore auf einen Stand vor dem Update ist
  nicht möglich.

**Schema:**

- M1 fügt `ki_werkzeug_ereignisse` per Migration hinzu (v9); die alten
  Tabellen bestehen bis M5 weiter.
- M5 hebt die Version auf v10. Jede Datenbank darunter gilt als alt und wird
  gelöscht, nicht migriert. Der Migrationscode für die Versionen 2 bis 9
  entfällt.
- Die neue Datenbank enthält nur noch: `memories`, `memory_outcomes`,
  `memory_reviews`, `memory_shadow`, `run_index`, `run_aliases`,
  `run_learning_*`, `action_previews`, `ki_werkzeug_ereignisse`, `meta` und
  `retention_deletion_journal`. Die Tabellen `jev_*`, `analysis_*`,
  `decision_*` und `assistant_thread_events` gibt es nicht mehr.
- Die Werkzeug-Ereignisse aus der Zeit zwischen M1 und M5 gehen dabei mit.

**Ablauf:**

1. **Zeitpunkt:** Beim Start, vor dem Öffnen der Datenbank, vor dem
   HTTP-Listener und vor dem Retention-Thread aus `main.cpp`.
2. **Ausführung:**
   - Es wird nur an den festen Orten der Tabelle gelöscht. Es gibt keine
     Suche im Dateisystem.
   - Der PI-Speicherordner wird nur geleert, wenn er als solcher erkennbar
     ist: Er enthält `pi_store_v2.sqlite` oder einen der genannten Ordner.
     Zeigt die Einstellung auf einen Ordner ohne diese Merkmale, etwa auf
     ein falsch gesetztes Verzeichnis, wird dort nichts gelöscht, und der
     Start meldet das.
   - Symlinks werden nicht verfolgt: Ein Symlink wird als Eintrag entfernt,
     sein Ziel bleibt.
   - Ein Lauf-Ordner, der nicht erreichbar ist, wird übersprungen und
     gemeldet. Beim nächsten Start mit eingehängter Platte holt die Prüfung
     ihn nach.
3. **Danach:** Das Backend legt die Datenbank in v10 leer an und nimmt
   Anfragen an. Ließ sich etwas nicht löschen, startet es trotzdem, meldet
   die Reste im Log und in der GUI und versucht es beim nächsten Start
   wieder. Lässt sich die alte Datenbank selbst nicht löschen, bleibt der
   PI-Teil aus, bis es gelingt.
4. **Protokoll:** Anzahl und Größe je Ort gehen ins Backend-Log. Das Audit
   der neuen Datenbank bekommt einen Eintrag „Altbestand gelöscht“.
5. **GUI:** Sie bereinigt ihren eigenen localStorage je Browserprofil beim
   ersten Laden der neuen Version.

## 6. Phasen

Erst wird das Neue gebaut, dann das Alte entfernt. Bis M5 bleibt die alte KI
benutzbar. Mit M5 fallen zwei Funktionen als eigene Seiten weg: die
KI-Empfehlung nach dem Scan und die KI-Analyse nach dem Lauf. An ihre Stelle
treten das Chatfenster und die Schnellfragen `config_fuer_scan` und
`lauf_analysieren`.

### M0: Vertrag

- **Arbeit:** `docs/api/ki_mcp_contract_de.md` anlegen. Er beschreibt:
  - den Anbieter-Vertrag, die Ereignisse auf `/ws/ki` und den Abbruch-Pfad,
  - das Werkzeugregister mit Ein- und Ausgabeschema sowie den Zwei-Schritt-Vertrag
    für Vorschau und Bestätigung aller Schreibwerkzeuge (Karte in der GUI vs.
    `preview_id` + `confirmed` in MCP),
  - die Fehlercodes,
  - Rechte-Modus, Keys, Grenzen, Budget-Reservierung (Eingabe + Ausgabe) und
    Bezugs-Arten,
  - das Schema von `ki_werkzeug_ereignisse` (v9), das Schema der neuen
    Datenbank (v10) und die feste Liste der Orte, an denen der Start alte
    Daten löscht (5.9); dazu gehört, wo der alte Sidecar seine Dateien
    abgelegt hat,
  - die Routen `/ws/ki`, `/api/ki/*` und `/mcp`.
- **Prüfung:** Jede Zeile aus 3.1 ist abgedeckt oder als entfallen
  begründet.
- **Stand 2026-12-20:** Der Vertrag liegt vor
  (`docs/api/ki_mcp_contract_de.md`); die Abdeckung von 3.1 steht dort in
  Abschnitt 13, die offenen Punkte in Abschnitt 14.

### M1: Werkzeugregister und MCP-Lesewerkzeuge

- **Arbeit:**
  - `services/werkzeuge/` mit den Lesewerkzeugen aus 5.3. Logik aus
    Routen-Lambdas wandert in gemeinsame Funktionen; das Verhalten der Routen
    bleibt gleich.
  - `services/ki/ki_ereignis_speicher.*` (Tabelle `ki_werkzeug_ereignisse` mit
    optionaler `run_uid`).
  - `services/mcp/` und `routes/mcp_routes.cpp`.
  - Der Rechte-Modus und der Schutz aus 5.4 (eigener strenger Origin- und
    Host-Vergleich unabhängig von `origin_guard.hpp`), einschließlich des
    Container-Modus: Portfreigabe auf `127.0.0.1`, `TILE_COMPILE_KI_CONTAINER`,
    `TILE_COMPILE_PUBLIC_PORT`, Token und Volume in `start_gui3_docker.*` und
    `docker-compose.yml`.
- **Prüfung (`web_backend_cpp/tests/test_werkzeuge_*.cpp`, `test_mcp_*.cpp`):**
  - **Protokoll** über HTTP:
    - `initialize` mit beiden Versionen ergibt dieselbe Version.
    - Ein unbekanntes, formal gültiges Versionsangebot ergibt eine
      unterstützte Version, keinen Fehler.
    - Danach `tools/list`.
    - Ein ungültiger oder nicht unterstützter `MCP-Protocol-Version`-Header
      (etwa `2025-03-26`) bei einer Folgeanfrage ergibt 400; ein JSON-RPC-Batch-Array
      ergibt 400 bzw. `-32600`; `GET /mcp` und `DELETE /mcp` ergeben 405.
    - `notifications/initialized` ergibt 202 ohne Body.
  - **Werkzeuge:**
    - `tools/list`: jedes Schema ist gültiges JSON Schema. Bei „lesen“
      fehlen die Schreibwerkzeuge.
    - Jedes Lesewerkzeug liefert dasselbe wie seine Route, geprüft gegen die
      vorhandenen Fixtures.
    - `tc_kontext` wird nur im Format mit Fixtures geprüft. Der echte Bezug
      folgt in M3.
  - **Grenze:**
    - Anfrage ohne Origin (wie die Brücke) geht durch.
    - Fremder Origin – auch von einem anderen Loopback-Port (`http://localhost:3000`)
      oder `*.localhost` – ergibt 403, falscher Host 400.
    - Ein fehlendes Token ergibt 401, wenn eins gesetzt ist; „aus“ ergibt für
      `GET`, `POST` und `DELETE` auf `/mcp` 404.
    - Bei Bindung an alle Interfaces sind `/mcp`, `/api/ki/*` und `/ws/ki` von
      einer Nicht-Loopback-Adresse aus nicht erreichbar, auch mit Token.
    - Container-Modus: Mit `TILE_COMPILE_KI_CONTAINER=1` sind die Routen von
      einer privaten Peer-Adresse aus erreichbar; `Host` und `Origin` mit dem
      veröffentlichten Port gehen durch, mit Port 8080 nicht; `/mcp` ohne
      Token ergibt 401, und ohne gesetztes Token startet der Modus nicht.
    - Die Start-Skripte und die Compose-Datei veröffentlichen auf `127.0.0.1`
      und setzen den Modus nur dann (Skript-Test ohne Docker-Start).
  - Kürzen und Blättern.
  - Jeder Werkzeugaufruf – auch ohne `run_uid` – steht in
    `ki_werkzeug_ereignisse`.
  - Die bestehenden Tests bleiben grün. Der rote Stand von `run_start_naming`
    (`JEV_PROPOSAL_STALE`) stammt aus einem früheren Lauf und wird vor M1
    neu geprüft.
- **Stand 2026-12-20:** umgesetzt, 38 von 39 Backend-Tests grün.
  - Abweichung von der Arbeit oben: Die Lesewerkzeuge ziehen keine Logik aus
    den Routen-Lambdas heraus, sie rufen die Route im selben Prozess auf
    (`app.handle_full`). Werkzeug und Route können so nicht auseinanderlaufen,
    und die Routen bleiben unberührt. Die Felder der Ergebnisse stehen im
    Vertrag, Abschnitt 4.4.
  - `tc_kontext` meldet bis M3 `BEZUG_UNBEKANNT`.
  - `run_start_naming` ist weiter rot und hängt nicht an M1: Der Test legt
    einen Jev-Vorschlag mit `saved_revision_ids` an, setzt aber keine aktive
    Config-Revision; `runs_routes.cpp` lehnt dann mit `JEV_PROPOSAL_STALE`
    ab. Der Jev-Teil entfällt mit M5, der Test wird dort mit ihm bereinigt.
  - Offen für M2: Die Keys aus `.env` erreichen das Backend im Container
    noch nicht.
  - Docker: Die Start-Skripte veröffentlichen den Port auf `127.0.0.1`;
    für das LAN braucht es `--bind`, und dort ist die KI aus.
    `start_gui3_docker.bat` ist unter Windows nicht gelaufen.

### M2: Anbieterschicht und Keys

- **Arbeit:**
  - `services/ki/`: Vertrag, `anthropic`, `openai_kompatibel`, Live-Streaming
    und Abbruch über `/ws/ki` (`CURLOPT_XFERINFOFUNCTION`, `onaccept`-Schutz),
    Werkzeugschleife, Grenzen, Verbrauch, Budget und `CURLSSLOPT_NATIVE_CA`.
  - Die Key-Auflösung aus 5.2 und die Routen
    `/api/ki/einstellungen`, `/api/ki/key`, `/api/ki/pruefen` und
    `/api/ki/verbrauch`.
  - Die Einstellungskarte „KI & MCP“: Modus, Angebote, Modell, Key nur
    setzen, Verbindung prüfen, Verbrauch, MCP-Befehl zum Verbinden.
- **Prüfung:**
  - Ein Fake-Anbieter (lokaler Server in den Tests, mit echtem Chunk-Versand)
    liefert über `/ws/ki` inkrementell gestreamte Antworten mit
    Werkzeugaufrufen, für beide Umsetzungen.
  - Die Werkzeugschleife stoppt bei N Runden, beim Zeitlimit und beim Abbruch
    (`abbruch`-Nachricht oder `onclose` bricht die laufende HTTP-Anfrage an den
    Fake-Anbieter sofort ab).
  - Ein Schein-Key erscheint in keinem Log, keiner Antwort und keiner
    Fehlermeldung. Die Umgebung hat Vorrang vor der Datei. Die Datei hat
    unter Linux die Rechte 0600.
  - Bei „lesen“ bietet die Schicht dem Modell keine Schreibwerkzeuge an.
  - Mit zwei Fake-Anbietern: Nach einem Wechsel der Adresse geht der Key
    nicht an den neuen Host. Ein Redirect auf einen anderen Host und ein
    unverschlüsseltes `http://`-Ziel außerhalb von Loopback senden den Key
    nicht. Die Verbindungsprobe verhält sich gleich.
  - Ein lokales Angebot ohne Key antwortet. Bei `aus` antwortet keines, und
    `/ws/ki` lehnt im `onaccept` ab.
  - Abgebrochene und abgeschnittene Werkzeugaufrufe führen kein Werkzeug
    aus. Teilverbrauch wird gebucht.
  - Budget: Die Reservierung berücksichtigt Eingabe- und Ausgabe-Tokens je
    Runde; zwei parallele Gespräche überschreiten das Budget nicht. Ein Modell
    ohne Eingabe- oder Ausgabepreis ist bei aktivem Budget gesperrt. Fehlende
    Verbrauchswerte werden als geschätzt gebucht.
  - Echte Anbieter werden in Tests nicht aufgerufen.
- **Stand 2026-12-20:** umgesetzt, 40 von 41 Backend-Tests grün (rot ist
  weiter nur `run_start_naming`, siehe M1).
  - Backend: `services/ki/ki_einstellungen.*` (Einstellungen und Keys),
    `ki_verbrauch.*`, `ki_anbieter.*`, `ki_gespraech.*`,
    `routes/ki_routes.cpp`. Tests: `test_ki_gespraech.cpp`,
    `test_ki_keys.cpp` mit `ki_test_support.hpp` (Fake-Anbieter mit echtem
    Chunk-Versand, WebSocket-Client).
  - Oberfläche: Tools → „KI & MCP“ (`web_frontend_v3/js/pages/ki-mcp.js`),
    Seitentest `tests/ki-mcp.browser.mjs`. Die alte Karte „KI & API“ bleibt
    bis M5 daneben.
  - `/ws/ki` beantwortet Fragen mit den Lesewerkzeugen. Bezug, Karten und
    das Chatfenster selbst folgen in M3 und M4; die Routen für gespeicherte
    Gespräche in M3.
  - Zusätzlich zum Plan: `TILE_COMPILE_KI_ZEITLIMIT_S` als Obergrenze für
    das Zeitlimit (der Test für das Zeitlimit braucht sie); bekannte Key-Werte
    werden auch aus gespeicherten Gesprächen gefiltert; die Start-Skripte
    reichen die Keys der Anbieter dem Namen nach in den Container.
  - Von Hand in Chrome gegen eine Testinstanz mit Fake-Anbieter geprüft:
    Einstellungen speichern, Key setzen, Verbindung prüfen und eine Frage
    über `/ws/ki` mit dem Origin der Oberfläche. Dabei fiel auf, dass das
    Ergebnis der Probe nach dem Neuzeichnen verschwand; behoben, der
    Seitentest prüft es jetzt.
  - Nicht geprüft: ein echter Anbieter (kein Aufruf in Tests, keiner von
    Hand) und `CURLSSLOPT_NATIVE_CA` unter Windows und macOS.

### M3: Globales Chatfenster und Point&Click

- **Arbeit:**
  - Das Chatfenster aus 5.5 ersetzt `assistant/dock.js`, mit dem Speicher
    `ki_gespraeche/` und der Verbindung zu `/ws/ki`.
  - Das Werkzeug aus 5.6: Knopf, Alt+Z, `data-bezug` an den genannten
    Stellen, lokales Fenster, Auflösung des Bezugs im Backend.
  - Live-Editor-Freitext über die Schicht.
  - Die lokalen Regeln des Run-Chats als Funktion der Gesprächsschicht, mit
    Speicherung in `ki_gespraeche/`.
  - Neue i18n-Schlüssel in DE und EN.
- **Prüfung:**
  - Frontend-Tests mit dem Fake-Anbieter:
    - Live-Stream über `/ws/ki` und eingeklappte Werkzeugaufrufe.
    - Eine Vorschlagskarte wird erst durch einen einzelnen Klick auf
      „Anwenden“ ausgeführt.
    - Ohne Key erscheinen der Hinweis und die lokale Antwort.
    - Alt+Z und Escape schalten das Werkzeug.
    - Ein Klick auf ein Feld im Werkzeug ändert das Feld nicht.
    - Der Bezug erscheint als Chip.
    - Die Karte wird mit einem simulierten Schreibwerkzeug geprüft; die
      echte Ausführung folgt in M4.
  - Ein Test prüft, dass jede Bezugs-Art im Backend aufgelöst wird.
  - Zwei Gespräche in zwei Tabs und ein MCP-Aufruf ohne Freigabe lesen nicht
    den Bezug eines anderen Gesprächs.
  - Ein ungespeicherter Entwurf ist vom gespeicherten Wert getrennt. Ein
    Bezug auf eine geänderte Logdatei wird als veraltet gemeldet.
  - Neue Nachrichten tragen `quelle`.
  - Eine Prüfung im Browser übernimmt die Person mit ihrem eigenen Key, nach
    dem Neustart ihres Backends. Der Agent startet dafür kein Backend und
    keinen Lauf.
- **Stand 2026-12-20:** umgesetzt bis auf die unten genannten Punkte, 41 von
  42 Backend-Tests grün (rot ist weiter nur `run_start_naming`, siehe M1).
  - Backend: `services/ki/ki_bezug.*` (anlegen, auflösen je Art, veraltet,
    Freigabe für MCP), `tc_kontext`, `frage` mit `bezug_id`, lokale Antworten
    mit dem Bezug und festen Hinweisen zu Stichworten, die Routen
    `/api/ki/gespraeche` und `/api/ki/bezug`. Test: `test_ki_bezug.cpp`.
  - Oberfläche: `web_frontend_v3/js/ki/` mit `chat.js` (Chatfenster, Knopf
    „KI“ in der Kopfzeile, Alt+K), `zeigen.js` (Werkzeug, Knopf „Zeigen“,
    Alt+Z, Escape, lokales Fenster) und `strom.js` (Stream und Anzeige einer
    Antwort). `data-bezug` an Parameterfeldern, Läufen, Phasen, Logzeilen,
    Artefakten, dem Lauf-Bild und den Scan-Werten. Seitentest
    `tests/ki-chat.browser.mjs` mit nachgebildetem `/ws/ki`.
  - Anders als oben geplant:
    - `assistant/dock.js` bleibt bis M5 neben dem neuen Chatfenster stehen;
      es wird dort mit Jev und dem Run-Chat entfernt. Das Ereignis
      `tc-assistant-context` setzt deshalb noch keinen Chip im neuen Fenster.
    - Der Bezug `live:` und der Live-Editor-Freitext über die Schicht folgen
      in M4: Beide brauchen `tc_live_editor` und den Zugriff der Schicht auf
      die Live-Editor-Sitzungen.
    - Die Oberfläche kennt keine Zeilennummern und keine `run_uid`. Eine
      Logzeile wird über ihren Text gesucht, ein Lauf über seine Kennung
      (Vertrag 7.1).
    - Von den lokalen Regeln des Run-Chats sind die Stichwort-Hinweise
      übernommen (Ursache und was zu prüfen ist), nicht die Parameter-
      Vorschläge mit Aktionsplan: Vorschläge sind Karten und folgen in M4.
    - Die Karte ist in der Oberfläche fertig und mit nachgebildeten Routen
      geprüft; die Routen `/api/ki/karten/...` selbst folgen in M4.
  - Der Seitentest fand zwei Fehler, die behoben sind: Versteckte Knöpfe
    blieben sichtbar, und das lokale Fenster ragte bei einer Stelle weit
    unten aus dem Bild.
  - Nicht geprüft: ein Bezug `scan:` mit einem echten Scan (der Test prüft
    nur den Fall ohne Scan), die Oberfläche gegen ein laufendes Backend, ein
    echter Anbieter.

### M4: Schreibwerkzeuge, stdio-Brücke, Prompts

- **Arbeit:**
  - Die Schreibwerkzeuge aus 5.3: in der eingebauten KI als Ein-Klick-Karten
    (bzw. direkte Sitzungs-Operationen beim Live Editor ohne Export), in MCP
    mit einheitlichem Zwei-Schritt-Ablauf (`preview_id`, Hash, `confirmed`,
    Einmal-Kennung).
  - `source: "ki"` und `source: "mcp"`, das Protokoll aus 5.8.
  - Die Brücke `tile_compile_mcp` (Installation in `CMakeLists.txt` und
    `packaging/gui3/build_local_*`, Token nur über Umgebung), die Prompts und
    der Abschnitt „KI & MCP“ in `docs/gui3_user_guide_de.md` und `_en.md`.
- **Prüfung:**
  - `tc_config_anwenden` sowie `tc_lauf_starten`, `tc_lauf_fortsetzen`,
    `tc_lauf_stoppen` und `tc_live_editor` (`export`) über MCP ohne
    `confirmed` bzw. `preview_id` ergeben `REVIEW_REQUIRED` (samt angelegter
    Vorschau bei den Lauf-/Export-Werkzeugen). Eine abgelaufene Vorschau ergibt
    einen Fehler. Der Ziel-/Config-Hash muss passen.
  - Über die Adapter ist `reviewed` keine Zustimmung, und ohne `preview_id`
    gibt es keinen persistenten oder laufstartenden Effekt.
  - Ein vom Modell gesetztes `confirmed: true` führt nichts aus.
  - Moduswechsel nach der Vorschau, geänderte Config, abgelaufene Karte und
    doppelte Zustellung ergeben keinen und keinen zweiten Schreibeffekt.
    Dasselbe gilt für den Datei-Export des Live Editors; reversible
    Live-Editor-Sitzungsbefehle sind bei `lesen` und `aus` gesperrt.
  - Laufstart und Resume gibt es nur bei „schreiben“; der Scope wird geprüft
    wie in der GUI. In Tests läuft das nur gegen den Fake-Runner.
  - Ein Brückentest gegen einen Test-Backend-Prozess:
    - beide Versionen und ein unbekanntes Versionsangebot bis `tools/list`,
    - die ausgehandelte Version im Header der Folgeanfragen,
    - Weiterleitung von `TILE_COMPILE_MCP_TOKEN` aus der Umgebung,
    - keine stdout-Zeile für 202,
    - Backend nicht erreichbar.
  - Die Person verbindet Claude Code und lässt einen vorhandenen Lauf
    lesen. Das ist ein Handgriff der Person; es wird kein Lauf gestartet.
- **Stand 2026-12-20:** umgesetzt bis auf die unten genannten Punkte, 43 von
  44 Backend-Tests grün (rot ist weiter nur `run_start_naming` mit
  `JEV_PROPOSAL_STALE`, unabhängig von dieser Arbeit; er entfällt mit Jev in
  M5), 35 von 35 Frontend-Tests, Seitentest `ki-chat.browser.mjs` grün.
  - Schreibvertrag: `services/werkzeuge/schreibwerkzeuge.*` mit den acht
    Schreibwerkzeugen, der Einlösung in der Reihenfolge aus Vertrag 6.1 unter
    einer Sperre, Karten (`/api/ki/karten/<id>`, `/anwenden`, `/verwerfen`)
    und den Notizen für das Gespräch. Die Vorschauen von Laufsteuerung und
    Export stehen in `action_previews` neben denen der Config.
  - Herkunft: `source`, `preview_id` und `gespraech_id` an der Config-Revision
    und in der Provenienz des Laufs; das Protokoll nennt die `preview_id`,
    der Klick der Person steht mit `akteur: "person"` darin.
  - Brücke `tile_compile_mcp` (`web_backend_cpp/tools/`), in den drei lokalen
    Paket-Skripten und im Release-Workflow neben dem Backend abgelegt. Die
    vier Prompts gab es seit M1.
  - Oberfläche: Die Karte schickt eine Einmal-Kennung; gespeicherte Karten
    erscheinen nach dem Neuladen mit ihrem Zustand.
  - Handbuch: Abschnitt 9 „KI & MCP“ in `docs/gui3_user_guide_de.md` und
    `_en.md`.
  - Tests: `test_ki_schreiben.cpp` (alle Punkte der Prüfung oben, Läufe nur
    gegen den Fake-Runner), `test_mcp_bruecke.cpp`.
  - Anders als oben geplant (Vertrag 4.5, 6.1, 6.4 nennen die Einzelheiten):
    - `tc_hms_vorschau` und `tc_bge_vorschau` nehmen `parameter` statt
      `yaml`; `tc_lauf_fortsetzen` hat kein `umfang`; der Export nimmt ein
      Format statt eines Zielpfads.
    - Die Prüfung der Einlösung liegt vor der Apply-Route, weil diese weder
      Modus noch Ablauf noch Einmal-Kennung kennt.
    - Für Läufe ohne `pi_run_provenance.json` steht der Vermerk in
      `artifacts/ki_aktionen.json`.
    - Der Live Editor der Oberfläche spricht weiter seinen eigenen Chat; die
      Schicht kann ihn über `tc_live_editor` und den Bereich `live_editor`
      bedienen, umgestellt wird die Oberfläche mit dem Entfernen des alten
      Wegs in M5 (dort erledigt; der Bezug `live:` ist offen).
  - Nicht geprüft: ein echter Anbieter; die Oberfläche gegen ein laufendes
    Backend; die Paket-Skripte und der Release-Workflow (nur Syntax
    geprüft, nicht gebaut); HMS- und BGE-Vorschau über das Werkzeug (es gibt
    in den Tests keinen Lauf mit den nötigen Bilddaten); der Handgriff der
    Person mit Claude Code.

### M5: Altes entfernen und alte Daten löschen

- **Arbeit:**
  - **Backend:**
    - Entfernen: `services/ai_service.*`, `routes/ai_routes.cpp`,
      `/api/scan/analysis*`, `/api/runs/<id>/completion-analysis`, die Route
      `/api/pi/run-chat` mit `/history` und ihrem Verlaufsspeicher (die
      lokalen Regeln sind seit M3 in der Gesprächsschicht) und der
      Sidecar-Teil von `/api/pi/live-image-chat`.
    - **Sauberer Schnitt zwischen lokalen Regeln und Jev:**
      - **Bleibt für `pre_rules`, `post_run` und `run_learning`:**
        `pi_decision_state.*`, die lokale Kandidaten- und Regelprüfung aus
        `pi_decision_policy.*` samt `config/pi_decisions/candidates_v1.json`,
        `release_policy_v2.json` und `protected_paths_v1.json` sowie gemeinsam
        genutzte YAML-/Hash-Helfer (`yaml_text_to_json`, ausgelagert falls aus
        `pi_decision_outcome` stammend).
      - **Wird mit Jev und Alt-Analyse entfernt:** `pi_decision_routes.cpp`,
        `pi_decision_service.*`, `pi_decision_outcome.*`, `pi_jev_store.*`,
        `pi_decision_record_store.*`, `pi_decision_writes.*`,
        `pi_analysis_context_store.*`, `pi_assistant_event_store.*`, das
        Werkzeug `tools/pi_decisions_eval.cpp` in `CMakeLists.txt`,
        `scripts/jev_screening/` sowie die Jev-Schemata und -Fixtures unter
        `config/pi_decisions/schemas/` und `config/pi_decisions/fixtures/`.
      - Dazu die Jev- und Decision-Record-Zweige entfernen in:
        - `config_routes.cpp` (`jev_proposal_id`, `matches_applied_jev_config`,
          `record_jev_saved_revision`),
        - `runs_routes.cpp` (`record_jev_outcome_if_needed`, `jev_proposal_id`
          und `jev_saved_proposal_id` in Start und Provenienz),
        - `pi_routes.cpp` (`record_config_apply`, `reconcile_apply_intent`,
          `/api/pi/decision-records*`, `/api/pi/proposals/<id>/reject`,
          `include_jev`).
    - `test_run_start_naming.cpp`, `test_pi_pre_rules.cpp`,
      `test_pi_post_run.cpp` und `test_pi_run_learning_store.cpp` bleiben für
      die lokalen Pfade grün; nur die Jev-Abhängigkeiten und Jev-Fälle gehen.
    - Tests: `test_ai_routes.cpp`, `fake_sidecar.hpp`,
      `test_pi_decision_service.cpp`, `test_pi_decision_outcome.cpp`,
      `test_pi_decision_record_store.cpp`, `test_pi_analysis_context_store.cpp`
      und `test_pi_assistant_event_store.cpp` entfernen.
    - Die Erkennung und das Löschen aus 5.9 beim Start, vor Datenbank,
      Listener und Retention-Thread; Schema v10 ohne die Alt-Tabellen und
      ohne Migrationscode für ältere Versionen.
  - **GUI:**
    - Entfernen: `pages/ai-empfehlung.js`, `pages/jev-empfehlung.js`,
      `components/ai-traffic.js`, `components/jev-traffic.js`,
      `components/post-run-advice.js` und `state/ai-state.js`.
    - Die KI-Teile entfernen aus `run-monitor.js`, `parameter.js`,
      `config-state.js`, `feature-flags.js` und `endpoints.js`.
    - Die verwaisten i18n-Schlüssel löschen.
  - **Repository:**
    - `agent_service/` löschen. `pi_models/` bleibt: Es gehört dem lokalen
      Parametermodell des Backends (`pi_param_model.cpp`, `pi_routes.cpp`,
      `test_pi_param_model.cpp`), nicht dem Sidecar.
    - Den Sidecar-Start aus `start_backend.sh`/`.bat`,
      `start_gui3_docker.*`, `docker/ubuntu24.04/*` und `packaging/gui3/*`
      entfernen; Node fällt aus dem Docker-Image; `tile_compile_mcp` und ggf. das CA-Bundle für libcurl in
      `packaging/gui3/*` aufnehmen.
    - `docs/env.example`: die alten KI-Variablen raus, `ANTHROPIC_API_KEY`,
      `TILE_COMPILE_KI_<NAME>_KEY`, `TILE_COMPILE_KI_MODUS` und
      `TILE_COMPILE_MCP_TOKEN` rein.
    - `AGENTS.md`: den Satz zum Sidecar auf Port 3001 ersetzen.
- **Prüfung:**
  - Ein Skript in `scripts/` sucht nur nach **aktiver** Altintegration in
    Code, Skripten, Packaging und Docker: `3001`, `agent_service`,
    `sidecar_url`, `/api/ai/`, `completion-analysis`, `scan/analysis` und
    `jev`. Ausgenommen sind die Bereinigung selbst und ihre Tests.
    `openrouter` ist kein Suchbegriff, denn es bleibt ein gültiger Anbieter.
  - Ein Test des Löschens auf einem Fixture-Datenverzeichnis:
    - eine v8-Datenbank mit Zeilen in allen Tabellen, mit `-wal`-Datei,
    - die Ordner `context_chat/`, `run_chat/`, `live_image_chat/`,
      `pi_decisions/`, `pi_backups/` und `presets/` mit Inhalt,
    - die KI-Analysen und `ai_scan_config.json` im Laufzeitverzeichnis,
    - die Jev-Einstellungen mit einem Schein-Key,
    - zwei Lauf-Ordner mit `pi_run_chat_history.json`,
      `pi_outcome_recorded.json`, Provenienz, Bildern und Cache; einer davon
      nicht erreichbar,
    - ein Symlink im PI-Speicherordner,
    - ein konfigurierter PI-Speicherordner an anderer Stelle und einer, der
      auf ein fremdes Verzeichnis ohne PI-Merkmale zeigt,
    - eine Datei, die sich nicht löschen lässt.

    Danach gilt:
    - Die Datenbank ist eine leere v10 ohne die Alt-Tabellen. Der Schein-Key
      und die Texte der Fixture-Antworten stehen in keiner Datei der
      geprüften Orte mehr.
    - Der PI-Speicherordner enthält nur noch die neue Datenbank; auch
      `presets/` ist weg.
    - In den Lauf-Ordnern fehlen nur die zwei genannten Dateien. Bilder,
      Cache, Provenienz und Messwerte sind unverändert.
    - Das Ziel des Symlinks und das fremde Verzeichnis sind unverändert.
    - Der nicht erreichbare Lauf-Ordner und die nicht löschbare Datei sind
      gemeldet; ein zweiter Start mit erreichbarem Ordner holt sie nach.
    - Ein Start ohne alte Daten löscht nichts und ändert die v10-Datenbank
      nicht. Neue Live-Editor-Sitzungen, neue Vorgaben und neue Backups neben einer
      v10-Datenbank überstehen den Start.
    - Ein alter Lauf wird beim erneuten Erfassen mit seiner bisherigen
      `run_uid` eingetragen.
    - Das Backend nimmt keine Anfrage an, bevor der Durchlauf beendet ist.
    - Eine lokale Antwort danach legt weder `context_chat/` noch `run_chat/`
      neu an.
  - C++-, Backend- und Frontend-Tests sind grün.
  - Auf den echten Daten läuft das Löschen, wenn die Person ihr Backend nach
    dem Update neu startet. Der Agent startet dafür kein Backend.
- Stand M5 (20.12.2026):
  - Entfernt: `agent_service/` samt Start-, Docker-, Paket- und
    Release-Teilen; im Backend `services/ai_service.*`, `routes/ai_routes.*`,
    `routes/pi_decision_routes.*`, die Jev-, Entscheidungs-, Analysekontext-
    und Assistenten-Ereignis-Speicher, `tools/pi_decisions_eval.cpp` und die
    dazugehörigen Tests, Skripte und Schemas; in der Oberfläche die Seiten
    „AI Empfehlung“ und „Jev-Empfehlungen“, die Karte „AI & API“, die
    KI-Analyse und die Jev-Hinweise im Run-Monitor, das Assistenten-Dock,
    ihre Texte und Stile. `scripts/pruefe_alte_ki.sh` findet nichts mehr.
  - Datenbank: Schema v10 mit einem Schema-Text; eine ältere Version wird
    nicht geöffnet und nicht umgebaut.
  - Löschen beim Start: `services/ki/ki_altbestand.*`, aufgerufen in
    `main.cpp` vor den Routen. Bericht unter `GET /api/ki/altbestand`, im Log
    (`[KI Altbestand]`) und als Ereignis. Die Oberfläche räumt ihre alten
    `localStorage`-Einträge beim Laden (`js/state/altbestand.js`).
  - Live Editor: Freitext geht an `/ws/ki` mit `bereich: live_editor`, wenn
    die KI schreiben darf und ein Modell nutzbar ist; sonst deutet ihn der
    Textparser der Route (Vertrag 4.5).
  - Tests: `test_ki_altbestand.cpp` (die Prüfung oben an einer Fixture mit
    alter Datenbank), angepasste Backend-Tests, `tests/altbestand.test.mjs`,
    `tests/live-editor-ki.browser.mjs`; ein Durchgang durch alle Seiten
    gegen eine Wegwerf-Instanz ohne Fehler und ohne abgelehnte Anfrage.
  - Anders als oben geplant:
    - `scan_metrics_cache/` im PI-Speicher bleibt stehen (Messwerte, keine
      KI-Daten).
    - Lauf-Ordner findet der Durchlauf, indem er die Lauf-Verzeichnisse
      abgeht (Tiefe 4, keine Symlinks), nicht über die Lauf-Liste.
    - Die KI-Felder einer Vorschau bleiben im JSON-Feld `ki`, keine eigenen
      Spalten.
    - Das Zusammenführen doppelter Erinnerungen legt keine Sicherungskopie
      mehr an.
    - Die Karte „PI-Speicher“ steht jetzt auf der Seite „KI & MCP“.
    - Die Docker-Startskripte kennen `--env-file` und `--no-agent` nicht
      mehr.
    - Mit den entfernten Dateien entfielen auch `/api/pi/assistant/thread`,
      die Entscheidungs- und Analysekontext-Routen und der
      Entscheidungseintrag samt `request_id` bei der Bewertung einer
      Erinnerung.
    - Die Oberfläche schickt beim Speichern der Config kein
      `expected_source_sha256` mehr (das tat nur der Jev-Weg); die Prüfung
      der Route gibt es weiter.
    - `ki_anbieter` sucht das CA-Bündel wie der Download-Manager.
  - Offen:
    - Ohne Oberfläche sind jetzt die Verwaltung der Erinnerungen
      (`/api/pi/memories*`) und die Audit-Liste; die Routen bleiben.
    - Die lokalen Regelmodule `pi_pre_rules`, `pi_post_run`,
      `pi_decision_policy` und `pi_scan_manifest` werden noch gebaut, aber
      nur von Tests aufgerufen.
    - Der Bezug `live:` fehlt.
    - 651 Texte in `i18n/`, die schon vorher niemand benutzte, stehen noch.
  - Nicht geprüft: das Löschen auf den echten Daten (läuft beim nächsten
    Start des Backends durch die Person); der Live Editor mit einem echten
    Modell; Docker-Image, Paket-Skripte und Release-Workflows (nicht
    gebaut).

### M6: Doku und Changelog

- **Arbeit:**
  - KI-bezogene Pläne in `docs/PI/*` als abgelöst markieren oder nach
    `docs/attic/` verschieben.
  - `pi_workflow_gui3*.md`, `gui3_user_guide_*` und `docs/reference/docker.md`
    (Container-Modus: Portfreigabe auf `127.0.0.1`, Token, Volume, Brücke auf
    dem Host, lokale Modelle) nachziehen.
  - Ein Changelog-Eintrag. Er nennt die gelöschten alten Daten, die neue
    Key-Quelle und die alten Keys, die man von Hand löschen kann.
- **Prüfung:** `param_texts.test.mjs` und der Link-Check der Doku sind grün.
  Eine eigene Prüfung der aktiven Dokumentation (nicht `docs/attic/`, nicht
  Changelog) stellt sicher, dass keine Anleitung mehr den alten Sidecar
  startet oder Keys auf der alten KI-Karte eingeben lässt.
- Stand M6 (20.12.2026):
  - Nachgezogen: `gui3_user_guide_de.md` und `_en.md` (der Abschnitt „AI
    Empfehlung“ und der Run-Chat-Tab sind ersetzt, Abschnitt 9 nennt
    Angebote, Key-Quellen, Kosten und die Karte „PI-Speicherort“, neu ist
    „Nach dem Update: alte KI-Daten“), die beiden Live-Image-Editor-Guides,
    `guides/pi_ai.md` und `pi_ai_de.md` (jetzt die Kurzseite „KI & MCP“),
    `pi_workflow_gui3.md` und `_en.md` (neu geschrieben), `guides/workflow*`,
    `reference/build.md`, `index.md`, `about.md`, `README.md`, `README_de.md`.
  - `docs/reference/docker.md`: neuer Abschnitt „KI and MCP in the
    container“ (Port auf `127.0.0.1`, Token und `.tile_compile_mcp_token`,
    Volume `./tmp/docker-ki`, HTTP-Befehl mit Token, Brücke auf dem Host,
    lokale Modelle über `host.docker.internal`), dazu `--bind`, `--dry-run`
    und der Satz zu den entfallenen Optionen.
  - Nach `docs/PI/attic/` verschoben (`git mv`), jede Datei mit der Zeile
    „Abgelöst durch … 2026-12-20“ am Anfang: die Jev-Pläne
    (`pi_jev_decisions_plan_de`, `pi_jev_implementierungsplan_de`,
    `pi_jev_kandidaten_inventar_de`, `pi_jev_m0_*`, `pi_jev_m4_evaluation_*`),
    `pi_ai_recommendations_en`, `pi_ki_empfehlungen_de`,
    `scan_ai_parameter_studio_en`, `scan_ai_parameterstudio`,
    `pi_context_protocol_compression_plan_de`, `prime_agent_bewertung_de` und
    aus `DECISIONTRACE/` die fünf Dokumente zu Decision Trace, Unified
    Assistant, Assistant Dock und Analyse-Kontext. Die Links in den übrigen
    Dokumenten zeigen auf den neuen Ort.
  - Geblieben mit einem Hinweis vom 20.12.2026 am Anfang:
    `pi_local_learning_plan_de`, `pi_memory_ablauf_de`,
    `pi_scan_pre_rules_de`, `pi_live_image_chat_plan`,
    `DECISIONTRACE/pi_run_learning_archive_de` und
    `DECISIONTRACE/pi_retention_policy_de`.
  - `mkdocs.yml`: die verschobenen Dokumente sind aus der Navigation, Vertrag
    und Plan sind aufgenommen.
  - Changelog: ein Block unter „(2026-12-20)“ in
    `docs/changelog/detailed_changelog.md`, als „nach v0.6.0, noch nicht
    veröffentlicht“ bezeichnet.
  - Prüfung: `scripts/pruefe_doku_ki.sh` (neu) findet nichts; mit einer
    Probezeile schlägt es an. `scripts/pruefe_alte_ki.sh` nimmt das neue
    Skript aus und findet weiter nichts. `node --test
    tests/param_texts.test.mjs`: 6 von 6 grün. Alle 297 relativen Links der
    49 geänderten und verschobenen Markdown-Dateien zeigen auf vorhandene
    Dateien (Wegwerf-Skript).
  - Anders als oben geplant:
    - Das Ziel ist `docs/PI/attic/`, nicht `docs/attic/`; dort lagen die
      älteren PI-Pläne schon.
    - Sechs Dokumente mit `pi_jev_` im Namen bleiben an ihrem Ort, weil sie
      Messungen und Belege sind, auf die `candidates_v1.json`,
      `release_policy_v2.json` und `release_policy_v3_draft.json` verweisen:
      `pi_jev_bestaetigung_pixfrac_clip_20260926_de` (mit dem Ordner
      `pi_jev_bestaetigung_20260926`), die beiden
      `pi_jev_effektgroessen_*`, `pi_jev_hms_effektgroessen_20260925`,
      `pi_jev_m5_evaluation_de` (mit seinen zwei JSON-Dateien) und
      `pi_jev_nachgelagert_bestaetigung_vorschlag_de`. Jedes trägt einen
      Hinweis, dass Jev entfernt ist.
    - `docs/changelog/releases.md` bekam keinen Eintrag: die Datei führt nur
      veröffentlichte Versionen, und v0.6.0 liegt vor M5.
    - Die Prüfung der Doku lässt Zeilen zu, die nur sagen, dass etwas
      entfernt ist; die Dokumente mit Hinweis durchsucht sie nicht, verlangt
      aber den Hinweis.
  - Offen:
    - Kommentare und Config-Dateien nennen noch die alten Pfade der
      verschobenen Pläne (`candidates_v1.json` Feld `source`, die Schemas
      unter `config/pi_decisions/schemas/`,
      `tile_compile_cpp/scripts/prune_evaluation_run.py`); M6 ändert keinen
      Code.
  - Mit M6 behoben: der Kopf des Vertrags („umgesetzt bis Phase M5“);
    Abschnitt 13 des Vertrags nennt statt Schnellfragen die Frage im
    Chatfenster und die MCP-Prompts; die unbenutzten Texte
    `liveImage.summary.missingApiKey`, `.notConnected` und `.noModel` sind
    entfernt, `.noMatch` nennt die Bedingung für die KI im Live Editor.
  - Nicht geprüft: `mkdocs build --strict` ist nicht grün, es bricht mit 191
    Warnungen ab, alle in drei nicht geänderten Dokumenten
    (`pipeline_optimierungsanalyse_2026-12-08_de`,
    `pipeline_entrauschung_analyse_und_umsetzung_2026-12-13_de`,
    `frontend_redesign_plan_2026-11-21_de`), deren Links auf Quelldateien
    außerhalb von `docs/` zeigen; zu den geänderten und verschobenen Dateien
    meldet der Lauf keine Warnung. Einen eigenen Link-Check hat das
    Repository nicht. Nicht geprüft sind außerdem die Anzeige der Seiten im
    Browser und alles, was ein laufendes Backend braucht (die Bedienwege im
    Handbuch sind gegen den Code und die Texte in `i18n/` gelesen, nicht
    durchgeklickt).
- Stand Nacharbeit nach Code-Prüfung (20.12.2026):
  - Behoben:
    - Aufbewahrung: `conversations` (Reset und 90-Tage-Wartung) erfasst
      `ki_gespraeche/` samt den Ordnern je Gespräch, auch unter
      `TILE_COMPILE_KI_DATA_DIR`.
    - `tc_doku` außerhalb des Checkouts: Docker-Image und Pakete enthalten
      die acht Doku-Dateien; das Backend sucht sie in
      `TILE_COMPILE_DOCS_DIR`, `<projekt>/docs`,
      `<projekt>/web_backend_cpp/docs`.
    - MCP-Ressource `tc://doku/<kennung>` (Dokument oder Abschnitt,
      `?sprache=en`).
    - Pakete: `.tangled/workflows/release-linux.yml` legt `tile_compile_mcp`
      ab; die Windows-Pakete legen das CA-Bündel aus MSYS2 als
      `curl-ca-bundle.crt` neben das Backend.
    - Zeigen: im Modus `aus` ausgeblendet (Knopf und Alt+Z); ohne nutzbares
      Angebot zeigt das lokale Fenster die aufgelösten Werte des Bezugs.
    - Live Editor: Freitext geht an die KI, sobald sie nicht aus und ein
      Angebot nutzbar ist; im Modus `lesen` schlägt das Modell nur als Text
      vor. Das Gespräch je Lauf steht nach dem erneuten Öffnen wieder da.
    - `tc_hms_vorschau`/`tc_bge_vorschau`: Bild höchstens 1600 Pixel, JPEG,
      mit Breite und Höhe für die Token-Schätzung.
    - Lauf-Historie: Marke „KI“/„MCP“ am Lauf und Liste der Aktionen
      (`ki_herkunft` in Lauf-Liste und Status).
    - Seite „KI & MCP“: Modi über der Grenze der Umgebung sind gesperrt;
      Warnung bei `schreiben` ohne MCP-Token.
    - `start_gui3_docker.bat` reicht jede `TILE_COMPILE_KI_<NAME>_KEY`
      durch.
  - Weiter offen:
    - (erledigt am 20.12.: Bezug `live:<session>:<index>`. Der Editor
      zeigt die Schritte als Liste und hat einen eigenen Knopf „Zeigen“;
      das Zeige-Werkzeug liegt über dem Editor.)
    - (erledigt am 20.12.: `effort_feld`, `eager_input_streaming` und die
      Cache-Preise sind auf der Seite „KI & MCP“ setzbar; Fehlertexte der
      KI-Schicht erscheinen bei englischer Oberfläche englisch.)
    - (erledigt am 20.12.: `tc_parameter_erklaeren` liefert die Hilfetexte
      der Oberfläche in der Sprache der Anfrage; die lokalen Antworten und
      das Zeige-Fenster ebenso.)
    - (erledigt am 20.12.: `pi_assistant.*` und `/api/pi/assistant/ask`
      entfernt; 629 unbenutzte Texte entfernt; die Doku-Pfade in
      `config/pi_decisions/` zeigen auf `docs/PI/attic/`, die Jev-Belege
      liegen dort; `mkdocs build --strict` läuft ohne Warnung.)
    - Bewusst behalten (Abschnitt 10.5): `/api/pi/assistant/capabilities`,
      `/run-context`, `/select-context`; `PiToolRegistry` (`/api/pi/tools*`,
      von drei Lesewerkzeugen benutzt); `/api/pi/memories*` ohne Oberfläche;
      die vier lokalen Regelmodule (`pi_pre_rules`, `pi_post_run`,
      `pi_decision_policy`, `pi_scan_manifest`). Werkzeugbeschreibungen für
      das Modell bleiben deutsch.
    - Nicht geprüft bleiben: ein echter Anbieter, Claude Code über
      `tile_compile_mcp`, das Löschen auf den echten Daten, der Bau von
      Docker-Image und Paketen (die Skripte sind nur auf Syntax geprüft).

## 7. Risiken

- **Doppelte Logik:** Werkzeuge, die Routen-Logik kopieren, laufen
  auseinander. Gegenmittel: erst verschieben, dann aufrufen; Tests prüfen,
  dass Route und Werkzeug dasselbe liefern.
- **Schreibende KI.** Dagegen helfen:
  - die Vorgabe „lesen“,
  - Action-Plans mit Vorschau,
  - Karten, die erst der Klick der Person anwendet,
  - kein Werkzeug zum Löschen,
  - die Herkunft in der Historie.
- **Prompt-Injection über Daten:** Dateinamen, FITS-Header und Logzeilen
  kommen ungeprüft zum Modell. Die Systemregeln und die
  Werkzeugbeschreibungen kennzeichnen sie als Daten. Ein Schreibwerkzeug
  braucht in der eingebauten KI immer den Klick der Person.
- **Kosten:** Jedes Gespräch kostet. Dagegen helfen:
  - eine Verbrauchsanzeige je Gespräch und je Monat,
  - ein optionales Budget,
  - die Grenze der Werkzeugrunden,
  - Bilder nur verkleinert.
- **Key-Datei:** Sie liegt im Klartext mit Benutzerrechten, wie
  `~/.pi/agent/auth.json` heute. Wer das nicht will, nutzt die
  Umgebungsvariable.
- **Endgültiges Löschen ohne Nachfrage:** Der ganze PI-Bestand ist danach
  nicht mehr zurückzuholen, auch nicht das Lern-Archiv, die `memories` und
  die Live-Editor-Sitzungen. Das ist gewollt (Entscheidung 2). Dass nichts
  außerhalb davon verloren geht, sichern:
  - feste Orte statt einer Suche,
  - die Merkmalsprüfung vor dem Leeren eines konfigurierten
    PI-Speicherordners,
  - genau zwei Dateien je Lauf-Ordner, die Lauf-Wurzeln nur aus der
    Lauf-Liste, keine verfolgten Symlinks,
  - das Ausführen vor Datenbank, Listener und Retention-Thread,
  - der Fixture-Test aus M5.
- **Wer noch eine alte Version startet:** Sie fände eine v10-Datenbank vor,
  die sie nicht kennt, und verweigert den PI-Teil. Ein Zurück auf die alte
  Version mit den alten Daten gibt es nicht.
- **Funktionsverlust:**
  - Die Seiten „KI-Empfehlung“ und „KI-Analyse“ gibt es nach M5 nicht mehr;
    Ersatz sind Chat und Schnellfragen.
  - Wer den Docker-Port bewusst ins LAN öffnet
    (`TILE_COMPILE_DOCKER_BIND=0.0.0.0`), hat dort keine KI.
- **Container-Modus:** Die lokale Grenze hängt dort an der Portfreigabe von
  Docker, die das Backend nicht nachprüfen kann. Dagegen stehen die
  Start-Skripte, die den Modus nur zusammen mit `127.0.0.1` setzen, die
  Host- und Origin-Prüfung gegen den veröffentlichten Port und das
  Pflicht-Token für `/mcp`.
- **Geänderte Docker-Vorgabe:** Der Port ist nach dem Update nur noch vom
  Host selbst erreichbar. Wer die GUI bisher von einem anderen Rechner im LAN
  geöffnet hat, muss `TILE_COMPILE_DOCKER_BIND=0.0.0.0` setzen. Der Changelog
  nennt das.
- **Lokale Prozesse:** Jedes Programm desselben Benutzers kann `/mcp` ohne
  `Origin` aufrufen, so wie die Brücke. Im Modus `schreiben` schützt davor
  nur das optionale Token. Wer `schreiben` einschaltet, sollte es setzen; die
  Einstellungskarte weist darauf hin.
- **Anbieter-APIs ändern sich.** Die zwei Umsetzungen sind klein und
  einzeln getestet. Die Modellliste ist eine Einstellung, keine Konstante im
  Code.
- **Protokollwandel bei MCP:** Die unterstützten Versionen sind fest
  aufgezählt und in Tests geprüft.

## 8. Betroffene Stellen (Übersicht)

- **Neu:**
  - Backend:
    - `web_backend_cpp/src/services/ki/*` (inkl. `ki_ereignis_speicher.*`),
      `services/werkzeuge/*` und `services/mcp/*`,
    - `routes/ki_routes.cpp` (HTTP `/api/ki/*` und WebSocket `/ws/ki`) und
      `routes/mcp_routes.cpp`,
    - `tools/tile_compile_mcp.cpp` und die Tests dazu.
  - GUI: das Chatfenster, das Zeige-Werkzeug, das lokale Fenster und die
    Karte „KI & MCP“.
  - Doku: `docs/api/ki_mcp_contract_de.md`.
- **Geändert:**
  - `main.cpp` (Routen, CORS je Route, Erkennen und Löschen alter Daten
    vor Datenbank, Listener und Retention-Thread),
    `CMakeLists.txt`.
  - `pi_routes.cpp`, `runs_routes.cpp`, `config_routes.cpp` und
    `scan_routes.cpp` für die gemeinsamen Funktionen sowie das Entfernen der
    Jev-/Decision-Record-Zweige.
  - `pi_database.*` (v9 mit `ki_werkzeug_ereignisse`; v10 als neue Basis
    ohne Alt-Tabellen und ohne Migrationscode für ältere Versionen) und
    `pi_retention_store.*` (die Kategorien `jev` und `decision_records`
    entfallen, `conversations` neu belegt).
  - `pi_decision_policy.*` (nur lokale Regeln für `pre_rules`/`post_run`
    behalten).
  - Die GUI-Seiten mit `data-bezug`.
  - i18n, Doku (`docs/reference/docker.md`, User-Guides), `AGENTS.md`,
    Packaging (`tile_compile_mcp`, CA-Bundle), Docker und Start-Skripte.
- **Gelöscht:**
  - `agent_service/`, `ai_service.*` und `ai_routes.cpp`,
  - die Jev- und Alt-Analyse-Dienste und -Speicher (`pi_decision_routes.cpp`,
    `pi_decision_service.*`, `pi_decision_outcome.*`, `pi_jev_store.*`,
    `pi_decision_record_store.*`, `pi_decision_writes.*`,
    `pi_analysis_context_store.*`, `pi_assistant_event_store.*`,
    `tools/pi_decisions_eval.cpp`, `scripts/jev_screening/`, Jev-Schemata und
    -Fixtures),
  - die alten KI-Seiten und -Komponenten,
  - `test_ai_routes.cpp`, `fake_sidecar.hpp` und die Jev-/Decision-Record-Tests,
  - die alten PI-, KI- und Jev-Daten nach 5.9.

## 9. Review vom 20.12.2026

Statische Prüfung gegen `tile_compile` bei `f6d0c171`, die lokalen W1-Verträge
und die unten verlinkten MCP-Spezifikationen. Die Kommentare sind Vorschläge.
Die Entscheidungen in Abschnitt 2 bleiben bestehen. Die Codepfade beziehen
sich auf `web_backend_cpp/src/`, soweit nicht anders angegeben.

**Empfehlung:** M0 beginnen. Das gemeinsame Register und die Trennung von
Anbieter, Werkzeug und Transport sind tragfähig. Vor M1 müssen Rechte und
Protokoll eindeutig sein. M5 braucht einen eigenen Nachweis für den Erhalt
lokaler Daten. Es wurden weder Laufzeittests noch eine Bereinigung ausgeführt.

### 9.1 Blocker für M5 – gemischte Datenbestände (2, 5.9)

`routes/pi_routes.cpp` schreibt in `write_pi_run_chat_history` nach
`context_chat/<Hash>.json`. Beim Lesen folgen als ältere Quellen `run_chat/`
und das Lauf-Artefakt. Eine Bereinigung nur im Ereignisspeicher und im
Lauf-Ordner lässt zentrale Antworten stehen. Umgekehrt entfernt
`remove_central_conversations` in `services/pi/pi_retention_store.cpp`
alle regulären JSON-Dateien in diesen beiden zentralen Ordnern und in
`live_image_chat/`. Dort speichert `persist_live_session` den Chat zusammen
mit Operationen, Redo und Bearbeitungsverlauf. Ein pauschaler Reset von
`conversations` würde damit zugesicherte Sitzungsdaten löschen.

- In M0 je Speicherort festlegen, wie Modellantworten in `turns[].result`,
  `messages` und `chat_history` erkannt und zusammengehörige Kopien entfernt
  werden. Lokale Antworten vor dem Entfernen gemischter Lauf-Artefakte
  übernehmen. Bei unklarer Herkunft den Bestand erhalten und separat melden.
- Die Probeliste vor dem ersten schreibenden Start ermöglichen, auch bei
  automatischem Start durch das Paket. Dieselbe Auswahl für Probe und
  Ausführung verwenden. Geänderte Ziele oder verlinkte Verzeichnisse
  auslassen und melden. Die GUI bereinigt ihren eigenen localStorage je
  Browserprofil unabhängig von der Backend-Marke.
- Die Abschlussmarke erst nach vollständigem Erfolg setzen. Offene Dateien
  nach einem Abbruch gezielt erneut bearbeiten. Die SQLite-Bereinigung und
  den Restore alter Backups gemeinsam prüfen. Der bisherige Restore spielt
  Löschmarken erneut ein, auch für `conversations`.
- **Abnahme:** Gemischte lokale und externe Antworten an allen drei
  Run-Chat-Orten, eine Live-Sitzung mit Undo/Redo, ein Schreibfehler und
  ein Neustart. Danach bleiben lokale Antworten, Sitzung, Audit und
  Lernbestand erhalten. Auch nach Restore tauchen entfernte Antworten
  nicht wieder auf. Die Probe ändert weder Daten noch Marken.

### 9.2 Blocker für M1 – lokale Grenze und Bestätigung (5.3–5.5)

Ein Token bei einer Bindung an alle Interfaces erfüllt Entscheidung 3
allein nicht. Für MCP und die KI-Routen einen Loopback-Listener verwenden
oder die Routen bei externer Bindung deaktivieren. Die Docker-Portfreigabe
und den tatsächlich sichtbaren Peer dabei gesondert prüfen. Wie in
`w1-system-mcp/src/handler.ts` Host und Origin getrennt prüfen. Native
Clients können ohne Origin kommen. Fremde oder unzulässige Origins ablehnen.
Den Schutz auch für Chat, Kontext, Verbindungsprobe und Bestätigungen
definieren. `main.cpp` setzt global CORS auf `*`. Bestehende direkte
Schreibrouten bleiben ein eigener Zugangsweg außerhalb des KI-Modus.

Die gemeinsame Werkzeugbeschreibung braucht getrennte Ausführungsrechte.
`routes/pi_routes.cpp` akzeptiert beim Apply auch `reviewed` und kennt
einen Pfad ohne `preview_id`. Für KI und MCP muss der Adapter die strengeren
Bedingungen aus 5.3 erzwingen. Das Modell darf nur eine Karte anfordern.
Die GUI bestätigt genau die angezeigte Aktion mit Ziel, Argumenten,
Revision und Ablaufzeit. Beim Ausführen Modus und Ziel erneut prüfen.
Bei MCP ist `confirmed` eine Erklärung des Clients. `destructiveHint`
belegt keine menschliche Zustimmung.

**Abnahme:** Native Brücke ohne Origin, fremder Origin, falscher Host,
externe Bindung mit Token, Moduswechsel nach der Vorschau, doppelte
Zustellung, geänderte Config und modellseitiges `confirmed: true` prüfen.
Kein unerlaubter oder zweiter Schreibeffekt. Dasselbe gilt für Export und
die lokalen Live-Editor-Befehle, soweit sie über den KI-Pfad kommen.

### 9.3 Protokollkorrektur vor M1 (5.7, M1, M4)

Für beide Zielversionen muss der Server bei einer unbekannten, formal
gültigen Versionsangabe in `initialize` eine unterstützte Version anbieten.
Der geplante Test auf `-32602` prüft das falsche Verhalten. Ein ungültiger
oder nicht unterstützter `MCP-Protocol-Version`-Header bei Folgeanfragen
führt dagegen zu HTTP 400. Die Brücke übernimmt die ausgehandelte Version
für weitere HTTP-Anfragen und sendet im Accept-Header `application/json`
und `text/event-stream`. Eine akzeptierte `notifications/initialized`
endet mit HTTP 202 ohne Body und erzeugt keine Zeile auf stdout.

**Abnahme:** Beide Versionen und ein unbekanntes Versionsangebot jeweils
über HTTP und die Brücke bis `tools/list` durchspielen. Danach einen
ungültigen Folgeheader separat prüfen. Die zusätzliche Protokollgeneration
des lokalen W1-Handlers bleibt außerhalb des hier gewählten Umfangs.

Quellen für [Initialisierung Juni](https://modelcontextprotocol.io/specification/2025-06-18/basic/lifecycle)
und [November](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle)
sowie [Transport Juni](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports)
und [November](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports).

### 9.4 Vor M2 und M3 – Anbieter und Kontext (5.1, 5.2, 5.5, 5.6, 5.8)

- „Die GUI sieht ihn nie“ in Abschnitt 1 auf das Auslesen gespeicherter
  Keys beziehen. Bei manueller Eingabe kennt die GUI den Klartext.
  Den Key an das freigegebene Ziel binden. Bei Zielwechsel keine automatische
  Weitergabe an einen anderen Host. Mit zwei Fake-Anbietern auch Redirects
  und die Verbindungsprobe prüfen. Audit-Felder vor dem Kürzen filtern.
- „Ohne Key“ anhand des gewählten Angebots entscheiden. Ein lokales Angebot
  ohne Key muss weiterhin antworten können. Ohne nutzbares Angebot bleibt
  die lokale Hilfe. Für `aus` den Vorrang gegenüber beiden Fällen festlegen.
- Aus `w1-system-ki/src/vertrag.ts` die Tests für abgebrochene oder
  abgeschnittene Werkzeugaufrufe und Teilverbrauch übernehmen. Bei aktivem
  Monatslimit festlegen, wie parallele Gespräche, unbekannte Preise und
  fehlende Verbrauchswerte behandelt werden.
- `tc_kontext` an einen explizit geteilten Bezug binden. Zwei GUI-Tabs und
  ein externer Client dürfen nicht versehentlich die letzte Auswahl eines
  anderen Gesprächs lesen. Ungespeicherte Parameterentwürfe vom gespeicherten
  Wert unterscheiden. Bei geänderter Logdatei eine veraltete Auswahl melden.

### 9.5 Abhängigkeiten und Prüfumfang (M1–M6)

- M1 kann das Format von `tc_kontext` mit Fixtures prüfen. Der echte Bezug
  folgt mit M3. Die Karte in M3 mit simuliertem Werkzeug testen und die
  Ausführung in M4 mit dem Fake-Runner nachweisen. Audit ab dem ersten
  freigeschalteten Werkzeug vorsehen.
- In M5 die Jev-Verzweigungen in `routes/runs_routes.cpp` und die
  Decision-Record-Aufrufe beim Apply und dessen Wiederherstellung in
  `routes/pi_routes.cpp` berücksichtigen. Den Test `test_run_start_naming.cpp`
  für die übrigen Startfälle behalten. Der genannte rote Ausgangsstand
  wurde in diesem Review nicht reproduziert.
- Den Suchtest auf aktive Altintegration begrenzen. `openrouter` bleibt ein
  gültiger Anbieter, dieser Plan enthält die Suchbegriffe und M6 folgt
  erst später. Für aktive Dokumentation nach M6 separat prüfen, ob sie
  noch zum Start des alten Sidecars oder zur alten Key-Eingabe anleitet.

### 9.6 Umsetzung im Plan

| Punkt | Umgesetzt in |
| --- | --- |
| 9.1 gemischte Bestände, Abschlussmarke | 5.9, M5 Prüfung; Herkunft neuer Nachrichten in 5.5. Probe, Aussortieren und Restore-Abgleich sind durch 10.7 ersetzt. |
| 9.2 lokale Grenze, Host und Origin, CORS | 5.4 „Lokale Grenze“, M1 Prüfung „Grenze“ |
| 9.2 getrennte Ausführungsrechte, Karte, `confirmed` bei MCP | 5.4 „Getrennte Rechte“ und „Ausführen“, M4 Prüfung |
| 9.3 Versionsaushandlung, Header, 202, Brücke | 5.7, M1 und M4 Prüfung |
| 9.4 Key in der GUI, Bindung an das Ziel, Redirects, Audit-Filter | 1, 5.2, M2 Prüfung |
| 9.4 „ohne Key“ nach Angebot, Vorrang von `aus` | 5.2, 5.4, 5.5, M2 Prüfung |
| 9.4 Abbrüche, Teilverbrauch, Budget | 5.1, M2 Prüfung |
| 9.4 `tc_kontext` an das Gespräch gebunden, Entwürfe, veraltete Auswahl | 5.3, 5.6, M3 Prüfung |
| 9.5 Reihenfolge der Prüfungen, Audit ab M1 | 5.8, M1 und M3 Prüfung |
| 9.5 Jev in `runs_routes.cpp` und beim Apply, `test_run_start_naming.cpp` | M5 Arbeit |
| 9.5 Suchtest und Prüfung der aktiven Doku | M5 und M6 Prüfung |

## 10. Code-Abgleich vom 20.12.2026

Vertiefte Prüfung gegen den C++-Code in `web_backend_cpp/`, `CMakeLists.txt`,
`docker/` und `packaging/gui3/`. Alle Punkte sind oben eingearbeitet.

### 10.1 Werkzeug-Audit und SQLite-Fremdschlüssel (5.8, M1, M5)

`assistant_thread_events` (`pi_assistant_event_store.cpp`, `pi_database.cpp`)
erzwingt `run_uid TEXT NOT NULL REFERENCES run_index(run_uid)` bei aktivem
`PRAGMA foreign_keys=ON` und codiert fest `"provider": "jev"` sowie
`"kind": "jev_post_run"`. Globale Werkzeuge ohne Laufbezug würden dort sofort
scheitern; alte Run-Chat-Antworten liegen dort außerdem nicht. Deshalb erhält
das Werkzeug-Audit ab M1 eine eigene Tabelle `ki_werkzeug_ereignisse` mit
optionaler `run_uid`, während `pi_assistant_event_store` in M5 mit Jev
entfällt.

### 10.2 Crow-Streaming, Abbruch, TLS und Budget (4, 5.1, 5.2, M2)

- Crow `v1.2.0` puffert normale `crow::response`-Antworten vollständig im
  Speicher (wie heute in `/api/scan/analysis/stream`) und meldet während eines
  synchronen Handlers keinen Verbindungsabbruch. Das Gesprächs-Streaming und
  der sofortige Abbruch (`CURLOPT_XFERINFOFUNCTION`) laufen deshalb wie in
  `ws_routes.cpp` über WebSocket (`/ws/ki`).
- Für Desktop-Builds unter Windows und macOS aktiviert libcurl
  `CURLSSLOPT_NATIVE_CA` mit CA-Bundle-Fallback, da das Node-eigene CA-Bundle
  mit `agent_service` wegfällt. Keys gehen unverschlüsselt (`http://`) nur an
  Loopback.
- Die Budget-Reservierung je Anbieterrunde umfasst neben `max_ausgabe_tokens`
  auch die geschätzten Eingabe-Tokens mal Eingabepreis.

### 10.3 Strenge lokale Grenze gegenüber `origin_guard.hpp` und Docker (2, 3.5, 5.4, M1, M6)

`OriginGuardMiddleware` (`origin_guard.hpp`) erlaubt heute jede Loopback-Origin
auf beliebigem Port sowie `*.localhost` und läuft für WebSocket-Upgrades nicht.
`/mcp`, `/api/ki/*` und `onaccept` von `/ws/ki` prüfen deshalb streng gegen die
exakte eigene GUI-Origin. Eine einzelne `CrowApp` bindet nur eine Adresse; im
Docker-Container (`TILE_COMPILE_HOST=0.0.0.0`, Zugriff über die Container-Bridge)
bleiben KI, Point&Click und `/mcp` aus und werden in `docs/reference/docker.md`
entsprechend dokumentiert.

### 10.4 Zwei-Schritt-Schreibvertrag und MCP-Details (5.3, 5.4, 5.5, 5.7, M1, M4)

- In der eingebauten KI erzeugt `tc_config_vorschlag` direkt die bestätigbare
  Karte (kein doppelter Kartenklick über `tc_config_anwenden`); reversible
  Live-Editor-Sitzungsbefehle laufen bei `schreiben` direkt auf dem
  Sitzungspuffer, Datei-Export über Karte.
- Unter MCP legen auch `tc_lauf_starten`, `tc_lauf_fortsetzen`,
  `tc_lauf_stoppen` und `tc_live_editor` (`export`) beim ersten Aufruf ohne
  Bestätigung eine Vorschau mit `preview_id` und Hash an (`REVIEW_REQUIRED`).
- `GET /mcp` und `DELETE /mcp` liefern 405 (bei `aus` 404 vor der statischen
  Catch-All-Route), JSON-RPC-Batches werden abgewiesen, fehlender
  `MCP-Protocol-Version`-Header auf Einzel-Anfragen ist eindeutig geregelt, und
  `tile_compile_mcp` liest `TILE_COMPILE_MCP_TOKEN` nur aus der Umgebung.

### 10.5 Schnittlinie in M5, Löschjournal und Backup-Restore (5.9, M5, 8)

- `pi_pre_rules` und `pi_post_run` hängen direkt an `pi_decision_state` und
  `pi_decision_policy` (`CMakeLists.txt`). Diese lokalen Regelmodule bleiben
  erhalten; dafür werden `config_routes.cpp` (Jev-Zweige),
  `pi_decision_writes`, `pi_analysis_context_store`, `pi_assistant_event_store`,
  `tools/pi_decisions_eval.cpp` und `/api/pi/decision-records*` vollständig
  entfernt.
- Beim Start pausiert das Backend die automatische Konversations-/Alt-Retention
  aus `main.cpp`, solange die Bereinigung noch offen ist, und erstellt die
  Lese-Probe selbst.
- `pi_retention_store.cpp` und `pi_database.cpp` erhalten die Journal-Operation
  `ki_altbestand_bereinigen`, und `restore_backup()` migriert gestagte
  v8-Backups vor der Versionsprüfung auf v9.

### 10.6 Umsetzung im Plan

| Punkt | Umgesetzt in |
| --- | --- |
| 10.1 `ki_werkzeug_ereignisse` statt `assistant_thread_events` | 1, 4, 5.8, 5.9, M0, M1, M5, 8 |
| 10.2 WebSocket `/ws/ki`, Abbruch, `CURLSSLOPT_NATIVE_CA`, `http://`-Key-Sperre, Eingabe-Budget | 1, 4, 5.1, 5.2, M0, M2, M3 |
| 10.3 Abgrenzung zu `origin_guard.hpp`, `onaccept`, Crow-Listener, Docker-Folge | 2, 3.5, 5.4, M1, M6 |
| 10.4 Ein-Klick-Karte, Zwei-Schritt-MCP für Läufe/Export, Live-Editor-Sitzung, `DELETE /mcp`, Batches, Brücken-Token | 5.3, 5.4, 5.5, 5.7, M0, M1, M4 |
| 10.5 Erhalt von `pi_decision_state`/`pi_decision_policy` für `pre_rules`, `config_routes.cpp` | M5, 8. Retention-Pause, `ki_altbestand_bereinigen` und v8→v9-Restore sind durch 10.7 ersetzt. |
| 10.3 optionaler Loopback-Listener | gestrichen, siehe 10.8 |

### 10.7 Nachtrag: automatische Bereinigung (Entscheidung vom 20.12.2026)

Die Person hat entschieden, dass die alten KI-Daten ohne Nachfrage gelöscht
werden und die neue KI mit einer bereinigten Basis startet. Damit sind
folgende Teile von 9.1 und 10.5 überholt:

- die Probe-Liste, die Knöpfe „Bereinigen“/„Später“ und
  `--ki-bereinigung-probe`,
- die Retention-Pause, solange die Bereinigung offen ist; stattdessen läuft
  die Bereinigung vor Listener und Retention-Thread,
- das Aussortieren gemischter Run-Chat-Verläufe und „Herkunft unklar,
  erhalten“; stattdessen gehen die alten Verläufe ganz,
- die Journal-Operation `ki_altbestand_bereinigen` und die v8→v9-Migration im
  Restore; stattdessen gehen die alten Backups, und ein frisches entsteht.

Neu dazugekommen sind die KI-`memories`, die offenen Vorschauen aus der alten
KI, das `chat_history` der Live-Sitzungen und `VACUUM`. Geblieben sind die
Abschlussmarke nach vollem Erfolg, die gezielte Wiederholung offener Ziele,
die feste Liste der Speicherorte und die Grenze von genau einer Datei je
Lauf-Ordner.

### 10.8 Nachtrag: Konsistenzprüfung vom 20.12.2026

Der ganze Plan wurde noch einmal gelesen und am Code geprüft. Korrigiert
wurde:

| Punkt | Korrektur | Wo |
| --- | --- | --- |
| `DELETE` scheitert an den `no_delete`-Triggern von `decision_records` und `decision_links` | Alt-Tabellen per `DROP TABLE` in der Migration auf v9 | 5.9, M5, 8 |
| `/api/pi/run-chat` schriebe nach der Bereinigung wieder nach `context_chat/` | Route und Verlaufsspeicher entfallen; lokale Regeln in der Gesprächsschicht, Antworten in `ki_gespraeche/` | 5.5, M3, M5 |
| Löschliste der `memories` nannte Quellen, die keine Memory-Quellen sind | nur `scan_ai_apply` und `pi.run-chat.negative-learning` | 5.9 |
| `action_previews` hat keine Quellen-Spalte | alle Vorschauen im Zustand `pending` gehen | 5.9 |
| zweiter Loopback-Listener verträgt sich nicht mit der Origin-Prüfung | gestrichen | 5.4 |
| „keine Anfrage vor der Bereinigung“ gegen „startet trotzdem“ | Anfragen erst nach dem Durchlauf; offene Ziele halten den Start nicht auf | 2, 5.9, M5 |
| nicht erreichbare Lauf-Ordner blieben für immer offen | übersprungen und gemeldet | 5.9, M5 |
| „zu keinem Zeitpunkt fehlt eine Funktion“ | Funktionsverlust benannt, Docker als offene Frage | 6, 7 |
| Retention-Kategorie `conversations` zeigte auf die alten Ordner | neu belegt | 5.5, 8 |
| `karte` stand im Anbieter-Vertrag | gehört zur Gesprächsschicht | 5.1 |
| fehlender `MCP-Protocol-Version`-Header | als bewusste Abweichung von der Spezifikation benannt | 5.7 |
| lokale Prozesse ohne `Origin` | als Risiko benannt | 7 |

### 10.9 Nachtrag: KI im Docker-Betrieb (Entscheidung vom 20.12.2026)

Die Person hat entschieden, dass die KI auch im Docker-Betrieb verfügbar
ist. Damit ist die Aussage aus 10.3 überholt, dass KI, Point&Click und `/mcp`
im Container aus bleiben. Stattdessen gilt der Container-Modus aus 5.4:
Portfreigabe nur auf `127.0.0.1` des Hosts, Prüfung von `Host` und `Origin`
gegen den veröffentlichten Port, Pflicht-Token für `/mcp`, ein Volume für
Keys und Gespräche, die Brücke auf dem Host. Umgesetzt in 2, 5.4, M1, M5,
M6 und 7.

### 10.10 Nachtrag: `run-learning` von Läufen mit KI-Config (20.12.2026)

Geprüft am Code (`pi_run_learning_store.cpp`, `runs_routes.cpp`,
`ai_routes.cpp`, `pi_decision_outcome.cpp`): `run-learning` enthält Einträge
zu Läufen mit KI-Config, und sie sind über die Provenienz im Snapshot
zuordenbar. Die Person hat entschieden, dass auch sie entfernt werden.
Umgesetzt in 2, 5.9 (Erkennung, Ausschlussliste, Reihenfolge), M5 und 8.

### 10.11 Nachtrag: alte Datenbank ganz löschen (Entscheidung vom 20.12.2026)

Die Person hat entschieden: Wird eine alte PI-Datenbank erkannt, wird sie
gelöscht und neu angelegt, und alte PI-, KI- und Jev-Daten in den
Verzeichnissen werden ebenfalls gelöscht. Das betrifft alle PI-Memory-Daten,
auch die lokal entstandenen.

Damit sind überholt:

- aus 9.1, 10.5 und 10.7: jede Auswahl innerhalb der Datenbank, die
  Abschlussmarke, die Liste offener Ziele und das frische Backup,
- aus 10.8: `DROP TABLE` in einer Migration, die Löschlisten für `memories`
  und `action_previews`,
- aus 10.10: die Zuordnung der Läufe mit KI-Config und die Ausschlussliste
  `run_learning_ausschluss`. Das Lern-Archiv geht ganz.

Es gilt 5.9 in der jetzigen Fassung: Erkennung bei jedem Start, feste Orte,
Schema v10 ohne Migration älterer Versionen. Erhalten bleiben nur die
Lauf-Ordner bis auf zwei Dateien und die Dateien im Repository. Auch die
Vorgaben des Live Editors in `presets/` gehen (Entscheidung vom selben Tag).

In M0 am Code geklärt (`agent_service/src/services/decisionsSettings.ts`,
`decisionsLog.ts`, `trafficLog.ts`, `modelService.ts`): Der alte Sidecar
schrieb `jev_decisions_settings.json`, `jev_decisions.log` und
`pi_agent_traffic.log` in den Ordner aus `TILE_COMPILE_PI_STORAGE_DIR` oder,
ohne diese Variable, nach `<projekt>/runs/.pi_memory/`; der Modell-Cache
liegt in `<projekt>/.tile_compile/pi_model_capabilities.json`. Der zweite
Ordner kann vom PI-Speicherordner des Backends abweichen und gehört deshalb
als eigener fester Ort zur Bereinigung. Die vollständige Liste steht im
Vertrag `docs/api/ki_mcp_contract_de.md`, Abschnitt 10.5.

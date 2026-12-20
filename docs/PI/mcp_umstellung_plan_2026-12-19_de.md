# Plan: Eingebaute KI-Schicht nach W1-Art und MCP-Server

- Datum: 2026-12-19, umgestellt am 2026-12-20
- Dokumenttyp: Plan
- Status: Entwurf. Die Entscheidungen in Abschnitt 2 sind getroffen.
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
   - Der Key kommt aus der Umgebung oder aus einer lokalen Key-Datei. Die GUI
     sieht ihn nie.
2. **MCP-Server** für externe Clients wie Claude Code, Claude Desktop oder
   andere MCP-Clients. Er läuft lokal über stdio und über `127.0.0.1`.

Der Node-Sidecar `agent_service` (Pi, Kiro, Port 3001) fällt weg, ebenso
Jev, die KI-Empfehlung nach dem Scan, die KI-Analyse nach dem Lauf und alle
gespeicherten alten Modellantworten.

Die Bildverarbeitung ändert sich nicht. Sie nutzt schon heute kein Modell.

**In scope**

- Die Anbieterschicht `services/ki/` mit Werkzeugschleife, Streaming,
  Verbrauch und Kosten.
- Das Werkzeugregister `services/werkzeuge/`, das eingebaute KI und MCP
  gemeinsam nutzen.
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
2. **Alte KI-Empfehlungen und Analysen werden sofort entfernt.** Das
   Backend löscht sie beim ersten Start nach dem Update endgültig, ohne
   Papierkorb. Was gelöscht wird, steht in 5.9.
   - Lokale Daten ohne Modell bleiben: `memories`, `run-learning`,
     `pre_rules`, Action-Plans, Audit, Live-Editor-Sitzungen und Vorgaben.
3. **Zugang nur lokal.** stdio und HTTP auf `127.0.0.1` mit Origin-Prüfung.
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
- CORS steht auf `origin("*")`, eine Anmeldung gibt es nicht.
- Für einen MCP-Endpunkt und für Routen, die Keys oder Rechte setzen,
  reicht das nicht: Eine fremde Webseite im Browser könnte `127.0.0.1`
  ansprechen. Abschnitt 5.4 regelt das.

## 4. Zielbild

```
GUI (globales Chatfenster, „KI an einer Stelle fragen“, Einstellungen)
   │ HTTP /api/ki/* (NDJSON-Stream)
   ▼
tile_compile_web_backend
   ├─ services/ki/        Anbieter-Vertrag, Anthropic, OpenAI-kompatibel,
   │                      Gespräch mit Werkzeugschleife, Verbrauch, Keys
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
  - HTTPS zu den Anbietern über libcurl.
  - JSON über nlohmann_json.
  - Routen über Crow.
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
    Tokens, Zeit) und eine Abbruch-Marke.
  - **Ausgabe:** ein Strom von Ereignissen: `text`, `werkzeug_aufruf`,
    `werkzeug_ergebnis`, `verbrauch`, `fertig` und `fehler`.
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
  - Ein Monatsbudget ist optional. Ist es erreicht, antwortet die KI mit
    `budget_erreicht`.
  - Die Einstellungen zeigen den Verbrauch des laufenden Monats.
- **Grenzen je Gespräch:** höchstens N Werkzeugrunden, ein Zeitlimit und
  Abbruch durch die Person. Ein Abbruch beendet auch die laufende
  HTTP-Anfrage an den Anbieter.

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
  - Das Feld kann den Key nur setzen. Danach zeigt es „Key vorhanden (aus
    Umgebung)“ oder „Key vorhanden (gespeichert)“ und einen Knopf
    „Entfernen“.
  - Kein Endpunkt gibt einen Key zurück, auch nicht teilweise.
- **Protokolle:** Keys erscheinen nie in Logs, im Verbrauchsprotokoll oder
  in Fehlermeldungen. Ein Test prüft das mit einem Schein-Key.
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
| `tc_kontext` (was die Person gerade sieht oder gezeigt hat, siehe 5.6) | neu, aus dem Bezug des Chatfensters; `context.overview` |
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
| `tc_config_vorschlag` (Action-Plan, gibt `preview_id` und Diff zurück) | `/api/pi/action-plans/preview` |
| `tc_config_anwenden` (`preview_id`, `confirmed: true`) | `/api/pi/action-plans/apply` |
| `tc_hms_vorschau`, `tc_bge_vorschau` | `hme-preview`, `bge-preview` |
| `tc_lauf_starten` | `/api/runs/start` |
| `tc_lauf_fortsetzen` (ab Phase, Scope-Prüfung wie in der GUI) | `/api/runs/<id>/resume` |
| `tc_lauf_stoppen` | `/api/runs/<id>/stop` |
| `tc_live_editor` (Operation, Undo, Redo, Export) | `live-image-chat/*`, strukturiert |

Nicht angeboten werden:
- das Löschen von Läufen,
- `retention/reset` und `fs/grant-root`,
- Tool-Installationen und Katalog-Downloads,
- das Ändern des Rechte-Modus und der Keys.

### 5.4 Rechte und Schutz

- **Modus `aus | lesen | schreiben`** in der Einstellungskarte, Vorgabe
  `lesen`. Er gilt für die eingebaute KI und für MCP gemeinsam.
  - **`aus`:**
    - Das Chatfenster zeigt „KI ist ausgeschaltet“, und Point&Click ist
      ausgeblendet.
    - `/mcp` antwortet mit 404.
  - **`lesen`:**
    - Schreibwerkzeuge fehlen in der Werkzeugliste. Ein Aufruf ergibt
      `READ_ONLY`.
    - Die KI liest, erklärt und schlägt als Text vor.
    - Sie ändert nichts: kein Config-Wert, kein Laufstart und keine
      gespeicherte Vorschau.
  - **`schreiben`:**
    - Config-Änderungen laufen nur über Action-Plans.
    - **Eingebaute KI:** Sie legt einen Vorschlag an. Das Chatfenster
      zeigt ihn als Karte mit dem Diff und den Knöpfen „Anwenden“ und
      „Verwerfen“. Angewendet wird erst durch den Klick der Person, nie
      durch das Modell.
    - **Laufstart, Resume und Stop über die eingebaute KI:** Auch diese
      erscheinen als Karte mit Bestätigung.
    - **Über MCP:** `confirmed: true` im Aufruf. Die Bestätigung ist dort
      Sache des Clients (`destructiveHint`).
- **Umgebung als Obergrenze:** `TILE_COMPILE_KI_MODUS` begrenzt den Modus
  nach oben. Ist sie `lesen`, bietet die GUI `schreiben` nicht an.
- **Herkunft:**
  - Routen, die Modus, Keys, Angebote oder Budget setzen, und `/mcp` prüfen
    den `Origin`-Header. Erlaubt sind nur `http://127.0.0.1:<port>` und
    `http://localhost:<port>`, sonst 403.
  - CORS ist für diese Routen nicht `*`.
- **Token:** `TILE_COMPILE_MCP_TOKEN` ist optional. Ist es gesetzt, verlangt
  `/mcp` `Authorization: Bearer <token>`.
- **Lauschadresse:** Lauscht das Backend nicht auf Loopback, ist `/mcp` ohne
  Token aus, und der Start protokolliert eine Warnung.
- **Grenzen:**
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
  - `retention` bekommt die Kategorie `ki_gespraeche`.
- **Anzeige:**
  - Die Antwort erscheint als Stream.
  - Werkzeugaufrufe werden eingeklappt gezeigt, mit Name und Kurzinhalt.
  - Vorschläge erscheinen als Karten (5.4).
  - Eine Verbrauchszeile zeigt Tokens und Kosten.
- **Ohne Key oder Angebot** zeigt das Fenster einen Hinweis mit Link zur
  Einstellungskarte. Die lokalen Regelantworten des heutigen PI-Assistenten
  bleiben als Antwort ohne Modell. Sie sind als „lokal“ gekennzeichnet.
- **Live-Editor-Freitext** geht über dieselbe Schicht. Das Werkzeug ist dort
  auf `tc_live_editor` beschränkt; die Operationen bleiben strukturiert.
  Ohne Key bleibt der lokale Stichwort-Parser.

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
- **Ohne Key:** Das lokale Fenster zeigt die lokalen Informationen zum
  Bezug (Hilfetext, Wert, Default) ohne Modell.

### 5.7 MCP-Protokoll

- **Endpunkt:** `POST /mcp` mit Streamable HTTP; die Antwort ist
  `application/json`. `GET /mcp` antwortet mit 405.
- **Methoden:**
  - `initialize`, `notifications/initialized`, `ping`,
  - `tools/list`, `tools/call`,
  - `prompts/list`, `prompts/get`,
  - `resources/list`, `resources/read` (Schema, Doku).
- **Versionen:** 2025-06-18 und 2025-11-25. Andere werden mit `-32602` und
  der Liste der unterstützten Versionen abgelehnt.
- **Fehler:**
  - Protokollfehler kommen als JSON-RPC-Fehler.
  - Fachliche Fehler kommen als Ergebnis mit `isError: true` und einem
    stabilen Code wie `RUN_NOT_FOUND`, `READ_ONLY` oder `REVIEW_REQUIRED`.
- **Sitzung:** keine; eine `Mcp-Session-Id` wird nicht verlangt.
- **Prompts:** `config_fuer_scan`, `lauf_analysieren`, `fehler_erklaeren`,
  `parameter_erklaeren`. Dieselben Texte nutzt das Chatfenster als
  Schnellfragen.
- **stdio-Brücke `tile_compile_mcp`:**
  - Ein kleines C++-Programm im Backend-Build. Es reicht JSON-RPC von stdin
    an `http://127.0.0.1:<port>/mcp` weiter und protokolliert nur auf
    stderr.
  - Es startet kein Backend.
  - Beispiel für Claude Code:
    `claude mcp add tile-compile -- /pfad/tile_compile_mcp --port 8080`.

### 5.8 Nachvollziehbarkeit

- **Protokoll:** Jeder Werkzeugaufruf wird in `pi_assistant_event_store`
  geschrieben, von der eingebauten KI wie von MCP. Festgehalten werden:
  - Zeit, Weg (`ki` oder `mcp`) und Werkzeug,
  - die Eingabe, gekürzt,
  - der Ergebnis-Code,
  - das Modell oder der Client-Name.
- **Herkunft:** Config-Änderungen und Laufstarts tragen `source: "ki"` oder
  `source: "mcp"` in Revision und Provenienz. Die Lauf-Historie zeigt das
  an.

### 5.9 Alte KI-Daten sofort entfernen (Entscheidung 2)

Eine einmalige Bereinigung läuft beim ersten Start nach M5. Sie wird mit
einer Marke im Datenverzeichnis festgehalten und läuft danach nicht wieder.
Sie löscht endgültig:

- **Im Runtime- und Datenverzeichnis des Backends:**
  - `ai_scan_config.json`,
  - den Ordner der KI-Analysen mit `run_completion_*.json` und
    `*.status.json`, sowie gespeicherte Scan-Empfehlungen.
- **Jev:**
  - `jev_decisions_settings.json` mit dem Jev-Key,
  - das Jev-Traffic-Log,
  - der Jev-Speicher `pi_jev_store`,
  - alle Entscheidungsdatensätze (`pi_decision_record_store`).
- **Im Ereignisspeicher des Assistenten:** die Einträge mit Anbieter `jev`
  und die Modellantworten des alten Run-Chats. Lokale Regelantworten und
  Audit-Einträge bleiben.
- **In Lauf-Ordnern:** je Lauf nur die Datei
  `artifacts/pi_run_chat_history.json`.
  - Sonst wird in Lauf-Ordnern nichts angefasst: keine Bilder, Caches,
    kalibrierten Frames oder Drizzle-Artefakte.
  - Die Wurzeln der Lauf-Ordner kommen aus der Lauf-Liste des Backends. Es
    wird kein Dateisystem durchsucht.
- **Die alten KI-Einstellungen** (Angebot, Modell und die Schalter
  `aiEnabled` und `jevEnabled`) in den App-Einstellungen und im
  localStorage der GUI.

Die Bereinigung:
- schreibt eine Liste der gelöschten Dateien mit Anzahl und Größe ins
  Backend-Log und in das Audit,
- bricht bei einem Fehler je Datei nicht ab, sondern meldet ihn,
- nutzt, wo es geht, die vorhandenen Kategorien von `pi_retention_store`
  (`jev`, `decision_records`, `conversations`).

`~/.pi/agent/auth.json` gehört dem Pi-CLI und wird nicht angefasst. Der
Changelog sagt, dass dort und in `.env` gespeicherte alte Keys von Hand
entfernt werden können.

## 6. Phasen

Die Reihenfolge ist so gewählt, dass zu keinem Zeitpunkt eine Funktion fehlt.
Erst wird das Neue gebaut, dann das Alte entfernt.

### M0: Vertrag

- **Arbeit:** `docs/api/ki_mcp_contract_de.md` anlegen. Er beschreibt:
  - den Anbieter-Vertrag und seine Ereignisse,
  - das Werkzeugregister mit Ein- und Ausgabeschema,
  - die Fehlercodes,
  - Rechte-Modus, Keys, Grenzen und Bezugs-Arten,
  - die Routen `/api/ki/*` und `/mcp`.
- **Prüfung:** Jede Zeile aus 3.1 ist abgedeckt oder als entfallen
  begründet.

### M1: Werkzeugregister und MCP-Lesewerkzeuge

- **Arbeit:**
  - `services/werkzeuge/` mit den Lesewerkzeugen aus 5.3. Logik aus
    Routen-Lambdas wandert in gemeinsame Funktionen; das Verhalten der Routen
    bleibt gleich.
  - `services/mcp/` und `routes/mcp_routes.cpp`.
  - Der Rechte-Modus und der Schutz aus 5.4.
- **Prüfung (`web_backend_cpp/tests/test_werkzeuge_*.cpp`, `test_mcp_*.cpp`):**
  - `initialize` mit beiden Versionen; eine falsche Version wird abgelehnt.
  - `tools/list`: jedes Schema ist gültiges JSON Schema. Bei „lesen“ fehlen
    die Schreibwerkzeuge.
  - Jedes Lesewerkzeug liefert dasselbe wie seine Route, geprüft gegen die
    vorhandenen Fixtures.
  - Fremder Origin ergibt 403, ein fehlendes Token 401 und „aus“ 404.
  - Kürzen und Blättern.
  - Die bestehenden Tests bleiben grün, bis auf den schon roten
    `run_start_naming` (`JEV_PROPOSAL_STALE`), der in M5 mit Jev wegfällt.

### M2: Anbieterschicht und Keys

- **Arbeit:**
  - `services/ki/`: Vertrag, `anthropic`, `openai_kompatibel`, Streaming,
    Werkzeugschleife, Grenzen, Abbruch, Verbrauch und Budget.
  - Die Key-Auflösung aus 5.2 und die Routen
    `/api/ki/einstellungen`, `/api/ki/key`, `/api/ki/pruefen` und
    `/api/ki/verbrauch`.
  - Die Einstellungskarte „KI & MCP“: Modus, Angebote, Modell, Key nur
    setzen, Verbindung prüfen, Verbrauch, MCP-Befehl zum Verbinden.
- **Prüfung:**
  - Ein Fake-Anbieter (lokaler Crow-Server in den Tests, wie
    `fake_sidecar.hpp` heute) liefert gestreamte Antworten mit
    Werkzeugaufrufen, für beide Umsetzungen.
  - Die Werkzeugschleife stoppt bei N Runden, beim Zeitlimit und beim
    Abbruch.
  - Ein Schein-Key erscheint in keinem Log, keiner Antwort und keiner
    Fehlermeldung. Die Umgebung hat Vorrang vor der Datei. Die Datei hat
    unter Linux die Rechte 0600.
  - Bei „lesen“ bietet die Schicht dem Modell keine Schreibwerkzeuge an.
  - Echte Anbieter werden in Tests nicht aufgerufen.

### M3: Globales Chatfenster und Point&Click

- **Arbeit:**
  - Das Chatfenster aus 5.5 ersetzt `assistant/dock.js`, mit dem Speicher
    `ki_gespraeche/`.
  - Das Werkzeug aus 5.6: Knopf, Alt+Z, `data-bezug` an den genannten
    Stellen, lokales Fenster, Auflösung des Bezugs im Backend.
  - Live-Editor-Freitext über die Schicht.
  - Neue i18n-Schlüssel in DE und EN.
- **Prüfung:**
  - Frontend-Tests mit dem Fake-Anbieter:
    - Stream und eingeklappte Werkzeugaufrufe.
    - Eine Vorschlagskarte wird erst durch den Klick angewendet.
    - Ohne Key erscheinen der Hinweis und die lokale Antwort.
    - Alt+Z und Escape schalten das Werkzeug.
    - Ein Klick auf ein Feld im Werkzeug ändert das Feld nicht.
    - Der Bezug erscheint als Chip.
  - Ein Test prüft, dass jede Bezugs-Art im Backend aufgelöst wird.
  - Eine Prüfung im Browser übernimmt die Person mit ihrem eigenen Key, nach
    dem Neustart ihres Backends. Der Agent startet dafür kein Backend und
    keinen Lauf.

### M4: Schreibwerkzeuge, stdio-Brücke, Prompts

- **Arbeit:**
  - Die Schreibwerkzeuge aus 5.3, für die eingebaute KI als Karten, für MCP
    mit `confirmed`.
  - `source: "ki"` und `source: "mcp"`, das Protokoll aus 5.8.
  - Die Brücke `tile_compile_mcp`, die Prompts und der Abschnitt „KI & MCP“
    in `docs/gui3_user_guide_de.md` und `_en.md`.
- **Prüfung:**
  - `tc_config_anwenden` ohne `confirmed` ergibt `REVIEW_REQUIRED`. Eine
    abgelaufene Vorschau ergibt einen Fehler. Der Config-Hash muss passen.
  - Laufstart und Resume gibt es nur bei „schreiben“; der Scope wird geprüft
    wie in der GUI. In Tests läuft das nur gegen den Fake-Runner.
  - Ein Brückentest gegen einen Test-Backend-Prozess.
  - Die Person verbindet Claude Code und lässt einen vorhandenen Lauf
    lesen. Das ist ein Handgriff der Person; es wird kein Lauf gestartet.

### M5: Altes entfernen und alte Daten löschen

- **Arbeit:**
  - **Backend:**
    - Entfernen: `services/ai_service.*`, `routes/ai_routes.cpp`,
      `/api/scan/analysis*`, `/api/runs/<id>/completion-analysis`, die
      Sidecar-Teile von `/api/pi/run-chat` und `/api/pi/live-image-chat`.
    - Jev entfernen: `pi_decision_routes.cpp`, `pi_decision_service`,
      `pi_decision_policy`, `pi_jev_store` und `pi_decision_record_store`.
    - Tests: `test_ai_routes.cpp` und `fake_sidecar.hpp` entfernen, die
      Jev-Teile der Decision-Tests ebenfalls.
    - Die einmalige Bereinigung aus 5.9.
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
      entfernen.
    - `docs/env.example`: die alten KI-Variablen raus, `ANTHROPIC_API_KEY`,
      `TILE_COMPILE_KI_<NAME>_KEY`, `TILE_COMPILE_KI_MODUS` und
      `TILE_COMPILE_MCP_TOKEN` rein.
    - `AGENTS.md`: den Satz zum Sidecar auf Port 3001 ersetzen.
- **Prüfung:**
  - Ein Skript in `scripts/` findet keine Treffer mehr für `3001`,
    `agent_service`, `sidecar_url`, `/api/ai/`, `completion-analysis`,
    `scan/analysis`, `jev` und `openrouter`. Ausgenommen sind `docs/attic/`,
    der Changelog und die Bereinigung selbst.
  - Ein Test der Bereinigung auf einem Fixture-Datenverzeichnis mit
    Fixture-Lauf-Ordnern:
    - genau die Dateien aus 5.9 sind weg,
    - Bilder, Cache und Artefakte im Lauf-Ordner sind unverändert,
    - die Marke ist gesetzt, und ein zweiter Start löscht nichts.
  - C++-, Backend- und Frontend-Tests sind grün.
  - Die Bereinigung auf den echten Daten der Person läuft erst, wenn die
    Person ihr Backend nach dem Update selbst neu startet. Vorher zeigt der
    Agent ihr die Liste aus einem Probelauf (`--ki-bereinigung-probe`, nur
    lesen) zur Bestätigung.

### M6: Doku und Changelog

- **Arbeit:**
  - KI-bezogene Pläne in `docs/PI/*` als abgelöst markieren oder nach
    `docs/attic/` verschieben.
  - `pi_workflow_gui3*.md` und `gui3_user_guide_*` nachziehen.
  - Ein Changelog-Eintrag. Er nennt die gelöschten alten Daten, die neue
    Key-Quelle und die alten Keys, die man von Hand löschen kann.
- **Prüfung:** `param_texts.test.mjs` und der Link-Check der Doku sind grün.
  Kein Dokument beschreibt mehr Sidecar, Jev oder die alte KI-Karte als
  vorhanden.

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
- **Endgültiges Löschen:** Die alten KI-Daten sind danach nicht mehr
  zurückzuholen. Dagegen helfen:
  - die Probeliste vor dem ersten echten Start,
  - die Beschränkung auf genau eine Datei je Lauf-Ordner,
  - die Lauf-Wurzeln nur aus der Lauf-Liste.
- **Anbieter-APIs ändern sich.** Die zwei Umsetzungen sind klein und
  einzeln getestet. Die Modellliste ist eine Einstellung, keine Konstante im
  Code.
- **Protokollwandel bei MCP:** Die unterstützten Versionen sind fest
  aufgezählt und in Tests geprüft.

## 8. Betroffene Stellen (Übersicht)

- **Neu:**
  - Backend:
    - `web_backend_cpp/src/services/ki/*`, `services/werkzeuge/*` und
      `services/mcp/*`,
    - `routes/ki_routes.cpp` und `routes/mcp_routes.cpp`,
    - `src/tools/tile_compile_mcp.cpp` und die Tests dazu.
  - GUI: das Chatfenster, das Zeige-Werkzeug, das lokale Fenster und die
    Karte „KI & MCP“.
  - Doku: `docs/api/ki_mcp_contract_de.md`.
- **Geändert:**
  - `main.cpp` (Routen, CORS je Route), `CMakeLists.txt`.
  - `pi_routes.cpp`, `runs_routes.cpp`, `config_routes.cpp` und
    `scan_routes.cpp` für die gemeinsamen Funktionen.
  - `pi_assistant_event_store` und `pi_retention_store`.
  - Die GUI-Seiten mit `data-bezug`.
  - i18n, Doku, `AGENTS.md`, Packaging, Docker und Start-Skripte.
- **Gelöscht:**
  - `agent_service/`, `ai_service.*` und `ai_routes.cpp`,
  - die Jev-Dienste und -Speicher,
  - die alten KI-Seiten und -Komponenten,
  - `test_ai_routes.cpp` und `fake_sidecar.hpp`,
  - die alten KI-Daten nach 5.9.

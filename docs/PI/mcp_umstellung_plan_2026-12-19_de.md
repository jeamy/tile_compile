# Plan: Eingebaute KI-Schicht nach W1-Art und MCP-Server

- Datum: 2026-12-19, umgestellt am 2026-12-20
- Dokumenttyp: Plan
- Status: Entwurf. Die Entscheidungen in Abschnitt 2 sind getroffen. Das
  [Review vom 20.12.2026](#9-review-vom-20122026) ist eingearbeitet; 9.6
  sagt, wo.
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
   Backend zeigt beim ersten Start nach dem Update die Liste aus einer
   Probe. Nach einem Klick auf „Bereinigen“ löscht es sie endgültig, ohne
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
  - Ein Monatsbudget in Geld ist optional. Ist es erreicht, antwortet die KI
    mit `budget_erreicht`.
  - **Parallele Gespräche:** Vor jedem Anbieteraufruf wird der höchstmögliche
    Betrag des Aufrufs reserviert: die Grenze der Ausgabe-Tokens mal den
    Preis. Nach der Antwort wird der wirkliche Betrag gebucht und die
    Reservierung freigegeben. Zwei Gespräche zugleich überschreiten das
    Budget dadurch nicht.
  - **Unbekannter Preis:** Bei aktivem Budget ist ein Modell ohne Preis
    gesperrt („Preis fehlt“), bis die Person einen Preis einträgt. Ohne Budget
    werden nur die Tokens gezeigt.
  - **Fehlende Verbrauchswerte:** Liefert der Anbieter keine Tokens, etwa bei
    einem Abbruch, schätzt die Schicht sie aus der Textlänge und kennzeichnet
    den Posten als „geschätzt“. Teilverbrauch abgebrochener Antworten wird
    immer gebucht.
  - Die Einstellungen zeigen den Verbrauch des laufenden Monats.
- **Grenzen je Gespräch:** höchstens N Werkzeugrunden, ein Zeitlimit und
  Abbruch durch die Person. Ein Abbruch beendet auch die laufende
  HTTP-Anfrage an den Anbieter.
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
  - Redirects folgt die Schicht nicht. Ein Redirect auf einen anderen Host ist
    ein Fehler, und der Key wird dorthin nicht gesendet.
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

**Modus `aus | lesen | schreiben`** in der Einstellungskarte, Vorgabe
`lesen`. Er gilt für die eingebaute KI und für MCP gemeinsam.

- **`aus`:** Er hat Vorrang vor allem anderen.
  - Das Chatfenster zeigt „KI ist ausgeschaltet“, und Point&Click ist
    ausgeblendet.
  - Das lokale Fenster zeigt nur die lokalen Informationen zum Bezug.
  - `/mcp` antwortet mit 404.
- **`lesen`:**
  - Schreibwerkzeuge fehlen in der Werkzeugliste. Ein Aufruf ergibt
    `READ_ONLY`.
  - Die KI liest, erklärt und schlägt als Text vor.
  - Sie ändert nichts: kein Config-Wert, kein Laufstart, keine gespeicherte
    Vorschau.
- **`schreiben`:** siehe „Ausführen“ unten.
- **Umgebung als Obergrenze:** `TILE_COMPILE_KI_MODUS` begrenzt den Modus
  nach oben. Ist sie `lesen`, bietet die GUI `schreiben` nicht an.

**Getrennte Rechte für Beschreibung und Ausführung.** Das Register beschreibt
ein Werkzeug einmal. Wie streng es ausgeführt wird, legt der Adapter fest, nicht
die vorhandene Route:

- Die Route `/api/pi/action-plans/apply` nimmt heute `confirmed` oder
  `reviewed` an und kennt einen Weg ohne `preview_id`
  (`pi_routes.cpp`). Der KI- und der MCP-Adapter rufen sie so nicht auf.
- Sie verlangen immer:
  - eine `preview_id`, die noch gilt,
  - den passenden Plan- und Config-Hash,
  - den Modus `schreiben` zum Zeitpunkt der Ausführung.

  `reviewed` gilt bei ihnen nicht als Zustimmung.

**Ausführen bei `schreiben`:**

- **Eingebaute KI:**
  - Das Modell kann einen Schreibvorgang nur **anfordern**. Das ergibt eine
    Karte im Chatfenster.
  - Die Karte zeigt genau die Aktion:
    - Werkzeug, Ziel (Lauf, Config-Datei) und Argumente,
    - die Revision bzw. den Hash, auf den sie sich bezieht,
    - die Ablaufzeit.
  - Der Klick „Anwenden“ bestätigt genau diese Karte mit einer einmaligen
    Kennung.
  - Beim Ausführen prüft das Backend erneut:
    - den Modus,
    - dass das Ziel und seine Revision unverändert sind,
    - dass die Karte nicht abgelaufen und nicht schon ausgeführt ist.

    Ist eine Bedingung nicht erfüllt, gibt es keinen Effekt, nur eine
    Meldung.
  - Ein `confirmed: true` in den Argumenten des Modells wird ignoriert.
  - Laufstart, Resume, Stop und der Export des Live Editors laufen über
    dieselben Karten.
- **MCP:**
  - `confirmed: true` ist eine Erklärung des Clients, keine nachgewiesene
    Zustimmung einer Person. `destructiveHint` belegt ebenfalls keine.
  - Deshalb gelten dieselben Prüfungen wie bei der Karte: gültige Vorschau,
    Hash, Modus und eine Einmal-Kennung. Eine doppelte Zustellung führt
    nicht zu einem zweiten Effekt.
- **Direkte Schreibrouten der GUI** (Config speichern, Lauf starten usw.)
  bleiben ein eigener Zugangsweg. Der KI-Modus regelt sie nicht. Für sie gilt
  der Herkunftsschutz unten.

**Lokale Grenze (Entscheidung 3):**

- **Getrennter Listener:**
  - `/mcp` und die KI-Routen (`/api/ki/*`: Chat, Kontext, Verbindungsprobe,
    Karten bestätigen, Einstellungen, Keys) sind nur auf einem Listener an
    `127.0.0.1` bzw. `::1` erreichbar.
  - Lauscht das Backend auf allen Interfaces (`TILE_COMPILE_HOST=0.0.0.0`,
    Docker), sind diese Routen dort aus. Ein Token ändert daran nichts.
  - Sie stehen dann nur über einen zusätzlichen Loopback-Listener bereit.
    Wo es den nicht gibt, etwa im Container, sind sie ganz aus, und der Start
    protokolliert das.
  - Geprüft wird die Adresse des tatsächlichen Peers der Verbindung, nicht
    ein Header.
- **Prüfreihenfolge wie in `w1-system-mcp/src/handler.ts`:**
  1. Methode (405).
  2. `Host` (400): nur `127.0.0.1:<port>`, `localhost:<port>` und
     `[::1]:<port>`. Das schützt gegen DNS-Rebinding.
  3. `Origin` (403): Fehlt er, wie bei der nativen Brücke und bei
     MCP-Clients, ist das erlaubt. Ist er vorhanden, muss er die eigene
     Origin der GUI sein.
  4. Token, falls gesetzt (401).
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
  - `retention` bekommt die Kategorie `ki_gespraeche`.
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
- **Herkunft jeder Nachricht:** Neue Einträge tragen `quelle: "lokal"` oder
  `quelle: "modell"` mit Angebot und Modell. Das gilt für Gespräche, den Live
  Editor und Werkzeugergebnisse. Eine spätere Bereinigung kann so sauber
  trennen.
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
  `application/json`. `GET /mcp` antwortet mit 405.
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
    `MCP-Protocol-Version` ergibt HTTP 400. Fehlt der Header, gilt die
    Vorgabe der Spezifikation.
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
  - Ein kleines C++-Programm im Backend-Build. Es reicht JSON-RPC von stdin
    an `http://127.0.0.1:<port>/mcp` weiter und protokolliert nur auf
    stderr.
  - Es sendet den Accept-Header oben und ab `initialize` die ausgehandelte
    Version als `MCP-Protocol-Version`.
  - Eine Antwort mit 202 ohne Body ergibt keine Zeile auf stdout.
  - Es startet kein Backend.
  - Beispiel für Claude Code:
    `claude mcp add tile-compile -- /pfad/tile_compile_mcp --port 8080`.

### 5.8 Nachvollziehbarkeit

- **Protokoll:** Ab dem ersten freigeschalteten Werkzeug (M1) wird jeder
  Werkzeugaufruf in `pi_assistant_event_store` geschrieben, von der eingebauten KI wie von MCP. Festgehalten werden:
  - Zeit, Weg (`ki` oder `mcp`) und Werkzeug,
  - die Eingabe, gekürzt,
  - der Ergebnis-Code,
  - das Modell oder der Client-Name.
- **Herkunft:** Config-Änderungen und Laufstarts tragen `source: "ki"` oder
  `source: "mcp"` in Revision und Provenienz. Die Lauf-Historie zeigt das
  an.

### 5.9 Alte KI-Daten sofort entfernen (Entscheidung 2)

Eine einmalige Bereinigung entfernt die alten Modellantworten endgültig. Sie
darf dabei nichts Lokales mitnehmen. Ein pauschaler Reset der
Retention-Kategorie `conversations` kommt nicht in Frage:
`remove_central_conversations` löscht alle Dateien in `context_chat/`,
`run_chat/` **und** `live_image_chat/`, und in `live_image_chat/` liegen auch
Operationen, Redo und Bearbeitungsverlauf der Live-Editor-Sitzungen.

**Regel je Speicherort:**

| Speicherort | Was weg ist | Was bleibt |
| --- | --- | --- |
| `ai_scan_config.json`, der Ordner der KI-Analysen (`run_completion_*.json`, `*.status.json`), gespeicherte Scan-Empfehlungen | die ganzen Dateien | – |
| Jev: `jev_decisions_settings.json` (mit Key), Jev-Traffic-Log, `pi_jev_store`, `pi_decision_record_store` | alles | – |
| Run-Chat an allen drei Orten: `context_chat/<hash>.json`, `run_chat/…`, `artifacts/pi_run_chat_history.json` im Lauf-Ordner | jeder Eintrag in `turns[]` mit `result.mode == "provider"` oder einer Plan-Quelle `pi.run-chat.provider`/`.merged`; die zugehörigen Paare in `messages` | Einträge mit rein lokaler Antwort; `messages` wird aus den verbleibenden `turns` neu gebildet |
| `live_image_chat/` | nichts | `chat_history`, `operation_history`, Redo und Bearbeitungsverlauf bleiben ganz. Die Einträge tragen keine Herkunft. Die Anzahl der Assistenten-Nachrichten wird als „Herkunft unklar, erhalten“ gemeldet. |
| Ereignisspeicher des Assistenten | Einträge mit Anbieter `jev` und Modellantworten des alten Run-Chats | lokale Antworten, Audit |
| App-Einstellungen, localStorage | alte KI-Einstellungen (Angebot, Modell, `aiEnabled`, `jevEnabled`) | alles andere |

- **Gemischte Antworten:** Bei `mode == "provider"` hat die Modellantwort die
  lokale Antwort überschrieben (`merge_provider_run_chat_answer`). Eine
  lokale Antwort lässt sich daraus nicht zurückgewinnen. Der Eintrag geht
  ganz.
- **Unklare Herkunft:** Lässt sich ein Eintrag keiner Regel zuordnen, bleibt
  er, und die Bereinigung meldet ihn mit Ort und Anzahl.
- **Gleiche Kopien:** Steht derselbe Verlauf an mehreren der drei Orte, wird
  er an allen nach derselben Regel bereinigt, damit beim Lesen keine ältere
  Quelle die Antwort wieder hervorholt.

**Ablauf:**

1. **Probe:** `tile_compile_web_backend --ki-bereinigung-probe` liest nur und
   schreibt die Auswahl als Liste (Ort, Datei, Einträge, Größe) in eine
   Datei. Es ändert keine Daten und keine Marke.
   - Das Paket startet das Backend nach dem Update nicht schreibend, bevor
     die Probe gelaufen ist. Die GUI zeigt beim ersten Start die Liste mit
     „Bereinigen“ und „Später“.
   - Die Bereinigung läuft erst nach dem Klick auf „Bereinigen“. Bis dahin
     bleiben die alten Daten unangetastet, und die alten Routen sind schon
     entfernt.
2. **Ausführung:**
   - Sie verwendet genau die Auswahl der Probe.
   - Dateien, die sich seit der Probe geändert haben, Symlinks und verlinkte
     Verzeichnisse lässt sie aus und meldet sie.
   - Jede Datei wird atomar umgeschrieben oder gelöscht.
   - Die Lauf-Wurzeln kommen aus der Lauf-Liste des Backends. In Lauf-Ordnern
     wird nur `artifacts/pi_run_chat_history.json` angefasst.
3. **Löschjournal:** Jede Entfernung wird auch als Marke in
   `pi_retention_deletion_journal.jsonl` geschrieben. Ein Restore eines
   älteren PI-Backups (`pi_backup_*.sqlite`) gleicht dagegen ab, sodass
   entfernte Antworten nicht wieder auftauchen.
4. **Abschluss:**
   - Die Marke „erledigt“ wird erst gesetzt, wenn alle Dateien der Auswahl
     bearbeitet sind.
   - Nach einem Abbruch oder Schreibfehler bleibt eine Liste der offenen
     Dateien. Der nächste Lauf bearbeitet gezielt diese.
   - Das Ergebnis mit Anzahl und Größe geht ins Backend-Log und ins Audit.
5. **GUI:** Sie bereinigt ihren eigenen localStorage je Browserprofil beim
   ersten Laden, unabhängig von der Marke des Backends.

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
  - **Protokoll** über HTTP:
    - `initialize` mit beiden Versionen ergibt dieselbe Version.
    - Ein unbekanntes, formal gültiges Versionsangebot ergibt eine
      unterstützte Version, keinen Fehler.
    - Danach `tools/list`.
    - Ein ungültiger `MCP-Protocol-Version`-Header bei einer Folgeanfrage
      ergibt 400.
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
    - Fremder Origin ergibt 403, falscher Host 400.
    - Ein fehlendes Token ergibt 401, wenn eins gesetzt ist; „aus“ ergibt
      404.
    - Bei Bindung an alle Interfaces sind `/mcp` und `/api/ki/*` von einer
      Nicht-Loopback-Adresse aus nicht erreichbar, auch mit Token.
    - Die Docker-Portfreigabe wird gesondert geprüft.
  - Kürzen und Blättern.
  - Jeder Werkzeugaufruf steht im Ereignisspeicher.
  - Die bestehenden Tests bleiben grün. Der rote Stand von `run_start_naming`
    (`JEV_PROPOSAL_STALE`) stammt aus einem früheren Lauf und wird vor M1
    neu geprüft.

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
  - Mit zwei Fake-Anbietern: Nach einem Wechsel der Adresse geht der Key
    nicht an den neuen Host. Ein Redirect auf einen anderen Host sendet den
    Key nicht. Die Verbindungsprobe verhält sich gleich.
  - Ein lokales Angebot ohne Key antwortet. Bei `aus` antwortet keines.
  - Abgebrochene und abgeschnittene Werkzeugaufrufe führen kein Werkzeug
    aus. Teilverbrauch wird gebucht.
  - Budget: Zwei parallele Gespräche überschreiten es nicht. Ein Modell ohne
    Preis ist bei aktivem Budget gesperrt. Fehlende Verbrauchswerte werden
    als geschätzt gebucht.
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
  - Über die Adapter ist `reviewed` keine Zustimmung, und ohne `preview_id`
    gibt es keinen Effekt.
  - Ein vom Modell gesetztes `confirmed: true` führt nichts aus.
  - Moduswechsel nach der Vorschau, geänderte Config, abgelaufene Karte und
    doppelte Zustellung ergeben keinen und keinen zweiten Schreibeffekt.
    Dasselbe gilt für Export und Live-Editor-Befehle über den KI-Pfad.
  - Laufstart und Resume gibt es nur bei „schreiben“; der Scope wird geprüft
    wie in der GUI. In Tests läuft das nur gegen den Fake-Runner.
  - Ein Brückentest gegen einen Test-Backend-Prozess:
    - beide Versionen und ein unbekanntes Versionsangebot bis `tools/list`,
    - die ausgehandelte Version im Header der Folgeanfragen,
    - keine stdout-Zeile für 202,
    - Backend nicht erreichbar.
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
      Dazu die Jev-Zweige in `runs_routes.cpp`
      (`record_jev_outcome_if_needed`, `jev_proposal_id` in der Provenienz)
      und die Decision-Record-Aufrufe beim Apply und bei dessen
      Wiederherstellung in `pi_routes.cpp` (`record_config_apply`,
      `reconcile_apply_intent`).
    - `test_run_start_naming.cpp` bleibt für die übrigen Startfälle; nur die
      Jev-Fälle gehen.
    - Tests: `test_ai_routes.cpp` und `fake_sidecar.hpp` entfernen, die
      Jev-Teile der Decision-Tests ebenfalls.
    - Die Probe und die einmalige Bereinigung aus 5.9.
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
  - Ein Skript in `scripts/` sucht nur nach **aktiver** Altintegration in
    Code, Skripten, Packaging und Docker: `3001`, `agent_service`,
    `sidecar_url`, `/api/ai/`, `completion-analysis`, `scan/analysis` und
    `jev`. Ausgenommen sind die Bereinigung selbst und ihre Tests.
    `openrouter` ist kein Suchbegriff, denn es bleibt ein gültiger Anbieter.
  - Ein Test der Bereinigung auf einem Fixture-Datenverzeichnis:
    - gemischte lokale und Modell-Antworten an allen drei Run-Chat-Orten,
    - eine Live-Sitzung mit Undo/Redo,
    - ein Schreibfehler mitten im Lauf und ein Neustart danach,
    - ein Restore eines älteren PI-Backups.

    Danach gilt:
    - Lokale Antworten, Live-Sitzung, Audit und Lernbestand sind erhalten.
    - Keine Modellantwort ist an einem der drei Orte mehr lesbar, auch nach
      dem Restore nicht.
    - Bilder, Cache und Artefakte im Lauf-Ordner sind unverändert.
    - Die Marke steht erst nach vollem Erfolg; ein zweiter Start ändert
      nichts.
    - Die Probe ändert weder Daten noch Marken.
  - C++-, Backend- und Frontend-Tests sind grün.
  - Auf den echten Daten der Person läuft nur die Probe. Die Bereinigung
    startet die Person selbst mit „Bereinigen“ in der GUI.

### M6: Doku und Changelog

- **Arbeit:**
  - KI-bezogene Pläne in `docs/PI/*` als abgelöst markieren oder nach
    `docs/attic/` verschieben.
  - `pi_workflow_gui3*.md` und `gui3_user_guide_*` nachziehen.
  - Ein Changelog-Eintrag. Er nennt die gelöschten alten Daten, die neue
    Key-Quelle und die alten Keys, die man von Hand löschen kann.
- **Prüfung:** `param_texts.test.mjs` und der Link-Check der Doku sind grün.
  Eine eigene Prüfung der aktiven Dokumentation (nicht `docs/attic/`, nicht
  Changelog) stellt sicher, dass keine Anleitung mehr den alten Sidecar
  startet oder Keys auf der alten KI-Karte eingeben lässt.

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
| 9.1 gemischte Bestände, Probe, Abschlussmarke, Restore | 5.9 (Regel je Speicherort, Ablauf, Löschjournal), M5 Prüfung; Herkunft neuer Nachrichten in 5.5 |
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

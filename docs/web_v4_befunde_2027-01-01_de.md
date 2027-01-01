# Web v4: Analyse und Befunde zur Umsetzung aus dem Pi-Roam-Plugin

Stand 01.01.2027. Abgleich der tatsächlichen Umsetzung gegen den [Plan für Web v4](web_v4_plan_2027-01-01_de.md), die [Funktionsliste v3 gegen Plugin](web_v4_funktionsliste_2027-01-01_de.md) sowie die Verträge [Gemeinsame Werte, Aufträge und Auslieferung](api/v4_state_orders_de.md) und [Vorschaubilder](api/v4_previews_de.md).

## 1. Untersuchte Stände

| Teil | Stand | Pfadbasis in diesem Dokument |
|---|---|---|
| `tile_compile` (inkl. `web_frontend_v4/` und `web_backend_cpp/`) | `cc4ebae9` (gebaut aus Plugin `f3d2c31`) | Wurzel von `tile_compile` |
| Plugin `main` | `a0b2351` (`pi-roam-tile-compile`) | Wurzel des Plugins |
| Plugin `v4` | `9bd35ec` (`pi-roam-tile-compile-v4`) | Wurzel des Plugins |
| Plugin `handy` | `506b8d5` + offene Änderungen im Arbeitsbaum (`pi-roam-tile-compile-handy`) | Wurzel des Plugins |

---

## 2. Architektur der Umsetzung

1. **Gemeinsamer Kern und Nahtstelle (`shell/` gegen `webapp/shell/`)**
   - Der gesamte Quelltext von v4 liegt lizenzkonform im MIT-lizenzierten Plugin-Repository (`0.7.0`).
   - Über 190 Dateien des Kerns erreichen Pi Roam, Chord und Node ausschließlich über `shell/*`; abgesichert durch `test/seam.test.ts:27-60`.
   - `npm run build:web` (`webapp/build.mjs:21-35`) ersetzt beim Bündeln mit esbuild alle relativen Importe auf `shell/*` durch `webapp/shell/*` und bricht fail-closed ab, sobald `@earendil-works/pi-roam` oder `node:*` erreicht wird oder Paketversionen in `node_modules` von `package.json` abweichen (`webapp/build.mjs:16-19`).
   - Das gebaute Artefakt in `web_frontend_v4/` umfasst `index.html`, `app-7MDMFJB6.js` (2,1 MB unkomprimiert), `app-GXQADR2Q.css` (330 KB), `look-QLZ2U6D3.css` (103 KB), elf Niphra-WOFF2-Schriftdateien und `LICENSES.txt` (79 KB).

2. **Laufzeitmodell im Browser**
   - Statt die Server-Objekte des Plugins neu zu schreiben, startet jeder Browser-Tab einen eigenen `@earendil-works/chord`-Host (`webapp/host.ts:34-68`, `webapp/main.tsx:100-127`) und lädt `server.ts` unverändert im Browser.
   - Hashes (`sha1`, `sha256`) und WebSockets stellt `webapp/shell/runtime.ts:18-105` bereit; da Browser-WebSockets keine Ping-Frames senden können, beantwortet `Socket.ping()` Pings anhand des Lebenszeichens (`backend.isAlive`, 15 s Watchdog) auf `/api/ws/system`.
   - Lauf-Dateien und Berichte liefert `webapp/shell/files.ts:15-42,96-103`: anzeigbare Dateien bis 32 MB als Blob-URL (HTML-Berichte isoliert in `<iframe sandbox srcdoc="…">` mit `default-src 'none'`), größere Dateien bis 512 MB und Downloads direkt über Backend-URLs.

3. **Backend-Integration (`web_backend_cpp`)**
   - **Auslieferung (`/v4/`)**: `web_backend_cpp/src/routes/v4_routes.cpp:61-85,133-140` liefert `web_frontend_v4/` mit `Cache-Control: public, max-age=31536000, immutable` für Dateien mit Inhalts-Hash und `no-store` samt `Content-Security-Policy: frame-ancestors 'self'` für HTML. `/ui/` bleibt parallel bestehen; `/` leitet weiter auf `/ui/` (`web_backend_cpp/src/main.cpp:347-352`).
   - **Gemeinsame Werte (`state_v4`)**: `webapp/backend.ts:83-121,146-210` und `webapp/stored.ts:28-92` halten Tischwerte über `GET/PUT /api/app/state/v4/<name>` mit `base_version` und verfolgen Änderungen live über `/api/ws/system?events=1&after_seq=…` (inklusive `ui_events_gap` und `backend_id`-Wechsel). Fehlt `state_v4`, `orders` oder `ws_ui_events`, läuft v4 im Nur-Lesen-Modus und speichert Ansichtswerte (`layout`, `touch-layouts`, `choice`) lokal in `localStorage`.
   - **Genau-einmal-Aufträge (`orders` + `hold.*`)**: Schreibende Aufrufe gehen mit `order_id` durch `webapp/shell/http.ts:56-108`; Start, Fortsetzen und Löschen belegen vorab `hold.<sha256>` über `expected` und `claims` (`webapp/shell/orders.ts:43-51,141-151`). Offene Aufträge im Zustand `unclear` oder `hung` sowie beschädigte Auftragsdateien zeigt `webapp/orders-note.tsx:28-93` mit Freigabe-Dialog.
   - **Rechte (`own_machine`)**: Kein Login/Pairing im eigenen Netz; `OwnMachineMiddleware` (`web_backend_cpp/include/own_machine.hpp:37-64`) und `webapp/shell/rights.ts:10-39` beschränken KI-Schlüssel/-Einstellungen, `/mcp`, Ordnerfreigabe (`grant-root`), `fs/open` und Katalog-/CLI-Installationen auf den eigenen Rechner.
   - **Vorschaubilder (`preview_edge`)**: Auf Touch-Geräten fordert `webapp/shell/runtime.ts:12-16` Bilder mit `edge` 960 bzw. 1600 an; der Live-Editor nutzt getrennte Bildabrufe mit `image_version`.

---

## 3. Umsetzungsstand nach Plan und Funktionsliste

### 3.1 Phasen des Plans

| Phase | Inhalt | Stand |
|---|---|---|
| Phase 0 | Klickbarer Entwurf, Browser-Probe mit Chord, Funktionsliste v3 gegen Plugin | umgesetzt |
| Phase 1 | Trennung in gemeinsamen Kern und `shell/`-Nahtstelle | umgesetzt (`test/seam.test.ts`) |
| Phase 2 | Lesendes Web v4, `/v4/` und `state_v4` im Backend | umgesetzt |
| Phase 3 | Fingerbedienung am Tisch, Ablaufansicht am Telefon, 5er-Leiste + Schritt-Reiter, Tablet-Split/Sheet | umgesetzt (`mobile/*`, `grid/fingers.ts`, `test/page/fingers.test.ts`, `test/page/mobile.test.ts`) |
| Phase 4 | Netzzugang ohne Pairing, `own_machine`, Abwehr fremder Herkünfte/öffentlicher Netze | umgesetzt (`own_machine.hpp`, `test_own_machine.cpp`) |
| Phase 5 | Bedienen über `orders` und `hold.*` (Scan, Config, Start, Queue, Resume, Stop, Delete) | umgesetzt (`test/web/web.test.ts`, `test_v4_state_orders.cpp`) |
| Phase 6 | Vorschauen (`edge`, Zeichnen, Histogramm), Live-Editor (inkl. KI-Schritten), Werkzeuge, KI-Seitenchat | weitgehend umgesetzt; Restpunkte siehe Abschnitt 4 |
| Phase 7 | Vollständiger Abgleich der Funktionsliste, Doku, Build-Prüfung, Startseiten-Entscheidung | offen |

### 3.2 Abgleich der Punkte L1–L22 und F1–F5

| Nr. | Thema | Stand | Nachweis / Befund |
|---|---|---|---|
| L1 | Ältere Config-Versionen als Änderungen laden | umgesetzt | `tiles/versions.tsx`, Backend `cb591cbf`, `2a6bc36b` |
| L2 | Config-Versionen eines Laufs beim Fortsetzen laden | umgesetzt | `tiles/resume-text.tsx`, `test/page/config.test.ts:144` |
| L3 | Entwurf als eigene Vorlage speichern | umgesetzt | `tiles/template.tsx` |
| L4 | Alle Parameter auf Vorgaben zurücksetzen | umgesetzt | `tiles/versions.tsx` |
| L5 | Ausschlussflächen und Messpunkte in BGE-Vorschau zeichnen | umgesetzt | `preview/draw.tsx`, `test/page/draw.test.ts` |
| L6 | Histogramm je Farbkanal in BGE- und HMS-Vorschau | umgesetzt | `preview/histogram.tsx` (nur Vorschauen, nicht im Live-Editor) |
| L7 | Liste gescannter Frames mit Header-Werten und Ausreißern | umgesetzt | `tiles/scanned-frames.tsx`, `frame-odds.ts` |
| L8 | Protokoll Zeile für Zeile öffnen und als Datei sichern | umgesetzt | `tiles/run-files.tsx:109-135` (`LogFile`) |
| L9 | Dateien eines Laufs auflisten, öffnen und speichern | umgesetzt | `tiles/run-files.tsx:24-107`, `webapp/shell/files.ts:17-40` |
| L10 | Frühere Bearbeitungsstände (`old-copies`) löschen | umgesetzt | `editor/old-copies.tsx` |
| L11 | KI im Live-Editor fragen | umgesetzt | `editor/large.tsx`, `ai/subjects.ts` |
| L12 | KI-Karte „Bild exportieren“ über eigenen Export ausführen | umgesetzt | `ai/acting.ts:55,91-100`, `ai/acting-card.tsx:105` |
| L13 | KI zu Scan, Dateien und Archiv fragen + fertige Fragen | umgesetzt | `ai/ready.tsx`, `tiles/run-files.tsx:83`, `ai/learning.tsx:63` |
| L14 | KI-Chat neben jeder Ansicht auf- und zuklappbar | umgesetzt | `ai/side.tsx`, `table-frame.tsx:132-156` (Rechner daneben, Mobil als Route-Sheet) |
| L15 | Zeile der Warteschlange an-/abschalten | umgesetzt | `tiles/lights.tsx`, `config/lights.ts` |
| L16 | Herkunft eines Laufs (KI / MCP) mit Aktionsliste | umgesetzt | `tiles/origin.tsx`, `tiles/runs.tsx` |
| L17 | Bericht und Status beider verglichener Läufe | umgesetzt | `tiles/comparison.tsx` |
| L18 | Lernarchiv: Vorschaubild, Neu-Verknüpfen, Pfade, Datei | **teilweise** | Vorschaubild und Relink in `ai/moved.tsx`; bekannte Pfade und Datei-Download fehlen (Befund B6) |
| L19 | PI-Speicherort anzeigen und setzen (`/api/pi/storage`) | **fehlt** | kein Aufruf im Quelltext (Befund B2) |
| L20 | MCP-Anschluss anzeigen (Adresse, Kopierbefehl, Warnungen) | umgesetzt | `ai/mcp.tsx:14-56` |
| L21 | Raw Stack vor dem Start vom Backend prüfen lassen | umgesetzt | `tools/orders-stack.ts`, `tools/calls.ts` (`preprocessing/check`) |
| L22 | Sprache und Hell/Dunkel in v4 umschalten | **fehlt** | kein Schalter in der Oberfläche (Befund B1) |
| F1 | Mehrere Ordner ohne Filter nacheinander rechnen | umgesetzt | `tiles/lights.tsx`, `test/page/queue.test.ts` |
| F2 | Freier Config-Text beim Fortsetzen + KI-Karten mit Config | **teilweise** | Text-Resume gebaut, KI-Karten mit `yaml`/`config_revision` weiter gesperrt (Befund B3) |
| F3 | KI führt Schritte im Live-Editor markiert & einzeln rücknehmbar aus | umgesetzt | `editor/`, Commit `8763b00` |
| F4 | Lauf-Ordner am eigenen Rechner öffnen | **teilweise** | nur auf Loopback sichtbar, nicht über eigene WLAN-/VPN-IP (Befund B4) |
| F5 | Stelle für 15 Minuten für MCP freigeben | umgesetzt | `ai/mcp.tsx:59-85` (`ShareSubject`) |

---

## 4. Konkrete Befunde und Abweichungen

### B1 — L22: Kein Umschalter für Sprache und Hell/Dunkel in Web v4

- **Soll:** Funktionsliste 1.1 L22 sieht für v4 eigene Umschalter für Sprache (DE/EN) und Erscheinungsbild (Hell/Dunkel) vor, da Pi Roam als Rahmen entfällt.
- **Ist:**
  - `webapp/host.ts:19-32` registriert zwar das Chord-Facet `LocaleChoice` mit Speicherung unter `localStorage["tile-compile.language"]`, aber keine Komponente in `webapp/` oder im Kern bietet einen Schalter an, der `LocaleChoice.choose(...)` aufruft. Die Sprache folgt ausschließlich `navigator.languages`.
  - `webapp/index.html:6` setzt `<meta name="color-scheme" content="light dark">`, besitzt aber keinen manuellen Hell/Dunkel-Umschalter.

### B2 — L19: PI-Speicherort (`/api/pi/storage`) nicht angebunden

- **Soll:** Funktionsliste 1.1 L19 sieht vor, den PI-Speicherort in v4 (beschränkt auf den eigenen Rechner) anzuzeigen und zu ändern (`GET` / `POST /api/pi/storage`).
- **Ist:** Weder im Kern (`ai/settings.tsx`) noch in `webapp/` kommt `/api/pi/storage` vor.

### B3 — F2: KI-Aktionskarten mit eigener Config (`yaml` / `config_revision`) weiterhin abgewiesen

- **Soll:** Plan Abschnitt 9 legt fest: *„Freier Config-Text beim Fortsetzen: bleibt […] KI-Karten mit eigener Config lassen sich damit über denselben Weg ansehen und freigeben.“*
- **Ist:** Der freie Config-Text beim Fortsetzen ist in `tiles/resume-text.tsx` umgesetzt, aber `ai/acting.ts:61-62` lehnt Karten für `tc_lauf_starten` und `tc_lauf_fortsetzen` weiterhin vorab ab, sobald `yaml` oder `config_revision` gesetzt ist:
  - `if (has("yaml")) return no("yaml");`
  - `if (has("config_revision")) return no("revision");`

### B4 — F4 / `own_machine`: „Ordner öffnen“ und Hinweistext prüfen nur Loopback statt `own_machine`

- **Soll:** Plan Abschnitt 6 und 9 sowie Backend-Commit `f55f094e` behandeln den eigenen Rechner auch dann als eigenen Rechner, wenn die Seite dort über seine eigene WLAN- oder VPN-Adresse geöffnet wird (`web_backend_cpp/include/own_machine.hpp:49-53`, geliefert als `own_machine: true` in `/api/app/constants`).
- **Ist:**
  - `tiles/run-files.tsx:48` blendet den Knopf „Ordner öffnen“ über `const here = isLoopback(location.hostname) && isLoopbackAddress(address);` ein. Öffnet man v4 auf dem Backend-Rechner über eine der von `start_backend.sh` ausgegebenen WLAN-/VPN-Adressen (z. B. `http://192.168.x.y:8080/v4/`), ist `isLoopback(location.hostname)` falsch und der Knopf fehlt, obwohl `backend.ownMachine` (`useMe().owner`) wahr ist und `/api/fs/open` vom Backend erlaubt würde.
  - `webapp/messages.ts:13,44` nennt bei `OWN_MACHINE_ONLY` weiterhin starr `http://127.0.0.1` (ebenso `own_machine.hpp:70`).

### B5 — Plan Abschnitt 4.5 (Unterwegs): Startbildschirm-Manifest und Aufwachen nach Schlafmodus fehlen

- **Startbildschirm / PWA:** Plan 4.5 sieht vor, v4 als Symbol auf dem Startbildschirm abzulegen. `web_backend_cpp/src/routes/v4_routes.cpp:54` kennt `.webmanifest`, aber `webapp/index.html` und `web_frontend_v4/` enthalten weder `manifest.webmanifest` noch ein App-/Touch-Icon (nur ein Inline-16×16-SVG-Favicon).
- **Aufwachen am Telefon:** Plan 4.5 verlangt, beim Zurückkehren aus dem Schlafmodus den Stand sofort neu zu lesen. Weder `webapp/backend.ts` noch `feed.ts` registrieren Listener auf `visibilitychange` oder `pageshow`; nach dem Aufwecken wartet die Seite bis zum Ablauf des 15-s-Watchdogs (`SILENT_MS` in `webapp/backend.ts:7`) bzw. bis zum nächsten Abfrageintervall (`listMs: 15_000` in `feed.ts:81`).

### B6 — Kleinere Restpunkte aus Funktionsliste (L18 und Abschnitt 3 „Auffällig“)

- **L18 (Lernarchiv):** Vorschaubild und Neu-Verknüpfen eines verschobenen Laufordners sind in `ai/moved.tsx` umgesetzt. Nicht übernommen wurden die Anzeige der bekannten Pfade aus `GET /api/pi/run-contexts/<id>` sowie das Speichern eines Schnappschusses als Datei (Schnappschüsse werden in `ai/learning.tsx:141-143` nur als Textblock eingeblendet).
- **Backend-Version anzeigen:** `GET /api/version` (Vorschlag aus Funktionsliste Abschnitt 3) wird in v4 nirgends abgefragt oder angezeigt.
- **Scan-Kennzahlen (`POST /api/scan/metrics`):** Der in Funktionsliste Abschnitt 3 vermerkte tote Pfad (weder Knopf in v4 noch Entfernung des Teils `metriken` aus `tc_scan`) ist unverändert offen.

### B7 — Build-Nachweis, Worktree-Divergenz und veraltete Dokumentation

- **Fehlender Build-Abgleich-Test (Plan Abschnitt 8):** Im Plan ist als Gegenmaßnahme vorgesehen, dass ein Test meldet, wenn `web_frontend_v4/` nicht zum Quelltext passt. Ein solcher Check existiert in `tile_compile` derzeit nicht.
- **Verteilter Entwicklungsstand im Plugin-Repo:**
  - `tile_compile` (`cc4ebae9`) liefert den Build aus Commit `f3d2c31`.
  - Im Plugin-Repository steht `main` noch vor dem v4-Merge auf `a0b2351`, Branch `v4` auf `9bd35ec`, und im Worktree `pi-roam-tile-compile-handy` liegen bereits weitere Commits (`d7e6f31`, `506b8d5`) sowie uncommittete Änderungen rund um den Live-Editor (`editor/follow.tsx`, `editor/rerun.ts`, `editor/large.tsx`, `table-view.tsx`, `test/page/editor.test.ts`), die noch nicht in `web_frontend_v4/` eingeflossen sind.
- **Veraltete Dokumentation:**
  - `README.md:10-11` im Plugin-Repository schreibt noch *„A card that exports a picture **can only be dismissed** in this version“*, obwohl L12 seit Commit `302965a` umgesetzt ist; auch `npm run build:web` / Web v4 wird dort noch nicht beschrieben.
  - `AGENTS.md` in `tile_compile` führt unter `Repository Map` weiterhin nur `web_frontend_v3/` und `web_frontend/` auf, noch nicht `web_frontend_v4/`.
  - `docs/web_v4_plan_2027-01-01_de.md:3` trägt noch den Kopfvermerk *„Plan, noch nichts gebaut“*.

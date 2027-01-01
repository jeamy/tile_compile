# Vertrag: Zugang für Telefon und Tablet

Grundlage: `docs/web_v4_plan_2027-01-01_de.md`, Abschnitt 6. Zu Hause im WLAN per Kopplung, unterwegs über VPN, **nie
direkt im Internet**. Fehler haben die Form `{"error":{"code","message","details":{}}}`. Erkennbar an `access` in
`api_features`.

## 1. Betrieb

| Betrieb | Einstellung | Verhalten |
|---|---|---|
| nur eigener Rechner | nichts (Vorgabe) | wie bisher, keine Anmeldung. Anfragen, die nicht vom eigenen Rechner kommen, etwa über einen Proxy: 401 |
| Netz | `TILE_COMPILE_NETWORK=1` und `TILE_COMPILE_HOST`; `start_backend.sh --network [adresse]`, Vorgabe `0.0.0.0` | eigener Rechner wie bisher, alle anderen nur gekoppelt |
| Netz hinter TLS | `TILE_COMPILE_NETWORK=1`, `TILE_COMPILE_HOST=127.0.0.1`, `TILE_COMPILE_PROXY=1` | wie Netz, der eigene Rechner braucht den Besitzerschlüssel (Abschnitt 2) |
| Docker, Port nur auf `127.0.0.1` | Vorgabe der Startskripte | wie „nur eigener Rechner“ |
| Docker im Netz | `start_gui3_docker.sh --network [adresse]` oder in `.env` `TILE_COMPILE_NETWORK=1` und `TILE_COMPILE_DOCKER_BIND=0.0.0.0` | wie Netz, der eigene Rechner braucht den Besitzerschlüssel. KI und MCP sind aus |

**Lauscht das Backend außerhalb von Loopback, ohne dass der Netzzugang eingeschaltet ist, startet es nicht** und sagt,
welche Einstellung fehlt. Im Container zählt die Adresse, auf der Docker den Port veröffentlicht
(`TILE_COMPILE_DOCKER_BIND`); ist sie unbekannt, startet es ebenfalls nicht.

Gegenstellen mit einer öffentlichen IP-Adresse werden immer abgewiesen, auch gekoppelt. Erlaubt sind private Netze,
Link-Local und `100.64.0.0/10` (VPN). Das fängt eine versehentliche Portfreigabe am Router ab, ersetzt aber kein VPN.

## 2. Eigener Rechner

Eine Anfrage kommt nur dann vom eigenen Rechner, wenn **alles** zutrifft:

- Die Gegenstelle der Verbindung ist Loopback, oder genau die eine eigene Adresse, auf der das Backend lauscht.
- `Host` ist `localhost`, `127.0.0.0/8` oder `[::1]`, im zweiten Fall diese Adresse.
- Kein Kopf einer Weiterleitung ist da: `Forwarded`, `X-Forwarded-*`, `X-Real-IP`, `Via` und ähnliche.
- Die Anfrage ist nicht HTTP/1.0. So leitet nginx ohne weitere Einstellung weiter.

Ein Proxy kann das alles weglassen; dann ist er von einem Browser am selben Rechner nicht zu unterscheiden. Deshalb gilt
mit `TILE_COMPILE_PROXY=1`, und im Container mit Netzzugang, zusätzlich der **Besitzerschlüssel**: Das Backend legt ihn
in `<Zugangsordner>/owner_key` ab (nur für den Besitzer lesbar). Wer
`http://127.0.0.1:8080/pair/#owner=<Schlüssel>` einmal öffnet, bekommt ein Cookie und gilt dort als eigener Rechner. Es
wirkt nur mit lokalem `Host`. Das Docker-Skript zeigt den Link an. Neuer Schlüssel: Datei löschen, neu starten.

Der Zugangsordner ist `<runtime>/access`, sonst `TILE_COMPILE_ACCESS_DIR`; im Docker liegt er im Datenordner, damit
Geräte ein neues Image überleben.

## 3. Stufen

| Stufe | Darf |
|---|---|
| `none` | nur `/pair/` und die Kopplung |
| `view` (ansehen) | lesen: Läufe, Protokolle, Bilder, Config, Werte, Aufträge, Live-Kanäle |
| `operate` (bedienen) | dazu starten, stoppen, fortsetzen, scannen, Config speichern, Werkzeuge, Live-Editor, Ordner auflisten, und mit `ki` die KI |
| `local` (eigener Rechner) | dazu Löschen, Ordnerfreigabe, Programmpfade, MCP, Geräte, Installationen und Kataloge, Lernarchiv ändern, Einstellungen und Keys der KI |

- **Eine Tabelle** ordnet jede Route einer Stufe zu (`access_table.hpp`). Was nicht darin steht, ist aus dem Netz
  gesperrt. Ein Test vergleicht sie mit allen Routen im Quelltext.
- `view` sieht nur Läufe im Ordner der Läufe und solche, die das Backend schon kennt. Ein `run_dir` oder eine Lauf-ID mit
  Pfad außerhalb, `path` bei der Config und `dir` bei den Presets brauchen `operate`.
- `operate` liest Dateien nur aus Ordnern, die ein Lauf sind, und als Config nur `.yaml` und `.yml`.
- Den Zugangsordner und die Keys der KI gibt keine Route heraus, auch nicht am eigenen Rechner.
- **Programmpfade:** Nennt ein Gerät in `astap_bin`, `astap_cli` oder `astap_data_dir` etwas anderes als die gespeicherte
  Config, kommt 403 `PROGRAM_PATH_LOCAL_ONLY`, gleich ob als Feld, im Config-Text oder in einem Teil der Warteschlange.
  Gleiche oder leere Werte gehen durch. Eine Config speichern Geräte nur an den üblichen Ort.

**KI.** Ein Gerät mit `operate` darf fragen (`/ws/ki`), Gespräche und Verbrauch lesen, Bezüge anlegen und Karten annehmen
oder verwerfen; die KI darf dabei Schritte im Live-Editor ausführen. Das Feld `ki` am Gerät schaltet das ab. Karten, die
einen Lauf starten, fortsetzen oder stoppen, nimmt ein Gerät nicht an (`ACCESS_LEVEL`): Das geht dort über die normalen
Wege. Karten mit Programmpfaden auch nicht. Nur am eigenen Rechner: Keys, Anbieter, Modell, Preise, Budget, Protokoll,
Gespräche löschen, Bezug für MCP freigeben. Das Monatsbudget gilt für alle zusammen. Anfragen nimmt die KI nur von der
eigenen Seite an, nicht von `TILE_COMPILE_ALLOWED_ORIGINS`.

| Status | `code` | Wann |
|---|---|---|
| 401 | `ACCESS_REQUIRED` | nicht gekoppelt, widerrufen, oder der Netzzugang ist aus. Sagt nie mehr als das |
| 403 | `ACCESS_LEVEL` | gekoppelt, aber die Stufe reicht nicht; `details.needed`: `operate` oder `local` |
| 403 | `ACCESS_KI` | die KI ist für dieses Gerät ausgeschaltet |
| 403 | `PROGRAM_PATH_LOCAL_ONLY` | siehe oben; `details.field` |

Ein Aufruf von `/`, `/ui/` oder `/v4/` ohne Kopplung leitet auf `/pair/`. Ob es einen unbekannten Pfad gibt, beantwortet
der Webserver vor der Prüfung (404 oder 405); mehr erfährt niemand.

## 4. Koppeln

1. Am eigenen Rechner: Stufe und Adresse wählen, `POST /api/access/codes`.
2. Der QR-Code enthält `url`, zum Beispiel `http://192.168.1.5:8080/pair/#code=K7QF-3MXA`. Das Teil nach `#` verlässt
   den Browser nicht und steht in keinem Protokoll. Wer nicht scannen kann, öffnet die Adresse und tippt den Code.
3. Die Kopplungsseite fragt nach einem Namen und ruft `POST /api/access/pair`. Danach geht es nach `/v4/`, oder nach
   `/ui/`, solange v4 nicht installiert ist.

Der Code gilt **5 Minuten** und **einmal**; ein neuer ersetzt den alten. Nach 5 falschen Versuchen ist die Gegenstelle
10 Minuten gesperrt, nach 30 insgesamt verfällt der Code. Er lebt nur im Speicher.

Das Gerät bekommt ein zufälliges Geheimnis (256 Bit). Im Backend liegt nur dessen Prüfsumme. Im Browser ist es das Cookie
`tc_device`: `HttpOnly`, `SameSite=Strict`, und `Secure`, sobald die Seite über https kam.

| Route | Stufe | |
|---|---|---|
| `GET /api/access/me` | jeder | `{"level":"operate","ki":true,"device":{"id":"…","name":"Telefon"},"network":true}`; `device` ist sonst `null` |
| `POST /api/access/pair` | jeder | `{"code":"K7QF-3MXA","name":"Telefon"}` → wie `me`, und das Cookie |
| `POST /api/access/owner` | jeder | `{"key":"…"}` → das Cookie des Besitzers (Abschnitt 2) |
| `POST /api/access/leave` | `view` | dieses Gerät abmelden |
| `GET /api/access/addresses` | `local` | `{"items":[{"address":"192.168.1.5","interface":"wlan0","kind":"wifi","url":"http://192.168.1.5:8080"}]}` |
| `POST /api/access/codes` | `local` | `{"level":"operate","ki":true,"address":"192.168.1.5"}` → `{"code","level","ki","address","url","expires_at"}`; `ki` ist ohne Angabe `true`, `address` die erste der Liste |
| `DELETE /api/access/codes` | `local` | den offenen Code verwerfen |
| `GET /api/access/devices` | `local` | `{"items":[{"id","name","level","ki","kind","created_at","last_seen_at","last_address"}]}` |
| `PATCH /api/access/devices/<id>` | `local` | `name`, `level`, `ki` ändern. Wird aus `view` `operate`, ist `ki` an, wenn nichts anderes dabeisteht |
| `DELETE /api/access/devices/<id>` | `local` | widerrufen |

- `kind` einer Adresse: `tls`, `vpn`, `wifi`, `lan`, `other`, in dieser Reihenfolge. Die Oberfläche
  bietet WLAN („zu Hause“) und VPN („zu Hause und unterwegs“) gleichwertig an. Netze von Docker und
  virtuellen Maschinen fehlen. Im Container und hinter TLS kennt das Backend die Adressen nicht:
  `TILE_COMPILE_PUBLIC_ADDRESSES=192.168.1.5,https://tile.example.org`. `address` nimmt nur, was in der Liste steht.
- `last_seen_at` steht spätestens nach einer Stunde auf der Platte.
- Widerruf und neue Stufe wirken sofort, auch für offene WebSockets (sie schließen binnen einer Sekunde).

| Status | `code` | Wann |
|---|---|---|
| 400 | `BAD_REQUEST` | falsche Form |
| 403 | `CODE_INVALID` | Code falsch, abgelaufen oder verbraucht; das wird nicht unterschieden. Auch: falscher Besitzerschlüssel |
| 404 | `DEVICE_NOT_FOUND` | unbekannte `id` |
| 409 | `NETWORK_OFF` | Code erstellen ohne Netzzugang; die Meldung nennt die Einstellung |
| 409 | `TOO_MANY_DEVICES` | mehr als 50 |
| 429 | `TOO_MANY_ATTEMPTS` | zu viele falsche Versuche; `details.retry_after_s` |
| 503 | `ACCESS_NOT_SAVED` | nicht auf die Platte gebracht. Beim Koppeln: nicht gekoppelt. Beim Widerruf: gesperrt bis zum nächsten Start, bitte wiederholen |

## 5. Für die Oberfläche

`GET /api/app/constants` enthält `"access":{"level","ki","device","network"}`. Knöpfe danach sperren; das Backend prüft
trotzdem. Bei `ACCESS_REQUIRED` auf einer offenen Seite: nach `/pair/`.

`by` und `order_by` (`docs/api/v4_state_orders_de.md`) setzt das Backend bei gekoppelten Geräten auf deren Namen.

**Pi-Plugin auf einem anderen Rechner:** ein eigenes Gerät. Koppeln mit `{"code","name","as":"key"}`; die Antwort enthält
einmalig `key`, ein Cookie gibt es nicht. Danach jede Anfrage, auch WebSockets, mit `Authorization: Bearer <key>`. Auf
demselben Rechner braucht das Plugin nichts.

## 6. Was das schützt und was nicht

- **http im WLAN ist unverschlüsselt.** Wer im selben Netz mitlesen kann, sieht Inhalte und Cookie und kann damit das
  Gerät spielen, bis es widerrufen ist. Im eigenen WLAN mit Kennwort und vertrauten Geräten ist das vertretbar, in
  Gäste-, Firmen- oder Hotelnetzen nicht. Dort VPN oder TLS.
- **VPN** (WireGuard, Tailscale): verschlüsselt selbst. Beim Koppeln die Adresse des VPN wählen; sie geht auch zu Hause.
  Cookies hängen an der Adresse: Wer WLAN- und VPN-Adresse nutzen will, koppelt je Adresse einmal.
- **TLS davor** (Caddy, nginx): Betrieb „Netz hinter TLS“, den Namen in `TILE_COMPILE_ALLOWED_HOSTS` und
  `TILE_COMPILE_PUBLIC_ADDRESSES`. Der Proxy muss `Host` durchreichen und `X-Forwarded-Proto` setzen.
- In Docker sieht das Backend oft nur die Adresse des Docker-Netzes; die Sperre öffentlicher Adressen greift dann nicht.
- Keine Portfreigabe am Router. Programme auf dem eigenen Rechner sind nicht ausgesperrt, sie gelten als er.

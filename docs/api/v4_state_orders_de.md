# Vertrag: gemeinsame Werte, Aufträge und Auslieferung der Oberfläche

Grundlage: `docs/web_v4_plan_2027-01-01_de.md`, Abschnitt 5. Gilt für das Backend in `web_backend_cpp`.
Alle Fehler dieses Vertrags haben die Form `{"error":{"code","message","details":{}}}`. Die vorhandenen Routen behalten
ihre, meist `{"error":true,"code","message","details"}`, auch bei einer Wiederholung. Programme entscheiden nach `code`,
nie nach `message`.

Was vorhanden ist, sagt `GET /api/app/constants` in `api_features`. Fehlt ein Eintrag, kann das Backend es nicht:

| Eintrag | Bedeutung |
|---|---|
| `state_v4` | Abschnitt 1 |
| `orders` | Abschnitt 2, samt `expected`, `claims` und `release` |
| `ws_ui_events` | Abschnitt 3 |
| `ui_v4` | Abschnitt 4: Auslieferung; auch dann, wenn der Ordner noch fehlt |

## 1. Gemeinsame Werte

Ein Wert hat einen Namen (`[a-z][a-z0-9_.-]{0,63}`), beliebiges JSON und eine **Version**. Die Werte liegen in
`<runtime>/v4/state.json`, getrennt von `ui-state`.

- Versionen werden nur größer, auch über Löschen und einen Verlust der Datei hinweg. Sie sind nicht fortlaufend: nur auf
  Gleichheit vergleichen, nie rechnen. `0` heißt: den Wert gibt es nicht.
- Geschrieben wird ganz oder gar nicht. Ist die Platte voll, bleibt der alte Wert gültig.

| Route | Antwort |
|---|---|
| `GET /api/app/state/v4` | `{"values":{"plan":{…}},"latest_seq":412,"backend_id":"…"}` |
| `GET /api/app/state/v4/<name>` | ein Wert; gibt es ihn nicht: 200 mit `version: 0`, `value: null` |
| `PUT /api/app/state/v4/<name>` | der neue Stand |

```json
PUT /api/app/state/v4/plan
{"base_version": 1798800007000, "value": {"input_dir": "/data/m31"}, "by": "Telefon"}

200 {"name":"plan","version":1798800008000,"value":{"input_dir":"/data/m31"},"by":"Telefon","updated_at":"2027-01-01T20:00:00Z","unchanged":false}

409 {"error":{"code":"STATE_CONFLICT","message":"…","details":{"current":{"name":"plan","version":1798800011000,"value":{…},"by":"Rechner","updated_at":"…"}}}}
```

- `base_version` ist Pflicht, `0` zum Anlegen. `value: null` löscht. `by` ist freier Text bis 80 Zeichen, für die Anzeige.
- Steht der gesendete Inhalt schon da, kommt 200 mit `unchanged: true` und der vorhandenen Version, auch bei veralteter
  `base_version`. Ein PUT darf nach einem Abbruch deshalb einfach wiederholt werden.
- Grenzen: 256 KiB je Wert, 4 MiB und 200 Werte zusammen.
- Keine Schlüssel oder Kennwörter ablegen: Jede Oberfläche liest alles.
- Namen mit `hold.` am Anfang sind für kurzlebige Werte, etwa um einen einzelnen Vorgang über `claims` zu belegen. Das
  Backend räumt sie selbst auf, jeweils beim nächsten PUT, das einen anderen Wert ändert: sobald ein Auftrag sie verbraucht hat, sonst
  nach 24 Stunden ohne Änderung. Was ein offener Auftrag in `claims` hält, bleibt. Aufgeräumt heißt gelöscht, mit der
  Meldung `version: 0`; ein Auftrag mit der alten Version scheitert dann an `PLAN_CHANGED`. Alle anderen Werte bleiben,
  bis jemand sie löscht.

| Status | `code` | Wann |
|---|---|---|
| 400 | `BAD_REQUEST` | kein JSON-Objekt, `base_version` oder `value` fehlt oder hat den falschen Typ |
| 400 | `STATE_NAME_INVALID` | Name passt nicht zum Muster |
| 409 | `STATE_CONFLICT` | `base_version` ist veraltet; `details.current` ist der jetzige Stand |
| 413 | `STATE_TOO_LARGE` | eine Grenze ist überschritten; `details.limit` |
| 503 | `STATE_NOT_SAVED` | `PUT`: nicht auf die Platte gebracht; der alte Stand gilt weiter |
| 503 | `STATE_UNAVAILABLE` | `GET`: der Ordner ist gerade nicht lesbar, oder ein zweites Backend benutzt ihn. Nicht als leer behandeln, später erneut fragen |

## 2. Aufträge

Ein Auftrag ist **ein Versuch, etwas zu bewirken**. Er entsteht, wenn eine Anfrage `order_id` im JSON-Körper trägt. Das
geht bei jeder Route unter `/api/`, die mit `POST`, `PUT`, `PATCH` oder `DELETE` etwas bewirkt: Start und Warteschlange,
Fortsetzen, Stoppen, Löschen, Scan, Ordnerfreigabe, Config, Werkzeuge, Live-Editor. Ausgenommen sind `/api/ki/*` (eigene
Karten), `/api/orders/*` und `/api/app/state/v4/*`. Ohne `order_id` verhält sich jede Route wie bisher.

```json
POST /api/runs/start
{"order_id":"k3J9_q0vT1mZx8Rb2LwYfA", "order_by":"Telefon",
 "expected":{"plan":1798800008000}, "claims":["plan"],
 "input_dir":"/data/m31", "run_name":"m31"}

202 {"job_id":"…","run_id":"m31_…","run_dir":"…","order_id":"k3J9_q0vT1mZx8Rb2LwYfA","order_state":"done","replayed":false}
```

| Feld | Bedeutung |
|---|---|
| `order_id` | 16 bis 64 Zeichen aus `A-Za-z0-9_-`, zufällig. Je Versuch eine neue; `crypto.getRandomValues` geht auch ohne HTTPS, `randomUUID` nicht |
| `order_by` | freier Text bis 80 Zeichen, für die Anzeige |
| `expected` | Versionen gemeinsamer Werte, die der Mensch vor sich hatte |
| `claims` | Namen aus `expected`, die dieser Auftrag verbraucht |

Die vier Felder nimmt das Backend heraus; die Route sieht sie nie. `order_by` und `by` sind eine Selbstauskunft.

**Ablauf.** Das Backend prüft Nummer, `expected` und `claims`, schreibt den Auftrag auf die Platte und führt ihn erst dann
aus. Gelingt das Schreiben nicht, geschieht nichts. Eine Anfrage, die nicht vollständig ankam, wird nie ausgeführt.

**Antwort.** Hat die Route gearbeitet, trägt ihre JSON-Antwort zusätzlich `order_id`, `replayed` und `order_state`, auch bei
einem Fehler. `order_state` ist der Zustand des Auftrags nach dieser Anfrage, siehe unten. Nach einem Fehler entscheidet er,
nicht der Status: `refused` heißt, es geschah nichts, ein neuer Versuch mit neuer Nummer ist sicher; `unclear` heißt, erst
nachsehen. Antworten, die das Backend vor der Route gibt (Tabelle unten), haben kein `order_state`.

**Wiederholen.** Dieselbe Nummer mit demselben Inhalt liefert das erste Ergebnis, mit demselben Status und
`"replayed": true`. Das gilt auch für Ablehnungen der Route (`refused`): Wer es nach `RUN_ACTIVE` erneut versuchen will, nimmt eine
neue Nummer. Der Inhalt wird über Methode, Pfad mit Abfrage und Körper (ohne `order_id` und `order_by`, Reihenfolge der
Felder egal) mit einer Prüfsumme verglichen.

**Zwei Geräte.** `expected` stellt sicher, dass beide vom selben Stand reden; `claims`, dass nur einer ihn verwendet.
Solange ein Auftrag läuft oder ungeklärt ist, hält er seine `claims`. Nach einem Erfolg bekommt jeder verbrauchte Wert
eine neue Version bei gleichem Inhalt, der zweite scheitert also mit `PLAN_CHANGED`. Nach einer Ablehnung bleibt alles,
wie es war. Starts sollen `claims` immer nutzen: Zwei Starts mit Zeitstempel im Namen ergäben sonst zwei Läufe. Davon
unabhängig prüfen und belegen die Routen den Laufordner unter einer Sperre (`RUN_ACTIVE`, `RUN_TARGET_EXISTS`). Die
Config sichert `expected_source_sha256` bei `/api/config/save` (`CONFIG_SOURCE_CHANGED`).

**Zustände**

| `state` | Bedeutung |
|---|---|
| `running` | angenommen, die Route arbeitet noch. Gemeint ist die Anfrage, nicht der Lauf |
| `done` | die Route hat mit 2xx geantwortet |
| `refused` | die Route hat abgelehnt, es geschah nichts: 4xx, oder ein 5xx, bei dem das feststeht |
| `unclear` | das Backend endete mittendrin, die Route hat mit 5xx geantwortet, oder die Zeile des Auftrags ist beschädigt. Ob etwas geschah, muss ein Mensch nachsehen. Wird nie von selbst wiederholt |
| `released` | war `unclear` oder hing, ein Mensch hat nachgesehen; die `claims` sind frei, die Nummer bleibt verbraucht |

**Hängende Route.** Ein Auftrag, der seit mindestens einer Stunde `running` ist, trägt beim Abfragen `"hung": true`. Seine
Route kann noch fertig werden. `release` antwortet darauf mit `ORDER_HUNG`; erst mit `"force": true` wird er freigegeben und
behält `"hung": true`. Endet die Route danach doch noch, bleibt er `released`; `"late": true` und `result` sagen, wie sie
endete. Davor wirkt `force` nicht: Ein jüngerer laufender Auftrag ergibt `ORDER_NOT_UNCLEAR`.

`job_id` und `session_id` in einem alten Ergebnis können nach einem Neustart unbekannt sein; `run_id` und `run_dir`
gelten weiter. Bei einer Warteschlange ist der ganze Start ein Auftrag, seine `claims` gelten für alle Teile.

Im Live-Editor sind Öffnen, Export und das Löschen alter Kopien Aufträge. Die einzelnen Schritte nicht: Jeder Auftrag
schreibt auf die Platte, und dort schützt schon die Revision der Sitzung.

**Abfragen und freigeben**

| Route | Antwort |
|---|---|
| `GET /api/orders` | `{"items":[…],"open":1}`, neueste zuerst. `?state=open` nur `running` und `unclear`; `?limit=` 1 bis 500, sonst 100 |
| `GET /api/orders/<id>` | der Auftrag, samt `result` |
| `POST /api/orders/<id>/release` | `unclear` wird `released`; `{"by":"Telefon","force":true}` möglich, `force` nur für eine hängende Route. Wiederholen schadet nicht |

```json
{"order_id":"k3J9_q0vT1mZx8Rb2LwYfA","state":"done","method":"POST","path":"/api/runs/start","by":"Telefon",
 "subject":{"input_dir":"/data/m31","run_name":"m31"},"claims":["plan"],
 "created_at":"2027-01-01T20:00:01Z","finished_at":"2027-01-01T20:00:02Z",
 "result":{"status":202,"body":{"job_id":"…","run_id":"m31_…"}}}
```

- `subject` nennt nur, was zum Nachsehen nötig ist: `run_id`, `run_name`, `run_dir`, `runs_dir`, `input_dir`, `path`,
  `from_phase`. Der Körper der Anfrage wird nicht gespeichert.
- In der Liste fehlt `result.body`. Von einer Antwort über 64 KiB werden nur Felder bis 4 KiB behalten, also etwa
  `session_id`, aber kein Bild; die Wiederholung trägt dann zusätzlich `"omitted": true`.
- Nach 30 Tagen oder 2000 neueren Aufträgen entfällt das Ergebnis, die Nummer bleibt bekannt (`ORDER_EXPIRED`). Offene Aufträge altern nicht.

**Beschädigte Auftragsdatei.** Ist `orders.jsonl` beschädigt oder weg, hebt das Backend das Vorhandene als
`orders.jsonl.damaged-<zeit>` auf. Aufträge, deren Nummer noch sicher lesbar ist, kommen als `unclear` mit
`"damaged": true` zurück. Können andere fehlen, steht für sie ein eigener Eintrag in `GET /api/orders?state=open`:
`order_id` beginnt mit `damaged-`, `unknown_orders` nennt, wie viele es mindestens sind, `subject.path` die aufgehobene Datei.
Solange er offen ist, ergibt jede unbekannte Nummer `ORDER_HISTORY_DAMAGED`, beim Senden wie beim Abfragen: Sie könnte schon
gewirkt haben. Nach dem Nachsehen diesen Eintrag freigeben, danach gehen neue Aufträge wieder. Die Versionen aller
gemeinsamen Werte sind nach einem Schaden neu, ein alter Plan gilt also als geändert.

**Nach einem Abbruch:** `GET /api/orders/<id>` fragen. 404 `ORDER_NOT_FOUND`: nie angekommen, dieselbe Anfrage mit derselben Nummer noch
einmal senden. `running`: warten. Sonst steht das Ergebnis da. Einfach noch einmal senden ist ebenso sicher.

| Status | `code` | Wann | Geschehen ist |
|---|---|---|---|
| 400 | `ORDER_INVALID` | `order_id`, `order_by`, `expected` oder `claims` haben die falsche Form, oder ein Körper mit `order_id` ist kein JSON-Objekt | nichts |
| 400 | `JSON_TOO_DEEP` | der Körper ist mehr als 200 Ebenen tief verschachtelt; gilt für jede Anfrage mit Wirkung unter `/api/`, auch ohne `order_id` | nichts |
| 400 | `ORDER_NOT_SUPPORTED` | die Route nimmt keine Aufträge (`/api/ki/*` u. a., siehe oben) | nichts |
| 404 | `ORDER_NOT_FOUND` | unbekannte Nummer (`GET`, `release`) | nichts |
| 409 | `PLAN_CHANGED` | `expected` passt nicht; `details.changed: [{"name","expected","current"}]` | nichts, die Nummer ist nicht verbraucht |
| 409 | `ORDER_CLAIMED` | ein anderer offener Auftrag hält einen der `claims`; `details.order` | nichts, die Nummer ist nicht verbraucht |
| 409 | `ORDER_MISMATCH` | die Nummer gehört zu anderem Inhalt; `details.order` | durch diese Anfrage nichts |
| 409 | `ORDER_RUNNING` | dieselbe Anfrage wird gerade ausgeführt; `details.order` | noch offen |
| 409 | `ORDER_UNCLEAR` | Ausgang unbekannt; `details.order` | durch diese Anfrage nichts |
| 409 | `ORDER_RELEASED` | wurde nachgesehen und freigegeben; für einen neuen Versuch neue Nummer | durch diese Anfrage nichts |
| 409 | `ORDER_EXPIRED` | Ergebnis nicht mehr vorhanden, Nummer verbraucht | durch diese Anfrage nichts |
| 409 | `ORDER_NOT_UNCLEAR` | `release` auf einen Auftrag, der weder `unclear` ist noch hängt | nichts |
| 409 | `ORDER_HUNG` | `release` ohne `force` auf eine hängende Route; `details.order` | nichts freigegeben; die Route kann noch wirken |
| 503 | `ORDER_NOT_RECORDED` | konnte nicht auf die Platte geschrieben werden, oder der Ordner ist nicht lesbar oder von einem zweiten Backend belegt (auch `GET` und `release`) | nichts, die Nummer ist nicht verbraucht |
| 503 | `ORDER_HISTORY_DAMAGED` | unbekannte Nummer, während verlorene Aufträge nicht nachgesehen sind; `details.order` ist der freizugebende Eintrag | durch diese Anfrage nichts; die Nummer kann schon früher gewirkt haben |

Ist die Platte erst nach der Ausführung voll, kommt das Ergebnis trotzdem an. Das Backend trägt es nach, sobald es geht;
endet es vorher, ist der Auftrag danach `unclear`.

## 3. Meldungen

Jede Änderung steht in `GET /api/app/ui-events?after_seq=<n>`, ohne den Inhalt:

| `event` | `source` | `payload` |
|---|---|---|
| `app.state_v4.changed` | `app.state_v4` | `{"name","version","by"}`; `version: 0` nach dem Löschen |
| `order.changed` | `orders` | `{"order_id","state","path","by"}` |

Dieselben Meldungen kommen über den System-WebSocket, wenn man sie bestellt:
`/api/ws/system?events=1&after_seq=<n>`. Ohne `events=1` bleibt er wie bisher.

```json
{"type":"system_heartbeat","ts":"…","status":"ok","latest_seq":412,"backend_id":"…","payload":{…}}
{"type":"ui_event","seq":413,"ts":"…","event":"order.changed","source":"orders","run_id":null,"job_id":null,"payload":{…}}
{"type":"ui_events_gap","latest_seq":900}
```

- Das Lebenszeichen kommt sofort und dann alle 5 Sekunden. Bleibt es 15 Sekunden aus, neu verbinden, mit der letzten
  gesehenen `seq`. Ohne `after_seq` beginnt der Strom beim jetzigen Stand.
- Nach `ui_events_gap` fehlen Meldungen: Werte und offene Aufträge neu laden, ab `latest_seq` weiter.
- `backend_id` wechselt mit jedem Start des Backends, auch in der Antwort von `ui-events`. Bei einem Wechsel neu laden.
- Ziehen und Tippen nicht einzeln speichern, sondern erst das Ergebnis: Jeder PUT erzeugt eine Meldung für alle.

## 4. Auslieferung

| Adresse | Inhalt |
|---|---|
| `/` | leitet auf `/ui/`, ohne die Oberfläche auf `/v3/` |
| `/ui/` | die Oberfläche aus `web_frontend_v4`; ein anderer Ordner geht mit `TILE_COMPILE_UI_V4_DIR` |
| `/ui/i18n/<sprache>.json` | immer aus `web_frontend_v3/i18n`, siehe unten |
| `/v3/` | alte Oberfläche (v3) aus `web_frontend_v3` (`TILE_COMPILE_UI_DIR`) |
| `/v4`, `/v4/…` | die Adresse aus v0.7.0; leitet samt Abfrage auf dieselbe Stelle unter `/ui/` |

Der Ordner der Oberfläche wird bei jeder Anfrage gesucht, ein Neustart ist nicht nötig. Fehlt er, antwortet `/ui/` mit 404
`UI_V4_NOT_INSTALLED`.

**`/ui/i18n/` ist eine feste Adresse.** Die Oberfläche und jede Version des Pi-Roam-Plugins lesen dort Beschriftungen und
Hilfen der Parameter. Sie bleibt, auch wenn die alte Oberfläche einmal entfällt.

Für die Dateien unter `/ui/` gilt:

| Datei | `Cache-Control` |
|---|---|
| `*.html`, und jeder Pfad ohne Dateiendung (liefert `index.html`) | `no-store` |
| mit Prüfsumme im Namen: `-` oder `.`, dann 8 oder mehr Zeichen nur aus `A-Z2-7` oder nur aus `0-9a-f` mit mindestens einer Ziffer und einem Buchstaben, dann die Endung, etwa `app-K3J7QWER.js` | `public, max-age=31536000, immutable` |
| alles andere, auch `sw.js` | `no-cache` |

Eine fehlende Datei mit Endung ergibt 404, nie `index.html`. Die Seite darf nur von derselben Herkunft eingebettet werden.

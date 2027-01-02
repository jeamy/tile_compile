# Vertrag: Anmeldung per Konto (OpenRouter, ChatGPT), v1

Ergaenzt `ki_mcp_contract_de.md` (Abschnitte 5.2, 9.2, 10). Neben dem API-Key kann
sich eine Person per Konto anmelden. Gebaut ist nur, was die Anbieter fremden
Programmen ausdruecklich erlauben:

- OpenRouter: OAuth PKCE (https://openrouter.ai/docs/guides/overview/auth/oauth).
- ChatGPT Go/Plus/Pro: "Sign in with ChatGPT" fuer Open-Source-Programme
  (https://developers.openai.com/siwc/token-sharing-open-source, Vorschau).

## 1. Erkennen und Regeln

- `GET /api/app/constants` -> `api_features` enthaelt `"ki_konto"`.
- Anmelden und Abmelden nur am eigenen Rechner: sonst 403 `OWN_MACHINE_ONLY`.
  Danach gilt die Anmeldung fuer alle Geraete wie ein Key.
- Tokens liegen wie die Keys in `ki_keys.json` (0600). Keine Route gibt sie
  zurueck, kein Protokoll nennt sie, sie gehen nur an den Anbieter.
- Eine Ausnahme: Beim erneuten Anmelden steht in der `url` von
  `chatgpt/anmelden` das gemerkte ID-Token als `id_token_hint` (und die
  E-Mail-Adresse als `login_hint`), so wie OpenAI es vorsieht. Diese `url` wird
  nur geoeffnet, nie protokolliert oder gespeichert.

## 2. Zustand

`GET /api/ki/konto` ->

```json
{ "chatgpt": { "angemeldet": true, "nutzung": true, "konto": "name@example.org",
               "angebot": "chatgpt", "vorgang": null },
  "openrouter": { "angebot": "openrouter", "angemeldet": true, "vorgang":
                  { "stand": "wartet", "ohne_ruecksprung": false, "meldung": "" } } }
```

- `angemeldet`: es liegen Zugangsdaten vor. `nutzung` (nur ChatGPT): das Konto
  erlaubt, Anfragen ueber das Abo zu stellen; sonst erneut anmelden.
- `konto`: die E-Mail-Adresse; nur am eigenen Rechner, sonst `""`.
- `vorgang`: die laufende oder zuletzt beendete Anmeldung, sonst `null`.
  `stand`: `wartet`, `fertig`, `fehler` (dann `meldung`). Die Oberflaeche fragt
  waehrend `wartet` alle paar Sekunden neu.
- `angebot`: Kennung des zugehoerigen Angebots, `""` solange es keines gibt.

## 3. ChatGPT

| Aufruf | Wirkung |
| --- | --- |
| `POST /api/ki/konto/chatgpt/anmelden` `{neu?: bool}` | -> `{url, laeuft_ab}`. Die Oberflaeche oeffnet `url` im Browser. `neu`: ein anderes Konto statt des gemerkten. |
| `GET /auth/callback` | Ruecksprung des Anbieters nach `http://127.0.0.1:<port>/auth/callback`; zeigt eine kurze Seite. |
| `POST /api/ki/konto/chatgpt/abmelden` | -> `{ok, bestaetigt}`; `bestaetigt: false`, wenn der Anbieter das Widerrufen nicht bestaetigt hat (die Tokens sind trotzdem geloescht; die Person kann die App in den ChatGPT-Einstellungen trennen). |

- Nur am eigenen Rechner: Der Ruecksprung geht an `127.0.0.1` des Browsers.
- Gemerkt wird ein ChatGPT-Konto; `neu` ersetzt es.
- Hat eine Person selbst ein Angebot mit der Kennung `chatgpt`, bleibt es, wie
  es ist; `anmelden` antwortet dann 409 `ANGEBOT_BELEGT`.
- Scheitert das Erneuern des Zugangs am Netz oder beim Anbieter, bleibt die
  Anmeldung, und `/ws/ki` meldet `NETZ` bzw. `ANBIETER_UEBERLASTET`.
- Nach der Anmeldung gibt es das Angebot `chatgpt` (`umsetzung: "chatgpt"`,
  Adresse fest). Seine Modelle kommen aus `POST /api/ki/modelle` wie bisher und
  werden beim Anmelden eingetragen. Ob es gewaehlt ist, entscheidet die Person.
- **Abo statt Preis:** Fuer dieses Angebot gibt es keine Preise, kein Budget und
  keine Grenze der Ausgabe. `bereit` und `verbrauch` tragen `abo: true`,
  `verbrauch.kosten` ist `null`; im Verbrauch zaehlen solche Runden nicht als
  "ohne Preis". Die Oberflaeche schreibt "laeuft ueber dein ChatGPT-Abo" und
  verlinkt https://chatgpt.com/settings/usage.
- Neue Fehlercodes in `/ws/ki`: `ABO_LIMIT` (Nutzungsgrenze erreicht, Link wie
  oben), `ABO_NICHT_VERFUEGBAR`, `KONTO_ABGEMELDET` (erneut anmelden).
- Nach der ersten Anmeldung zeigt die Oberflaeche einmal "Du nutzt dein
  ChatGPT-Abo" (Vorgabe von OpenAI); der Knopf heisst "Continue with ChatGPT".

## 4. OpenRouter

| Aufruf | Wirkung |
| --- | --- |
| `POST /api/ki/konto/openrouter/anmelden` `{ohne_ruecksprung?: bool}` | -> `{url, ohne_ruecksprung, laeuft_ab}` |
| `GET /auth/openrouter` | Ruecksprung mit `code` und `state`; zeigt eine kurze Seite. |
| `POST /api/ki/konto/openrouter/code` `{code}` | Weg ohne Ruecksprung (Docker, anderer Rechner): die Person fuegt den angezeigten Code ein. -> `{zustand}` |

Antwortet OpenRouter nicht (oder wird beim Einfuegen ein falscher Code mit 403
abgelehnt), bleibt `vorgang.stand` auf `wartet` mit `meldung`, und es laesst
sich noch einmal versuchen.

Beim Laden der Modelle und beim Speichern der Einstellungen uebernimmt das
Backend fuer dieses Angebot die Preise aus der Modell-Liste von OpenRouter (USD
je 1 Mio. Tokens, mit Stufen), soweit fuer ein Modell noch keine stehen.

Das Ergebnis ist ein API-Key der Person. Er wird wie ein eingetippter Key
gespeichert, am Angebot mit der Adresse `openrouter.ai` (gibt es keines, entsteht
`openrouter`, Adresse `https://openrouter.ai/api/v1`). Abmelden ist wie bisher
`DELETE /api/ki/key/<angebot>`; den Key selbst widerruft die Person bei
OpenRouter.

## 5. Fehler

Wie bisher `{"error": {"code", "message"}}`: 400 `INVALID_ARGUMENTS`, 409
`KEIN_VORGANG` (keine Anmeldung offen oder abgelaufen), 502 `ANBIETER` (der
Anbieter hat abgelehnt oder ist nicht erreichbar).

## 6. Alte Oberflaeche und aeltere Plugin-Versionen

Sie kennen die Anmeldung nicht und arbeiten wie bisher. Speichern sie die
Einstellungen, bleibt das Angebot `chatgpt` als solches erhalten, auch wenn sie
seine `umsetzung` nicht kennen.

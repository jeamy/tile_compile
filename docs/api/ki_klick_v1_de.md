# Vertrag: KI-Klickmodus (v1)

Ergaenzt `ki_mcp_contract_de.md` (Abschnitte 3, 6, 7 und 9.2). Alles hier ist
zusaetzlich: Wer die neuen Felder nicht kennt, arbeitet wie bisher.

## 1. Erkennen

`GET /api/app/constants` -> `api_features` enthaelt `"ki_klick"`. Fehlt der
Eintrag, gibt es die neuen Arten, Felder und Karten nicht (`POST /api/ki/bezug`
antwortet auf eine neue Art mit 400).

Ob die KI eingerichtet ist, sagt wie bisher die Nachricht `bereit` von `/ws/ki`
(`nutzbar`) bzw. `GET /api/ki/einstellungen`.

## 2. Ablauf

1. Klick auf eine Stelle: `POST /api/ki/bezug` mit der Form. Das braucht kein
   Modell und kostet nichts. Die Antwort (`aufgeloest`) kann das Fenster zeigen.
2. Erst eine Frage der Person (`frage` ueber `/ws/ki`) geht an das Modell, mit
   `bezug_id`, `gespraech_id` aus Schritt 1, `sprache` und `stil: "klick"`.

Budget, Preise, Modus, Sperren und wer fragen darf sind unveraendert.

## 3. `POST /api/ki/bezug`: neue Felder

| Feld | Pflicht | Inhalt |
| --- | --- | --- |
| `form` | ja | wie bisher `<art>:<ziel>`, neue Arten unten |
| `lauf` | nein | der gerade gezeigte Lauf; das Backend legt seinen Kurzstand als `lauf_kontext` bei (bei `config:`, `element:` und `scan:` sinnvoll) |
| `element` | nur bei `element:` | `{titel, hilfe, wert}`, Texte aus der Oberflaeche; `titel` <= 200, `hilfe` <= 2000, `wert` <= 500 Zeichen, laengeres wird gekuerzt |

Der Browser schickt nur Art und Kennungen (Ausnahme: `element`). Inhalte liest
das Backend.

## 4. Neue Arten

| Form | `aufgeloest.art` | Inhalt |
| --- | --- | --- |
| `kennwert:<lauf>:<schluessel>[:<vergleichslauf>]` | `kennwert` | `werte: [{name, wert, einheit, grenzwert, seite, grenze_aus, ueberschritten}]`, `quellen` (Artefakte), bei `candidate` auch `kandidaten`, mit Vergleichslauf `vergleich: {lauf, werte}` |
| `frames:<lauf>[:<kurve>[:<frame>]]` | `frames` | Zahl und Anteil verwendeter Frames, Gruende der Ausschluesse, je Kurve Median/Minimum/Maximum und hoechstens 60 Punkte, Ausreisser; mit `frame` (ab 1) dessen Werte |
| `scan:lights` | `scan_lights` | Farbmodus, Frames, Belichtung, Gain, Temperatur, Bildgroesse, Bayer, Kamera, Fehler und Warnungen des letzten Scans |
| `kalibrierung:` | `kalibrierung` | Einstellungen und Toleranzen aus der Config, Lights-Mediane aus dem Scan, je Art (bias, dark, flat) Quelle und Kopfwerte von bis zu 50 Dateien; bei `dark` `passend: {passend, geprueft, grund}` |
| `vergleich:<lauf_a>:<lauf_b>` | `vergleich` | je Lauf Status und Kennwerte, dazu die Unterschiede der Configs |
| `ausschnitt:lauf:<lauf>:<x,y,b,h>:<pfad>` | `ausschnitt` | Rechteck relativ 0..1 im Bild `<pfad>` des Laufs (FITS, PNG, JPEG) |
| `ausschnitt:live:<sitzung>:<x,y,b,h>` | `ausschnitt` | dasselbe vom Stand des Live-Editors, dazu die angewendeten Schritte |
| `vorschau:<bge\|hms>:<lauf>` | `vorschau` | Diagnose der Phase aus den Artefakten des Laufs und die zugehoerigen Config-Werte |
| `element:<schluessel>` | `element` | `titel`, `hilfe`, `angezeigt` aus `element`; als Daten der Oberflaeche gekennzeichnet |

`<schluessel>` bei `kennwert`: `lost`, `fwhm`, `pcc`, `candidate`, `blurred`,
`phases`, `starWidth`, `all`. `<kurve>`: `fwhm`, `background`, `stars`,
`correlation`, `weight`. `<schluessel>` bei `element` ist eine beliebige
Kennung der Oberflaeche (Buchstaben, Ziffern, `.`, `_`, `-`).

`grenze_aus`: `config` (aus der Config des Laufs), `standard` (Vorgabe des
Backends), `oberflaeche` (feste Regel der Oberflaeche). `seite`: `hoechstens`
oder `mindestens`. Fehlende Artefakte stehen in `fehlt`; der Bezug entsteht
trotzdem.

Beim Ausschnitt bekommt das Modell zwei Bilder: das ganze Bild verkleinert
(lange Kante 1024) mit dem markierten Rechteck und den Ausschnitt in besserer
Aufloesung (aus einer 2400er Wiedergabe, lange Kante hoechstens 1568). Beim
ganzen Bild (`0,0,1,1`) nur eines. Nur wenn das Angebot Bilder annimmt; sonst
steht `bild_nicht_gesendet` im Bezug. Die Bilder stehen nicht in `aufgeloest`.

Aendert sich nach dem Klick das Bild (Datei des Laufs) bzw. die Schrittliste der
Sitzung, ergibt die Frage `BEZUG_VERALTET`.

Bei `config:<pfad>` steht zusaetzlich `daten` (Scan: Frames, Belichtung, Gain,
Temperatur, Farbmodus) und mit `lauf` der `lauf_kontext` darin, damit die
Antwort einen fuer diese Daten sinnvollen Bereich nennen kann.

## 5. `frage` ueber `/ws/ki`

Neues Feld `stil`: `"klick"` oder leer. Mit `klick` antwortet das Modell knapp
(erst das Ergebnis, dann das Warum, ohne Fachsprache) in der Sprache aus
`sprache` und schlaegt Aenderungen nur als Karten vor. Der Stil gilt fuer das
ganze Gespraech, in dem er zuerst kam.

## 6. Vorschlaege als Karten (nur Modus `schreiben`)

Im Modus `lesen` nennt die Antwort die Vorschlaege nur als Text.

### 6.1 Parameter

Karte von `tc_config_vorschlag` wie bisher, dazu
`aenderungen: [{pfad, alt, neu, grund}]` (`alt`/`neu` als JSON-Werte, `alt`
ist `null`, wenn die Config den Wert nicht setzt). Die Oberflaeche uebernimmt
die Werte in ihren Entwurf und verwirft die Karte, oder bestaetigt sie wie
bisher (speichert die Config).

### 6.2 Editor-Schritte

Neue Operation `tc_live_editor` `vorschlagen` (nur eingebaute KI), 1 bis 8
Schritte. Die Karte:

```json
{ "typ": "karte", "werkzeug": "tc_live_editor", "ziel": { "art": "editor", "name": "..." },
  "argumente": { "operation": "vorschlagen", "sitzung": "...", "schritte": [ {"type": "...", "params": {}} ] },
  "schritte": [ {"type": "...", "params": {}} ], "diff": "...", ... }
```

- `GET /api/ki/karten/<id>/vorschau?edge=960` -> `{image_base64, image_mime}`:
  das Bild mit den Schritten, ohne etwas zu aendern. 409 `PREVIEW_STATE_CHANGED`,
  wenn die Sitzung inzwischen andere Schritte hat.
- "Anwenden" ist `POST /api/ki/karten/<id>/anwenden` wie bei jeder Karte; die
  Schritte kommen als gewoehnliche, ruecknehmbare Schritte in die Sitzung.

Mit `stil: "klick"` setzt die KI im Editor nichts unmittelbar.

## 7. Ereignisse

Keine neuen Nachrichtentypen: `gespraech`, `text`, `werkzeug_aufruf`,
`werkzeug_ergebnis`, `karte`, `verbrauch`, `fertig`, `fehler` wie bisher.

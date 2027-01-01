# Web v4: die Oberfläche des Pi-Roam-Plugins als eigenständige Webseite

Stand 01.01.2027. Umgesetzt bis auf Restpunkte, siehe [Befunde](web_v4_befunde_2027-01-01_de.md). Grundlage: Plugin `pi-roam-tile-compile` 0.6.2 und später, `web_frontend_v3`, Backend-Stand `2f91a644`.

## 1. Ergebnis in Kürze

- **Ziel:** v4 zeigt denselben Tisch und dieselben Einzelschritte wie das Plugin, läuft aber ohne Pi Roam, direkt vom C++-Backend ausgeliefert.
- **Weg:** nicht neu schreiben, sondern die Oberfläche des Plugins in einen gemeinsamen Kern und zwei dünne Hüllen teilen: eine für Pi Roam, eine für das Web.
- **Mobil:** Jeder Einzelschritt ist auf dem Telefon vollständig bedienbar. Der Tisch selbst wird per Finger bedienbar: schieben, zoomen, antippen, umordnen.
- **Parallelbetrieb:** v3 bleibt unter `/ui/`, v4 kommt unter `/v4/`. Abgelöst wird v3 erst auf ausdrückliche Entscheidung.
- **Telefon und Tablet:** Die Seite ist im eigenen WLAN und VPN ohne Anmeldung da (Abschnitt 6).

## 2. Ausgangslage

| | v3 | Plugin | v4 |
|---|---|---|---|
| Technik | JavaScript ohne Bauschritt, rund 12 800 Zeilen | TypeScript und React, rund 40 000 Zeilen | TypeScript und React, Kern aus dem Plugin |
| Aufbau | Seiten mit Unterreitern | Tisch mit 10 Kacheln und Großansichten | wie Plugin |
| Spricht mit dem Backend | Browser direkt | nur der Plugin-Server | Browser direkt |
| Zustand | nur Browser | Speicher von Pi | Backend (gemeinsam) und Browser (Ansicht) |
| Rechte | keine | Rollen von Pi | keine; weniges nur am eigenen Rechner |

**Was sich übernehmen lässt** (gezählt am Quelltext, ohne Tests):

- 102 Dateien mit rund 18 000 Zeilen haben keinerlei Bezug zu Pi: Auswertung, Config und Parameter, Prüfungen, Backend-Aufrufe, viele Ansichten.
- 104 Dateien mit rund 22 000 Zeilen benutzen Pi-Bausteine. Davon braucht ein großer Teil nur Knöpfe, Dialoge und Texte; Knöpfe, Schriften und Symbole stammen aus frei lizenzierten Paketen (MIT, ISC, Apache-2.0, OFL) und laufen auch außerhalb von Pi. Drei kleine Teile aus Pi Roam selbst (Bestätigungsblatt, Aktionshilfe, Fehlerzeile) nennen keine Lizenz und werden für v4 neu geschrieben.
- Wirklich neu zu lösen sind die Stellen, an denen heute der Plugin-Server arbeitet: gespeicherte Werte des Tisches, laufende Beobachtung, „genau einmal senden“, Rechte.

**Lizenz:** Das Plugin steht unter MIT, tile_compile unter GPL-3. Code vom Plugin nach tile_compile zu übernehmen ist erlaubt, umgekehrt nicht. Gemeinsamer Code entsteht deshalb im MIT-Repo.

## 3. Aufbau

```
gemeinsamer Kern (MIT)             Hülle Pi Roam           Hülle Web v4
--------------------------         ----------------        ------------------------
Ansichten: Tisch, Kacheln,         Rollen von Pi           eigener Rechner ja/nein
  Großansichten, Dialoge           Speicher von Pi         Speicher: Backend + Browser
Regeln: Config, Prüfungen,         Server sendet           Browser sendet
  Startplan, Löschplan             ans Backend             ans Backend
Backend-Aufrufe
```

Die Hülle erfüllt eine kleine, feste Schnittstelle:

| Aufgabe | Pi Roam | Web v4 |
|---|---|---|
| Werte lesen, schreiben, beobachten | gespeicherte Werte des Tisches | gemeinsame Werte im Backend, mit Version |
| Aktionen ausführen | Methoden des Plugin-Servers | Funktionen im Browser |
| Genau einmal senden | Sperre im Pi | Sperre und Auftragsnummer **im Backend** |
| Wer darf was | Rollen | angemeldet oder nur lesend |
| Knöpfe, Dialoge, Meldungen | Pi | dieselben Pakete, eigener Rahmen |

**Probe vom 01.01.2027:** Die Server-Objekte des Plugins laufen mit Chord (MIT) im Browser. Der ganze Tisch lief ohne Pi Roam gegen das Testbackend, 199 von 206 Dateien unverändert, mit einer Wegwerf-Hülle von rund 320 Zeilen. Daraus folgt:

- Die Server-Objekte werden nicht umgeschrieben. Je Tab läuft ein eigener Host.
- Speicher im Browser ersetzt den gemeinsamen Stand nicht: Aus zwei Fenstern gingen zwei Fortsetzungen hinaus. „Genau einmal“ und gemeinsame Werte gehören deshalb ins Backend, bevor v4 schreibt.
- Chord beschreibt den Betrieb im Browser nicht als Hauptweg. Die Version wird festgehalten.
- Größe des Pakets in der Probe: rund 670 kB komprimiert, dazu Schriften und Stile; ohne SQLite im Browser.
- Nicht geprüft: Firefox, Safari, ein echtes Telefon.

**Ausliefern:** v4 braucht einen Bauschritt (esbuild). Das fertige Ergebnis liegt als `web_frontend_v4/` in tile_compile, sodass zum Benutzen und für Docker weiterhin kein Node nötig ist. Das Backend bekommt einen zweiten Ordner für `/v4/`; der bisherige bleibt, weil Bericht und KI-Werkzeuge daraus Texte lesen.

## 4. Bedienung

### 4.1 Menü

Am Rechner dieselbe Leiste wie im Plugin: Tisch, Lights, Kalibrierung, Parameter, Run-Monitor, Protokoll, Statistik, Läufe, Live-Editor, Werkzeuge, KI.

Elf Einträge passen nicht auf ein Telefon. Dort gibt es unten eine feste Leiste mit fünf Gruppen, jede öffnet ihre Schritte:

| Gruppe | Schritte |
|---|---|
| Tisch | Übersicht |
| Vorbereiten | Lights, Kalibrierung, Parameter |
| Lauf | Run-Monitor, Protokoll, Läufe |
| Ergebnis | Statistik, Live-Editor, Werkzeuge |
| KI | Gespräch, Kosten |

Jeder Schritt hat eine eigene Adresse. Zurück im Browser führt immer zum vorigen Schritt, auch aus Dialogen.

### 4.2 Der Tisch nach Gerät

| Gerät | Darstellung |
|---|---|
| Rechner | wie im Plugin: frei anordnen, Leitungen, Mausrad |
| Tablet quer | derselbe Tisch mit Fingerbedienung; antippen öffnet den Schritt in einer Seitenleiste daneben |
| Tablet hoch | Tisch oben, geöffneter Schritt als halbhohes Blatt unten |
| Telefon | zwei Ansichten zum Umschalten: **Ablauf** (Vorgabe) und **Tisch** |

- **Ablauf:** die Kacheln untereinander in der Reihenfolge der Arbeit, eingeklappt auf Titel, Zustand und die nächste sinnvolle Aktion. Eine farbige Linie links zeigt Frames, Config, Lauf und Bild wie die Leitungen am Tisch.
- **Tisch am Telefon:** dieselbe Anordnung als Karte. Weit herausgezoomt zeigen die Kacheln nur Name, Zustandspunkt und eine Kennzahl, näher heran ihren Inhalt. So bleibt alles lesbar.

### 4.3 Fingerbedienung des Tisches

| Geste | Wirkung |
|---|---|
| ein Finger auf freier Fläche | Tisch verschieben |
| zwei Finger | zoomen und verschieben |
| Kachel antippen | Schritt öffnen |
| Kachelkopf lange drücken, dann ziehen | umordnen |
| Leitung antippen | zeigt, was fließt |
| doppelt antippen auf freier Fläche | alles zeigen |

- Jede Geste hat einen sichtbaren Knopf als Ersatz. Treffflächen mindestens 44 × 44 Punkte.
- Ein Finger in einer Liste rollt die Liste, nie den Tisch.
- Die Anordnung wird je Geräteklasse gespeichert: Umordnen am Telefon verschiebt nichts am Rechner.
- Diese Gesten fehlen dem Plugin heute ebenfalls. Sie entstehen im Kern, das Plugin bekommt sie mit.

### 4.4 Einzelschritte am Telefon

| Schritt | Besonderheit |
|---|---|
| Lights | Ordnerwahl bildschirmfüllend mit Brotkrumen, zuletzt benutzten Ordnern; Filter als Karten |
| Kalibrierung | je Typ eine Karte: Schalter, Quelle, Passung |
| Parameter | Suche zuerst, dann Gruppen; Änderungen als feste Leiste unten („5 Änderungen, prüfen“) |
| Run-Monitor | Phase und Fortschritt groß, Phasenliste darunter; Stoppen mit Rückfrage |
| Protokoll | Fehler und Warnungen zuerst, Rohtext mit waagrechtem Rollen |
| Statistik | Kennzahlen als Karten, Kurven bildschirmbreit, Wert unter dem Finger |
| Läufe | wischen ist nur Abkürzung, Löschen nur mit Namenseingabe |
| Live-Editor, Vorschau | Bild oben fest, Regler unten; zwei Finger zoomen; Trennlinie ziehen |
| Werkzeuge | je Werkzeug ein Ablauf in Schritten mit Zusammenfassung vor dem Start |
| KI | Chat mit fester Eingabezeile, Kosten sichtbar, Karten öffnen den normalen Bogen |

### 4.5 Unterwegs

- Ein Telefon legt Seiten schlafen. Beim Zurückkehren liest v4 den Stand neu und sagt, von wann er ist.
- Ohne Verbindung bleibt das zuletzt Gesehene lesbar, Knöpfe mit Wirkung sind gesperrt.
- Vorschaubilder in passender Größe statt in voller Auflösung.
- Als Symbol auf dem Startbildschirm ablegbar. Meldungen bei Laufende erst später, sie brauchen eine gesicherte Verbindung.

## 5. Änderungen am Backend

1. `/v4/` ausliefern, `/ui/` unverändert lassen.
2. Gemeinsame Werte mit Version in einer eigenen Datei (`GET /api/app/state/v4`, `PUT /api/app/state/v4/<name>` mit `base_version`). Wer veraltet schreibt, bekommt 409 samt aktuellem Wert. Nicht in `ui-state`: Diese Route ersetzt immer den ganzen Inhalt.
3. Auftragsnummer (`order_id`) bei allem, was etwas bewirkt. Sie wird vor der Ausführung auf Platte vermerkt; dieselbe Nummer liefert das erste Ergebnis, nach einem Absturz „ungeklärt“, nie eine stille Wiederholung. Prüfen und Belegen eines Laufordners geschieht unter einer Sperre, damit auch zwei Geräte mit zwei Nummern nur einmal starten.
4. Offene Aufträge abfragen und freigeben (`/api/orders`), damit jedes Gerät sieht, was unterwegs ist. Erkennbar über `api_features` in `/api/app/constants`.
5. Zugang, siehe Abschnitt 6.
6. Vorschaubilder mit wählbarer Breite überall dort, wo es sie noch nicht gibt.
7. Text alter Config-Versionen liefern. Damit lassen sie sich in v4 und im Plugin zurückholen.

## 6. Zugang und Sicherheit

Entschieden von Lux: Die Seite ist auf dem Rechner, im eigenen WLAN und im VPN einfach da. Keine Anmeldung, kein Koppeln, kein Schalter.

- `start_backend.sh` lauscht auf allen Schnittstellen und nennt beim Start je Adresse eine Zeile zum Öffnen. `--host 127.0.0.1` beschränkt auf diesen Rechner. Docker veröffentlicht weiter nur auf `127.0.0.1`, solange nichts anderes eingestellt ist.
- **Folge, bewusst in Kauf genommen:** Wer im selben Netz ist, kann Läufe starten und löschen und die freigegebenen Ordner sehen. Im WLAN ist http nicht verschlüsselt, im VPN schon.
- Nur am eigenen Rechner (auch wenn er dort über seine WLAN- oder VPN-Adresse geöffnet ist): Schlüssel, Anbieter und Budget der KI, MCP, Ordnerfreigabe, Programmpfade, Installationen. Alles andere geht vom Telefon, auch Löschen (mit Eingabe des Namens) und Fragen an die KI. `own_machine` in `/api/app/constants` sagt der Oberfläche, welche Knöpfe sie sperrt.
- Abgewiesen werden Anfragen fremder Webseiten und von öffentlichen Adressen. Keine Portfreigabe am Router.

## 7. Phasen

Jede Phase endet mit etwas Benutzbarem und einer Prüfung durch einen Agenten, der nicht daran gebaut hat.

**Phase 0: Entwurf und Proben**
- Klickbarer Entwurf für Rechner, Tablet und Telefon, zuerst Tisch, Lights, Parameter und Run-Monitor.
- Probe, ob die Server-Objekte des Plugins im Browser laufen (Abschnitt 3).
- Vollständige Funktionsliste v3 gegen Plugin. Was v3 kann und das Plugin nicht, wird dort entschieden.
- *Abnahme:* Der Entwurf ist am echten Telefon bedient worden.

**Phase 1: Kern herauslösen**
- Plugin in Kern und Pi-Hülle teilen, ohne sichtbare Änderung.
- *Abnahme:* alle Plugin-Tests grün, bestehende Tische öffnen unverändert.

**Phase 2: v4 nur lesend, am eigenen Rechner**
- Gerüst, Menü, Tisch, Läufe, Run-Monitor, Protokoll, Statistik, Vergleich.
- Backend-Punkte 1 und 2.
- *Abnahme:* ein laufender Lauf ist in v3, Plugin und v4 gleichzeitig mit denselben Werten zu sehen; v4 sendet dabei nur lesende Anfragen.

**Phase 3: Fingerbedienung und Telefon**
- Gesten des Tisches, Ablaufansicht, Leiste unten, Blätter; zugleich fürs Plugin.
- *Abnahme:* alle Ansichten bei 360, 390, 768 und 1280 Punkten Breite, hoch und quer, ohne seitliches Rollen; Bedienung mit echten Zeigereignissen geprüft, am Tisch und in der Großansicht.

**Phase 4: Zugang aus dem Netz**
- Abschnitt 6 vollständig.
- *Abnahme:* `http://<Adresse>:8080` öffnet am Telefon ohne Einstellung; fremde Webseiten und öffentliche Adressen werden abgewiesen; was dem eigenen Rechner vorbehalten ist, geht vom Telefon nicht.

**Phase 5: Bedienen**
- Lights und Scan, Kalibrierung, Parameter und Speichern, dann Starten, Fortsetzen, Stoppen, Queue, zuletzt Löschen.
- Backend-Punkte 3 und 4.
- *Abnahme:* Verbindung bricht mitten im Senden ab, zwei Geräte drücken gleichzeitig, Seite wird neu geladen: je höchstens eine Ausführung und eine richtige Anzeige. Danach ein echter kleiner Lauf.

**Phase 6: Bearbeiten und KI**
- Vorschauen, Live-Editor, Werkzeuge, Raw Stack, KI-Chat samt Karten.
- Backend-Punkte 6 und 7.

**Phase 7: Abschluss**
- Funktionsliste aus Phase 0 abgehakt, Handbuch, Docker- und Release-Pakete.
- Entscheidung, ob v4 die Startseite wird und v3 als „alte Oberfläche“ bleibt.

**Abhängigkeiten:** 1 vor allem anderen, 2 vor 3 und 5, 4 vor jeder Nutzung am echten Telefon mit Schreibrechten. 3 und 4 sind voneinander unabhängig.

## 8. Risiken

| Risiko | Gegenmaßnahme |
|---|---|
| Aufteilen beschädigt das fertige Plugin | Phase 1 ohne neue Funktionen, alle Tests, Migration mit echten alten Tischen |
| Zwei Oberflächen laufen auseinander | ein Kern, Hüllen ohne Fachlogik; ein Test prüft, dass der Kern keine Pi-Teile einbindet |
| Schutz des Plugin-Servers fehlt im Browser | Schutz gehört ins Backend (Punkte 2 bis 4), vor Phase 5 |
| v3, Plugin und v4 ändern dieselbe Config | vorhandene Prüfung auf geänderte Config überall benutzen |
| Tisch ruckelt am Telefon | herausgezoomt nur Kurzfassung zeichnen, Bilder klein, Messung auf echtem Gerät |
| Bauschritt verärgert Mitbenutzer | fertiges Ergebnis im Repo; ein Test meldet, wenn es nicht zum Quelltext passt |

## 9. Entscheidungen

Entschieden am 01.01.2027:

| Frage | Entscheidung |
|---|---|
| Gemeinsamer Kern oder eigener Code für v4? | gemeinsamer Kern |
| Zugriff vom Telefon | im eigenen WLAN und im VPN einfach da: ohne Anmeldung, ohne Koppeln, ohne Schalter; nicht direkt über das Internet |
| Telefon startet mit Ablauf oder Tisch? | Ablauf, umschaltbar |
| Womit anfangen? | klickbarer Entwurf (Phase 0) |

Zum Funktionsumfang, ebenfalls entschieden:

| Frage | Entscheidung | Bedingung für den Bau |
|---|---|---|
| Mehrere Ordner nacheinander ohne Filter (etwa mehrere OSC-Nächte) | ja | je Ordner ein eigener Lauf, eigene Kalibrierung möglich |
| Freier Config-Text beim Fortsetzen | bleibt | vor dem Senden geprüft und als Unterschied zum Lauf gezeigt; Programmpfade nur mit Bestätigung des Besitzers. KI-Karten mit eigener Config lassen sich damit über denselben Weg ansehen und freigeben |
| KI im Live-Editor | führt Schritte selbst aus | nur auf eine gesendete Frage hin; jeder Schritt ist als KI-Schritt erkennbar und einzeln rücknehmbar; kein Export, kein Löschen, kein Überschreiben fremder Schritte |
| Dateien eines Laufs | Dateiliste überall, am eigenen Rechner zusätzlich „Ordner öffnen“ | „Ordner öffnen“ nur, wenn Browser und Backend auf demselben Rechner sind |
| Stelle für MCP freigeben | bleibt | wie in v3, zeitlich begrenzt und sichtbar |

Diese Punkte gehören in den gemeinsamen Kern und kommen damit auch ins Plugin.

Noch offen, mit Empfehlung:

| Frage | Empfehlung |
|---|---|
| Wo liegt der Quelltext von v4? | im Plugin-Repo neben dem Kern (MIT); das fertige Ergebnis in tile_compile |
| Was passiert mit v3? | bleibt, bis v4 alles kann; keine neuen Funktionen mehr in v3 |

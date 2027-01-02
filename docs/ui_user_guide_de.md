# Benutzerhandbuch

tile_compile wird im Browser bedient, am Rechner, Tablet und Telefon. Dieses Handbuch führt einmal durch die ganze Arbeit: vom Ordner mit Aufnahmen bis zum fertigen, bearbeiteten Bild.

English: [User Guide](ui_user_guide_en.md). Die [alte Oberfläche](gui3_user_guide_de.md) liegt unter `/v3/`.

Beschriftungen stehen hier **fett** und so, wie sie in der Oberfläche vorkommen.

## 1. Starten und öffnen

### Am Rechner

| Installation | Starten | Erreichbar |
|---|---|---|
| Fertiges Paket | `start_gui.sh` (Linux), `start_gui.command` (macOS), `start_gui.bat` (Windows) | nur am eigenen Rechner |
| Quelltext | `./start_backend.sh` | im eigenen Netz |
| Docker | `./start_gui_docker.sh` | nur am eigenen Rechner |

Dann im Browser `http://127.0.0.1:8080/ui/` öffnen. Das fertige Paket öffnet die Seite selbst. Wie tile_compile installiert wird, steht unter [Installation](getting_started/installation_de.md).

### Auf Telefon und Tablet

1. Das Backend muss im Netz erreichbar sein. Beim Quelltext ist es das von Anfang an. Beim fertigen Paket so starten:

    ```bash
    ./start_gui.sh --host 0.0.0.0
    ```

    Unter macOS `./start_gui.command --host 0.0.0.0`, unter Windows `start_gui.bat --host 0.0.0.0`.

2. Beim Start nennt das Backend unter „Open:“ alle Adressen, unter denen es erreichbar ist, zum Beispiel `http://192.168.1.20:8080/ui/`.
3. Telefon oder Tablet ins selbe WLAN bringen und diese Adresse im Browser öffnen.

Gut zu wissen:

- **Unterwegs:** über ein VPN ins eigene Netz. Dann gilt die VPN-Adresse aus derselben Liste.
- **Keine Anmeldung:** Wer im Netz die Adresse kennt, kann Läufe starten und löschen. Das Backend deshalb nur in einem Netz öffnen, dem du vertraust, und den Port nie am Router ins Internet weiterleiten. Anfragen von öffentlichen Adressen lehnt das Backend ab.
- **Nur für den eigenen Rechner** startet es der Quelltext mit `./start_backend.sh --host 127.0.0.1`.
- **Docker:** `./start_gui_docker.sh --bind 0.0.0.0` öffnet den Port im Netz. Die KI ist dann abgeschaltet.
- Lädt die Seite nicht, sperrt oft die Firewall des Rechners den Port 8080.

### Symbol auf dem Startbildschirm

- **iPhone, iPad (Safari):** Teilen, dann „Zum Home-Bildschirm“.
- **Android (Chrome):** Menü, dann „Zum Startbildschirm hinzufügen“. Ohne HTTPS entsteht eine einfache Verknüpfung.

Ohne laufendes Backend zeigt die Seite nichts an; sie speichert keine Daten für unterwegs.

### Darstellung und Sprache

Das Zahnrad oben rechts (**Darstellung und Sprache**) stellt **Hell** oder **Dunkel** und **Deutsch** oder **English** ein. Die Wahl gilt nur auf diesem Gerät. **Wie das Gerät** folgt den Einstellungen des Geräts.

![Der Tisch in dunkler Darstellung](assets/ui/table_dark_de.webp)

## 2. Überblick

### Hilfe: das Fragezeichen

Das **?** oben schaltet die Hilfe ein. Was du dann anklickst oder antippst, wird nur erklärt und löst nichts aus: Knöpfe, Felder, Messwerte, Phasen. Am Telefon erscheint die Erklärung unten. **Hilfe beenden** oder Esc schaltet sie wieder aus. Auch in einer Rückfrage steht ein **?**.

![Hilfe: Die Dark-Skalierung wird erklärt](assets/ui/help_de.webp)

### Die zehn Schritte

| Schritt | Wofür |
|---|---|
| **Lights** | Ordner wählen, scannen, Filter und mehrere Ordner |
| **Kalibrierung** | Bias, Dark und Flat |
| **Parameter** | Config ansehen, ändern, prüfen, speichern |
| **Run-Monitor** | Lauf starten, verfolgen, stoppen, fortsetzen, löschen |
| **Protokoll** | Fehler, Warnungen und Verlauf eines Laufs |
| **Läufe** | Alle Läufe, Auswahl zum Ansehen und Vergleichen |
| **Statistik** | Auswertung, Prüfpunkte, Vergleich, Dateien |
| **Live-Editor** | Ergebnisbild bearbeiten und exportieren |
| **Werkzeuge** | Astrometrie, PCC, Raw Stack |
| **KI** | Fragen zu Config, Läufen und Bildern |

Alle Geräte arbeiten am selben Stand: Was du am Rechner auswählst oder änderst, ist auch am Telefon zu sehen.

### Am Rechner: der Tisch

Der **Tisch** zeigt alle Schritte als Kacheln, verbunden durch Leitungen.

Beim ersten Öffnen ist er aufgeräumt und ins Fenster eingepasst.

- **Verschieben:** Hintergrund ziehen oder Mausrad. Mit Strg (Mac: Cmd) und Mausrad zoomen.
- **Kachel verschieben:** am Kopf ziehen. **Aufräumen** ordnet alle wieder.
- **Groß öffnen:** Knopf in der Ecke, Doppelklick auf den Kopf oder die Leiste oben. **Zurück zum Tisch** schließt die Großansicht.
- **Alles zeigen** passt den Tisch ins Fenster ein.
- **Leitungen** zeigen, was zwischen zwei Kacheln fließt. Ein Klick darauf nennt das Letzte. Eine gestrichelte Leitung hat nichts Neues. Leitungen starten und speichern nie etwas.

In der Kachel steht das Wichtigste. Alle Einstellungen stehen in der Großansicht.

![Der Tisch mit allen Schritten als Kacheln](assets/ui/table_de.webp)

### Am Telefon

Unten stehen fünf Gruppen: **Übersicht**, **Vorbereiten**, **Lauf**, **Ergebnis** und **KI**.

- **Übersicht** zeigt den **Ablauf**: alle Schritte untereinander, jeder mit einem farbigen Punkt für seinen Stand. Ganz oben steht, was als Nächstes sinnvoll ist, mit einem Knopf. Er führt nur dorthin und startet nichts.
- Oben lässt sich von **Ablauf** auf **Tisch** umschalten.
- In einem Schritt stehen alle zehn Schritte in einer Zeile, die sich seitlich schieben lässt.
- Der wichtigste Knopf eines Schritts bleibt am unteren Rand.

| Geste | Wirkung |
|---|---|
| ein Finger auf dem Tisch | verschieben |
| zwei Finger auf Tisch oder Bild | zoomen |
| Kachel antippen | Schritt öffnen |
| zweimal neben die Kacheln tippen | alles zeigen |
| Ergebnisbild antippen | Bild über die ganze Seite |

| | | |
|---|---|---|
| ![Übersicht mit dem Ablauf](assets/ui/phone_flow_de.webp) | ![Run-Monitor](assets/ui/phone_monitor_de.webp) | ![Statistik](assets/ui/phone_result_de.webp) |
| Übersicht mit dem Ablauf | Run-Monitor | Statistik |
| ![Vorschau mit Ausschlussfläche](assets/ui/phone_draw_de.webp) | ![Live-Editor](assets/ui/phone_editor_de.webp) | ![Dunkle Darstellung](assets/ui/phone_dark_de.webp) |
| Vorschau mit Ausschlussfläche | Live-Editor | Dunkle Darstellung |

### Auf dem Tablet

Der Tisch bleibt sichtbar. Der geöffnete Schritt steht daneben oder, hochkant, als Blatt am unteren Rand, das sich mit dem Finger hochziehen und schließen lässt.

## 3. Ein ganzer Durchgang

### Schritt 1: Lights wählen und scannen

1. **Lights** öffnen und bei **Eingabeordner** auf **Wählen** drücken. Zum Ordner gehen, dann **Diesen Ordner nehmen**.
2. Auf Wunsch ausfüllen:
    - **Objekt**: freier Name, zum Beispiel M42.
    - **Farbmodus**: **Farbkamera (OSC)** oder **Filteraufnahmen (MONO)**.
    - **Mindestanzahl Frames**: Darunter meldet der Scan einen Fehler.
    - **Ausgabeordner** (Großansicht): leer heißt, der Ordner des Backends. Läufe in einem anderen Ordner erscheinen nicht in der Liste **Läufe**.
    - **Laufname** (Großansicht): Datum und Uhrzeit hängt das Backend an.
3. **Scannen** drücken. Der Scan liest nur die Kopfdaten und ändert keine Datei.

Das Ergebnis nennt Anzahl, Belichtungszeit, Gain, Sensortemperatur, Bildgröße, Bayer-Muster und Kamera. **Dateien zeigen** listet die Aufnahmen; was aus der Reihe fällt, ist markiert, und **Nur markierte** zeigt nur diese.

Steht dort **Scan-Ergebnis eines anderen als des gewählten Ordners**, den Ordner neu scannen.

![Lights mit Scan-Ergebnis und der Liste der Dateien](assets/ui/lights_de.webp)

### Schritt 2: Kalibrierung

Für **Dark**, **Bias** und **Flat** je einen Schalter und eine Quelle:

- **Einzelne Frames, je Ordner**: Ordner mit Kalibrieraufnahmen.
- **Master-Datei**: ein fertiger Master.

Nach einem Scan vergleicht die Seite das Dark mit den Lights, nach Belichtungszeit, Gain und Sensortemperatur. Jeder Wert steht als **innerhalb der Toleranz** oder **außerhalb der Toleranz** da. Was weder Kopfdaten noch Dateiname nennen, steht als **ohne Angabe** da und wird nicht geraten.

Weicht die Temperatur ab oder ist sie unbekannt, schlägt die Seite die **Dark-Skalierung** vor. Sie gilt erst nach **Übernehmen**.

![Kalibrierung: Das Dark passt zu den Lights](assets/ui/calibration_de.webp)

### Schritt 3: Parameter und Situationen

Für den ersten Lauf reichen die Vorgaben. Wer etwas ändern will, hat drei Wege:

- **Situation**: antippen, was zutrifft: **Alt/Az**, **Rotation**, **Helle Sterne**, **Wenige Frames**, **Gradient**, **Gedithert**, **Schwaches Signal**, **Weitwinkel**. Widersprechen sich zwei, stehen beide Werte zur Wahl.
- **Presets** (Großansicht): **Preset wählen**, dann **Als Änderungen laden**.
- **Einzelne Parameter**: über die Suche oder die Gruppen **Hauptparameter**, **Abweichend vom Standard** und **Offene Änderungen**. Zu jedem Parameter gibt es eine Erklärung, den erlaubten Bereich und vorgeschlagene Werte.

Alles sammelt sich zuerst als **Offene Änderungen** in einem Entwurf. Jede lässt sich mit **Zurücknehmen** einzeln aufheben.

![Parameter mit zwei offenen Änderungen aus der Situation Gradient](assets/ui/parameters_de.webp)

**Prüfen und speichern** lässt das Backend den Entwurf prüfen und zeigt jeden Wert vorher und nachher. Erst **Speichern** schreibt die gemeinsame Config für alle künftigen Läufe. Für einen einzelnen Lauf ist das Speichern nicht nötig: Er lässt sich auch mit offenen Änderungen starten.

Eine Übersicht aller Parameter: [Konfigurationsreferenz](configuration_reference.md).

### Schritt 4: Neuen Lauf starten

1. Im **Run-Monitor** auf **Neuer Lauf** drücken. Es öffnet sich eine Prüfung; gestartet wird noch nichts.
2. Ansehen, was dort steht: Ordner und Anzahl der Dateien, Kalibrierung, Ausgabe, abweichende Werte zum letzten Lauf über denselben Ordner, Hinweise und Hindernisse.
3. Bei offenen Änderungen wählen: **Mit … offenen Änderungen** oder **Gespeicherte Config ohne die offenen Änderungen**.
4. Bei **Prüfung: Start möglich** auf **Starten …** und dann auf **Jetzt starten** drücken.

Rechnet schon etwas, fragt die Seite, ob der Lauf daneben starten soll. Beide teilen sich Prozessor, Speicher und Platte.

Unter **Ausgabe** steht bei **Freier Platz**, wie viel der Lauf mindestens braucht und wie viel frei ist. Reicht es nicht, lässt sich der Lauf nicht starten, denn er würde gleich am Anfang enden. Dann Platz schaffen oder einen anderen Ausgabeordner wählen. Mehrere Läufe nacheinander behalten alle ihre Dateien; die Seite warnt, wenn es für alle zusammen knapp wird.

![Neuer Lauf: Ordner, Config und Prüfung vor dem Start](assets/ui/start_de.webp)

### Schritt 5: Run-Monitor und Protokoll

Der **Run-Monitor** zeigt jede Phase mit Fortschritt und Dauer, dazu den Gesamtstand. Du kannst die Seite schließen, das Gerät wechseln oder das Telefon weglegen: Der Lauf rechnet im Backend weiter.

![Run-Monitor während eines Laufs](assets/ui/monitor_de.webp)

- **Lauf stoppen** beendet ihn nach einer Rückfrage. Die Ergebnisse der laufenden Phase gehen verloren.
- **Protokoll** zeigt **Fehler**, **Warnungen** und den **Verlauf**. Gleiche Meldungen sind zusammengefasst, **Rohdaten** zeigt den Eintrag im Original.
- **Recheneinheit** sagt, ob der Prozessor oder die Grafikkarte die aufwendigste Phase gerechnet hat; bis diese Phase fertig ist, steht dort, was geplant ist. Hat die Grafikkarte zu wenig freien Speicher, rechnet tile_compile dort zuerst in kleineren Stücken und geht erst auf den Prozessor, wenn auch das nicht passt. Beides steht als Warnung im **Protokoll**. Es hilft, vor einem Lauf Programme zu schließen, die die Grafikkarte benutzen.
- **Alle Zeilen** öffnet das ganze Protokoll, **Protokoll sichern** speichert es als Datei, etwa für einen Fehlerbericht.

Endet ein Lauf ohne Ergebnis, steht oben, wie und warum, mit Phase, Zeitpunkt und Quelle dieser Angabe. Ein Knopf dort rechnet ab der Phase weiter, in der der Lauf war, siehe [Abschnitt 4](#ein-gestoppter-oder-abgebrochener-lauf). Ist er erst nach dem fertigen Stack gescheitert, steht auch das da, mit dem, was fehlt und wie es weitergeht.

### Schritt 6: Ergebnis und Statistik

**Statistik** öffnen, in der Kachel mit **Auswertung öffnen**. Sie hat drei Teile.

**Zusammenfassung:** Ergebnisbild, **Kennzahlen** neben einem Vergleichslauf, die **Prüfpunkte** und die **Kandidaten**. Ein Prüfpunkt steht auf **auffällig**, wenn ein Wert seinen Grenzwert verletzt. Das ist ein Hinweis zum Nachsehen, kein Urteil über das Bild, und er nennt keine Ursache.

![Statistik: Kennzahlen, Ergebnisbild und Prüfpunkte](assets/ui/statistics_de.webp)

| Prüfpunkt | Steht auf „auffällig“, wenn |
|---|---|
| **Aussortierte Frames** | mehr als 10 % der Aufnahmen fehlen |
| **Ausrichtung der Frames** | die Sterne im Median um mehr als ein Pixel danebenliegen und deshalb mehr als die Hälfte der verwendeten Aufnahmen weniger zählt |
| **PCC** | weniger Sterne im Fit sind oder der Restfehler der Farben höher ist, als die Vorgaben des Backends erlauben |
| **Kandidatenauswahl** | die Wahl nicht der Schwelle in der Config folgt, oder **Uniform** gewählt wurde |
| **Verwendete Frames mit hoher FWHM** | unscharfe Aufnahmen mehr als 1 % des Gewichts haben |
| **Phasen mit Fehler oder Abbruch** | es eine solche Phase gibt |
| **FWHM-Messung** | der Median an der Messgrenze liegt (erscheint nur dann) |

**Frame-Metriken:** FWHM, Hintergrund, erkannte Sterne, Korrelation und Gewicht jeder Aufnahme als Kurven. Maus, Finger oder Pfeiltasten wählen eine Aufnahme. Nicht verwendete sind markiert, mit Grund.

![Frame-Metriken mit markierten, nicht verwendeten Aufnahmen](assets/ui/frames_de.webp)

**Pipeline-Phasen:** Dauer und Ergebnis jeder Phase.

Weiter unten in der Zusammenfassung:

- **Dateien des Laufs**: **Dateien zeigen**, dann **Öffnen** oder **Sichern**, bis 512 MB.
- **HTML-Bericht erstellen** und **HTML-Bericht öffnen**: der Bericht des Backends. Oben stehen Bild, ein Satz und die Eckdaten, dann was auffiel und was zu tun ist. Technische Zahlen sind unter *Für Fachleute* eingeklappt.

Fehlende Messwerte stehen als **nicht gemessen** oder **nicht vorhanden** da, nie als 0.

## 4. Ab einer Phase fortsetzen

Ein fertiger oder gestoppter Lauf lässt sich mit anderen Werten ab einer späteren Phase neu rechnen. Das spart die langen Phasen davor.

> **Achtung:** Beim Fortsetzen werden Ergebnisdateien im Ordner des Laufs ersetzt und nicht gesichert. Wer das alte Ergebnis behalten will, kopiert vorher den Ordner.

1. Im **Run-Monitor** auf die Phase drücken, oder in den **Parametern** bei offenen Änderungen auf **Lauf damit fortsetzen …**.
2. Unter **Offene Änderungen** ankreuzen, was gelten soll. Bei jeder steht, ab welcher Phase sie wirkt. Was unter **Braucht einen neuen Lauf** steht, hat beim Fortsetzen keine Wirkung.
3. Unter **Einstieg** die Phase wählen. Die Seite zeigt, was neu rechnet und welche Dateien ersetzt werden.
4. Bei **Prüfung: Fortsetzen möglich** auf **Ab … fortsetzen …** und dann auf **Jetzt fortsetzen** drücken.

### Ein gestoppter oder abgebrochener Lauf

Er kann ab der Phase weiterrechnen, in der er endete. Der Knopf steht oben im **Run-Monitor** und am Telefon in der **Übersicht**. Mit denselben Werten wird das Bild dasselbe wie ohne Unterbrechung. Ist vom Lauf nichts mehr da, worauf er aufbauen kann, startet **Noch einmal von vorn, gleiche Aufnahmen und Config** einen neuen in einem eigenen Ordner.

### Mögliche Einstiege

Möglich ist das ab `NORMALIZATION`, `REGISTRATION`, `NORMALIZED_CACHE`, `SAMPLING_GEOMETRY`, `SOURCE_QUALITY_MAPS`, `GLOBAL_QUALITY`, `FORWARD_DRIZZLE`, `ASTROMETRY`, `BGE`, `PCC` und `HYPERMETRIC_STRETCH`, jeweils wenn noch da ist, was die Phase braucht. Geht ein Einstieg nicht, steht dabei, was fehlt. `REGISTRATION` und `NORMALIZED_CACHE` brauchen einen Lauf, der mit v0.8.0 oder neuer gerechnet wurde.

![Fortsetzen ab BGE: was neu rechnet und was erhalten bleibt](assets/ui/resume_de.webp)

Wer die Config lieber als Text bearbeitet: **Config des Laufs selbst schreiben**. Dort lässt sich auch **von einer Version des Laufs ausgehen**. **Diesen Text prüfen** zeigt, was er ändert.

### Vorschau für Hintergrundabzug und Stretch

Beim Einstieg `BGE` und `HYPERMETRIC_STRETCH`, und bei den zugehörigen Parametern, steht ein Knopf **Vorschau**. Damit lassen sich Werte ausprobieren, ohne den Lauf zu ändern.

1. **Vorschau berechnen** drücken. Danach rechnet jede weitere Änderung von selbst, außer es läuft gerade ein Lauf.
2. Zwischen **Vorher**, **Nachher**, **Geteilt** und, beim Hintergrund, **Hintergrundmodell** wechseln. Bei **Geteilt** die Trennlinie ziehen.
3. Das **Histogramm** zeigt Rot, Grün und Blau mit dem Anteil an Schwarz und Weiß.
4. **In den Entwurf übernehmen**, dann **Weiter zum Fortsetzen ab …**.

Die Vorschau rechnet mit höchstens 1600 Pixeln Kantenlänge. Was deshalb vom Lauf abweichen kann, steht unter **Abweichungen vom Lauf**. Für den Hintergrund gibt es sie nur mit dem Verfahren AutoBGE (`bge.method` auf `autobge` oder `auto`).

### Auf der Vorschau zeichnen

Bei der Vorschau zum Hintergrund lässt sich auf dem Bild zeichnen:

- **Ausschlussfläche**: Jeder Druck setzt eine Ecke, ein Druck auf die erste schließt die Fläche. Darin wird kein Hintergrund gemessen. Das ist nützlich bei großen Nebeln.
- **Messpunkt**: Jeder Druck setzt einen eigenen Messpunkt, zusätzlich zu den automatischen.
- **Bewegen**: verschiebt das Bild, ohne zu zeichnen.

Ecken und Punkte lassen sich ziehen und löschen, **Rückgängig** nimmt den letzten Schritt zurück.

![Vorschau mit einer Ausschlussfläche um den Nebel und drei Messpunkten](assets/ui/draw_de.webp)

## 5. Live-Editor

Der **Live-Editor** bearbeitet das Ergebnisbild des gezeigten Laufs. Die Ergebnisdateien des Laufs bleiben unverändert; jeder Schritt steht in einer Kopie daneben (`outputs/live_edit.fits`).

1. **Ergebnis von … bearbeiten** drücken.
2. Unter **Befehle** einen wählen, zum Beispiel **Helligkeit**, **Kurven**, **Entrauschen** oder **Zuschneiden**.
3. Regler einstellen. Die **Vorschau** zeigt die Wirkung. **Werte aus dem Bild** schlägt bei Schwarzpunkt und Tonwerten passende Werte vor.
4. Erst **Anwenden** macht daraus einen Schritt.

![Live-Editor mit dem Befehl Kontrast in der Vorschau](assets/ui/editor_de.webp)

- **Vorher / Nachher** teilt das Bild mit einer Linie, die sich ziehen lässt. Bild gedrückt halten zeigt es unbearbeitet.
- **Rückgängig** und **Wiederholen** gehen schrittweise. **Alle Schritte zurücknehmen …** nimmt nach einer Rückfrage alle zurück; sie bleiben gemerkt.
- **Presets** speichern eine Schrittfolge für andere Bilder.
- **Bearbeitung schließen (Schritte bleiben)** gibt den Arbeitsspeicher frei. Die Schritte bleiben gemerkt, **Weiter bearbeiten** holt sie zurück.

![Vorher / Nachher mit Trennlinie](assets/ui/editor_split_de.webp)

Alle Befehle im Einzelnen: [Live Image Editor](guides/live_image_editor_de.md) (mit der Bedienung der alten Oberfläche; die Operationen sind dieselben).

### Exportieren

Unter **Export** auf **PNG** (8 Bit je Kanal) oder **FITS** (Gleitkommawerte) drücken. Die Seite nennt zuerst den Dateinamen, geschrieben wird mit **Datei schreiben**. Die Datei liegt im Ordner `outputs` des Laufs; aufs Telefon kommt sie über **Statistik**, **Dateien des Laufs**, **Sichern**.

### Zwei Geräte

Bearbeitet wird immer an einem Gerät, das andere sieht zu. Dort steht **Wird gerade woanders bearbeitet**, und jede Änderung erscheint von selbst. **Hier weiterbearbeiten** übernimmt das Bild. Kein Schritt geht dabei verloren.

### Wenn der Lauf neu gerechnet wurde

Nach einem Fortsetzen gibt es ein neues Ergebnis. Der Editor meldet das und bietet an:

- **Meine … Schritte auf das neue Bild übernehmen**
- **Mit dem neuen Bild ohne Schritte beginnen**
- **Beim bisherigen Bild bleiben**

Aufbewahrte frühere Bilder zeigt der Editor mit Anzahl und Größe; sie lassen sich dort einzeln löschen.

## 6. Läufe vergleichen und löschen

**Ansehen:** In **Läufe** auf einen Lauf drücken. Alle Schritte zeigen dann diesen. **Immer den neuesten zeigen** hebt die Wahl auf.

**Vergleichen:** Zwei Läufe ankreuzen, dann **Auswahl vergleichen**. Zu sehen sind Kennzahlen, Stand, die **Unterschiede in der Config** und mit **Bilder vergleichen** beide Ergebnisbilder mit Trennlinie. Die Bilder werden nicht aufeinander ausgerichtet.

![Zwei Läufe im Vergleich, mit den Unterschieden in der Config](assets/ui/compare_de.webp)

**Löschen:** Im **Run-Monitor** (Großansicht) auf **Lauf löschen …** drücken. Die Seite zeigt Ordner, Größe und Dateien, die kein Lauf selbst anlegt. Zur Bestätigung den Laufnamen eintippen, dann **Endgültig löschen**. Es gibt keine Sicherung. Liegen Lights oder Kalibrierdateien im Ordner des Laufs, wird nicht gelöscht.

Ein Lauf mit der Markierung **KI** oder **MCP** wurde von der KI oder einem MCP-Client angestoßen oder verändert, immer nach einer Bestätigung.

## 7. Mehrere Ordner und Filter

Mehrere Läufe lassen sich als **Warteschlange** nacheinander rechnen. Einzutragen ist das in der Großansicht der **Lights**.

### Aufnahmen mit Filtern (MONO)

1. **Farbmodus** auf MONO stellen.
2. Je Filter **Filter hinzufügen** und Name, Ordner oder Muster angeben. Ein leerer Ordner meint den Eingabeordner. Ein Muster wie `Ha_*.fits` wählt darin die passenden Dateien.
3. Sind Flats eingeschaltet, braucht jeder Filter eigene: **Eigener Ordner**, **Master-Datei** oder ein **Muster der Flats**.

Es entsteht ein Lauf und ein Bild je Filter. Zu einem Farbbild fügt tile_compile sie nicht zusammen.

![Lights im Farbmodus MONO mit je einer Zeile pro Filter](assets/ui/filters_de.webp)

### Mehrere Ordner (OSC)

**Mehrere Ordner, je ein Lauf** ankreuzen und mit **Ordner hinzufügen** eintragen, zum Beispiel mehrere Nächte oder Objekte. Mit Flats braucht auch hier jeder Ordner eigene.

### Warteschlange starten und stoppen

- Der Haken **Rechnen** schaltet eine Zeile ab, ohne sie zu löschen.
- Beim Start wählen: **Alle … als Warteschlange nacheinander** oder **Nur …, als eigener Lauf**.
- Der Run-Monitor zeigt den Stand jedes Laufs. Er springt selbst zum nächsten, solange niemand einen anderen Lauf ansieht.
- Schlägt ein Lauf fehl, endet die Warteschlange dort.
- **Warteschlange stoppen** beendet den laufenden und alle wartenden Läufe.

## 8. Alte Config-Versionen und Vorlagen

In der Großansicht der **Parameter**, unter **Presets**:

- **Ältere Versionen**: **Versionen anzeigen**, dann **Als Änderungen laden**. Das holt einen früheren Stand in den Entwurf zurück. Gespeichert wird erst mit **Speichern**.
- **Alles auf Vorgaben** setzt alle Werte zurück, ebenfalls als Änderungen.
- **Als Vorlage speichern** legt den Entwurf unter eigenem Namen ab. Er steht danach bei den Presets.
- **Config des gezeigten Laufs als Änderungen laden** übernimmt die Werte eines gelungenen Laufs.

Hat inzwischen jemand anderes die Config gespeichert, wird nichts überschrieben: Die Seite zeigt beide Werte und lässt dich je Wert wählen.

## 9. Werkzeuge

Die Werkzeuge arbeiten mit einzelnen Bildern, unabhängig von einem Lauf. Vor jedem Auftrag zeigt eine Seite, welche Dateien geschrieben oder ersetzt werden.

### Astrometrie

Bestimmt, wo am Himmel das Bild liegt.

1. Beim ersten Mal am Rechner: **ASTAP installieren** und einen Sternkatalog **Laden**. **ASTAP suchen** findet eine vorhandene Installation. Liegt sie woanders, auf **Anderen Ort wählen** drücken und das Programm und den Ordner der Sternkataloge angeben.
2. Bild wählen, **Bild lösen**. Das Ergebnis nennt Bildmitte, Maßstab, Drehung und Bildfeld.
3. Auf Wunsch das gelöste Bild speichern.

### PCC

Passt die Farben an Katalogsterne an. Das Bild muss vorher gelöst sein. **Siril-Katalog** prüfen und **Fehlende Teile laden** (am Rechner), oder mit **Anderen Ort wählen** seinen Ordner angeben. Dann **Farben kalibrieren**.

### Raw Stack

Ein einfacher, eigenständiger Stack ohne die Rekonstruktion von tile_compile, nützlich für einen schnellen Vergleich. Ordner wählen, **Lights scannen**, bei Bedarf Parameter ändern, **Raw Stack starten**. Das Ergebnis liegt in einem neuen Ordner. Mehr dazu: [Raw Stack](raw_stack_gui_de.md).

## 10. KI

Die KI beantwortet Fragen zu Parametern, Läufen, Protokoll und Bildern. Sie ist freiwillig; ohne sie fehlt nichts.

### Einrichten

Nur am Rechner selbst, unter **KI**, **Einstellungen**:

Zuerst die **Rechte der KI** wählen: **Aus**, **Lesen** oder **Vorschlagen**. Dann unter **Wie soll die KI angemeldet werden?** einen Weg:

| Weg | Was das ist |
|---|---|
| **Mit deinem ChatGPT-Abo** | für ChatGPT Go, Plus und Pro. Fragen zählen zu dem, was das Abo enthält; hier gibt es dafür weder Schlüssel noch Preis noch Budget. Auf **Continue with ChatGPT** drücken. |
| **Mit OpenRouter** | ein Konto für Modelle vieler Anbieter, bezahlt je Frage aus Guthaben, das du dort auflädst. Auf **Weiter mit OpenRouter** drücken, oder auf **Mit Code anmelden**, wenn die Seite nicht von selbst zurückkommt, etwa bei Docker. Die Preise werden eingetragen. |
| **API-Key eingeben** | ein Schlüssel eines Anbieters oder ein eigenes Modell auf diesem Rechner. Anbieter hinzufügen, **Speichern**, dann den **Schlüssel setzen** und Modell und **Preise** eintragen. |
| **Claude-Abo, über Claude Code oder Claude Desktop** | du fragst in jenem Programm, siehe [Mit deinem Abo nutzen](#mit-deinem-abo-nutzen). |

Zum Anmelden öffnet sich die Seite des Anbieters in einem neuen Tab. Dein Passwort gibst du nur dort ein, tile_compile sieht es nicht. Danach übernimmt **Dieses Modell verwenden** das vorgeschlagene Modell. Die Anmeldung gilt für alle Geräte, bis du auf **Abmelden** drückst.

![Einstellungen der KI mit den vier Wegen zum Anmelden](assets/ui/signin_de.webp)

Bei OpenRouter oder einem Schlüssel das **Budget je Monat in USD** festlegen. Ohne Preise kann das Backend es nicht einhalten.

Ohne Schlüssel oder Modell antwortet tile_compile aus eigenen Daten, soweit es kann. Das kostet nichts.

### Fragen

- **KI-Chat** öffnet das Gespräch neben dem Schritt, in dem du gerade bist. Am Telefon füllt es die Seite.
- **Etwas anklicken und fragen:** Das Zeichen mit den Sternen oben einschalten, dann anklicken, worum es geht, oder auf einem Bild einen Rahmen ziehen. Daneben öffnet sich ein Fenster mit fertigen Fragen und einem Feld für eigene. Der Klick allein sendet nichts, eine Frage kostet wie jede andere. **Im KI-Chat weiterführen** öffnet sie im Gespräch.
- **KI dazu fragen** steht neben Parametern, Prüfpunkten, Aufnahmen, Phasen, Protokolleinträgen, Vergleichen und Dateien. Es nimmt diese Stelle als Bezug in die Frage und sendet noch nichts.
- **Fertige Fragen** schreiben eine passende Frage ins Feld.
- Im Chat sendet nur **Senden**. Im Fenster am angeklickten Element sendet schon ein Druck auf eine fertige Frage.

### Kosten

Der verbrauchte Betrag des Monats steht immer da, jede Antwort nennt ihre Kosten. Beim ChatGPT-Abo steht dort stattdessen ein Link zur Nutzungsseite von ChatGPT. Deckt das Budget die nächste Anfrage nicht, wird nichts gesendet. **Abbrechen** beendet eine Antwort; was bis dahin gefragt wurde, kostet trotzdem.

### Vorschläge

Mit dem Recht **Vorschlagen** legt die KI Karten an. Ohne dich geschieht nichts davon:

- **Werte der Config** übernimmst du einzeln in den Entwurf.
- **Lauf starten, fortsetzen, stoppen** öffnet die normale Prüfung, vorausgefüllt.
- **Bild exportieren** öffnet den Export des Live-Editors.

Ausnahme ist der Live-Editor: Wenn du es verlangst, wendet die KI dort selbst Schritte an. Jeder ist mit **KI** markiert und einzeln rücknehmbar. Sie exportiert und löscht nichts.

### Mit deinem Abo nutzen

Ein ChatGPT-Abo lässt sich direkt hier nutzen, siehe [Einrichten](#einrichten). Mit Claude Pro oder Max, oder mit Codex, fragst du stattdessen in jenem Programm, ohne Schlüssel, und es sieht in tile_compile nach. Einen Anmeldeknopf für Claude gibt es nicht, weil [Anthropic anderen Programmen nicht erlaubt](https://code.claude.com/docs/en/legal-and-compliance), die Anmeldung mit einem Claude-Konto anzubieten.

Nötig sind ein laufendes tile_compile, das andere Programm **auf demselben Rechner** und die **Rechte der KI** auf **Lesen** oder **Vorschlagen**. Die Schritte stehen mit Kopierknopf und der richtigen Adresse unter **KI**, **Einstellungen**, **Mit deinem Abo nutzen**. Mit dem üblichen Port 8080:

**Claude Code**, in einem Terminal, danach `claude` starten. `/mcp` zeigt dort, ob die Verbindung steht.

```bash
claude mcp add --scope user --transport http tile-compile http://127.0.0.1:8080/mcp
```

**Claude Desktop:** in den Einstellungen unter Developer auf „Edit Config“ und in `claude_desktop_config.json` eintragen, mit dem eigenen Ordner statt `/PFAD/ZU`. Dann Claude Desktop ganz beenden und neu starten.

```json
{
  "mcpServers": {
    "tile-compile": {
      "command": "/PFAD/ZU/web_backend_cpp/build/tile_compile_mcp",
      "args": ["--port", "8080"]
    }
  }
}
```

Unter Windows heißt das Programm `tile_compile_mcp.exe`, und jeder `\` im Pfad wird doppelt geschrieben. Im Docker-Image fehlt es.

**Codex und ChatGPT für den Desktop:** beide teilen sich den Eintrag. Ohne Terminal geht es in der ChatGPT-App unter Einstellungen, „MCP servers“, „Add server“, „Streamable HTTP“.

```bash
codex mcp add tile-compile --url http://127.0.0.1:8080/mcp
```

Danach kann das Programm Läufe erklären und Werte vorschlagen. Mit dem Recht **Vorschlagen** kann es auch Werte ändern und Läufe starten; bestätigt wird das dort, nicht in tile_compile. Erlaube solche Schritte deshalb einzeln. Für den Live-Editor gibst du das geöffnete Bild im KI-Chat mit **Für MCP-Client freigeben** frei.

Claude Max, Ultra und Team enthalten außerdem ein [monatliches Guthaben für die API](https://support.claude.com/en/articles/17154008-monthly-api-credits-for-max-ultra-and-team-plans). Damit lässt sich ein normaler API-Key anlegen und wie oben eintragen; gefragt wird dann gleich hier. Claude Pro enthält es nicht.

Für Docker mit Token: [Docker](reference/docker.md#ki-and-mcp-in-the-container). Mehr zu Anbietern, Rechten und MCP: [KI & MCP](guides/pi_ai_de.md).

## 11. Was nur am Rechner selbst geht

Einiges entscheidet, was der Rechner ausführt, freigibt oder bezahlt. Das geht nur im Browser auf dem Rechner, auf dem das Backend läuft:

- Ordner freigeben und den Ordner eines Laufs im Dateimanager öffnen
- ASTAP installieren, Sternkataloge und Siril-Katalog laden
- Programmpfade wie `astrometry.astap_bin` ändern
- Anmelden bei ChatGPT oder OpenRouter, Anbieter, Schlüssel, Modellwahl, Preise, Budget und Rechte der KI
- eigene KI-Clients über MCP verbinden

An anderen Geräten steht dort: **Nur an dem Rechner, auf dem das Backend läuft: Öffne diese Seite dort.** Alles andere, auch Starten, Stoppen und Löschen, geht von jedem Gerät im Netz.

## 12. Häufige Fragen

### „Dieser Lauf wurde … neu gerechnet“

Der Lauf hat ein neueres Ergebnis als das Bild, das du im Live-Editor bearbeitet hast, meist nach einem Fortsetzen. Deine Schritte sind gemerkt. Wähle eine der drei Möglichkeiten aus [Abschnitt 5](#wenn-der-lauf-neu-gerechnet-wurde).

### „1 Auftrag mit unbekanntem Ausgang“

Das Backend endete, während es einen Auftrag ausführte, zum Beispiel einen Start. Ob er gewirkt hat, ist nicht bekannt, und er wird nicht von selbst wiederholt. In **Läufe** nachsehen, ob der Lauf da ist, dann den Eintrag mit **Freigeben** schließen. Freigeben sendet nichts noch einmal.

Blieb nur die Antwort auf einen Start oder ein Fortsetzen aus, sucht die Seite selbst danach. Findet sie nichts, zeigt **Stand ansehen**, was das Backend gerade tut, und **Erneutes Senden erlauben** macht den Weg frei. Vorher sicherstellen, dass wirklich nichts rechnet.

### „Wird gerade woanders bearbeitet“

Ein anderes Gerät oder Fenster bearbeitet dieses Bild. Zusehen, oder mit **Hier weiterbearbeiten** übernehmen.

### „Das Backend darf diesen Ordner nicht lesen“

Das Backend liest nur freigegebene Ordner. Am Rechner selbst im Ordnerdialog auf **Ordner freigeben …** drücken, **Ziel prüfen**, dann **Dauerhaft freigeben**. Zurücknehmen lässt sich das nur von Hand: die Zeile aus der Datei `.allowed_roots` im Projektordner entfernen und das Backend neu starten.

### „Backend nicht erreichbar“

Das Backend läuft nicht, oder das Gerät ist nicht im selben Netz. Die Seite zeigt den letzten bekannten Stand und versucht es von selbst wieder; **Jetzt versuchen** geht sofort. Ein laufender Lauf ist davon nicht betroffen, solange der Rechner an ist.

### Das Telefon findet die Adresse nicht

Das fertige Paket ist ohne `--host 0.0.0.0` nur am eigenen Rechner erreichbar. Sonst prüfen: gleiches WLAN (kein Gastnetz), Port 8080 in der Firewall frei, Adresse mit `http://` und `:8080/ui/`.

### Mein Lauf fehlt in der Liste

Die Liste zeigt nur Läufe aus dem Ausgabeordner des Backends, nicht aus einem eigenen **Ausgabeordner**.

### „Config seit Beginn dieses Entwurfs von anderer Seite gespeichert“

Jemand hat die Config inzwischen an anderer Stelle gespeichert, zum Beispiel auf einem anderen Gerät. Je Wert **Eigener Wert** oder **Fremder Wert** wählen, dann **Auf neuer Fassung fortsetzen**.

### „Nur ansehen“

Das laufende Backend ist älter, als die Seite braucht. tile_compile aktualisieren und das Backend neu starten.

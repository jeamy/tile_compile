# Analyse- und Umsetzungsplan für die Entrauschung astronomischer Stacks

**Stand** 13.12.2026 · Quellstand `0d72fa32` · Vorschlag für die Versuchsreihe A1–A10

## Ziel und erste Entscheidung

Kann tile_compile das Rauschen im linearen Stack stärker senken, ohne schwache Filamente, Sternflügel oder Farbübergänge abzuschwächen? Der erste Schritt ist ein reproduzierbarer Vergleich der bestehenden Pipeline. Er soll einen Fehler aufdecken können, bei dem der Hintergrund ruhiger und die Sternbreite unverändert bleibt, während ein schwacher Nebelausläufer verschwindet.

**Empfohlene Reihenfolge.** Zuerst Messverfahren und Referenzdaten absichern. Dann die vorhandene Wavelet-Entrauschung mit örtlich angepassten Schwellen prüfen. Erst danach L1N und L2P einzeln gegen die stärkste bestehende Variante vergleichen. Wenn die Messungen keinen belastbaren Gewinn zeigen, bleiben die bestehenden Verfahren und Standardwerte erhalten. Die zusätzlichen Regressionstests sind auch dann ein nutzbares Ergebnis.

**Umfang.** Untersucht werden die lineare RGB-Ausgabe der bestehenden CFA-Forward-Drizzle- und Multiband-Pipeline, ihre Entrauschung und die Auswirkungen der nachfolgenden Bearbeitung. Die Rekonstruktionsmethode, das Stapeln der Einzelaufnahmen und die Auswahl der Rekonstruktionsausgabe bleiben zunächst unverändert. Filmkorn, künstliches Ersatzrauschen und ein neuer RAW-Entwickler liegen außerhalb dieses Plans. Der Plan löst keine Bildverarbeitung aus.

## 1. Ausgangslage und Anschluss an bestehende Arbeit

Der [Plan zur automatischen Entrauschung](pipeline_auto_denoise_plan_2026-11-22_de.md) beschreibt den bisherigen Schutz heller Sterne. Für die tatsächliche Reihenfolge sind der aktuelle Runner und die effektive Konfiguration maßgeblich. Die [Optimierungsanalyse](pipeline_optimierungsanalyse_2026-12-08_de.md) und die Beschreibungen von [Forward Drizzle](process_flow/phase_4_forward_drizzle.md), [Multiband](process_flow/phase_5_multiband.md) und [Nachbearbeitung](process_flow/phase_6_postprocessing.md) ergänzen den Einstieg.

| Bestehender Ort | Feststellung am Quellstand | Konsequenz für die Umsetzung |
|---|---|---|
| [Downstream-Runner](../tile_compile_cpp/apps/runner_downstream.cpp) | Luma läuft bei Aktivierung auf dem linearen Stack. Chroma kann dort oder nach PCC laufen. Für bestimmte Pfade hält der Runner den Zustand vor der Entrauschung über Differenzdaten verfügbar. | Dieselbe Stufe vergleichen. Vorher-Zustand, gültige Fläche und Wiederaufnahme erhalten. |
| [Luma](../tile_compile_cpp/src/reconstruction/luma_denoise.cpp) | Die Wavelet-Stufe bestimmt je Ebene eine robuste Streuung über ungeschützte gültige Pixel. Die Rückführung addiert dieselbe Helligkeitsänderung in allen Kanälen. | Zuerst nur die Schwelle variieren. Die additive Rückführung schützt Kanaldifferenzen. Farbverhältnisse separat kontrollieren. |
| [Chroma](../tile_compile_cpp/src/reconstruction/chroma_denoise.cpp) und [gemeinsame Funktionen](../tile_compile_cpp/src/reconstruction/denoise_common.cpp) | Schutzmasken und Rauschstatistik sind vorhanden. Die Automatik kann den Chromaüberschuss vor dem Luma-Eingriff messen. | Masken und Schätzer wiederverwenden. Vorher- und Nachhermessung sauber trennen. |
| [Drizzle-Daten](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2.cpp) und [Produktionspfad](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_production.cpp) | Gewichtssumme und effektive Beitragszahl werden berechnet. Ob eine passende Karte bis zur gewählten Ausgabe und zum Resume verfügbar ist, muss A1 klären. | Kein ungeprüftes Übertragen einer Raw-Karte auf die Multiband-Ausgabe. |
| [Hintergrundextraktion](../tile_compile_cpp/src/image/background_extraction.cpp) und [HMS](../tile_compile_cpp/src/image/hypermetric_stretch.cpp) | Hintergrundmodell und Sockelwert beeinflussen die Sichtbarkeit sehr schwacher Signale. | Linear messen, anschließend den Einfluss von BGE, PCC und Stretch einzeln zuordnen. |

**Übertrag aus XYONA.** Bei den dortigen Einzelbildversuchen gewann ein Blockfilter auf dunklen Flächen und verlor gleichzeitig an isolierten Lichtkanten. Die praktische Konsequenz für die Astronomie ist eine getrennte Bewertung von Himmel, Nebel, Sternkern und Sternflügeln. Die T9-Rangfolge, die Schwelle in Einheiten des Filmkorns und die dortigen Filterparameter gelten nur für jene Versuche. Drizzle, Registrierung und Multiband verändern die Rauschkorrelation. Als Hintergrund dient der Bericht `quellen/jeamy/denoise-proto/docs/REPORT_XYONA_IMAGE_HALT_J_T1_T9_2026-12-13.md` im externen Datenbestand. Für Builds und Tests besteht keine Abhängigkeit davon.

## 2. Messvertrag vor dem ersten Vergleich

### Vergleichsarme

| Arm | Festlegung | Zweck |
|---|---|---|
| R0 | Gewählter linearer Stack vor optionaler Entrauschung | Ursprung des Signals und aller Masken |
| R1 | Bisherige Pipeline mit unveränderter effektiver Konfiguration | Vergleich mit dem tatsächlichen Nutzerergebnis |
| R2 | Bestehende Wavelet-Stufe mit dokumentierter aktiver Einstellung, übrige variable Stufen fixiert | Faire aktive Referenz auch bei ausgeschaltetem Luma in R1 |
| R3 | R2 mit lokal kalibrierter Schwelle | Isoliert den Nutzen der Rauschkarte |
| R4 und R5 | L1N beziehungsweise L2P auf demselben linearen Eingang | Isoliert den Nutzen des Schätzers |
| R6 | Bedingte Auswahl nur nach erfolgreichem A9 | Zusatznutzen gegenüber dem besten festen Verfahren |

Raw, Uniform und Multiband sind vorgelagerte Rekonstruktionskandidaten. Für jeden Lauf die tatsächlich gewählte Ausgabe und den Grund der Auswahl festhalten. Innerhalb eines Vergleichs denselben Stack, Zuschnitt, gültigen Bereich, Farbraum und dieselben Messpositionen verwenden. Die automatische Chromastufe im isolierten Luma-Vergleich fixieren oder deaktivieren und anschließend separat im normalen Zusammenspiel testen.

### Was als Verbesserung zählt

- **Himmel.** Robuste Streuung pro Kanal und Skala, Mittelwert mit Vorzeichen, räumliche Korrelation, Zeilen- und Spaltenleistung sowie lokale Extremwerte. Zentrum und Rand nach Überdeckung getrennt ausweisen.
- **Sterne.** Positionen einmal am Eingang bestimmen. Aperturfluss, Schwerpunkt, FWHM, Peak, Elliptizität, Flügelprofil und Ausreißer derselben Sterne vergleichen. Fehlende Treffer ausweisen. Sättigung separat markieren.
- **Nebel.** Fluss über festgelegte Flächen, Kontrast quer zum Filament, Breite, schwächste nachweisbare Struktur und falsche Strukturen auf leeren Kontrollflächen messen. Die Messmaske stammt aus der bekannten Szene oder einer unabhängigen Referenz.
- **Farbe und Übergänge.** Luminanz, Kanaldifferenzen, Farbsaum an Sternen, reine Farbkanten, Nahtsprünge und Halos prüfen. Quotienten nahe null vermeiden. Ungültige Randpixel dürfen keine Statistik beeinflussen.
- **Vergleichbarkeit.** Jede Variante mit identischen Eingaben und Zufallsziehungen paaren. Streuung über Seeds und Übertragbarkeit auf unabhängige Aufnahmeserien getrennt berichten. Mehrere Ausschnitte desselben Objekts bleiben in derselben Gruppe. Bei zu wenigen unabhängigen Serien bleibt die Übertragbarkeit offen.

**Entscheidungsregel.** In A1 an Wiederholungen und bekannten Positiv- und Negativkontrollen die Messunsicherheit bestimmen. Vor A5 die zulässigen Abweichungen für Sternfluss, Profil, Nebelfluss, Farbe und Muster sowie den kleinsten relevanten Rauschgewinn schriftlich festlegen. Diese Werte nach Sichtung der Prüfserien nicht nachjustieren. Eine Alternative kommt nur weiter, wenn der gepaarte Vorteil die vorab festgelegte Mindestwirkung übersteigt und alle Schutzgrößen innerhalb ihrer Grenzen bleiben. Bei ausreichender Stichprobe die jeweilige ungünstige Grenze des gepaarten 95-%-Intervalls verwenden. Grenzfälle als offen kennzeichnen.

Der vorhandene optionale Schärfeschutz bleibt wirksam, wenn er eingeschaltet ist. Laut [Konfiguration](../tile_compile_cpp/include/tile_compile/config/configuration.hpp) gelten standardmäßig 1 % maximale FWHM-Zunahme, mindestens 15 gemessene Sterne und höchstens zwei Rücknahmen. Ein bestandener Sterntest allein lässt die Detailfrage offen. Bei zu wenigen Sternen zusätzlich die vorhandene Verwerfungslogik prüfen.

## 3. Analyse und Referenzaufbau

### A1 – Istzustand und Datenfluss

1. Für vorhandene, freigegebene Vergleichsdaten ausschließlich lesend die effektive Konfiguration, Phasenereignisse, Auswahlentscheidungen, Messwerte und vorhandenen Ausgaben erfassen. Fehlende Daten explizit markieren.
2. Den Weg vom akzeptierten Framebeitrag über die Gewichtung bis zur gewählten RGB-Ausgabe und zum Downstream-Eingang verfolgen. Für jede Karte Kanal, Einheiten, Geometrie, Maske, Skalierung, Persistenz und Verfügbarkeit nach Resume festhalten.
3. Den tatsächlichen Ablauf von Luma, Chroma, BGE, photometrischer Farbkalibrierung (PCC) und Hypermetric Stretch (HMS) beschreiben. Aktive Parameter und übersprungene Stufen getrennt ausweisen.
4. Eine Referenzmatrix aus starkem und schwachem Signal, sternarmen und sternreichen Feldern, variabler Überdeckung und unterschiedlichen Dither-Mustern bilden. Abstimmungs- und Prüfserien auf Ebene der ganzen Aufnahmefolge trennen.

**Ergebnis und Freigabe.** Datenfluss und Vergleichsarme sind reproduzierbar beschrieben. Für jede benötigte Information ist geklärt, ob sie vorliegt oder nur im Testaufbau erhoben werden kann. Ohne sichere Zuordnung der Gewichtskarte bleibt A3 rein diagnostisch.

### A2 – Unabhängige Teilstacks

Zwei disjunkte Framegruppen aus derselben Serie bilden. Innerhalb vergleichbarer Blöcke nach Aufnahmezeit, Belichtung, Seeing, Hintergrund, Qualität und Dither-Position ausgewogen verteilen. Eine bloße Gerade-Ungerade-Trennung kann mit periodischem Dithering zusammenfallen. Gruppenzuordnung und Ausschlüsse reproduzierbar festhalten.

Beide Gruppen separat rekonstruieren, auf dieselbe Geometrie und lineare photometrische Skala bringen und nur auf gemeinsamer gültiger Fläche vergleichen. Abweichende Punktspreizfunktionen (PSF) protokollieren. Für die Hintergrundmessung bei Bedarf eine getrennte PSF-angeglichene Kopie verwenden. Sternschärfe an den unveränderten Ausgaben beurteilen.

**Auswertung.** Bei unabhängigen, gleich verrauschten Hälften mit gleicher Gewichtung schätzt die halbe Differenz die Rauschstreuung des einfachen Mittelstacks. Bei ungleichen Gewichten, unterschiedlichen Ablehnungen oder nichtlinearer Fusion diese Gleichsetzung zuerst anhand synthetischer Daten validieren. Gemeinsame Kalibrierungsfehler können sich in der Differenz aufheben. Gegenproben mit getrennten Kalibrierungen oder gezielt eingebrachten Mustern vorsehen.

**Ergebnis und Freigabe.** Die Differenzkarte muss bekannte Teststörungen nachweisen und bei reiner Signaländerung eine ungeeignete Paarung erkennbar machen. Ein Teilstack bleibt eine verrauschte Referenz. Den Vollstack mit enthaltenen Testframes niemals als unabhängige Wahrheit verwenden.

### A3 – Örtliche Rauschkarte kalibrieren

- Zunächst drei Vorhersagen gegen dieselben Messflächen stellen. Die bisherige globale Streuung je Wavelet-Ebene, eine Schätzung aus effektiver Beitragszahl und eine lokal robuste Messung in geschützten Himmelsflächen.
- Bei vorhandenen Einzelgewichten und unabhängigen Beiträgen als Modell die Summe der mit quadrierten normierten Gewichten multiplizierten Einzelvarianzen verwenden. Die vereinfachte Skalierung mit der inversen Wurzel von `n_eff` setzt vergleichbare Einzelvarianzen voraus.
- Nach Drizzle und Multiband die Vorhersage je Kanal und Skala mit A2 und A4 abgleichen. Korrelierte Pixel, mehrfach verteilte Frameanteile und durch Clipping veränderte Gewichte getrennt untersuchen.
- Entlang starker Überdeckungswechsel langsam und maskengültig interpolieren. Sterne und Nebel vor der Schätzung schützen. Bei unzureichender lokaler Stützung in der optionalen Variante auf die bisherige Ebenenschätzung zurückfallen und den betroffenen Anteil melden.

**Ergebnis und Freigabe.** Je Überdeckungsklasse vorhergesagte und gemessene Streuung, Reststruktur und Übergangsfehler ausweisen. R3 wird nur erprobt, wenn die örtliche Schätzung auf zurückgehaltenen Daten besser kalibriert ist und keine Objektstruktur in der Rauschkarte nachzeichnet.

### A4 – Synthetische Wahrheit und Gegenproben

Den vorhandenen [synthetischen Drizzle-Test](../tile_compile_cpp/tests/test_forward_drizzle_synthetic_quality.cpp) für Sterne, Aperturfluss und Schwerpunkt als Ausgangspunkt nutzen. Ergänzend zwei getrennte Versuche anlegen.

1. **Linearer RGB-Test.** Bekannte Sterne, offene Sternpaare, schwache Filamente, breite Nebelrampen, reine Farbkanten und leere Flächen in identischen Positionen erzeugen. Unabhängiges und korreliertes Rauschen, negative Hintergrundwerte und definierte Fehlstellen variieren. Dieser Test isoliert die Entrauschung.
2. **Rekonstruktionstest.** Dieselbe Szene über mehrere CFA-Aufnahmen mit kontrollierten Verschiebungen, PSF, Hintergrund, Defekten und Rauschziehungen aufbauen. Raw, Uniform, Multiband und gewählte Ausgabe gegen die jeweils geometrisch und photometrisch passende Referenz bewerten. Dieser Test erfasst den Einfluss der Rekonstruktion.

**Kontrollen.** Eine unveränderte Kopie muss den Nullvergleich bestehen. Eine absichtliche Glättung muss den Filamenttest auslösen, auch wenn Sternkerne geschützt bleiben. Ein eingespeistes schwaches Raster muss im Spektrum sichtbar sein. Ein bekannter Offset muss im Schattenmittel wiedergefunden werden. Erst danach sind die Messgrößen für Kandidatenentscheidungen brauchbar.

## 4. Umsetzung der Kandidaten

Die Nummern A1–A10 bezeichnen Untersuchungen. A4 kann parallel zur Bestandsaufnahme vorbereitet werden. Die Kontrollen aus A7 und A8 müssen bereits beim ersten Kandidaten verfügbar sein. A5 und A6 sind unabhängige Alternativen. Sie werden anfangs nur im Testaufbau verglichen. Eine neue Nutzereinstellung folgt erst aus A10.

### A5 – L1N auf dem linearen Detailanteil

**Hypothese.** Non-local Means auf einem normierten Detailanteil erhält schwache unregelmäßige Strukturen besser als ein rein amplitudenabhängiger Schwellwert.

1. Dieselbe Luminanz, Gültigkeitsmaske und Schutzmaske wie R2 verwenden. Aus der vorhandenen geglätteten Basis einen vorzeichenbehafteten Detailanteil bilden. Für den ersten Vergleich dieselbe Basis in der Kontrolle festhalten.
2. Ähnliche Nachbarschaften im linearen Stack vergleichen. Die GAT-Parameter und die Rauschkorrektur der RAW-Einzelbildversuche nicht ungeprüft übernehmen. Die Verteilung der Patchabstände auf leeren Himmelsflächen nach der Rekonstruktion bestimmen.
3. Das Eigengewicht erhalten. Ohne ausreichende gültige Nachbarn das Eingangsdetail unverändert durchreichen. Effektive Nachbarzahl und Änderung in Sternflügeln protokollieren.
4. Über die vorhandene additive Luma-Rückführung und dieselben Schutzregeln ausgeben. Gegen R2 und gegebenenfalls R3 mit gleicher Rauschminderung vergleichen.

**Abbruchgrund.** Identifizierbare Filamente werden außerhalb der festgelegten Toleranz schwächer, feine Sterne verschwinden oder gleichartige Strukturen anderer Bildstellen erscheinen im Ergebnis.

### A6 – L2P auf ähnlichen Bildausschnitten

**Hypothese.** Lokale Hauptkomponentenanalyse kann schwache wiederholte Strukturen von Rauschen trennen. Einzelne ungewöhnliche Details sind der kritische Gegenfall.

Für den ersten Test kleine Luminanzpatches aus demselben Eingang wie A5 gruppieren. Referenzpatch einschließen, Gruppengröße und Rang protokollieren. Auf unabhängigen Rauschproben prüfen, ob eine skalare Rauschvarianz genügt oder eine Kovarianz je Skala erforderlich ist. Bei unzureichender Stützung oder instabiler Zerlegung unverändertes Detail verwenden. Überlappende Schätzungen normiert zusammenführen. Fehlende Beiträge dürfen keine dunklen Ränder erzeugen.

Die XYONA-Gruppengröße 60 ist ein Vergleichspunkt für die Untersuchung. Gruppengröße und Patchgröße getrennt variieren, auf den Abstimmungsserien festlegen und für die Prüfung einfrieren. Laufzeit pro Megapixel, Spitzen-RAM und Abhängigkeit von der Threadzahl getrennt erfassen.

**Abbruchgrund.** Der Vorteil beschränkt sich auf künstlich wiederholte Muster, an Kachelgrenzen entstehen neue Sprünge oder die Detailprüfung auf zurückgehaltenen Daten scheitert. Eine CB1-Variante kommt erst bei einer belegten Restlücke auf strukturarmem Himmel in Betracht.

### A7 – Spektrum und räumliche Fehler

Auf denselben maskierten Ausschnitten Eingang, Ausgabe, entferntes Signal und Teilstack-Differenz untersuchen. Mittelwert und dokumentierten Trend vor der Spektralanalyse entfernen. Fenster, gültige Fläche und Normierung für alle Varianten festhalten. Bei zu kleiner gültiger Fläche die Messung als nicht auswertbar markieren.

- Horizontale, vertikale und diagonale Autokorrelation sowie lokale Spektralspitzen betrachten. Für Zeilen, Spalten, Bayer-Periode, Dither- und Kachelmuster die jeweilige Koordinatenebene beachten. Nach Rotation oder Resampling können sich die Frequenzen verschieben.
- Leere Felder und bekannte schwache Gitter in mehreren Richtungen und Phasen als Kontrollen nutzen. Dasselbe Suchverfahren auf Kontrollfrequenzen anwenden, damit ein Maximum nicht mit einem durchschnittlichen Hintergrundwert verwechselt wird.
- Streifenförmige Nebel und echte regelmäßige Bildanteile über unabhängige Bildhälften und die Lage in Sensor- beziehungsweise Himmelskoordinaten unterscheiden. Eine Spektralspitze allein löst keine automatische Entfernung aus.

**Ergebnis.** Für auffällige Fälle Frequenz, Richtung, räumliche Ausdehnung und die erste Stufe mit der Abweichung dokumentieren. Eine neue reproduzierbare Rasterstörung sperrt die Übernahme des betreffenden Kandidaten.

### A8 – Hintergrund, Schwarz und Streckung

Ein Testfeld mit schwachen positiven und negativen Werten, einem bekannten großflächigen Gradienten, feinen Nebelausläufern und hellen Sternen durch die einzelnen Stufen verfolgen. Gültige negative Messwerte von unbedeckten Pixeln über die Gültigkeitsmaske unterscheiden.

| Messpunkt | Gegenprobe |
|---|---|
| Vor und nach linearer Entrauschung | Mittelwert, Anteil negativer Werte, Nullhäufung und Kanalabweichung in identischen Masken |
| Vor und nach BGE | Erst ein festgehaltenes Hintergrundmodell, danach das neu geschätzte Modell verwenden. Verlust ausgedehnter Struktur und Helligkeitsringe um Sterne messen. |
| Vor und nach PCC | Identische Kalibrierung für den isolierten Test, anschließend die normale Neuberechnung. Chroma vor und nach PCC getrennt beurteilen. |
| HMS und Anzeige | Zuerst dieselbe Streckkurve, anschließend die automatische Kurve. Schwarzpunkt, neue Clippinganteile, Farbe und Sichtbarkeit schwacher Ausläufer vergleichen. |

Bei einer Abweichung die erste verursachende Stufe isolieren. Änderungen an BGE oder HMS erhalten einen eigenen Nachweis. Die vorliegende Quellprüfung belegt keinen Fehler beim Schwarzabzug.

### A9 – Auswahl oder Kombination

Zuerst mit bekannter Wahrheit die beste feste Wahl gegen die nachträglich beste Wahl je Bild und je Region stellen. Bei vernachlässigbarem Zusatznutzen endet die Untersuchung mit einem festen Verfahren. Die nachträgliche Auswahl ist nur eine Vergleichsgrenze für die geprüfte Auswahlform.

Bei ausreichendem Potenzial eine objektunabhängige Regel ausschließlich aus zur Laufzeit verfügbaren Größen untersuchen. Zuerst Überdeckung und lokale Streuung, danach bei Bedarf Struktur und Nachbarzahl. Eine Regel darf weder Objektname noch Testreferenz verwenden. Übergänge auf Helligkeitssprünge, Farbsäume und die Änderung der Rauschtextur prüfen. Fehlende Merkmale führen im optionalen Versuch zum vorher festgelegten sicheren Vergleichspfad. Die Merkmalsberechnung einschließlich zusätzlicher Filteraufrufe in den Kostenvergleich aufnehmen.

### A10 – Bestätigung und Übernahme

1. Parameter, Auswahlregel, Maskenregeln und Toleranzen vor den zurückgehaltenen Serien einfrieren. Reale Serien nur nach gesondertem Laufauftrag verarbeiten. Neue Ergebnisse getrennt ablegen und vorhandene Läufe unverändert lassen.
2. Schwache diffuse Nebel, Filamente, Galaxiendetails, dichte Sternfelder und wechselnde Randüberdeckung abdecken. Ausschnitte vor Sichtung der Varianten bestimmen. Mindestens eine unabhängige Serie je beanspruchtem Einsatzbereich vorsehen. Fehlende Bereiche offen ausweisen.
3. Alle Arme gegen R0 und R1 beurteilen. Bei vergleichbarer Rauschminderung entscheidet die erhaltene Struktur. Zusätzlich den Gesamteffekt mit regulärer automatischer Nachbearbeitung und mit identischen Anzeigeeinstellungen bewerten.
4. Pro Kandidat **übernehmen**, **gezielt weiterprüfen** oder **zurückstellen** begründen. Messwerte je Motivklasse, schlechtesten Fall, Streuung, verworfene Fälle und Mehrbedarf an Speicher und Rechenleistung angeben. Bei unzureichender Evidenz die bestehende Produktionsentscheidung beibehalten.

## 5. Integrationsgrenzen und Prüfung

### Reihenfolge der Änderungen

1. **Nur Tests und Diagnose.** Die bestehenden [Luma-Tests](../tile_compile_cpp/tests/test_luma_denoise.cpp), [Chroma-Tests](../tile_compile_cpp/tests/test_chroma_denoise.cpp) und synthetischen Drizzle-Tests erweitern. Messhilfen bleiben zunächst bei den Tests. Keine neue Ausgabe eines normalen Laufs.
2. **Lokale Modellierung und Vergleich.** A3, A5 und A6 als einzeln einschaltbare Testvarianten prüfen. Die bestehende Referenz und die Messdaten des Eingangs unverändert lassen. Kandidaten erst nach erfolgreicher Prüfung in die reguläre Verarbeitung aufnehmen.
3. **Integration eines bestätigten Verfahrens.** Bestehende Luma- oder Chromastufe erweitern. Kein zweiter Rekonstruktionspfad. Gemeinsame Masken, additive Rückführung, Schärfeschutz und Diagnostik weiterverwenden. Bei deaktivierter Erweiterung muss der bisherige Pfad dieselben Ergebnisse liefern.
4. **Daten und Wiederaufnahme.** Falls eine zusätzliche Karte erforderlich wird, zunächst aus bereits validierten Eingaben reproduzierbar ableiten. Bei notwendiger Persistenz Geometrie, Herkunft, gültigen Bereich, Konfiguration und Vollständigkeit prüfen. Ein erforderliches fehlendes oder unpassendes Artefakt verhindert Resume an diesem Punkt. Lokale statistische Unsicherheit innerhalb einer gültigen Karte ist davon getrennt zu behandeln.
5. **Konfiguration und Dokumentation.** Nur bei einer tatsächlich neuen Option die [Parameteranleitung](../.devin/skills/update-param-doc/SKILL.md) anwenden. C++-Vorgaben, Parser, Ausgabe, Validierung, JSON- und YAML-Schema, Standardprofil, Beispiele und beide Sprachfassungen der Referenz und Praxisbeispiele gemeinsam aktualisieren. Änderungen der Methodik im aktiven Dokument festhalten. Historische Fassungen bleiben erhalten.

### Prüfmatrix für die spätere Umsetzung

| Änderung | Nächste Prüfung | Zusätzlich vor Übernahme |
|---|---|---|
| Referenzszenen, Sternmessung | Catch2 `[synthetic-quality]`, positiver und absichtlich verschlechterter Kontrollfall | Photometrie und gematchte Positionen über mehrere Seeds |
| Luma, Chroma, Masken | `[luma-denoise]`, `[chroma-denoise]` | Deaktivierter Pfad, rein farbige Kante, zu wenige Sterne, aktive Schutzlogik und ungültige Flächen |
| Karten aus Drizzle | `[forward-drizzle-v2]` und [Multiband-Validierung](../tile_compile_cpp/tests/test_multiband_validation.cpp) | Variation von Überdeckung, Clipping und Randlage. Bei geänderten GPU-Pfaden native CUDA-Parität und CPU-Rückfall prüfen. |
| BGE und Stretch | [Hintergrundtests](../tile_compile_cpp/tests/test_background_extraction.cpp) und [HMS-Tests](../tile_compile_cpp/tests/test_hypermetric_stretch.cpp) | Feste und automatische Kurve, wiederholbare Himmelsflächen und Schwarzpunkt |
| Runner und Resume | `[forward-downstream]` und [Runner-Tests](../tile_compile_cpp/tests/test_runner_forward_drizzle.cpp) | Frischer Durchlauf gegen Wiederaufnahme aus gültigen Testartefakten. Fehlende, alte und falsch dimensionierte Daten gezielt ablehnen. |

Bei C++-Änderungen den vorhandenen kompatiblen Build verwenden und zuerst die betroffenen Catch2-Tests ausführen. Für Änderungen in `apps/` zusätzlich `tile_compile_runner` bauen. Bei der abschließenden Integration die gesamte passende Testsuite prüfen und ausgelassene Prüfungen benennen. Für die spätere Auswertung die Regeln in [AGENTS.md](../AGENTS.md) zu Terminalprotokollen, bestehenden Läufen und Diensten einhalten.

## 6. Erwartetes Ergebnis

Der Abschlussbericht soll je Kandidat vier Fragen beantworten. Wie viel Rauschen wurde auf gleichartigen Flächen entfernt? Welcher Anteil der schwächsten nachweisbaren Struktur blieb erhalten? Welche Nebenwirkungen traten an Sternen, Farben oder Rändern auf? Welchen zusätzlichen Nutzen liefert die örtliche Anpassung gegenüber dem besten festen Verfahren?

Der erste umsetzbare Arbeitsschritt ist die Bestandsaufnahme A1 mit den unveränderten Kontrollen R0–R2 und dem synthetischen Gegenbeispiel aus A4. Damit lässt sich entscheiden, ob zuerst die Rauschkarte, die Schutzmaske oder der Schätzer selbst verbessert werden sollte.

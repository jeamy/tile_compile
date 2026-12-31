# Live Image Editor

Der Live Image Editor ist ein nicht-destruktiver Editor für das aktuelle FITS-Ergebnis eines Runs. Er wird über den Button **Live Editor** im Bereich **Letztes Bild** oder durch Klick auf die Preview geöffnet.

## Arbeitsbild und Speicherung

Das Quell-FITS bleibt unverändert. Der aktuelle Arbeitsstand wird gespeichert unter:

```text
runs/<run-id>/outputs/live_edit.fits
```

Diese Datei enthält das aktuelle lineare Float-Bild. Sie wird nach jeder erfolgreichen Operation, bei Undo, Redo, Wiederholen und Reset geschrieben. Die aktive Operations-History wird getrennt von einer vollständigen Bearbeitungs-Timeline in den PI-Laufdaten gespeichert; die Timeline enthält auch explizite Undo- und Redo-Aktionen.

Als Quell-FITS dient das Ergebnis, das der Run selbst nennt: die Ausgabe der letzten erfolgreichen Bildphase im Laufprotokoll (`HYPERMETRIC_STRETCH`, `PCC`, `BGE` oder `STACKING`), ohne solche Einträge `final_output` aus `artifacts/forward_drizzle_checkpoint.json`, sonst die Datei mit dem festen Namen der weitesten Phase. Einzelne Kanaldateien wie `pcc_R.fit` gelten nicht als Ergebnis eines Runs, der ein Bild nennt. Steht das Ergebnis nicht fest, öffnet der Editor nichts und nennt die Dateien: `RESULT_AMBIGUOUS` nach einer Fortsetzung, die nicht zu Ende lief, oder bei mehreren Dateien ohne Hinweis; `RESULT_MISSING`, wenn das genannte Ergebnis fehlt. Die Antwort von `create` nennt die geöffnete Datei in `result_file` und ihre Herkunft in `result_source` (`events`, `checkpoint`, `name`); `state` nennt `result_file`.

`live_edit.fits`, Exporte und Presets werden neben die bestehende Datei geschrieben, geprüft und erst dann an deren Stelle gesetzt. Schlägt das fehl, etwa bei voller Platte, bleiben Arbeitskopie und gespeicherte Schritte auf dem vorigen Stand. Die Antwort enthält dann `"persisted": false` und eine Warnung mit dem Grund (`LIVE_EDIT_WRITE_FAILED`, `LIVE_SESSION_PERSIST_FAILED`), und der Editor zeigt sie an. Der Schritt gilt in der offenen Sitzung; mit dem nächsten Schritt und beim Schließen wird erneut gespeichert. Für den Austausch braucht `outputs/` kurz den Platz einer zweiten Arbeitskopie. Bevor eine Datei an die Stelle der alten tritt, muss die Platte sie aufgenommen haben (`fsync`), damit nach einem Stromausfall die alte oder die neue Fassung da ist.

### Zu welchem Ergebnis und welchen Schritten eine Arbeitskopie gehört

Die Schrittliste enthält, worauf die Schritte angewendet wurden (`source`: Datei, Größe, Zeit, SHA-256), und eine `revision` mit zufälliger `revision_id`; die Arbeitskopie trägt dasselbe im Header (`TCLEREV`, `TCLEID`, `TCLESRC`). Gespeichert werden alle Schritte, auch über die 100 hinaus, die sich einzeln zurücknehmen lassen.

Findet `create` eine Arbeitskopie, die nicht nachweislich zum jetzigen Ergebnis des Runs gehört, öffnet es nichts und antwortet `409 LIVE_EDIT_CHOICE_REQUIRED`. `details.reason` ist

- `source_changed`: Das Ergebnis des Runs hat seither einen anderen Inhalt;
- `unknown_origin`: Herkunft unbekannt, nichts sagt, woraus die Kopie entstand; so bei jeder Kopie einer früheren Version;
- `copy_and_steps_differ`: Kopie und Liste sind von verschiedenen Ständen, und welcher gilt, ist nicht feststellbar;
- `other_folder`: Die gespeicherten Schritte gehören zu einem anderen Run mit derselben Kennung.

`details` enthält außerdem die gespeicherten Schritte (`operations`), ob sie vollständig sind (`steps_complete`), `can_rebuild`, `can_keep`, `failed_step` und einen `choice_token`. Derselbe Aufruf mit diesem `choice_token` und einer `choice` macht weiter; sie gilt nur für den gezeigten Stand:

- `rebuild` wendet alle Schritte auf das jetzige Ergebnis an. Ein Schritt, der sich nicht anwenden lässt, wird genannt, keiner wird ausgelassen.
- `keep` arbeitet mit dem älteren Bild weiter. Seine früheren Schritte stecken darin und lassen sich nicht einzeln zurücknehmen; die Antworten enthalten `kept_copy: true`. Gefragt wird erst wieder, wenn sich das Ergebnis noch einmal ändert. Reset führt zum jetzigen Ergebnis.
- `fresh` beginnt mit dem jetzigen Ergebnis ohne Schritte.

In jedem Fall bleibt die frühere Kopie als `outputs/live_edit.fits.<Zeit>.old` erhalten. Der Editor löscht diese Dateien nie.

Eine Kopie, die nicht lesbar oder nicht da ist oder nach einem Absturz einen Stand hinter ihrer Liste liegt, wird aus den Schritten neu erstellt, wenn diese zum jetzigen Ergebnis gehören. Der Editor sagt es (`LIVE_EDIT_REBUILT` mit `reason` `unreadable`, `missing` oder `interrupted`); auch eine unlesbare Kopie bleibt als `.old`-Datei erhalten. Wird das Ergebnis neu geschrieben, während der Editor offen ist, enthält jede Antwort die Warnung `LIVE_EDIT_SOURCE_CHANGED`.

### Mehrere Editoren

Ein Run kann in mehreren Editoren offen sein. Änderungen an einem Run laufen nacheinander. Ein Editor, der zurückliegt, weil ein anderer seither gespeichert hat, bekommt `409 LIVE_SESSION_OUTDATED`: Es wird nichts angewendet, er ist neu zu öffnen. Zeigen und exportieren kann er sein Bild weiterhin, und `close` schreibt dann nichts. Nur wenn seine letzten Schritte nie gespeichert werden konnten, lehnt auch `close` ab, bis es mit `"discard": true` kommt.

### Große Bilder, Speicher und frühere Kopien

Eine gespeicherte Arbeitskopie wird gezeigt, wie sie ist: Ihre Schritte werden beim Öffnen nicht neu berechnet. Das Bild vor einem Schritt entsteht aus der Quelle und den Schritten, wenn dieser zum ersten Mal zurückgenommen wird; das dauert so lange wie diese Schritte. Danach werden die Bilder vor den letzten 6 Schritten gehalten. Jede Sitzung rechnet für sich, ohne die Editoren anderer Runs warten zu lassen.

Eine Sitzung mit Schritten, die sich nicht speichern ließen, wird weder wegen ihres Alters noch wegen mehr als fünf offenen Sitzungen verworfen. Jedes Öffnen eines Editors versucht erneut, sie zu speichern. Gelingt das nicht, warnt `create` beim selben Run mit `LIVE_SESSION_UNSAVED` und lehnt mit `503 LIVE_EDIT_MEMORY` ab, wenn neben solchen Sitzungen zu wenig Speicher ist (frei sein muss das Sechsfache der Ergebnisdatei).

`create` nennt die als `.old` aufbewahrten Kopien in `old_copies` (`file`, `bytes`, `modified`, `in_use`), ebenso `GET /api/pi/live-image-chat/old-copies?run_id=…&run_dir=…`. `POST /api/pi/live-image-chat/old-copies/delete` mit `run_id`, `run_dir` und `file` löscht eine; die Kopie, auf der die Schritte beruhen, wird mit `OLD_COPY_IN_USE` abgelehnt. Der Editor zeigt Zahl und Größe, jede mit einem Knopf zum Löschen.

Was ein Absturz halb geschrieben zurückließ (`.live_edit.fits.<Prozess>-<Nummer>.part` und Ähnliches), wird beim Öffnen entfernt, wenn sein Prozess beendet ist und weder ein Editor noch eine Berechnung des Runs läuft.

Reset stellt das unveränderliche Quell-FITS wieder her, ersetzt `live_edit.fits`, löscht Undo/Redo und Chat-History und aktualisiert die Run-Preview. Alte abgeleitete `live_edit`-PNG/JPEG-Dateien werden entfernt, damit sie nicht mit dem aktuellen FITS verwechselt werden.

## Preview und FITS-Werte

Die Editor-Preview wird aus dem aktuellen Float-Bild im Speicher erzeugt. Dabei wird keine zusätzliche Bildoperation ausgeführt. Lineare Werte werden für die Browserdarstellung direkt von `[0, 1]` auf 8-bit abgebildet; es gibt keinen Histogramm-Stretch und keine Gamma-Korrektur. Das FITS bleibt die maßgebliche Datenrepräsentation. Die JPEG-Kodierung kann geringfügige Kompressionsunterschiede erzeugen, aber keine zusätzliche Helligkeits- oder Kontraständerung.

Nach jeder erfolgreichen Operation bleibt die vorherige Preview erhalten. Ein Klick auf das Bild oder auf das **Vorher/Aktuell**-Badge schaltet zwischen dem Zustand vor und nach der Operation um.

## Bedienung und Parameterdialoge

Operationen mit veränderbaren Parametern öffnen einen einheitlichen Dialog über der Bildansicht. Der Dialog kann über seine Kopfzeile verschoben werden und bleibt innerhalb des sichtbaren Browserbereichs.

Änderungen an Reglern und Auswahlfeldern erzeugen nach einer kurzen Entprellzeit eine Live-Preview. Diese Preview wird auf einer Kopie des aktuellen Arbeitsbildes berechnet und verändert weder `live_edit.fits` noch History oder Undo/Redo.

Unten links steuert **Vorher/Aktuell-Ansicht** die Darstellung:

- aktiviert: die Live-Preview mit den eingestellten Parametern wird angezeigt;
- deaktiviert: der unveränderte aktuelle Arbeitsstand wird angezeigt.

**Anwenden** führt die Operation mit den sichtbaren Parametern aus und speichert sie. **Abbrechen** verwirft Timer und ausstehende Preview-Antworten, stellt den kanonischen aktuellen Bildstand wieder her und schreibt nichts in die History.

Die Reglergrenzen entsprechen der Backend-Validierung. Dazu gehören beispielsweise `0,5…5` für den Schärferadius, `0,5…10` für den Radius des lokalen Kontrasts, `0,1…5` für Levels-Gamma und `0…1` für Stärke- und Schutzparameter. Zusammenhängende Werte wie Schwarz- und Weißpunkt werden zusätzlich so begrenzt, dass der Schwarzpunkt kleiner als der Weißpunkt bleibt.

## Operationen

Unterstützt werden Helligkeit, Kontrast, Sättigung, Schärfen, Entrauschen, Bilateralfilter, Grünentfernung, CLAHE/lokale Details, Levels, Shadow Recovery, Highlight Recovery, Color Balance, Local Contrast, Chroma-Denoise, Curves, Zuschneiden, Invertieren, Zurücksetzen, Vibrance, Farbtemperatur, Entfernung lila Farbsäume, Banding-Reduktion, Sternentsättigung und Dehaze. Das Backend validiert und begrenzt Parameter vor der Anwendung.

Crop ist eine rein deterministische Operation.

Signierte Operationen wie Helligkeit, Kontrast, Sättigung, Vibrance und Farbtemperatur können `+/-`-Regler anzeigen. Nicht-invertierbare oder einseitige Operationen verwenden keine `+/-`-Regler.

**Erneut anwenden** wiederholt die letzte nicht-stufenweise Operation mit exakt denselben Parametern. Dafür wird direkt der Repeat-Endpunkt aufgerufen; ein Modell wird nicht verwendet. Die Wiederholung wird in Undo/Redo und Operations-History aufgenommen.

Das Schärfen verwendet eine Unsharp-Mask-ähnliche Methode (Gaussian-Blur plus gewichtete Subtraktion). Das Entrauschen verwendet OpenCV Non-Local Means; das Float-Bild wird dabei vorübergehend in 8-bit umgewandelt und danach zurückkonvertiert. Bei identischem Eingang und identischen Parametern sind beide Operationen deterministisch.

Levels, Shadow Recovery, Highlight Recovery, Color Balance, Local Contrast und Chroma-Denoise werden lokal und deterministisch ausgeführt. Erkennt der Textparser des Chats eine dieser Operationen, schlägt er nur Anfangswerte vor und wendet sie noch nicht auf das Arbeitsbild an. Der Parametereditor zeigt den Vorschlag als nicht-persistierende Preview und stellt Regler für die Feinabstimmung bereit. Erst **Anwenden** verändert `live_edit.fits` und die History; **Abbrechen** lässt den Zustand vor dem Vorschlag vollständig unverändert. Arbeitet die KI (siehe unten), wendet sie eine solche Operation mit ihren Werten direkt an; der Schritt lässt sich mit Undo zurücknehmen. Local Contrast besitzt Stärke und Radius, Chroma-Denoise Stärke, Strukturschutz und einen Soft/Strong-Modus. Color Balance unterstützt globale RGB-Werte sowie getrennte Schatten-, Mittelton- und Highlight-Korrekturen.

Curves wird im grafischen Kurveneditor bearbeitet. Die Ausgangskurve verläuft diagonal. Ein Klick in die Kurvenfläche fügt einen Kontrollpunkt hinzu, Ziehen verschiebt ihn und Doppelklick oder Rechtsklick entfernt einen inneren Punkt. Die Endpunkte bleiben erhalten. Darstellung und Bildoperation verwenden dieselbe begrenzte Catmull-Rom-Spline. Auch Curves unterstützt Live-Preview, Vorher/Aktuell-Ansicht, Anwenden und Abbrechen.

## Chat, History und Wiederholen

Chat-Einträge mit ausgeführten Operationen sind anklickbar. Nach der Bestätigung **Befehl noch einmal anwenden?** wird die gespeicherte Operation mit exakt denselben Parametern lokal erneut ausgeführt; dafür wird kein Modell aufgerufen.

Operationen aus dem Chat, GUI-Anpassungen, Curves, wiederholte Operationen und Preset-Operationen werden im selben strukturierten Operationsformat gespeichert:

- `operation_history` enthält die aktuell wirksame Operationsfolge und dient zur Rekonstruktion des aktuellen Bildes;
- `edit_history` enthält die vollständige Timeline einschließlich Apply, Undo und Redo;
- `chat_history` enthält die sichtbaren Nachrichten und die zugehörigen Operationen.

Eine reine Live-Preview erscheint in keiner dieser Histories. Erst **Anwenden** erzeugt einen History- und Undo-Eintrag.

## Verwendung der KI

Der Editor hat kein eigenes Eingabefeld mehr. Fragen und Aufträge gehen in den **KI-Chat**, die Spalte am linken Rand (Knopf **KI**, der Griff links oder Alt+K); sie steht neben dem Editor. Was die KI darf, hängt von den Einstellungen unter **Tools → KI & MCP** ab (siehe [Benutzerhandbuch, Abschnitt 9](../gui3_user_guide_de.md#9-ki-mcp)):

- **Die KI**, wenn sie nicht ausgeschaltet ist und das gewählte Angebot nutzbar ist (Modell gewählt, Key vorhanden oder nicht nötig). Stehen die Rechte auf **lesen**, ändert sie nichts: Sie schlägt Operationen und Werte als Text vor, und du wendest sie selbst an. Stehen die Rechte auf **schreiben**, arbeitet sie mit einem Werkzeug auf der Sitzung des Editors: Sie setzt eine Operation mit Werten, nimmt Schritte zurück oder stellt sie wieder her und liest die bisherigen Schritte. Das C++-Backend prüft jede Operation, führt sie lokal aus und speichert `live_edit.fits`; die KI schreibt nie direkt in die FITS-Datei. Ist sie fertig, lädt der Editor Bild und Undo-Stand neu. Ist der Editor offen, geht sein Bild als Bezug mit jeder Frage mit. Nennst du einen Wert (etwa „Schwarzpunkt 0,03, Gamma 0,9“), setzt sie ihn; auf Wunsch öffnet sie den Dialog eines Befehls mit Live-Vorschau, auch mit vorgeschlagenen Werten.
- **Schritte und Zeigen:** Über dem Chat steht die Liste der angewendeten Schritte. Mit **✦ Zeigen** im Kopf des Editors (oder Alt+Z) und einem Klick auf einen Schritt öffnet sich ein Fenster, in dem du die KI zu genau diesem Schritt fragst. Die Liste **Befehle** (sie ersetzt das frühere Dropdown) führt einen Befehl per Klick aus; ist Zeigen an, fragt ein Klick auf einen Befehl zu diesem Befehl, ein Klick auf das Bild zum Bild mit allen Schritten (auch wenn noch kein Schritt angewendet ist).
- **Ohne nutzbares Modell** antwortet der KI-Chat nur mit dem, was das Programm selbst weiß. Das Bild bearbeitest du dann über die Liste **Befehle**; dafür ist kein Modell und keine Netzwerkverbindung nötig.

Die Befehle der Auswahlliste und alle Parameterdialoge sind strukturierte Operationen. Sie funktionieren ohne Modell und werden nicht an die KI geschickt.

Bearbeitungsschritte der KI wirken sofort, weil sie sich mit Undo zurücknehmen lassen. Einen Export (PNG oder FITS) schlägt die KI als Karte vor, die du mit **Anwenden** bestätigst.

Keys werden auf der Seite **KI & MCP** je Angebot gesetzt oder kommen aus der Umgebung. Sie stehen nicht in `tile_compile.yaml`, Config-Revisions, Run-Daten, Bilddateien, Operations-History oder FITS-Headern.

Den früheren PI-Sidecar und die Karte „KI & API“ gibt es nicht mehr.

## Timeline-Presets

Die aktuelle Operationsfolge kann als Preset gespeichert und auf einen anderen Run angewendet werden. Im Preset-Bereich stehen **Sichern unter**, **Sichern**, eine Auswahlliste und **Anwenden** zur Verfügung.

**Sichern unter** fragt einen Namen ab und legt ein neues JSON-Preset an. **Sichern** überschreibt das ausgewählte Preset erst nach einer Bestätigung. Gespeichert werden die aktiven Operationen (also genau der aktuell wirksame Bildstand) sowie die vollständige Timeline zur Nachvollziehbarkeit. Die Dateien liegen global unter `.pi_memory/presets` und können daher für jeden Run verwendet werden. Beim Anwenden führt das Backend die Operationen sequenziell und ohne Modell erneut auf dem aktuellen Bild aus; jede angewendete Operation ist anschließend über Undo rückgängig.

## Exporte

Die Aktionen **PNG exportieren** und **FITS exportieren** schreiben separate Exportdateien:

```text
runs/<run-id>/outputs/live_image_export_<session-id>.png
runs/<run-id>/outputs/live_image_export_<session-id>.fits
```

Diese Exporte sind getrennt von der kanonischen Arbeitsdatei `live_edit.fits`.

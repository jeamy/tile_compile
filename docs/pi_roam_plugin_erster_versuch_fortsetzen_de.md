# Erster Versuch: Lauf fortsetzen an einer Kopie

> **Stand:** Fortsetzen und Stoppen sind am echten Backend erprobt. Nach einem Stopp 30 s warten, bevor wieder fortgesetzt wird. Die Anleitung selbst stammt vom 30.12.2026.

Platzhalter: `<laeufe>` ist der Ordner mit den Läufen, `<lauf-a>` der Ordnername des Originals, `<kopie>` ein neuer, freier Name. Vor dem Ausführen ersetzen.

## Berichtigte Anleitung
Platzbedarf hier etwa 10 GB.

1. Kein Lauf rechnet, v3 ist geschlossen.
2. Stand des Originals festhalten:
   ```sh
   cd "<laeufe>"
   O="<lauf-a>"; K="<kopie>"
   test ! -e "$K" && echo frei
   find "$O" -type f -printf '%P %s %T@\n' | sort > /tmp/original_vorher.txt
   sha256sum "$O/config.yaml" "$O/logs/run_events.jsonl" "$O/outputs/stacked_rgb_hms.fits" > /tmp/original_summen.txt
   ```
   Nur weitermachen, wenn „frei“ erscheint.
3. Kopieren, ohne Protokoll und Lernkennung:
   ```sh
   rsync -a --copy-links --exclude=/cache --exclude=/outputs/calibrated \
     --exclude=/logs/run_events.jsonl --exclude=/artifacts/pi_run_provenance.json "$O/" "$K/"
   grep -nE '^ +(output_rgb|output):' "$K/config.yaml"
   ```
   Beide Ausgaben müssen reine Dateinamen sein. Fehlt eine Zeile, gilt der Vorgabename.
4. Protokoll umschreiben und zuletzt einsetzen:
   ```sh
   sed "s/\"run_id\":\"$O\"/\"run_id\":\"$K\"/g" "$O/logs/run_events.jsonl" > "$K/logs/neu.tmp"
   grep -o '"run_id":"[^"]*"' "$K/logs/neu.tmp" | sort | uniq -c
   mv "$K/logs/neu.tmp" "$K/logs/run_events.jsonl"
   ```
   Vor dem `mv` darf nur `<kopie>` erscheinen.
5. Am Tisch `<kopie>` wählen und den Ordner `<laeufe>/<kopie>` prüfen. Einen Wert von `hypermetric_stretch` ändern, ab `HYPERMETRIC_STRETCH` fortsetzen, vorher die Dateiliste lesen.
6. Danach das Original prüfen:
   ```sh
   find "$O" -type f -printf '%P %s %T@\n' | sort | diff /tmp/original_vorher.txt - && echo unverändert
   sha256sum -c /tmp/original_summen.txt
   ```
7. Stoppen erst in einem zweiten Versuch, mit frischer Kopie unter neuem Namen und ab `ASTROMETRY`. Nach dem Stopp mindestens 30 s warten, bevor wieder fortgesetzt wird.
8. Die Kopie bleibt als eigener Eintrag in der Lernhistorie, auch wenn ihr Ordner später gelöscht wird.

# Website tile_compile: Plan (2026-12-19)

Eine öffentliche Seite, die erklärt, was tile_compile ist und wie es arbeitet: zuerst die Idee, dann ein Lauf
Schritt für Schritt in der GUI (Input, Parameter, Run Monitor, History), dann jede Phase der Pipeline mit echten
Bildern, Zahlen und, wo sich etwas bewegt, einer Animation aus den echten Daten. Durchgehendes Beispiel ist seit dem
19. Dezember der M42-Lauf `m42_web/20261219_205317_bea87a5c` (610 × 10 s, DWARF II, Sony IMX415, Dark-Master, Sensormuster
an; BGE erzwungen, HMS 0,16, im Editor bearbeitet); M31 (`m31_sp/20261219_172734_32687d69`) und IC 434
(`ic434_sp/20261219_202532_ec3195c2`) stehen als weitere Beispiele am Ende (Wunsch des Eigentümers: „m42 als beispiel,
m31 und ic434 als zusatz“). Darunter „M31 im Schnelldurchlauf“: Rohbild, wachsender Stapel, PCC und HMS mit den Bildern
der ersten Fassung der Seite (`img/m31-*.jpg`, aus Commit 8db6b4ff), Wunsch vom 20. Dezember.

Seite: `website/www/index.html`, online auf `tile-compile.eibrain.org` (`website/deploy/publish.sh`). Bilder und Daten
erzeugen lesend aus den Läufen:

    python3 -I website/www/make_media.py /media/tc_500/tc_ssd_2026-12-16/m42_web/20261219_205317_bea87a5c /media/tc_ssd/M42_02.2026_lights_all \
        --quality-run /media/tc_500/tc_ssd_2026-12-16/m42_web/20261219_205317_bea87a5c
    python3 -I website/www/make_m42.py /media/tc_500/tc_ssd_2026-12-16/m42_web/20261219_205317_bea87a5c   (BGE-Blöcke, -Modell)
    python3 -I website/www/make_gallery.py m31=<m31_sp-Lauf> ic434=<ic434_sp-Lauf>
    node website/film/capture.mjs <Testbackend>/ui/ <de|en> <desktop|hand|phone> <clips>   (bedient die Oberfläche und nimmt sie Bild für Bild auf; startet dort einen Lauf, nie mit echten Daten)
    node website/film/record.mjs video <de|en> <wide|tall> website/www/video/tc-ui[-de][-tall].mp4 <clips>

`make_media.py` nimmt Ausschnitte und Stern aus `annotation.json` (`--object`, `--detail`, `--star`). Die HMS-Kurve
(`hms_curve` in `media.json`) ist aus `hypermetric_stretch.cpp` nachgerechnet (Modus `ready_to_use`, eingefrorene
Parameter des letzten HYPERMETRIC_STRETCH-Events: Anker, log_d, Skala, MTF-Mittelton). Die Böden je Kanal sind nicht
protokolliert: nachgemessen wie im Code (p20 des Referenzbilds `pcc_predenoise_*` nach dem Asinh-Schritt, minus der
protokollierte Abstand) und um 1,1·10⁻⁴ auf den protokollierten Mittelton abgeglichen; danach weicht die Nachrechnung
von `stacked_rgb_hms.fits` im Median um 0,001 ab (vorher 0,003). Die Vorschaubilder `hms-tbg-*.jpg` ändern nur den
Mittelton, wie der Code (Böden und Skala hängen nicht von `target_bg` ab). Der Film (`website/film/film.html`) ist eine
Zeitleiste aus den Bildern der Seite und Aufnahmen der Oberfläche an einem Testbackend mit
erfundenen Läufen (`capture.mjs`, am Rechner mit der Maus, am Handy mit dem Finger); Videos und Aufnahmen liegen nicht
in git. Die Drizzle-Animation schneidet jede Probe als gedrehtes Quadrat exakt mit den Rasterzellen
(Sutherland-Hodgman wie `forward_drizzle.cpp`), weil das Feld bei M42 um ±11,8° dreht. Die CFA-Animation stellt die
drei Kanäle unter 640 px untereinander.

## 1. Was die Seite von transitsieve und spaces.eibrain.org übernimmt

- **Design:** die Tokens von `phi-spaces/help-site/client/styles/layout.css`, wie sie
  `transitsieve/site/static/site.css` übernommen hat: Farben a/b/c (`#AED83C`, `#152B35`, `#5C8EA0`), Dunkel und
  Hell, Geist und Geist Mono, eckige Karten mit einer Ein-Pixel-Linie, Kicker in Mono-Versalien, Kachelreihe,
  primäre und sekundäre Aktion, Kapitelliste links mit Markierung des aktuellen Kapitels.
- **Funktionen:** Deutsch und Englisch (`?lang=de|en` in der Adresse wie auf dem Hilfe-Portal), Dunkel und Hell,
  jedes Kapitel mit eigener Adresse, Diagramme mit Werten beim Überfahren, Seitenstatistik wie auf
  spaces.eibrain.org.
- **Bau:** wie transitsieve: ein Python-Skript (nur Standardbibliothek für die Seiten; numpy/astropy/Pillow nur im
  Medien-Skript, das nicht auf dem Server läuft), Kapitel als HTML-Fragmente in `content/<lang>/`, eine CSS, ein
  kleines Skript. Kein Server-Prozess, keine Anmeldung.
- **Nicht übernommen:** FORUM-Replays und Videos (tile_compile hat keine FORUM-Räume). An ihre Stelle treten die
  Phasen-Animationen; ein kurzes Video des Run Monitors ist eine offene Entscheidung (Abschnitt 8).

## 2. Aufbau

| # | Kapitel | Quelle (Doku) | Daten aus dem Lauf | Bild / Animation | Im Mockup |
|---|---|---|---|---|---|
| 0 | Was ist tile_compile: Frage, fünf Zahlen, fertiges Bild | `README.md`, `docs/about.md` | `run_events.jsonl`, `annotation.json` | `final-hms.jpg` | ja |
| 1 | Die Idee in vier Bildern: messen, ausrichten, gewichten, vorwärts legen | `docs/guides/cfa_forward_drizzle_pipeline_*.md`, Methodik v3 | – | vier Karten, später je ein Kleinbild | ja (Text) |
| 2 | Die Pipeline: 15 Phasen in 5 Gruppen, Zeitleiste, linear bis PCC, Resume-Punkte | `docs/process_flow/README_en.md`, `resume_dependencies_*.md` | Phasendauern aus `run_events.jsonl` | Pipeline-Raster + Zeitleiste | ja |
| 3 | Input & Scan | `docs/gui3_user_guide_*.md` §2 | `config.yaml` (Eingang) | Screenshot mit Markierungen | ja (Rohfassung) |
| 4 | Parameter: Vorlagen, Abschnitte, YAML, Prüfung | GUI-Handbuch §3, `configuration_reference*.md` | `effective_config.json` | Screenshot | ja (Rohfassung) |
| 5 | Run Monitor: Start, Phasen, Log, Fortsetzen, Live-Dashboard | GUI-Handbuch §4 | `run_events.jsonl` | Screenshot, optional kurzes Video | ja (Rohfassung) |
| 6 | History & Report | GUI-Handbuch §5, `run_stats_report_plan_*` | Bericht des M31-Laufs | Screenshot, Ausschnitt des Berichts | ja (Rohfassung) |
| P1 | SCAN_INPUT: Köpfe, Bayer, Linearität, Platz; Dark; Sensormuster aus den Lights | `process_flow/phase_1_scan_normalization.md`, `sensor_defect_map_und_support_gate_plan_2026-12-15_de.md` | `sensor_pattern.json`, `sensor_pattern_seg*.fits` | Sensormuster; Vorschlag: Vorher/Nachher-Stapel mit und ohne Muster (Lauf `m31_nodark`/`m31_patternsub` liegen bereit) | Bild |
| P2 | CHANNEL_SPLIT: nur Metadaten, kein Debayer | `phase_1_…`, `phase_4_forward_drizzle.md` | `registration_sampling.json` (Bayer, `cfa_origin`) | **Animation**: 12 × 16 echte Rohwerte (GBRG) zerfallen in drei dünn besetzte Kanäle | ja |
| P3 | NORMALIZATION: B und P pro Bild und Kanal | `phase_1_…` | `normalization.json`, `photometric_scale.json` | Diagramm B_r/B_g/B_b, dazu P | Diagramm B |
| P4 | REGISTRATION: Dreiecke, affine Abbildung, Anker, Dithering, Felddrehung | `phase_2_registration_geometry.md` | `global_registration.json`, `registration_sampling.json` | **Animation**: sechs Rohbilder blinken (Drift, Drehung, ein Stern im Ring) / dieselben auf der Leinwand mit `canvas_to_source` / Mittel aus 1, 4, 16, 64 Bildern | ja |
| P5–7 | NORMALIZED_CACHE, SAMPLING_GEOMETRY, COMMON_OVERLAP | `phase_2_…` | `sampling_geometry.json`, `effective_support.fits`, Masken | Abdeckungskarte; Vorschlag: Leinwand mit den Umrissen aller 645 Bildrahmen | Bild |
| P8–9 | SOURCE_QUALITY_MAPS, GLOBAL_QUALITY | `phase_3_quality.md` | `global_metrics.json`, `source_quality_plan.json`; Karten aus `m42_web/…/cache/source_quality_maps/composite/` | Diagramm FWHM und log Gewicht (Rangkorrelation −0.77); Quellqualitätskarte des schärfsten und unschärfsten Bildes (M42, so beschriftet) | ja |
| P10 | FORWARD_DRIZZLE | `phase_4_forward_drizzle.md`, `forward_drizzle_v2_zielarchitektur_*` | `registration_sampling.json` (24 Bilder), `forward_drizzle.json`, `acceleration_context.json` | **Animation**: die roten Proben (GBRG) von 24 echten Bildern um einen Stern fallen mit ihrer gemessenen Abbildung als Quadrate der Größe `pixfrac` ins Ausgaberaster; nach Bild 1 Lücken, danach gefüllt; pixfrac-Regler | ja |
| P11 | MULTIBAND: Bänder, Prüftor | `phase_5_multiband.md` | `forward_drizzle.json`: `selected_candidate = drizzle_raw`, Grund „median FWHM improvement below 0.95x raw“ (3.714 gegen 3.716 px) | Reiter raw / uniform / multiband, gleicher Ausschnitt 1:1, und der Torentscheid im Text | ja |
| P12 | ASTROMETRY | `phase_6_postprocessing.md` | `stacked_rgb.wcs`, `annotation.json` | Kacheln RA/Dec/Maßstab/Feld; Vorschlag: Koordinatennetz über das Bild | Kacheln |
| P13 | BGE (im M31-Lauf ausgelassen) | `phase_6_…`, `bge_preview_gui_plan.md` | – | Vorher/Nachher an einem Lauf mit Verlauf (Abschnitt 8) | Platzhalter |
| P14 | PCC | `phase_6_…` | `run.log`/Event `PCC`: 630/671 Sterne, R × 2.162, B × 2.289, RMS 0.102 | **Vorher/Nachher-Regler**; Vorschlag dazu: Farbdiagramm Sterne Katalog gegen gemessen | ja |
| P15 | HYPERMETRIC_STRETCH | `phase_6_…`, `hms_anchor_reference_20260927_de.md` | Event `HYPERMETRIC_STRETCH` (log_d 3.5, target_bg 0.12, Profil IMX415) | Regler linear (Weißpunkt = 1) gegen HMS, Histogramm vorher/nachher; offen: die Kurve selbst | ja (ohne Kurve) |
| + | Annotation (keine Phase, ein Erzeugnis nach dem Stretch) | `docs/changelog/` (v0.5.4) | `annotation.json`, `annotated_preview.jpg` | annotierte Vorschau | ja |
| – | Download, Schnellstart, Doku, Methodik (Zenodo), Beispiel-Configs, Glossar | `docs/getting_started/*`, `docs/v3/zenodo-*` | – | – | Platzhalter |

Jede Phase hat dieselbe Gliederung: was sie tut (zwei Absätze, ohne Formeln), warum, was sie im M31-Lauf gemessen
hat (Faktenkasten rechts mit Dauer und Dateien), Bild oder Animation, ein Satz „was danach kommt“, Link auf das
Phasen-Dokument in `docs/process_flow/`.

## 3. Die Animationen

Alle aus echten Daten des Laufs, außer wo gesagt; jede mit einer Zeile darunter, woher die Zahlen kommen.

| Animation | Daten | Stand | Anmerkung |
|---|---|---|---|
| Kanalaufteilung | 12 × 16 Rohwerte um einen Stern im Referenzbild 346, GBRG | fertig | zeigt, dass nichts interpoliert wird; CHANNEL_SPLIT selbst ist nur Metadaten, die Zuordnung pro Pixel geschieht im Drizzle (so im Text) |
| Registrierung | sechs Lights (0, 129, 258, 387, 516, 644), Grünkanal, Dark abgezogen, ¼ Größe; `canvas_to_source` aus `registration_sampling.json` | fertig | geprüft: Differenz ausgerichteter Bilder zeigt nur Rauschen, keine Doppelsterne. Die Konvention ist Leinwand → Quelle in nativen Pixeln, Leinwand 3924 × 2314 |
| Überlagerung | Mittel aus 1, 4, 16, 64 gleichmäßig verteilten ausgerichteten Bildern | fertig | ungewichtet, einfache Ausrichtung zur Anzeige; der Text sagt, dass das Ergebnis alle 645 gewichtet nutzt |
| Forward Drizzle | rote CFA-Proben von 24 Bildern, ihre `canvas_to_source` um den Stern bei Leinwandpunkt (3608, 1036) | fertig | ohne Qualitätsgewichte, achsenparallele Quadrate (Drehung unter 1°); beides steht in der Bildunterschrift |
| PCC-Regler | `stacked_rgb_solve.fits` / `stacked_rgb_pcc.fits`, Asinh zur Anzeige | fertig | jede Seite mit eigener Streckung, weil PCC die Pegel verschiebt |
| Stretch | `stacked_rgb_pcc.fits` linear und `stacked_rgb_hms.fits`, Histogramme | Regler und Histogramm fertig | die Kurve selbst offen (Abschnitt 8) |
| Bildrahmen auf der Leinwand | 645 × `canvas_to_source` | offen | alle Rahmen als Umrisse, nacheinander eingeblendet: zeigt Drehung und warum die Leinwand größer ist |
| Qualitätskarte | Quellqualität (Stream `composite`) zweier Bilder des M42-Laufs `m42_web` (Bild 587, FWHM 5,74; Bild 498, FWHM 14,27; 610 Bilder) | fertig | Format: 28-Byte-Kopf `SQM1`, dann uint16-Zellen (/65535) und ein Veto-Byte je Zelle, halbe Sensorauflösung |
| Überlagerung, Hinweis | – | fertig | das 64er-Mittel zeigt dunkle „Würmer“ (wanderndes Muster, kein Ausreißerschutz); die Unterschrift sagt es und verweist auf SCAN_INPUT und die Gewichtung |

Technik: einfache DOM-, Canvas- und SVG-Animationen ohne Bibliothek, Bilder als JPEG (Gesamtgröße im Mockup
6.3 MB; für die Seite WebP und `srcset` für Telefone). `make_media.py` wird zu `website/media.py` und schreibt nach
`website/media/` (nicht in git, wie bei transitsieve).

## 4. Screenshots

- Mit einem Skript über Chromium headless aus der laufenden GUI (`http://127.0.0.1:8080/ui/`), nur Navigation und
  Reiter-Klicks; nie „Run starten“, „Fortsetzen“ oder ein Scan. Das Backend wird dafür nicht gestartet.
- Der Run Monitor und die History mit dem geladenen M31-Lauf, nicht leer wie im Mockup. Die Markierungen
  beschreiben nur, was im Bild zu sehen ist (im Mockup an den echten Screenshots geprüft).
- Die Kanalaufteilung ist auf Telefonen noch zu breit für die drei Kanäle (sie werden abgeschnitten): dort
  untereinander statt nebeneinander.
- Der PI-Assistent eingeklappt; keine lokalen Pfade, Kennungen von Analysen oder fremde Läufe im Bild
  (das Mockup zeigt noch `/media/tc_ssd/IC434_…` im Assistenten und einen Pfad unter `/home/…` im Parameter-Editor).
- Je Deutsch und Englisch, Dunkel und Hell, Desktop und Telefon.
- Markierungen (nummerierte Punkte) als Ebene über dem Bild, damit sie mit der Sprache wechseln.

## 5. Beispieldaten

- Durchgehend M31 (`m31_sp/20261219_172734_32687d69`, Lauf der Version v0.5.4 mit Arbeitsstand, CUDA auf
  GTX 1660 Ti, 32 min 41 s).
- Für BGE ein Lauf mit Verlauf (Vorschläge: M42, IC 434; `m42_sp` läuft gerade).
- Für das Sensormuster ein Vergleich mit einem Lauf ohne Muster (`m31_nodark`, `m31_patternsub` liegen bereit).
- Eine Galerie am Ende mit den anderen Objekten (M42, M45, M16, IC 434, IC 5070), je annotierte Vorschau und
  Eckdaten, wenn gewünscht.
- Zahlen auf der Seite werden aus den Artefakten gelesen, nicht abgeschrieben; das Bau-Skript prüft, dass jede
  Zahl einer Datei zugeordnet ist.

## 6. Was nicht erscheint

- Lokale Pfade (`/media/…`, Dark-Master-Pfad, Siril-Katalogpfad), Rechnernamen, Pfade aus
  `run_provenance.json`.
- Assistenten-Verläufe und Analyse-Kennungen aus der GUI.
- Keine Behauptung über AQMH oder Classic als lebende Verfahren: es gibt nur CFA Forward Drizzle + Multiband;
  ältere Methodik nur als Geschichte mit Link auf Zenodo.

## 7. Bauen und Veröffentlichen

- Quelle in `website/` des tile_compile-Repositorys (nicht `site/`: das ist die mkdocs-Ausgabe und in
  `.gitignore`). Aufbau wie `transitsieve/site/`: `build.py`, `content/de|en/`, `static/`, `media.py`, `media/`
  und `out/` nicht in git.
- Bauen: `python3 website/media.py <run> <lights>` einmal, dann `python3 website/build.py`, ansehen mit
  `python3 -m http.server -d website/out 8099`.
- Hosting offen (Abschnitt 8).

## 8. Entscheidungen (Eigentümer, 2026-12-19)

1. **Adresse:** `tile-compile.eibrain.org` auf big, wie transitsieve (DNS, Zertifikat, nginx-Block, `publish.sh`).
2. **Ort:** `website/` im tile_compile-Repository.
3. **Sprachen:** Deutsch und Englisch von Anfang an.
4. **Qualitätskarten:** von M42, nicht M45. Ein eigener M42-Lauf `m42_web` (`m42_sp.yaml`, `runner_72693111`,
   610 Lights aus `M42_02.2026_lights_all`) behält seinen Cache; er startet nach der Warteschlange `run_sp2.sh`
   (`run_web_m42.sh`); fertig am 19. Dezember, `final_image_ready`, Cache 41 GB erhalten, Karten erzeugt. Warum der Cache sonst fehlt: nicht tile_compile löscht ihn (`delete_source_cache_after_run:
   false`, Ereignis `retained`), sondern die Batch-Skripte mit `rm -rf …/cache/*` nach jedem Lauf.
5. **BGE-Beispiel:** M42. Ergebnis von `m42_web`: BGE greift nicht (`auto_detect_no_gradient`, Stärke 0,0256 <
   Schwelle 0,05, Himmel 24,29). Die Seite zeigt genau diese Entscheidung: das Blockraster aus dem Code
   (`background_extraction.cpp`, 64-px-Blöcke im G-Kanal, Ebene durch die unteren 70 %) und die Ebene;
   `website/www/make_m42.py`. Nachgerechnet aus `stacked_rgb.fits`: 0,0250 und Himmel 24,31 (der Lauf misst
   nach dem Luma-Rauschfilter); der Ringabfall nach außen hängt stärker am Abstand zur Mitte (r = −0,81) als an der
   Überlappung (r = 0,49), die Seite nennt keine Ursache. Ein Beispiel mit tatsächlich abgezogenem Verlauf fehlt
   damit; ein Kandidat wäre ein Lauf, in dem `bge.json` `success: true` meldet.
   Analyse: Der Lauf hat keine Flats (`use_flat: false`); was bleibt, ist eine Kuppel, die zur Mitte heller wird, keine
   Schräge, und die Ebenenmessung von `auto` sieht sie kaum. Zum Laufen bringen: `bge.auto_detect.gradient_threshold`
   auf 0,02 (Schema-Minimum 0,01) oder `bge.method: autobge` (das setzt der BGE-Dialog). Die AutoBGE-Vorschau modelliert
   genau diese Kuppel; ihr Gipfel liegt im probenfreien Nebelbereich, ist dort also extrapoliert.
   Durchgeführt (Wunsch vom 19. Dezember, „einen vollständigen Ablauf abbilden“): Resume ab BGE mit Schwelle 0,02 →
   AutoBGE verworfen (`background_chroma_worsened`, Wächter in `autobge.cpp`: Farbstreuung log R/G, log B/G steigt um
   mehr als 8 %); erneut mit `bge.autobge.apply_guards: false` → angewandt (Sockel R −7,4, B −5,2; Kuppel in G Mitte
   +1,14, Ränder +0,03/+0,09). Vorher/Nachher und Modell auf der Seite (`make_m42.py`, `bge-lin-*.jpg`,
   `bge-model.jpg`); der schwache äußere Nebelschein wird mit abgezogen, die Seite sagt das. `m42_web` steht jetzt
   auf BGE erzwungen + HMS 0,16. Auffälligkeit der GUI: nach einem erfolgreichen Downstream-Resume bleibt der Status
   „running — <Phase>“ (auch nach Neuladen), Resume und Run-Start bleiben gesperrt; das Backend meldet `completed`.
6. **Stretch-Kurve:** aus dem Code nachgerechnet, nicht angenähert. Erledigt am 19. Dezember (oben).
7. **Video:** ja, quer und hoch (wie transitsieve: `<name>.mp4` und `<name>-tall.mp4`, Deutsch und Englisch). Erledigt am 19. Dezember: `tc-m42[-de][-tall].mp4`, 1280 × 720 und 720 × 1280.
8. **Objekte:** M42 (durchgehendes Beispiel seit dem 19. Dezember), M31 und IC 434 als weitere Beispiele.
9. **Beispieldaten:** 30 M42-Lights als ein Zip (`media/m42-raw-30.zip`, 237 MB, mit README.txt), geschrieben von
   `website/www/make_frames.py`. Gewählt: je Dreißigstel der Nacht das Bild mit dem höchsten `global_weight` von
   `m42_web`, 10 s, Gain 60 (Wunsch vom 20. Dezember; vorher 10 Einzeldateien). Die Header enthalten keinen
   Aufnahmeort. Im Zip umbenannt ohne Leerzeichen (`M42_10s60_Astro_<Zeit>.fits`). Vorschlag, noch offen: dazu der Dark-Master und eine Beispiel-Config.
10. **Bildbearbeitung an M42 (`m42_web`), als Schrittfolge mit Screenshots und im Video:**
    1. **HMS-Vorschau** im Run Monitor (`web_frontend_v3/js/components/hms-preview.js`): `target_bg` heller oder
       dunkler, je nachdem, was visuell besser passt, mit Live-Vorschau; übernehmen und den Lauf ab
       HYPERMETRIC_STRETCH fortsetzen (Downstream-Resume, nur die HMS-Sektion ändert sich).
    2. **Live Image Editor** (`docs/guides/live_image_editor_*.md`): Kurven im grafischen Kurveneditor.
    3. **Drehen und Zuschneiden** (`crop_rotated`): der Orionnebel mit möglichst viel Umgebung bis einschließlich
       Running Man (NGC 1977) im Ausschnitt.
    4. Export PNG/FITS. Der Editor arbeitet zerstörungsfrei, schreibt aber `outputs/live_edit.fits` und die
       Exporte in den Lauf; das geschieht nur in `m42_web`.

    Stand 19. Dezember: In der HMS-Vorschau wirkt `target_bg` 0,16 am besten (äußerer Nebel und Running Man
    sichtbar, Himmel etwas grauer; 0,08 zu dunkel, 0,12 ist der Lauf). „Übernehmen & Resume“ scheitert mit
    `FORWARD_STAGE_CONFIG_OR_SCOPE_MISMATCH`: Der Runner sucht die Original-Config nur als Revision mit
    `source: "run_start"` oder als unveränderte `config.yaml` (`runner_forward_drizzle.cpp`,
    `original_run_config_yaml`). Ein von der Kommandozeile gestarteter Lauf hat keine `run_start`-Revision; die GUI
    sichert das Original als `resume_previous_config` (SHA gleich der Provenienz) und schreibt die neue Config nach
    `config.yaml`. Ausgaben unverändert; `config.yaml` von `m42_web` enthält jetzt `target_bg: 0.16`.
    Behoben (19. Dezember, nicht committet): `original_run_config_yaml` nimmt zusätzlich jede gesicherte Revision,
    deren SHA-256 der Provenienz entspricht; Test in `tests/test_static_defect_map.cpp`. Resume ab
    HYPERMETRIC_STRETCH mit `target_bg` 0,16 danach `final_image_ready`.

    Editor-Demo durchgeführt (19. Dezember, `m42_web`, nach HMS 0,16 und erzwungenem BGE): (2) Kurven, S-Kurve
    mit drei Punkten im Dialog „Kurven“; (3) `crop_rotated 2145 1875 3750 2150 8.9` im Nachrichtenfeld des Editors:
    um 8,9° gedreht, parallel zur unteren Datenkante beim Running Man (Grenze Himmel/schwarzer Canvas, gemessen an
    `stacked_rgb_hms.fits`, x 1500–2800), untere Seite 20 px innerhalb, größtes Rechteck ohne Canvas mit M42, M43,
    NGC 1977 und NGC 1980 (Positionen aus `annotation.json`). Das Bild ist gegenüber dem Himmel gespiegelt/gedreht: der
    Running Man ist die Gruppe unter M42. Zuerst von Hand gezogen, falsch an der Nebelachse ausgerichtet; der
    Eigentümer: an der unteren Kante ausrichten. (4) Export PNG und FITS (3750 × 2150, `outputs/live_image_export_*`);
    Vorschau `website/www/img/m42-edit-export.jpg`. Der Editor zeigt die Exportpfade als lokale Pfade: in
    Screenshots ausblenden. Die Screenshots und Videos dieser Schritte entstehen später headless.

11. **Statistik (Wunsch vom 19. Dezember):** „Stats erzeugen“ im Run Monitor schreibt `artifacts/stats.json` und
    `artifacts/report.html`; „Report öffnen“ zeigt die Statistikseite (Status, gewählter Kandidat, Coverage-Gate,
    WCS-Skala, Spitzen-RSS; Abschnitte Pipeline-Zeitleiste, Frame-Nutzung, Normalisierung, Frame-Metriken mit
    Erklärtexten, Registrierung, Sampling-Geometrie, Quell-Qualitätsplan, Drizzle/Multiband, Beschleunigung,
    Astrometrie und PCC, BGE, Nachbearbeitung, Phase Issues). Für M42 erzeugt. Der Bericht zeigt `run_dir` und
    `input_dir` mit lokalen Pfaden: in den Screenshots ausblenden.

## 9. Reihenfolge

1. Gerüst und Bau-Skript aus transitsieve übernehmen; Kapitel 0 bis 2 und die Phasen-Texte (Deutsch und
   Englisch) aus `docs/process_flow/` und der Methodik.
2. `media.py` aus dem Mockup-Skript; die fertigen Animationen in `static/site.js`.
3. Screenshots nach Abschnitt 4.
4. Die offenen Animationen (Stretch, Bildrahmen, Qualitätskarte) nach den Entscheidungen.
5. Prüfung jeder Zahl gegen die Artefakte; Telefon und Desktop; beide Modi; beide Sprachen.
6. Veröffentlichung auf `tile-compile.eibrain.org` nach Ihrem Wort.

# Plan: Sensorraum Static-Defect-Map & Support-/SNR-gestuetzte Unterdeckungsbehandlung

Stand: 2026-12-16 (Revision 3: nach vertieftem Code-Audit ergaenzt um
Resume-Scope-Guards gegen `"stacking"`-Freigabe, `shim_cfg`-Durchreichung in
`preprocess`, Median-vorgefilterte Pilot-Drift, (in Rev. 4 ersetzten) Same-Parity-`r=2`-Halo-Schutz
fuer farbige Null-Drift-Sterne und Rotationszentren, empirische Paritaets-MAD-
Normierung gegen PRNU, RAM-begrenzte Pilot-Pufferung, korrigierte native
`forward_drizzle_v2`-Rastersemantik, maskenbewusste Randfaltung sowie die
auf Commit `863b5986` gestuetzte Entscheidung fuer Variante B + 2a als
Primaerpfad; Revision 4: Sternschutz ueber eine lokale Verschiebungskarte statt
ueber die PSF-Form (Stufe B entfaellt, nachgerechnet), Totzone
`s = clamp(sqrt(u_full/u), 1, 4)` statt der falsch herum gedachten
P90-Aussage, `sigma_n` wie im Modus `"global"` (Kern bit-identisch zum
Default), Ueberschussrauschen-Schwelle in 2a, `u` an genau einer Stelle,
gemeinsames `masked_gaussian_blur`, Zeilenleser fuer die Pilot-Streifen,
Real-Daten-Abnahme nur mit Freigabe; Revision 5: Entkopplung der vier globalen
Rueckwirkungspfade in `luma_denoise` fuer echte Kern-Invarianz,
Bibliothekshelfer `image::build_support_maps` fuer Runner + `hme_preview_service`
+ `runner_preprocess`, fester `SupportMapsParams`-Default `u_full = 0.85` in 3A,
korrigierter Fundort `denoise_common.{hpp,cpp}` fuer `masked_gaussian_blur`,
Entfall der Dark-Master-Sonderregel in der Ruhezone, sensorpixel-bezogene
Pilot-Proxy-Skala `2x/4x` gegen 8x-OSC-Unteraufloesung, einpassiger
Streaming-Vorlauf sowie eindeutiger 8-Nachbar-Nenner der 3x3-Isolation;
Revision 6: `sharpness_guard` in Kern-Guard (global, wie `"global"`) und
Rand-Guard (nimmt nur den `s`-Ueberschuss zurueck) geteilt, Isolationstest in
`z_score` mit Untergrenze `sigma_thr / isolation_ratio`, Vorschau mit
`s` aus voller Aufloesung und Toleranz statt Byte-Gleichheit,
Median-Referenz im bildbasierten Fallback, Saumbreite der Kern-Garantie als
Summe aller raeumlichen Traeger, exaktes MAD im Vorlauf ueber ein
zweistufiges Histogramm; neue interne Namen als neu gekennzeichnet;
Revision 7: Nachziehen des fehlenden `local_contrast`-Blocks in
`hme_preview_service.cpp` inkl. `radius_px`-Skalierung & Cache-Signatur sowie
in `preprocessing::HyperMetricStretchConfig` / `runner_preprocess.cpp`,
exakte `CV_32F`-`4*sigma`-`guard_band_px`-Formel mit Kern-Kapselung von
`fill_small_holes` und stetigem `s_step` ohne harten Maskenschnitt,
ausreisserfestes `O(1)`-2x16-Bit-IEEE-754-Radix-Histogramm fuer Median/MAD,
hochpassgefilterte + Hanning-gefensterte starre euklidische Kachel-Registrierung
mit RANSAC und Direktabgleich `0 -> k`, eigenes Randstern-Kontingent auf
`Y_mix`, explizite Himmelspixel-Maske fuer `sigma_d,core`, Heben von
`sky_noise_scale` nach `image/` sowie bit-gleiche `int16_t`-/Paritaets-Regeln
fuer den Streifen-Pass; Revision 8: `guard_band_px` mit dem
tatsaechlichen OpenCV-Kernel-Halbradius `(cvRound(8*sigma+1)|1 - 1)/2` und
`max` statt Summe der Zweige, `stars_global` ausdruecklich nach
`fill_small_holes`, deterministische erschoepfende Paar-Suche statt
zufaelligem RANSAC (reproduzierbarer `defect_map_hash`), Modellwahl
Translation gegen starre Transformation gegen Rotationsrauschen auf stehenden
Stacks, Verkettung ab dem letzten Direktabgleich, `s`-skalierte
Randstern-Schwelle und Rand-Guard-Schranke gegen den Eingang `Y`, ehrliche
Kostenangabe des Rand-Guards, Kern-Himmelsmaske in 2a auf ungeglaettetem `Y`,
Radix-Speicher `<= 2 MiB` und vier Vorlauf-Sweeps)

**Scope:** `tile_compile_cpp/` (Konfiguration, Image-Core, `NORMALIZATION`-Phase,
`preprocess`-Pipeline, `luma_denoise`, Downstream/HMS, Schemas, Tests),
`web_backend_cpp/` (`hme_preview_service`, Run-Report), `web_frontend_v3/`
(Parameter-Studio & i18n), `docs/` (Konfigurationsreferenz & Praxisbeispiele)

**Lizenz- & Designgrenze:** Clean-Room-Spezifikation fuer `tile_compile`
(GPLv3), direkt auf rohe Bayer/CFA-Gitter und den `forward_drizzle_v2`-Store
zugeschnitten. Inspiriert von Konzepten aus LazyAstroPhotoSuite (LAPS, PolyForm
Noncommercial 1.0.0), aber ohne jede Code-Uebernahme. Alle neuen Optionen sind
standardmaessig **deaktiviert (`enabled: false` bzw. `noise_source: "global"`)**,
sodass bestehende Konfigurationen und Golden-Tests bit-identisch bleiben.
*Nachtrag 2026-12-17:* Nach Abnahme und Sichtpruefung (§2.4) ist
`noise_source: effective_support` der Standard; ohne Deckungskarte bleibt das
Ergebnis das von `global` (`global_fallback`, nicht mehr `image_fallback`),
und `local_noise: true` waehlt weiterhin `image`.

## Ausgangsbefund im aktuellen Code

1. **Luecke bei Defektpixeln im Hauptpfad (`reconstruct`):**
   `stacking.per_frame_cosmetic_correction` wird aktuell ausschliesslich im
   Standalone-Pfad (`preprocess` / Raw Stack, `runner_phase_preprocess_pipeline.cpp`)
   aufgerufen, nicht aber beim Aufbau von `cache/normalized_frames/*.raw` in
   `NORMALIZATION` (`runner_phase_metrics.cpp`). Schwache/moderate warme Pixel
   ueberleben dadurch im Hauptpfad bis ins Forward-Drizzle und ziehen sich bei
   Drift/Feldrotation zu *Walking Noise* auseinander, wo Pixel-Sigma-Clipping
   pro Zielpixel sie bei kleinem Versatz nicht mehr als Ausreisser erkennt.
2. **Luecke bei ungleichmaessiger Deckung in `luma_denoise` und
   `hypermetric_stretch`:**
   - In `luma_denoise` wurde `wavelet.local_noise` in Commit `863b5986` wieder
     standardmaessig deaktiviert, weil die bildbasierte Schaetzung
     (`local_noise_scale` in `src/reconstruction/luma_denoise.cpp`) die lokale
     Block-Streuung auf das **bildweite** MAD (inklusive verrauschter Raender)
     normiert: Dadurch erhielt der ruhige, gut gedeckte Hauptteil des Himmels
     einen Faktor `scale < 1.0` und wurde schwaecher geglaettet (IC434
     Nebel-SNR `11,6 -> 9,9`, Himmelsrauschen `0,0015 -> 0,0017`).
   - In `apply_local_contrast` und beim HMS-Hintergrundhub wird ein bildweites
     `sky_sigma` verwendet. Bei Alt/Az-Feldrotation (Seestar/DWARF) oder
     Mosaiken faellt `n_eff` zum Rand hin stark ab: Das hoehere Rand-Rauschen
     wird vom globalen MTF-Hub ungedaempft mitgezogen und von `local_contrast`
     dort verstaerkt, wo `spatial_gate` offen ist — obwohl der transaktionale
     Band-Store `artifacts/forward_drizzle_v2` pixelgenaues `n_eff` bereits
     dauerhaft auf dem nativen Ausgaberaster vorhaelt
     (`ForwardDrizzleV2ProfileResult::uniform.n_eff` bzw.
     `ForwardDrizzleV2PixelResult::n_eff`).
   - *Praezisierung zum Mechanismus in `local_contrast`:* Die
     `2.0 * sky_sigma`-Schwelle in `spatial_gate` wirkt auf `Ywide`, das mit
     `sigma >= max(5 px, 2 % der kuerzeren Bildseite)` geglaettet ist.
     Pixelrauschen ist dort vernachlaessigbar, `sky_sigma` von `Ywide` wird
     von Gradienten und Strukturen bestimmt. Das Rauschen gelangt nicht ueber
     die Schwelle, sondern ueber `detail = Y - Yblur` **innerhalb** des
     offenen Gates in das Bild.
3. **Cache-Identitaet & Resume-Scope-Luecken:**
   - Die Identitaet von `cache/normalized_frames`
     (`normalized_source_manifest.json`, `context()` in
     `src/reconstruction/normalized_source_cache.cpp`) ist ein reiner
     Metadaten-Hash (Quell-ID, Masse, Bayer-Muster, Frame-Liste, Dateigroessen).
     Jede Aenderung am *Inhalt* der normalisierten Frames bleibt fuer Caches,
     die an `manifest_hash()` haengen (Source-Quality-Map-Cache, v2-Store-Plan),
     unsichtbar.
   - Zusaetzlich steht `"stacking"` in `runner_forward_drizzle.cpp` aktuell in
     `allowed_reconstruction_resume_sections()`, und
     `resume_forward_drizzle_command` laedt `RegistrationSamplingPlan` aus der
     alten `artifacts/registration_sampling.json` von Platte. Ohne expliziten
     Resume-Guard wuerde eine Aenderung an `stacking.static_defect_map` bei
     `resume-reconstruction --from-phase GLOBAL_QUALITY|FORWARD_DRIZZLE`
     stillschweigend ignoriert.
   - Im `preprocess`-Pfad (`runner_phase_preprocess_pipeline.cpp`) ruft
     `CFA_CHANNEL_PREP` intern `run_phase_channel_split_normalization_global_metrics`
     ueber ein manuell befuelltes `shim_cfg` auf und liest danach bevorzugt per
     `try_load_normalized` aus `cache/normalized_frames`. Fehlt die neue
     Konfiguration in `shim_cfg`, landen unreparierte Frames im Cache und der
     Rohframe-Fallback in `REGISTRATION` / `PREWARP` wird uebersprungen.

## Teil 1: Cross-Frame Static-Defect-Map im Sensorraum

### 1.1 Mathematisches Modell & Schutz-Invarianten (Clean-Room, CFA-nativ)

Ziel ist die Erkennung **ortsfester Einzelsensor-Defekte** (Hot- und
Cold-Pixel) in unregistrierten Sensor-Koordinaten **vor** Hintergrundschaetzung,
`normalized_frames`-Cache und `registration_proxy`-Erzeugung:

1. **Zeitlich gestreutes Pilot-Sampling, Median-vorgefilterte Pilot-Drift &
   Speicherbudget:**
   - Aus den `N` kalibrierten Eingangsframes (`N >= min_frames`, Default `8`)
     werden `K = min(N, max_probe_frames)` (Default `32`) deterministisch
     gleichmaessig ueber den gesamten Zeitverlauf `[0, N-1]` gewaehlte Frames
     gelesen (vorhandenes `core::sample_indices`, wie beim Linearitaets-Check
     in `runner_pipeline.cpp`). Zeitliche Spreizung maximiert den Himmelsdrift
     zwischen den Stichproben.
   - **Lokale Verschiebungskarte ohne fertige `registration_proxies`:** Da
     `build_registration_proxy` in `normalization_worker` erst *nach* der
     Defektreparatur laeuft, existieren zu diesem Zeitpunkt noch keine Proxies.
     Die Proxy-Aufloesung wird in **Sensorpixeln** festgelegt:
     `proxy_step = (min(W, H) <= 2400) ? 2 : 4` (verhindert die Skalenfalle
     einer pauschalen 4x-Verkleinerung auf der bereits 2x-reduzierten
     OSC-Gruenebene, die auf einem Seestar S50 mit `1080x1920` sonst
     `1 Proxy-px = 8 Sensor-px` und nur `45x80 px` pro Kachel ergaebe):
     - **OSC:** Auf beiden Gruen-Subebenen `G1` und `G2` wird zuerst jeweils
       ein **3x3-Medianfilter** gezogen, danach das 2x2-Superpixel-Mittel
       `0.5 * (G1 + G2)` gebildet (`proxy_step == 2`) und nur bei grossen
       Sensoren (`proxy_step == 4`) zusaetzlich 2x2-gemittelt.
     - **MONO:** Zuerst **3x3-Medianfilter** auf dem Vollbild, danach
       Box-Reduktion um `proxy_step` (`2x` bzw. `4x`).
     Der 3x3-Median vor der Phasenkorrelation ist zwingend: In sternarmen
     Feldern wuerde `cv::phaseCorrelate` sonst auf dem ortsfesten
     Hotpixel-Muster selbst bei Drift null einrasten.
     - `cv::phaseCorrelate` misst nur eine Translation. Eine Alt/Az-Rotation
       um einen Punkt im Feld hat aber nahe dem Rotationszentrum lokal keine
       Drift, am Rand grosse. Ein globaler Wert `drift_px` beschreibt das
       nicht. Deshalb wird pro aufeinanderfolgendem Pilot-Paar `(k-1, k)` die
       Translation in einem Raster von 3x3 Kacheln gemessen:
       - **Hochpass + Hanning-Fenster je Kachel:** Der 3x3-Median entfernt
         Einzel-Hotpixel, aber keine Vignettierung, Staubflecken oder
         Himmelsgradienten (alle ortsfest im Sensorraum). Jede Proxy-Kachel
         wird daher vor `cv::phaseCorrelate` hochpassgefiltert
         (`tile - GaussianBlur(tile, sigma = 8 px)`) und mit einem
         2D-Hanning-Fenster (`cv::createHanningWindow`) gewichtet; Kacheln mit
         Response unter `0.05` werden verworfen.
       - **Starre euklidische Transformation (Skala `= 1`) mit
         deterministischem robustem Inlier-Fit:** Die Verschiebungen der
         gueltigen Kacheln werden mit `proxy_step` in native
         Sensorkoordinaten skaliert. Daraus wird eine **starre
         2D-Transformation (nur Rotation + Translation, Skala fest auf
         `1.0`)** geschaetzt. OpenCV bietet dafuer keinen Schaetzer
         (`cv::estimateAffinePartial2D` schaetzt eine Aehnlichkeit *mit*
         Skala), er wird selbst geschrieben, und zwar **ohne Zufall**: Bei
         hoechstens 9 Kacheln werden alle `<= 36` Kachelpaare in fester
         Reihenfolge als 2-Punkt-Hypothese (2D-Kabsch ohne Skala) geprueft
         (Inlier-Schwelle `1.5 * proxy_step` Sensor-px; Gewinner: meiste
         Inlier, bei Gleichstand kleinste Restfehlersumme, dann kleinster
         Paarindex), danach Kabsch-Nachfit auf allen Inliern. Zufaelliges
         RANSAC-Ziehen ist verboten: Die Defektliste und damit
         `defect_map_hash` (Teil von `manifest_hash()`) muessten fuer zwei
         identische Laeufe gleich sein, sonst invalidierten sich deren Caches
         gegenseitig. Bei weniger als drei nicht-kollinearen Inlier-Kacheln
         gilt die Median-Translation der Inlier. Eine freie
         Aehnlichkeitsskala ist verboten: Schon 1-2 auf `(0,0)` eingerastete
         Ausreisser-Kacheln erzeugten sonst eine Scheinskala `!= 1` (bei 1 %
         Skalenfehler auf 6248 px > 30 px radiale Schein-Drift am Rand) und
         hoeben die Ruhezone auf stehenden Stacks faelschlich auf.
       - **Modellwahl Translation gegen starre Transformation:** Auch der
         Winkel streut: Bei 0,05–0,1 Proxy-px Messfehler je Kachel und ~2000 px
         Kachelabstand liegt der Winkelfehler bei ~1,5e-4 rad, das sind an der
         Ecke eines 6248-px-Sensors ~0,7 px; das Maximum ueber 31 Pilotframes
         kann `min_drift_px = 2` erreichen und die Ecken eines stehenden
         Stacks faelschlich in die bewegte Zone heben. Deshalb wird je Paar
         zuerst das reine Translationsmodell (Median der Inlier) gefittet;
         die Rotation wird nur uebernommen, wenn `|theta|` groesser als das
         Dreifache seiner aus den Inlier-Residuen geschaetzten Unsicherheit
         ist **und** die Restfehlersumme der Inlier um mindestens 30 % sinkt.
         Sonst gilt `theta = 0`. Gewaehltes Modell und `theta` stehen je Paar
         im Artefakt.
     - Die Transformationen werden ueber die Paare verkettet (robust gegen
       Dekohaerenz bei starker Feldrotation zwischen Frame `0` und `K-1`).
       **Direktabgleich gegen Random-Walk bei kleiner Drift:** Solange die
       verkettete Gesamtverschiebung `T_{0->k}` klein bleibt (`< 16 px` an
       allen Ecken und `< 2 deg` Rotation), wird `T_{0->k}` direkt gegen
       `proxy_0` (`(0, k)`) nachgemessen, damit sich ueber `K - 1 = 31`
       Schritte kein Schaetzrauschen ueber `min_drift_px = 2.0 px` aufsummiert.
       Wird die Grenze ueberschritten, setzt die Verkettung am **letzten direkt
       gemessenen** `T_{0->k-1}` an: `T_{0->k} = T_{k-1->k} o T_{0->k-1}`
       (nicht an einer parallel mitgefuehrten reinen Paarkette); danach wird
       nicht mehr direkt abgeglichen.
       Fuer jedes Pixel ist die lokale Verschiebung
       `d(y,x) = max_k |T_{0->k}(y,x) - (y,x)|` (Vektor der verketteten
       Transformation, Betrag, Maximum ueber die Pilotframes; bei Dithering
       ein Zufallsweg, daher Maximum und nicht Endpunkt).
     - `d(y,x)` wird nicht als Vollbild gehalten, sondern aus den `K`
       Transformationen bei Bedarf ausgewertet. Im Artefakt stehen die
       Transformationen, Inlier-Zahlen, `proxy_step`, `d_min`, `d_max` und der
       Anteil der Sensorflaeche mit `d < min_drift_px`.
   - **Speicherbegrenzung fuer grosse Sensoren:** `K = 32` volle `float32`-
     Residuenkarten gleichzeitig im RAM belegten bei 26 MP (IMX571) ~3,3 GiB
     und bei 61 MP (IMX455) ~7,8 GiB. `r_k` und `sigma_par,k` werden frameweise
     berechnet (jeweils nur ein Vollbild im RAM), die normierten Exzesse
     `z_k` als `int16_t`-Festkommapuffer gehalten (Skala `1/64 sigma`,
     Dynamik `+-512 sigma`; 61 MP x 32 = 3,9 GiB). Passt dieser `int16_t`-Puffer
     nicht in `runtime_limits.memory_budget` (in `tile_compile.yaml` `16384` MiB,
     der Default der Struktur aber `512` MiB), wird in zwei Phasen gearbeitet:
     1. **Vorlauf mit `O(1)`-IEEE-754-Radix-MAD (`K` Datei-Reads, solange ein
        Einzelbild ins Budget passt):** Liest jedes der `K` Pilotframes
        sequentiell, haelt jeweils nur `prev_proxy` und `curr_proxy`
        (`< 8 MiB`) sowie das aktuelle Einzelbild `I_k` im RAM (selbst bei
        61 MP sind `244 MiB < 512 MiB` Struktur-Default, solange `r_k` **nicht**
        als zweites 244-MiB-Vollbild allokiert, sondern zeilenweise on-the-fly
        gebildet wird; nur falls ein einzelnes `I_k` das Budget sprengt, wird
        ueber einen 5-Zeilen-Ringpuffer per `read_fits_rows_float` gestreamt)
        und bestimmt sowohl `T_{0->k}` als auch das bit-exakte `sigma_par,k(p)`.
        **Exaktes Median/MAD in konstantem Speicher (`<= 2 MiB`) ueber ein
        2x16-Bit-IEEE-754-Radix-Histogramm:** Ein lineares Wertebereichs-
        Histogramm braeuchte einen `min/max`-Vorlauf und wuerde durch einen
        einzigen extremen Ausreisser (`1e8`) so weit aufgespreizt, dass > 99,9 %
        aller Pixel in einem einzigen Bin landeten und Stufe 2 doch ~244 MiB
        allokierte. Stattdessen wird jedes endliche `float32` nach Kanonisierung
        von `-0.0f -> +0.0f` ueber sein `uint32_t`-Bitmuster ordnungserhaltend
        abgebildet (`key = bits ^ ((bits >> 31) ? 0xFFFFFFFFu : 0x80000000u)`):
        Stufe 1 zaehlt die oberen 16 Bits `key >> 16` (`uint32_t[65536]` =
        `256 KiB` je Paritaet), Stufe 2 zaehlt im zweiten In-RAM-Zeilensweep
        die unteren 16 Bits `key & 0xFFFFu` nur fuer den (bzw. bei geradem `n`
        an einer Bin-Grenze die hoechstens zwei) Gewinner-`hi16`-Buckets
        (`<= 512 KiB`). Das liefert erst `med = median(r_k)` und danach auf
        dieselbe Weise `MAD = median(|r_k - med|)` **bit-exakt** wie
        `std::nth_element`, ohne `min/max`-Pass und mit strikt konstantem
        Speicher selbst bei beliebigen Ausreissern oder 100 % gleichen Werten.
        Der Vollpuffer-Lauf nutzt exakt dieselbe Funktion.
        *Speicher und Aufwand:* Je Bayer-Paritaet ein Histogramm (4 bei OSC):
        Stufe 1 `4 x 256 KiB = 1 MiB`; die Zaehler der Stufe 1 werden nach der
        Wahl der Gewinner-Buckets (nur deren kumulierte Unterzaehlung bleibt)
        freigegeben, Stufe 2 belegt hoechstens `4 x 2 x 256 KiB = 2 MiB`;
        Spitze also `<= 2 MiB`. Median und MAD brauchen zusammen **vier**
        Zeilensweeps ueber `I_k` (je zwei Stufen; Stufe 1 des MAD braucht
        das exakte `med`), jeder mit neu gebildetem `m_same`. Das kostet nur
        Rechenzeit, keinen zusaetzlichen Speicher oder Datei-Read, solange
        `I_k` im RAM liegt; im 5-Zeilen-Ringpuffer-Fall sind es vier Reads je
        Pilotframe.
     2. **Streifen-Pass mit Zeilenleser (bit-gleich zum Vollpuffer-Lauf):**
        `fits_io.cpp` liest heute nur ganze Bilder (`fits_read_pix` ab Zeile 1).
        Neu: `io::read_fits_rows_float(path, row0, rows)` ueber
        `move_to_first_image_hdu` (unterstuetzt auch kachelkomprimierte
        `.fit.fz` mit `ZNAXIS1`/`ZNAXIS2`) und `fits_read_pix` mit
        `fpixel = {1, row0 + 1, 1}`. Fuer exakte Bit-Gleichheit zum
        Vollpuffer-Lauf und geringe `.fit.fz`-Entpackkosten gilt:
        - `row0` und die Streifenhoehe sind **geradzahlig** und `>= 128` Zeilen
          (ausser am unteren Bildrand); die Bayer-Paritaet nutzt stets die
          globale Sensorzeile `y_abs = row0 + y_local`.
        - Innere Streifengrenzen lesen `2` Halo-Zeilen oben/unten fuer `m_same`;
          echte Bildraender (`row0 == 0` bzw. `row0 + rows == H`) lesen `0`
          Halo-Zeilen ueber den Rand hinaus, sodass am Bildrand exakt dieselben
          3 bzw. 5 Nachbarn gleicher Paritaet eingehen wie im Vollbildlauf.
        - `z_k` wird vor der zeitlichen Medianbildung und Vorzeichenzaehlung
          identisch auf `int16_t` (`round(clamp(z_k * 64.0f, -32767.0f, 32767.0f))`)
          quantisiert.
2. **Bayer-paritaetstreues lokales Residuum & PRNU-feste Normierung:**
   - **OSC:** Wie in `cosmetic_correction_cfa` wird pro Pixel `(y, x)` der
     Median `m_same` der bis zu 8 Nachbarn gleicher Bayer-Paritaet
     (`dy, dx in {-2, 0, 2} \ {(0,0)}`) gebildet; Residuum
     `r_k(y,x) = I_k(y,x) - m_same`. Die Einzelbild-Rauschskala `sigma_par,k(p)`
     wird robust ueber `1.4826 * MAD(r_k)` je Bayer-Subebene `p` bestimmt.
   - **MONO:** Direkte 3x3-Ringnachbarschaft
     (`dy, dx in {-1, 0, 1} \ {(0,0)}`).
   - **Normierter Einzelbild-Exzess:**
     `z_k(y,x) = r_k(y,x) / max(sigma_par,k(p), eps)` mit der Bayer-Subebene
     `p` von `(y,x)`. Damit sind Exzesse verschiedener Paritaeten und Frames in
     Einheiten ihres eigenen Rauschens vergleichbar; Kanalgewinne und
     Transparenzschwankungen fallen heraus.
   - **Zeitlicher Median & empirische Paritaets-Normierung (`z_score`):**
     Zuerst wird `z_med(y,x) = median_k z_k(y,x)` ueber die `K` Pilotframes
     gebildet. Fuer rein weisses unkorreliertes Rauschen liegt dessen Streuung
     bei `sigma_theo = 1.2533 / sqrt(K)` (`~0.2216` bei `K = 32`), sodass
     kohaerente Warmpixel ab `~1.0-1.5 sigma` pro Frame klar hervortreten
     (ein `1.5 sigma`-Warmpixel feuert in keinem Einzelframe ueber `3.8 sigma`,
     erreicht bei `N = 200` im Stack aber `~21 sigma` Walking Noise).
     Da ungekuehlte Sensoren ohne Darks jedoch PRNU und schwache
     Dunkelstrom-Inhomogenitaet aufweisen, wird die tatsaechliche Streuung von
     `z_med` je Bayer-Paritaet `p` empirisch gegengeprueft:
     `sigma_med(p) = max(1.2533 / sqrt(K), 1.4826 * MAD_p(z_med))` und
     `z_score(y,x) = (z_med(y,x) - med_p(z_med)) / sigma_med(p)`.
     Auf sauberem Himmel gilt `sigma_med(p) ~= 1.2533 / sqrt(K)` (`1.5 sigma`
     entspricht `z_score ~= 6.8 >= 3.8`); bei starker PRNU verhindert die
     empirische MAD-Untergrenze, dass tausende normale Sensorpixel das
     Kandidaten-Cap fluten. Driftende Sterne wandern durch den Pixel und fallen
     im zeitlichen Median heraus.
3. **Sternschutz ueber Bewegung statt ueber Form:**
   Bei exakt nachgefuehrten Montierungen ohne Dithering — ebenso wie **nahe
   dem Rotationszentrum** einer Alt/Az-Aufnahme trotz grosser Randdrift —
   stehen echte, stark undersampelte Sterne ueber > 60 % der Frames auf
   demselben Pixel. Dort lassen sie sich ueber die Form allein **nicht**
   zuverlaessig von warmen Pixeln trennen. Nachgerechnet fuer
   pixelintegrierte PSFs (Spanne Gauss bis Moffat `beta = 2.5`):

   | FWHM | Zentrum / 3x3-Nachbar | Zentrum / `r=2`-Nachbar gleicher Paritaet |
   |---|---|---|
   | 1,0 px | 4,3 – 6,4 | 51 – 3700 |
   | 1,4 px | 2,7 – 3,1 | 17 – 103 |
   | 1,6 px | 2,3 – 2,5 | 12 – 40 |

   Ein Halo-Test mit Schwelle `16` (Revision 3, Stufe B) schuetzt erst ab
   etwa FWHM 1,6 mit Moffat-Fluegeln, also dort, wo die 3x3-Isolation schon
   allein schuetzt; im Zielbereich FWHM 1,0–1,4 greift er nicht. Ein
   schwacher Stern mit `5 sigma` im Zentrum hat bei `r = 2` nur etwa
   `0,1 sigma` Halo, das ist nicht messbar. Ein weisser Stern mit FWHM 1,0
   ueberschreitet auch `4.0`. Stufe B entfaellt deshalb; der Schutz laeuft
   ueber die lokale Verschiebung `d(y,x)` aus Punkt 1:
   - **Ruhezone (`d(y,x) < min_drift_px`, Default `2.0`):** **Keine**
     Hot-Erkennung. Dort entsteht kein Walking Noise, der Nutzen ist klein,
     ein Fehlalarm zerstoert einen Sternkern; ein verbleibendes Hotpixel bleibt
     ein einzelnes Pixel an fester Stelle. Cold-Erkennung (Punkt unten) bleibt
     aktiv, weil ein Stern keinen negativen Exzess erzeugt. *(Keine
     Dark-Master-Sonderregel in `NORMALIZATION`: In `runner_pipeline.cpp`
     schreibt `SCAN_INPUT` bereits dark-subtrahierte `outputs/calibrated/cal_*.fit`
     und verwirft den Master vor `NORMALIZATION`; im `preprocess`-Pfad erzeugt
     Auto-Dark sogar frame-spezifische Dark-Mittel. Der konstante Dunkelstrom
     linearer Hotpixel ist in `cal_*.fit` bereits abgezogen, ueberkorrigierte
     Sites erscheinen als Cold-Pixel und werden ohnehin erfasst.)*
   - **Bewegte Zone (`d(y,x) >= min_drift_px`):** Sterne wandern durch den
     Pixel und fallen im zeitlichen Median heraus. Als Restschutz gegen
     Sterne, die nur kurz durchlaufen oder bei kleiner Drift den Median noch
     tragen, gilt die **3x3-Cross-Parity-Isolation** gegen den staerksten der
     acht direkten `r=1`-Nachbarn (= zweitstaerkstes Pixel im 3x3-Fenster),
     ganz in `z_score`-Einheiten (jeder Nachbar mit Median und `sigma_med`
     seiner eigenen Paritaet bereinigt), mit der Untergrenze
     `floor = sigma_thr / isolation_ratio`:
     `z_score(y,x) / max(max_{(dy,dx) in [-1,1]^2 \ {(0,0)}} z_score(y+dy, x+dx), floor) >= isolation_ratio`
     mit `isolation_ratio = isolation_ratio_min` (Default `4.0`).
     *Warum diese Untergrenze:* Mit `sigma_med(p)` als Untergrenze
     (Revision 5) und `z_med` im Zaehler haette ein Hotpixel genau an der
     Schwelle (`z ~= 3,8 sigma_med`) bei sauberen Nachbarn das Verhaeltnis
     `3,8 < 4,0` und fiele durch; die wirksame Schwelle laege still bei
     `4 sigma` bzw. im Uebergangsband bei `8 sigma`. Mit
     `floor = sigma_thr / isolation_ratio` besteht ein Kandidat an der
     Schwelle mit sauberen Nachbarn genau, und `sigma_thr` bleibt die
     tatsaechliche Erkennungsschwelle in allen Zonen; ein starker Nachbar
     wirkt weiterhin wie vorgesehen. Zaehler und Entscheidung (Punkt 4)
     verwenden dieselbe Groesse `z_score`. Hotpixel mit 10–20 %
     Uebersprechen auf die vier direkten Nachbarn erreichen 5–10 und
     bestehen den Test.
   - **Uebergangsband (`min_drift_px <= d < 2 * min_drift_px`):** Dort
     tragen langsam wandernde Sterne den Median noch teilweise; es gilt
     derselbe Test mit `isolation_ratio = isolation_ratio_slow_drift`
     (Default `8.0`, Untergrenze entsprechend `sigma_thr / 8.0`).
   - Im Artefakt: Anteil der Sensorflaeche je Zone und die Zahl der
     Kandidaten, die in der Ruhezone verworfen wurden.
   - **Cold-Pixel:** `z_score(y,x) <= -sigma_thr` und **kein** Staub-Cluster.
     Ein Staub-Cluster liegt vor, wenn im 5x5-Fenster um `(y,x)` mindestens
     drei weitere Pixel `z_score < -0.5 * sigma_thr` erfuellen
     (zusammenhaengender dunkler Fleck statt Einzelsite).
4. **Entscheidung, Persistenz-Schutz & abgestuftes Veto:**
   - Ein Pixel `(y,x)` wird in die statische Defektmaske `M_defect`
     aufgenommen, wenn `|z_score(y,x)| >= sigma_thr` (Default `3.8`) **und**
     die Schutztests aus Punkt 3 bestehen **und** das Vorzeichen des Einzelbild-
     Exzesses `z_k(y,x)` in mindestens `ceil(min_presence_fraction * K)` der
     Pilotframes mit `z_med(y,x)` uebereinstimmt (Default `0.60`; verhindert,
     dass wenige extreme kosmische Treffer oder Satelliten den Median ziehen).
   - **Abgestuftes Veto:** Ueberschreitet die Kandidatenzahl den Anteil
     `max_defect_fraction` (Default `0.005` = 0,5 % aller Sensorpixel), werden
     nur die nach `|z_score|` staerksten Kandidaten bis zu dieser Obergrenze
     repariert (`status = "capped"`, Runner-Warning mit Kandidatenzahl).
     Ungekuehlte Sensoren ohne Darks (Seestar/DWARF in warmen Naechten)
     ueberschreiten 0,5 % leicht; ein Alles-oder-nichts-Veto verwuerfe den Pass
     genau dort, wo er am meisten bringt.
   - **Fail-Closed bleibt fuer Flaechenschaeden:** Liegen mehr als
     `max_defect_density` (Default `0.25`) der Pixel eines 32x32-Blocks in der
     Kandidatenliste, oder ueberschreitet die Kandidatenzahl
     `4 * max_defect_fraction`, wird der Pass komplett verworfen
     (`status = "vetoed_excessive_candidates"`): Das deutet auf einen defekten
     Kalibrationsmaster, nicht auf Einzeldefekte. Zeilen- und Spaltendefekte
     sind nicht Gegenstand dieses Plans; der Dichtetest verhindert flaechige
     Fehlreparaturen.
5. **In-Memory-Reparatur ohne zweiten Cache-Schreiblauf:**
   `M_defect` wird als kompakte sortierte Koordinatenliste
   `std::vector<StaticDefectPixel>` im Speicher (und in `PhaseMetricsContext`)
   gehalten. Der Ersatzwert ist der paritaetstreue Nachbarmedian `m_same`
   **ohne** andere Pixel aus `M_defect` (sonst repariert sich ein Defekt-Paar
   mit sich selbst); hat ein Pixel keinen gueltigen Nachbarn, bleibt er
   unveraendert und wird gezaehlt. Bauorte:
   - `runner_phase_metrics.cpp`: einmaliger Pilot-Scan vor Start der
     `normalization_worker`, In-Memory-Reparatur jedes Frames **vor**
     Hintergrundschaetzung, `store_normalized` und `build_registration_proxy`,
     sowie identisch in `load_or_build_normalized` (zweiter Bauort
     normalisierter Frames bei Cache-Miss).
   - `runner_phase_preprocess_pipeline.cpp`:
     1. In `CFA_CHANNEL_PREP` **muss** `shim_cfg.stacking.static_defect_map =
        cfg.stacking.static_defect_map` gesetzt werden, damit der dortige
        Aufruf von `run_phase_channel_split_normalization_global_metrics` die
        Defektkarte einmalig baut, die Artefakte schreibt und bereits
        reparierte Frames in `cache/normalized_frames` ablegt.
     2. In `load_proxy` und `prewarp_frame` wird `apply_static_defect_map_inplace`
        mit `metrics_ctx.static_defect_map` **nur** im Cache-Miss-Fallback
        (`read_fits_pixels_float` + `apply_normalization_inplace`) vor
        `per_frame_cosmetic_correction` / `warp_affine_frame` aufgerufen;
        Treffer aus `try_load_normalized` sind bereits repariert.
   *Nebeneffekt:* Heisse Pixel verschwinden auch aus `registration_proxy`, was
   Fehl-Registrierungen auf Hotpixeln in sternarmen Feldern verhindert.
   **Persistenz:** `artifacts/static_defect_map.json` (Status, `K`, die
   verketteten Pilot-Transformationen, `d_min`/`d_max`, Flaechenanteil je
   Zone, in der Ruhezone verworfene Kandidaten, `sigma_med` je Paritaet, Hot-/Cold-Anzahl,
   Kandidatenzahl, Veto-/Cap-Grund, `defect_map_hash`) und
   `artifacts/static_defect_map.bin` (sortierte Koordinaten mit Typ und
   `z_score`) fuer Reproduzierbarkeit, Resume und Report.
6. **Cache-Identitaet & Resume-Vertrag (blockierend fuer Teil 1):**
   - `defect_map_hash` (SHA-256 ueber die kanonische wirksame
     `StaticDefectMapConfig` und die sortierte Koordinatenliste; leer bei
     `enabled: false`) wird in `RegistrationSamplingPlan` und in `context()`
     des Normalized-Cache (`normalized_source_cache.cpp`) aufgenommen. Bei
     `enabled: false` (leerem Hash) fehlt der Schluessel im JSON, damit
     bestehende Manifeste, `manifest_hash()` und `plan_hash`-Werte
     bit-identisch bleiben (gleiches Muster wie `source_quality_cache_hash` im
     v2-Plan). Bei `enabled: true` invalidiert ein geaenderter `defect_map_hash`
     automatisch `manifest_hash()`, den Source-Quality-Map-Cache und den
     v2-Store.
   - **Expliziter Resume-Guard gegen `"stacking"`-Freigabe:** Da
     `resume_forward_drizzle_command` das alte `RegistrationSamplingPlan` von
     Platte liest und `"stacking"` bisher in
     `allowed_reconstruction_resume_sections()` freigegeben ist, muss in
     `runner_forward_drizzle.cpp` **sowohl** in `validate_provenance()`
     (`GLOBAL_QUALITY` / `FORWARD_DRIZZLE`) **als auch** in
     `resume_downstream_command()` (`ASTROMETRY` / `BGE` / `PCC` / `HMS`) vor
     dem allgemeinen Section-Diff geprueft werden, ob
     `orig.stacking.static_defect_map == cfg.stacking.static_defect_map` gilt
     (und bei `GLOBAL_QUALITY`/`FORWARD_DRIZZLE` zusaetzlich, ob der im
     Manifest gespeicherte `defect_map_hash` zur Konfiguration passt). Bei
     Abweichung bricht der Resume deterministisch mit
     `STATIC_DEFECT_MAP_REQUIRES_NORMALIZATION` ab und nennt einen neuen Lauf
     ab `NORMALIZATION` als erforderlichen Einstiegspunkt.
   - `Config::to_yaml()` **muss** `stacking.static_defect_map` vollstaendig
     serialisieren, weil `config_sections()` die Resume-Diffs ueber
     `cfg.to_yaml()` bildet.

### 1.2 Betroffene Dateien (Teil 1)

- **Header & Implementierung:**
  - Neu: `tile_compile_cpp/include/tile_compile/image/static_defect_map.hpp`
    & `src/image/static_defect_map.cpp` (`build_static_defect_map(...)`,
    `apply_static_defect_map_inplace(...)`, `StaticDefectPixel`,
    `StaticDefectStats`).
  - `tile_compile_cpp/include/tile_compile/io/fits_io.hpp` &
    `src/io/fits_io.cpp`: `io::read_fits_rows_float(path, row0, rows)` fuer
    den speicherbegrenzten Pilot-Streifen-Pass.
- **Pipeline-Einbindung, Cache & Resume:**
  - `tile_compile_cpp/apps/runner_phase_metrics.hpp` &
    `apps/runner_phase_metrics.cpp`: Pilot-Scan + Median-vorgefilterte
    Pilot-Drift vor `normalization_worker`, Ablage in `PhaseMetricsContext`,
    In-Memory-Anwendung pro Frame (auch in `load_or_build_normalized`),
    Persistierung von `artifacts/static_defect_map.json` und `.bin`.
  - `tile_compile_cpp/include/tile_compile/registration/registration_sampling_plan.hpp`,
    `src/registration/registration_sampling_plan.cpp`,
    `src/reconstruction/normalized_source_cache.cpp` &
    `apps/runner_forward_drizzle.cpp`: optionales `defect_map_hash` im
    Sampling-Plan/Cache-Kontext; expliziter
    `STATIC_DEFECT_MAP_REQUIRES_NORMALIZATION`-Guard in `validate_provenance()`
    und `resume_downstream_command()`.
  - `tile_compile_cpp/apps/runner_phase_preprocess_pipeline.cpp` &
    `apps/runner_preprocess.cpp`: Spiegelung in `shim_cfg` fuer
    `CFA_CHANNEL_PREP` sowie Anwendung im Cache-Miss-Rohzweig von `load_proxy`
    und `prewarp_frame`.
  - *Optionaler Zusatz-Fix (separat entscheidbar):* Die Beschraenkung von
    `per_frame_cosmetic_correction` auf `preprocess` in der Konfigurationsreferenz
    explizit klarstellen (oder fuer kosmische Einzeltreffer optional auch in
    `NORMALIZATION` anbieten).

### 1.3 Umsetzungsstand Teil 1 (2026-12-16) und Abweichungen vom Modell

Teil 1 ist umgesetzt (Dateien wie in 1.2, Tests in
`tile_compile_cpp/tests/test_static_defect_map.cpp`). Abweichungen und
Praezisierungen, die sich aus den synthetischen Tests ergaben:

1. **Rauschzuschlag im Isolationstest:** `z / max(nbmax - 2.0, thr/ratio) >= ratio`
   (`kIsolationNoiseAllowance = 2.0`). Ohne den Zuschlag fielen schwache
   Warmpixel (z knapp ueber der Schwelle) in rund 30 % der Faelle durch, weil
   das Rauschen der Nachbarn allein `nbmax > z/4` erzeugt.
2. **Antwortschwelle der Phasenkorrelation:** statt fest `0.05` jetzt
   `max(0.12, 26/sqrt(Kachelflaeche))`. Gemessen: Rauschkacheln erreichen bei
   64x64 bis 0.30, Sternkacheln >= 0.75.
3. **Konsistenzregel der Kachelanpassung:** ein Modell gilt nur mit
   mindestens 2 Inlier-Kacheln und mindestens der Haelfte der gueltigen
   Kacheln; sonst ist der Frame unvermessen (Identitaet). Damit liefern
   unterabgetastete Sterne (FWHM <= 1.4 px), die der 3x3-Median im
   Drift-Proxy entfernt, keine Scheindrift (vorher bis 117 px), sondern die
   Ruhezone: keine Hotpixel-Suche, also kein Sternverlust.
4. **Re-Anker und erzwungene Rotation:** gemessen wird gegen den Anker, solange
   die Bewegung an den Ecken < 16 px und < 2 Grad bleibt; sonst wird das Paar
   (k-1, k) verkettet und k wird neuer Anker. Ist einmal eine Rotation
   gesichert, wird fuer alle Folgeframes starr angepasst (sonst
   unterschaetzte Rotation bei grossem Feld).
5. **Streifenpass vereinheitlicht:** derselbe Code fuer Voll- und
   Streifenlauf (ein Streifen, wenn alles ins Budget passt); kein
   Ringpuffer-Streaming einzelner Frames. Ein Frame, der allein das Budget
   sprengt, ergibt `skipped_memory_budget`.
6. **Statistik von `z_med` ueber ein Ganzzahl-Histogramm** (Einheit 1/128)
   statt Radix ueber Fliesskomma; bitgleich reproduzierbar, gleicher
   Median/MAD auf dem quantisierten Gitter.
7. **Testziele:** Wiederfindung >= 95 % (nicht 100 %) in Szenen mit 60
   Sternen; Positionen direkt an Sternspuren scheitern absichtlich am
   Isolations- bzw. Staubtest.

## Teil 2: Support-/n_eff-gestuetzte Unterdeckungsbehandlung (`luma_denoise` & `hypermetric_stretch`)

### 2.1 Architekturentscheidung (Variante B + 2a als Primaerpfad, 2b optional)

Die offene Wahl aus Revision 2 zwischen einer Nach-Stretch-Daempfung in HMS
(2b) und einer Deckungs-Rauschskala im linearen `luma_denoise` (Variante B)
laesst sich anhand von Commit `863b5986` eindeutig entscheiden:

- **Ursache der `863b5986`-Regression bei `luma_denoise.wavelet.local_noise`:**
  Die Commit-Nachricht sagt: "The quieter regions, most of the sky, are
  smoothed less with it" (IC434 Himmelsrauschen `0,0015 -> 0,0017`, Nebel-SNR
  `11,6 -> 9,9`; M42 `34,0 -> 33,7`). `local_noise_scale()`
  (`src/reconstruction/luma_denoise.cpp`) teilt die 64-px-Block-Streuung durch
  das bildweite robuste Sigma und klemmt auf `[0.25, 4]`. Bei einer Normierung
  auf einen Median liegt **von Konstruktion her** etwa die Haelfte der Bloecke
  unter `1.0`; diese Bloecke werden schwaecher geglaettet als im Modus
  `"global"`. Das gilt unabhaengig davon, ob die Raender verrauscht sind.
- **Aufloesung durch `effective_support` mit harter Garantie:**
  1. Die Rauschskala kommt aus der bekannten Deckung, mit einer Totzone:
     `s(y,x) = clamp(sqrt(u_full / max(u(y,x), 1.0e-3f)), 1.0, 4.0)` mit
     `u_full = 0.85` (§2.2.2). Fuer `u >= u_full` gilt exakt `s = 1`.
     *Korrektur gegenueber Revision 3:* Dort stand
     `clamp(1/sqrt(u), 1, 4)` mit `N_ref = P90(n_eff)` und die Aussage,
     dann gelte in `>= 90 %` des Ueberlapps exakt `1.0`. Das ist falsch
     herum: Bei Normierung auf P90 liegen 90 % der Pixel **unter** `u = 1`
     und bekaemen eine Skala zwischen `1.0` und `1.085`.
  2. Alle bildweiten Referenzschwellen in `luma_denoise` (`sigma_n` je
     Wavelet-Ebene, `sigma_noise` im Bilateral-Filter, `p` in
     `structure_protection` sowie `s_loc`/`level` bei
     `star_protection.local_background_px > 0`) werden **vor** Anwendung von
     `s(y,x)` exakt wie im Modus `"global"` bestimmt (gleiche `protect_global`-
     basierte `noise_mask_global`, unskaliertes `mag_raw`; diese drei Namen
     gibt es im Code noch nicht, sie werden mit dieser Aenderung eingefuehrt
     und bezeichnen die heute schon berechneten Zwischengroessen vor der
     Skalierung). Eine Messung nur
     auf dem Kern (Revision 3) senkte die Schwelle gegenueber dem heutigen
     Default, und eine Neuberechnung von `p` bzw. `noise_mask` *nach* der
     Rand-Skalierung (Revision 4) verschob `p` und `sigma_n` durch die neu in
     `noise_mask` aufgenommenen Randpixel global in den Kern hinein.
  3. Ergebnis (praezise Invarianzgarantie):
     - Bei homogenem Stack (`u >= u_full` ueberall, also `s == 1` ueberall) ist
       das gesamte Ausgangsbild **bit-identisch** zu `noise_source: "global"`.
     - Bei inhomogenem Stack (`u < u_full` am Rand) sind alle Pixel im
       **inneren Kern** (`u >= u_full` mit Abstand groesser als die
       Saumbreite `guard_band_px` zur `u < u_full`-Kontur) **bit-identisch** zu
       `noise_source: "global"`, waehrend unterdeckte Rotations-/Mosaikraender
       im linearen Raum vor BGE, PCC und HMS mit `s` staerker geschwellt (und
       in `structure_protection` nicht mehr faelschlich geschuetzt) werden.
       Die Garantie haengt **nicht** mehr an einer gleichen
       `sharpness_guard`-Stufe; der Guard ist dafuer geteilt (§2.2.3).
     - **Saumbreite `guard_band_px` (exakter Nach-`s`-Traeger in `CV_32F`):**
       Nur Operatoren, die **nach** der Division durch `s(y,x)` raeumlich
       spreizen, tragen zur Saumbreite bei (Vorfaltungen wie die morphologische
       Oeffnung `star_local_background` mit Radius `r`, der Gradienten-Blur
       `y_grad` mit `sigma = 0.5` sowie `extended_source_protection` liegen
       *vor* bzw. ausserhalb der `s`-Division und verbreitern den Saum nicht).
       Fuer `CV_32F` bestimmt OpenCV bei `cv::GaussianBlur(..., cv::Size(0,0),
       sigma)` die Kernelgroesse als `cvRound(sigma * 4 * 2 + 1) | 1`; der
       Halbradius ist also
       `gauss_half(sigma) = ((cvRound(8.0 * sigma + 1.0) | 1) - 1) / 2`,
       **nicht** `cvRound(4.0 * sigma)`: Bei `dilate_px = 4, 7, 10, ...`
       (`sigma = dilate_px / 3` mit Rest 1/3) liegt `cvRound(4 * sigma)` um 1 px
       zu niedrig (nachgemessen mit `cv::GaussianBlur`: `dilate_px = 4` ->
       Halbradius 6 statt 5; beim Default `8` stimmen beide mit 11 ueberein).
       `gauss_half` wird als gemeinsamer Helfer neben dem Aufruf gefuehrt,
       nicht als zweite Formel.
       In `star_protection` (`local_background_px > 0`) wird `stars` vor
       Dilatation und Feather auf allen Pixeln mit `s == 1` aus
       `stars_global` wiederhergestellt. `stars_global` ist dabei die Maske
       des Global-Laufs **nach** `fill_small_holes` (nicht der rohe
       Schwellen-Schnitt davor, sonst fehlten im Kern die Loecher, die der
       Modus `"global"` fuellt). Damit kann `fill_small_holes` keine
       nichtlokalen Loch-Komponenten (Flaeche bis `(6r + 1)^2`) vom Rand in den
       Kern kippen.
       **Zusammensetzung `max`, nicht Summe:** Die Wavelet-Stufe haengt nur
       ueber die pixelweisen Gewinne von `s` ab (Zerlegung und `sigma_n` sind
       `s`-frei), der Bilateral-Eingang unterscheidet sich also nur auf
       `s > 1` und spreizt das um `bilateral_px`; `protect` geht nur pixelweise
       in `amount_map` ein und spreizt um `protect_px`. Beide Wege enden im
       selben pixelweisen Blend. Die exakte Saumbreite ist daher
       `guard_band_px = max(protect_px, bilateral_px)`
       mit
       `protect_px = (star_branch_px > 0 || struct_branch_px > 0) ? max(star_branch_px, struct_branch_px) + gauss_half(1.0) : 0`
       (der abschliessende Anti-Alias-Blur `sigma = 1.0`, `gauss_half = 4`),
       `star_branch_px = (star_protection.enabled && local_background_px > 0) ? (dilate_px + gauss_half(max(1.0f, dilate_px / 3.0f))) : 0`,
       `struct_branch_px = structure_protection.enabled ? gauss_half(2.0) : 0`
       (`= 8`) und
       `bilateral_px = bilateral.enabled ? max(1, cvRound(1.5 * sigma_spatial)) : 0`
       (OpenCV-Radius fuer `d <= 0`, nachgemessen: 2 px bei `1.2` und `1.5`).
       Der Wert wird aus der wirksamen Konfiguration berechnet, in
       `artifacts/luma_denoise.json` als `guard_band_px` ausgegeben, und der
       Invarianz-Test prueft Bit-Identitaet exakt ausserhalb dieses Abstands
       (und, als Gegenprobe der Exaktheit, dass innerhalb des Abstands
       mindestens ein Pixel abweicht).

**Gestufte Festlegung fuer Teil 2:**
- **Stufe 3A (Primaerpfad — verbindlich zuerst umzusetzen):**
  1. Erzeugung von `outputs/effective_support.fits` aus dem nativen v2-Store
     (§2.2.1),
  2. Deckungsgesteuerte lineare Rauschskala in `luma_denoise`
     (`wavelet.noise_source: "global" | "image" | "effective_support"`, §2.2.3),
  3. Rauschabhaengiges Detail-Schrumpfen `local_noise_shrink` in
     `hypermetric_stretch.local_contrast` (2a, §2.2.4).
- **Stufe 3B (Optionale Nachruest-Stufe 2b — `hypermetric_stretch.support_gate`):**
  Wird **nur** dann nachgezogen, wenn die Verifikation von Stufe 3A an realen
  Rotations-/Mosaik-Stacks (IC434a, gedrehtes M42) zeigt, dass oberhalb der
  Wavelet-Skalen (`levels = 3..4`) grobskaliges Niederfrequenz-Mottling (`> 8 px`)
  an extrem duennen Rotationskanten (`n_eff < 5`) sichtbar bleibt oder eine
  reine HMS-Daempfung ohne aktives `luma_denoise` (bzw. bei `--from-phase HMS`)
  gebraucht wird. Die vollstaendige, randartefaktfreie Spezifikation fuer 3B
  ist in §2.2.5 festgehalten.

### 2.2 Mathematisches Modell & Resume-Vertrag

1. **Kanonische Datenquelle + Fallback-Kaskade (`effective_support.fits`):**
   - **Native Rastersemantik des `forward_drizzle_v2`-Stores (Korrektur
     gegenueber Revision 2):** Der v2-Store (`band-%04d.profiles.bin` und
     `band-%04d.bin`) speichert seine Ergebnisse durch den Gate-2-Fold
     (`fold_native_pixel_v2` / `forward_drizzle_v2_fold_profile_candidate`)
     **bereits auf dem nativen Ausgaberaster (`native_width x native_height`,
     `output_scale == 1`)**; `output_scale != 1` wird in
     `make_forward_drizzle_v2_run_plan` abgewiesen. Die Intra-Frame-Korrelation
     benachbarter Subpixel aus `internal_scale = 2` ist dort bereits exakt pro
     Frame ueber `B_f = sum_j area_j * B_{f,j}` und `n_eff = B_out^2 / B2_out`
     eingefaltet. Beim Auslesen des v2-Stores darf daher **keine** weitere
     2x2-Subpixel-Mittelung stattfinden.
   - **Festgelegte `n_eff`-Semantik:** Massgeblich ist das `n_eff` des
     **uniform**-Profils (`ForwardDrizzleV2ProfileResult::uniform.n_eff`; falls
     ein Store ohne Profile vorliegt, das identisch definierte
     `ForwardDrizzleV2PixelResult::n_eff` aus `band-%04d.bin`). Es misst die
     Deckung durch clip-akzeptierte Samples unabhaengig von den
     Qualitaetsexponenten der Multiband-Profile. Pro Ausgabepixel `(y,x)` wird
     das Kanal-Minimum `min_c n_eff,c(y,x)` ueber alle aktiven Kanaele gesetzt,
     ausserhalb von `canvas_mask` (`support == 0`) exakt `0.0f`.
   - **Einmalige Extraktion ohne zweiten Store-Leselauf:** Waehrend `MULTIBAND`
     in `runner_forward_drizzle.cpp` decodiert `fuse_multiband_v2_store_to_image`
     ohnehin alle Baender des v2-Stores sequentiell; die `w x h`-Float32-Ebene
     wird dort direkt mitgefuehrt bzw. in `write_forward_downstream_inputs`
     atomar als `outputs/effective_support.fits` ausgeschrieben und optional in
     `artifacts/forward_downstream_inputs.json` vermerkt.
   - **Resume auf bestehenden Runs:** Fehlt `outputs/effective_support.fits`
     beim Einstieg in `runner_downstream` (`resume --from-phase
     ASTROMETRY|BGE|PCC|HMS`), prueft ein streifenweiser Band-Reader-Helper, ob
     `artifacts/forward_drizzle_v2` gueltig veroeffentlicht ist, leitet die
     Karte bandweise (ohne Voll-Store im RAM) daraus ab und schreibt
     `outputs/effective_support.fits` atomar nach.
   - **Bildbasierter Fallback (nur `preprocess` Raw-Stack oder nicht lesbarer
     Store):** Lokale Himmelsrauschskala `S_sky(y,x)` ueber `sky_noise_scale`
     (64-px-Block-MAD auf Himmelspixeln `<= med + 3*sigma`, geklemmt auf
     `[0.25, 4]`). **Referenz ist der Median, nicht P90:**
     `u(y,x) = clamp((S_med / S_sky(y,x))^2, 0, 1)` mit `S_med` = Median von
     `S_sky` ueber die Himmelspixel in `common_overlap_mask`, danach dieselbe
     Totzone und Glaettung wie fuer die Store-Karte. Begruendung: `n_eff = 1/S^2`
     mit P90-Referenz entspraeche einer Referenz auf P10 des Rauschens; weil
     die Rauschschaetzung streut, bekaeme dann der groesste Teil des Himmels
     `s > 1` und wuerde staerker geglaettet als im Modus `"global"` (Detailverlust,
     die Gegenrichtung von `863b5986`). P90 bleibt der echten `n_eff`-Karte
     vorbehalten, deren Kern scharf begrenzt ist. Fuer HMS
     wird diese Fallback-Karte am linearen Bild **vor** dem Post-Stack-Denoise
     gemessen (bzw. bei `HMS`-Resume aus `pcc_predenoise_{R,G,B}.fit`, falls
     vorhanden), damit ein vorangegangenes Denoise die Rand-Rauschskala nicht
     unterschaetzt.
2. **Normierte relative Deckung `u(y,x)` und Rauschskala `s(y,x)` ueber genau
   einen Bibliothekshelfer (`image::build_support_maps`):**
   - **Ort & Aufrufer:** `SupportMaps` (`u`, `s`, `source`,
     `low_support_pixel_fraction`) und `image::build_support_maps(...)` liegen
     in `include/tile_compile/image/support_maps.hpp` +
     `src/image/support_maps.cpp` (nicht lokal in `runner_downstream.cpp`),
     damit **alle drei** Aufrufer von `run_hypermetric_stretch_rgb` identische
     Karten verwenden:
     1. `apps/runner_downstream.cpp` (**einmal** berechnet und gemeinsam an
        `luma_denoise_rgb_inplace` sowie den HMS-Haupt-Pass uebergeben),
     2. `web_backend_cpp/src/services/hme_preview_service.cpp` (Live-HMS-Vorschau
        in GUI3 laedt `outputs/effective_support.fits` bzw. nutzt denselben
        Pre-Denoise-Fallback, damit Vorschau und Runner-Endbild nicht
        divergieren). **Fehlende Request-Felder & Cache-Signatur nachziehen:**
        `create_hme_preview` liest heute weder `local_contrast` noch
        `highlight_ceiling_percentile` aus `params`; beide muessen dort geparst
        und validiert werden (`local_contrast.{enabled,radius_px,strength,
        local_noise_shrink,detail_noise_k}`). Zudem muss
        `outputs/effective_support.fits` (falls vorhanden) sowohl in
        `load_proxy` als auch in `get_proxy` in `sources` fuer
        `file_signature(sources)` aufgenommen werden, damit ein Nachschreiben
        der Datei den `Proxy`-Cache invalidiert. Die Vorschau verkleinert ihren
        Proxy (`resize_matrix` mit `INTER_AREA`, Masken mit `INTER_NEAREST`).
        Ohne Festlegung wuerde `u` auf dem verkleinerten Raster geglaettet
        (8 px Vorschau sind mehr als 8 px Original), `radius_px` auf falscher
        Skala gefaltet und P90 sowie `sigma_d,core` verschoben. Deshalb:
        - `build_support_maps` laeuft **einmal in voller Aufloesung** beim
          Laden des Proxys und wird im `Proxy`-Cache gehalten (inkl. des
          angewandten `proxy_scale = rows / input_rows`).
        - Fuer die Vorschau werden `s` und `u` wie die Bilddaten mit
          `INTER_AREA` auf das Vorschauraster verkleinert, und in
          `create_hme_preview` wird `cfg.local_contrast.radius_px` mit
          `proxy_scale` multipliziert (damit `Yblur` dieselbe physische
          Strukturskala trifft wie im Vollbild).
        - `sigma_d,core` in 2a wird auf dem Vorschau-`detail` gemessen
          (gleiche Skala wie das Vorschaubild, wie heute alle Statistiken der
          Vorschau).
        - Byte-Gleichheit mit dem Runner gilt nur, wenn die Vorschau nicht
          verkleinert; sonst gilt eine festgelegte Toleranz (Verifikationsplan),
     3. `apps/runner_preprocess.cpp` (Standalone-Raw-Stack-HMS ueber denselben
        `sky_noise_scale`-Fallback, nachdem `local_contrast` komplett in
        `preprocessing::HyperMetricStretchConfig` nachgezogen wurde).
     Weder `luma_denoise` noch HMS glaetten oder normieren selbst.
   - Referenz `N_ref = P90(n_eff)` ueber alle gueltigen Pixel innerhalb von
     `common_overlap_mask` (Fallback `canvas_mask`, falls erstere leer/fehlend).
     P90 statt Maximum, damit einzelne ueberdeckte Pixel die Referenz nicht
     heben; die Totzone `u_full` sorgt dafuer, dass der Kern trotzdem
     `s = 1` erhaelt.
   - Roh-Deckung `u_raw(y,x) = clamp(n_eff(y,x) / max(N_ref, 1.0f), 0.0f, 1.0f)`.
   - Rauschskala `s(y,x) = clamp(sqrt(u_full / max(u(y,x), 1.0e-3f)), 1.0f, 4.0f)`.
     In Stufe 3A ist `u_full = 0.85f` der feste Default von
     `SupportMapsParams::full_support_fraction` (kein eigener YAML-Schluessel
     noetig; falls Stufe 3B nachgezogen wird, uebernimmt sie
     `support_gate.full_support_fraction`). Kern ist definiert als
     `u >= u_full`, also genau `s = 1`.
   - **Maskenbewusste Glaettung (`masked_gaussian_blur`):** `u_raw` wird mit
     `sigma_smooth = 8 px` **innerhalb von `canvas_mask` (`output_mask`)**
     normiert geglaettet (`G_sigma(u_raw * M) / max(G_sigma(M), eps)`), nicht
     mit einem unmaskierten `cv::GaussianBlur`. Andernfalls bluten die Nullen
     ausserhalb von `canvas_mask` in den gueltigen Bildrand ein und senken `u`
     selbst bei streng homogenem Stack am Maskenrand unter `1.0` (Verletzung
     der Uniform-Stack-Invarianz). Geglaettet wird `u_raw`, `s` danach aus
     dem geglaetteten `u` berechnet.
   - **Gemeinsame Helfer in `image/`:** `masked_gaussian_blur` liegt heute in
     `src/reconstruction/denoise_common.{hpp,cpp}` (geteilt von
     `luma_denoise.cpp` und `chroma_denoise.cpp`), `sky_noise_scale` und
     `local_noise_scale` im anonymen Namespace von
     `src/reconstruction/luma_denoise.cpp`. Sie werden nach
     `include/tile_compile/image/masked_blur.hpp` + `src/image/masked_blur.cpp`
     bzw. `src/image/support_maps.cpp` gehoben, damit `image::build_support_maps`
     keine Rueckwaertsabhaengigkeit auf `reconstruction/` erzeugt;
     `denoise_common` und `luma_denoise` delegieren darauf (verhaltensgleich,
     bestehende Luma- und Chroma-Denoise-Tests muessen bit-gleich bleiben).
3. **Wirkungsort 3A-1 (Variante B) — Deckungs-Rauschskala in `luma_denoise`:**
   - **Konfigurationssemantik ohne stille Falle:** In
     `LumaDenoiseConfig::WaveletConfig` wird
     `std::string noise_source = "global"` (`"global" | "image" |
     "effective_support"`) eingefuehrt. Rueckwaertskompatibilitaet zu
     `bool local_noise = false`: Ist `noise_source == "global"` und
     `local_noise == true`, wirkt `"image"` (bisheriges Verhalten); setzt der
     Nutzer `noise_source: "effective_support"`, ist die Deckungsskala aktiv,
     auch ohne dass `local_noise: true` separat gesetzt werden muss.
   - **Oeffentliche API-Erweiterung:** `luma_denoise_rgb_inplace` in
     `include/tile_compile/reconstruction/luma_denoise.hpp` nimmt aktuell noch
     keine externe Rauschkarte entgegen (nur die internen Helfer
     `build_protection_mask` und `denoise_luma_plane_inplace`). Die Signatur
     erhaelt einen optionalen Parameter
     `const Matrix2Df *support_scale = nullptr` (die fertige Karte `s(y,x)`
     aus §2.2.2; sowie Diagnostikfelder `noise_source_used` in
     `LumaDenoiseStats` und `artifacts/luma_denoise.json`).
   - **Entkoppelte Referenzschwellen wie `"global"`, nur am Rand erhoeht
     (verhindert sowohl `863b5986` als auch Rand-Rueckkopplung in den Kern):**
     Bei `noise_source == "effective_support"` und gueltigem `support_scale`:
     - In `structure_protection` wird die globale Schwelle `p` (`med`, `sig`,
       `gradient_percentile`) auf dem **unskalierten** Gradienten `mag_raw`
       berechnet (wie in `"global"`), und **erst danach** `mag_raw / s(y,x)`
       gegen `p` geschwellt. Ebenso werden bei
       `star_protection.local_background_px > 0` `s_loc` und `level` vor der
       Division durch `s(y,x)` bestimmt (statt des `"global"`-Fallbacks auf
       `sky_noise_scale`), und nach `fill_small_holes` wird `stars` auf `s == 1`
       aus `stars_global` (der Global-Maske nach deren eigenem
       `fill_small_holes`) wiederhergestellt. Im Kern
       (`s == 1`) bleiben die Rohmasken vor Dilatation und Rand-Feather damit
       punktweise identisch zu `"global"`, waehrend am Rand (`s > 1`)
       Fehl-Strukturen und Fehl-Sterne unterdrueckt werden.
     - Fuer `sigma_n` je Wavelet-Ebene (sowie `sigma_noise` in
       `denoise_luma_bilateral_inplace`) wird die Referenzmaske
       `noise_mask_global = valid & (protect_global <= 0.1f)` verwendet, damit
       neu aus `protect` herausgefallene verrauschte Randpixel `sigma_n` und
       `tau` nicht global anheben.
     - `noise_scale(y,x) = s(y,x)` (`>= 1`, im Kern exakt `1`) skaliert `ratio`
       und `boost_ratio` in `denoise_luma_plane_inplace`.
     - **Geteilter `sharpness_guard` (blockierend fuer die Kern-Garantie):**
       Heute misst der Guard (`luma_denoise.cpp`, Schleife ueber
       `max_backoff_steps`) den Median der FWHM und der Spitzen **aller**
       Guard-Sterne im Bild, halbiert bei Ueberschreitung `blend_amount`
       **global** und verwirft nach dem letzten Schritt den ganzen Pass
       (`applied = false`). Mit `effective_support` werden Randsterne bei
       `s > 1` staerker geglaettet; das hebt die Median-FWHM, verschiebt die
       Backoff-Stufe fuer das ganze Bild und kann den Denoise ganz abschalten
       (auf IC434 hiesse das laut `863b5986` Nebel-SNR `11,6 -> 2,0`). Deshalb
       zwei Guards:
       1. **Kern-Guard (global, exakt wie heute):** Zuerst wird der Denoise
          mit `s == 1` ueberall gerechnet; das ist exakt das Ergebnis des
          Modus `"global"` (`Y_denoised_global`). Der heutige Guard laeuft
          **unveraendert** auf dem geblendeten `Y_mix_global`, mit allen
          Guard-Sternen, und liefert Backoff-Stufe, `accepted_blend` bzw. das
          Verwerfen. Diese Entscheidung ist damit per Konstruktion identisch
          zum Modus `"global"` und gilt fuer das ganze Bild. Verwirft er den
          Pass, verwirft ihn auch `"effective_support"` (wie heute).
          Kosten: mindestens ein zweiter Denoise-Durchlauf mit der stetigen
          Skala `s_step(y,x)` (die fuer `u >= u_full` ohnehin exakt `1.0` ist),
          bei Ruecknahme durch den Rand-Guard weitere (siehe dort).
          **Kein hartes Ueberschreiben der Kernpixel mit `Y_denoised_global`:**
          Der Wavelet-Pass ist bei festem `sigma_n` auf `s_step == 1` bereits
          von selbst punktweise bit-identisch zu `Y_denoised_global`; bei
          aktivem Bilateral-Filter erzeugte ein harter Maskenschnitt entlang
          `u == u_full` dagegen eine 1-px-Sprungkante. Durch den stetigen
          Uebergang von `s_step -> 1` bleibt die Kontur glatt und der innere
          Kern ausserhalb von `guard_band_px` exakt bit-identisch.
       2. **Rand-Guard (eigenes Randstern-Kontingent auf `Y_mix`, nur
          Ueberschuss):** Da `detect_guard_stars` global auf die 120 hellsten
          Sterne deckelt und in schmalen Unterdeckungsraendern (`u < u_full`)
          davon oft weniger als 15 landen, detektiert der Rand-Guard ein
          **eigenes Kontingent** (bis zu 60 Sterne) gezielt innerhalb von
          `valid & (u < u_full)` (Mindestzahl
          `min(8, cfg.sharpness_guard.min_matched_stars)`). Die
          Detektionsschwelle ist **mit `s` skaliert**:
          `Y > med + 10 * sigma * s(y,x)` (`med`, `sigma` wie in
          `detect_guard_stars`). Mit dem globalen `sigma` laege sie bei
          `s = 4` nur bei 2,5 lokalen Sigma, und Rauschspitzen wuerden zu
          Randsternen. Gemessen wird auf dem jeweils mit `accepted_blend` und
          der zugehoerigen `amount_map` geblendeten **`Y_mix(s_step)`**, nicht
          auf dem ungeblendeten `Y_denoised`.
          **Schranke gegen den Eingang:** Verglichen wird gegen den Eingang `Y`
          (wie im heutigen Guard), mit denselben Schranken
          `max_fwhm_increase_pct` und `max(3 %, 3 * max_fwhm_increase_pct)`
          Spitzenabfall. Gegen `Y_mix_global` gemessen wuerde sich die
          Verbreiterung des Kern-Guards mit derjenigen des Rand-Guards
          addieren (am Rand bis etwa das Doppelte gegenueber dem Eingang).
          Diagnostisch wird zusaetzlich die Differenz zu `Y_mix_global`
          ausgegeben. Ueberschreiten die Randsterne die Schranken, wird nur der
          Ueberschuss zurueckgenommen: `s_step = 1 + (s - 1) * 0.5^step`, bis
          die Grenze haelt oder `max_backoff_steps` ausgeschoepft ist. Haelt sie
          auch dann nicht, ist der letzte Fallback das Ergebnis von `"global"`
          selbst (`Y_mix_global`, das der Kern-Guard ohnehin berechnet hat;
          nicht ein Lauf mit `s_step = 1`, dessen Sternmaske am Rand ohne
          `sky_noise_scale` von `"global"` abwiche), protokolliert als
          `edge_guard_reason = "global_fallback"`. Er beruehrt weder den
          Kern noch `accepted_blend` und verwirft nie den Pass. Zu wenige
          Randsterne bedeuten: kein Rand-Guard-Urteil, `s` bleibt,
          protokolliert als `edge_guard_reason = "insufficient_stars"`.
          **Kosten:** Jeder Ruecknahmeschritt braucht `protect(s_step)`
          (Stern- und Strukturmaske haengen von `s` ab), die Wavelet-Gewinne
          und den Bilateral-Filter neu. Das sind neben dem `s == 1`-Lauf bis zu
          `1 + max_backoff_steps` weitere Durchlaeufe. Die Pyramide
          (`details`, `approximation`) und `protect_global` sind `s`-frei und
          werden einmal berechnet und wiederverwendet. Eine Begrenzung der
          Neuberechnung von Gewinnen und Bilateral auf das Randband
          `u < u_full` plus `guard_band_px` (plus Bilateral-Halo im Eingang)
          ist zulaessig, aber nur, wenn ein Test sie bit-gleich zum
          Vollbildlauf zeigt; die Sternmaske (`fill_small_holes` ist
          nichtlokal) wird stets im Vollbild gebildet.
       Diagnostik in `LumaDenoiseStats` / `artifacts/luma_denoise.json`:
       `core_guard_reason`, `core_backoff_steps`, `edge_guard_reason`,
       `edge_backoff_steps`, `guard_band_px`.
     - Fehlt `support_scale` (z. B. im `preprocess`-Pfad ohne Karte), faellt
       `"effective_support"` deterministisch auf `"image"` (`sky_noise_scale`)
       zurueck und protokolliert `noise_source_used = "image_fallback"`.
4. **Wirkungsort 3A-2 (2a) — Rauschabhaengiges Detail-Schrumpfen in
   `hypermetric_stretch.local_contrast` (`local_noise_shrink`):**
   - Die Schwelle `thr` fuer `spatial_gate` bleibt **unveraendert** (wirkt auf
     Strukturskala `Ywide`).
   - Vor der Kontrastverstaerkung wird `detail = Y - Yblur` weich geschrumpft,
     und zwar nur um das **Ueberschussrauschen** gegenueber dem Kern:
     `t(y,x) = k * sigma_d,core * sqrt(max(s(y,x)^2 - 1, 0))`,
     `detail' = sign(detail) * max(|detail| - t(y,x), 0)`.
     `sigma_d,core` ist das robuste MAD (`1.4826 * MAD(detail)`) auf echten
     Kern-Himmelspixeln:
     `output_mask != 0 && u >= u_full && spatial_gate < 0.05f && Y <= sky_med_Y + 3.0f * sky_sigma_Y`
     mit `sky_med_Y` und `sky_sigma_Y = 1.4826 * MAD` des **ungeglaetteten**
     gestreckten `Y` ueber `output_mask & (u >= u_full)` (nicht das
     `sky_sigma` von `spatial_gate`: das gehoert zu `Ywide` und wird von
     Gradienten und Strukturen bestimmt, ein Schnitt damit auf `Y` liesse
     Sternfluegel durch)
     (schliesst sowohl ausgedehnte Kernnebel ueber `spatial_gate` als auch
     Sterne aus; Fallback ohne `spatial_gate < 0.05f`, falls weniger als 1024
     Pixel erfuellt sind, etwa wenn ein heller Nebel den gesamten Kern fuellt;
     nicht `common_overlap_mask`, die auch die Raender umfasst),
     `k = detail_noise_k` (Default `1.0`).
   - Begruendung: Rauschen addiert sich quadratisch. Im Kern hat `detail`
     das Rauschen `sigma_d,core`, am Rand `s * sigma_d,core`; der Anteil, der
     ueber den Kern hinausgeht, ist `sigma_d,core * sqrt(s^2 - 1)`. Eine
     Schwelle `k * sigma_d,core * s` (Revision 3) naehme dagegen auch im
     Kern jedem Detail `k * sigma` Amplitude weg und waere bei eingeschalteter
     Option kein No-Op.
   - Ergebnis: Fuer `u >= u_full` ist `t = 0` und `local_contrast` exakt
     unveraendert; an unterdeckten Kanten faellt Rauschdetail innerhalb eines
     offenen `spatial_gate` heraus, starkes echtes Randdetail (helle
     Randnebel, Sterne) bleibt erhalten.
5. **Optionale Stufe 3B (2b, nur bei Bedarf nach 3A-Verifikation) —
   Symmetrische Unterdeckungsdaempfung `hypermetric_stretch.support_gate`:**
   Falls grobskaliges Rand-Mottling ohne `luma_denoise` gedaempft werden soll:
   - Vertrauensgewicht:
     `W_sup(y,x) = w_min + (1 - w_min) * smoothstep(u_lo, u_full, u(y,x))`
     mit `u_lo = min_support_fraction` (`0.25`), `u_full = full_support_fraction`
     (`0.85`, dieselbe Totzone wie fuer `s`), `w_min = 1 - damping_strength`
     (`0.30`). Fuer `u >= u_full` gilt exakt `W_sup = 1`.
   - **Exakte In-Place-Reihenfolge in `run_hypermetric_stretch_rgb`:**
     1. **Vor** dem In-Place-Stretch auf dem normierten linearen Luminanzbild
        `L` (`hypermetric_stretch.cpp`, nach `input_scale`-Normierung) wird das
        mehrskalige Signifikanzmass berechnet:
        `S(y,x) = max_g (G_g(L) - med_sky) / (sigma_sky,core(g) * s(y,x))`
        ueber die Skalen `g in {sigma_psf, 4 * sigma_psf, sigma_wide}`
        (`sigma_sky,core(g)` auf Himmelspixeln mit `u >= u_full`; jeweils per
        `masked_gaussian_blur` auf `output_mask`), damit sowohl Sterne als auch
        schwache grossflaechige Randnebel (`S >= snr_protect_sigma`, Default
        `3.0`) geschuetzt sind.
     2. Regulaerer hyperbolischer Stretch **und** `adaptive_output_scaling`
        laufen komplett unveraendert vorweg — dadurch bleiben alle globalen
        `HyperMetricDerivedParams` (`input_scale`, `anchor`, `log_d`,
        `star_pressure`, `floor_r/g/b`, `scale`, `mtf_applied`,
        `mtf_midtone`) **auch ohne** `params_from_pre_denoise` bit-identisch,
        ebenso die Diagnostikfelder `output_floor_margin`, `output_scale`
        und `output_mtf_midtone`.
     3. **Maskenbewusster lokaler Hintergrund `bg_loc`:** Auf dem gestreckten
        Luma `Y` wird `bg_loc` per `masked_gaussian_blur` ueber die Maske
        `output_mask & (S < s_hi)` berechnet (Fallback auf `masked_gaussian_blur`
        ueber `output_mask`, wo die Nachbarschaft vollstaendig signifikant ist).
        Dies verhindert, dass `0`-Pixel ausserhalb von `canvas_mask` `bg_loc`
        am Rand nach unten ziehen und dunkle Saeume erzeugen.
     4. Nur fuer Pixel mit `W_sup < 1` **und** `S < s_hi` wird symmetrisch um
        `bg_loc` gedaempft: `Y' = bg_loc + (Y - bg_loc) * W_sup`, mit
        differenzerhaltendem additivem Delta `delta = (Y' - Y) * (1 - smoothstep(0.7*s_hi, s_hi, S))`
        auf `R, G, B` (geklemmt auf `[0, 1]`), gefolgt von `apply_local_contrast`
        (3A-2) und `soft_clip`.
   - Uebergabe von `support` in `runner_downstream.cpp` erfolgt **nur im
     Haupt-Pass**, nicht beim Referenz-Stretch fuer `params_from_pre_denoise`.

### 2.3 Betroffene Dateien (Teil 2)

- **Support-Extraktion & Downstream-Bruecke (Stufe 3A):**
  - `tile_compile_cpp/include/tile_compile/reconstruction/multiband_fusion.hpp`,
    `src/reconstruction/multiband_fusion.cpp`,
    `apps/runner_forward_drizzle.cpp` & `apps/runner_forward_output.cpp`:
    Mitfuehren bzw. streifenweises Auslesen von `min_c(uniform.n_eff)` auf dem
    nativen v2-Ausgaberaster (`output_scale == 1`, ohne erneute 2x2-Faltung),
    atomares Schreiben von `outputs/effective_support.fits` und Registrierung
    in `artifacts/forward_downstream_inputs.json`; Nachberechnung aus dem
    v2-Store beim Downstream-Resume in `apps/runner_downstream.cpp`, falls die
    Datei in einem bestehenden Run fehlt.
- **`luma_denoise`, `support_maps` & `hypermetric_stretch.local_contrast` (Stufe 3A):**
  - Neu: `tile_compile_cpp/include/tile_compile/image/masked_blur.hpp` &
    `src/image/masked_blur.cpp` (`masked_gaussian_blur`, gehoben aus
    `src/reconstruction/denoise_common.{hpp,cpp}`; `denoise_common` delegiert
    darauf) sowie `include/tile_compile/image/support_maps.hpp` &
    `src/image/support_maps.cpp` (`SupportMaps`, `SupportMapsParams` mit
    `full_support_fraction = 0.85f`, `build_support_maps(...)` inkl. des aus
    `luma_denoise.cpp` gehobenen `sky_noise_scale`/`local_noise_scale`-Fallbacks).
  - `tile_compile_cpp/include/tile_compile/reconstruction/luma_denoise.hpp` &
    `src/reconstruction/luma_denoise.cpp`: optionaler Parameter
    `const Matrix2Df *support_scale = nullptr` (die Karte `s`),
    `wavelet.noise_source`, entkoppelte `"global"`-Referenzschwellen fuer
    `structure_protection`, `star_protection` und `sigma_n` (neue Namen
    `protect_global`, `noise_mask_global`, `mag_raw`), geteilter
    `sharpness_guard` (Kern-Guard auf dem `s == 1`-Ergebnis, Rand-Guard nur
    fuer den `s`-Ueberschuss), Berechnung und Ausgabe von `guard_band_px`,
    Protokollierung von `noise_source_used` und der Guard-Felder.
  - `tile_compile_cpp/include/tile_compile/image/hypermetric_stretch.hpp` &
    `src/image/hypermetric_stretch.cpp`: optionaler Parameter
    `const SupportMaps *support = nullptr` (die fertigen Karten `u` und `s`
    aus `image::build_support_maps`; keine eigene Glaettung oder Normierung) in
    `run_hypermetric_stretch_rgb(...)`, `local_noise_shrink` in
    `apply_local_contrast`, Diagnostikfelder in `HyperMetricStretchDiagnostics`
    (`support_source`: `"effective_support" | "local_sky_noise" | "disabled"`,
    `low_support_pixel_fraction`).
  - `tile_compile_cpp/apps/runner_downstream.cpp`,
    `tile_compile_cpp/apps/runner_preprocess.cpp` &
    `web_backend_cpp/src/services/hme_preview_service.cpp`: Laden/Ableiten von
    `effective_support.fits` (bzw. Pre-Denoise-`sky_noise_scale`-Fallback),
    Aufruf von `image::build_support_maps` und Uebergabe an
    `luma_denoise_rgb_inplace` sowie den HMS-Haupt-Pass; in
    `hme_preview_service.cpp` zusaetzlich Parsen/Validieren von `local_contrast`
    und `highlight_ceiling_percentile`, `Proxy`-Cache-Signatur fuer
    `effective_support.fits` und Skalierung von `local_contrast.radius_px` mit
    `proxy_scale`.
- **Optional (Stufe 3B):** `SupportGateConfig` und Nach-Scaling-Stufe in
  `hypermetric_stretch.{hpp,cpp}`.

### 2.4 Umsetzungsstand Teil 2 (2026-12-16)

**Umgesetzt (Stufe 3A, Schritte 0 und 1):**

- **Helfer gehoben:** `masked_gaussian_blur` und die maskierten Statistiken
  liegen in `image/masked_blur`, `local_noise_scale`/`sky_noise_scale` und
  `build_support_maps_from_neff`/`_from_image` in `image/support_maps`.
  `denoise_common` und `luma_denoise` delegieren darauf. Luma- und
  Chroma-Ausgabe sind auf einer festen Szene in sechs Luma- und drei
  Chroma-Konfigurationen bitgleich geprueft, vor und nach der Aenderung von
  `luma_denoise`.
- **`effective_support.fits`:** MULTIBAND schreibt
  `artifacts/effective_support_native.fits`.
  `write_forward_downstream_inputs` maskiert sie mit `canvas_mask` und
  veroeffentlicht `outputs/effective_support.fits` (Eintrag
  `effective_support` in `forward_downstream_inputs.json`).
  `ensure_effective_support` leitet die Datei fuer aeltere Runs aus dem
  nativen Artefakt ab, sonst bandweise aus dem v2-Store.
  *Praezisierung:* `n_eff` zaehlt nur Kanaele mit Uniform-Support, die das
  Unclipped-Fallback-Veto der Fusion behaelt. Gevetote Pixel liefert die Fusion
  nicht, also haben sie `n_eff = 0`. Fusion und Store-Leser nutzen denselben
  Helfer (Test: gleiche Werte, gleich der Referenz aus den Profilen).
- **`luma_denoise.wavelet.noise_source`** (`global | image | effective_support`)
  mit geteiltem Guard, `guard_band_px` und den Diagnosefeldern in
  `artifacts/luma_denoise.json`. Die Karten baut `runner_downstream` einmal vor
  dem Denoise (`artifacts/support_maps.json`).

**Abweichungen, die die Tests erzwangen:**

1. **Bilateral-`sigma_noise` im Randlauf:** Der Wert wird aus dem
   Global-Lauf uebernommen. Die Maske `noise_mask_global` allein genuegt
   nicht: Gemessen wird auf dem Wavelet-Ergebnis, und das aendert sich am
   Rand. Ein dort gemessenes Sigma verschob den Bereichskern im ganzen Bild
   (Kernpixel weit ausserhalb des Saums wichen ab).
2. **`bilateral_px` mit Randfuellung:** Der Bilateral-Schritt fuellt
   ungueltige Pixel mit einem maskierten Blur bei `max(0.5, sigma_spatial)`.
   Daher gilt `bilateral_px = max(1, cvRound(1.5 * sigma_spatial)) +
   gauss_half(max(0.5, sigma_spatial))` (bei `1.5`: 2 + 6 = 8).
3. **Nur mit `wavelet.enabled`:** Ohne Wavelet-Stufe wirkt
   `effective_support` wie `global`.
4. **Rand-Guard-Urteil:** Zu wenige Sterne heisst
   `matched < min(8, min_matched_stars)` oder `matched == 0`.
5. **Gemessen** (synthetische Szene, Rand mit dreifachem Rauschen, Guard aus):
   - Himmelsfehler am Rand 0,0055 -> 0,0033 mit Defaults; mit Bilateral
     0,0038 -> 0,0034 bzw. 0,0021 -> 0,0019.
   - Ohne `structure_protection` verlieren Sternfluegel am Rand mehr
     (RMS 0,0094 -> 0,0110). Das prueft der Rand-Guard.
   - Ausserhalb von `guard_band_px` bitgleich zu `global`. Bei `s == 1`
     ueberall ist das ganze Bild bitgleich, auch mit
     `local_background_px > 0`, Bilateral und Guard.

- **`hypermetric_stretch.local_contrast.local_noise_shrink`** und
  `detail_noise_k` (2a), wie in §2.2.4 beschrieben. Die Pixel mit `s == 1`
  werden nicht beruehrt, deshalb ist der Kern auch mit eingeschalteter Option
  bitgleich (Test). Die Karten gehen nur an den HMS-Hauptpass, nicht an den
  Referenz-Stretch. Beim HMS-Resume misst der Bild-Fallback auf
  `pcc_predenoise_*`, wenn vorhanden. Diagnose im `phase_end` von
  HYPERMETRIC_STRETCH: `local_noise_shrink`, `support_source`,
  `low_support_pixel_fraction`, `detail_noise_core`.

- **Vorschau (`hme_preview_service`):** parst und validiert jetzt
  `highlight_ceiling_percentile` (die GUI sendet den Wert schon, er wurde
  bisher ignoriert) und `local_contrast.*`. Die Karten entstehen einmal in
  voller Aufloesung beim Laden des Proxys (aus `effective_support.fits`, sonst
  Bild-Fallback auf dem Vor-Denoise-Zustand, falls vorhanden). Sie werden mit
  `INTER_AREA` verkleinert; Werte bis `1 + 1e-5` werden wieder exakt 1, damit
  der Kern unberuehrt bleibt. Die Datei geht in die Proxy-Signatur ein, und
  `radius_px` wird mit `proxy_scale` multipliziert.
- **`runner_preprocess`:** `local_contrast` ist komplett im Preprocess-Vertrag
  (gleiche Felder und Defaults wie der Runner, validiert, im Echo). Ein
  Raw-Stack hat keine Deckungskarte, also nimmt `local_noise_shrink` den
  Bild-Fallback auf dem linearen HMS-Eingang.

**Schritt 4 (Report und Frontend, 2026-12-16):**
- **Report** (`report_generator.cpp`, Texte in `report_de.json`): eine
  eigene Karte „Static defect map (sensor space)“ aus
  `artifacts/static_defect_map.json` mit Status, reparierten Hot-/Cold-Pixeln,
  Kandidaten, Verwerfungsgruenden, Drift, Zonen und Hash. In der
  Denoise-Tabelle zeigt jeder Luma-Pass mit einer anderen Rauschquelle als
  `global` diese Quelle, den Anteil geringer Deckung, das Schutzband, die
  Rand-Backoff-Schritte und den Grund des Rand-Guards. Die HMS-Karte hat eine
  Zeile „Local noise shrink“ mit Status, Deckungsquelle, Anteil und
  Detail-Sigma im Kern. Abgedeckt durch `web_backend_cpp_report_forward_drizzle`.
- **HMS-Vorschau der GUI** (`hms-preview.js`): die fuenf Felder von
  `local_contrast`. YAML-Leser und -Patcher kennen jetzt den Unterblock;
  ein einfacher Schluessel trifft nur noch die erste Einrueckungsebene von
  `hypermetric_stretch`, damit `enabled`/`strength` anderer Unterbloecke nicht
  verwechselt werden. Die Anfrage an das Backend schickt `local_contrast` als
  Objekt. Texte in `i18n/{de,en}.json`, Node-Test
  `tests/hms_preview_yaml.test.mjs`.

**Offen:**
- Die Verifikation an realen Rotations- und Mosaik-Stacks (IC434a, gedrehtes
  M42). Sie entscheidet ueber Stufe 3B. *Erledigt fuer IC434 und M42 der
  Laeufe vom 2026-12-16 (Messung und Sichtpruefung unten): 3B nicht noetig.*

**Analyse ohne Run (Schritt 3, rein lesend; 2026-12-16):** Das Werkzeug
`support_noise_check` (`apps/support_noise_check.cpp`) leitet `n_eff` aus dem
v2-Store eines fertigen Laufs ab und baut daraus die Karten. Es vergleicht die
vorhergesagte Rauschzunahme `sqrt(1/u)` mit dem gemessenen lokalen
Himmelsrauschen des Multiband-Bildes (Luma aus
`forward_drizzle_multiband_*.fit`, vor jedem Denoise). Gemessen wird an den
Mitten der 64-px-Bloecke, einmal auf dem feinsten Detail und einmal auf einem
groben Band (Gauss σ 2 minus σ 8). Der Run-Ordner wird nur gelesen.

IC434 (359 Frames, Lauf `20261216_211313_4caef6c9` aus
`runs/tc_ssd_2026-12-16`, Runner 9398ea1f): `N_ref = 201,9`, 28,3 % des
Canvas mit `u < 0,85` (Bild-Fallback: 29,0 %).

| `u` | Bloecke | gemessen fein | vorhergesagt | `s` Bild-Fallback | gemessen grob |
|---|---:|---:|---:|---:|---:|
| 0,00–0,10 | 67 | 3,51 | 4,03 | 3,17 | 2,73 |
| 0,10–0,20 | 98 | 2,82 | 2,48 | 2,56 | 2,21 |
| 0,20–0,35 | 162 | 1,96 | 1,84 | 1,81 | 1,71 |
| 0,35–0,50 | 92 | 1,60 | 1,56 | 1,47 | 1,37 |
| 0,50–0,70 | 158 | 1,31 | 1,30 | 1,21 | 1,16 |
| 0,70–0,85 | 102 | 1,14 | 1,14 | 1,05 | 1,09 |
| 0,85–1,00 | 1718 | 1,00 | 1,02 | 1,00 | 0,97 |

- **Feines Rauschen:** `n_eff` sagt es in der unterdeckten Zone gut vorher:
  Korrelation der Logarithmen 0,947, Median gemessen/vorhergesagt 1,03 (Kern
  0,98). Die Annahme von Stufe 3A traegt also auch fuer das per Multiband
  fusionierte Bild. Unter `u = 0,1` liegt die Vorhersage hoeher als die
  Messung, die Messung ist dort aber auf 4 begrenzt, ebenso `s`.
- **Bild-Fallback gegen `n_eff`:** In der unterdeckten Zone liegt die
  Korrelation bei 0,933 und `s_img/s_neff` im Median bei 1,03. Im Kern haben
  1,4 % der Bloecke `s_img > 1`.
- **Grobes Rauschen:** Es steigt am Rand schwaecher als vorhergesagt (bei
  `u < 0,1` auf 2,7 statt 4,0; Korrelation 0,66), denn auf dieser Skala
  mischen sich echte Struktur und die Bandgewichte der Multiband-Fusion ein.
  Diese Daten geben keinen Anlass fuer eine zusaetzliche Grobdaempfung (3B).
  Ob Mottling sichtbar bleibt, zeigt erst das Bild eines Laufs mit
  `noise_source: effective_support` (Freigabe noetig).
- **Gedrehtes M42** (610 Frames, Lauf `20261216_233552_faee38ea`):
  `N_ref = 342,2`, 44,5 % des Canvas unterdeckt. Feines Rauschen in der
  unterdeckten Zone: Korrelation 0,942, Median gemessen/vorhergesagt 1,045
  (Kern 0,98). Bis `u = 0,35` stimmt die Vorhersage. Darunter liegt das
  gemessene Rauschen hoeher als vorhergesagt (bei `u` 0,1–0,2: 3,74 statt
  2,58; unter 0,1: 4,80 statt 3,82), und der Bild-Fallback trifft dort besser
  (3,43 bzw. 4,0). An den duennsten Raendern unterschaetzt `n_eff` das
  Rauschen also, wahrscheinlich weil dort schwaechere Frames beitragen. Das
  grobe Band steigt auch hier schwaecher (Korrelation 0,73).

**Abnahme mit Resume (2026-12-17, mit Freigabe):** Kopien der Laeufe von
IC434 und M42 aus dem Batch vom 16.12. (ohne `cache/`) liegen unter
`runs/tc_ssd_2026-12-16/resume_3a`; die Batch-Ordner bleiben unberuehrt.
Runner 96aaf2c6. Je Datensatz: Resume ab BGE mit
`luma_denoise.wavelet.noise_source: effective_support`, danach zwei
HMS-Resumes mit `local_contrast` an, einmal ohne und einmal mit
`local_noise_shrink`. Damit eine Resume-Kopie mit geaenderter Konfiguration
startet, braucht sie eine `run_start`-Revision in
`artifacts/config_revisions` (so legt sie die GUI an); vor den HMS-Resumes
ist diese Revision die Konfiguration des BGE-Resumes. Messskripte und
Ergebnisse liegen in `resume_3a/analysis`.

- **Kontrolle:** Ein Resume ab BGE mit der Batch-Konfiguration (`global`) auf
  der IC434-Kopie ist ueber das ganze Bild bitgleich mit dem Batch
  (Denoise-Delta, BGE linear, PCC, HMS). Der neue Runner aendert mit
  `global` also nichts.
- **Kern:** Das Denoise-Delta mit `effective_support` ist im Kern (geglaettetes
  `u >= 0,85`, 32 px eingerueckt) bitgleich mit dem Batch: IC434 6,70 Mio.
  Pixel, M42 5,68 Mio., je 100 %.
- **Rand, lineares Bild nach dem Denoise** (feines Rauschen auf Himmel
  relativ zum Eingang, `global` → `effective_support`):

  | `u` | IC434 | M42 |
  |---|---|---|
  | 0,00–0,10 | 0,90 → 0,57 | 0,93 → 0,81 |
  | 0,10–0,20 | 0,69 → 0,34 | 0,78 → 0,59 |
  | 0,20–0,35 | 0,46 → 0,25 | 0,52 → 0,40 |
  | 0,35–0,50 | 0,32 → 0,22 | 0,42 → 0,36 |
  | 0,50–0,70 | 0,25 → 0,21 | 0,38 → 0,36 |
  | 0,70–0,85 | 0,21 → 0,21 | 0,36 → 0,35 |
  | 0,85–1,00 | 0,200 → 0,199 | 0,353 → 0,353 |

  Der Rand wird fast so ruhig wie der Kern (IC434 ab `u = 0,2`). Der
  Sharpness-Guard ist in beiden Profilen aus (`guard_reason: disabled`), der
  Rand-Guard griff also nicht ein.
- **Fertiges HMS-Bild:** Feines Himmelsrauschen am Rand auf 0,49–0,70
  (IC434, `u < 0,5`) bzw. 0,74–0,86 (M42) des Batch-Bildes, Kern 0,997 bzw.
  1,000, Himmelsniveau unveraendert. Der Kern ist dort aber **nicht mehr
  bitgleich**: Der BGE-Fit nimmt Stuetzpunkte auch am jetzt ruhigeren Rand,
  sein Hintergrundmodell aendert sich bildweit leicht (IC434 BGE linear im
  Kern im Median 0,15 % des Pegels, HMS im Median 3,8e-4 bei einem Pegel von
  0,14, p99 2,0e-3). Das ist eine Folge der Glaettung, kein Fehler; die
  Bitgleichheit des Plans gilt fuer die Ausgabe von `luma_denoise`.
- **`local_noise_shrink`:** Kern bitgleich (IC434 6,99 Mio., M42 5,97 Mio.
  Pixel). `local_contrast` wirkt nur in erkannten ausgedehnten Objekten und
  hebt das Himmelsrauschen hier um hoechstens 3 %; der Shrink nimmt davon am
  Rand hoechstens 1,3 % zurueck. Die staerksten 2 % der Kontrastverstaerkung
  im unterdeckten Bereich behalten bei IC434 im Median 0,85, bei M42 0,99.
  Auf diesen Daten bringt die Option also kaum etwas und kostet bei IC434
  Kontrast; sie bleibt standardmaessig aus.
- **Folgebefund `local_contrast` (2026-12-17):** Mit eingeschaltetem
  `local_contrast` brannten bei M42 der Trapezbereich und die Sterne darin
  aus (Hinweis des Nutzers am Bild). Ursache ist nicht 3A: Die
  Unscharfmaskierung addiert im hellen Kern einen grossen positiven Anteil.
  Neu ist `local_contrast.protect_highlights` (Standard `true`): Der
  aufhellende Anteil wird weich auf den Spielraum `h = 1 - max(R,G,B)`
  begrenzt, `d' = h * (1 - exp(-d/h))`, Abdunkeln bleibt unbegrenzt.
  Verglichen wurden HMS-Resumes auf beiden Kopien
  (`resume_3a/analysis/compare_lc.py`, Bilder `lc_m42*.png`, `lc_ic434.png`):

  | M42 | > 0,98 | p99,9 | Stern-FWHM | Nebelkontrast |
  |---|---:|---:|---:|---:|
  | `local_contrast` aus | 0,010 % | 0,90 | 6,53 | 1,00 |
  | an, bisher | 0,121 % | 1,00 | 6,68 | 1,42 |
  | an, `protect_highlights` | 0,062 % | 0,96 | 6,68 | 1,40 |
  | an, Sterne ausgenommen (Oeffnung r = 6) | 0,100 % | 0,98 | 6,58 | 1,29 |
  | an, beides | 0,053 % | 0,95 | 6,58 | 1,28 |

  Bei IC434 sank die Saettigung von 0,030 % auf 0,019 % bei 1,17 statt 1,18
  Kontrast. Das Ausnehmen der Sterne verkleinerte sie nur um 1,5 % und
  kostete knapp ein Viertel des Kontrastgewinns; es wurde wieder entfernt.
- **Stufe 3B — Sichtpruefung (2026-12-17, rein lesend):** Verglichen wurde
  `keep/hms_effective.fits` mit `stacked_rgb_hms.fits` des Batch-Laufs
  (`resume_3a/analysis/visual_3b.py`, `visual_3b_boost.py`; Ausschnitte an
  den Stellen mit dem kleinsten u, Luma ohne Himmelsmedian achtfach
  verstaerkt). Das feine Korn am Rand ist deutlich schwaecher, Verlaeufe zum
  Rand hin sind glatter; Kern unveraendert. Grobes Mottling (Band 3 bis
  12 px, Himmel) sinkt dabei leicht und bleibt am Rand etwa doppelt so stark
  wie im Kern; es ist auch verstaerkt nur als schwache, weiche Flecken zu
  sehen, ohne Kanten oder Muster:

  | u | IC434 Batch -> effective | M42 Batch -> effective |
  |---|---|---|
  | < 0,1 | 4,95e-3 -> 4,35e-3 (0,88) | 4,10e-3 -> 3,83e-3 (0,94) |
  | 0,1 bis 0,2 | 3,42e-3 -> 3,03e-3 (0,89) | 3,16e-3 -> 2,96e-3 (0,94) |
  | 0,2 bis 0,35 | 2,69e-3 -> 2,45e-3 (0,91) | 2,40e-3 -> 2,28e-3 (0,95) |
  | Kern (>= 0,85) | 1,57e-3 (1,00) | 1,60e-3 (1,00) |

  Die Bilder mit `noise_source: effective_support` wirken insgesamt besser
  (glattere Verlaeufe, ruhigerer Rand). Stufe 3B wird nicht umgesetzt. Nur
  der aeusserste Saum weniger Pixel bleibt koernig; das betrifft keine
  Bildflaeche, die eine Grobdaempfung rechtfertigen wuerde.
- Die Zahlen aus `863b5986` (ic434a: Himmelsrauschen 0,0015, Nebel-SNR 11,6;
  M42 34,0) stammen aus einem anderen Datensatz (ic434a) mit einem nicht
  festgehaltenen Messverfahren. Abgenommen wurde deshalb auf denselben Daten
  gegen den Batch-Lauf.

## Abhaengigkeitsreihenfolge & Querschnittspflichten

1. **Schritt 1 — Konfiguration, Serialisierung, Parser & Schema-Synchronisation**
   (Voraussetzung fuer 2 & 3):
   - `tile_compile_cpp/include/tile_compile/config/configuration.hpp` &
     `include/tile_compile/preprocessing/contract.hpp`:
     - Unter `StackingConfig`: `StaticDefectMapConfig` (`enabled = false`,
       `sigma_threshold = 3.8f`, `min_presence_fraction = 0.60f`,
       `isolation_ratio_min = 4.0f`, `isolation_ratio_slow_drift = 8.0f`,
       `min_drift_px = 2.0f`, `min_frames = 8`,
       `max_probe_frames = 32`, `max_defect_fraction = 0.005f`,
       `max_defect_density = 0.25f`, `correct_cold = true`).
     - Unter `LumaDenoiseConfig::WaveletConfig`:
       `std::string noise_source = "global"`
       (`"global" | "image" | "effective_support"`).
     - Unter `HyperMetricStretchConfig::LocalContrastConfig`:
       `bool local_noise_shrink = false` und `float detail_noise_k = 1.0f`
       (sowie erst bei Umsetzung von Stufe 3B `SupportGateConfig`). In
       `preprocessing::HyperMetricStretchConfig` (`contract.hpp`) fehlt der
       gesamte `local_contrast`-Unterblock bisher noch und wird dort komplett
       (`enabled`, `radius_px`, `strength`, `local_noise_shrink`,
       `detail_noise_k`) nachgezogen.
   - Exakte Spiegelung beim Parsen **und** in `Config::to_yaml()` in
     `src/io/config.cpp` (kritisch fuer `config_sections()` beim Resume!),
     `src/preprocessing/contract.cpp`, dem eigenen JSON-Parser in
     `apps/runner_preprocess.cpp` (Einlesen, JSON-Echo und HMS-Aufruf sowohl der
     `stacking`-Felder als auch von `hypermetric_stretch.local_contrast`),
     `web_backend_cpp/src/services/hme_preview_service.cpp`,
     `tile_compile.schema.json`, `tile_compile.schema.yaml`,
     `tile_compile.yaml` und `scripts/fast_check.py`.
2. **Schritt 2 — Teil 1 (`static_defect_map`) + Resume-Guards + Unit-Tests:**
   Kernmodul in `src/image/static_defect_map.cpp`, danach **zuerst**
   `defect_map_hash` im Sampling-Plan/Cache-Kontext sowie die
   `STATIC_DEFECT_MAP_REQUIRES_NORMALIZATION`-Guards in `validate_provenance()`
   und `resume_downstream_command()`, anschliessend Einbindung in
   `runner_phase_metrics.cpp` und `runner_phase_preprocess_pipeline.cpp`
   (`shim_cfg` + Rohframe-Fallback).
3. **Schritt 3 — Teil 2 Stufe 3A (`effective_support` + `luma_denoise`
   `noise_source` + HMS `local_noise_shrink`) + Unit-Tests:**
   Zuerst `masked_gaussian_blur` aus `denoise_common` nach `image/masked_blur`
   heben (bestehende Luma- und Chroma-Denoise-Tests bit-gleich) und
   `image::build_support_maps` anlegen, dann native `n_eff`-Extraktion aus dem
   v2-Store inkl. Resume-Nachberechnung, Einbindung in `runner_downstream.cpp`,
   `hme_preview_service.cpp` und `runner_preprocess.cpp`, sowie Erweiterung von
   `luma_denoise.cpp` und `hypermetric_stretch.cpp` (`apply_local_contrast`).
   Danach in zwei Stufen pruefen, ob Stufe 3B (`hms.support_gate`) ueberhaupt
   benoetigt wird:
   - **Ohne Run (rein lesend, erlaubt):** Auf vorhandenen Runs unter `runs/`
     `s` aus dem Store gegen das gemessene `sky_noise_scale` des fertigen
     linearen Bildes vergleichen. Das prueft, ob das `n_eff` des
     uniform-Profils das Rauschen des per Multiband fusionierten Bildes
     vorhersagt (Kennzahl: Korrelation und Median-Verhaeltnis in den
     unterdeckten Zonen). Die Analyse schreibt nichts in die Run-Ordner.
   - **Mit Run (nur mit ausdruecklicher Freigabe des Nutzers, AGENTS.md):**
     Resume ab `BGE` auf IC434a und einem gedrehten M42. Abnahme gegen die
     Zahlen aus `863b5986`: IC434a (ic434a-Einstellungen) Himmelsrauschen
     `<= 0,0015` und Nebel-SNR `>= 11,6` im Kern, M42 Nebel-SNR `>= 34,0`;
     Rand-Rauschen sichtbar niedriger. Ein Resume ist ein Run-Vorgang und
     veraendert Ausgaben im Run-Ordner; er wird nicht ohne diese Freigabe
     gestartet.
4. **Schritt 4 — Report, Frontend v3 & Dokumentation**
   (`.devin/skills/update-param-doc`):
   - `web_backend_cpp/src/services/report_generator.cpp` +
     `web_frontend_v3/i18n/{report_de,report_en,de,en}.json` (Anzeige
     reparierter statischer Defekte, `luma_denoise`-Rauschquelle und
     HMS-Support-Quelle/Anteil).
   - `docs/configuration_reference.md`, `docs/configuration_reference_en.md`,
     `docs/configuration_examples_practical_de.md`,
     `docs/configuration_examples_practical_en.md` sowie
     `tile_compile_cpp/examples/` inkl. `README.md`.

## Risiko & Blast Radius

- **Blast Radius:**
  - *Teil 1:* Begrenzt auf den Frame-Einlesepfad in `NORMALIZATION` und
    `preprocess`, einen bei `enabled: false` abwesenden Schluessel im
    Sampling-Plan/Normalized-Cache-Kontext sowie einen expliziten
    Resume-Vorabcheck. `GLOBAL_REGISTRATION`, `SOURCE_QUALITY`,
    `FORWARD_DRIZZLE` (CPU + CUDA) und `MULTIBAND` bleiben im Rechenkern
    unveraendert; ihre Caches invalidieren bei Aktivierung regulaer ueber
    `manifest_hash()`.
  - *Teil 2 (Stufe 3A):* Begrenzt auf eine zusaetzliche 1-Kanal-FITS-Ausgabe
    (`outputs/effective_support.fits`), einen optionalen Eingang `s` bzw. `u`/`s` in
    `luma_denoise` und `apply_local_contrast` sowie `runner_downstream`. Keine
    Aenderung an Rekonstruktionsgewichten, Clipping, Auswahl-Gates oder der
    globalen HMS-Tonwertkurve.
- **Hauptrisiken & Gegenmassnahmen:**
  1. *Undersampelte & stark farbige Sterne bei Null-Drift / im
     Rotationszentrum (Teil 1):* Ueber die Form allein nicht trennbar
     (nachgerechnet, §1.1.3). Abgefangen durch die lokale Verschiebungskarte
     `d(y,x)` aus hochpassgefilterter, Hanning-gefensterter
     Kachel-Phasenkorrelation und starrer euklidischer Transformation aus
     deterministischer erschoepfender Paar-Suche (Skala fest `= 1`, Rotation
     nur bei signifikanter Verbesserung gegenueber reiner Translation, plus
     Direktabgleich `0 -> k` bei kleiner Drift gegen Random-Walk): keine Hot-Erkennung aus den Lights in der Ruhezone, `8.0` im
     Uebergangsband, `4.0` in der bewegten Zone. Restrisiko: zu wenige gueltige
     Inlier-Kacheln in extrem sternarmen Feldern; dann faellt die Schaetzung auf
     die robuste Inlier-Translation zurueck, und das Artefakt meldet es.
  2. *PRNU-Flutung & RAM-Spitzen auf grossen ungekuehlten Sensoren (Teil 1):*
     Abgefangen durch die empirische Paritaets-MAD-Untergrenze `sigma_med(p)`,
     das ausreisserfeste `O(1)`-2x16-Bit-IEEE-754-Radix-Histogramm (`<= 2 MiB`)
     im Vorlauf sowie kompakte `int16_t`-/Streifen-Pufferung der `K` Pilotframes
     innerhalb `runtime_limits.memory_budget` (Streifen mit neuem Zeilenleser
     `io::read_fits_rows_float`, sonst `K x S` volle Lesevorgaenge).
  3. *Stale Caches & stilles Ignorieren beim Resume (Teil 1):* Abgefangen durch
     `defect_map_hash` im Cache-Kontext **und** den expliziten Vergleich von
     `stacking.static_defect_map` in `validate_provenance()` sowie
     `resume_downstream_command()` trotz `"stacking"` in
     `allowed_reconstruction_resume_sections()`.
  4. *Unterglaettung des ruhigen Hauptfeldes wie in `863b5986` & globale
     Rand-Rueckkopplung (Teil 2):* Abgefangen durch die Totzone
     `s = clamp(sqrt(u_full/u), 1, 4)` (im Kern `u >= u_full` exakt `1`) **und**
     vor der `s`-Skalierung auf `"global"`-Basis verankerte Schwellen (`p` in
     `structure_protection`, `sigma_n` auf `noise_mask_global`): Homogene Stacks
     sind im Vollbild bit-identisch, inhomogene im inneren Kern ausserhalb von
     `guard_band_px`. In 2a schrumpft nur das Ueberschussrauschen
     (`sqrt(s^2 - 1)`, im Kern `0`).
  5. *Globaler `sharpness_guard` (Teil 2):* Ohne Teilung wuerden staerker
     geglaettete Randsterne die Median-FWHM heben, den Backoff fuer das ganze
     Bild ausloesen oder den Denoise ganz verwerfen (IC434 Nebel-SNR
     `11,6 -> 2,0`). Abgefangen durch den Kern-Guard auf dem Ergebnis mit
     `s == 1` (exakt die heutige Entscheidung) und den Rand-Guard, der nur den
     `s`-Ueberschuss zuruecknimmt und nie verwirft. Kosten: neben dem
     `s == 1`-Lauf bis zu `1 + max_backoff_steps` weitere Denoise-Durchlaeufe
     (Pyramide und `protect_global` wiederverwendet), nur wenn
     `noise_source = "effective_support"` aktiv ist.
  6. *Dunkle Saeume / Invarianzbruch an `canvas_mask`-Kanten (Teil 2):*
     Abgefangen durch normierte Masken-Faltung (`masked_gaussian_blur` auf
     `output_mask`) fuer `u(y,x)` (und in Stufe 3B fuer `bg_loc`).
  7. *Resume-Kompatibilitaet (Teil 2):* Fehlt `outputs/effective_support.fits`
     in einem bestehenden Run, wird sie ohne Re-Drizzle streifenweise aus
     `artifacts/forward_drizzle_v2` abgeleitet; fehlt auch der Store, greift
     deterministisch der Pre-Denoise-`sky_noise_scale`-Fallback.
  8. *Nicht reproduzierbare Defektkarte (Teil 1):* Ein zufallsbasierter
     Schaetzer gaebe zwei identischen Laeufen verschiedene `defect_map_hash`
     und damit gegenseitig invalidierte Caches. Abgefangen durch die
     erschoepfende Paar-Suche in fester Reihenfolge mit festem
     Gleichstandsentscheid und einen Test auf gleichen Hash.

## Verifikationsplan

1. **Synthetische Ground-Truth-Tests (Catch2 in `tile_compile_cpp/tests/`):**
   - `test_static_defect_map.cpp`:
     - **OSC-Drift-Test:** Synthetischer Bayer-Stack (`N = 16`) mit driftenden
       Sternen + festen Hot-/Cold-Pixeln bei `4 sigma` -> `>= 99 %` der Defekte
       erkannt und entfernt, *Walking-Noise*-Spur verschwindet.
     - **Schwache Warmpixel:** Feste Warmpixel mit `1,0` und `1,5 sigma` pro
       Frame bei `K = 32` -> per Median erkannt (`>= 95 %` bei `1,5 sigma`),
       obwohl kein Einzelframe sie ueber `3,8 sigma` zeigt.
     - **PRNU-Stabilitaet:** Synthetische 3 %-PRNU / leichte Dunkelstrom-
       Streuung auf allen Pixeln + echte Warmpixel -> empirisches
       `MAD_p(z_med)` verhindert Fehlalarm-Flut (< 0,05 % False Positives),
       echte Defekte werden weiterhin erkannt.
     - **Pilot-Drift gegen Hotpixel- & Vignettierungs-Locking:** Sternarmes Feld
       mit vielen stehenden 15-sigma-Hotpixeln, starker ortsfester Vignettierung,
       einer auf `(0,0)` gestauchten Ausreisser-Kachel und 4 px echtem
       Sterndrift -> 3x3-Median + Hochpass + Hanning + starrer Fit aus der Paar-Suche misst
       `d ~= 4 px` ohne Scheinskala (`scale == 1`); auf einem echten
       Null-Drift-Stack mit `K = 32` bleibt `d_max < min_drift_px` (kein
       Random-Walk ueber `2 px` durch Direktabgleich `0 -> k`).
     - **Stehender Grosssensor & Modellwahl:** Null-Drift-Stack auf
       `6248 x 4176` mit realistischem Phasenkorrelations-Rauschen ->
       Translationsmodell gewaehlt (`theta = 0`), `d_max < min_drift_px` auch
       an den Ecken; derselbe Stack mit 0,5 deg echter Rotation je Pilotpaar
       -> starres Modell gewaehlt, Winkel getroffen.
     - **Determinismus:** Zwei Laeufe auf denselben Eingaben (auch mit
       unterschiedlicher Thread-Zahl) liefern dieselben Transformationen,
       dieselbe Defektliste und denselben `defect_map_hash`.
     - **Rotation:** Synthetische Feldrotation um einen Punkt im Bild ->
       geschaetzte starre Transformation trifft Zentrum und Winkel; `d(y,x)` ist
       nahe dem Zentrum `< min_drift_px`, am Rand gross. Dithering als
       Zufallsweg -> `d` ist das Maximum, nicht der Endpunkt.
     - **Null-Drift- & Farb-Sterntest (Adversarial):** Exakt stehende,
       undersampelte weisse **und** stark rote/blaue Sterne (`F_R / F_G = 8`,
       zentriert auf R- bzw. B-Site) mit FWHM = `1,0 px`, `1,4 px` und
       `1,6 px` (Gauss- und Moffat-PSF), sowohl bei globaler Null-Drift als
       auch **im Rotationszentrum** eines rotierenden Stacks -> **0** echte
       Sternkerne in `M_defect` (Ruhezone), Matched-Star-Fluss und mediane
       FWHM auf identisch gematchten Sternpositionen unveraendert
       (`Delta FWHM = 0 %`, `Delta Flux < 0,1 %`).
     - **Bewegte Zone:** Dieselben Sterne mit 4 px Drift -> 0 Sternkerne in
       `M_defect`; feste Hotpixel in derselben Zone werden erkannt.
     - **Zeilenleser:** Streifenweiser Lauf (kleines `memory_budget`) liefert
       bit-gleich dieselbe Defektliste wie der Lauf im Speicher; im Streifen-Pass
       wird jeder Pilotframe nur in seinem Zeilenbereich (plus 2 Randzeilen)
       gelesen, nie als Vollbild.
     - **Wirksame Schwelle:** Isolierte Hotpixel mit `z_score` = `3,9` bei
       sauberen Nachbarn werden in der bewegten Zone **und** im
       Uebergangsband erkannt (die Untergrenze `sigma_thr / isolation_ratio`
       hebt die Schwelle nicht still auf 4 bzw. 8 sigma); mit einem Nachbarn
       bei `z_score = 2` faellt derselbe Kandidat im Uebergangsband durch.
     - **Exaktes `O(1)`-Radix-MAD im Vorlauf:** Das 2x16-Bit-IEEE-754-Radix-
       Histogramm liefert fuer zufaellige und adversariale Wertverteilungen
       (100 % identische Werte, extreme `1e8`-Ausreisser, gerade und ungerade
       Stichproben ueber Bin-Grenzen) in konstantem Speicher (`<= 2 MiB`)
       bit-gleich denselben Median und dasselbe MAD wie `std::nth_element`.
     - **Uebersprechen, Cluster & Staub:** Hotpixel mit 15 % Uebersprechen auf
       die vier direkten `r=1`-Nachbarn -> erkannt und repariert, Nachbarn
       unveraendert; zwei benachbarte Hotpixel gleicher Paritaet -> beide
       repariert, Ersatzwert ohne den jeweils anderen; dunkler 5x5-Staubfleck
       -> kein Cold-Defekt.
     - **Obergrenze & Veto:** 1 % verstreute Warmpixel -> die staerksten 0,5 %
       repariert (`status = "capped"`); flaechig korrumpierter 32x32-Block bzw.
       `> 2 %` Kandidaten -> `vetoed_excessive_candidates`, kein Pixel
       veraendert.
     - **Cache-Identitaet, Resume & `preprocess`-Pfad:** `enabled: false` ->
       Manifest und `plan_hash` bit-identisch zu vorher; Umschalten von
       `enabled` aendert `manifest_hash()`; Resume mit geaenderter
       `static_defect_map` bricht **sowohl** bei `--from-phase GLOBAL_QUALITY`
       / `FORWARD_DRIZZLE` **als auch** bei `--from-phase BGE|PCC|HMS` mit
       `STATIC_DEFECT_MAP_REQUIRES_NORMALIZATION` ab; im `preprocess`-Pfad sind
       die ueber `shim_cfg` in `cache/normalized_frames` abgelegten Frames
       bereits repariert.
   - `test_support_noise_and_stretch_gate.cpp` (bzw. Erweiterung von
     `test_denoise_ground_truth.cpp` + HMS-Tests):
     - **Native `n_eff`-Semantik aus v2-Store:** Karte aus einem v2-Store mit
       `internal_scale = 2, output_scale = 1` hat exakt die Dimension
       `native_width x native_height` (keine fehlerhafte zweite 2x2-Faltung)
       und entspricht `min_c(uniform.n_eff)`; Resume-Ableitung aus dem Store
       ist bit-gleich zur direkten Lauf-Ausgabe.
     - **Totzone:** Bei `n_eff`-Verteilung mit P90-Referenz hat jedes Pixel
       mit `u >= u_full` exakt `s = 1`; bei `u = 0.25` ist
       `s = sqrt(0.85 / 0.25) = 1,84`; `s` ist auf `[1, 4]` begrenzt.
     - **`luma_denoise` ohne `863b5986`-Regression (Stufe 3A-1):**
       (a) Homogener Stack (`u >= u_full` ueberall) -> Ausgangsbild im gesamten
       Feld **bit-identisch** zu `noise_source = "global"`.
       (b) Inhomogener Stack mit `n_eff = 60` im Kern (inkl. schwachem Nebel)
       und `n_eff = 6` am Rand -> mit `noise_source = "effective_support"` sinkt
       das Rand-Rauschen stark, und alle inneren Kernpixel (Abstand groesser als
       das ausgegebene `guard_band_px` zur `u < u_full`-Kontur) sind
       **bit-identisch** zu `noise_source = "global"` auf demselben Bild, mit
       eingeschaltetem `sharpness_guard`, Bilateral-Filter und
       `star_protection.local_background_px > 0`. Dieselbe Pruefung mit
       ausgeschaltetem Bilateral-Filter und `dilate_px = 4` sowie `7` (dort
       laege `cvRound(4 * sigma)` um 1 px zu niedrig); `guard_band_px` stimmt
       mit dem gemessenen Traeger von `cv::GaussianBlur` und
       `cv::bilateralFilter` ueberein. Zum Vergleich:
       `noise_source = "image"` glaettet dort messbar schwaecher.
       (c) **Geteilter Guard (mit schmalem Rand & eigenem Randstern-Kontingent):**
       Schmaler Unterdeckungsrand (< 12 % Bildflaeche, waehrend im hellen Kern
       > 120 Sterne stehen) mit Randsternen, deren Median-FWHM auf `Y_mix` durch
       `s` ueber `max_fwhm_increase_pct` steigt -> Rand-Guard findet seine
       eigenen Randsterne (faellt nicht wegen des globalen 120-Sterne-Caps in
       `insufficient_stars`), nimmt nur `s` zurueck (`edge_backoff_steps > 0`),
       `core_backoff_steps` und `accepted_blend` bleiben gleich dem Lauf
       `"global"`, kein 1-px-Sprung an `u == u_full`, innere Kernpixel
       bit-identisch, der Pass wird nicht verworfen. Reines Rauschen am Rand
       mit `s = 4` liefert keine Randsterne (Schwelle `10 * sigma * s`); die
       Randstern-FWHM des Ergebnisses haelt die Schranke gegen den Eingang `Y`,
       nicht nur gegen `Y_mix_global`; haelt sie auch nach dem letzten Schritt
       nicht, ist der Rand gleich `Y_mix_global`
       (`edge_guard_reason = "global_fallback"`).
       (d) Ein Bild, das im Modus `"global"` vom Guard verworfen wird, wird
       auch mit `"effective_support"` verworfen (gleicher `core_guard_reason`).
     - **Gemeinsamer Blur-Helfer:** Nach dem Herausheben von
       `masked_gaussian_blur` aus `denoise_common` sind alle bestehenden Luma-
       und Chroma-Denoise-Tests bit-gleich.
     - **Maskenrand-Invarianz & geclippte Spur:** Bei streng homogenem `n_eff`
       innerhalb einer Teil-`canvas_mask` (mit `0`-Rand ausserhalb) bleibt
       `u(y,x) == 1.0` bis direkt an die Maskenkante (kein Einbluten von
       Nullen); eine geclippte Satellitenspur mit lokal abgesenktem `n_eff`
       erzeugt keine Helligkeitsverschiebung (`|Delta Mean| < 0,05 sigma`).
     - **`local_noise_shrink` (Stufe 3A-2):** Innerhalb eines offenen
       `spatial_gate` am unterdeckten Rand sinkt hochfrequentes Rauschdetail
       deutlich, waehrend starkes echtes Detail (< 2 % Amplitudenverlust) und
       alle abgeleiteten `HyperMetricDerivedParams` (inkl.
       `params_from_pre_denoise`) bit-gleich bleiben. Bei eingeschalteter
       Option ist `local_contrast` fuer alle Pixel mit `u >= u_full`
       **bit-identisch** zum Lauf ohne Option (Schwelle `t = 0`).
     - **Eine Bibliotheksquelle fuer `u` und `s` (`image::build_support_maps`):**
       `luma_denoise` und Runner-HMS erhalten im selben Lauf byte-gleiche
       Karten. Die Backend-Vorschau (`web_backend_cpp_hme_preview`) parst
       `local_contrast` + `highlight_ceiling_percentile`, nimmt
       `effective_support.fits` in die `Proxy`-Cache-Signatur auf, baut die
       Karten in voller Aufloesung wie der Runner (byte-gleich), verkleinert `s`
       mit `INTER_AREA` und skaliert `local_contrast.radius_px` mit
       `proxy_scale`; ohne Verkleinerung ist ihre HMS-Ausgabe byte-gleich zum
       Runner, mit Verkleinerung weicht sie um hoechstens die festgelegte
       Toleranz ab (mittlere absolute Abweichung gegen das ebenso verkleinerte
       Runner-Endbild `< 0,5 %` des Ausgabebereichs, maximale `< 2 %`). Im
       `preprocess`-Pfad (`runner_preprocess`) greift `local_contrast` mit
       `local_noise_shrink` ueber denselben `sky_noise_scale`-Fallback.
     - **Fallback mit Median-Referenz:** Bild ohne Store mit homogenem Rauschen
       plus Rauschstreuung der Schaetzung -> hoechstens ein kleiner Anteil des
       Himmels erhaelt `s > 1` (weniger als 10 %), anders als mit P90-Referenz;
       verrauschter Rand -> `s > 1` dort.
     - **Neue Namen:** `protect_global`, `noise_mask_global` und `mag_raw`
       aendern im Modus `"global"` nichts (alle bestehenden Denoise-Tests
       bit-gleich).
     - **Resume-Fallback:** `run_rgb_downstream(..., "bge"|"hms")` ohne
       `effective_support.fits`, aber mit v2-Store -> leitet Karte aus Store
       ab; ganz ohne Store -> fehlerfreier Fallback auf `sky_noise_scale`.
     - *(Falls Stufe 3B umgesetzt wird:* Mittelwerttreue `< 0,1 sigma` am
       `canvas_mask`-Rand, mehrskaliger Schutz eines 1-sigma/px-IFN-Randnebels
       und Bit-Gleichheit der `HyperMetricDerivedParams` auch ohne
       `params_from_pre_denoise`.)*
2. **Schema- & Vertragspruefungen:**
   JSON-/YAML-Validierung aller Schemas, `Config::to_yaml()`-Roundtrips und
   Beispielprofile (`fast_check.py`, `test_reconstruction_config`,
   `test_legacy_config_migration`), vollstaendiger Build von
   `tile_compile_runner`, `tests` und Backend-Contract-Tests.

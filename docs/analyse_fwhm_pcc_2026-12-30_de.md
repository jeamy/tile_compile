# Analyse: FWHM-Messgrenze und Zahl der PCC-Sterne in tile_compile

> **Stand:** Analyse vom 30.12.2026 am Code-Stand f943179f; Zeilennummern beziehen sich darauf. Die daraus entstandene Sättigungsregel ist seit edaefbe7, d6c48ee0 und 5f61a60e als `pcc.saturation_rule` eingebaut, Vorgabe bleibt `percentile` (die hier beschriebene Regel). Der Vergleich an mehreren Objekten steht in [PCC-Sättigungsregel: Vergleich](pcc_saettigung_vergleich_2026-12-30_de.md), dort auch eine Berichtigung zu diesem Bericht.

Nur Analyse: kein Code geändert, kein Lauf, kein Backend gestartet. Laufordner wurden nur gelesen. Die genannten Skripte (`*.py`) waren Hilfsmittel der Auswertung und liegen nicht im Repo.

Kurznamen der M66-Läufe: M66-A = 27.12., M66-B = 26.12., M66-C = 24.09., M66-E = 10.06.2026.

Kennzeichnung der Aussagen: **[bewiesen]** = am Code gelesen und an Laufdaten oder einem Nachbau zahlenmäßig nachvollzogen; **[wahrscheinlich]** = stimmig belegt, aber nicht abschließend geprüft; **[offen]** = nicht geklärt. Alle Aussagen über Läufe sind aus Artefakten abgeleitet, nicht durch neue Läufe geprüft.

---

## Thema 1: FWHM an der Messgrenze

### Ergebnis

1. Die Vermutung stimmt. **[bewiesen]** `fit_elliptical_psf_2d` rechnet gewichtete zweite Momente über den ganzen 21×21-Ausschnitt mit dem Gewicht `max(0, Wert − Median)`. Ohne Stern ist dieses Gewicht räumlich gleichverteilt, und es ergibt sich 2,3548·√((21²−1)/12) = 14,26 px. Der Nachbau liefert für reines Rauschen im Median 14,20 px.
2. Der Wert 14,2 px in den Läufen ist keine Sternbreite. **[bewiesen]** Gemessen werden Ausschnitte ohne Stern. Bei M31, M42, IC434, M104, IC4605 und den älteren M66-Läufen sind das Stellen, an denen das Master-Dark heiße Pixel überkorrigiert hat (negative Einzelpixel von −90 bis −290 σ). Bei den aussortierten M66-Frames vom 27.12. sind es Rauschspitzen in Frames ohne Sterne.
3. Auch die „guten“ Werte sind nach oben verzerrt. **[bewiesen am Nachbau, wahrscheinlich für die echten Daten]** Für M66 (27.12.) meldet die Pipeline 5,2 bis 5,3 px, ein Gauß-Fit an denselben Sternen ergibt 3,9 bis 4,3 px. Der Schätzer reagiert stärker auf Sternhelligkeit und Rauschen als auf die Sternbreite.
4. Der Wert fließt in die Frame-Gewichte, in die Wahl der Referenzframes, in die Apertur der photometrischen Skalierung, und derselbe Schätzer steckt in der Kandidaten-Validierung und der PCC-Apertur. **[bewiesen, Stellen unten]**
5. Eine Auswirkung auf die Ergebnisbilder ist **nicht nachgewiesen**. Belegt ist nur, dass sich die Rangfolge der Frame-Gewichte deutlich ändert.
6. `star_count` und `roundness` haben dieselbe Ursache. **[bewiesen]**

### a) Rechnung und Nachbau

Code:

- `tile_compile_cpp/src/metrics/psf_fit.cpp:20` und `:37`: Gewicht `max(0, row[x] − bg)`, Summen über alle Pixel des Ausschnitts, kein Fenster, keine Schwelle über dem Rauschen.
- `tile_compile_cpp/src/metrics/metrics.cpp:601-610` (`estimate_fwhm_xy`) und `:517-526` (`estimate_fwhm_from_patch`): `bg` ist der Median des Ausschnitts. Die einzige Prüfung ist `max > bg + 3σ`.
- `metrics.cpp:629-635`: Kandidaten kommen aus `goodFeaturesToTrack` auf dem Bild minus 31×31-Mittel, mit `qualityLevel` 0,01 **relativ zur stärksten Ecke** und Mindestabstand 6 px. Es gibt keine Prüfung, ob an der Ecke ein positives, kompaktes Maximum liegt.
- `metrics.cpp:660`: MAD-Clip mit 2,5 σ über die Einzelwerte, danach Median.

Folgen aus dem Code:

- Die 3-σ-Schwelle hält Rauschen nicht ab: unter 441 Pixeln liegt in 48 % der reinen Rauschausschnitte ein Pixel über 3 σ (Nachbau: 52 % abgelehnt, 48 % gültig).
- Das positive Rauschen wirkt wie ein Stern mit dem „Fluss“ N·σ/√(2π) = 176 σ bei der Varianz 36,7 px². Näherung: var = (F·s² + 176σ·36,7)/(F + 176σ) mit F = 2π·s²·A. Ein Stern mit 3 px FWHM und Spitzen-SNR 17 hat nur 176 σ Fluss, also so viel Gewicht wie das Rauschen.

Nachbau: `replica.py` (Messung), `sim.py` (künstliche Sterne, Hintergrund 100, Gauß-Rauschen, 300 bis 2000 Versuche je Feld). Der Nachbau trifft die Artefakte der Läufe auf zwei bis drei Nachkommastellen (M66 27.12., Frame 0: Artefakt 5,317, Nachbau 5,322; Frame 775: 13,844 zu 13,844; `star_count` 383 zu 383).

Median des Messwerts in px (Zeile: wahre FWHM, Spalte: Spitzen-SNR = Amplitude/σ):

| wahr | 5 | 10 | 20 | 50 | 100 | 200 | 500 | 1000 | 5000 | ohne Rauschen |
|---|---|---|---|---|---|---|---|---|---|---|
| 2,0 | 13,51 | 12,78 | 11,64 | 9,42 | 7,50 | 5,80 | 4,10 | 3,24 | 2,30 | 2,00 |
| 3,0 | 12,75 | 11,50 | 9,76 | 7,31 | 5,71 | 4,58 | 3,69 | 3,35 | 3,06 | 3,00 |
| 4,0 | 11,92 | 10,18 | 8,27 | 6,15 | 5,12 | 4,54 | 4,18 | 4,07 | 4,00 | 4,00 |
| 5,0 | 11,04 | 9,10 | 7,30 | 5,82 | 5,28 | 5,05 | 4,96 | 4,95 | 4,97 | 4,97 |
| 6,0 | 10,26 | 8,27 | 6,82 | 5,98 | 5,79 | 5,76 | 5,78 | 5,79 | 5,79 | 5,79 |
| 8,0 | 9,17 | 7,62 | 6,93 | 6,81 | 6,81 | 6,81 | 6,82 | 6,81 | 6,81 | 6,82 |

Ablesbar:

- **Ab wann unbrauchbar:** Für Sterne von 3 bis 4 px (der Bereich der DWARF-Daten) liegt der Fehler unter 10 % erst ab Spitzen-SNR von etwa 500 bis 1000. Bei SNR 100 sind es +28 bis +90 %, bei SNR 20 das Zwei- bis Dreifache.
- **Verzerrung schwacher echter Sterne:** ja, immer nach oben, in Richtung 14,26.
- **Abschneiden breiter Sterne:** auch ohne Rauschen wird 6 px als 5,79 und 8 px als 6,81 gemessen, weil der Ausschnitt die Flügel abschneidet.
- **Falsche Richtung:** Bei gleicher Spitzenhöhe misst der Schätzer für den breiteren Stern den **kleineren** Wert (wahr 3,0 → 3,6 px: bei SNR 100 von 5,71 auf 5,25, also −8 % statt +20 %), weil der breitere Stern mehr Fluss hat. Bei gleichem Fluss (Näherungsformel, Ausgang 3,0 px und SNR 100) bringt +20 % Seeing nur +4,4 %, dagegen −30 % Transparenz +12,3 % und +30 % Rauschen +8,9 %.
- **roundness:** runde Sterne ergeben bei SNR 5 bis 100 Werte von 0,93 bis 0,95 statt 1,00. Ein elliptischer Stern 3×6 px (wahr 0,50) ergibt bei SNR 20 0,87, bei SNR 100 0,66. Reines Rauschen ergibt 0,937.
- **Einzelpixel:** ein negatives Einzelpixel (−100 σ) in der Mitte ergibt 14,20 px und roundness 0,932. Ein positives Einzelpixel ergibt je nach Höhe 13,8 px (10 σ) bis 5,5 px (1000 σ).

Vergleich an echten Sternen (`realstars.py`, normalisierte Frames aus `cache/normalized_frames` des Laufs `M66-A`, Gauß-Fit auf dem 2×2-Grünmittel, 22 Sterne je Frame, Spitzen-SNR 92 bis 106):

| Frame | Pipeline (Momente) | Gauß-Fit | Verhältnis |
|---|---|---|---|
| 0 | 5,34 | 4,33 | 1,24 |
| 3 | 5,31 | 4,08 | 1,31 |
| 100 | 5,21 | 3,92 | 1,31 |

Das passt zur Tabelle (wahr 4 px bei SNR 100 → 5,12). Einschränkung: der Gauß-Fit ist ein eigener, nicht geprüfter Vergleichsschätzer; das 2×2-Mittel verbreitert leicht. **[wahrscheinlich]**

### b) Warum dieselben Aufnahmen einmal 6,5 und einmal 14,2 px zeigen

Ursache ist die Kalibrierung, nicht die Version des Messcodes. `metrics.cpp` und `psf_fit.cpp` wurden seit dem 21.07.2026 an der Messung nicht geändert (`git log`: b015fef8 `fit_elliptical_psf_2d` am 21.07., danach nur 0cd3db79 am 18.12. für die Gewichte). **[bewiesen]**

Belege aus Läufen (gleiche Aufnahmen, Unterschied laut `diff` der `config.yaml`):

| Aufnahmen | Lauf | Unterschied | fwhm-Median | star_count |
|---|---|---|---|---|
| M42 (610) | `M42-base` | Dark an, `sensor_pattern` fehlt | 14,20 | 234 |
| M42 (610) | `M42-sp` | nur `calibration.sensor_pattern.enabled: true` | 6,53 | 212 |
| M31 (645) | `M31-dark` | Dark an | 14,21 | 273 |
| M31 (645) | `M31-nodark` | nur `use_dark: false` | 9,51 | 339 |
| M31 (645) | `M31-nocosm` | Sensormuster an, `per_frame_cosmetic_correction: false` | 10,26 | 339 |
| M31 (645) | `M31-cosmfix` | dasselbe mit Kosmetik an | 7,25 | 201 |
| M66 (975) | `M66-C` | Dark an, kein Sensormuster | 14,21 | 346 |
| M66 (975) | `M66-A` | Dark, Sensormuster, Kosmetik | 5,40 | 28 |

Nachstellung an den Rohaufnahmen (`check_variants.py`, `check_neg.py`; Light, optional minus Master-Dark, optional minus `sensor_pattern_seg1.fits`, kanalweise Hintergrund abgezogen):

| Objekt, Frame 0 | roh | minus Dark | minus Dark minus Sensormuster | Artefakt des Laufs mit Dark |
|---|---|---|---|---|
| M42 | 9,58 (341) | **14,21 (234)** | 6,05 (159) | 14,21 (238) |
| M31 | 9,54 (341) | **14,18 (277)** | 11,35 (396) | 14,18 (273) |
| M66 | 9,91 (385) | **14,20 (352)** | 12,07 (68); Frame 100: 5,32 (22) | 14,20 (352) |

In Klammern `star_count`. Die Spalte „minus Dark“ trifft die Artefakte der alten Läufe auf 0,01 px.

Was dabei gemessen wird **[bewiesen]**:

- Die heißen Pixel des Master-Darks sind rund 2,5-mal so stark wie dieselben Pixel in den Lights (Verhältnis (Light−Median)/(Dark−Median) im Median 0,395 bei M42 und 0,405 bei M66). Nach dem Abzug bleiben negative Einzelpixel: 3798 Pixel unter −10 σ bei M42, 3761 bei M66.
- 68 % (M42) und 95 % (M66) der Ecken liegen auf einem solchen Loch (Minimum im 7×7-Umfeld im Median −87 σ und −139 σ). 98 bis 100 % dieser Ecken liefern einen Wert über 12 px. Das Maximum im Ausschnitt ist dort nur Rauschen (Median 2,5 bis 3 σ).
- `goodFeaturesToTrack` unterscheidet das Vorzeichen nicht. Die Löcher sind die stärksten Ecken, setzen die relative Schwelle und füllen die 400 Plätze. Der MAD-Clip entfernt dann die wenigen echten Sterne als Ausreißer.
- Ohne Dark sind es positive heiße Pixel (80 bis 95 % der Ecken sind Einzelpixel), das ergibt 9,5 bis 10 px. Der Wert 9,5 bei `M31-nodark` ist also ebenfalls keine Sternbreite.
- Mit Sensormuster-Korrektur (seit 72693111 vom 19.12.2026, Standard `enabled = false`, `configuration.hpp:42`) verschwinden die Löcher weitgehend. `calibration.dark_scale` (10716b46) setzt an derselben Ursache an.

Gegenbelege und Grenzen:

- `IC434-sp` (Sensormuster an) zeigt weiterhin 12,56 px, 44 % der Frames über 13,8. Das Sensormuster allein reicht also nicht immer. **[bewiesen aus Artefakt, Ursache offen]**
- IC5070 und M16 zeigen mit Dark keine 14,2, sondern 9,1 und 8,4 px. Nicht untersucht. **[offen]**
- Meine Nachstellung enthält weder die Kosmetik-Korrektur noch `dark_scale`; für M31 mit Sensormuster kommt sie auf 9,9 bis 11,4 statt der 6,8 bis 7,3 der Läufe.
- Die alten Läufe hatten `per_frame_cosmetic_correction: true` und zeigen trotzdem exakt die Werte der Nachstellung ohne Kosmetik. Warum die Kosmetik die Löcher damals nicht beseitigt hat, habe ich nicht untersucht. **[offen]**
- CFA gegen Proxy: `global_metrics.json` wird auf dem normalisierten CFA-Mosaik gemessen (`apps/runner_phase_metrics.cpp:760`), die Gewichte der Rekonstruktion auf dem Grün-Proxy (`src/reconstruction/source_quality_map_cache.cpp:820`). Beide Messungen desselben Frames korrelieren nur mäßig (Spearman 0,55 bei M31 cosmfix, 0,59 bei M66 27.12.).
- Datenbereich: 12-Bit-Daten (Maximum 4095), Hintergrund nach Dark nur 1 bis 4 ADU. Kein Hinweis, dass das die Ursache ist.

### c) Wohin der Wert fließt

Nachgewiesene Wege:

| Weg | Stelle | Wirkung |
|---|---|---|
| Globales Gewicht (Artefakt `global_weight`) | `metrics.cpp:319-339`, `:425-427`; Aufruf `apps/runner_phase_metrics.cpp:820-827` | z-normalisierte fwhm, roundness, star_count gehen mit den Config-Gewichten in Q ein |
| Wahl der Referenz- und Ankerframes | `apps/runner_phase_registration.cpp:1112`, `:1274` | Rangfolge nach `global_weights` |
| Frame-Gewicht der Rekonstruktion (`g_quality`, `g_eff`) | `apps/runner_forward_drizzle.cpp:145`, `src/reconstruction/source_quality_artifact.cpp:196-203`, `src/reconstruction/global_quality.cpp:162-170` | gleiche Formel, Messwerte vom Proxy |
| Apertur der photometrischen Skalierung | `apps/runner_photometric_scale.cpp:60-75`, `:152-153` | Radius = clamp(1,8 · p90(fwhm), 8, 40) |
| PCC-Radien bei `radii_mode: auto_fwhm` | `apps/runner_downstream.cpp:1915-1926`, `apps/runner_shared.cpp:770-776` | derselbe Schätzer auf dem gestackten Grünkanal |
| Kandidaten-Validierung Raw/Multiband | `src/reconstruction/multiband_validation.cpp:107`, `src/reconstruction/stack_validation.cpp:351-353`, `:385`, `:396` | derselbe Schätzer an Sternpositionen des Stacks |
| Schärfewächter von luma_denoise | `src/reconstruction/luma_denoise.cpp:497` | `fit_elliptical_psf_2d`, vorher/nachher gepaart |

Nicht nachgewiesen oder kein Weg:

- BGE-Kachelgröße: liest `seeing_fwhm_median` aus `tile_grid.json` oder `validation.json` (`runner_downstream.cpp:729-762`). Diese Artefakte gibt es in den Läufen nicht, es gilt der feste Wert 3,0.
- Kernel: keinen Weg gefunden.
- Ablehnung von Frames über FWHM: `runner_phase_quality_analysis.cpp:351-366` enthält eine solche Regel; ob sie im `reconstruct`-Pfad aktiv ist, habe ich nicht geprüft. Im Lauf vom 27.12. sind von 115 Frames mit fwhm > 12 px 108 laut `registration_sampling.json` ungültig (keine Registrierung, insgesamt 119 ungültig). Sie wurden also nicht über die FWHM aussortiert. **[bewiesen für diesen Lauf]**

Wichtig: Die Standardgewichte im Code sind `fwhm = 0` und `roundness = 0` (`configuration.hpp:414-415`). Der Einfluss entsteht erst durch die Configs: 0,25/0,10 in den Demo-Configs, 0,30/0,20 in der M66-Config vom 27.12., 0,10/0,00 am 26.12.

Unterscheidungskraft, beziffert (`cmp_runs.py`, `qshare.py`):

- Im 14,2-Regime ist die Streuung von fwhm über die Frames 0,023 bis 0,028 px (0,16 bis 0,20 %), die von roundness 0,003. Das ist Messrauschen. Die Normalisierung `(v − Median)/σ_MAD` (`metrics.cpp:114-126`) zieht dieses Rauschen auf volle Einheitsstreuung auf.
- Anteil an Q: Bei Gewichten 0,25/0,10 ist die robuste Streuung des Anteils fwhm+roundness so groß wie die aller übrigen Kriterien zusammen (M42 base 0,254 zu 0,250; M31 dark 0,251 zu 0,234). In der Config vom 27.12. ist er doppelt so groß (0,402 zu 0,194). Gerechnet aus `global_metrics.json`.
- Der fwhm-Wert im 14,2-Lauf trägt keine Information über den Wert im reparierten Lauf: Spearman 0,040 (M42 base gegen sp), 0,015 (M31 dark gegen cosmfix), 0,006 (M66 24.09. gegen 27.12.). Zum Vergleich noise 0,94 bis 0,997, background 0,96 bis 0,99.
- Folge für die Gewichte: Spearman von `g_quality` zwischen den Laufpaaren 0,53 (M42), −0,004 (M31), 0,27 (M66). Überlappung der besten 20 % der Frames: 25 %, 15 %, 31 % (Zufall wäre 20 %). Die schlechtesten 20 % überlappen bei M42 zu 87 %, bei M31 zu 27 %. In diese Paare gehen auch die übrigen Config-Unterschiede ein (Sensormuster, bei M66 andere Gewichte); die Zahl ist eine Obergrenze für den FWHM-Effekt.
- Die effektive Framezahl ändert sich kaum (Kish: M42 81,5 % gegen 82,2 %, M31 95,1 % gegen 93,8 %). Es wird also nicht stärker oder schwächer gewichtet, sondern nach einer anderen, im 14,2-Regime zur Hälfte zufälligen Rangfolge.
- Auch im reparierten Regime ist der Wert schwach: An 77 Frames von M66 (27.12.) korreliert die Pipeline-FWHM mit dem Gauß-Fit derselben Sterne mit Spearman 0,08 (`truth.py`). Einschränkung wie oben: eigener, ungeprüfter Vergleichsschätzer. **[wahrscheinlich]**
- Photometrische Skalierung: Apertur 25,6 px bei `M42-base` und `M31-dark` (fwhm_p90 14,24) gegen 13,8 und 13,4 px bei `M42-sp` und `M31-cosmfix`, 10,1 px bei M66 27.12. Aus `photometric_scale.json`.
- Stack-Seite: Die Validierung misst an hellen Sternen des Stacks, dort ist die Verzerrung klein. Median-FWHM Raw gegen Multiband: 3,9795 gegen 3,9768 (M42 base), 3,9617 gegen 3,9486 (M66 27.12.). PCC-Apertur 7,76 px entspricht F = 4,31 px; `annotation.json` nennt für denselben Stack Halbwertsdurchmesser 3,05 px und Momenten-FWHM 4,07 px.

### d) star_count und roundness

Gleiche Ursache. **[bewiesen]**

- `star_count` ist die Zahl der Ecken, die die 3-σ-Prüfung und den MAD-Clip überstehen (`metrics.cpp:679`), höchstens 400. Die Eckenschwelle ist relativ zur stärksten Ecke.
- Gute M66-Frames: Bildmaximum rund 3900, nur 23 bis 24 Ecken über 1 % der stärksten, daraus 21 bis 22 Sterne mit Spitzen-SNR 45 bis 170.
- Schlechte M66-Frames (775, 780, 900): Bildmaximum 130 bis 230, keine Sterne. Die Schwelle fällt ins Rauschen, alle 400 Plätze werden mit Rauschspitzen gefüllt (Spitzen-SNR im Median 5,3 bis 5,7), 99 bis 100 % davon über 12 px, `star_count` 383 bis 393.
- `star_count` ist damit bei sternlosen Frames am höchsten. Es steht in allen betrachteten Configs mit Gewicht 0.
- roundness liegt in beiden Fällen bei 0,92 bis 0,93, dem Wert für reines Rauschen (Nachbau 0,937). `wfwhm` wird in `global_metrics.json` aus `star_count` gebildet und ist im guten Fall entsprechend groß (100 bis 130 gegen 14 im schlechten Fall).

### Auswirkung auf die Ergebnisbilder

Nicht nachgewiesen. Belegt sind geänderte Gewichte, geänderte Rangfolgen und eine fast doppelt so große Photometrie-Apertur. Ob das im Stack messbar ist, lässt sich aus den vorhandenen Läufen nicht trennen, weil sich die Laufpaare immer auch in der Kalibrierung unterscheiden. Dafür bräuchte es zwei Läufe auf denselben Daten, die sich nur in `global_metrics.weights.fwhm` und `roundness` unterscheiden.

### Vorschläge zur Behebung

1. **Schätzer.** Lokalen Hintergrund aus einem Ring statt aus dem Median des Ausschnitts nehmen, Gewichte erst oberhalb einer Rauschschwelle zählen, und die Momente auf ein Fenster um den Schwerpunkt begrenzen, oder das vorhandene Halbwertsflächen-Verfahren der Annotation (`halfmax_area_v1`, `include/tile_compile/image/star_profile.hpp`) verwenden.
   - Betroffen: `psf_fit.cpp`, `metrics.cpp:506-534`, `:590-612`; mittelbar `tile_metrics.cpp:67`, `luma_denoise.cpp:497`, `multiband_validation.cpp:107`, `stack_validation.cpp:351-353`, `runner_shared.cpp:776`, `cli_main.cpp:1680`.
   - Risiko: Alle FWHM-Zahlen ändern sich. Schwellen der Validierung (`fwhm_ratio_max`, `p90_fwhm_ratio_max`, `max_fwhm_increase_pct`) sind am alten Schätzer eingestellt. Photometrie- und PCC-Radien werden kleiner. Gespeicherte Metriken (`source_quality_metrics-v1.json`) und ihre Hashes passen nicht mehr; die Version muss hochgezählt werden, damit ein Resume nicht alte Werte mischt.
   - Prüfung: die Tabelle aus a) als Test (wahre FWHM 2 bis 6 px, SNR 20 bis 1000, Fehler unter 10 %); reines Rauschen und Einzelpixel müssen „kein Stern“ ergeben; Vergleich alt gegen neu auf M66, M42, M31.
2. **Sternsuche.** Nur positive, kompakte Maxima zulassen (Maximum nahe der Ausschnittmitte, Mindest-SNR gegen das lokale Rauschen, kein Einzelpixel), Schwelle in σ statt relativ zur stärksten Ecke.
   - Betroffen: `metrics.cpp:547-556`, `:629-638`.
   - Risiko: `star_count` ändert seine Bedeutung; `wfwhm` ebenso.
   - Prüfung: Frames 775 bis 782 von M66 müssen `star_count` nahe 0 ergeben; ein Light minus Dark ohne Sensormuster darf nicht 14,2 ergeben.
3. **Ungültig statt Grenzwert.** Wenn zu wenige echte Sterne bleiben, fwhm und roundness als nicht anwendbar melden. `metrics.cpp:329-335` ersetzt ungültige Werte bereits durch den Median.
4. **Normalisierung.** Für die z-Werte eine Untergrenze der Streuung setzen (zum Beispiel relativ zum Median), damit reines Messrauschen nicht auf volle Streuung aufgezogen wird.
   - Betroffen: `metrics.cpp:114-126`. Risiko: ändert alle Gewichte geringfügig.
5. **Photometrie-Apertur** an einen geprüften Wert koppeln oder den p90 gegen den Grenzwert absichern (`runner_photometric_scale.cpp:152-153`).

Reihenfolge: 2 und 3 vor 1 (sie beseitigen den 14,2-Fall), 1 vor 4 und 5.

### Soll an der Config jetzt etwas geändert werden?

- `global_metrics.weights.fwhm` und `roundness` auf 0 setzen (das ist der Code-Standard), bis der Schätzer behoben ist. Begründung: Die Werte folgen eher Helligkeit und Rauschen als der Sternbreite; im Lauf vom 27.12. bestimmen sie den größeren Teil der Gewichtsstreuung. Risiko: nicht durch einen Lauf geprüft. Die sieben sternlosen Frames, die am 27.12. im Stack blieben, haben auch mit fwhm-Gewicht 0,10 (26.12.) ein `g_eff` von 0,006 gegen 0,50 im Median und zusammen 0,011 % der Gewichtssumme; sie hängen also nicht am FWHM-Gewicht.
- `calibration.sensor_pattern.enabled: true`, `dark_scale` und `per_frame_cosmetic_correction` beibehalten. Ältere Configs ohne Sensormuster fallen bei den DWARF-Darks in das 14,2-Regime.

---

## Thema 2: wenige PCC-Sterne bei M66

### Ergebnis

1. Die Sterne gehen nicht in der Katalogabfrage verloren und nicht an SNR oder sigma_clip. **[bewiesen]** Im Bild liegen 345 Katalogsterne von 6 bis 14 mag. Drei Regeln in `measure_stars` verwerfen 329 davon: die „Sättigungs“-Regel 137, die Überdeckungsregel 160, die Hintergrundring-Regel 32. Übrig bleiben 16, alle zwischen 13,0 und 13,8 mag.
2. M66 als sternarmes Feld erklärt das nur mittelbar. **[bewiesen]** Sterne sind genug da. Die „Sättigungs“-Schwelle ist aber das 99,9. Perzentil der Bildwerte, und das liegt in einem Feld mit wenigen Sternpixeln bei 11 bis 14 Einheiten, während echte Sättigung bei rund 3900 liegt. Verworfen werden damit alle Sterne heller als etwa 13 mag.
3. Der Unterschied zwischen September (31 bis 32 zugeordnet) und Dezember (16 bis 20) entsteht an der Hintergrundring-Regel, nicht an der Config und nicht an einer Änderung der Auswahlregeln. **[bewiesen am Nachbau]** Im September verwarf die Ringregel alle verbliebenen Sterne. Der Code wiederholte daraufhin die Messung ohne diese Regel und kam auf 31. Im Dezember lässt die Ringregel 16 bis 20 Sterne durch, das reicht für `min_stars`, also bleibt sie aktiv und verwirft weitere 31 bis 32.
4. „Benutzt 7 bis 8“ ist kein Maß für die Stützung der Kalibrierung. **[bewiesen]** Der Fit verwendet alle zugeordneten Sterne (16 und 20). `stars_used` zählt nur, wie viele Sterne der sigma_clip bei der Berechnung des Residuums übrig lässt. Das kleine Residuum 0,04 bis 0,08 ist eine Folge dieses Clips.
5. Die Kalibrierung mit 16 bis 20 Sternen ist merklich unsicherer als bei anderen Objekten, hängt aber nicht an einem einzelnen Stern: Weglassen je eines Sterns ändert den Rot-Faktor um höchstens +1,8 %, Bootstrap ergibt rund ±5 %. Der Lauf vom September mit 31 Sternen war unsicherer (±16 %).
6. Die Einstellungen `min_stars: 3` und `max_residual_rms: 0,9` sind für die neuen Läufe ohne Wirkung; sie würden auch mit den Standardwerten 10 und 0,35 durchlaufen.

### Belege

Code:

- Helligkeit und Rand: `src/astrometry/photometric_color_cal.cpp:719-724`.
- „Sättigung“: `:656-659` (99,9. Perzentil der positiven Pixel, jeder achte Pixel), `:730-744` (Stern verworfen, wenn das Maximum im 3×3 in einem Kanal 99,5 % dieser Schwelle erreicht).
- Überdeckung: `:759-768` mit 0,85 und 0,70 als Mindestanteilen (`include/tile_compile/astrometry/photometric_color_cal.hpp:56-57`). Maske ist `outputs/common_overlap_mask.fits` (`apps/runner_downstream.cpp:1185-1188`).
- Hintergrundring: `:771-778`, Schwelle `:696-697` = clamp(0,25 + 0,5 · sicherer Anteil; 0,25; 0,55). Die Maske (`src/image/background_extraction.cpp:1446-1540`) markiert Pixel mit Helligkeit unter dem 60. Perzentil und Gradient unter dem 70. Perzentil.
- Wiederholung ohne Ringregel: `:830-846`, nur wenn weniger als `min_stars` gültig sind.
- `stars_matched`: `:1123`. `stars_used`: `:1094-1095` nach `robust_mean_weighted` (`:993-1019`, bis zu fünf Durchgänge mit sigma_clip · MAD), übernommen in `:1295-1300` und `:2886-2891`.
- Weißreferenz: `:1193-1245` wählt Sterne nach `s->teff`. Für den Siril-Katalog bleibt dieses Feld 0 (`src/astrometry/gaia_catalog.cpp:302-316` setzt es nicht, die aus dem XP-Spektrum geschätzte Temperatur wird in `:795-799` nur lokal verwendet). Es greift deshalb immer die dritte Stufe „alle Sterne, begrenzt auf 0,8 bis 1,2“. **[wahrscheinlich: am Code gelesen; der Nachbau mit dieser Annahme trifft die Faktoren der Läufe auf unter 1 %]**

Die Zählwerte der Regeln schreibt der Code nur auf die Standardausgabe (`:848-861`); in `run_events.jsonl` stehen sie nicht, ein Laufprotokoll liegt in den Laufordnern nicht. Ich habe die Auswahl deshalb nachgebaut: `pcc_replica.py`, `pcc_more.py`. Eingaben: PCC-Eingangsbild des Laufs, `artifacts/stacked_rgb.wcs`, `outputs/common_overlap_mask.fits`, Siril-Katalog, Radien aus dem PCC-Ereignis.

Güte des Nachbaus:

| Lauf | zugeordnet Lauf / Nachbau | Residuum Lauf / Nachbau | Rot-Faktor Lauf / Nachbau | Blau-Faktor Lauf / Nachbau |
|---|---|---|---|---|
| M66 27.12. | 16 / 16 | 0,0810 / 0,0804 | 1,926 / 1,938 | 2,400 / 2,400 |
| M66 26.12. | 20 / 20 | 0,0424 / 0,0415 | 2,015 / 2,022 | 2,400 / 2,400 |
| M66 24.09. (`M66-C`) | 31 / 31 | 0,533 / 0,549 | 1,909 / 1,797 | 2,310 / 2,332 |
| M31 22.12. (`M31-cosmfix`) | 737 / 737 | 0,1094 / 0,1092 | 2,125 / 2,128 | 2,273 / 2,269 |

`stars_used` trifft der Nachbau bei M31 genau (700), bei M66 nur ungefähr (6 statt 8, 9 statt 7, 30 statt 29).

Verbleib der Katalogsterne (Suchkreis bis 14 mag):

| | M66 27.12. | M66 26.12. | M66 24.09. | M31 22.12. |
|---|---|---|---|---|
| im Suchkreis | 616 | 617 | 615 | 4186 |
| außerhalb Bild oder Rand | 271 | 272 | 273 | 2191 |
| im Bild, 6 bis 14 mag | 345 | 345 | 342 | 1993 |
| „Sättigung“ | 137 | 126 | 179 | 572 |
| Überdeckung | 160 | 168 | 131 | 199 |
| Hintergrundring | 32 | 31 | (31, dann Regel abgeschaltet) | 485 |
| Fluss ≤ 0 in einem Kanal | 0 | 0 | 1 | 0 |
| gültig = `stars_matched` | 16 | 20 | 31 | 737 |
| „Sättigungs“-Schwelle R/G/B | 11,4 / 13,7 / 10,9 | 11,4 / 15,2 / 10,8 | 18,0 / 20,3 / 15,0 | 115 / 222 / 90 |
| Bildmaximum | rund 3900 | rund 3900 | 3300 bis 3900 | rund 3900 |
| Überdeckungsmaske, Anteil an der Leinwand | 37,2 % | 37,1 % | 36,8 % | 84,8 % |

Nach Helligkeit (M66 27.12.): 6 bis 10 mag 17 Sterne, davon 16 „gesättigt“; 10 bis 12 mag 75, davon 52 „gesättigt“, der Rest außerhalb der Überdeckung; 12 bis 13 mag 85, davon 58 „gesättigt“; 13 bis 14 mag 168, davon 11 „gesättigt“, 110 außerhalb der Überdeckung, 31 am Ring verworfen, 16 gültig.

Einordnung der einzelnen Vermutungen aus dem Auftrag:

- Katalogabfrage: kein Verlust (616 Sterne, 345 im Bild). `annotation.json` desselben Laufs nennt 437 Gaia-Sterne bis 15 mag und 381 im Bild bestätigte.
- Helligkeitsgrenzen 6 und 14 mag: kein Stern verworfen.
- Zuordnung: Es gibt keine Positionszuordnung; gemessen wird an der Katalogposition.
- Sättigung: größter Einzelverlust, aber keine echte Sättigung.
- SNR: kein eigener Schnitt; Fluss ≤ 0 trifft 0 bis 1 Stern.
- Randbereich: Die Überdeckungsregel ist der größte Verlust. Die gemeinsame Überdeckung ist bei M66 nur 37 % der Leinwand (Alt/Az-Serie mit Felddrehung, `common_overlap_required_fraction: 1`), bei M31 85 %.
- sigma_clip: verwirft keine Sterne aus dem Fit, nur aus der Residuumsstatistik.

Gegenprobe (26.12.): Ohne „Sättigungs“- und Ringregel blieben 96 Sterne mit positivem Fluss innerhalb der Überdeckung, ohne Überdeckungs- und Ringregel 51.

Die „Sättigungs“-Regel wirkt bei allen Objekten: Auch bei M31 fallen alle Sterne heller als 10 mag und 376 von 391 zwischen 10 und 12 mag weg. PCC kalibriert überall nur an Sternen von etwa 12 bis 14 mag; bei M66 bleiben wegen der niedrigen Schwelle nur 13 bis 14 mag.

Die Ringregel hat einen Zufallsanteil: Der „sichere“ Anteil der Pixel ist über das ganze Bild 42 % (M66) bis 46 % (M31), verlangt werden im Ring 46 bis 48 %. Bei M31 fallen damit 485 von 1222 sonst gültigen Sternen weg, bei M66 im Dezember 32 von 48. **[bewiesen als Zählung; dass es Zufall und keine echte Hintergrundstörung ist, ist wahrscheinlich]**

Warum im September kein Stern die Ringregel bestand und im Dezember ein Drittel: Der sichere Anteil lag bei 37,2 % gegen eine Schwelle von 43,6 %, im Dezember bei 42,3 % gegen 46,1 %. PCC-Eingang war im September `stacked_rgb_solve.fits`, im Dezember `stacked_rgb_bge_linear.fits`, und der Stack ist rauschärmer. Welche dieser Änderungen den Ausschlag gibt, habe ich nicht zerlegt. **[offen]**

Code- oder Config-Änderung als Erklärung: Die PCC-Einstellungen beider Configs sind gleich (`min_stars: 3`, `sigma_clip: 2,5`, `max_residual_rms: 0,9`, `mag_limit: 14`, `radii_mode: auto_fwhm`). Der Nachbau mit den heutigen Regeln trifft auch den Septemberlauf; eine Änderung der Auswahlregeln ist zur Erklärung nicht nötig. Die Datei wurde seit September viermal geändert (471c7a37, c6f041c5, 90e78a1f, 66667055/0e9342b6); die Diffs habe ich nicht einzeln gelesen. **[wahrscheinlich]**

Der Lauf `M66-E` ist nicht untersucht.

### Reichen 16 bis 20 Sterne, und wie stark hängt das Ergebnis an einzelnen?

Aus dem Nachbau (Faktoren vor der Begrenzung durch `k_max`):

| Lauf | Sterne | Weglassen je eines Sterns: Rot | Blau | Bootstrap 16/50/84 %: Rot | Blau |
|---|---|---|---|---|---|
| M66 27.12. | 16 | −0,8 % bis +1,8 % | −1,5 % bis +1,5 % | 1,893 / 1,949 / 2,113 | 2,329 / 2,412 / 2,472 |
| M66 26.12. | 20 | −1,7 % bis +0,7 % | −0,6 % bis +0,2 % | 1,974 / 2,035 / 2,089 | 2,328 / 2,413 / 2,476 |
| M66 24.09. | 31 | −5,8 % bis +6,5 % | −7,7 % bis +5,2 % | 1,585 / 1,847 / 2,182 | 1,945 / 2,210 / 2,596 |
| M31 22.12. | 737 | ±0,0 % | bis +0,1 % | 2,118 / 2,129 / 2,142 | 2,260 / 2,270 / 2,282 |

- Kein einzelner Stern kippt das Ergebnis; der wiederholte Median fängt Ausreißer ab.
- Die Unsicherheit des Rot-Faktors liegt bei M66 im Dezember bei rund ±5 %, bei M31 bei ±0,6 %. Die beiden Dezemberläufe unterscheiden sich tatsächlich um 4,5 % (2,015 gegen 1,926), das passt dazu.
- Die neuen Läufe sind trotz weniger Sterne enger bestimmt als der Septemberlauf.
- Der Blau-Faktor liegt in beiden Dezemberläufen an der Grenze `k_max: 2,4` (roh 2,41 und 2,42, `photometric_color_cal.cpp:1263-1266`). Die Kappung beträgt 0,4 bis 0,8 %, ist also klein, aber Blau kann nicht weiter steigen.
- Alle Sterne sind 13,0 bis 13,9 mag. Die Kalibrierung beruht damit auf den schwächsten zulässigen Sternen.
- Temperaturspanne der 16 Sterne: 3383 bis 6557 K, ausreichend für die Geradenanpassung.

Das Residuum taugt nicht zum Vergleich zwischen Läufen: 0,04 bis 0,08 im Dezember entsteht aus 6 bis 9 Sternen nach dem Clip, 0,53 im September aus 29 bis 30.

### Auswirkung auf die Ergebnisbilder

Nicht nachgewiesen. Aus den Faktoren abgeleitet: Der Rot-Grün-Abgleich von M66 ist auf rund 5 % unsicher, und die beiden Dezemberläufe unterscheiden sich um diesen Betrag. Ob das im gestreckten Bild als Farbstich sichtbar ist, habe ich nicht geprüft.

### Vorschläge zur Behebung

1. **Sättigungsschwelle aus dem echten Weißpegel** statt aus dem 99,9. Perzentil. Eine Plateau-Erkennung gibt es bereits für den Highlight-Schutz (66667055, 0e9342b6).
   - Betroffen: `photometric_color_cal.cpp:656-659`, `:730-744`.
   - Risiko: Helle Sterne kommen bei allen Objekten in den Fit; nichtlineare oder im Stack angeschnittene Kerne könnten die Farbe verfälschen. Faktoren aller Objekte ändern sich.
   - Prüfung: Faktoren und Residuen vorher/nachher für M31, M42, IC434, M16, M66; Farbvergleich an Sternen bekannter Temperatur; Test mit einem sternarmen künstlichen Feld.
2. **Hintergrundring-Regel** an das binden, was sie schützen soll (Nebel oder Nachbarstern im Ring), zum Beispiel über die Streuung oder Schiefe der Ringpixel, statt über eine Maske, die bei reinem Rauschen etwa die Hälfte der Pixel als unsicher markiert. Außerdem den Sprung vermeiden, dass die Regel je nach `min_stars` ganz oder gar nicht gilt.
   - Betroffen: `:696-697`, `:771-778`, `:830-846`.
   - Risiko: In Nebelfeldern (IC434, M42) schützt die Regel heute vermutlich wirklich; dort gezielt prüfen.
3. **Überdeckungsregel** für PCC lockern: Photometrie auch dort zulassen, wo Apertur und Ring in allen drei Kanälen genügend Abdeckung haben, statt nur in der gemeinsamen Überdeckung aller Frames.
   - Betroffen: `:759-768`, `apps/runner_downstream.cpp:1181-1200`.
   - Risiko: Am Rand ist das Rauschen höher und die Kanäle sind ungleich abgedeckt; Gewichtung nach Abdeckung nötig.
4. **Zählwerte der Regeln in `phase_end`** und ein Artefakt mit den verwendeten Sternen schreiben, `stars_used` umbenennen oder zusätzlich die Zahl der Fit-Sterne melden, das Residuum auch ungeclippt angeben.
   - Betroffen: `:848-861`, `:1094-1095`, `apps/runner_downstream.cpp:1943-1944`, `:2135-2136`. Risiko gering; Frontend und Berichte lesen `stars_used`.
5. **Temperatur für die Weißreferenz** aus dem XP-Spektrum übernehmen, damit die Stufen 5500 bis 7000 K und 4500 bis 8000 K greifen.
   - Betroffen: `:756`, `:795-799`, `:1193-1245`.
   - Risiko: ändert die Faktoren aller Siril-Läufe; vorher/nachher vergleichen.

Reihenfolge: 4 zuerst (macht alles Weitere messbar), dann 1, dann 2 und 3, 5 getrennt.

### Soll an der Config jetzt etwas geändert werden?

- Für die Sternzahl gibt es keinen Config-Schalter; die drei Regeln sind nicht einstellbar.
- `min_stars: 3` und `max_residual_rms: 0,9` können bleiben oder auf die Standardwerte zurück; die Dezemberläufe bestehen beide Varianten (16 und 20 ≥ 10; 0,04 und 0,08 < 0,35). Der Septemberlauf wäre mit 0,35 am Residuum gescheitert.
- `mag_limit` auf 15 anzuheben brächte schwächere Sterne unter der „Sättigungs“-Schwelle hinzu (der Katalog reicht laut `annotation.json` bis 14,99 mag). Das ist nicht geprüft und erhöht das Rauschen je Stern; nur als Versuch, nicht als Empfehlung.

---

## Was ich nicht klären konnte

- Auswirkung beider Befunde auf die Ergebnisbilder (bräuchte gezielte Vergleichsläufe).
- Ob die FWHM im reparierten Regime überhaupt dem Seeing folgt; mein Vergleichsschätzer ist nicht unabhängig geprüft.
- Warum IC5070 und M16 mit Dark nicht bei 14,2 liegen, und warum `IC434-sp` trotz Sensormuster bei 12,6 bleibt.
- Warum die Kosmetik-Korrektur der alten Läufe die negativen Löcher nicht beseitigt hat.
- Welche Änderung zwischen September und Dezember die Ringregel von „alle verworfen“ auf „ein Drittel besteht“ gebracht hat.
- Ob die FWHM-Ablehnung aus `runner_phase_quality_analysis.cpp` im `reconstruct`-Pfad aktiv ist.
- Lauf `M66-E`.

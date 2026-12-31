# PCC-Sättigungsregel: Vergleich an vorhandenen Bildern

> **Stand:** Vergleich vom 30.12.2026. Variante B ist seit edaefbe7, d6c48ee0 und 5f61a60e eingebaut: `pcc.saturation_rule: white_level` mit `pcc.saturation_white_fraction`. Vorgabe bleibt `percentile` (Variante A). Zeilennummern beziehen sich auf den Stand davor (f943179f). Grundlage ist die [Analyse zu FWHM und PCC-Sternen](analyse_fwhm_pcc_2026-12-30_de.md).

Nur Analyse: kein Code geändert, kein Lauf, kein Backend; Laufordner nur gelesen. Alle Zahlen stammen aus einem Nachbau der Sternauswahl und des Fits, nicht aus neuen Läufen.

## Antwort

**Nützt die geänderte Sättigungsregel (B) allen Objekten?** Nein. Belegt ist der Nutzen für M66. Bei den sternreichen Objekten ändert sie wenig, bei einem M31-Lauf mit beschädigten Sternkernen verschiebt sie die Faktoren in die falsche Richtung.

| Objekt | B gegen heute | Grundlage |
|---|---|---|
| M66 | besser | Farbfehler R/G 6,1 → 3,6 % und 3,5 → 2,3 %, B/G 6,9 → 3,7 % und 3,9 → 2,9 %; Unterschied der zwei Läufe im Rot-Faktor 4,1 → 0,9 % |
| M31 (cosmfix, nocosm) | gleich | Farbfehler ändert sich um höchstens 0,13 Prozentpunkte, Faktoren um höchstens 0,5 % |
| M31 (darkscale) | Faktoren schlechter | helle Sterne sind im Stack verfälscht; Abstand zu cosmfix wächst von 4,5/4,4 auf 5,5/6,3 % |
| M42, IC5070, Canon | gleich | Farbfehler ändert sich um höchstens 0,35 Punkte |
| IC434 | gleich bis leicht besser | R/G 1,6 → 1,3 %, B/G 1,75 → 1,66 % |
| M16 | gemischt | R/G 2,6 → 2,0 %, B/G 3,5 → 3,7 %; Blau bleibt durch `k_max` gekappt |
| M104, IC4605 | Hinweis auf besser | M104 R/G 2,7 → 2,2 %; IC4605 9,8 → 7,4 %. Der Nachbau trifft diese Läufe nicht |
| M45 | nicht entscheidbar | Farbfehler 15 bis 22 % in allen Varianten |

- **Allgemein tragfähig ist keine Variante ohne Einschränkung.** B ist die am besten begründete Änderung: großer Gewinn im sternarmen Feld, sonst kleine Änderungen. Voraussetzung sind unbeschädigte Sternkerne.
- **C (neue Ringregel) und D (gelockerte Überdeckung)** bringen bei M66, M104 und IC4605 weitere Sterne. C verschlechtert B/G bei M42 (1,8 → 2,3 %) und M16 (3,5 → 5,5 %). D ist gemischt: bei M42 und IC434 in B/G besser, bei IC5070 in R/G schlechter.
- **Lohnt sich eine Codeänderung?** Für sternarme Felder ja, als B allein. Für die übrigen Objekte ist kein nennenswerter Nutzen belegt. C und D sind nicht reif für eine Übernahme.

Unterschiede unter etwa 0,3 Prozentpunkten werte ich als gleich. Das ist eine Setzung; für die zweite Kreuzvalidierung habe ich keine Fehlerbalken gerechnet.

## Kurznamen der Läufe

M66-A und M66-B sind zwei Läufe derselben Aufnahmen vom 27.12. und 26.12. Bei den übrigen steht hinter dem Objekt ein Stichwort zur Fassung des Laufs, zum Beispiel M31-nocosm (ohne Kosmetik-Korrektur), M31-cosmfix (mit der heutigen) und M31-darkscale (mit der älteren).

## Regeln

Vor dem Vergleich festgelegt, für alle Objekte gleich:

- **A:** heutige Regel, 99,9. Perzentil der positiven Pixel mal 0,995.
- **B50, B70, B90:** Stern verworfen, wenn das Maximum im 3×3 in einem Kanal 50, 70 oder 90 % des Weißpegels W erreicht. W = Rohmaximum − Median des Master-Darks (ohne Dark: Rohmaximum).
- **C:** B70, dazu neue Ringregel: höchstens 5 % der Ringpixel über Median + 3 σ und Ringstreuung höchstens das Doppelte des Medians aller Sterne, in jedem Kanal.
- **D:** B70, Überdeckung aus der Datenmaske aller drei Kanäle statt der gemeinsamen Überdeckung aller Frames; Mindestanteile 0,85 und 0,70 wie heute.
- **CD:** C und D zusammen.
- **B20:** nachträglich ergänzt, nachdem ich die Residuenkurven gesehen hatte. Nur zur Einordnung, kein Beleg.

## Trifft der Nachbau die Läufe?

| Objekt | Eingang | Sterne Lauf / Nachbau | k_R Lauf / Nachbau | k_B Lauf / Nachbau | Residuum Lauf / Nachbau | Urteil |
|---|---|---|---|---|---|---|
| M66-A | bge_linear | 16 / 16 | 1.926 / 1.938 | 2.400 / 2.400 | 0.081 / 0.080 | trifft |
| M66-B | bge_linear | 20 / 20 | 2.015 / 2.022 | 2.400 / 2.400 | 0.042 / 0.041 | trifft |
| M31-cosmfix | solve | 737 / 737 | 2.125 / 2.128 | 2.273 / 2.269 | 0.109 / 0.109 | trifft |
| M31-nocosm | solve | 723 / 723 | 2.177 / 2.181 | 2.313 / 2.317 | 0.103 / 0.102 | trifft |
| M31-darkscale | solve | 878 / 878 | 2.228 / 2.229 | 2.373 / 2.374 | 0.131 / 0.130 | trifft |
| M42-sp | solve | 349 / 345 | 1.124 / 1.126 | 1.914 / 1.931 | 0.250 / 0.246 | trifft |
| M16-k | solve | 1242 / 1246 | 1.624 / 1.632 | 2.400 / 2.400 | 0.334 / 0.338 | trifft |
| IC434-base | bge_linear | 388 / 388 | 0.960 / 0.960 | 1.669 / 1.668 | 0.245 / 0.250 | trifft |
| IC5070-C | solve | 391 / 390 | 1.178 / 1.180 | 2.012 / 2.019 | 0.111 / 0.111 | trifft |
| M45-hlring | solve | 169 / 167 | 2.005 / 2.057 | 2.227 / 2.400 | 0.548 / 0.564 | trifft NICHT |
| IC4605-off2 | solve | 133 / 78 | 1.679 / 2.023 | 1.980 / 2.400 | 0.313 / 0.245 | trifft NICHT |
| M104-on | solve | 146 / 89 | 1.664 / 2.028 | 1.945 / 2.400 | 0.161 / 0.170 | trifft NICHT |
| Canon-base | solve | 205 / 205 | 1.417 / 1.417 | 1.754 / 1.755 | 0.142 / 0.141 | trifft |

- Zehn der 13 Läufe trifft er auf höchstens 1,2 % der Sternzahl und 1 % der Faktoren.
- **M45:** Sternzahl passt (167 zu 169), die Faktoren weichen um 3 und 8 % ab. Das liegt innerhalb der Bootstrap-Unsicherheit dieses Fits (3 und 9 %).
- **M104, IC4605 (September):** weder Sternzahl noch Faktoren passen. `measure_stars` ist im Stand vom 25.09. gleich dem heutigen. Der Code enthält eine Dämpfung der Faktoren über den Hintergrund-Farbwächter („Adaptive damping“), die ich nicht nachgebaut habe; sie könnte die Faktoren erklären, nicht die Sternzahl. Ursache offen. Beide Objekte zählen hier nur als Hinweis.
- Die Zählwerte im `run.log` passen, zum Beispiel M42: Sättigung 256 im Log, 257 im Nachbau; Überdeckung 1332 zu 1332; Ring 285 zu 288.

## Weißpegel

| Objekt | Rohmaximum | Dark-Median | W = roh - Dark | Plateau im Lauf (R/G/B) | Bildmaximum | P99,9 heute (R/G/B) | P99,9 / W |
|---|---|---|---|---|---|---|---|
| M66-A | 4095 | 200 | 3895 | nicht gefunden | 3935 | 11/14/11 | 0.4 % |
| M66-B | 4095 | 200 | 3895 | nicht gefunden | 3973 | 11/15/11 | 0.4 % |
| M31-cosmfix | 4095 | 198 | 3897 | 3887/3891/3892 | 3907 | 115/222/90 | 5.7 % |
| M31-nocosm | 4095 | 198 | 3897 | 3894/3892/3888 | 3904 | 110/221/91 | 5.7 % |
| M31-darkscale | 4095 | 198 | 3897 | 3881/3889/3870 | 3908 | 98/209/77 | 5.4 % |
| M42-sp | 4095 | 200 | 3895 | 3879/3883/3874 | 4764 | 443/543/317 | 14.0 % |
| M16-k | 4095 | 0 | 4095 | Feld fehlt (alter Lauf) | 5967 | 251/271/229 | 6.6 % |
| IC434-base | 4095 | 199 | 3896 | 3891/3892/3894 | 4025 | 393/484/307 | 12.4 % |
| IC5070-C | 4095 | 0 | 4095 | Feld fehlt (alter Lauf) | 4096 | 473/501/389 | 12.2 % |
| M45-hlring | 4095 | 0 | 4095 | nicht gefunden | 4113 | 416/430/402 | 10.5 % |
| IC4605-off2 | 4095 | 198 | 3897 | Feld fehlt (alter Lauf) | 3899 | 45/74/38 | 1.9 % |
| M104-on | 4095 | 200 | 3895 | Feld fehlt (alter Lauf) | 3896 | 27/48/22 | 1.2 % |
| Canon-base | 15306 | 0 | 15306 | 15289/15263/15217 | 15898 | 10358/13022/10579 | 85.1 % |

- W = Rohmaximum − Dark-Median stimmt mit dem im Lauf gefundenen Plateau auf 0,7 % überein, bei Dwarf (12 Bit) und Canon (Rohmaximum 15306). Normalisierung, Stacking und BGE verschieben den Pegel in diesen Läufen also kaum.
- Einzelne Pixel liegen über W (M42 bis 4764, M16 bis 5967). Das Bildmaximum eignet sich deshalb nicht als Weißpegel.
- Die heutige Schwelle liegt je nach Objekt zwischen 0,4 % (M66) und 85 % (Canon) des Weißpegels. Sie misst die Sterndichte und den Nebelanteil, nicht die Sättigung.

**Plateau-Erkennung (66667055, 0e9342b6):** als alleinige Quelle nicht geeignet. Nachgerechnet auf die Kanäle, ohne die Zusatzprüfung aus 0e9342b6:

| Objekt | Plateau-Nachbau R/G/B |
|---|---|
| M66-A | 0/0/0 |
| M66-B | 0/0/0 |
| M31-cosmfix | 3887/3891/3892 |
| M31-nocosm | 3894/3892/3888 |
| M31-darkscale | 3881/3889/3870 |
| M42-sp | 3879/3883/3874 |
| M16-k | 691/0/0 |
| IC434-base | 3891/3892/3894 |
| IC5070-C | 4095/4095/4095 |
| Canon-base | 15289/15263/15217 |
| M45-hlring | 0/4061/0 |
| M104-on | 0/0/0 |
| IC4605-off2 | 3897/3897/3896 |

Sie findet bei M66 und M104 nichts, bei M45 nur einen Kanal und meldet bei M16 für Rot einen falschen Wert (691). Wo sie in allen drei Kanälen anspricht, passt sie zu W.

## Wirkung der Einzelregeln

| Objekt | im Bild | "Saettigung" heute | ueber 20/50/70/90 % W | Ueberdeckung gemeinsam / Daten (Anteil Leinwand) | Ring alt verwirft | Ring neu verwirft |
|---|---|---|---|---|---|---|
| M66-A | 345 | 137 | 8/3/2/1 | 37 % / 68 % | 73 % | 5 % |
| M66-B | 345 | 126 | 8/3/2/1 | 37 % / 68 % | 67 % | 5 % |
| M31-cosmfix | 1993 | 572 | 119/49/36/23 | 85 % / 96 % | 43 % | 34 % |
| M31-nocosm | 1992 | 583 | 118/50/37/24 | 85 % / 96 % | 44 % | 27 % |
| M31-darkscale | 1985 | 317 | 65/28/16/15 | 85 % / 96 % | 42 % | 34 % |
| M42-sp | 2222 | 257 | 189/95/70/46 | 37 % / 71 % | 54 % | 36 % |
| M16-k | 11927 | 973 | 53/13/6/2 | 26 % / 66 % | 52 % | 49 % |
| IC434-base | 2101 | 366 | 183/88/70/52 | 49 % / 73 % | 59 % | 18 % |
| IC5070-C | 18222 | 469 | 216/60/38/23 | 11 % / 40 % | 65 % | 61 % |
| M45-hlring | 2164 | 135 | 31/7/1/1 | 43 % / 70 % | 52 % | 1 % |
| IC4605-off2 | 2353 | 188 | 7/4/2/1 | 45 % / 79 % | 90 % | 10 % |
| M104-on | 1092 | 231 | 12/5/3/2 | 41 % / 75 % | 76 % | 7 % |
| Canon-base | 635 | 147 | 459/190/161/131 | 85 % / 97 % | 59 % | 36 % |

| Objekt | A | B20 | B50 | B70 | B90 | C | D | CD |
|---|---|---|---|---|---|---|---|---|
| M66-A | 16 | 26 | 26 | 26 | 26 | 91 | 114 | 208 |
| M66-B | 20 | 32 | 32 | 32 | 32 | 91 | 109 | 208 |
| M31-cosmfix | 737 | 956 | 978 | 978 | 978 | 1132 | 1080 | 1263 |
| M31-nocosm | 723 | 948 | 970 | 970 | 970 | 1240 | 1072 | 1385 |
| M31-darkscale | 878 | 995 | 1001 | 1001 | 1001 | 1134 | 1102 | 1267 |
| M42-sp | 345 | 356 | 365 | 366 | 366 | 499 | 662 | 944 |
| M16-k | 1246 | 1387 | 1389 | 1389 | 1389 | 1487 | 3215 | 3371 |
| IC434-base | 388 | 425 | 433 | 434 | 434 | 834 | 726 | 1166 |
| IC5070-C | 390 | 415 | 425 | 425 | 425 | 479 | 1804 | 1984 |
| M45-hlring | 167 | 194 | 205 | 205 | 205 | 426 | 326 | 620 |
| IC4605-off2 | 78 | 83 | 83 | 83 | 83 | 755 | 445 | 1331 |
| M104-on | 89 | 112 | 112 | 112 | 112 | 427 | 362 | 686 |
| Canon-base | 205 | 85 | 194 | 200 | 208 | 298 | 232 | 347 |

Heller als 12 mag:

| Objekt | A | B20 | B50 | B70 | B90 | C | D | CD |
|---|---|---|---|---|---|---|---|---|
| M66-A | 0 | 1 | 1 | 1 | 1 | 19 | 20 | 47 |
| M66-B | 0 | 4 | 4 | 4 | 4 | 19 | 15 | 46 |
| M31-cosmfix | 3 | 161 | 183 | 183 | 183 | 270 | 204 | 303 |
| M31-nocosm | 0 | 160 | 182 | 182 | 182 | 290 | 205 | 327 |
| M31-darkscale | 74 | 190 | 196 | 196 | 196 | 282 | 219 | 315 |
| M42-sp | 48 | 59 | 68 | 69 | 69 | 142 | 126 | 254 |
| M16-k | 75 | 214 | 216 | 216 | 216 | 263 | 515 | 576 |
| IC434-base | 23 | 60 | 68 | 69 | 69 | 195 | 140 | 289 |
| IC5070-C | 60 | 85 | 95 | 95 | 95 | 108 | 394 | 433 |
| M45-hlring | 84 | 111 | 122 | 122 | 122 | 233 | 167 | 310 |
| IC4605-off2 | 9 | 13 | 13 | 13 | 13 | 140 | 78 | 246 |
| M104-on | 2 | 23 | 23 | 23 | 23 | 95 | 70 | 161 |
| Canon-base | 38 | 9 | 28 | 33 | 41 | 44 | 40 | 54 |

- B50, B70 und B90 wählen bei fast allen Objekten dieselben Sterne. Die hellsten Sterne scheitern schon an Ring- oder Überdeckungsregel. Welcher Sicherheitsabstand richtig ist, lässt sich mit B daher nicht entscheiden.
- Bei der Canon-Serie liegt die heutige Schwelle bereits nahe am Weißpegel; B70 entfernt dort sogar fünf Sterne.

## Faktoren und Unsicherheit

Rot-Faktor vor der Kappung:

| Objekt | A | B20 | B50 | B70 | B90 | C | D | CD |
|---|---|---|---|---|---|---|---|---|
| M66-A | 1.938 | 2.048 | 2.048 | 2.048 | 2.048 | 2.070 | 2.092 | 2.083 |
| M66-B | 2.022 | 2.067 | 2.067 | 2.067 | 2.067 | 2.082 | 2.094 | 2.089 |
| M31-cosmfix | 2.128 | 2.140 | 2.139 | 2.139 | 2.139 | 2.138 | 2.141 | 2.140 |
| M31-nocosm | 2.181 | 2.174 | 2.172 | 2.172 | 2.172 | 2.174 | 2.173 | 2.174 |
| M31-darkscale | 2.229 | 2.261 | 2.263 | 2.263 | 2.263 | 2.271 | 2.262 | 2.269 |
| M42-sp | 1.126 | 1.127 | 1.130 | 1.130 | 1.130 | 1.129 | 1.130 | 1.131 |
| M16-k | 1.632 | 1.617 | 1.617 | 1.617 | 1.617 | 1.596 | 1.606 | 1.595 |
| IC434-base | 0.960 | 0.968 | 0.969 | 0.969 | 0.969 | 0.976 | 0.977 | 0.980 |
| IC5070-C | 1.180 | 1.181 | 1.182 | 1.182 | 1.182 | 1.162 | 1.180 | 1.175 |
| M45-hlring | 2.057 | 2.080 | 2.106 | 2.106 | 2.106 | 2.147 | 2.054 | 2.117 |
| IC4605-off2 | 2.023 | 1.942 | 1.942 | 1.942 | 1.942 | 1.898 | 1.874 | 1.855 |
| M104-on | 2.028 | 2.002 | 2.002 | 2.002 | 2.002 | 2.018 | 2.034 | 2.014 |
| Canon-base | 1.417 | 1.399 | 1.415 | 1.416 | 1.416 | 1.416 | 1.422 | 1.417 |

Blau-Faktor vor der Kappung:

| Objekt | A | B20 | B50 | B70 | B90 | C | D | CD |
|---|---|---|---|---|---|---|---|---|
| M66-A | 2.410 | 2.413 | 2.413 | 2.413 | 2.413 | 2.335 | 2.314 | 2.335 |
| M66-B | 2.419 | 2.397 | 2.397 | 2.397 | 2.397 | 2.336 | 2.326 | 2.341 |
| M31-cosmfix | 2.269 | 2.264 | 2.269 | 2.269 | 2.269 | 2.261 | 2.271 | 2.258 |
| M31-nocosm | 2.317 | 2.301 | 2.306 | 2.306 | 2.306 | 2.300 | 2.306 | 2.298 |
| M31-darkscale | 2.374 | 2.417 | 2.421 | 2.421 | 2.421 | 2.425 | 2.417 | 2.422 |
| M42-sp | 1.931 | 1.926 | 1.919 | 1.919 | 1.919 | 1.908 | 1.936 | 1.913 |
| M16-k | 3.148 | 3.124 | 3.123 | 3.123 | 3.123 | 3.023 | 3.112 | 3.037 |
| IC434-base | 1.668 | 1.675 | 1.672 | 1.673 | 1.673 | 1.668 | 1.680 | 1.670 |
| IC5070-C | 2.019 | 2.015 | 2.014 | 2.014 | 2.014 | 1.999 | 2.023 | 2.012 |
| M45-hlring | 2.472 | 2.345 | 2.346 | 2.346 | 2.346 | 2.386 | 2.371 | 2.341 |
| IC4605-off2 | 2.641 | 2.698 | 2.698 | 2.698 | 2.698 | 2.819 | 2.821 | 2.796 |
| M104-on | 2.465 | 2.491 | 2.491 | 2.491 | 2.491 | 2.497 | 2.490 | 2.499 |
| Canon-base | 1.755 | 1.718 | 1.748 | 1.752 | 1.754 | 1.761 | 1.751 | 1.760 |

Bootstrap-Unsicherheit Rot in %:

| Objekt | A | B20 | B50 | B70 | B90 | C | D | CD |
|---|---|---|---|---|---|---|---|---|
| M66-A | 5.0 | 2.6 | 2.6 | 2.6 | 2.6 | 1.2 | 0.9 | 0.8 |
| M66-B | 2.6 | 1.6 | 1.6 | 1.6 | 1.6 | 1.1 | 1.0 | 0.8 |
| M31-cosmfix | 0.5 | 0.4 | 0.4 | 0.4 | 0.4 | 0.3 | 0.3 | 0.3 |
| M31-nocosm | 0.5 | 0.4 | 0.4 | 0.4 | 0.4 | 0.3 | 0.3 | 0.3 |
| M31-darkscale | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 | 0.5 |
| M42-sp | 0.3 | 0.3 | 0.2 | 0.3 | 0.3 | 0.2 | 0.3 | 0.2 |
| M16-k | 0.5 | 0.4 | 0.4 | 0.4 | 0.4 | 0.4 | 0.3 | 0.3 |
| IC434-base | 0.6 | 0.6 | 0.5 | 0.5 | 0.5 | 0.3 | 0.4 | 0.3 |
| IC5070-C | 0.5 | 0.6 | 0.5 | 0.5 | 0.5 | 0.4 | 0.2 | 0.2 |
| M45-hlring | 3.0 | 1.9 | 2.0 | 2.0 | 2.0 | 1.7 | 2.6 | 1.4 |
| IC4605-off2 | 9.3 | 7.2 | 7.2 | 7.2 | 7.2 | 0.9 | 2.0 | 0.7 |
| M104-on | 2.4 | 1.5 | 1.5 | 1.5 | 1.5 | 0.6 | 0.8 | 0.5 |
| Canon-base | 0.4 | 1.5 | 0.4 | 0.4 | 0.4 | 0.3 | 0.4 | 0.3 |

Bootstrap-Unsicherheit Blau in %:

| Objekt | A | B20 | B50 | B70 | B90 | C | D | CD |
|---|---|---|---|---|---|---|---|---|
| M66-A | 3.2 | 2.7 | 2.7 | 2.7 | 2.7 | 1.3 | 0.8 | 0.7 |
| M66-B | 2.7 | 2.0 | 2.0 | 2.0 | 2.0 | 1.5 | 0.9 | 0.8 |
| M31-cosmfix | 0.5 | 0.4 | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 |
| M31-nocosm | 0.5 | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 |
| M31-darkscale | 0.6 | 0.6 | 0.7 | 0.7 | 0.7 | 0.7 | 0.5 | 0.6 |
| M42-sp | 0.4 | 0.4 | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 | 0.2 |
| M16-k | 0.6 | 0.6 | 0.6 | 0.6 | 0.6 | 0.4 | 0.5 | 0.3 |
| IC434-base | 0.6 | 0.5 | 0.5 | 0.5 | 0.5 | 0.3 | 0.2 | 0.2 |
| IC5070-C | 0.5 | 0.5 | 0.6 | 0.6 | 0.6 | 0.4 | 0.3 | 0.3 |
| M45-hlring | 9.0 | 4.9 | 4.5 | 4.5 | 4.5 | 3.4 | 3.7 | 3.0 |
| IC4605-off2 | 16.3 | 10.2 | 10.2 | 10.2 | 10.2 | 1.1 | 2.3 | 0.9 |
| M104-on | 2.3 | 1.4 | 1.4 | 1.4 | 1.4 | 0.6 | 1.0 | 0.5 |
| Canon-base | 0.4 | 1.2 | 0.4 | 0.4 | 0.4 | 0.3 | 0.4 | 0.2 |

Kappung durch `k_max` 2,4 (Buchstabe = gekappter Kanal):

```
M66-A {'A': 'B', 'B20': 'B', 'B50': 'B', 'B70': 'B', 'B90': 'B'}
  M66-B {'A': 'B'}
  M31-cosmfix {}
  M31-nocosm {}
  M31-darkscale {'B20': 'B', 'B50': 'B', 'B70': 'B', 'B90': 'B', 'C': 'B', 'D': 'B', 'CD': 'B'}
  M42-sp {}
  M16-k {'A': 'B', 'B20': 'B', 'B50': 'B', 'B70': 'B', 'B90': 'B', 'C': 'B', 'D': 'B', 'CD': 'B'}
  IC434-base {}
  IC5070-C {}
  M45-hlring {'A': 'B'}
  IC4605-off2 {'A': 'B', 'B20': 'B', 'B50': 'B', 'B70': 'B', 'B90': 'B', 'C': 'B', 'D': 'B', 'CD': 'B'}
  M104-on {'A': 'B', 'B20': 'B', 'B50': 'B', 'B70': 'B', 'B90': 'B', 'C': 'B', 'D': 'B', 'CD': 'B'}
  Canon-base {}
```

- Bei M16 liegt der Blau-Faktor vor der Kappung bei 3,0 bis 3,15. Die Kappung auf 2,4 verändert die Farbe dort weit stärker als jede Sternauswahl.
- Bei M66 fällt Blau mit C und D auf 2,31 bis 2,34 und wird nicht mehr gekappt.

Residuum ungeclippt:

| Objekt | A | B20 | B50 | B70 | B90 | C | D | CD |
|---|---|---|---|---|---|---|---|---|
| M66-A | 0.117 | 0.102 | 0.102 | 0.102 | 0.102 | 0.123 | 0.137 | 0.155 |
| M66-B | 0.142 | 0.129 | 0.129 | 0.129 | 0.129 | 0.123 | 0.139 | 0.152 |
| M31-cosmfix | 0.128 | 0.125 | 0.126 | 0.126 | 0.126 | 0.128 | 0.127 | 0.129 |
| M31-nocosm | 0.122 | 0.121 | 0.123 | 0.123 | 0.123 | 0.125 | 0.123 | 0.126 |
| M31-darkscale | 0.143 | 0.146 | 0.146 | 0.146 | 0.146 | 0.150 | 0.146 | 0.152 |
| M42-sp | 0.412 | 0.414 | 0.416 | 0.416 | 0.416 | 0.456 | 0.381 | 0.423 |
| M16-k | 0.741 | 0.733 | 0.733 | 0.733 | 0.733 | 0.596 | 0.723 | 0.651 |
| IC434-base | 0.302 | 0.316 | 0.320 | 0.320 | 0.320 | 0.345 | 0.322 | 0.353 |
| IC5070-C | 0.579 | 0.561 | 0.554 | 0.554 | 0.554 | 0.621 | 0.715 | 0.684 |
| M45-hlring | 0.834 | 0.753 | 0.731 | 0.731 | 0.731 | 0.725 | 0.699 | 0.711 |
| IC4605-off2 | 0.670 | 0.646 | 0.646 | 0.646 | 0.646 | 0.528 | 0.583 | 0.575 |
| M104-on | 0.192 | 0.187 | 0.187 | 0.187 | 0.187 | 0.200 | 0.211 | 0.227 |
| Canon-base | 0.228 | 0.266 | 0.228 | 0.228 | 0.227 | 0.231 | 0.212 | 0.232 |

Residuum geclippt:

| Objekt | A | B20 | B50 | B70 | B90 | C | D | CD |
|---|---|---|---|---|---|---|---|---|
| M66-A | 0.080 | 0.070 | 0.070 | 0.070 | 0.070 | 0.090 | 0.086 | 0.117 |
| M66-B | 0.041 | 0.068 | 0.068 | 0.068 | 0.068 | 0.095 | 0.098 | 0.115 |
| M31-cosmfix | 0.109 | 0.105 | 0.106 | 0.106 | 0.106 | 0.111 | 0.105 | 0.111 |
| M31-nocosm | 0.102 | 0.102 | 0.104 | 0.104 | 0.104 | 0.104 | 0.103 | 0.103 |
| M31-darkscale | 0.130 | 0.133 | 0.132 | 0.132 | 0.132 | 0.136 | 0.132 | 0.137 |
| M42-sp | 0.246 | 0.252 | 0.254 | 0.254 | 0.254 | 0.286 | 0.240 | 0.274 |
| M16-k | 0.338 | 0.363 | 0.363 | 0.363 | 0.363 | 0.332 | 0.342 | 0.340 |
| IC434-base | 0.250 | 0.257 | 0.257 | 0.257 | 0.257 | 0.281 | 0.264 | 0.279 |
| IC5070-C | 0.111 | 0.117 | 0.118 | 0.118 | 0.118 | 0.127 | 0.146 | 0.141 |
| M45-hlring | 0.564 | 0.375 | 0.357 | 0.357 | 0.357 | 0.370 | 0.375 | 0.431 |
| IC4605-off2 | 0.245 | 0.263 | 0.263 | 0.263 | 0.263 | 0.316 | 0.359 | 0.352 |
| M104-on | 0.170 | 0.158 | 0.158 | 0.158 | 0.158 | 0.133 | 0.154 | 0.155 |
| Canon-base | 0.141 | 0.143 | 0.130 | 0.137 | 0.140 | 0.133 | 0.142 | 0.139 |

Das Residuum taugt nicht zur Rangfolge, weil jede Variante es an anderen Sternen misst. Bei M66 steigt das geclippte Residuum mit mehr Sternen, obwohl die Vorhersage besser wird.

Temperaturbereich:

| Objekt | A | B70 | C | D |
|---|---|---|---|---|
| M66-A | 3683/5553/6474 | 3823/5676/6558 | 3836/5747/6912 | 3839/5867/6921 |
| M66-B | 3618/5526/6983 | 3714/5594/6945 | 3836/5747/6912 | 3834/5828/6892 |
| M31-cosmfix | 4154/5852/6900 | 4118/5879/7114 | 4045/5877/7209 | 4104/5879/7118 |
| M31-nocosm | 4183/5885/6910 | 4114/5883/7116 | 4045/5888/7212 | 4104/5890/7115 |
| M31-darkscale | 4180/5894/7009 | 4120/5876/7117 | 4012/5862/7222 | 4105/5887/7117 |
| M42-sp | 2743/4601/6531 | 2763/4656/6784 | 2596/4651/7413 | 2838/4658/6773 |
| M16-k | 2000/4453/6555 | 2002/4395/6605 | 2151/4624/6836 | 2022/4542/6795 |
| IC434-base | 3221/4812/6445 | 3089/4861/6635 | 3066/4869/6915 | 3110/4876/6651 |
| IC5070-C | 2154/5409/6834 | 2173/5469/7302 | 2133/5289/7183 | 2000/5199/7341 |
| M45-hlring | 3358/4970/6371 | 3397/5148/8006 | 3481/5249/8192 | 3484/5144/7885 |
| IC4605-off2 | 2428/3387/4979 | 2437/3421/5085 | 2587/3904/5868 | 2571/3792/5679 |
| M104-on | 4357/5630/6557 | 4068/5616/6625 | 4173/5631/6806 | 4200/5720/6828 |
| Canon-base | 2464/4272/6215 | 2449/4229/6070 | 2448/4148/5950 | 2560/4320/6194 |

## Kreuzvalidierung

**Erste Prüfung:** Prüfsterne sind die Sterne, die alle Varianten gemeinsam haben; die Hälfte wird zurückgehalten. Diese Prüfung ist schief: A verliert die Hälfte seiner Sterne, die anderen behalten ihre zusätzlichen. Außerdem sind die Prüfsterne schwache Sterne aus dem Bereich von A. Ich stütze die Antwort deshalb nicht darauf.

R/G in %:

| Objekt | A | B20 | B50 | B70 | B90 | C | D | CD |
|---|---|---|---|---|---|---|---|---|
| M66-A | 8.54 | 6.20 | 6.20 | 6.20 | 6.20 | 5.99 | 6.12 | 6.12 |
| M66-B | 4.72 | 3.36 | 3.36 | 3.36 | 3.36 | 3.82 | 3.69 | 3.67 |
| M31-cosmfix | 0.95 | 0.77 | 0.78 | 0.78 | 0.78 | 0.71 | 0.84 | 0.70 |
| M31-nocosm | 1.08 | 0.57 | 0.56 | 0.56 | 0.56 | 0.54 | 0.55 | 0.52 |
| M31-darkscale | 1.12 | 2.92 | 3.02 | 3.02 | 3.02 | 3.17 | 2.83 | 3.03 |
| M42-sp | 0.54 | 0.57 | 0.69 | 0.70 | 0.70 | 0.40 | 0.80 | 0.50 |
| M16-k | 2.30 | 1.13 | 1.10 | 1.10 | 1.10 | 1.10 | 0.58 | 0.75 |
| IC434-base | 0.87 | 1.29 | 1.35 | 1.37 | 1.37 | 1.61 | 1.86 | 2.02 |
| IC5070-C | 1.21 | 1.26 | 1.19 | 1.19 | 1.19 | 0.63 | 1.64 | 1.09 |
| M45-hlring | 7.26 | 6.43 | 7.46 | 7.46 | 7.46 | 7.63 | 5.23 | 6.28 |
| IC4605-off2 | 5.48 | 4.72 | 4.72 | 4.72 | 4.72 | 3.16 | 2.94 | 2.96 |
| M104-on | 3.68 | 2.55 | 2.55 | 2.55 | 2.55 | 1.75 | 1.90 | 1.86 |
| Canon-base | 0.91 | 1.31 | 0.90 | 0.91 | 0.90 | 0.62 | 0.79 | 0.62 |

B/G in %:

| Objekt | A | B20 | B50 | B70 | B90 | C | D | CD |
|---|---|---|---|---|---|---|---|---|
| M66-A | 5.65 | 3.97 | 3.97 | 3.97 | 3.97 | 3.32 | 3.42 | 3.06 |
| M66-B | 4.87 | 2.89 | 2.89 | 2.89 | 2.89 | 2.46 | 2.60 | 2.28 |
| M31-cosmfix | 1.80 | 1.32 | 1.41 | 1.41 | 1.41 | 0.96 | 1.47 | 0.98 |
| M31-nocosm | 1.16 | 0.46 | 0.43 | 0.43 | 0.43 | 0.47 | 0.42 | 0.45 |
| M31-darkscale | 2.12 | 4.93 | 5.04 | 5.04 | 5.04 | 4.91 | 4.64 | 4.36 |
| M42-sp | 0.81 | 0.64 | 0.54 | 0.55 | 0.55 | 1.09 | 1.21 | 0.49 |
| M16-k | 2.92 | 1.78 | 1.78 | 1.78 | 1.78 | 1.61 | 1.30 | 0.97 |
| IC434-base | 1.22 | 1.04 | 0.98 | 0.99 | 0.99 | 0.67 | 1.01 | 0.62 |
| IC5070-C | 1.65 | 1.07 | 0.83 | 0.83 | 0.83 | 0.61 | 1.66 | 1.51 |
| M45-hlring | 15.10 | 10.64 | 9.37 | 9.37 | 9.37 | 8.10 | 8.24 | 7.12 |
| IC4605-off2 | 14.23 | 11.97 | 11.97 | 11.97 | 11.97 | 6.62 | 8.23 | 7.76 |
| M104-on | 3.48 | 2.48 | 2.48 | 2.48 | 2.48 | 1.95 | 2.39 | 2.05 |
| Canon-base | 2.53 | 2.19 | 2.43 | 2.52 | 2.53 | 2.42 | 2.51 | 2.35 |

**Zweite Prüfung (maßgeblich):** Jede Variante verliert dieselbe zufällige Hälfte aller Sterne, 60 Wiederholungen. Geprüft wird an zurückgehaltenen Sternen, unabhängig von der Ringregel (Spitze unter 70 % W, 3500 bis 8000 K), in drei Helligkeitsklassen mit gleichem Gewicht. Diese Prüfung habe ich nach der ersten ergänzt; die Varianten blieben unverändert. Angabe: Farbfehler R/G / B/G in %.

| Objekt | Prüfsterne 6-12 / 12-13 / 13-14 mag | A | B70 | C | D | CD |
|---|---|---|---|---|---|---|
| M66-A | 52 / 54 / 118 | 6.1 / 6.9 | 3.6 / 3.7 | 2.3 / 2.6 | 2.4 / 2.6 | 2.4 / 2.6 |
| M66-B | 53 / 53 / 121 | 3.5 / 3.9 | 2.3 / 2.9 | 2.1 / 2.6 | 2.2 / 2.6 | 2.0 / 2.6 |
| M31-cosmfix | 369 / 439 / 1004 | 1.3 / 1.2 | 1.2 / 1.1 | 1.2 / 1.1 | 1.2 / 1.1 | 1.2 / 1.1 |
| M31-nocosm | 369 / 439 / 1004 | 1.0 / 1.0 | 1.0 / 0.8 | 0.9 / 0.9 | 1.0 / 0.8 | 1.0 / 0.9 |
| M31-darkscale | 381 / 438 / 999 | 6.3 / 8.0 | 5.8 / 7.2 | 5.8 / 7.3 | 5.8 / 7.3 | 5.8 / 7.4 |
| M42-sp | 276 / 289 / 535 | 1.4 / 1.8 | 1.5 / 1.8 | 1.2 / 2.3 | 1.6 / 1.4 | 1.4 / 2.0 |
| M16-k | 773 / 1321 / 2714 | 2.6 / 3.5 | 2.0 / 3.7 | 1.6 / 5.5 | 1.7 / 3.8 | 1.6 / 5.1 |
| IC434-base | 278 / 329 / 660 | 1.6 / 1.7 | 1.3 / 1.7 | 1.2 / 1.8 | 1.3 / 1.3 | 1.5 / 1.7 |
| IC5070-C | 721 / 1153 / 2092 | 0.8 / 6.5 | 1.0 / 6.9 | 1.0 / 7.2 | 1.2 / 6.2 | 0.8 / 6.4 |
| Canon-base | 52 / 114 / 183 | 0.9 / 0.9 | 0.9 / 0.9 | 0.9 / 0.9 | 0.9 / 1.0 | 1.0 / 0.9 |
| M45-hlring | 271 / 140 / 200 | 14.7 / 21.8 | 16.3 / 20.9 | 17.9 / 22.0 | 14.8 / 20.8 | 16.8 / 21.2 |
| M104-on | 184 / 235 / 367 | 2.7 / 2.7 | 2.2 / 2.5 | 1.8 / 2.4 | 1.9 / 2.7 | 1.8 / 2.4 |
| IC4605-off2 | 166 / 277 / 557 | 9.8 / 12.0 | 7.4 / 9.8 | 2.8 / 4.2 | 2.4 / 4.0 | 1.7 / 3.5 |

- Die Prüfsterne liegen auch außerhalb der gemeinsamen Überdeckung. Das kommt D und CD entgegen.
- Der Fehler enthält Abweichungen zwischen hellen und schwachen Sternen, die keine Auswahl beseitigt: bei IC5070 weichen die 13-14-mag-Sterne in B/G um rund 10 % ab, bei M31 darkscale die hellen um 9 bis 13 %.

## Wiederholbarkeit

Unterschied der Faktoren vor der Kappung zwischen zwei Läufen derselben Aufnahmen, in %:

| M66-A gegen M66-B | A: R 4.1 B 0.3 | B20: R 0.9 B 0.7 | B50: R 0.9 B 0.7 | B70: R 0.9 B 0.7 | B90: R 0.9 B 0.7 | C: R 0.6 B 0.0 | D: R 0.1 B 0.5 | CD: R 0.3 B 0.3 |
| M31-cosmfix gegen M31-nocosm | A: R 2.4 B 2.1 | B20: R 1.6 B 1.6 | B50: R 1.5 B 1.6 | B70: R 1.5 B 1.6 | B90: R 1.5 B 1.6 | C: R 1.6 B 1.7 | D: R 1.5 B 1.5 | CD: R 1.5 B 1.8 |
| M31-cosmfix gegen M31-darkscale | A: R 4.5 B 4.4 | B20: R 5.4 B 6.3 | B50: R 5.5 B 6.3 | B70: R 5.5 B 6.3 | B90: R 5.5 B 6.3 | C: R 5.9 B 6.8 | D: R 5.4 B 6.0 | CD: R 5.7 B 6.8 |

- M66: deutlich besser in Rot, in Blau 0,3 → 0,7 %. Es ist nur ein Laufpaar, und beide Läufe teilen die Aufnahmen; die Zahl prüft die Stabilität der Auswahl, nicht die Richtigkeit.
- M31 cosmfix gegen nocosm: 2,4/2,1 → 1,5/1,6 %.
- M31 cosmfix gegen darkscale: schlechter mit jeder neuen Variante.

## Sind helle Sterne verfälscht?

Aufgetragen ist ln(Bild/Gerade) gegen den Spitzenwert; Bezug sind die schwächeren Sterne des Objekts. Werte für 4000 bis 7500 K.

- **M31 ohne Kosmetik (nocosm):** Abweichung bis 90 % W höchstens 1 %. Eine Nichtlinearität unterhalb der Sättigung ist hier nicht zu sehen.
- **M31 mit heutiger Kosmetik (cosmfix):** B/G weicht ab 20 % W um 2 bis 4 % ab. Rot bleibt unter 2 %.
- **M31 darkscale (gleiche Config wie cosmfix, älterer Programmstand):** ab 2 % W Abweichungen von 5 bis 19 %. Die damalige Kosmetik-Korrektur ersetzte Kerne scharfer Sterne; e5012814 vom 22.12.2026 beschreibt und behebt genau das. Die heutige Perzentilregel hat einen Teil dieser Sterne nebenbei ausgeschlossen.
- **M42:** ab 10 % W R/G −2 bis −4 %, B/G +5 bis +6 %.
- **IC434:** ab 10 % W R/G rund −4 %, B/G unauffällig.
- **IC5070, M16:** B/G +10 bis +16 % bei den helleren Sternen, wenige Sterne je Klasse.
- **Canon:** unter 90 % W höchstens 4 %, darüber springt das Residuum auf +5 und +8 %. Hier ist die Sättigung sichtbar.
- **M66, M104:** bis 20 % W keine Abweichung über 3 %; darüber zu wenige Sterne.

Einen gemeinsamen Beginn der Nichtlinearität gibt es nicht. In M42, IC434, IC5070 und M16 kann der Trend auch von Rötung, Nebel im Ring oder der Temperaturschätzung aus dem Schwarzkörper kommen; das ist nicht getrennt. Für 90 % W spricht damit wenig: Die Canon-Daten zeigen die Störung direkt darüber, Reserve bleibt keine. 50 oder 70 % sind nach diesen Daten gleich gut.

## Objekte mit Nebel

| Objekt | C gegen B70 (R/G, B/G) | D gegen B70 (R/G, B/G) |
|---|---|---|
| M42 | 1,5 → 1,2 / 1,8 → 2,3 | 1,5 → 1,6 / 1,8 → 1,4 |
| IC434 | 1,3 → 1,3 / 1,7 → 1,8 | 1,3 → 1,3 / 1,7 → 1,3 |
| M16 | 2,0 → 1,6 / 3,7 → 5,5 | 2,0 → 1,7 / 3,7 → 3,8 |
| IC5070 | 1,0 → 1,0 / 6,9 → 7,2 | 1,0 → 1,2 / 6,9 → 6,2 |

C verschlechtert Blau bei M16 deutlich und bei M42 leicht. D zeigt bei keinem Nebelobjekt eine deutliche Verschlechterung, sein Vorteil ist aber durch die Wahl der Prüfsterne begünstigt.

## Was gegen eine Änderung spricht

- Der belegte Nutzen beschränkt sich auf ein Objekt mit zwei Läufen derselben Aufnahmen.
- B lässt Sterne zu, die durch andere Verarbeitungsschritte beschädigt sein können (M31 darkscale). Die heutige Regel verdeckt solche Fehler teilweise.
- Bei M16, M104 und IC4605 begrenzt `k_max` den Blau-Faktor in jeder Variante.
- Ob der Unterschied im fertigen Bild sichtbar ist, ist nicht geprüft.

## Empfehlung

1. B mit 70 % umsetzen, W aus Rohmaximum und Dark ableiten und an die PCC übergeben; Plateau nur als Gegenprobe. Ist W unbekannt, bei der heutigen Regel bleiben und das im Ereignis vermerken. Betroffen: `photometric_color_cal.cpp:656-659` und `:730-744`, dazu die Übergabe in `runner_downstream.cpp`.
2. Zählwerte der Regeln und die Sterntabelle als Artefakt schreiben, damit der Vergleich ohne Nachbau möglich ist.
3. C und D nicht übernehmen. D ist der aussichtsreichere Kandidat für eine eigene Prüfung.

**Nötiger Vergleich danach:** PCC mit alter und neuer Regel auf demselben linearen Stack, sonst gleiche Einstellungen, für M66, M31 (heutiger Programmstand), M42, M16, IC434 und Canon. Erwartung aus dieser Rechnung: Rot-Faktor M66 +2 bis +6 %, übrige Objekte unter 1 %. Größere Abweichungen sprechen gegen den Nachbau oder die Umsetzung. Zusätzlich je ein neuer Lauf für M104 und IC4605, weil deren alte Läufe nicht nachvollziehbar sind.

## Berichtigung zum ersten Bericht

- In der [Analyse](analyse_fwhm_pcc_2026-12-30_de.md) stand offen, warum die Kosmetik der alten Läufe die negativen Pixel nicht beseitigte. f5c513aa vom 19.12.2026, 22:50, hat die Korrektur erst in den Hauptlauf eingebaut; davor war der Schalter dort ohne Wirkung.
- Die Abweichung des Rot-Faktors beim M66-Lauf vom 24.09. (1,80 statt 1,91) ist weiterhin ungeklärt. Die Trefferaussage gilt dort nur für die Sternzahl.

## Offen

- Warum M104 und IC4605 (September) nicht getroffen werden.
- Ursache der Helligkeitstrends in M42, IC434, IC5070 und M16.
- M45: Ursache des großen Farbfehlers. 253 Sterne haben dort in mindestens einem Kanal keinen positiven Fluss.
- Fehlerbalken der zweiten Kreuzvalidierung und Sichtbarkeit im Bild.

Skripte, Messwerte je Stern und Diagramme der Auswertung liegen nicht im Repo.

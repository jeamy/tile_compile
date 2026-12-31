# Tile-Compile C++ Konfigurationsreferenz

Diese Dokumentation beschreibt alle Konfigurationsoptionen für `tile_compile.yaml` basierend auf der C++ Implementierung in `configuration.hpp` und den Schema-Dateien `tile_compile.schema.json` / `tile_compile.schema.yaml`.

**Quelle der Wahrheit für Defaults:** `include/tile_compile/config/configuration.hpp`  
**Schema-Version:** v3  
**Referenz:** Methodik v3.3

**Dokumentationsstand:**
- Single-Method-Pipeline: CFA Forward Drizzle + Multiband ist die einzige
  Rekonstruktionsmethode. Die alten `aqmh.*`-, Classic- und `method:`-Bloecke
  existieren nicht mehr.
- `data.bayer_pattern` ist standardmäßig `auto`; FITS-Header (`BAYERPAT`/`COLORTYP`) haben Vorrang vor dem Config-Wert.
- `output.crop_to_nonzero_bbox`, `reconstruction.keep_profile_cache_after_run` und `data.linear_required` entfernt: nie implementiert bzw. ohne Wirkung (der v2-Bandspeicher wird als Resume-Vorgaenger immer behalten; `linearity.enabled` ist das einzige Linearitaets-Gate). Die Legacy-Migration entfernt die Keys mit Warnung.
- `registration.blind_chain_drift_threshold_px`, `reconstruction.diagnostics.preview_forward_drizzle_uniform` und `reconstruction.diagnostics.persist_forward_drizzle_uniform_store` entfernt: Sie wurden nur in einem nicht mehr erreichbaren Registrierungs-/PREWARP-Pfad ausgewertet. Die Legacy-Migration entfernt die Keys mit Warnung.
- `reconstruction.clipping.min_fraction`, `min_n_eff` und `guard_fallback` entfernt: das Schritt-8-Veto des alten Pfads ist nicht Teil des v2-Kernels. Der Kernel hat kein nachgelagertes Veto: ohne Quellbeitrag bleibt ein Pixel unbelegt, unterhalb von `drizzle.min_clip_contributors` Kandidaten wird ungeclippt gewichtet gemittelt, sonst der gewichtete Mittelwert der Sigma-Clip-Ueberlebenden verwendet. Die Legacy-Migration entfernt die Keys mit Warnung.
- `bge.fit.robust_loss` und `bge.fit.huber_delta` sind als Benutzerparameter dokumentiert und konfigurierbar.
- `bge.min_valid_sample_fraction_for_apply` und `bge.min_valid_samples_for_apply` sind als kanalweise BGE-Apply-Grenzwerte dokumentiert.
- PCC-Dokumentation umfasst die aktiven Stabilitäts- und Apply-Parameter (`max_condition_number`, `max_residual_rms`, `chroma_strength`, `k_max`).
- `registration.max_blind_chain_depth`, `registration.blind_chain_strong_anchor_cc`, `pcc.apply_attenuation` und `hypermetric_stretch.color_strategy` entfernt (19.12.2026): Schalter ohne Wirkung (keine Blind-Chain geht tiefer als einen Schritt, der PCC-Fit ist immer diagonal, `color_strategy: auto` nahm ebenfalls `fixed_color_strategy`). Die Legacy-Migration entfernt die Keys mit Warnung.
- `bge.tile_weight_lambda_structure` ist auf den aktuellen Default `1.0` abgeglichen.
- Die Classic-/AQMH-Stacking-Parameter wurden entfernt; `stacking.common_overlap_required_fraction` lebt als `reconstruction.common_overlap_required_fraction` weiter (§1, §14).


**💡 Für praktische Beispiele und Anwendungsfälle siehe:** [Konfigurationsbeispiele & Best Practices](configuration_examples_practical_de.md)

## Bildqualität und Vergleich zweier Läufe

Nach erfolgreicher PCC schreibt der Runner `artifacts/image_quality.json`,
gemessen an den gespeicherten PCC-Ebenen vor dem Entrauschen, sonst an den
endgültigen linearen PCC-Ebenen: Median und Quartile des Halbwertsdurchmessers
und die Momentenbreite derselben gültigen Sternfenster (13×13 Pixel, lokaler
Ringhintergrund, vierfache bilineare Abtastung der Halbwertsfläche). Die FWHM
der Annotation behält ihre Definition. Mit eingeschalteter Kosmetik-Korrektur
pro Frame hält `artifacts/cosmetic_correction.json` je Frame fest, wie viele
Pixel geprüft, gesenkt und angehoben wurden und wie viele Hotpixel-Kandidaten
als Stern stehen blieben. `artifacts/dark_scale.json` enthält den Faktor, die
Streuung der Hotpixel-Verhältnisse sowie Faktoren und Anzahlen je CFA-Parität
und je zeitlicher Hälfte. Diese zusätzlichen Faktoren dienen nur der Diagnose;
angewendet wird weiterhin ein Faktor für die ganze Sitzung.

Zwei fertige Läufe mit demselben Ziel und demselben Pixelmaßstab vergleichen:

```sh
tile_compile_runner compare --reference /pfad/zur/referenz --candidate /pfad/zum/kandidaten
```

Der Befehl liest beide Läufe nur und gibt JSON auf der Standardausgabe aus. Er
nimmt aus beiden dieselbe PCC-Stufe: die vor dem Entrauschen, oder die
endgültige lineare, wenn sie in einem der Läufe fehlt. Breiten und Fluss werden
auf den Originalpixeln gemessen. Der Bericht zählt Quellen ohne Gegenstück und
nennt die Ausläufer der paarweisen Unterschiede und die Koordinaten der größten
Flussverluste. Fluss und Spitze sind auf das mittlere (Median) Flussverhältnis
der gemeinsamen Sterne bezogen, zeigen also Abweichungen vom gemeinsamen
Maßstab. Die Himmelswerte nutzen eine gemeinsame Maske und 8×8-Median-Zellen
bei 24–200 px und 200–800 px. Falls nötig, wird der Himmel des Kandidaten über
das WCS auf das Raster der Referenz interpoliert. Für ausgedehnte Strukturen
`--region x,y,breite,höhe` in Pixeln der Referenz angeben: Der Bericht zeigt
dann die RGB-Verteilung dieses Bereichs über dem Himmel, einschließlich der
Vordergrundsterne darin.

## Inhaltsverzeichnis

1. [Pipeline](#1-pipeline)
2. [Output](#2-output)
3. [Data](#3-data)
4. [Linearity](#4-linearity)
5. [Calibration](#5-calibration)
7. [Normalization](#7-normalization)
8. [Registration](#8-registration)
9b. [Chroma Denoise](#chroma-denoise)
9c. [Luma Denoise](#luma-denoise)
10. [Global Metrics](#10-global-metrics)
14. [Reconstruction](#14-reconstruction)
15. [Debayer](#15-debayer)
16. [Astrometry](#16-astrometry)
17. [BGE (Background Gradient Extraction)](#17-bge-background-gradient-extraction)
18. [PCC](#18-pcc)
19. [HyperMetric Stretch](#19-hypermetric-stretch)
20. [Stacking](#20-stacking)
21. [Annotation](#21-annotation)
22. [Runtime Limits](#22-runtime-limits)
23. [Raw Stack / Preprocessing](#raw-stack-preprocessing)

---

## 1. Pipeline

Die Pipeline ist fest auf eine einzige Rekonstruktionsmethode ausgelegt:
**CFA Forward Drizzle + Multiband** (`tile_compile_runner reconstruct`).
Es gibt keinen Methoden-Selektor mehr.

### Entfernte Legacy-Schluessel (Migration)

Die folgenden Schluessel wurden mit dem Single-Method-Cutover entfernt.
Beim Laden werden sie — falls vorhanden — mit einer Warnung verworfen;
`tile_compile_cli migrate-config <in> <out>` schreibt eine bereinigte
Konfiguration. Semantische Methoden-Selektoren werden fail-closed abgelehnt.

| Alter Schluessel | Status |
|------------------|--------|
| `method` | **Fail-closed** — es gibt genau eine Methode; Schluessel entfernen oder migrieren |
| `reconstruction.engine` | **Fail-closed** — Methoden-Selektor |
| `aqmh.*` | entfernt; der ganze Block wird mit Warnung verworfen |
| `pipeline.*` | entfernt (unbenutzt) |
| `assumptions.*` | entfernt (Reduced-/Emergency-Gating entfallen) |
| `tile.*`, `tile_denoise.*`, `local_metrics.*`, `synthetic.*`, `validation.*` | entfernt (Classic-Tile-Pfad) |
| `runtime_limits.allow_emergency_mode` | entfernt |
| `runtime_limits.tile_analysis_max_factor_vs_stack`, `runtime_limits.tile_reconstruction_diagnostics` | entfernt |
| `stacking.method`, `stacking.sigma_clip.*`, `stacking.cluster_quality_weighting.*`, `stacking.output_stretch`, `stacking.tile_common_valid_min_fraction`, `stacking.cosmetic_correction*` | entfernt (STACKING ist Pass-Through) |
| `registration.prewarp_interpolation`, `registration.pre_debayer_method` | entfernt (2026-11-23): gelesen, aber nie weitergegeben; der Prewarp interpoliert immer `cubic`, kein Demosaicing-Schritt las die Methode |
| `registration.max_blind_chain_depth`, `registration.blind_chain_strong_anchor_cc`, `pcc.apply_attenuation`, `hypermetric_stretch.color_strategy` | entfernt (2026-12-19): ohne Wirkung; keine Blind-Chain geht tiefer als einen Schritt, der PCC-Fit ist immer diagonal (die gedämpfte Anwendung lief nie), `color_strategy: auto` nahm ebenfalls `fixed_color_strategy` |
| `hypermetric_stretch.large_scale_contrast` | entfernt (2026-12-13): mit `amount` 2 brannte er den M42-Kern in den Clip (42 % der zentralen 500×500 px bei ≥ 98 % des Kanalmaximums) und legte bei IC 434 einen Hof um Alnitak |

**Zugeordnete (migrierte) Schluessel:**

| Alt | Neu |
|-----|-----|
| `stacking.common_overlap_required_fraction` | `reconstruction.common_overlap_required_fraction` |

---

## 2. Output

Steuerung der Ausgabeverzeichnisse und welche Zwischenergebnisse geschrieben werden.

### `output.registered_dir`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `"registered"` |

**Zweck:** Zielordner der registrierten Einzelframes, die `output.write_registered_frames` schreibt. Ein relativer Name liegt unter `runs/<run_id>/` (nicht unter `outputs/`), ein absoluter Pfad wird direkt benutzt. Ein leerer Wert schreibt direkt in den Run-Ordner. Ohne `write_registered_frames: true` hat der Wert keine Wirkung.

---

### `output.write_registered_frames`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` |

**Zweck:** Registrierte Frames als FITS auf Disk schreiben.

- **`true`**: Während der REGISTRATION wird jeder Frame normalisiert geladen, mit seiner Warp-Matrix auf die Referenz transformiert (OSC als CFA-Mosaik über die Bayer-Teilebenen) und als `frame_NNNN.fits` (z. B. `frame_0000.fits`) unter `runs/<run_id>/<output.registered_dir>` gespeichert — **hoher Speicherbedarf!**
- **`false`**: Es werden keine registrierten Einzelframes geschrieben.

**Hinweis:** Die Pipeline braucht diese Dateien nicht; der Stack entsteht unabhängig davon per Forward-Drizzle. Nur zur Kontrolle oder Fehlersuche empfohlen.

---

## 3. Data

Bilddaten-Eigenschaften. Teilweise automatisch aus dem FITS-Header ermittelt, teilweise konfigurierbar.

### `data.image_width`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | 0 |
| **Default** | `0` (nur Header) |

**Zweck:** Ersatzwert für die Bildbreite in Pixeln. SCAN_INPUT liest die Breite aus dem FITS-Header (NAXIS1); der Header hat immer Vorrang. Nur wenn er keinen gültigen Wert liefert, wird dieser Wert verwendet (mit Warnung). Alle Frames müssen gleich groß sein, sonst bricht SCAN_INPUT ab. Normalerweise auf 0 lassen.

---

### `data.image_height`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | 0 |
| **Default** | `0` (nur Header) |

**Zweck:** Ersatzwert für die Bildhöhe in Pixeln, verwendet nur, wenn der FITS-Header (NAXIS2) keinen gültigen Wert liefert (mit Warnung); sonst gilt der Header.

---

### `data.color_mode`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `OSC`, `MONO`, `RGB` |
| **Default** | `"OSC"` |

**Zweck:** Ersatzwert für den Farbmodus, wenn der FITS-Header keinen Farbhinweis trägt (`BAYERPAT`, `COLORTYP`, eine dritte Bildachse).

| Modus | Beschreibung |
|-------|-------------|
| **`OSC`** | One-Shot-Color — Farbkamera mit Bayer-Matrix (CFA). Pipeline arbeitet CFA-aware |
| **`MONO`** | Monochrome Kamera ohne Farbfilter. Einzelkanal-Verarbeitung |
| **`RGB`** | Bereits debayerte RGB-Frames. Besteht die Konfigurationsprüfung, wird aber von SCAN_INPUT mit `UNSUPPORTED_INPUT` abgelehnt |

**Verhalten:** SCAN_INPUT erkennt den Farbmodus aus dem Header des ersten Frames; weicht er von diesem Wert ab, wird gewarnt und der **erkannte** Modus gilt. Nur ohne jeden Farbhinweis wird dieser Wert verwendet: `OSC` braucht dann ein konkretes `data.bayer_pattern` (bei `auto` bricht der Run ab). MONO-Daten ohne Hinweis brauchen daher `MONO`. Die Pipeline verarbeitet nur rohe OSC- (CFA) und MONO-Frames.

---

### `data.bayer_pattern`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Werte** | `auto`, `RGGB`, `BGGR`, `GRBG`, `GBRG` |
| **Default** | `"auto"` |

**Zweck:** Bayer-Pattern für OSC-Kameras. Bestimmt die Farbfilter-Anordnung auf dem Sensor; `auto` überlässt sie dem FITS-Header. Erlaubt: `auto`, `RGGB`, `BGGR`, `GRBG`, `GBRG` (Groß-/Kleinschreibung egal); leer und das alte `NONE` wirken wie `auto`, jeder andere Wert scheitert an der Config-Validierung. Für MONO-Daten wird der Wert ignoriert.

| Pattern | Zeile 0 | Zeile 1 |
|---------|---------|---------|
| `RGGB` | R G | G B |
| `BGGR` | B G | G R |
| `GBRG` | G B | R G |
| `GRBG` | G R | B G |

**Laufzeitverhalten:** Für OSC-Daten liest der Runner zuerst die FITS-Header-Felder `BAYERPAT` und `COLORTYP`. Sind sie vorhanden, wird dieser Wert verwendet und der Config-Wert ignoriert. Enthält der Header keine Bayer-Metadaten, wird der konfigurierte Wert als Fallback genutzt (mit Warnung). Bei `bayer_pattern: auto` ohne Header-Metadaten bricht ein OSC-Run mit einem Fehler ab, statt ein kamera-spezifisches Muster zu erraten.

---


## 4. Linearity

Linearitätsdiagnostik der Input-Frames. Die Prüfung sucht Hinweise auf nichtlineare Vorverarbeitung (Stretch, Curves, harte Kompression), ist aber kein direkter Kamerasensor-Linearitätstest.

### `linearity.enabled`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Aktiviert die Linearitätsdiagnostik in Phase 0 (SCAN_INPUT).

**Verhalten:** Auffällige Frames werden protokolliert und im aktuellen Runner im Warn-only-Modus behalten.

---

### `linearity.max_frames`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | 1 |
| **Default** | `8` |

**Zweck:** Maximale Anzahl Frames in der Stichprobe für die Linearitätsprüfung.

**Verhalten:** Aus N Frames werden bis zu `max_frames` gleichmäßig verteilt ausgewählt und geprüft. Nicht alle Frames werden getestet — die Stichprobe reicht zur zuverlässigen Erkennung.

---

### `linearity.min_overall_linearity`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Bereich** | 0.0 – 1.0 |
| **Default** | `0.9` |

**Zweck:** Schwelle für den Anteil der als linear beurteilten Frames der Stichprobe (`overall_linearity`).

**Verhalten:** Liegt `overall_linearity` unter diesem Wert, gibt der Lauf eine Warnung aus (kein Abbruch) und schreibt `below_min_overall_linearity: true` in das Linearitäts-Artefakt; die Daten wirken als Ganzes nicht linear (gestreckte oder komprimierte Frames?). Die einzeln als nicht linear erkannten Frames werden unabhängig von dieser Schwelle verworfen. Liegt der Anteil darüber, entsteht nur dann eine Warnung, wenn einzelne Frames auffallen.

---

### `linearity.strictness`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `strict`, `moderate`, `permissive` |
| **Default** | `"strict"` |

**Zweck:** Strictness-Level für die Diagnose-Schwellen (Schiefe und Kurtosis der Helligkeitsverteilung, erlaubter Clipping-Anteil 2 %, 5 % oder 10 %). Die Diagnose bleibt in jeder Stufe Warn-only: Der Level ändert nur, welche Frames gemeldet werden; der Run bricht deswegen nicht ab und verwirft keine Frames.

**Verhalten:** Die harte Entscheidung ist konservativ und objektunabhängig: robuste Verteilungsform plus offensichtliches hartes Clipping/Kompression. Spektral-, Gradienten- und Varianzkennzahlen bleiben Diagnosewerte, weil lineare Frames je nach Objekt (leeres Feld, Sternhaufen, Nebel, Galaxienkern, CFA-Struktur) dort legitimerweise stark variieren.

| Level | Beschreibung |
|-------|-------------|
| **`strict`** | Engste Diagnose-Schwellen — empfohlen für lineare Roh-/kalibrierte Daten |
| **`moderate`** | Tolerantere Diagnose — für leicht vorverarbeitete oder schwierige Motive |
| **`permissive`** | Hohe Toleranz — nur für bekannt problematische Daten |

---

## 5. Calibration

Kalibrierungs-Einstellungen (Bias, Dark, Flat). Wird **vor** der Pipeline auf die Raw-Frames angewendet.

### `calibration.use_bias` / `calibration.use_dark` / `calibration.use_flat`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` (alle drei) |

**Zweck:** Aktiviert die jeweilige Kalibrierung.

- **Bias**: Subtrahiert den Bias-Master (Offset) von jedem Light
- **Dark**: Subtrahiert den Dark-Master (Dunkelstrom) von jedem Light
- **Flat**: Dividiert durch den auf Median 1 normierten Flat-Master; korrigiert Vignettierung und Staubkörner. Die Flats selbst werden vom Code nicht bias- oder dark-korrigiert.

**Laufzeitverhalten:** Jede aktivierte Stufe benötigt mindestens eine
konfigurierte Quelle:
- Verzeichnis über `*_dir`
- oder explizites Master-Frame über `*_master`

---

### `calibration.bias_use_master` / `calibration.dark_use_master` / `calibration.flat_use_master`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` (alle drei) |

**Zweck:** Legt die Reihenfolge der Quellen fest, keine Ausschließlichkeit. Mit `true` wird zuerst das Master-Frame aus `*_master` versucht und bei Fehlschlag das Verzeichnis `*_dir`; mit `false` zuerst das Verzeichnis und dann das Master-Frame. Ist nur eine der beiden Quellen gesetzt, wird sie unabhängig vom Schalter verwendet. Ein Master wird wie ein Einzelframe gelesen und muss die Größe der Lights haben.

---

### `calibration.dark_already_bias_corrected`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` |

**Zweck:** Kennzeichnet ein Master-Dark als bereits bias-korrigiert. Wenn `false` und `use_bias: true`, zieht der Runner den Bias intern zuerst vom Dark ab, damit der Offset nicht doppelt vom Light subtrahiert wird.

---

### `calibration.dark_scale`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` |

**Zweck:** Skaliert das Master-Dark vor dem Abzug auf die Lights. Ein bei anderer Sensortemperatur aufgenommenes Dark enthält dieselben Hotpixel und dieselbe Wärmestruktur in anderer Stärke und über- oder unterkorrigiert sie; der Rest sitzt fest auf dem Sensor, und eine langsame Drift verschmiert ihn im Stapel zu großflächigen Farbflecken und Farbstichen.

**Verfahren:**

1. Je CFA-Paritätsebene ist der Überschuss eines Dark-Pixels das Dark minus Pegel und große Skalen (Boxmittel von 31 px der 5×5-Median-Ebene) minus Zeilen- und Spaltenmedian.
2. Der Überschuss der Lights am selben Pixel ist das Mittel aus bis zu 40 gleichmäßig über die Sitzung verteilten Lights, jeweils minus ihrem 5×5-Median, in zwei Hälften der Stichprobe gebildet; es zählt die Hälfte näher an null (ein Stern kreuzt ein Pixel nur in einer Hälfte).
3. Der Faktor ist der Median des Verhältnisses Lights/Dark über die Pixel, deren Dark-Überschuss 10 bis 50 robuste Sigma beträgt.
4. Das Dark wird je Ebene zu seinem Median-Pegel plus Faktor mal Abweichung davon. Der Pegel (Sockel) bleibt also voll erhalten, Hotpixel, Wärmestruktur und das Pixelrauschen des Darks werden mit dem Faktor skaliert.

**Rückfall:** Bei weniger als 8 lesbaren Lights (`skipped_few_lights`), weniger als 200 passenden Hotpixeln (`skipped_few_hot_pixels`) oder einem Faktor außerhalb von [0,05; 4] (`skipped_out_of_range`) bleibt das Dark unverändert, und der Lauf meldet eine Warnung.

**Wann einschalten:** wenn das Master-Dark nicht aus derselben Nacht stammt oder bei anderer Sensortemperatur aufgenommen wurde, etwa aus der Dark-Bibliothek eines Smart-Teleskops. Stammt das Dark aus derselben Nacht und passt seine Temperatur, misst der Schalter einen Faktor nahe 1 und ändert kaum etwas.

**Geltungsbereich:** nur die Kalibrierung der Rekonstruktion (`tile_compile_runner reconstruct`, SCAN_INPUT). Der getrennte Preprocess-Weg (Raw-Stack in der GUI) hat einen eigenen Dark-Abzug und liest den Schalter nicht.

**Resume:** Ein Resume, dessen `calibration.dark_scale` vom ursprünglichen Lauf abweicht, wird abgelehnt (`DARK_SCALE_REQUIRES_NEW_RUN`); das skalierte Dark steckt in den kalibrierten Frames.

**Wechselwirkungen:** Wirkt nur mit `use_dark: true`, nach einer etwaigen Bias-Korrektur des Darks. Ist das Dark nicht bias-korrigiert, wird auch feste Bias-Struktur (Zeilen-/Spaltenversätze) mitskaliert; bei der gemessenen Größe von etwa 0,4 ADU ist das vernachlässigbar. Ein Faktor unter 1 verkleinert auch das Rauschen, das ein Dark aus wenigen Frames einträgt; der Gewinn von `calibration.sensor_pattern` sinkt dann, und die Korrektur kann sich mit `skipped_low_gain` abschalten.

**Artefakt:** `calibration.steps.dark.scale` im SCAN_INPUT-Ereignis: `status`, `scale` (angewendeter Faktor), `measured` (gemessenes Verhältnis; 1, wenn nicht gemessen), `scale_pixels`, `light_samples`, `noise_sigma` (robuste Streuung des Dark-Überschusses vor der Skalierung, ADU).

**Gemessen an M31 (DWARF II, 645 × 10 s, Master-Dark aus 10 Frames von einem anderen Tag):** Faktor 0,277 an 20 027 Hotpixeln, das Dark war also etwa 3,6-mal zu stark. Gegen den Lauf mit unskaliertem Dark, auf den Sternfluss normiert (kein Vergleich mit nur einem geänderten Schalter: im Lauf mit unskaliertem Dark lief die Sensor-Muster-Korrektur, im skalierten schaltete sie sich mit Gewinn 4,1–4,2 ab): im linearen Stapel grobe Farbflecken (200–800 px) 21–22 % kleiner, Farbflecken bei 24–200 px 7–8 % kleiner, Farbstreifen entlang der Drift 13–14 % kleiner, Helligkeit unverändert (±3 %); im gestreckten Endbild grobe Farbflecken 55 % kleiner, Farbflecken bei 24–200 px 26–29 % kleiner. Ein Lauf ganz ohne Dark erreicht im linearen Stapel dieselben Farbwerte, behält aber den Sockel von etwa 200 ADU im Bild.

---

### `calibration.dark_auto_select`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Automatische Dark-Auswahl nach GAIN (absolute Toleranz ±0,25), Belichtungszeit (`dark_match_exposure_tolerance_percent`) und optional Temperatur (`dark_match_use_temp`). Referenz sind die Mediane aus den Headern der ersten bis zu 10 Lights. Fehlen den Lights Gain- oder Belichtungsangaben oder passt kein Dark, werden alle Darks des Ordners gemittelt (Warnung). Gilt nur für Darks aus `darks_dir`, nicht für ein geladenes `dark_master`; mit `false` werden immer alle Darks des Ordners verwendet.

---

### `calibration.dark_match_exposure_tolerance_percent`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | 0 |
| **Default** | `5.0` |

**Zweck:** Maximale Abweichung der Belichtungszeit bei Dark-Matching in Prozent.

---

### `calibration.dark_match_use_temp` / `calibration.dark_match_temp_tolerance_c`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean / number |
| **Default** | `false` / `2.0` |

**Zweck:** Wenn `dark_match_use_temp=true`, wird bei `dark_auto_select` zusätzlich die Sensor-Temperatur für Dark-Matching berücksichtigt (±`dark_match_temp_tolerance_c` °C).

---

### `calibration.bias_dir` / `calibration.darks_dir` / `calibration.flats_dir`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `""` (leer) |

**Zweck:** Verzeichnispfade für Bias/Dark/Flat-Einzelframes (zum Erzeugen von Master-Frames).

**Pfadprüfung:** Konfigurierte (nicht leere) Pfade werden im Parameterfenster, beim Run-Start und vom Runner vor der ersten Phase geprüft. Relative Pfade gelten relativ zum Projektverzeichnis. Fehlt ein Verzeichnis und ist `use_<typ>=true`, wird der Master-Frame desselben Typs verwendet, sofern er existiert (Warnung). Gibt es keine andere Quelle, bricht der Run vor dem Scan ab – für Kalibrierdaten existiert kein Standardpfad. Bei `use_<typ>=false` gibt es nur eine Warnung.

---

### `calibration.bias_master` / `calibration.dark_master` / `calibration.flat_master`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `""` (leer) |

**Zweck:** Pfade zu fertigen Master-Frames. Mit `*_use_master=true` hat der Master Vorrang vor dem Verzeichnis, sonst dient er als Ersatz, wenn das Verzeichnis keine Frames liefert.

**Pfadprüfung:** Konfigurierte (nicht leere) Pfade werden im Parameterfenster, beim Run-Start und vom Runner vor der ersten Phase geprüft. Relative Pfade gelten relativ zum Projektverzeichnis. Fehlt der Master und ist `use_<typ>=true`, wird das Verzeichnis desselben Typs verwendet, sofern es existiert (Warnung); sonst bricht der Run vor dem Scan ab. Bei `use_<typ>=false` gibt es nur eine Warnung.

**Darks:** Existiert `darks_dir`, enthält aber keine passenden Dateien, wird wie bei Bias und Flat `dark_master` als Ersatz versucht; ohne Master bricht SCAN_INPUT mit „no calibration frames found in <Ordner>“ ab.

---

### `calibration.pattern`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `*.fit;*.fits;*.fts;*.fit.fz;*.fits.fz;*.fts.fz` |

**Zweck:** Glob-Pattern für Kalibrierungsdateien. Mehrere Muster werden durch `;` oder `,` getrennt; die Suche ist nicht rekursiv.

---

### `calibration.flat_pattern`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `""` (dann gilt `calibration.pattern`) |

**Zweck:** Muster nur für die Flats in `flats_dir`, etwa wenn die Flats mehrerer Filter in einem Ordner liegen. Bias und Dark sucht weiter `calibration.pattern`. Die Run-Queue setzt den Wert je Filter.

**Filterprüfung:** Vor der Kalibrierung vergleicht der Runner den `FITS`-Header `FILTER` der Lights und der verwendeten Flats (oder des Flat-Masters). Passen sie nicht zusammen, endet der Lauf mit `FLAT_FILTER_MISMATCH`; Lights mehrerer Filter haben keine passenden Flats. Fehlt der Header, gibt es eine Warnung. Als gleich gelten: `Luminance`/`L`, `Red`/`R`, `Green`/`G`, `Blue`/`B`, `H-alpha`/`HA`, `O3`/`OIII`, `S2`/`SII`; eine Bandbreite (`Ha 7nm`) wird nicht beachtet. Gehören Lights und Flats trotz verschiedener Namen zusammen, gleiche man die `FILTER`-Header an. Der Raw Stack prüft dasselbe.

---

### `calibration.sensor_pattern.*`

| Parameter | Typ | Default | Bereich |
|-----------|-----|---------|---------|
| `enabled` | boolean | `false` | |
| `segments` | integer | `3` | 1–64 |
| `min_frames_per_segment` | integer | `60` | >= 8 |
| `smooth_px` | number (Sensorpixel) | `30` | 4–512 |
| `object_sigma` | number | `5` | > 0 |
| `star_radius_px` | number (Sensorpixel) | `3` | > 0 |
| `max_shift_density` | number | `0.4` | (0, 0.5) |
| `min_gain` | number | `5` | >= 1 |
| `coarse` | boolean | `true` | |

**Zweck:** Entfernt vor der Registrierung das auf dem Sensor feste Muster, gemessen aus den Lights der Sitzung selbst. Wandert der Himmel langsam und überwiegend in eine Richtung über den Sensor (kein echtes Dithering, z. B. Alt-Az-Smart-Teleskope), mittelt der Stack ein solches Muster nicht weg, sondern verschmiert es entlang der Drift zu Streifen (Walking Noise). Eine Master-Dark aus wenigen Frames, an einem anderen Tag und bei anderer Temperatur aufgenommen, trifft es nur zum Teil und bringt ihr eigenes Pixelrauschen mit.

**Ablauf:** Nach Bias/Dark/Flat (es läuft auch allein; die Frames werden dann zuerst unverändert nach `outputs/calibrated` kopiert) werden die kalibrierten Frames in Eingabereihenfolge in `segments` Zeitabschnitte geteilt (weniger, wenn ein Abschnitt unter `min_frames_per_segment` Frames hätte; das Muster ändert sich über die Nacht mit der Temperatur). Je Abschnitt:

1. **Bewegungstest:** die Verschiebung jedes Frames relativ zum ersten der Sitzung (Phasenkorrelation eines verkleinerten, hochpassgefilterten Luminanz-Proxys gegen einen mitlaufenden Schlüssel-Frame: fällt die Antwort unter 0,3, etwa bei Feldrotation, wird der vorige Frame zum Schlüssel; ein Frame unter 0,1 gilt als nicht bewegt; ein Sprung von mehr als 32 px gegen den vorigen Frame wird an diesem geprüft, weil zwei helle Objekte der Korrelation eine zweite Spitze geben können). Liegen mehr als `max_shift_density` der Frames innerhalb von `star_radius_px` um eine Position, blieben Sterne im Median: Status `skipped_insufficient_motion`, der Abschnitt bleibt unkorrigiert.
2. **Zeitlicher Median** je Pixel der nicht registrierten Frames, vorher das Niveau jedes Frames je CFA-Paritätsebene abgezogen (Zeilenbänder innerhalb `runtime_limits.memory_budget`).
3. **Kleine Skalen:** je Paritätsebene der Median minus ein 3-Sigma-geclippter Boxmittelwert von `smooth_px`. **Auf 0 maskiert:** ausgedehnte Objekte, die die Drift nicht aus dem Median geschoben hat (die Skala `4*smooth_px` über der Skala `20*smooth_px` um mehr als `object_sigma` robuste Sigma, dilatiert), und Sternreste (positive Strukturen, die einen 3x3-Median überstehen, > 5 Sigma; einzelne Hotpixel überstehen ihn nicht).
4. **Gewinntest:** Der Median aus N Frames trägt das Rauschen `1.2533 * temporal_sigma / sqrt(N)`, das selbst zum festen Muster wird. Korrigiert wird nur, wenn die gemessene Mustervarianz mindestens `min_gain`-mal diese Rauschvarianz ist; sonst Status `skipped_low_gain`. Der Default 5 stammt aus vier Sitzungen: M31 (DWARF II, Gewinn 23) und M42 (6–7) wurden besser; IC434 (2,8–3,0; feine Nebelstruktur, etwa 100 px Drift) kam mit 3–6 % mehr Rauschen und 4–7 % weniger Sterne-S/N heraus; eine Canon-Sitzung mit 30 Frames (1,4) blieb unverändert.

**Grobe Skalen (`coarse`):** Struktur oberhalb von `smooth_px` kann ein Median unbewegter Frames nicht vom Himmel unterscheiden; bleibt sie in den Frames, verschmiert die Drift sie zu breiten, oft farbigen Bändern. Sie wird deshalb einmal für die ganze Sitzung aus der Bewegung selbst gemessen: je Paritätsebene werden die Frames in groben Zellen (8 Sensorpixel) gehalten, der Himmel ist der Median der um ihre gemessene Verschiebung zurückgeschobenen Frames, das Muster der Median der Frames ohne den verschobenen Himmel (zwei Durchgänge, beginnend ohne Muster). Zellen unter der Sternmaske eines Frames gehen in keinen der beiden Mediane ein: die Verschiebungen sind reine Translationen, und unter Bildfelddrehung hinterließe ein Stern sonst eine Spur im Muster. Was die Bewegung nicht trennen kann (Struktur breiter als die Drift, ein stehender Himmel) bleibt so im Himmel und wird nicht abgezogen. Vom Muster wird der Boxmittelwert von `smooth_px` genommen (4-Sigma-geclippt; nicht dort, wo der Himmel heller ist als 3 Frame-Sigma oder für weniger als die Hälfte der Frames bekannt) und zu jedem korrigierten Abschnitt addiert. Der so gefundene Himmel wird außerdem vor Schritt 3 aus dem Median des Abschnitts genommen: ein ausgedehntes Objekt wird dann nur noch dort maskiert, wo das Modell es nicht erklärt (die Schwelle der Objektmaske bleibt dabei an der Streuung des Medians vor dem Abzug, sonst gälte jeder schwache Sternhof als Objekt). Gemessen an M31 (DWARF II, 645 Frames; Abschnitt 1 gegen Abschnitt 2 gestapelt, der Himmel fällt heraus): Der maskierte, vorher unkorrigierte Anteil des Bildes (die Galaxie und die Umgebung heller Sterne) sinkt von 8,1–8,9 % auf 0,7–1,3 %; im schwachen Himmel dieser Zonen fällt das feste Restmuster auf Pixelebene von 0,85 auf 0,17 ADU. Im Endbild des vollen Laufs sind die Farbflecken des Himmels bei 24–200 px um etwa 11 % kleiner (Standardabweichung von R−G 0,00448 → 0,00398, von B−G 0,00481 → 0,00428) und die Helligkeitsstreifen entlang der Drift um etwa 4 % (0,00308 → 0,00294); der größte Teil der Flecken dieser Größe ist demnach kein festes Sensor-Muster oberhalb von `smooth_px`. Nebenbei verschwindet eine Stufe von etwa 0,5 ADU zwischen maskierten und korrigierten Zonen (das Muster hat wegen überkorrigierter Hotpixel der Master-Dark einen negativen Mittelwert). Die Zellen aller Frames belegen höchstens die Hälfte von `runtime_limits.memory_budget`; sonst wird nur jeder n-te Frame verwendet. `coarse_sigma` im Artefakt ist der RMS des groben Anteils.

Das Muster jedes korrigierten Abschnitts wird von jedem seiner kalibrierten Frames abgezogen (Header `SNSRPAT = T`) und als `artifacts/sensor_pattern_seg<N>.fits` geschrieben; `artifacts/sensor_pattern.json` (auch im SCAN_INPUT-Ereignis, `calibration.steps.sensor_pattern`) nennt je Abschnitt Status, Verschiebungsdichte und -streuung, zeitliches Sigma, Muster- und Schätzer-Sigma, Gewinn und maskierte Anteile. Gesamtstatus: `ok` (mindestens ein Abschnitt korrigiert), `none_applied`, `skipped_insufficient_frames`; RGB-Eingabe: `skipped_color_mode`.

**Resume:** Ein Resume, dessen `calibration.sensor_pattern` vom ursprünglichen Lauf abweicht, wird abgelehnt (`SENSOR_PATTERN_REQUIRES_NEW_RUN`); das Muster steckt in den kalibrierten Frames. Nur `tile_compile_runner reconstruct` wendet es an, nicht der getrennte Befehl `preprocess`.

**Zusammenspiel:** Mit Dark wird das Muster nach der Dark gemessen und entfernt damit auch deren eigenes Pixelrauschen. In maskierten Objekten bleibt das Sensormuster. Hotpixel bleiben überwiegend Sache der Dark und von `stacking.static_defect_map` (`stacking.per_frame_cosmetic_correction` korrigiert zusätzlich Ausreißer je Frame in NORMALIZATION).

**Wann es nicht hilft:** geführte Sitzungen ohne Drift oder mit nur wenigen Pixeln Dithering (der Bewegungstest lehnt ab), kurze Sitzungen (zu wenige Frames: das Rauschen der Schätzung übersteigt das Muster), Felder, die ein Objekt größer als die Drift ausfüllt.

---

## 7. Normalization

Hintergrund-Normalisierung (Pflicht gemäß Methodik v3 §4).

### `normalization.enabled`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |
| **Konstant** | Muss `true` sein |

**Zweck:** Normalisierung ist **immer aktiviert** (Methodik-Zwang). Wird auf `false` gesetzt, bricht die Pipeline ab.

---

### `normalization.mode`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `background`, `median` |
| **Default** | `"background"` |

**Zweck:** Normalisierungsmethode.

| Methode | Beschreibung | Empfehlung |
|---------|-------------|------------|
| **`background`** | 3-Sigma-Clip-Maske → Median der Hintergrund-Pixel als Niveau `B` | **Empfohlen** |
| **`median`** | Median aller Pixel des Kanals als Niveau `B` | Fallback |

Beide Modi ziehen je Frame und Kanal ein einziges skalares Niveau `B` ab und teilen durch die photometrische Skala `P`, also `(I − B) / P`; eine Hintergrundfläche wird nicht modelliert. Die `background`-Methode schätzt `B` aus den Pixeln einer Sigma-Clipping-Maske und ist damit robust gegen Sterne und Objekte. Bei MONO-Daten nimmt auch `median` derzeit den Median der Maskenpixel; beide Modi sind dort gleich.

---

### `normalization.per_channel`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Kanalweise Normalisierung bei OSC-Daten (MONO-Daten sind nicht betroffen, RGB-Eingang wird abgelehnt).

- **`true`** (empfohlen): Jeder Bayer-Kanal (R, G, B) wird separat normalisiert. Kompensiert kanalabhängige Hintergrundunterschiede (z.B. Lichtverschmutzung)
- **`false`**: Ein Niveau für alle Pixel

---

### `normalization.photometric_scale`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `ensemble_star_flux` |
| **Werte** | `ensemble_star_flux`, `exposure_ratio` |

**Zweck:** Photometrische Skala `P` pro Frame und Kanal (Methodik v3.3.9 §5.2 Schritt 3).

- **`ensemble_star_flux`** (empfohlen): Nach der Registrierung wird auf dem Referenzframe eine feste Sternmenge gewählt (Hotpixel ausgeschlossen, Position per Schwerpunkt). Jeder registrierte Frame misst deren Aperturfluss pro Kanal (Apertur 1,8 × FWHM-p90, lokaler Hintergrund aus dem Ring); Frame-Skalen und Sternflüsse werden gemeinsam per alternierenden Medianen geschätzt und auf Median 1 normiert. Der normalisierte Cache wird durch die Skala geteilt, `P_*` in `artifacts/normalization.json` damit multipliziert; Details pro Frame in `artifacts/photometric_scale.json`. Gleicht Frames mit anderem Gain, Filter oder anderer Transparenz an (M16: Astro-Filter-Frames lagen nach Belichtungsnormierung beim 7- bis 11-Fachen der VIS-Frames, die Drizzle-Verwerfung fiel von 23,4 % auf 3,7 %). Bei zu wenigen Sternen oder messbaren Frames bleibt das Belichtungsverhältnis (Warnung, `status: not_applied`).
- **`exposure_ratio`**: Nur `t_f / t_ref`; gilt, wenn alle Frames denselben optischen Durchsatz haben (früheres Verhalten).

**Grenze:** Ein Faktor pro Kanal kann Sternkontinuum und Emissionslinien nicht beide treffen, wenn Filter sie unterschiedlich durchlassen; kalibriert wird auf die Sterne.

---

## 8. Registration

Geometrische Registrierung (Ausrichtung) aller Frames auf einen Referenz-Frame.

### `registration.engine`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `triangle_star_matching`, `star_similarity`, `hybrid_phase_ecc`, `robust_phase_ecc` |
| **Default** | `"triangle_star_matching"` |

**Zweck:** Bestimmt die erste Stufe der Registrierungskaskade je Frame. Scheitert sie, folgen AKAZE-Features, Robust Phase+ECC und zuletzt die Identität; jeder Kandidat muss die NCC gegenüber der Identität verbessern.

| Engine | Erste Stufe |
|--------|-------------|
| **`triangle_star_matching`** | Dreiecks-Asterismus-Matching, danach der Sternpaar-Fallback, wenn `enable_star_pair_fallback` aktiv ist. **Rotationsinvariant**, ideal für Alt/Az |
| **`star_similarity`** | Derzeit identisch mit `triangle_star_matching` (derselbe Code) |
| **`hybrid_phase_ecc`** | Führt derzeit nur den Dreiecks-Abgleich aus, ohne Sternpaar-Stufe; eine eigene Phase+ECC-Stufe läuft nicht |
| **`robust_phase_ecc`** | Phasenkorrelation + ECC auf LoG-vorverarbeiteten Bildern (Pyramide), ohne Sterndetektion. **Für Wolken/Nebel**, entfernt Gradienten vor der Korrelation |

**Kaskade:**

- `triangle_star_matching` / `star_similarity` mit `registration.enable_star_pair_fallback=true`:
  Triangle Stars → Star Pairs → AKAZE Features → Robust Phase+ECC → Identität
- `triangle_star_matching` / `star_similarity` mit `enable_star_pair_fallback=false`, sowie `hybrid_phase_ecc`:
  Triangle Stars → AKAZE Features → Robust Phase+ECC → Identität
- `robust_phase_ecc`:
  Robust Phase+ECC → AKAZE Features → Robust Phase+ECC → Identität

Ist die Identität schon nahezu perfekt (NCC ≥ 1 − NCC-Verbesserungsschwelle), wird sie direkt akzeptiert. Endet die Kaskade bei der Identität, gilt der Frame als nicht registriert und geht in die Rettungsstufen (Warp-Vorhersage über das Feldrotationsmodell, astrometrische Rettung). Bei `robust_phase_ecc` und `hybrid_phase_ecc` kann `auto_engine` auf `triangle_star_matching` mit `affine` umschalten.

### `registration.enable_star_pair_fallback`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Aktiviert/deaktiviert die Sternpaar-Stufe zwischen dem Dreiecks-Abgleich und AKAZE. Sie gleicht die Abstände von Sternpaaren über ein Histogramm mit der Bin-Breite `star_dist_bin_px` ab und läuft nur, wenn der Dreiecks-Abgleich keinen akzeptierten Warp liefert. Wirkt nur bei `engine` `triangle_star_matching` und `star_similarity`; bei `hybrid_phase_ecc` und `robust_phase_ecc` wird die Stufe nicht verwendet.

Auf `false` setzen, um die Sternpaar-Stufe für eine strengere Fallback-Politik zu deaktivieren: Auf den Dreiecks-Abgleich folgen dann direkt AKAZE, Robust Phase+ECC und die Identität.

**Hinweis (Strict v3.3.9):** Für das strikte Profil `registration.enable_star_pair_fallback: false` setzen.

**Keine Warp-Verkettung:** Eine zeitliche Verkettung `i→(i-1)→ref` gibt es in der aktuellen Registrierung nicht (`temporal_chain_transforms_enabled=false` in der Diagnose); nicht registrierte Frames werden direkt gegen die Referenz gerettet: unabhängig per Seeded-ECC gegen den Master-Referenzframe, danach Rückfall auf Astrometrie bzw. das globale Transformationsmodell.

---

### `registration.allow_rotation`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Erlaubt Rotation bei der Registrierung.

- **`true`** (empfohlen): Similarity/Euclidean Transform (Translation + Rotation + ggf. Skalierung)
- **`false`**: Nur Translation

**Wichtig:** Bei Feldrotation (Alt/Az-Montierung) **muss** `true` gesetzt sein. Keine Rotationslimits — auch >20° Rotation wird akzeptiert.

---

### `registration.transform_model`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `similarity`, `affine` |
| **Default** | `"similarity"` |

**Zweck:** Transformationsfamilie der globalen Stern-/Feature-Registrierung.

- **`similarity`**: Translation + Rotation + einheitliche Skalierung.
- **`affine`**: zusätzlich Scherung und getrennte Achsenskalierung.

Setzt `registration.auto_engine` die Engine auf `triangle_star_matching` um, wird `affine` erzwungen; der Preprocess-Pfad registriert immer affin. Der tatsächlich verwendete Wert steht in `artifacts/global_registration.json` unter `extra.diag.effective_transform_model`.

---

### `registration.auto_engine`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Prüft vor der Registrierung einige Probe-Frames und schaltet bei Bedarf auf `triangle_star_matching` + `transform_model: affine` um. Greift nur, wenn `registration.engine` `robust_phase_ecc` oder `hybrid_phase_ecc` ist, `allow_rotation: true` gilt und mindestens 3 Frames vorliegen. Zwei Auslöser:

1. Feldrotation: der Median der gemessenen Rotation pro Frame liegt bei oder über `registration.auto_engine_rotation_threshold_deg` (Alt/Az-Montierung).
2. ECC-Qualität: ECC gelingt auf weniger als der Hälfte der Probe-Frames, oder der Median der ECC-Korrelation liegt unter `registration.reject_cc_min_abs` (dominantes helles Objekt, wenig Textur).

Eine Umschaltung erscheint als Warnung `auto_engine: … overriding engine` im Lauf.

---

### `registration.auto_engine_rotation_threshold_deg`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Bereich** | `> 0` |
| **Default** | `0.05` |

**Zweck:** Rotationsschwelle in Grad pro Frame, ab der `registration.auto_engine` umschaltet. `0.05` entspricht etwa 0,6°/min bei 5-s-Belichtungen: deutlich über der Restrotation einer äquatorialen Montierung (< 0,01°/Frame) und unter jedem Alt/Az-Wert.

---

### `registration.star_topk`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | 3 |
| **Default** | `150` |

**Zweck:** Anzahl der hellsten Sterne, die für Star-basiertes Matching verwendet werden.

**Hinweis:** Höhere Werte erhöhen die Robustheit bei schwierigen Feldern, aber auch die Rechenzeit.

---

### `registration.star_min_inliers`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | 2 |
| **Default** | `4` |

**Zweck:** Minimale Anzahl übereinstimmender Sterne (Inlier) für eine akzeptierte Registrierung.

**Empfehlung:** 5–10. Zu niedrig → falsche Matches werden akzeptiert. Zu hoch → gute Matches werden abgelehnt.

---

### `registration.star_inlier_tol_px`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | >0 |
| **Default** | `4.0` |

**Zweck:** Toleranz in Pixeln für die Zuordnung von Sternen als Inlier (nach Transformation).

**Hinweis:** Bezieht sich auf das Registrierungs-Proxy (bei OSC meist **halbe Auflösung**, 2× Downsample in der Registrierung).

---

### `registration.star_dist_bin_px`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | >0 |
| **Default** | `5.0` |

**Zweck:** Bin-Breite in Pixeln (Registrierungs-Proxy) für das Paar-Abstands-Histogramm der Sternpaar-Stufe. Wirkt nur, wenn `enable_star_pair_fallback` aktiv ist und der Dreiecks-Abgleich gescheitert ist; eine eigene `star_similarity`-Methode gibt es nicht.

**Hinweis:** Kleinere Werte sind genauer, größere Werte toleranter (hilfreich bei Verzerrung oder schwankender Skalierung).

---

### `registration.reject_outliers`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Aktiviert die automatische Prüfung implausibler globaler Registrierungs-Warps nach der globalen Registrierung.

- **`true`**: Low-CC-, Shift-, Reflection-, Scale- und Orientierungs-Outlier gelten als nicht registriert. Sie erhalten danach einen über das Feldrotationsmodell vorhergesagten Warp (geprüft mit `model_prediction_max_residual_px`) oder werden astrometrisch gerettet; sonst fallen sie aus dem Stack. Die Orientierungsprüfung vergleicht jeden Frame mit den nächsten Anker-Frames (cc ≥ min(0,35; 0,8 × Median-cc)) davor und danach, jede Seite für sich; ein Frame bleibt, wenn er mit einer Seite innerhalb von 15° übereinstimmt. Sitzungsgrenzen und Meridian-Flips bleiben so erhalten, isolierte 90°/180°-Fehlmatches fallen weg
- **`false`**: Keine zusätzliche Outlier-Prüfung nach der Registrierung (nur zur Diagnose). Die Skalengrenze des Sampling-Plans (siehe `reject_scale_min`/`reject_scale_max`) gilt trotzdem

**Logging:** Jeder verworfene Frame wird als `warning` in `logs/run_events.jsonl` protokolliert und zusätzlich in `phase_end(REGISTRATION)` unter `reg_rejected_frames` abgelegt.

---

### `registration.reject_cc_min_abs`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Bereich** | 0 – 1 |
| **Default** | `0.25` |

**Zweck:** Absolute Untergrenze für den Korrelationswert (CC) in der Registrierungs-Outlier-Erkennung.

---

### `registration.reject_shift_px_min`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | >=0 |
| **Default** | `100.0` |

**Zweck:** Feste Mindestgrenze (Pixel) für Shift-Outlier-Verwerfung.

**Hinweis:** Effektiver Shift-Grenzwert ist `max(reject_shift_px_min, reject_shift_median_multiplier * median(shift_px))`, getrennt für normale Frames und eine 180°-Familie (Meridian-Flip). Frames mit größerem Shift gelten als nicht registriert (nur mit `reject_outliers`). Bei Sitzungen mit großer Drift sollte der Wert über dem größten echten Shift liegen.

---

### `registration.model_prediction_max_residual_px`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | >=0 |
| **Default** | `0.7` |

**Zweck:** Grenze für modell-vorhergesagte Warps (Feldrotations-Modell statt gemessener Registrierung). Liegt der Median-Fehler der zugeordneten Sterne auf dem Registrierungs-Proxy über diesem Wert (Proxy-Pixel), oder lässt er sich nicht messen, fällt der Frame aus dem Stack. `0` schaltet die Prüfung ab.

**Hinweis:** Der Proxy ist bei OSC meist 2× verkleinert; 0,7 Proxy-px sind dann rund 1,4 px in voller Auflösung. Direkt registrierte Frames liegen typisch bei 0,07–0,1.

---

### `registration.reject_shift_median_multiplier`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | >0 |
| **Default** | `5.0` |

**Zweck:** Skalenfaktor für den robusten Shift-Outlier-Grenzwert relativ zur Medianverschiebung.

---

### `registration.reject_scale_min` / `registration.reject_scale_max`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number / number |
| **Default** | `0.92` / `1.08` |

**Zweck:** Zulässiger Bereich für den geschätzten Similarity-Scale bei globaler Registrierung.

- Mit `reject_outliers` gelten Frames mit Scale außerhalb `[reject_scale_min, reject_scale_max]` und Reflection-Warps (`det < 0`) als nicht registriert.
- Unabhängig von `reject_outliers` verwirft der Sampling-Plan jeden Warp, dessen Determinante außerhalb `[reject_scale_min², reject_scale_max²]` liegt.

----

### `registration.use_astrometry`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Letzte Rettungsstufe der Registrierung, nach der Warp-Vorhersage über das Feldrotationsmodell: Nicht registrierte Frames und Frames mit niedriger CC (auch modell-vorhergesagte) werden mit ASTAP gegen den nächsten Anker-Frame gelöst.

**Voraussetzungen:**
- ASTAP-Binary muss verfügbar sein (siehe `astrometry.astap_bin`)
- Lokaler Sternenkatalog muss vorhanden sein (siehe `astrometry.astap_data_dir`)
- `astrometry.enabled` wird **nicht** benötigt. Fehlen Binary oder Katalog, wird die Stufe ohne Fehler übersprungen.

**Hinweis:** Bei sehr hellen Sternen (z.B. Capella) auf `false` setzen, da ASTAP Probleme mit überbelichteten Zentren hat.

----

### `registration.enable_local_background_subtraction`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` |

**Zweck:** Aktiviert lokale Hintergrundsubtraktion vor der Sternerkennung der Registrierung (Mittelwert eines 31×31-Pixel-Fensters, negative Reste auf 0). Gilt für die Sternstufen und die affine/lokale Feinkorrektur; die Detektion wird langsamer.

**Empfohlen bei:**
- Starkem Mondlicht mit Gradienten
- Starmer Hintergrundstruktur (Nebel, Galaxien)
- Unebenem Hintergrund durch Flat-Korrektur-Fehler

---

### `registration.affine_refinement_enabled`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Standardmäßig aktive, konservative affine Feinkorrektur pro Frame nach der normalen globalen Registrierung. Sie erkennt Sterne im Referenz- und bereits gewarpten Proxy, bildet gegenseitige Nearest-Neighbor-Matches und schätzt mit RANSAC eine kleine affine Korrektur. Die Korrektur wird nur angewendet, wenn Inlierzahl und räumliche Abdeckung ausreichen, Skalierung/Shear/Rotation/Zentrumsverschiebung konservativ bleiben, Median und p90 der identischen Sternpaare ohne RMS-Regression sinken und NCC/Überlappung nicht schlechter werden. Andernfalls bleibt der ursprüngliche Warp unverändert.

**Einheiten und Anwendbarkeit:** Alle Residual-, Matchradius- und Zentrumsverschiebungs-Gates verwenden Proxy-Pixel (bei OSC normalerweise halbe Auflösung). Frames unterhalb des internen p90-Triggers, der Referenzframe und Frames ohne ausreichend verteilte Sterne sind nicht anwendbar und bleiben unverändert. Für einen reinen Kontrolllauf oder zur Diagnose kann die Stufe mit `false` deaktiviert werden.

---

### `registration.smooth_local_refinement_enabled`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Aktiviert die standardmäßig gegatete, geglättete lokale Feinkorrektur pro Frame nach der globalen und, falls akzeptiert, nach der affinen Registrierung. Gegenseitige Nearest-Neighbor-Sternresiduen fitten ein regularisiertes inverses 4x4-Gaussian-Displacement-Feld. Ein deterministischer 25-%-Held-out-Sternsatz muss sich in Median, p90 und RMS verbessern; zusätzlich müssen der gesamte Matchsatz, räumliche Abdeckung, Maximalverschiebung, dicht geprüfte Jacobian-/Lokalskalengrenzen, NCC auf gemeinsamem Support und Überlappung bestehen.

**Einheiten, Grenzen und Wechselwirkungen:** Residuen und die interne Maximalverschiebung verwenden Proxy-Pixel; beim Prewarp wird das Feld auf volle Auflösung skaliert. Interne konservative Grenzen umfassen mindestens 32 Matches, mindestens 24 Trainings- und 8 Held-out-Sterne, 15 % Convex-Hull-Abdeckung, maximal 1,5 Proxy-Pixel Verschiebung, Jacobian-Determinante 0,94–1,06 und lokale Singulärwerte 0,96–1,04. Das Modell läuft am Bildrand auf null aus und wird direkt mit der inversen globalen/affinen Map komponiert, sodass keine zweite Full-Resolution-Resampling-Stufe entsteht. Anwendbar ist es derzeit nur für MONO und für OSC mit `registration.debayer_first: true` und bekanntem Bayer-Muster; OSC mit `debayer_first: false` oder unbekanntem Muster behält den unveränderten globalen/affinen Warp. Jedes gescheiterte Gate, jeder nicht anwendbare Frame und jede Ausnahme verwenden denselben unveränderten-Warp-Fallback. Per-Frame-Nachweise stehen in `global_registration.json`. Für einen reinen global/affinen Kontrolllauf oder zur Diagnose kann die Stufe mit `false` deaktiviert werden.

---

### `registration.star_shift_radius_px`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Default** | `200.0` |
| **Minimum** | `10` |
| **Maximum** | `2000` |

**Zweck:** Suchradius für den Shift-Konsistenz-Filter in `triangle_star_matching` (Pixel im Proxy-Bild, halbe Auflösung). Nach dem Dreiecks-Voting wird für jedes Stern-Paar geprüft, welche anderen Paare einen ähnlichen Shift implizieren (innerhalb dieses Radius). Das Paare-Cluster mit dem höchsten Support wird als Anker gewählt; alle inkonsistenten Paare werden verworfen. Der Radius muss den **maximalen erwarteten Inter-Frame-Shift** abdecken.

**Wann anpassen:**
- **Äquatoriale Montierung** mit gutem Tracking (kleine Shifts): `60`
- **Alt/Az-Montierung** (DWARF II, Seestar, mehrstündige Session): `200–400`
- **Sehr lange Alt/Az-Session** (>4h, großer Shift-Bereich): `400–600`

> ⚠️ Zu kleiner Radius (z.B. 60px bei Alt/Az) führt dazu, dass falsche Match-Cluster den echten Shift-Cluster als Anker verdrängen → alle Frames scheitern beim Triangle-Matching.

----

### `registration.debayer_first`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Nur OSC. Früher wurden OSC-Frames damit vor dem Prewarp demosaiciert; dieser Pfad wurde mit dem CFA-Forward-Drizzle entfernt, die Rekonstruktion arbeitet immer auf den CFA-Rohdaten. Der Schalter entscheidet heute nur, ob die lokale Feinregistrierung (`registration.smooth_local_refinement_enabled`) bei OSC-Daten mit bekanntem Bayer-Muster laufen darf. Mit `false` behalten OSC-Frames den globalen/affinen Warp; bei MONO-Daten hat der Wert keine Wirkung. Siehe §15.

---

## 8b. Dithering

### `dithering.enabled`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` |

**Zweck:** Kennzeichnet Dither-Session. Bei aktivem Flag werden in `global_registration.json` zusätzliche Dither-Diagnosen (detected_count/fraction) aus den gemessenen globalen Shifts geschrieben. Reine Diagnose ohne Einfluss auf das Ergebnis.

---

### `dithering.min_shift_px`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | 0 |
| **Default** | `0.5` |

**Zweck:** Mindest-Verschiebung eines Frames gegenüber dem Referenz-Frame (Translation seines Warps) in Pixeln, ab der er in der Dither-Diagnose als "gedithert" gezählt wird.

---

## 9b. Chroma Denoise (struktur-schützende Farbrausch-Reduktion) {#chroma-denoise}

Optionale, **chroma-selektive** Denoise-Erweiterung für OSC-Daten. Idee: Luminanz/Struktur möglichst erhalten, Farbrauschen primär in Cb/Cr (oder äquivalenten Opponent-Kanälen) reduzieren.

> Hinweis: Wirkt nur im OSC-Pfad. Standardmäßig deaktiviert (`enabled: false`) -- die folgenden Beispiele zeigen es aktiviert. `apply_stage` wählt genau eine Stelle: auf dem finalen linearen RGB-Stack vor BGE/PCC (`post_stack_linear`) oder nach der photometrischen Farbkalibrierung (`post_pcc`). `post_pcc` fängt Chroma-Rauschen ab, das durch die PCC-Matrix-Verstärkung neu entsteht, und ist der Default unter den `apply_stage`-Werten. Mit `post_pcc` läuft der Pass nur, wenn PCC läuft: Ist `pcc.enabled` aus oder fehlt ein WCS, läuft der Chroma-Pass nicht, und das Bild bleibt ohne Chroma-Denoise. Die Schalter `enabled` gelten nur mit `mode: manual` (`auto` ignoriert sie, `off` überstimmt sie).

```yaml
chroma_denoise:
  enabled: true
  color_space: ycbcr_linear        # ycbcr_linear | opponent_linear
  apply_stage: post_pcc            # post_stack_linear | post_pcc
  protect_luma: true
  luma_guard_strength: 0.75        # 0..1
  star_protection:
    enabled: true
    threshold_sigma: 2.2
    dilate_px: 2
  structure_protection:
    enabled: true
    gradient_percentile: 85
  chroma_wavelet:
    enabled: true
    levels: 3
    threshold_scale: 1.25
    soft_k: 1.0
  chroma_bilateral:
    enabled: true
    sigma_spatial: 1.2
    sigma_range: 2.0
  blend:
    mode: chroma_only
    amount: 0.85                   # 0..1
  extended_source_protection:
    # Schuetzt Galaxien-Discs/grosse Nebel: Pixel, deren stark geglaettetes
    # Luma ueber sky_median + luma_sigma * sky_sigma liegt, behalten ihre
    # Original-Chroma. Ohne diese Maske glaettet der Denoiser die echte
    # Objektfarbe weg (beobachtet als Gruenstich nach dem Stretch).
    enabled: true
    luma_sigma: 2.5                # 1.0-5.0, kleiner = groessere Schutzflaeche
    dilate_px: 15                  # 0-100, Rand um die detektierte Quelle;
                                   # jeder geschuetzte Pixel behaelt nahezu
                                   # ungedaempftes Chroma-Rauschen
  large_scale_bias:
    # Entfernt grossflaechige Chroma-Fehlfarben (Himmels-Farbgradienten
    # breiter als die groebste Wavelet-Ebene): Block-Median-Oberflaeche aus
    # ungeschuetzten Pixeln, Loecher per Push-Pull-Fuellung, Subtraktion der
    # Abweichung vom globalen Hintergrund-Median. Die Korrektur wird
    # innerhalb der Schutzmaske ausgeblendet.
    enabled: true
    block_size: 32                 # >= 4
    blur_sigma: 24.0               # >= 0
    strength: 1.0                  # 0..1
```

#### Presets

##### 1) Konservativ

Für bereits saubere Daten, minimales Risiko für Farbsättigungs- und Detailverlust.

```yaml
chroma_denoise:
  enabled: true
  color_space: ycbcr_linear
  apply_stage: post_stack_linear
  protect_luma: true
  luma_guard_strength: 0.85
  star_protection: { enabled: true, threshold_sigma: 2.6, dilate_px: 2 }
  structure_protection: { enabled: true, gradient_percentile: 88 }
  chroma_wavelet: { enabled: true, levels: 2, threshold_scale: 0.95, soft_k: 1.0 }
  chroma_bilateral: { enabled: true, sigma_spatial: 1.0, sigma_range: 2.0 }
  blend: { mode: chroma_only, amount: 0.65 }
```

##### 2) Balanced (empfohlen)

Guter Standard für Smart-Telescope-Stacks mit sichtbarem Chroma-Hintergrundrauschen.

```yaml
chroma_denoise:
  enabled: true
  color_space: ycbcr_linear
  apply_stage: post_stack_linear
  protect_luma: true
  luma_guard_strength: 0.75
  star_protection: { enabled: true, threshold_sigma: 2.2, dilate_px: 2 }
  structure_protection: { enabled: true, gradient_percentile: 85 }
  chroma_wavelet: { enabled: true, levels: 3, threshold_scale: 1.25, soft_k: 1.0 }
  chroma_bilateral: { enabled: true, sigma_spatial: 1.2, sigma_range: 2.0 }
  blend: { mode: chroma_only, amount: 0.85 }
```

##### 3) Aggressiv

Für starkes Farbrauschen; erhöhtes Risiko für Desaturierung/"Plastik-Look" in schwachen Nebelbereichen.

```yaml
chroma_denoise:
  enabled: true
  color_space: ycbcr_linear
  apply_stage: post_stack_linear
  protect_luma: true
  luma_guard_strength: 0.65
  star_protection: { enabled: true, threshold_sigma: 1.9, dilate_px: 3 }
  structure_protection: { enabled: true, gradient_percentile: 80 }
  chroma_wavelet: { enabled: true, levels: 4, threshold_scale: 1.55, soft_k: 1.1 }
  chroma_bilateral: { enabled: true, sigma_spatial: 1.6, sigma_range: 2.0 }
  blend: { mode: chroma_only, amount: 1.0 }
```

---

## 9c. Luma Denoise {#luma-denoise}

Wavelet-Entrauschung der Luminanz auf dem linearen Bild nach dem Stacking, vor `chroma_denoise` (bei `post_stack_linear`), BGE und PCC. Standardmäßig aus. Defaults aus `configuration.hpp` (`LumaDenoiseConfig`); jeder Schlüssel im Detail: [A.4b Luma Denoise](#a4b-luma-denoise).

| Schlüssel `luma_denoise.*` | Default | Bedeutung |
|---|---|---|
| `enabled` | `false` | Schaltet die Luma-Wavelet-Entrauschung ein (opt-in). |
| `luma_guard_strength` | `0.85` | Schutz gegen Detailverlust, [0,1]. |
| `blend_amount` | `0.85` | Mischung aus Original- und entrauschter Luma, [0,1]. |
| `star_protection.enabled` | `true` | Sternmaske hält Sternkerne und Halos scharf. |
| `star_protection.threshold_sigma` | `6.0` | Erkennungsschwelle der Sternmaske (Sigma). |
| `star_protection.dilate_px` | `8` | Wachstumsradius der Sternmaske. |
| `star_protection.local_background_px` | `0` | Sternschnitt gegen einen lokalen Hintergrund (0 = bildweiter Himmelsmedian); 12 empfohlen für helle Nebel und Galaxien. |
| `structure_protection.enabled` | `true` | Schützt Pixel mit steilem lokalem Gradienten. |
| `structure_protection.gradient_percentile` | `90` | Gradientenschwelle der Strukturmaske. |
| `extended_source_protection.enabled` | `false` | Schützt breite, diffuse Nebel. |
| `extended_source_protection.luma_sigma` | `2.5` | Erkennungsschwelle über dem Himmel (Sigma). |
| `extended_source_protection.dilate_px` | `30` | Dilatation nach der Erkennung. |
| `wavelet.enabled` | `true` | Wavelet-Soft-Threshold-Entrauschung. |
| `wavelet.levels` | `3` | Zahl der Wavelet-Ebenen. |
| `wavelet.threshold_scale` | `1.5` | Schwellen-Multiplikator. |
| `wavelet.soft_k` | `1.0` | Exponent der Schrumpfung; 1 ist klassisches Soft-Thresholding. |
| `wavelet.boost` | `0` | Verstärkt Details deutlich über dem Rauschen (0 = nur entrauschen). |
| `wavelet.local_noise` | `false` | Schwelle je Region nach ihrem eigenen Rauschen. |
| `wavelet.noise_source` | `effective_support` | Rauschskala der Schwellen: global, image oder effective_support. |
| `bilateral.enabled` | `false` | Zusätzliche bilaterale Stufe. |
| `bilateral.sigma_spatial` | `1.5` | Räumliches Sigma (px). |
| `bilateral.sigma_range` | `2.0` | Wertebereichs-Sigma, Vielfaches des Hintergrund-Luma-Sigmas. |
| `sharpness_guard.enabled` | `false` | Nimmt zurück, wenn Sterne breiter werden. |
| `sharpness_guard.max_fwhm_increase_pct` | `1.0` | Erlaubter FWHM-Anstieg (%). |
| `sharpness_guard.min_matched_stars` | `15` | Nötige Sterne für die Prüfung. |
| `sharpness_guard.max_backoff_steps` | `2` | Rücknahmeschritte. |

---

## 10. Global Metrics

Gewichtung der globalen Frame-Qualitätsmetriken (Phase 4: GLOBAL_METRICS).

### `global_metrics.weights.background`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Bereich** | 0 – 1 |
| **Default** | `0.4` |

**Zweck:** Gewicht **α** für die Hintergrund-Metrik im globalen Qualitätsindex.

**Formel:** `Q_f = α·(-B̃_f) + β·(-σ̃_f) + γ·Ẽ_f`

**Interpretation:** Höheres Gewicht → stärkere Bestrafung von hellem Hintergrund (Lichtverschmutzung, Dämmerung). Die Metrik ist das Hintergrundniveau (Median der Hintergrundpixel, robust normiert).

---

### `global_metrics.weights.noise`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Bereich** | 0 – 1 |
| **Default** | `0.3` |

**Zweck:** Gewicht **β** für die Rausch-Metrik.

**Interpretation:** Höheres Gewicht → stärkere Bestrafung von verrauschten Frames (schlechte Kühlung, hohe ISO).

---

### `global_metrics.weights.gradient`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Bereich** | 0 – 1 |
| **Default** | `0.3` |

**Zweck:** Gewicht **γ** für die Gradienten-Metrik (Sobel-Energie).

**Interpretation:** Höheres Gewicht → stärkere Bevorzugung von Frames mit hoher Gradientenenergie (Schärfe, Struktur).

**Constraint:** Die Summe aller `global_metrics.weights.*` (auch `fwhm`, `roundness`, `star_count`, Default je `0`) muss **1.0** sein (Toleranz 0,001) — wird von `cfg.validate()` geprüft.

---

### `global_metrics.clamp`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | array [2 numbers] |
| **Default** | `[-3.0, 3.0]` |

**Zweck:** Clamp-Bereich für Q_f vor der Exponentialfunktion.

**Formel:** `G_f = exp(clip(Q_f, clamp[0], clamp[1]))`

- Clamp [-3, +3] → Gewichtsbereich [exp(-3) ≈ 0.05, exp(+3) ≈ 20.1]
- Verhindert extreme Gewichte durch Ausreißer in den Metriken

---

### `global_metrics.adaptive_weights`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` |

**Zweck:** Optionale adaptive Gewichtung der drei Metriken Hintergrund, Rauschen und Gradientenenergie (Methodik §5.3.3).

- **`true`**: Jede Metrik erhält einen Nutzen `max(corr(Metrik, Konsens der beiden anderen), 0)²`; die Gewichte folgen dem Nutzen, geclippt auf `[0.1, 0.7]` und auf die Summe der statischen Gewichte renormalisiert. FWHM, Rundheit und Sternanzahl werden nie angepasst. Bei gleichen, degenerierten oder uninformativen Nutzen bleiben die statischen Gewichte. Uninformativ heißt: der größte Nutzen liegt unter `9/n` (die stärkste Korrelation unter `3/√n`, drei Standardfehler einer Korrelation unabhängiger Reihen bei `n` Frames). Ohne diese Schwelle verschoben Korrelationen um 0.08 in einer homogenen Session (IC5070) 78 % des Gewichts auf eine Metrik.
- **`false`**: Feste Gewichte aus `global_metrics.weights`

---

### `global_metrics.weight_exponent_scale`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | >0 |
| **Default** | `1.0` |

**Zweck:** Exponent-Skalierung `k` für die globale Gewichtung `G_f = exp(k * Q_f)`.

- `k = 1.0`: Standard-Verhalten
- `k > 1.0`: stärkere Trennung guter/schlechter Frames
- `k < 1.0`: flachere Gewichtsverteilung

---

### `global_metrics.noise_variance_weighting`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Werte** | `capped`, `full`, `off` |
| **Default** | `capped` |

**Zweck:** Multipliziert das Qualitätsgewicht jedes Frames mit seiner inversen Rauschvarianz in normalisierten Einheiten, `(median σ / σ_f)²`. σ wird in `SOURCE_QUALITY_MAPS` auf dem photometrisch skalierten Cache gemessen.

Hintergrund: Die photometrische Skala (`normalization.photometric_scale`) hebt einen Frame, der durch dünne Wolken aufgenommen wurde, auf das gemeinsame Signalniveau und sein Rauschen um denselben Faktor. Der Qualitätsindex sieht das nicht: `z(σ)` und `z(E)` wachsen beide mit dem Rauschen und heben sich auf, sodass solche Frames sonst am oberen Clamp landen. Frames werden dabei nie verworfen (Methodik §1.2), nur gewichtet.

- **`capped`**: senkt nur Frames, die stärker rauschen als der Median-Frame
- **`full`**: hebt auch ruhigere Frames an; alle Gewichte werden gemeinsam so skaliert, dass keines 1 übersteigt
- **`off`**: reiner Qualitätsindex wie bisher

---

## 14. Reconstruction

Der `reconstruction:`-Block bündelt die Parameter der CFA-Forward-Drizzle-Rekonstruktion mit Multiband-Fusion. Neben `quality.pyramid` enthält er u. a. `drizzle.*` (Kernel, Pixfrac, Chunking, Speicherbudget), `clipping.*` (robustes Sample-Clipping), `coverage_gate.*` (Abdeckungs-Gates) und `multiband.*` (Bandfusion); die vollständige Feldliste steht in `tile_compile.schema.yaml`.

### `reconstruction.quality.pyramid.*` — Lokale Qualitätskarten

Steuerung der Laplacian-Pyramide für die lokalen Qualitätskarten (Source Quality Maps), mit denen Forward Drizzle jeden Bildbereich der Eingabeframes nach Schärfe und SNR gewichtet. Erzeugt in der Phase `SOURCE_QUALITY_MAPS`.

#### `reconstruction.quality.pyramid.scales`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Bereich** | 1 – 8 |
| **Default** | `4` |

**Zweck:** Anzahl der Pyramidenstufen für die Multiskalenanalyse. Mehr Stufen erfassen mehr Raumfrequenzen, erhöhen aber die Rechenzeit.

---

#### `reconstruction.quality.pyramid.base_window_px`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | 1 |
| **Default** | `4` |

**Zweck:** Radius `r` des lokalen Messfensters (`(2r+1) × (2r+1)` Pixel) für die Statistik der Qualitätskarten; er gilt auf jeder Pyramidenstufe für das dort verkleinerte Bild. Kleinere Fenster reagieren lokaler, sind aber verrauschter.

---

#### `reconstruction.quality.pyramid.sharpness_weight`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | 0 |
| **Default** | `0.6` |

**Zweck:** Gewicht der Schärfemetrik im kombinierten Qualitätsindex `Q = sharpness_weight * Q_sharp + snr_weight * Q_snr`. Zusammen mit `snr_weight` bestimmt dies die relative Bedeutung von Schärfe vs. Signal-Rausch-Verhältnis; die Summe beider Gewichte muss größer als 0 sein.

---

#### `reconstruction.quality.pyramid.snr_weight`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | 0 |
| **Default** | `0.4` |

**Zweck:** Gewicht der SNR-Metrik im kombinierten Qualitätsindex. Erhöhen bei stark verrauschten Daten mit hohem Frame-Qualitätsgefälle.

---

#### `reconstruction.quality.pyramid.score_scale`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | >0 |
| **Default** | `1.8` |

**Zweck:** Skaliert den kombinierten lokalen Qualitäts-Score vor dem Sigmoid. Höhere Werte erhöhen die Pixel-Selektivität der Qualitätskarten, damit scharfe Frames lokal stärker bevorzugt werden; die Karte bleibt weiterhin auf `[0,1]` begrenzt.

---

#### `reconstruction.quality.pyramid.artifact_sigma`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | >0 |
| **Default** | `3.0` |

**Zweck:** MAD-Multiplikator für die Artefakt-Erkennung. Pixel, deren lokale Abweichung `artifact_sigma * MAD` überschreitet, werden als Artefakt markiert und erhalten reduziertes Qualitätsgewicht.

- **Höher (z.B. 7–10):** Toleranter gegenüber Ausreißern — mehr Pixel erhalten normales Gewicht
- **Niedriger (z.B. 3–4):** Aggressivere Artefakt-Unterdrückung

---

#### `reconstruction.quality.pyramid.max_artifact_fraction`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Bereich** | >0 – 1 |
| **Default** | `0.25` |

**Zweck:** Artefakt-Anteil pro Messfenster, bei dem die lokale Qualität 0 erreicht. Der Artefakt-Faktor der Qualitätskarte fällt linear mit dem Anteil auffälliger Pixel (über `artifact_sigma`) im Fenster und erreicht bei diesem Anteil 0.

- **Erhöhen (z.B. 0.30–0.40):** Toleranter gegenüber Satellitenspuren, Wolkenresten oder Registrierungsfehlern
- **Verringern:** Stärkere Reaktion auf solche Artefakte

---

#### Weitere `reconstruction.*`-Schluessel

| Schluessel | Typ | Default | Zweck |
|------------|-----|---------|-------|
| `reconstruction.common_overlap_required_fraction` | number | `1.0` | Anteil der akzeptierten dichten Frame-Footprints (`ceil(Anteil × N)` Frames), die ein Pixel abdecken müssen, damit er zur Analysefläche `COMMON_OVERLAP` gehört; wirksamer Bereich `(0, 1]` (`0` besteht die Konfigurationsprüfung, bricht aber in der Coverage-Berechnung ab). Migriert von `stacking.common_overlap_required_fraction`. |
| `reconstruction.delete_source_cache_after_run` | boolean | `false` | Loescht den Quell-/Normalisierungs-Cache nach erfolgreichem Lauf (Plattenplatz). |
| `reconstruction.diagnostics.level` | enum | `summary` | Diagnoseumfang: `summary`, `full`. |
| `reconstruction.drizzle.internal_scale` | integer | `2` | Interner Arbeits-Scale des Drizzle-Grids (`1` oder `2`). |
| `reconstruction.drizzle.output_scale` | integer | `1` | Ausgaberaster; nur `1` (natives Raster). Die ausgelieferte Forward-Drizzle-v2-Strecke speichert auf dem nativen Ausgaberaster; `2` ist nicht umgesetzt und wird schon bei der Prüfung der Konfiguration abgelehnt, statt erst beim Planen des Drizzle-Laufs (`FDV2_PROD_OUTPUT_SCALE_UNSUPPORTED`). |
| `reconstruction.drizzle.kernel` | enum | `square` | Drizzle-Kernel; aktuell nur `square`. |
| `reconstruction.drizzle.pixfrac` | number | `0.8` | Tropfen-Schrumpffaktor der Beitraege `(0, 1]`. |
| `reconstruction.drizzle.robust_passes` | integer | `2` | Robuste Reprojektions-Durchlaeufe `[1, 6]` (migriert von `clip_iterations`). |
| `reconstruction.drizzle.min_clip_contributors` | integer | `5` | Mindestbeitraege, ab denen Sigma/MAD-Clipping aktiv wird. |
| `reconstruction.drizzle.full_frame_estimator` | boolean | `false` | Pilot + Vollframe-Schätzer: die per Hash gewählten Reservoir-Frames (max. 64) legen die Clip-Grenzen fest, danach wird der gefaltete Kandidat jedes Frames gegen diese Grenzen geprüft und akkumuliert; alle Frames bestimmen den Wert. Läuft auf CPU und CUDA, liest Qualitätskarten aller Frames; ohne CUDA ist FORWARD_DRIZZLE etwa 25-mal langsamer (der Lauf warnt); braucht weite, symmetrische Clip-Grenzen (etwa `clip_sigma_low` = `clip_sigma_high` = 5) und `reconstruction.multiband.enabled`. Schema-Standard `false`; die mitgelieferte `tile_compile.yaml` setzt `true` (mit Clip 5/5 seit 14.12.2026; mit 4/4 hatten M42, IC434 und M31 9–13 % mehr Pixelrauschen im linearen Stack und 1,5–2,5 % weniger Sternfluss). |
| `reconstruction.drizzle.chunk_rows` | integer | `0` | `0` = budgetierte Streifen (<=256 Zeilen); `>0` wird gegen das Budget geprueft. |
| `reconstruction.drizzle.chunk_halo_rows` | integer | `-1` | Kompatibilitätsfeld ohne Wirkung auf das Ergebnis; exakte Footprint-Enumeration braucht keinen Output-Halo. Erlaubt sind `-1` (automatisch) oder Werte `>= 1`; `0` wird bei der Konfigurationsprüfung abgelehnt. |
| `reconstruction.drizzle.memory_budget_mb` | integer | `0` | MeB; `0` erbt `runtime_limits.memory_budget`. |
| `reconstruction.clipping.clip_sigma_low` / `clip_sigma_high` | number | `3.0` / `3.0` | MAD-Sigma-Schwellen der robusten Beitragskontrolle. |
| `reconstruction.clipping.shared_frame_rejection` | boolean | `false` | Läuft sowohl CPU- als auch CUDA-beschleunigt. Gleicht die pro-Kanal unabhängigen Sigma-Clip-Entscheidungen zwischen R/G/B ab: verwirft ein Kandidaten-Frame auch in Kanälen, die es selbst behalten hätten, wenn genug andere Kanäle es unabhängig abgelehnt haben (siehe `shared_frame_rejection_consensus`). Adressiert CFA-bedingtes Chroma-Rauschen (anti-korrelierte Clip-Entscheidungen zwischen Kanälen, da R/G/B aus disjunkten Sensor-Pixeln stammen). Frames, die nur in einem Kanal als Kandidat auftreten, bleiben von der jeweiligen Kanal-Entscheidung unberührt. |
| `reconstruction.clipping.shared_frame_rejection_consensus` | number | `0.5` | `(0, 1]`. Schwelle des Ablehnungs-Anteils über die Kanäle, die ein Frame als Kandidat sahen: Erst wenn der Anteil sie echt übersteigt, verwirft `shared_frame_rejection` es in allen dieser Kanäle (betrifft nur Kandidaten, die der Kanal selbst behalten hätte). `1.0` deaktiviert die Konsens-Revision effektiv (bit-identisch zu `shared_frame_rejection: false`). |
| `reconstruction.clipping.bimodal_veto` | boolean | `false` | Läuft sowohl CPU- als auch CUDA-beschleunigt. Prüft nach Konvergenz des Median/MAD-Clip-Durchgangs die akzeptierte Menge auf eine kohärente zweite Population, die die gewöhnliche Grenze allein nicht von der Mehrheit getrennt hat (z. B. Frames mit einem kleinen, realen Registrierungs-/Nachführ-Offset an genau diesem Pixel) -- wahrscheinlicher bei weiten `clip_sigma_low`/`clip_sigma_high`, die bewusst gelockert sind, um echte Signalstreuung zu erhalten, und dadurch auch eine kohärente Minderheit leichter zulassen. Übersteigt die größte Lücke zwischen aufeinanderfolgenden akzeptierten Werten `bimodal_veto_gap_sigma` mal die MAD des Durchgangs und trennt dabei eine Minderheitsseite mit mindestens 2 Kandidaten und unter der Hälfte des akzeptierten Gewichts ab, wird diese Minderheit verworfen. Aktualisiert bei Auslösung zusätzlich die eingefrorenen Pilot-Grenzen des Voll-Frame-Schätzers, damit die verworfene Population nicht über spätere Nicht-Pilot-Frames wieder zugelassen wird. |
| `reconstruction.clipping.bimodal_veto_gap_sigma` | number | `2.5` | `> 0`. Vielfaches der MAD des Clip-Durchgangs, das die größte Lücke zwischen akzeptierten Werten überschreiten muss, damit `bimodal_veto` die Trennung als kohärente zweite Population statt gewöhnlicher Streuung wertet. Kleinere Werte lösen leichter aus. |
| `reconstruction.coverage_gate.min_frames` | integer | `2` | Mindestzahl gültiger registrierter Frames insgesamt (nicht je Kanal). |
| `reconstruction.coverage_gate.min_supported_fraction` | number | `0.995` | Mindestanteil der Analysefläche, den jeder Kanal mit genug Samples stützen muss `(0, 1]`. |
| `reconstruction.coverage_gate.min_channel_n_eff_floor` | number | `3.0` | Absolute Untergrenze der effektiven Samplezahl (10. Perzentil) je Kanal; die angewandte Grenze ist das Maximum aus diesem Wert und `min_channel_n_eff_fraction × N`. |
| `reconstruction.coverage_gate.min_channel_n_eff_fraction` | number | `0.15` | Relative Untergrenze der effektiven Samplezahl (10. Perzentil) je Kanal als Anteil der Zahl `N` gültiger Frames; angewandt wird das Maximum mit `min_channel_n_eff_floor`. |
| `reconstruction.coverage_gate.min_analysis_pixels` | integer | `1024` | Mindestzahl analysierbarer Pixel der Analysefläche; darunter scheitert das Gate (`insufficient_analysis_support`). |
| `reconstruction.coverage_gate.max_internal_hole_area_px` | integer | `0` | Max. zusammenhängende Fläche ohne Sample-Abdeckung innerhalb der Überlappung; `0` verlangt lückenlose Abdeckung. |
| `reconstruction.multiband.enabled` | boolean | `true` | Multiband-Fusion. Der einzige Produktionspfad (Forward Drizzle v2) setzt sie voraus: Mit `false` bricht FORWARD_DRIZZLE mit `FORWARD_DRIZZLE_V2_REQUIRES_MULTIBAND` ab, und `drizzle.full_frame_estimator` wird schon bei der Konfigurationsprüfung abgelehnt. Eingeschaltet lassen. |
| `reconstruction.multiband.levels` | integer | `3` | Bandebenen `[1, 4]`; `>=2` erfordert `quality.pyramid.scales >= 2`. |
| `reconstruction.multiband.alpha_cap` | number | `1.0` | Obergrenze des Misch-Alphas `[0, 1]`. |
| `reconstruction.multiband.fine_quality_exponent` / `medium_quality_exponent` | number | `4.0` / `2.0` | Qualitaets-Exponenten der Fein-/Mittelband-Gewichte. |
| `reconstruction.multiband.min_quality_separation` / `full_quality_separation` | number | `0.05` / `0.20` | Qualitaetsseparations-Schwellen der Bandfusion. |
| `reconstruction.multiband.min_effective_samples` / `full_effective_samples` | number | `8.0` / `24.0` | N_eff-Schwellen fuer minimale/volle Bandnutzung. |
| `reconstruction.multiband_validation.fwhm_ratio_max` | number | `0.95` | `> 0`; Median-FWHM des Multiband-Stacks muss `<= x *` raw sein. |
| `reconstruction.multiband_validation.p90_fwhm_ratio_max` | number | `1.0` | `> 0`; p90-FWHM des Multiband-Stacks vs. raw. |
| `reconstruction.multiband_validation.tail_ratio_max` | number | `1.1` | `> 0`; Sternauslaeufer-Metrik des Multiband-Stacks vs. raw. |
| `reconstruction.multiband_validation.elongation_ratio_max` | number | `1.08` | `> 0`; Stern-Elongation des Multiband-Stacks vs. raw. |
| `reconstruction.multiband_validation.background_rms_ratio_max` | number | `1.05` | `> 0`; Hintergrund-RMS vs. `drizzle_uniform` (Raw-Veto und Multiband-Gate). Erhoehen, wenn der abgetastete "Hintergrund" echte schwache Struktur enthaelt (z. B. eine feldfuellende Galaxie) und hoeheres RMS Signal statt Rauschen ist. |
| `reconstruction.multiband_validation.seam_ratio_max` | number | `1.05` | `> 0`; Nahtkontrast vs. `drizzle_uniform` an der Support-Grenze. |
| `reconstruction.multiband_validation.min_stars_fwhm` | integer | `20` | `>= 0`; gematchte Sterne fuer die FWHM-Metrik. |
| `reconstruction.multiband_validation.min_stars_p90_tail_elongation` | integer | `30` | `>= 0`; gematchte Sterne fuer p90-/Tail-/Elongations-Metriken. |
| `reconstruction.multiband_validation.max_fwhm_ci_relative_width` | number | `0.1` | `> 0`; Veto, wenn das Bootstrap-95%-KI des FWHM-Verhaeltnisses breiter als diese relative Breite ist. |

Fail-closed Gates: Scheitert eines der `coverage_gate.*`-Gates, bricht der Run
vor FORWARD_DRIZZLE mit `FORWARD_STAGE_COVERAGE_GATE_FAILED` ab; `FORWARD_DRIZZLE`
und `MULTIBAND` brechen auch kontrolliert ab, wenn Konfidenz-Gates nicht erreicht
werden. Verwirft ein Multiband-Validation-Gate einen Kandidaten, behält der
Run stattdessen die `drizzle_uniform`-Kontrolle.

---

## 15. Debayer

Es gibt keinen eigenständigen `debayer`-Konfigurationsschlüssel.

- `OSC`: Die CFA-Forward-Drizzle-Rekonstruktion arbeitet immer auf den CFA-Rohdaten und legt die Beiträge jedes Sensorpixels in seinen R-, G- oder B-Kanal; einen Demosaicing-Schritt vor dem Prewarp gibt es nicht mehr (der frühere Pfad mit `registration.debayer_first` wurde mit dem CFA-Forward-Drizzle entfernt).
- `registration.debayer_first` entscheidet heute nur, ob die lokale Feinregistrierung (`registration.smooth_local_refinement_enabled`) bei OSC-Daten laufen darf (siehe §8).
- `MONO`: kein Demosaicing.

---

## 16. Astrometry

### `astrometry.enabled`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` |

**Zweck:** Aktiviert die Phase ASTROMETRY: Plate Solving des fertigen Bildes nach dem Stacken, schreibt ein WCS. PCC und die beschriftete Vorschau brauchen dieses WCS. Die astrometrische Rettung in der Registrierung hängt nicht davon ab (siehe `registration.use_astrometry`). Ohne konfigurierten Pfad und ohne gefundenes ASTAP endet ASTROMETRY als übersprungen (`astap_not_found`) und der Run läuft ohne WCS weiter.

**Fallback-Verhalten:** Zuerst wird ASTAP verwendet. Liefert dessen Quad-Matching
keine WCS, versucht der Runner lokal und ohne Netzwerkzugriff einen Near-Solve
gegen den bereits fuer PCC installierten Siril/Gaia-DR3-Katalog. Dafuer muessen
im RGB-Stack `RA`, `DEC`, `FOCALLEN` sowie `XPIXSZ` oder `YPIXSZ` vorhanden
sein. Der Fallback schaetzt nur eine lineare TAN/CD-WCS; SIP-Verzerrungen
werden nicht erzeugt. Ist der lokale Gaia-Katalog nicht installiert oder die
Sternzuordnung nicht robust genug, bleibt die bisherige `solve_failed`-Behandlung
erhalten.

---

### `astrometry.astap_bin`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `""` |

**Zweck:** Pfad zur ASTAP-CLI. Leer bedeutet: `astap_cli`/`astap` wird im ASTAP-Datenverzeichnis, dann im `PATH` (unter Windows zusätzlich in den Installationsordnern) gesucht.

**Pfadprüfung:** Konfigurierte (nicht leere) Pfade werden im Parameterfenster, beim Run-Start und vom Runner vor der ersten Phase geprüft. Existiert die Datei nicht, sucht der Runner wie bei leerem Wert (Datenverzeichnis, `PATH`). Wird dort ASTAP mit Sternkatalog gefunden, gibt es eine Warnung und dieser wird verwendet; sonst bricht ein Run mit `astrometry.enabled=true` ab.

---

### `astrometry.astap_data_dir`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `""` |

**Zweck:** ASTAP-Datenverzeichnis. Leer bedeutet: Standardpfad (`~/.local/share/tile_compile/astap`, Windows `%LOCALAPPDATA%\tile_compile\astap`).

**Pfadprüfung:** Konfigurierte (nicht leere) Pfade werden im Parameterfenster, beim Run-Start und vom Runner vor der ersten Phase geprüft. Ein nicht existierendes Verzeichnis (z. B. aus einer Config von einem anderen Rechner) wird wie ein leerer Wert behandelt: Liegt im Standardpfad oder im `PATH` ein ASTAP mit Sternkatalog (`.290`/`.291`/`.1476`), gibt es eine Warnung und dieser wird verwendet. Sonst bricht ein Run mit `astrometry.enabled=true` ab; ist nur `registration.use_astrometry` aktiv, wird lediglich die astrometrische Rettung übersprungen (Warnung).

---

### `astrometry.search_radius`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Bereich** | 1 – 360 |
| **Default** | `180` |

**Zweck:** Suchradius in Grad, den ASTAP (`-r`) um die Startposition absucht (180 = blind solve). Werte außerhalb 1–360 scheitern an der Config-Validierung.

---

## 17. BGE (Background Gradient Extraction)

**NEU in v3.3** - Optionale Hintergrund-Gradienten-Extraktion vor PCC (Methodologie v3.3 §6.3)

BGE entfernt großräumige Hintergrundgradienten (Lichtverschmutzung, Mondlicht, Airglow) **vor** der photometrischen Farbkalibrierung, um Farbverzerrungen durch spektral ungleichmäßige Gradienten zu vermeiden.

**Implementationshinweis:** Nur `bge.method: classic` nutzt Tile-Qualitätsdaten, die aus dem rekonstruierten Bild abgeleitet werden, für die Sample-Selektion/-Gewichtung (ohne diese Tile-Daten wird classic-BGE übersprungen):
- `type` + `star_count`: Sternreiche STAR-Tiles werden konservativ ausgeschlossen bzw. abgewertet.
- `fwhm`: skaliert die effektive Sternmasken-Dilatation pro Tile.
- `quality_score`: geht als zusätzlicher Gewichtungsfaktor in die Tile-Sample-Relevanz ein.

### `bge.method`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Werte** | `none`, `classic`, `autobge`, `auto` |
| **Default** | `none` |

**Zweck:** Wählt die BGE-Engine. `none` deaktiviert BGE vollständig, `classic` nutzt die bestehende grid-/tile-basierte BGE-Implementierung (`bge.grid.*`, `bge.fit.*`, optional `bge.autotune.*`; ohne Tile-Daten der Rekonstruktion wird BGE übersprungen), `autobge` wählt die zweistufige Poly+RBF-AutoBGE-Implementierung, `auto` misst den Hintergrundgradienten programmatisch und startet AutoBGE nur dann, wenn die Gradienten-Amplitude den Schwellwert `bge.auto_detect.gradient_threshold` überschreitet — mit automatisch abgeleitetem Exclusion-Mask für Extended Sources (Galaxien, Nebel). Dies ist der einzige Ein-/Ausschalter für BGE.

> **Migrationshinweis:** `bge.enabled` (ein legacy boolean-Spiegel dieses Felds) wurde entfernt. Es konnte im Widerspruch zu `bge.method` stehen — z. B. lief BGE bei `enabled: false` neben einem veralteten `method: classic` trotzdem, weil `method` immer maßgeblich war, sobald vorhanden. Eine Config, die weiterhin `bge.enabled` setzt, schlägt jetzt beim Laden mit einem Validierungsfehler fehl, der auf `bge.method` verweist. Ersetze `enabled: true` durch `method: classic` (oder `autobge`) und `enabled: false` durch `method: none`.

### `bge.auto_detect.gradient_threshold`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Bereich** | `0.01 – 0.5` |
| **Default** | `0.05` |

**Zweck:** Minimale relative Gradienten-Amplitude, die bei `bge.method: auto` AutoBGE auslöst. Der G-Kanal wird in 64-px-Blöcke geteilt; durch die Block-Mediane der dunkleren 70 % wird eine Ebene gelegt, ihre Spanne über das Bild geteilt durch den Himmelsmedian ist die Gradienten-Amplitude. Werte darunter: BGE wird übersprungen. Empfohlen: `0.03–0.10`; kleiner = empfindlicher (mehr Felder bekommen BGE), größer = konservativer.

### `bge.auto_detect.extended_source_sigma`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Bereich** | `1 – 6` |
| **Default** | `3.0` |

**Zweck:** Detektionsschwelle für Extended Sources (Galaxien-Discs, große Nebel) im Block-Median-Gitter. Blöcke, deren Median `sky_median + N × sky_sigma` überschreitet, werden vom AutoBGE-Sample-Set ausgeschlossen, damit der Poly/RBF-Fit nur echte Himmelspixel verwendet. Empfohlen: `2.5–4.0`.

### `bge.auto_detect.extended_source_dilate_px`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Bereich** | `0 – 200` |
| **Default** | `50` |

**Zweck:** Morphologische Dilation (Pixel in voller Auflösung) des erkannten Extended-Source-Exclusion-Masks. Größere Werte geben mehr Sicherheitsmarge um Galaxien-Halos und Nebelränder. Empfohlen: `30–80`.

### `bge.autobge.num_sample_points`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Bereich** | `0 – 3000` |
| **Default** | `0` |

**Hinweis:** Die Bereichsprüfungen der `bge.autobge.*`-Werte laufen für jede `bge.method`; ein Wert außerhalb des Bereichs wird auch mit `none`/`classic` abgelehnt.

**Zweck:** Anzahl der AutoBGE-Sample-Punkte. `0` = automatische Berechnung anhand der Bildgröße (ca. 1 Punkt pro 800 downsampled Pixel, begrenzt auf 200–3000). Höhere Werte = dichtere Abtastung, langsamere Verarbeitung. Empfohlen: `0` (auto) für die meisten Fälle, `800–1500` für große Bilder mit komplexen Gradienten.

### `bge.autobge.poly_degree`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Bereich** | `1 – 6` |
| **Default** | `2` |

**Zweck:** Grad des ersten Polynom-Fits. `2` = quadratisch (erfasst breite Gradienten), `3` = kubisch (erfasst komplexe Gradienten). Höhere Grade riskieren Overfitting an Bildstruktur. Empfohlen: `2` für die meisten Datensätze, `3` nur für sehr starke asymmetrische Gradienten.

### `bge.autobge.rbf_smooth`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Bereich** | `0 – 10` |
| **Default** | `2.0` |

**Zweck:** Glättungsterm der RBF-Interpolation in der zweiten AutoBGE-Stufe, die die Residuen nach dem Polynom-Fit modelliert; er wird auf die Diagonale der Multiquadric-Matrix addiert. `0` interpoliert die Stichprobenwerte exakt, größere Werte geben ein glatteres Residuenmodell, das lokalen Gradienten weniger folgt.

### `bge.autobge.downsample_scale`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Bereich** | `1 – 8` |
| **Default** | `4` |

**Zweck:** Downscaling-Faktor für das Arbeitsbild. `4` = 4x Downsample (16x weniger Pixel). Höhere Werte = schnellere Verarbeitung, geringere räumliche Auflösung des Hintergrundmodells. Bereich `1–8`. Empfohlen: `4` für Vollauflösung, `2` für kleine Bilder.

### `bge.autobge.patch_size`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Bereich** | ungerade, `3 – 101` |
| **Default** | `35` |

**Zweck:** Ungerade Kantenlänge des quadratischen Patches, in dem jeder AutoBGE-Sample-Punkt den Hintergrund misst, in Pixeln des verkleinerten Arbeitsbilds (`downsample_scale`). Größere Patches sind robuster gegen Rauschen und Sterne, mitteln aber mehr Struktur.

### `bge.autobge.patch_estimator`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `median`, `sigma_clipped_median` |
| **Default** | `"sigma_clipped_median"` |

**Zweck:** Lokaler Hintergrund-Estimator für jeden Sample-Patch, beim Platzieren der Punkte wie beim Fit. `median` = Median der positiven Pixel. `sigma_clipped_median` = verwirft in einem einzigen Durchgang alle Pixel außerhalb Median ± 3 Sigma (aus der MAD) und nimmt den Median des Rests; robuster bei vielen Sternen/Cosmic Rays.

### `bge.autobge.stretch_mode`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `none`, `linear`, `mtf` |
| **Default** | `"linear"` |

**Zweck:** Working-Space-Transform nur für AutoBGE-Sampling/Fitting; das Modell wird danach in die Originalwerte zurückgerechnet. `none` arbeitet auf den Rohwerten. `linear` skaliert jeden Kanal linear zwischen 1. und 99. Perzentil und ist der konservative Default, weil die spätere HyperMetric-Stretch-Phase unabhängig am Ende arbeitet und BGE additiv im linearen Bild bleiben soll. `mtf` ist nur für AutoBGE-Parität/Experimente gedacht.

### `bge.autobge.stretch_target_median`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Bereich** | `0.01 – 0.99` |
| **Default** | `0.25` |

**Zweck:** Zielmedian für den Working-Space-Stretch (nur bei `stretch_mode=mtf`; bei `linear` und `none` ohne Wirkung). Der Median jedes Kanals wird im Arbeitsbild auf diesen Wert gestreckt, bevor Sample-Punkte gesucht werden; höhere Werte heben schwache Bereiche stärker an.

### `bge.autobge.border_margin`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Bereich** | `0 – 250` |
| **Default** | `10` |

**Zweck:** Randstreifen in Pixeln des verkleinerten Arbeitsbilds (`downsample_scale`), in dem keine AutoBGE-Sample-Punkte liegen. Randpixel enthalten oft Stacking-Artefakte oder Vignettierung. Erhöhen bei starken Randeffekten.

### `bge.autobge.bright_exclusion_fraction`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Bereich** | `0.01 – 0.99` |
| **Default** | `0.2` |

**Zweck:** Anteil der hellsten gültigen Pixel des Arbeitsbilds, auf denen kein AutoBGE-Sample-Punkt liegen darf (`0.2` = die hellsten 20 %). Höhere Werte halten Nebel und Galaxien zuverlässiger aus dem Modell, lassen aber weniger Himmel zum Abtasten.

### `bge.autobge.gradient_descent_max_iters`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | `1` |
| **Default** | `100` |

**Zweck:** Max. Schritte, in denen jeder Sample-Punkt zu seinem dunkelsten Nachbarpixel wandert, bis kein Nachbar dunkler ist; er entfernt sich höchstens knapp den halben Punktabstand von seinem Start. Höhere Werte finden dunklere Hintergrund-Spots, erhöhen Laufzeit. Bereich `1–500`. Empfohlen: `100`.

### `bge.autobge.random_seed`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Default** | `42` |

**Zweck:** Zufallsseed für deterministische Sample-Point-Generierung. Gleicher Seed + gleiches Bild = identische Ergebnisse. Ändern für alternative Sample-Platzierungen zum Vergleich.

### `bge.autobge.normalize_between_stages`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Wenn `true`, wird das Residual-Bild nach der Polynom-Stufe um die Differenz der Patch-Mediane an den Sample-Punkten (Arbeitsbild minus Residuum) verschoben. Das hält die Residuen positiv, damit die RBF-Stufe genug gültige Sample-Punkte findet (Werte ≤ 0 werden beim Sampling verworfen). Die Verschiebung ist konstant und ändert die Form des Modells nicht. Empfohlen: `true`.

### `bge.autobge.apply_guards`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Wenn `true`, vergleicht AutoBGE je Kanal die Hintergrundstreuung und die grobe Ebenen-Steigung vor und nach der Korrektur sowie die Farbstreuung des Hintergrunds. Verschlechtert sich die Streuung oder die Farbstreuung, bleibt das Bild unverändert; eine schlechtere Steigung verwirft die Korrektur nur, wenn sie nicht zugleich die Hintergrundniveaus der Kanäle angleicht. Mit `false` wird jedes erfolgreich gefittete Modell ohne diese Prüfung angewandt. Empfohlen: `true`.

### `bge.autobge.mono_mode`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `rgb_duplicate`, `disabled` |
| **Default** | `"rgb_duplicate"` |

**Zweck:** Behandlung von Mono-Bildern; AutoBGE erkennt ein Mono-Bild daran, dass R, G und B pixelweise gleich sind. `rgb_duplicate` fittet das Modell einmal auf diesem Kanal und zieht es von R, G und B ab; das Bild bleibt mono. `disabled` überspringt AutoBGE für Mono-Bilder, das Bild bleibt unkorrigiert. Farbbilder sind nicht betroffen.

### `bge.autobge.user_sample_points`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | array |
| **Default** | `[]` |

**Zweck:** Manuelle AutoBGE-Stützpunkte in normierten Bildkoordinaten, je Punkt `[x, y]` oder `{x, y}` mit `x`, `y` in `[0, 1]`. Die Punkte werden in der zufälligen Auswahl immer behalten und zählen zu `num_sample_points`, damit das Modell bestimmte Hintergrundstellen sicher berücksichtigt. Koordinaten außerhalb von `[0, 1]` lehnt schon das Laden der Konfiguration ab; Punkte innerhalb der Sampling-Maske (Flächen ohne Daten, `exclusion_polygons`, helle Struktur nach `structure_thresh_percentile`, bei `auto` ausgedehnte Objekte) werden verworfen. Nur bei `autobge` und `auto` verwendet. Leer = nur automatische Stützpunkte.

### `bge.autobge.exclusion_polygons`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | array von Polygonen |
| **Default** | `[]` |

**Zweck:** Manuelle Ausschlussflächen für die AutoBGE-Stichprobe in normierten Bildkoordinaten. Jedes Polygon ist eine Liste von mindestens 3 Punkten `[x, y]` oder `{x, y}` mit `x`, `y` in `[0, 1]`; ein Polygon mit weniger Punkten lehnt die Validierung ab (bei jeder `bge.method`). Nur bei `autobge` und `auto` verwendet. Pixel innerhalb eines Polygons liefern keine Hintergrund-Stichproben (z. B. ausgedehnter Nebel, den die automatische Maske nicht erfasst). Das Modell selbst wird weiterhin auf das ganze Bild angewandt.

### `bge.tile_weight_lambda_structure`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Bereich** | `> 0` |
| **Default** | `1.0` |

**Zweck:** Nur bei `bge.method: classic`. Lambda in Tile-Reliabilitätsgewicht `w_t = exp(-lambda * structure_score_t) * (1 - masked_fraction_t)`. Höhere Werte gewichten strukturreiche Tiles aggressiver ab. Empfohlen: `1.0` für moderate Felder, `2.0+` für dichte Nebulosität.

### `bge.sample_quantile`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Bereich** | `(0.0, 0.5]` |
| **Default** | `0.20` |

**Zweck:** Nur bei `bge.method: classic` und `sample_estimator: quantile`. Quantil für Tile-Hintergrund-Schätzung (v3.3 §6.3.2b). Niedrigere Werte (`0.10–0.15`) sind konservativer, resistent gegen Nebelkontamination. `0.50` = Median, geeignet für stark maskierte Felder. Bereich `(0, 0.5]`.

### `bge.sample_estimator`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `quantile`, `sigma_clipped_median`, `sextractor_mode`, `biweight` |
| **Default** | `"quantile"` |

**Zweck:** Nur bei `bge.method: classic`. Schätzer für den Hintergrundwert eines Tiles.

- **`quantile`**: Quantil `bge.sample_quantile` der Tile-Pixel (bisheriges Verhalten).
- **`sigma_clipped_median`**: Median nach Sigma-Clipping.
- **`sextractor_mode`**: Modus `2,5 · Median − 1,5 · Mittelwert` nach Sigma-Clipping; weicht er mehr als 30 % vom Median ab, wird der Median verwendet.
- **`biweight`**: Biweight-Lageschätzer.

Mit `bge.autotune.enabled: true` wird der eingestellte Schätzer gegen `quantile` und `sextractor_mode` verglichen, bei `strategy: extended` gegen alle vier.

### `bge.min_sample_bg_value`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Bereich** | `>= 0` |
| **Default** | `1.0` |

**Zweck:** Nur bei `bge.method: classic`. Untergrenze für Tile-Hintergrund-Stichproben. Stichproben mit kleinerem Wert (z. B. nahezu leere Ränder oder Artefakte) gehen weder in den globalen Ausreißer-Test noch in die Zell-Aggregation ein.

### `bge.structure_thresh_percentile`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Bereich** | `[0.0, 1.0]` |
| **Default** | `0.65` |

**Zweck:** Perzentil-Schwelle für Struktur (v3.3 §6.3.2a), von beiden Engines genutzt. In classic-BGE werden je Tile die Pixel verworfen, deren lokaler Gradient über diesem Perzentil liegt (pixelweise, nicht ganze Tiles); Autotune testet Werte ab `0.80`. In AutoBGE (`autobge`, `auto`) erhalten Pixel, deren Helligkeit (Luma) über diesem Perzentil liegt, keine Sample-Punkte (`0.65` = die hellsten 35 %). Niedrigere Werte schließen mehr aus und schützen besser vor Nebel, lassen aber weniger Samples.

### `bge.min_tiles_per_cell`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | `1` |
| **Default** | `3` |

**Zweck:** Nur bei `bge.method: classic`. Mindestanzahl gültiger Tile-Samples pro Grid-Cell für valide Hintergrund-Schätzung (v3.3 §6.3.3d). Zellen mit weniger Tiles triggern `insufficient_cell_strategy`. Empfohlen: `3`.

### `bge.min_valid_sample_fraction_for_apply`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Bereich** | `(0.0, 1.0]` |
| **Default** | `0.30` |

**Zweck:** Nur bei `bge.method: classic`. Kanalweise Sicherheitsgrenze für BGE-Apply. Wenn `valid_tile_samples / total_tile_samples` unter diesem Wert liegt, wird BGE für den Kanal übersprungen.

### `bge.min_valid_samples_for_apply`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | `1` |
| **Default** | `96` |

**Zweck:** Nur bei `bge.method: classic`. Absolute kanalweise Sicherheitsgrenze für BGE-Apply. Wenn weniger robuste valide Tile-Samples als dieser Wert vorhanden sind, wird BGE für den Kanal übersprungen.

### `bge.mask.star_dilate_px`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | `0` |
| **Default** | `4` |

**Zweck:** Nur bei `bge.method: classic`. Dilatation der Stern-Maske in Pixeln (v3.3 §6.3.2a). Erweitert die Ausschlusszone um Sterne, um Halo-Kontamination der Hintergrund-Samples zu verhindern; ist die FWHM des Tiles bekannt, kommt `round(0.25 × FWHM)` hinzu, höchstens 8 px. Empfohlen: `4–6` (normal), `8–12` (Weitwinkel/helle Sterne).

### `bge.mask.sat_dilate_px`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | `0` |
| **Default** | `4` |

**Zweck:** Nur bei `bge.method: classic`. Dilatation der Sättigungs-Maske in Pixeln (v3.3 §6.3.2a). Erweitert die Ausschlusszone um gesättigte Pixel/cores. Empfohlen: `4–6`, erhöhen bei Sensoren mit starkem Blooming.

### `bge.grid.N_g`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | `1` |
| **Default** | `32` |

**Zweck:** Nur bei `bge.method: classic`. Ziel-Grid-Auflösung (v3.3 §6.3.8): Zellgröße `G = max(2 × Tile-Größe, G_min_px, min(W,H) / N_g)`, gedeckelt auf `G_max_fraction × min(W,H)`, aber nie unter `max(2 × Tile-Größe, G_min_px)`. Höhere Werte erzeugen feinere Grids für bessere Gradientenerfassung, benötigen aber mehr Samples pro Zelle. Empfohlen: `32–36` für typische DSO-Aufnahmen, `48+` für Weitwinkel.

### `bge.grid.G_min_px`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | `1` |
| **Default** | `64` |

**Zweck:** Nur bei `bge.method: classic`. Minimaler Grid-Abstand in Pixeln (v3.3 §6.3.8); hat Vorrang vor der Obergrenze aus `G_max_fraction`. Verhindert zu kleine Zellen auf großen Bildern. Empfohlen: `56–64`.

### `bge.grid.G_max_fraction`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Bereich** | `(0, 1]` |
| **Default** | `0.25` |

**Zweck:** Nur bei `bge.method: classic`. Maximaler Grid-Abstand als Bruchteil von `min(W,H)` (v3.3 §6.3.8). Verhindert zu große Zellen auf kleinen Bildern; liegt die Obergrenze unter `max(2 × Tile-Größe, G_min_px)`, gilt diese Untergrenze. Empfohlen: `0.25`.

### `bge.grid.insufficient_cell_strategy`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `discard`, `nearest`, `radius_expand` |
| **Default** | `"discard"` |

**Zweck:** Nur bei `bge.method: classic`. Strategie für Grid-Cells mit weniger als `min_tiles_per_cell` Samples (v3.3 §6.3.3d).

- **`discard`**: Cell wird vom Fit ausgeschlossen (konservativ; das Modell interpoliert dort)
- **`nearest`**: übernimmt Wert und Gewicht der nächsten gültigen Zelle
- **`radius_expand`**: sammelt Samples aus Ringen wachsenden Radius um die Zelle, bis `min_tiles_per_cell` erreicht ist, und nimmt deren Median

`nearest` und `radius_expand` füllen Lücken (z. B. am Bildrand), können aber Werte in Bereiche ohne eigene Daten tragen.

### `bge.fit.method`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `rbf`, `poly`, `spline`, `bicubic`, `modeled_mask_mesh` |
| **Default** | `"rbf"` |

**Zweck:** Nur bei `bge.method: classic`. Surface-Fitting-Methode (v3.3 §6.3.7).

- **`rbf`**: Radial Basis Functions mit IRLS (empfohlen, flexibel)
- **`poly`**: Robustes Polynom (Order 2-3, breite Gradienten, schneller)
- **`spline`**: Thin-plate-RBF mit λ ≥ 1e-4
- **`bicubic`**: bikubische Interpolation der Zellwerte ohne Fit
- **`modeled_mask_mesh`**: Segmentierungs- und maskengestützter Mesh-Sky-Fit mit heller Quellenmodellierung (empfohlen bei großflächigem Nebel/Vordergrund wie M31/M42)

### `bge.fit.robust_loss`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `huber`, `tukey` |
| **Default** | `"huber"` |

**Zweck:** Nur bei `bge.method: classic` (Fits `rbf`, `spline`, `poly`). Robust-Loss-Funktion für IRLS (v3.3 §6.3.7). `huber` gibt Residuen bis `huber_delta` volles Gewicht, größeren das Gewicht δ/|r| (moderate Outlier-Rejektion). `tukey` gewichtet mit (1 − (r/δ)²)² und gibt Residuen über `huber_delta` Gewicht 0 (aggressiv). Empfohlen: `huber`.

### `bge.fit.huber_delta`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Minimum** | `> 0` |
| **Default** | `1.5` |

**Zweck:** Nur bei `bge.method: classic`. Übergangspunkt δ der robusten IRLS-Gewichtung, für `huber` wie für `tukey` (dort als Abschneidegrenze). Das Residuum ist die Abweichung des Zellwerts vom Modell in Bildeinheiten (nicht in Sigma), die Wirkung hängt also von der Datenskala ab. Kleinere δ = mehr Outlier-Rejektion, größere nähern den Fit den kleinsten Quadraten an.

### `bge.fit.irls_max_iterations`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | `1` |
| **Default** | `10` |

**Zweck:** Nur bei `bge.method: classic`. Maximale IRLS-Iterationen. Höhere Werte = bessere Konvergenz, langsamere Laufzeit. Empfohlen: `10`.

### `bge.fit.irls_tolerance`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Minimum** | `> 0` |
| **Default** | `1e-4` |

**Zweck:** Nur bei `bge.method: classic`. IRLS-Konvergenz-Toleranz: Stop, wenn sich die Koeffizienten um höchstens `irls_tolerance` mal ihre Größe ändern. Empfohlen: `1e-4`.

### `bge.fit.polynomial_order`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Werte** | `2`, `3` |
| **Default** | `2` |

**Zweck:** Polynom-Ordnung (nur bei `bge.method: classic` mit `fit.method=poly` und für den Polynom-Kandidaten des Autotune bei `rbf`). `2` = quadratisch (breite Gradienten, sicher). `3` = kubisch (komplexe asymmetrische Gradienten, höheres Overfitting-Risiko). Empfohlen: `2`. Die Werte `2`, `3` stehen nur im Schema; `config.cpp` prüft den Wert nicht.

### `bge.fit.rbf_phi`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `multiquadric`, `thinplate`, `gaussian` |
| **Default** | `"multiquadric"` |

**Zweck:** RBF-Kernel-Typ (nur bei `bge.method: classic` und `fit.method=rbf`; `spline` nutzt immer `thinplate`; v3.3 §6.3.7).

- **`multiquadric`**: `φ(d;μ) = √(d² + μ²)` (empfohlen)
- **`thinplate`**: `φ(d) = d² log(d)` (scale-invariant)
- **`gaussian`**: `φ(d;μ) = exp(-d²/(2μ²))` (glatt)

### `bge.fit.rbf_mu_factor`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Default** | `1.0` |

**Zweck:** RBF-Shape-Parameter: `μ = rbf_mu_factor * G` (v3.3 §6.3.7), nur für die Kernel `multiquadric` und `gaussian` (`thinplate` nutzt μ nicht). Kontrolliert die Breite der Basisfunktionen. Höhere Werte = glattere Oberflächen. Empfohlen: `1.0–1.5`.

### `bge.fit.rbf_lambda`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Default** | `1e-6` |

**Zweck:** Startwert der RBF-Regularisierung λ (v3.3 §6.3.7), nur bei `fit.method` `rbf` oder `spline` (dort mindestens `1e-4`). λ, geteilt durch das Zellgewicht, wird auf die Diagonale der RBF-Matrix addiert. Der Fit probiert λ, 3λ, … bis 243λ (begrenzt auf 1e-8 bis 0,1) und wählt das größte λ, dessen Fehler an den Zellen unter max(0,15; 0,2 × Streuung der Zellwerte) bleibt, sonst das mit dem kleinsten Fehler.

### `bge.fit.rbf_epsilon`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Default** | `1e-10` |

**Zweck:** Kleiner Versatz im Thin-plate-Kernel (v3.3 §6.3.7): gerechnet wird `(d+ε)²·log(d+ε)`, damit der Kernel bei d = 0 endlich bleibt (vermeidet log(0)). Nur beim Kernel `thinplate` (also auch bei `fit.method: spline`); `multiquadric` und `gaussian` nutzen ihn nicht. Der Default passt praktisch immer.

### `bge.autotune.enabled`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` |

**Zweck:** Aktiviert deterministisches konservatives Auto-Tuning von BGE (v3.3.6 §6.3.7), nur bei `bge.method: classic` und nicht mit `fit.method: modeled_mask_mesh`. Wenn `true`, führt BGE je Kanal eine Cross-Validation-Suche über Estimator, Quantile, Struktur-Schwellen, `rbf_mu_factor` und (bei `rbf`) `poly` durch. Erhöht Laufzeit, verbessert Qualität bei schwierigen Feldern.

### `bge.autotune.strategy`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `conservative`, `extended` |
| **Default** | `"conservative"` |

**Zweck:** Umfang des Kandidatenraums fuer Auto-Tuning. `conservative` = kleine Menge sicherer Parameterkombinationen (schneller). `extended` = weiter Suchraum (langsamer, besser bei Nebulosität/komplexen Gradienten).

### `bge.autotune.max_evals`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | 1 |
| **Default** | `24` |

**Zweck:** Harte Obergrenze getesteter Parameter-Kandidaten pro Kanal. Jede Eval fittet ein volles Hintergrundmodell. Empfohlen: `24` (conservative), `32` (extended).

### `bge.autotune.holdout_fraction`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Bereich** | `[0.05, 0.50]` |
| **Default** | `0.25` |

**Zweck:** Deterministischer Validierungsanteil für `E_cv` im Ziel `J`: Anteil der gültigen Grid-Zellen (nicht Sample-Punkte), die für die Validierung zurückgehalten und nicht für den Fit verwendet werden. Bereich `[0.05, 0.50]`. Empfohlen: `0.20–0.25`.

### `bge.autotune.alpha_flatness`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Minimum** | 0 |
| **Default** | `0.25` |

**Zweck:** Gewichtung des Flatness-Terms `E_flat` in `J`. Höhere Werte priorisieren glattere Hintergründe. Empfohlen: `0.25–0.40` (schwache Gradienten), `0.40–0.80` (starke Gradienten).

### `bge.autotune.beta_roughness`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | float |
| **Minimum** | 0 |
| **Default** | `0.10` |

**Zweck:** Gewichtung des Roughness-Terms `E_rough` in `J`. Höhere Werte bestrafen bucklige Modelle stärker. Empfohlen: `0.08–0.15`.

---

## 18. PCC

**Implementationshinweis:** PCC liest keine Tile-Metriken; die frühere tile-basierte Sterngewichtung (v3.3.6) gibt es in der Single-Method-Pipeline nicht mehr. Tile-Daten der Rekonstruktion nutzt nur `bge.method: classic`.

**Ablauf:** PCC läuft nach ASTROMETRY und BGE und braucht ein WCS. Ist `pcc.enabled` aus oder fehlt ein WCS, wird PCC übersprungen, und ein `chroma_denoise` mit `apply_stage: post_pcc` läuft nicht. Ob HYPERMETRIC_STRETCH ohne erfolgreiche PCC läuft, entscheidet `hypermetric_stretch.require_successful_pcc`.

### `pcc.enabled`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` |

**Zweck:** Aktiviert photometrische Farbkalibrierung (PCC). Die Aperturphotometrie der Sterne im gestackten Bild wird mit Katalogfarben (Gaia/APASS) verglichen; daraus folgen Kanalverstärkungen für R und B relativ zu G. PCC braucht ein gültiges WCS (`astrometry.enabled`); ohne WCS endet die Phase als `skipped` (`no_wcs`), und `hypermetric_stretch.require_successful_pcc` entscheidet, ob der Lauf scheitert.

**Hinweis, Defaults:** Mit den C++-Defaults (`hypermetric_stretch.enabled: true`, `hypermetric_stretch.require_successful_pcc: true`, `pcc.enabled: false`, `astrometry.enabled: false`) läuft ein OSC-Lauf durch, aber ohne PCC und ohne HMS: HYPERMETRIC_STRETCH wird mit `reason: pcc_not_successful`, `pcc_reason: disabled` übersprungen, die Ausgabe bleibt linear. Für ein kalibriertes, gestrecktes Bild `astrometry.enabled` und `pcc.enabled` einschalten; ist PCC eingeschaltet und scheitert (kein WCS, keine Katalogsterne, Fit gescheitert), scheitert der Lauf bei `require_successful_pcc: true`. Mit `require_successful_pcc: false` streckt HMS stattdessen das unkalibrierte RGB.

---

### `pcc.source`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `auto`, `siril`, `vizier_gaia`, `vizier_apass` |
| **Default** | `"auto"` |

**Zweck:** Katalog-/Provider-Auswahl für PCC. `auto` versucht zuerst den lokalen Siril-Gaia-Katalog (`siril_catalog_dir`, sonst Sirils Standardpfad), dann VizieR Gaia DR3 online und zuletzt VizieR APASS DR9. `siril` nutzt nur den lokalen Katalog; `vizier_gaia` und `vizier_apass` fragen nur diesen Online-Dienst ab. Der Wert wird nicht validiert: ein unbekannter Wert wirkt wie `auto`.

---

### `pcc.mag_limit`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Bereich** | 1 – 22 |
| **Default** | `14.0` |

**Zweck:** Grenzmagnitude für PCC-Katalogstern-Matching. Höhere Werte schließen schwächere Sterne ein. ACHTUNG: Bei kleinen Sensoren oder dichten Sternfeldern kann mag_limit > 15 Sterne unterhalb der Nachweisgrenze einschließen. Bereich 1–22 (nur im Schema; `config.cpp` prüft ihn nicht). Empfohlen: 14.

---

### `pcc.mag_bright_limit`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Bereich** | 0 – 15 |
| **Default** | `6.0` |

**Zweck:** Helligkeitsgrenze für PCC-Katalogsterne. Sterne heller als dieser Wert werden ausgeschlossen (gesättigte Sterne geben unzuverlässige Photometrie). Bereich 0–15 (nur im Schema; `config.cpp` prüft ihn nicht). Empfohlen: 6.

---

### `pcc.aperture_radius_px`, `pcc.annulus_inner_px`, `pcc.annulus_outer_px`

| Key | Typ | Default | Constraint |
|-----|-----|---------|------------|
| `pcc.aperture_radius_px` | number | `8.0` | >0 |
| `pcc.annulus_inner_px` | number | `12.0` | >0 |
| `pcc.annulus_outer_px` | number | `18.0` | >0 |

**Zweck:** Apertur-/Annulus-Geometrie für Sternphotometrie. `aperture_radius_px` ist der photometrische Apertur-Radius, `annulus_inner_px` und `annulus_outer_px` definieren den Sky-Annulus für lokale Hintergrundschätzung. Verwendet bei `radii_mode=fixed`.

---

### `pcc.min_stars`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | 3 |
| **Default** | `10` |

**Zweck:** Mindestanzahl gematchter Katalogsterne für PCC. Darunter wird PCC übersprungen. Bereich: >= 3. Empfohlen: 10.

---

### `pcc.sigma_clip`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | >0 |
| **Default** | `2.5` |

**Zweck:** Sigma-Clipping-Schwelle für PCC-Ausreißer-Ablehnung. Sterne mit Residuen > sigma_clip × std werden abgelehnt. Bereich: > 0. Empfohlen: 2.5.

---

### `pcc.background_model`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `median`, `plane` |
| **Default** | `"plane"` |

**Zweck:** Lokales Annulus-Hintergrundmodell fuer Sternphotometrie (`plane` empfohlen bei Gradienten).

### `pcc.max_condition_number`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | `>= 1.0` |
| **Default** | `3.0` |

**Zweck:** Obergrenze der Matrix-Konditionszahl; verhindert instabile PCC-Loesungen.

### `pcc.max_residual_rms`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | `> 0` |
| **Default** | `0.35` |

**Zweck:** Obergrenze fuer robusten Fit-Residuen-RMS; verwirft verrauschte/instabile PCC-Fits.

---

### `pcc.radii_mode`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Werte** | `fixed`, `auto_fwhm` |
| **Default** | `"auto_fwhm"` |

**Zweck:** Radiusmodus fuer Apertur/Annulus (`auto_fwhm` = adaptive Radien aus Seeing-FWHM).

---

### `pcc.aperture_fwhm_mult`, `pcc.annulus_inner_fwhm_mult`, `pcc.annulus_outer_fwhm_mult`, `pcc.min_aperture_px`

| Key | Typ | Default | Constraint |
|-----|-----|---------|------------|
| `pcc.aperture_fwhm_mult` | number | `1.8` | >0 |
| `pcc.annulus_inner_fwhm_mult` | number | `3.0` | >0 |
| `pcc.annulus_outer_fwhm_mult` | number | `5.0` | >0 |
| `pcc.min_aperture_px` | number | `4.0` | >0 |

**Zweck:** Parameter für FWHM-adaptive PCC-Radien (v3.3.6 §6.4.2), nur bei `radii_mode: auto_fwhm`:

- Aperturradius = max(`min_aperture_px`, `aperture_fwhm_mult` · FWHM)
- innerer Annulusradius = max(Aperturradius + 1, `annulus_inner_fwhm_mult` · FWHM)
- äußerer Annulusradius = max(innerer Radius + 2, `annulus_outer_fwhm_mult` · FWHM)

---

### `pcc.siril_catalog_dir`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `""` |

**Zweck:** Lokaler Siril-Gaia-Katalogpfad für `pcc.source` `siril` und `auto`; leer = Standardpfad. Die beschriftete Vorschau (Abschnitt 21) liest ihre Sterne ebenfalls von dort.

**Pfadprüfung:** Konfigurierte (nicht leere) Pfade werden im Parameterfenster, beim Run-Start und vom Runner vor der ersten Phase geprüft. Enthält der Pfad keinen Siril-Gaia-Katalog, wird der Standardpfad verwendet, falls dort einer liegt (Warnung). Sonst: `pcc.source: auto` fragt VizieR online ab (Warnung, Internet nötig); `pcc.source: siril` bricht den Run ab.

### `pcc.background_neutralization_mode`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `auto` |
| **Erlaubte Werte** | `always`, `auto`, `off` |

**Zweck:** Steuert die Hintergrundneutralisierung nach dem PCC-Apply unabhaengig von `chroma_strength` und vom Matrix-Typ. `always` erzwingt neutrale Hintergrund-Offsets, `off` erhaelt die kanalweisen Hintergrundwerte, und `auto` neutralisiert einen raeumlich kohaerenten globalen Farbstich vollstaendig, schwaecht die Korrektur bei lokal variierender Nebel-/Feldstruktur aber ab oder ueberspringt sie. Diagonale PCC-Gains werden um den jeweiligen Kanalhintergrund angewendet und neutralisieren ihn daher nicht implizit.

### `pcc.highlight_protection`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `auto` |
| **Erlaubte Werte** | `auto`, `off` |

**Zweck:** Schutz gesaettigter Kerne nach dem PCC-Apply. Pixel am Weisspunkt des Sensors tragen keine Farbe mehr: ein Kanal ist abgeschnitten (meist Gruen zuerst), die anderen steigen noch. Die PCC-Gains machen daraus einen Farbstich, z. B. einen magentafarbenen Kern (Canon-M42: R x1.31, B x1.56 auf abgeschnittenem G). `auto` sucht den Weisspunkt in der PCC-Eingabe als Plateau nahe dem oberen Ende des Histogramms jedes Kanals (oberstes 1 %, 400 logarithmische Bins; ein Bin mit mindestens 30 Pixeln und dem 8-fachen Median der Bins darunter). Mindestens zwei Kanaele muessen innerhalb von 3 % uebereinstimmen; ein Kanal ohne eigenes Plateau uebernimmt deren Median. Hat nur ein Kanal ein Plateau, gilt es fuer alle Kanaele, wenn mindestens ein weiterer Kanal es erreicht: mindestens 5 Pixel innerhalb von 3 % unter dem Niveau und kein Pixel mehr als 3 % darueber (in einem Stack verschobener Frames haeufen sich kleine Clips oft nur in einem Kanal; M45: G-Plateau bei 4061, R und B mit Maxima 4086 und 4113). Pixel, deren Eingabe in irgendeinem Kanal `highlight_knee` des Weisspunkts erreicht (5x5-Maximum, dann 5x5-Mittel, damit der Uebergang ausserhalb des abgeschnittenen Bereichs liegt und am Rand nicht flackert), werden bei gleicher Rec.709-Luminanz zur Farbe `highlight_color` gemischt. Ein Kanal-Plateau, ueber dem mehr Pixel liegen (ueber 1.02x des Niveaus) als auf ihm (innerhalb 1 %), zaehlt nicht: ein Clip hat kaum etwas ueber sich. Ohne Plateau (kein Clipping, oder nur ein Kanal, den kein anderer erreicht) aendert sich nichts. Alle Pixel unterhalb des Knies bleiben bitgleich, ebenso `outputs/stacked_rgb.fits` vor PCC. `off` schaltet den Schutz ab. Die Phase `PCC` meldet `highlight_protection` (`off`, `no_white_level`, `applied`), `white_level`, `white_level_plateau_pixels` (Pixel innerhalb 1 % des Niveaus), `white_level_channels_reaching` (bei einem einzelnen Plateau die Kanaele, die es erreichen), `highlight_pixels` und `highlight_neutral_pixels`.

**Hinweis:** Die echte Farbe eines abgeschnittenen Kerns ist nicht messbar. `ring` setzt die gemessene Farbe der nicht abgeschnittenen Umgebung fort (Interpolation aus Nachbarn, wie die Highlight-Rekonstruktion eines Raw-Konverters); `neutral` setzt Grau. Der Schutz ist ein optionaler Post-PCC-Schritt im Sinne der Methodik (feature-gated) und laesst sich ueber einen PCC-Resume nachtraeglich aendern.

### `pcc.highlight_knee`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Default** | `0.85` |
| **Bereich** | (0.5, 0.99) |

**Zweck:** Anteil des Weisspunkts, ab dem `pcc.highlight_protection = auto` greift. Das Mischgewicht steigt als Smoothstep von 0 am Knie auf 1 am Weisspunkt (vollstaendig neutral). Kleinere Werte ziehen den Uebergang weiter in den Halo des Sterns hinein, groessere lassen teilweise gesaettigte Pixel farbig.

### `pcc.highlight_color`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `ring` |
| **Erlaubte Werte** | `ring`, `neutral` |

**Zweck:** Zielfarbe von `pcc.highlight_protection` oberhalb des Knies. `ring` nimmt die Chroma (R/Y, G/Y, B/Y nach dem PCC-Apply) der nicht abgeschnittenen Pixel um den Bereich, gemittelt im kleinsten Fenster (Radius 4, 16, 64 oder 256 Pixel), in dem sie mindestens 5 % ausmachen; ein Stern behaelt so seine Farbe, ein Nebelkern die des umgebenden Nebels. Pixel ohne solche Nachbarn werden neutral. `neutral` mischt zu Grau bei gleicher Luminanz.

### `pcc.saturation_rule`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `percentile` |
| **Erlaubte Werte** | `percentile`, `white_level` |

**Zweck:** Welche Sterne der PCC-Fit als gesaettigt auslaesst. Ein Stern faellt weg, wenn das 3x3-Maximum an seiner Position in mindestens einem Kanal die Schwelle erreicht. `percentile` setzt die Schwelle auf 99,5 % des 99,9. Perzentils der positiven Pixel des Kanals. Diese Zahl folgt der Sterndichte und dem Nebelanteil, nicht der Saettigung: In den gemessenen Stacks lag sie zwischen 0,4 % (M66) und 85 % (Canon) des Weisspegels, und in sternarmen Feldern entfernt sie die meisten hellen Sterne. `white_level` setzt sie auf `pcc.saturation_white_fraction` des Weisspegels W des Sensors.

**Woher W kommt:** der Wert, bei dem die rohen Lights abschneiden, je Farbkanal, minus dem Median dessen, was die Kalibrierung abgezogen hat (Master-Dark, dazu Bias, falls benutzt), in ADU. Arbeitet PCC auf dem BGE-Ergebnis, wird auch der von BGE entfernte Hintergrund abgezogen (95. Perzentil je Kanal). Jeder Schritt muss belegt sein:

- Alle Lights muessen gleich aufgenommen sein: im Protokoll des Laufs gleiche Werte fuer `INSTRUME`, `GAIN`, `OFFSET`, Belichtung und `BITPIX`, soweit die Header sie nennen. Fehlt ein solcher Schluessel in allen Headern, faellt ein Unterschied nicht auf.
- Bis zu 5 Lights aus der ganzen Sitzung werden gelesen (mindestens 3 muessen noch da sein). Jedes muss zur SHA-256 passen, die der Lauf vermerkt hat; ein geaendertes beendet die Pruefung.
- In jedem Kanal muessen die Hoechstwerte dieser Lights auf 0,2 % uebereinstimmen, und die Pixel muessen sich dort haeufen (innerhalb 0,1 %), mit wenigen im 1 % darunter. Am Ende des Wandlerbereichs (2^n - 1 bei 10 bis 16 Bit, auch in ein breiteres Wort verschoben) genuegen 8 Pixel in allen Lights zusammen und das 4-fache der Pixel darunter. Bei jedem anderen Wert sind 100 Pixel und das 10-fache noetig.
- Ein Kanal, dessen Sterne das Ende des Wandlerbereichs nicht erreichen, uebernimmt es von einem Kanal, der es erreicht. Haeufen sich seine eigenen Pixel unterhalb davon (8 Pixel und das 4-fache der Pixel im 1 % darunter), schneidet er selbst ab. Ist das zu schwach belegt oder von Light zu Light verschieden, gilt die Regel `percentile`. Ohne einen solchen Kanal muss jeder Kanal selbst abschneiden.
- Der von der Kalibrierung abgezogene Pegel steht im Kalibrierprotokoll des Laufs. Bei aelteren Laeufen ohne diesen Eintrag wird das explizit angegebene Master-Dark gelesen, wenn es die vermerkte Datei ist: nach SHA-256, oder wo keine vermerkt ist, nach Groesse und Aenderungszeit. Ein mit neuer Zeit kopiertes oder zurueckgespieltes Dark gilt deshalb als geaendert.
- Hoechstens 1 % der Frames duerfen auf der photometrischen Skala des Stacks unterhalb der Schwelle abschneiden. Lange Belichtungen zwischen kurzen tun das.

**Nicht anwendbar:** mit Flat (der Weisspegel ist dann von Pixel zu Pixel verschieden), bei MONO- oder RGB-Eingaben, in der eigenstaendigen Vorverarbeitung und bei Laeufen, deren Lights oder Master-Dark fehlen oder geaendert sind. In allen diesen Faellen gilt die Regel `percentile`. Im PCC-Ereignis steht dann `saturation.rule = percentile` und der Grund in `saturation.fallback_reason`, dazu kommt eine Warnung ins Protokoll. `tile_compile_cli pcc-run` hat keinen Lauf, aus dem es lesen koennte: Es benutzt `white_level` nur mit `--white-level` in den Einheiten des Bildes.

**Ausgabe:** Das PCC-Ereignis (`logs/run_events.jsonl`) enthaelt `saturation` mit gewuenschter und benutzter Regel, Schwellen je Kanal, `stars_rejected` und bei `white_level` dem Weisspegel je Kanal samt Herkunft.

**Welche Regel:** `percentile` ist der Default, weil der Nutzen von `white_level` nur fuer ein sternarmes Feld belegt ist: In einer Nachrechnung an vorhandenen Stacks sank der Farbfehler bei M66 von 6,1 auf 3,6 % (R/G) und von 6,9 auf 3,7 % (B/G); sternreiche Felder aenderten sich wenig. `white_level` laesst helle Sterne zu. Hat ein frueherer Schritt deren Kerne beschaedigt, verschieben sie die Gains (gesehen an einem M31-Lauf mit einer alten Kosmetik-Korrektur). Die Regel laesst sich ueber einen PCC-Resume nachtraeglich aendern. Ohne Einschalten bleibt das Ergebnis bitgleich.

### `pcc.saturation_white_fraction`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Default** | `0.70` |
| **Bereich** | [0.30, 0.95] |

**Zweck:** Anteil des Weisspegels, ab dem `pcc.saturation_rule = white_level` einen Stern auslaesst. 0,50 und 0,70 waehlten in allen gemessenen Stacks fast dieselben Sterne; ueber 0,90 bleibt kein Abstand zum sichtbaren Beginn der Saettigung. Ohne Wirkung bei `percentile`.

### `pcc.chroma_strength`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Default** | `1.0` |

**Zweck:** Skaliert die gefitteten Kanalverstärkungen in Richtung 1: angewandte Verstärkung = `1 + chroma_strength · (gain − 1)`. Werte unter 1 lassen einen Teil des ursprünglichen Farbstichs stehen. Die Hintergrundneutralisierung (`background_neutralization_mode`) ist davon unabhängig.

### `pcc.k_max`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Default** | `3.2` |

**Zweck:** Obergrenze der PCC-Verstärkungen für R und B relativ zum Grünkanal; verhindert extreme Überkorrektur, z. B. bei wenigen oder schlecht gemessenen Sternen. Eine gedeckelte Verstärkung lässt einen Teil des Farbstichs stehen. Werte unter 1 wirken wie 1. Unabhängig davon verwirft `max_condition_number` Fits, deren Verstärkungen zu stark voneinander abweichen.

---

## 19. HyperMetric Stretch

VeraLux HyperMetric Stretch (HMS) ist eine optionale finale RGB-Stretch-Phase nach PCC. Die Phase arbeitet auf `stacked_rgb_pcc.fits` bzw. den PCC-Kanälen und schreibt standardmäßig `outputs/stacked_rgb_hms.fits`.

### `hypermetric_stretch.enabled`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Aktiviert die HMS-Phase nach PCC: Sie streckt das lineare PCC-Ergebnis und schreibt es nach `output_rgb`. Bei `false` wird die Phase übersprungen und die Ausgabe bleibt linear. Ohne erfolgreiche PCC entscheidet `require_successful_pcc`, ob HMS übersprungen wird oder das unkalibrierte RGB streckt.

**Hinweis:** Da `pcc.enabled` und `astrometry.enabled` per Default aus sind, endet ein OSC-Lauf mit reinen C++-Defaults ohne HMS (HYPERMETRIC_STRETCH `skipped`, `reason: pcc_not_successful`, `pcc_reason: disabled`); der Lauf bricht nicht ab (siehe `pcc.enabled`).

### `hypermetric_stretch.require_successful_pcc`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Entscheidet, was HMS tut, wenn PCC nicht lief oder nicht gelang (`pcc_reason`: `disabled`, `no_wcs`, `no_catalog_stars`, `fit_failed`).

- `true` (Default): HMS wird übersprungen (HYPERMETRIC_STRETCH `skipped`, `reason: pcc_not_successful` mit `pcc_reason`), die Ausgabe bleibt linear. War PCC abgeschaltet (`disabled`), bleibt der Downstream erfolgreich; ist PCC eingeschaltet und scheitert, scheitert der Lauf.
- `false`: HMS streckt das unkalibrierte RGB (`input_stage: without_pcc:<pcc_reason>` im Phasenende); ein Scheitern der PCC lässt den Lauf dann nicht scheitern.

Der getrennte Preprocessing-Pfad (`tile_compile_runner preprocess`) überspringt HMS ohne erfolgreiche PCC immer. Beim Resume historischer Runs kann HMS mit vorhandenen PCC-Artefakten (`outputs/stacked_rgb_pcc.fits`) direkt über `--from-phase HYPERMETRIC_STRETCH` gestartet werden.

### `hypermetric_stretch.mode`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Werte** | `ready_to_use`, `scientific` |
| **Default** | `ready_to_use` |

**Zweck:** `ready_to_use` entspricht dem VeraLux-GUI-Standardmodus mit automatischem Output-Scaling, Zielhintergrund und Soft-Clip; nur hier wirken `highlight_ceiling_percentile` und `local_contrast`, und `color_grip`/`shadow_convergence` werden aus `fixed_color_strategy` abgeleitet. `scientific` ist nicht linear: Es wendet denselben hyperbolischen Stretch an, lässt aber das finale Ready-to-Use-Scaling (Output-Scaling, lokaler Kontrast, Soft-Clip) weg, nutzt `color_grip` und `shadow_convergence` direkt und erlaubt `linear_expansion`.

### `hypermetric_stretch.sensor_profile`, `hypermetric_stretch.fallback_profile`

| Key | Typ | Default |
|-----|-----|---------|
| `hypermetric_stretch.sensor_profile` | string | `rec709` |
| `hypermetric_stretch.fallback_profile` | string | `rec709` |

**Zweck:** Luminanzgewichte, mit denen VeraLux aus R, G und B die Luminanz für Anker, log D und Stretch bildet. Der Default ist explizit `rec709`; konkrete VeraLux-Profilnamen können direkt gesetzt werden. `auto` bleibt aus Kompatibilitätsgründen akzeptiert (steht aber nicht im Schema-Enum) und verwendet `fallback_profile`; nur dann wird `fallback_profile` ausgewertet. Ein unbekannter Name in `sensor_profile` fällt still auf `rec709` zurück, nicht auf `fallback_profile`; ein unbekannter Name in `fallback_profile` ebenso. Die Phase meldet das gewählte Profil in `profile` und `profile_source`. Die Profile sind in `tile_compile_cpp/src/image/hypermetric_stretch.cpp` in `profiles()` definiert. Die Eingabe wird tolerant normalisiert (Groß-/Kleinschreibung, Leerzeichen und Satzzeichen sind nicht relevant), empfohlen sind aber die exakten Namen:

| YAML-Wert | R | G | B |
|-----------|---|---|---|
| `rec709` | 0.2126 | 0.7152 | 0.0722 |
| `Rec.709 (Recommended)` | 0.2126 | 0.7152 | 0.0722 |
| `Sony IMX571 (ASI2600/QHY268)` | 0.2944 | 0.5021 | 0.2035 |
| `Sony IMX455 (ASI6200/QHY600)` | 0.2987 | 0.5001 | 0.2013 |
| `Sony IMX410 (ASI2400)` | 0.3015 | 0.5050 | 0.1935 |
| `Sony IMX269 (Altair/ToupTek)` | 0.3040 | 0.5010 | 0.1950 |
| `Sony IMX294 (ASI294)` | 0.3068 | 0.5008 | 0.1925 |
| `Sony IMX533 (ASI533)` | 0.2910 | 0.5072 | 0.2018 |
| `Sony IMX676 (ASI676)` | 0.2880 | 0.5100 | 0.2020 |
| `Sony IMX585 (ASI585) - STARVIS 2` | 0.3431 | 0.4822 | 0.1747 |
| `Sony IMX662 (ASI662) - STARVIS 2` | 0.3430 | 0.4821 | 0.1749 |
| `Sony IMX678 (ASI678) - STARVIS 2` | 0.3426 | 0.4825 | 0.1750 |
| `Sony IMX415 (DWARF II)` | 0.2703 | 0.5405 | 0.1892 |
| `Sony IMX462 (ASI462)` | 0.3333 | 0.4866 | 0.1801 |
| `Sony IMX715 (ASI715)` | 0.3410 | 0.4840 | 0.1750 |
| `Sony IMX482 (ASI482)` | 0.3150 | 0.4950 | 0.1900 |
| `Sony IMX183 (ASI183)` | 0.2967 | 0.4983 | 0.2050 |
| `Sony IMX178 (ASI178)` | 0.2346 | 0.5206 | 0.2448 |
| `Sony IMX224 (ASI224)` | 0.3402 | 0.4765 | 0.1833 |
| `Canon EOS (Modern - 60D/600D/500D)` | 0.2600 | 0.5200 | 0.2200 |
| `Canon EOS (Legacy - 300D/40D/20D)` | 0.2450 | 0.5350 | 0.2200 |
| `Nikon DSLR (Modern - D5100/D7200)` | 0.2650 | 0.5100 | 0.2250 |
| `Nikon DSLR (Legacy - D3/D300/D90)` | 0.2500 | 0.5300 | 0.2200 |
| `Fujifilm X-Trans 5 HR` | 0.2800 | 0.5100 | 0.2100 |
| `Panasonic MN34230 (ASI1600)` | 0.2650 | 0.5250 | 0.2100 |
| `ZWO Seestar S50` | 0.3333 | 0.4866 | 0.1801 |
| `ZWO Seestar S30` | 0.2928 | 0.5053 | 0.2019 |
| `Narrowband HOO` | 0.5000 | 0.2500 | 0.2500 |
| `Narrowband SHO` | 0.3333 | 0.3400 | 0.3267 |

### `hypermetric_stretch.adaptive_anchor`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Nutzt den adaptiven VeraLux-Anchor aus dem Luminanzhistogramm. Bei `false` wird der statistische Anker aus dem 0,5-%-Perzentil der Kanäle verwendet.

### `hypermetric_stretch.params_from_pre_denoise`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` (seit 2026-11-23; ohne Denoise-Pass ohne Wirkung) |

**Zweck:** HMS streckt zuerst den Vor-Denoise-Zustand – das Bild, wie HMS es mit allen Denoise-Pässen aus bekäme – und wendet dessen abgeleitete Parameter auf das entrauschte Bild an: Eingangsnormierung, Schwarzpunkt-Anker, `log D`, die Kanal-Floors, die Skalierung und den Mittelton, der den Hintergrund auf `target_bg` setzt. Die Denoise-Pässe senken dann nur das Rauschen, ändern aber nicht, wie hell Himmel, Rauschen und Sterne im Endbild erscheinen.

**Vor-Denoise-Zustand:** der Stand direkt vor dem Chroma-Pass bei `post_pcc` (nach PCC und Speckle-Unterdrücker). Die Post-Stack-Pässe (`luma_denoise`, `chroma_denoise` bei `post_stack_linear`) laufen vor BGE/PCC; ihre Änderung (Delta, nachher − vorher) wird festgehalten und mit dem linearen Anteil von PCC herausgerechnet: BGE zieht je Kanal einen Hintergrund ab, PCC ist in den Modi `affine_diagonal` und `linear` linear plus Offsets, also Zustand = PCC-Ausgabe − J·Delta. In den `attenuated`-Modi geht das nicht (`pre_denoise_post_stack: pcc_apply_nonlinear`); dann gleicht die Referenz nur den Chroma-Pass bei `post_pcc` aus. Das Delta liegt für einen PCC-Resume als `outputs/post_stack_denoise_delta_R.fit` (nur `luma_denoise`: eine Ebene, gleich in R, G, B) bzw. `_{R,G,B}.fit`; jeder Lauf der Post-Stack-Pässe löscht ältere Dateien.

**Warum:** Die Ausgabeskalierung von `ready_to_use` legt jeden Kanal-Floor einen gemeinsamen Abstand unter seinen Himmel; dieser Abstand ist durch die Spanne Himmel–Minimum des breitesten Kanals begrenzt und folgt damit den Extremwerten des Kanalrauschens. Weniger Farbrauschen verkleinert ihn, der Himmel liegt vor dem MTF tiefer, und der MTF hebt ihn steiler an. Gemessen an IC434 (2026-11-22, nur Chroma, `auto`): Abstand −9 %, Mittelton 0,151 → 0,137, sichtbares Luma-Rauschen +12 %, Sterne +2 % breiter. Mit dem Schalter: Luma-Rauschen ×1,000, Stern-FWHM ±0 %.

**Ohne Wirkung**, wenn der Vor-Denoise-Zustand fehlt; `phase_end` von HYPERMETRIC_STRETCH nennt den Grund in `params_from_pre_denoise` (`used`, `disabled`, `denoise_inactive`, `denoise_not_applied`, `post_stack_denoise_not_compensated`, `reference_missing`, `reference_stretch_failed`, `reference_size_mismatch`), wie die Post-Stack-Pässe herausgerechnet wurden in `pre_denoise_post_stack` (`compensated`, `none`, `delta_missing`, `pcc_apply_nonlinear`, `delta_size_mismatch`, `from_saved_reference`) und die Quelle in `params_source` (`pre_denoise_reference` | `image`). Für einen reinen HYPERMETRIC_STRETCH-Resume liegt der Zustand als `outputs/pcc_predenoise_{R,G,B}.fit`; jeder PCC-Lauf löscht ältere Dateien. Die HMS-Vorschau der Weboberfläche verwendet diese Dateien ebenso, wenn sie vorliegen (abschaltbar mit `params_from_pre_denoise: false` in den Vorschau-Parametern; Diagnose `params_source`). `color_cast_correction` und `local_contrast` (falls an) werten weiter das entrauschte Bild aus. Ersetzt `anchor_from_reference` (wird beim Laden umbenannt), das nur den Anker übernahm und auf echten Daten nichts bewirkte.

### `hypermetric_stretch.target_bg`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Bereich** | 0.05 – 0.50 |
| **Default** | `0.15` |

**Zweck:** Zielhintergrund für Auto-LogD und Ready-to-Use Output-Scaling.

### `hypermetric_stretch.protect_b`, `hypermetric_stretch.convergence_power`

| Key | Typ | Default | Constraint |
|-----|-----|---------|------------|
| `hypermetric_stretch.protect_b` | number | `6.0` | >= 0.1 |
| `hypermetric_stretch.convergence_power` | number | `3.5` | 1.0 – 10.0 |

**Zweck:** VeraLux streckt die Luminanz mit `(asinh(D·x + b) − asinh(b)) / (asinh(D + b) − asinh(b))`, `D = 10^logD`. `protect_b` ist das `b` dieser Kurve („Protect b“): Es verschiebt den Stretch weg von den Schatten und schont Sterne und helle Bereiche; mit `log_d_mode: auto` wird log D für `protect_b` und `target_bg` gelöst. `convergence_power` steuert die Farbkonvergenz zu Weiß: Nach dem Stretch werden die Farbverhältnisse jedes Pixels mit dem Gewicht `k = L^convergence_power` (L = gestreckte Luminanz) nach Weiß gemischt; größere Werte erhalten Farben weiter in die hellen Bereiche hinein.

### `hypermetric_stretch.log_d_mode`, `hypermetric_stretch.fixed_log_d`

| Key | Typ | Default | Constraint |
|-----|-----|---------|------------|
| `hypermetric_stretch.log_d_mode` | string | `auto` | `auto`, `fixed` |
| `hypermetric_stretch.fixed_log_d` | number | `2.0` | 0 – 7 |

**Zweck:** `auto` berechnet LogD aus dem VeraLux-AutoSolver. `fixed` verwendet `fixed_log_d`.

### `hypermetric_stretch.fixed_color_strategy`

| Key | Typ | Default | Constraint |
|-----|-----|---------|------------|
| `hypermetric_stretch.fixed_color_strategy` | number | `0.0` | -1 – 1 |

**Zweck:** Steuert die VeraLux-GUI-Farbstrategie (der frühere Schalter `color_strategy` ist entfernt; die Legacy-Migration streicht ihn mit Warnung). Die Strategie wirkt nur in `mode: ready_to_use`; dort ersetzt der Wert `s = fixed_color_strategy` `color_grip` und `shadow_convergence`: `s > 0` ergibt `color_grip = 1 − 0,6·s` (mehr kanalweiser Stretch, weniger Farberhalt überall), `s < 0` ergibt `shadow_convergence = 3·|s|` bei `color_grip = 1` (kanalweiser Stretch vor allem in den Schatten). Der Default `0` entspricht dem Python-Slider-Default und erhält die Farbverhältnisse vollständig. In `scientific` ohne Wirkung.

### `hypermetric_stretch.color_grip`, `hypermetric_stretch.shadow_convergence`, `hypermetric_stretch.linear_expansion`

| Key | Typ | Default | Constraint |
|-----|-----|---------|------------|
| `hypermetric_stretch.color_grip` | number | `1.0` | 0 – 1 |
| `hypermetric_stretch.shadow_convergence` | number | `0.0` | >= 0 |
| `hypermetric_stretch.linear_expansion` | number | `0.0` | 0 – 1 |

**Zweck:** Direkte VeraLux-Parameter, alle drei nur in `mode: scientific` wirksam (in `ready_to_use` werden `color_grip` und `shadow_convergence` aus `fixed_color_strategy` abgeleitet, `linear_expansion` wird wie in der Python-Vorlage ignoriert).

- `color_grip` mischt das farberhaltende Ergebnis (Gewicht `color_grip`) mit dem kanalweisen Stretch (Gewicht `1 − color_grip`).
- `shadow_convergence` multipliziert `color_grip` je Pixel mit `L^shadow_convergence`: dunkle Pixel gehen zum kanalweisen Stretch, helle behalten ihre Farbverhältnisse; höhere Werte dehnen den Effekt bis in die Mitteltöne aus. `0` schaltet ihn ab.
- `linear_expansion` dehnt die Luminanz nach dem Stretch linear, sodass das 0,001-Perzentil auf 0 und das 99,999-Perzentil auf 1 fällt, und mischt sie mit diesem Anteil ein.

### `hypermetric_stretch.highlight_ceiling_percentile`

| Key | Typ | Default | Constraint |
|-----|-----|---------|------------|
| `hypermetric_stretch.highlight_ceiling_percentile` | number | `100.0` | 90 – 100 |
| `hypermetric_stretch.color_cast_correction.enabled` | boolean | `false` | Adaptive Average-Neutral-Korrektur eines Grünstichs nach HMS (Standard aus). |
| `hypermetric_stretch.color_cast_correction.max_amount` | number | `1.0` | Obergrenze der automatischen Stärke, (0, 1]. |
| `hypermetric_stretch.color_cast_correction.target_ratio` | number | `1.0` | Median G/((R+B)/2) auf Objektpixeln, den die Korrektur anstrebt, (0,5, 1,5]. |
| `hypermetric_stretch.color_cast_correction.min_excess` | number | `1.02` | Keine Änderung, wenn das gemessene Verhältnis auf oder unter diesem Wert liegt, [1, 2] (schützt grüne/türkise Objekte). |
| `hypermetric_stretch.color_cast_correction.brightness_bins` | integer | `8` | Helligkeitsklassen der Objektpixel, [1, 32]; die Stärke wird je Klasse gewählt und über die Pixelhelligkeit interpoliert (1 = eine globale Stärke). |
| `hypermetric_stretch.color_cast_correction.neutralize_sky` | boolean | `false` | Verschiebt zusätzlich G, sodass der Himmel neutral ist: `G += (Himmel R + Himmel B)/2 - Himmel G` (übersprungen ab 25 % Offset). |
| `hypermetric_stretch.color_cast_correction.object_sigma` | number | `3.0` | Objektpixel: geglättete Helligkeit über Himmel + k Sigma, (0, 50]; hellste 1 % ausgeschlossen. |
| `hypermetric_stretch.local_contrast.enabled` | boolean | `false` | Lokaler Kontrast („Clarity“) auf der gestreckten Luminanz: hebt mittel-/großskalige Details, die die globale Tonkurve beim Anheben des Hintergrunds auf `target_bg` staucht. |
| `hypermetric_stretch.local_contrast.radius_px` | number | `40` | Radius der Detailskala in Pixeln, (0, 256]. |
| `hypermetric_stretch.local_contrast.strength` | number | `0.6` | Stärke der Anhebung, [0, 3]. |
| `hypermetric_stretch.local_contrast.local_noise_shrink` | boolean | `false` | Schrumpft vor der Anhebung das Detail unterdeckter Bereiche weich um ihr Überschussrauschen gegenüber dem Kern: `t = detail_noise_k · sigma_d,Kern · sqrt(max(s² − 1, 0))`, mit `s` aus der Deckungskarte (`outputs/effective_support.fits`, sonst aus dem lokalen Himmelsrauschen des linearen Bildes vor dem Denoise). `sigma_d,Kern` ist das robuste Rauschen des Details auf Kern-Himmelspixeln (`u >= 0,85`, außerhalb von Nebeln, höchstens 3 Sigma über dem Himmel). Im voll gedeckten Kern (`s = 1`) bleibt das Ergebnis bitgleich; an unterdeckten Rändern wird verstärktes Rauschen nicht mitverstärkt, starkes echtes Detail bleibt. `phase_end` nennt `local_noise_shrink`, `support_source` und `detail_noise_core`. |
| `hypermetric_stretch.local_contrast.detail_noise_k` | number | `1.0` | Vielfaches des Überschussrauschens, das `local_noise_shrink` vom Detail abzieht, (0, 10]. |
| `hypermetric_stretch.local_contrast.protect_highlights` | boolean | `true` | Begrenzt den aufhellenden Anteil weich auf den Spielraum bis Weiß, `h = 1 − max(R,G,B)`: `d' = h·(1 − e^(−d/h))`. Kleine Anhebungen bleiben fast unverändert, eine große nähert sich der Sättigung, statt sie zu überschreiten; Abdunkeln wird nicht begrenzt. Ohne den Schutz brennen ein heller Nebelkern und die Sterne darin aus: An M42 (17.12.2026) lagen 0,121 % der Pixel über 0,98 statt 0,010 % ohne lokalen Kontrast, mit Schutz 0,062 % bei 98 % des Kontrastgewinns im Nebel. Standard: `true` (bis 16.12.2026 gab es den Schutz nicht). |

**Zweck:** In `ready_to_use` berechnet `adaptive_output_scaling` den finalen Kontrast-Scale als `min(contrast_scale, physical_scale)`, wobei `physical_scale` standardmäßig (`100`) so gewählt wird, dass der **tatsächlich hellste reale Pixel** nie über 1.0 geht. Bei einem Ziel mit einem einzelnen sehr hellen, kompakten Highlight (z. B. einem Nebelkern) deckelt das den Kontrast des **gesamten** Bildes weit unter das, was der Rest des Bildes sonst nutzen könnte — auf einem realen M42-Run lag `physical_scale` dadurch bei nur ~0,6 % von `contrast_scale`, obwohl `black_clip_percent`/`white_clip_percent` beide exakt `0.0` blieben. Ein niedrigerer Wert (z. B. `99.9`) ersetzt den exakten Max-Pixel durch ein Perzentil und lässt damit einen kleinen, begrenzten Anteil der hellsten Pixel bewusst clippen, im Tausch gegen deutlich mehr Kontrast in Sternen/Highlight-Bereichen. Wichtig: Das bewegt nur die obersten ~1–2 % der Helligkeitsverteilung — der Median/Hintergrund bleibt exakt bei `target_bg` gepinnt (der finale MTF-Abgleich sorgt dafür, unabhängig vom Ceiling-Wert). Um auch den dunklen/mittleren Bildbereich (Himmel, schwache Nebelschwaden) aufzuhellen, muss zusätzlich `target_bg` angehoben werden — beide Hebel sind unabhängig und additiv, keine Alternativen.

### `hypermetric_stretch.write_channels`, `hypermetric_stretch.output_rgb`

| Key | Typ | Default |
|-----|-----|---------|
| `hypermetric_stretch.write_channels` | boolean | `false` |
| `hypermetric_stretch.output_rgb` | string | `stacked_rgb_hms.fits` |

**Zweck:** Ausgabesteuerung für HMS. `output_rgb` ist der Dateiname der gestreckten RGB-Ausgabe (kein Farbraum): ein relativer Name liegt unter `outputs/` des Run-Ordners, ein absoluter Pfad wird direkt benutzt; leer ist nicht erlaubt. `write_channels: true` schreibt zusätzlich `hms_R.fit`, `hms_G.fit`, `hms_B.fit` nach `outputs/`.

---

## 20. Stacking

Der klassische Stacking-Schritt ist in der Forward-Drizzle-Pipeline ein
Pass-Through: das rekonstruierte Bild stammt aus FORWARD_DRIZZLE/MULTIBAND;
es werden keine Stack-Methoden, Sigma-Clips oder Cluster-Gewichtungen mehr
ausgeführt. Im Hauptlauf wirken aus diesem Block die statische Defektkarte
(`stacking.static_defect_map.*`) und die Per-Frame-Kosmetik
(`stacking.per_frame_cosmetic_correction`), beide in NORMALIZATION vor der
Normalisierung.

### `stacking.per_frame_cosmetic_correction`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `false` |

**Zweck:** Sigma-basierte Hotpixel-Korrektur **pro Frame vor dem Warp**: Ersetzt in jedem Frame Einzelpixel, die mehr als `per_frame_cosmetic_correction_sigma` robuste Sigma über dem Median liegen (OSC je Bayer-Position), durch ihre Umgebung.

**Sternschutz (OSC):** Die gleichfarbigen Nachbarn liegen 2 px entfernt; ein scharfer, unterabgetasteter Stern hat dort kaum noch Licht, sein Kern sähe also wie ein Hotpixel aus. Ein echtes Hotpixel steht allein, ein Stern beleuchtet auch seine direkten Nachbarn der anderen Farben. Liegen mindestens zwei dieser 8 Nachbarn (jeweils relativ zum Median ihrer Bayer-Ebene und zum lokalen Niveau des 5×5-Rings) über max(3 σ, 20 % des Überschusses des Kandidaten), bleibt das Pixel unverändert. Vor v0.6.2 fehlte dieser Schutz: Auf M31 (DWARF, 645 × 10 s) wurde bei rund der Hälfte der Sterne eines Einzelbilds das hellste Pixel ersetzt, etwa 15 % des Sternflusses gingen verloren, und die Sterne im Stack waren um gut die Hälfte breiter (Halbwertsbreite 2,8 → 4,4 px, Annotation 4,67 → 5,35 px). Isolierte Hotpixel werden weiterhin ersetzt.

**Hauptlauf:** In NORMALIZATION nach der statischen Defektkarte und vor der Normalisierung (OSC CFA-bewusst); das Ergebnis geht in den Cache der normalisierten Frames und damit in alles, was daraus liest. Der Wert gehört zur Defekt-Identität des Sampling-Plans; ein Resume mit geändertem Wert (oder geändertem Sigma bei eingeschalteter Korrektur) wird mit `PER_FRAME_COSMETIC_REQUIRES_NORMALIZATION` abgelehnt, nötig ist ein neuer Lauf ab NORMALIZATION.

**Preprocessing:** Die getrennte Preprocessing-Pipeline (`tile_compile_runner preprocess`, Abschnitt 23) wendet sie in ihrem eigenen Prewarp an. Für fixe Hot- und Cold-Pixel zusätzlich `stacking.static_defect_map` verwenden.

---

### `stacking.per_frame_cosmetic_correction_sigma`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | >0 |
| **Default** | `5.0` |

**Zweck:** Schwellwert (MAD-Sigma) für `stacking.per_frame_cosmetic_correction`; wirkt nur, wenn diese an ist (im Hauptlauf und in `tile_compile_runner preprocess`). Niedrigere Werte korrigieren mehr Pixel und können schwache Sterne treffen.

**Empfehlung:** `5.0` (OSC/Seestar/DWARF: typischerweise passend).

---

### `stacking.static_defect_map.*`

| Parameter | Typ | Default | Bereich |
|-----------|-----|---------|---------|
| `enabled` | boolean | `false` | – |
| `sigma_threshold` | number | `3.8` | > 0 |
| `min_presence_fraction` | number | `0.60` | (0, 1] |
| `isolation_ratio_min` | number | `4.0` | >= 1 |
| `isolation_ratio_slow_drift` | number | `8.0` | >= `isolation_ratio_min` |
| `min_drift_px` | number | `2.0` | > 0 |
| `min_frames` | integer | `8` | >= 3 |
| `max_probe_frames` | integer | `32` | `min_frames` bis 255 |
| `max_defect_fraction` | number | `0.005` | (0, 0.25] |
| `max_defect_density` | number | `0.25` | (0, 1] |
| `correct_cold` | boolean | `true` | – |

**Zweck:** Statische Defektkarte im CFA-Sensorraum. Vor der Normalisierung
werden bis zu `max_probe_frames` Pilotframes gelesen; je Pixel wird das
Residuum gegen die Nachbarn gleicher Bayer-Paritaet (MONO: 3x3-Ring) in
Einheiten des robusten Paritaetsrauschens gemessen und ueber die Frames der
Median gebildet. Ein Pixel wird als Defekt gefuehrt, wenn dieser Median ueber
`sigma_threshold` (gegen den Rauschboden des Medians) liegt, er in mindestens
`min_presence_fraction` der Frames auffaellt und er deutlich staerker ist als
seine Nachbarn (`isolation_ratio_min`; in Zonen mit wenig Drift
`isolation_ratio_slow_drift`). Wo die Drift zwischen den Pilotframes unter
`min_drift_px` bleibt, werden keine Hotpixel gesucht, weil Sterne dort am
selben Ort stehen. Kalte Pixel werden nur mit `correct_cold` gefuehrt und nie,
wenn ihr Umfeld nach Staub aussieht.

Gelistete Pixel werden in jedem Frame direkt nach dem Lesen durch den Median
ihrer nicht gelisteten Nachbarn gleicher Paritaet ersetzt. Die Liste ist auf
`max_defect_fraction` der Pixel begrenzt (die staerksten bleiben); ist ein
32x32-Block dichter als `max_defect_density` oder mehr als das Vierfache von
`max_defect_fraction` auffaellig, wird die Karte verworfen (Veto) und nichts
korrigiert. Ergebnis und Gruende stehen in `artifacts/static_defect_map.json`
(Liste in `static_defect_map.bin`); `defect_map_hash` geht in Sampling-Plan und
Normalisierungs-Cache ein. Ein Resume mit geaenderter Karte wird abgelehnt
(`STATIC_DEFECT_MAP_REQUIRES_NORMALIZATION`). Weniger als `min_frames`
Pilotframes, RGB-Eingang oder ein Frame ueber `runtime_limits.memory_budget`
fuehren zu einem `skipped_*`-Status ohne Korrektur.

**Empfehlung:** Bei sichtbaren fixen Einzelpixeln einschalten; sie erfasst
fixe Hot- und Cold-Pixel über die Frames hinweg, die Per-Frame-Kosmetik
(`stacking.per_frame_cosmetic_correction`) dagegen Ausreißer je Frame.

---

## 21. Annotation

Beschriftete Vorschau des Endbilds: `outputs/annotated_preview.jpg`, geschrieben am Ende von `HYPERMETRIC_STRETCH` aus dem gestreckten RGB. Sie markiert Deep-Sky-Objekte (Messier, NGC, IC, Sh2) mit ihrem Katalogdurchmesser, die hellsten Sterne mit Name und Helligkeit und die schwächsten erkannten und gegen Gaia verifizierten Sterne; neben dem Bild listet ein Panel Objekt, Instrument, Brennweite, Pixelgröße, Frames (gestackt von gescannt), Pixelmaßstab, Bildgröße, Bildfeld, Mitte (RA/Dec), Drehung, Hintergrund, Rauschen sigma, FWHM, Positionsprüfung, den schwächsten verifizierten Stern, PCC und Highlight-Schutz. Gemessen wird auf dem linearen Bild vor dem Stretch (Luminanz, Hintergrund in 64-px-Blöcken, FWHM aus zweiten Momenten der Sterne mit S/N > 30); die schwächsten Sterne nur im Bereich, den alle Frames abdecken.

Jeder gezeigte Stern ist verifiziert. Ein hellster Stern wird nur aufgeführt, wenn das Bild an der Katalogposition seinen Kern hat: das 3x3-geglättete Bild liegt dort mindestens 10 sigma über dem Hintergrund und bei mindestens der Hälfte des höchsten Werts im Umkreis von 12 px (ein gesättigter Kern ist ein verrauschtes Plateau ohne sauberes Maximum); sonst wird er übersprungen und als `bright_unconfirmed` gezählt. Ein schwacher Stern ist eine Detektion (Fluss der 9x9-Box minus das Niveau des Rings bis 13x13, S/N >= 5 gegen das an Himmelspositionen gemessene Flussrauschen, das in einem gedrizzelten Stack wegen des korrelierten Rauschens etwa doppelt so groß ist wie sigma mal Wurzel der Pixelzahl), deren Schwerpunkt innerhalb von 2 px eines Gaia-Sterns liegt und deren gemessene Helligkeit (Nullpunkt aus Sternen mit S/N >= 20 und G >= 9) innerhalb max(0.75, 3 x Streuung des Nullpunkts) zum Katalog passt: eine Rauschspitze auf einem zu schwachen Katalogstern fällt durch. Derselbe Test auf dem invertierten Bild von M42 und M45 verifizierte keinen Stern. Das Panel zeigt die Positionsprüfung (rms Katalog minus Schwerpunkt über die Sterne mit S/N >= 20) und den schwächsten verifizierten Stern; eine Sternzahl zeigt es nicht.

Braucht ein WCS (Astrometrie) und einen RGB-Lauf (Mono-Läufe überspringen die RGB-Downstream-Phasen und damit auch diesen Schritt); ohne WCS meldet der Schritt `no_wcs` und schreibt nichts. Gaia-Sterne kommen aus dem lokalen Siril-Gaia-Katalog (`pcc.siril_catalog_dir`). Dieser endet bei etwa G 15 und enthält keine Sterne heller als etwa G 5.4; die hellsten Sterne kommen deshalb auch aus Sirils Liste benannter Sterne (V-Helligkeiten), und das Panel kennzeichnet einen schwächsten Stern am Katalogende mit `(catalog limit)`. Objekt- und Sternnamen werden aus Sirils installiertem Katalog gelesen (aus OpenNGC abgeleitet; tile_compile liefert keine Kopie mit); ohne Siril zeigt die Vorschau nur die Gaia-Sterne und das Panel. Der Schritt ändert nie eine FITS-Ausgabe und lässt den Lauf nie scheitern: jedes Problem ist ein Status. Die Phase `HYPERMETRIC_STRETCH` meldet `annotation` (Status, Ausgabe, Rauschen, FWHM, Positionsprüfung, Nullpunkt, verifizierte Sterne, nicht bestätigte helle Sterne, schwächste verifizierte Helligkeit, Zahl der Objekte); `artifacts/annotation.json` listet zusätzlich die markierten Sterne und Objekte. Ein Resume ab `HYPERMETRIC_STRETCH` (oder früheren Downstream-Phasen) darf diesen Abschnitt ändern.

### `annotation.enabled`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | boolean |
| **Default** | `true` |

**Zweck:** Schreibt die beschriftete Vorschau. `false` überspringt sie (die Phase meldet `off`).

### `annotation.output`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `annotated_preview.jpg` |

**Zweck:** Dateiname des JPEG; relative Namen liegen unter `outputs/`. Muss auf `.jpg` enden.

### `annotation.max_width`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Bereich** | 800 - 8000 |
| **Default** | `2400` |
| **Einheit** | px |

**Zweck:** Breite des Bildteils im JPEG; größere Bilder werden verkleinert (das Panel kommt mit 36 % davon bei Querformat, 50 % bei Hochformat hinzu).

### `annotation.bright_stars`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Bereich** | 0 - 50 |
| **Default** | `12` |

**Zweck:** Zahl der hellsten Sterne, die mit Name und Helligkeit markiert werden.

### `annotation.faint_stars`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Bereich** | 0 - 50 |
| **Default** | `8` |

**Zweck:** Zahl der schwächsten verifizierten Sterne, die mit ihrer Gaia-G-Helligkeit markiert werden (Position innerhalb 2 px, Helligkeit passend zum Katalog).

### `annotation.object_catalog_dir`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `""` |

**Zweck:** Verzeichnis mit Sirils Katalog-CSVs (`messier.csv`, `ngc.csv`, `ic.csv`, `sh2.csv`, `stars.csv`). Leer: Sirils Installation (Linux `/usr/share/siril/catalogue`, Flatpak, macOS `Siril.app`, Windows `Program Files\Siril`).

---

## 22. Runtime Limits

Laufzeit-Beschränkungen.

### `runtime_limits.parallel_workers`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | 1 |
| **Default** | `4` |

**Zweck:** Maximale Anzahl paralleler Worker-Threads für die parallelen Schritte (u. a. Registrierung, photometrische Skala, Forward Drizzle auf der CPU).

**Hinweis:** Der Wert ist eine Obergrenze: Je Schritt nutzt der Runner höchstens so viele Worker, wie CPU-Kerne und Aufgaben vorhanden sind, und drosselt I/O-lastige Schritte abhängig von der Framegröße. `runtime_limits.memory_budget` begrenzt die Zahl der Worker nicht.

---

### `runtime_limits.memory_budget`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | integer |
| **Minimum** | 1 |
| **Einheit** | MiB |
| **Default** | `512` |

**Zweck:** Speicherbudget in MiB für speicherintensive Schritte: Startwert des Speicherplans der Forward-Drizzle-Rekonstruktion (Default für `reconstruction.drizzle.memory_budget_mb`, wenn dieser 0 ist) und Grenze der Puffer von `calibration.sensor_pattern` und `stacking.static_defect_map`. Die Zahl der Worker begrenzt es nicht. Der getrennte Preprocessing-Runner (Abschnitt 23) bemisst damit die Größe seiner Frame-Stapel.

**Autogrow:** Der konfigurierte Wert ist ein Startpunkt, keine harte Obergrenze. Wenn das geplante Arbeits-Set (z. B. zurückgehaltene Registrierungs-Proxys, Quellbilder, Streifen-Scratch) nicht hineinpasst, erhöht der Memory-Planner das effektive Budget in Schritten von 1 GiB, solange freier Hauptspeicher verfügbar ist (gedeckelt auf ~80 % des aktuell verfügbaren RAM). Jede Erhöhung wird als Warnung ins Run-Log geschrieben. Passt das Arbeits-Set auch nach Erreichen des Headroom-Caps nicht, bricht der Run weiterhin fail-closed mit `DRIZZLE_MEMORY_BUDGET` ab.

### `runtime_limits.hard_abort_hours`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | number |
| **Minimum** | >0 |
| **Default** | `6.0` |

**Zweck:** Maximale Laufzeit in Stunden bevor die Pipeline abgebrochen wird (Hard Limit). Es gibt keine `0` für „kein Limit“: Die Validierung verlangt einen Wert > 0, eine Obergrenze gibt es nicht.

**Laufzeitverhalten:** Wird im Hauptlauf und im Resume-Pfad nach größeren
Phasengrenzen geprüft. Bei Überschreitung endet der Lauf mit
`runtime_limit_exceeded`.

---

### `runtime_limits.acceleration_backend`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string (enum) |
| **Default** | `auto` |
| **Gültige Werte** | `auto`, `cpu`, `opencv_cuda`, `opencv_opencl`, `opencl`, `cuda`, `metal` |

**Zweck:** GPU-Beschleunigung. Es gibt zwei beschleunigte Phasen: PREWARP (über OpenCV) und FORWARD_DRIZZLE (über den eigenen CUDA-Kernel); alle anderen Phasen laufen immer auf der CPU.

**Optionen:**
- `auto` (Standard): Je Phase werden `cuda`, `opencv_cuda`, `opencv_opencl` und `cpu` in dieser Reihenfolge probiert; genommen wird das erste Backend, das die Phase unterstützt und die Maschine bietet.
- `opencv_cuda`: NVIDIA CUDA über OpenCV, nur für PREWARP (benötigt CUDA-fähigen OpenCV-Build und NVIDIA-GPU).
- `opencv_opencl` / `opencl` (gleiche Wahl): OpenCL über OpenCV, nur für PREWARP (benötigt OpenCL-fähigen OpenCV-Build; funktioniert mit AMD Radeon, Intel iGPU, NVIDIA-GPUs).
- `cpu`: Deaktiviert GPU-Beschleunigung vollständig.
- `cuda`: Eigener CUDA-Kernel, nur für FORWARD_DRIZZLE (benötigt einen Build mit CUDA).
- `metal`: Metal-Backend für Apple Silicon, nur für FORWARD_DRIZZLE (benötigt einen Build mit Metal). Rechnet in float32: Die Ergebnisse stimmen mit der CPU innerhalb einer Toleranz überein, nicht bitgleich wie bei `cuda`; bei Mono mit `pixfrac: 1` können einzelne Pixel stärker abweichen, weil der gewichtete Median dort durch Rundung entschieden wird. `auto` wählt `metal` nicht. Ohne Metal-Build fällt die Wahl auf die CPU zurück (`metal_backend_not_built`); ein Gerätefehler startet die Phase auf der CPU neu. Wechselt ein Resume zwischen `metal` und einem anderen Backend, werden die vorhandenen Bänder verworfen und FORWARD_DRIZZLE neu gerechnet.

**Hardware-Kompatibilität:**
- **NVIDIA-GPUs:** Sowohl `opencv_cuda` (empfohlen für beste Performance) als auch `opencv_opencl` funktionieren.
- **AMD-GPUs (Radeon RX 470/480/570/580/590, Vega, RDNA):** Verwende `opencv_opencl` oder `auto`.
- **Intel integrierte GPUs:** Verwende `opencv_opencl` oder `auto`.

**Build-Anforderungen:**
- CUDA-Backend: OpenCV mit `WITH_CUDA=ON` und Modulen `opencv2/core/cuda.hpp`, `opencv2/cudawarping.hpp`, `opencv2/cudaarithm.hpp`.
- OpenCL-Backend: OpenCV mit `WITH_OPENCL=ON` und Modul `opencv2/core/ocl.hpp`.

**Hinweis:** Ein fest gewähltes Backend, das fehlt (fehlende OpenCV-Module, Build oder Hardware) oder von der Phase nicht unterstützt wird, fällt für diese Phase auf die CPU zurück (Grund im Log).

---

## Beispiel-Konfiguration (Auszug)

Ein Auszug der wichtigsten Abschnitte. Die vollständige Konfiguration mit allen Defaults gibt `tile_compile_cli dump-default-config` aus.

```yaml
# Output
output:
  registered_dir: registered
  write_registered_frames: false

# Data
data:
  color_mode: OSC
  bayer_pattern: auto

# Linearity
linearity:
  enabled: true
  max_frames: 8
  min_overall_linearity: 0.9
  strictness: strict

# Normalization
normalization:
  enabled: true
  mode: background
  per_channel: true

# Registration
registration:
  engine: triangle_star_matching
  allow_rotation: true
  star_topk: 120
  star_min_inliers: 6
  star_inlier_tol_px: 2.5
  star_dist_bin_px: 2.5
  debayer_first: true

# Dithering
dithering:
  enabled: true
  min_shift_px: 0.7

# Chroma Denoise
chroma_denoise:
  enabled: true
  color_space: ycbcr_linear
  apply_stage: post_stack_linear
  protect_luma: true
  luma_guard_strength: 0.75
  star_protection:
    enabled: true
    threshold_sigma: 2.2
    dilate_px: 2
  structure_protection:
    enabled: true
    gradient_percentile: 85
  chroma_wavelet:
    enabled: true
    levels: 3
    threshold_scale: 1.25
    soft_k: 1.0
  chroma_bilateral:
    enabled: true
    sigma_spatial: 1.2
    sigma_range: 2.0
  blend:
    mode: chroma_only
    amount: 0.85

# Global Metrics
global_metrics:
  adaptive_weights: false
  weight_exponent_scale: 1.0
  weights:
    background: 0.4
    noise: 0.3
    gradient: 0.3
  clamp: [-3.0, 3.0]

# Reconstruction (CFA Forward Drizzle + Multiband)
reconstruction:
  delete_source_cache_after_run: false
  common_overlap_required_fraction: 1.0
  diagnostics:
    level: summary
  drizzle:
    internal_scale: 2
    output_scale: 1
    kernel: square
    pixfrac: 0.8
    robust_passes: 2
    min_clip_contributors: 5
    chunk_rows: 0
    chunk_halo_rows: -1
    memory_budget_mb: 0
  clipping:
    clip_sigma_low: 3.0
    clip_sigma_high: 3.0
  coverage_gate:
    min_frames: 2
    min_supported_fraction: 0.995
    min_channel_n_eff_floor: 3.0
    min_channel_n_eff_fraction: 0.15
    min_analysis_pixels: 1024
    max_internal_hole_area_px: 0
  multiband:
    enabled: true
    levels: 3
    alpha_cap: 1.0
    fine_quality_exponent: 4.0
    medium_quality_exponent: 2.0
    min_quality_separation: 0.05
    full_quality_separation: 0.20
    min_effective_samples: 8.0
    full_effective_samples: 24.0
  quality:
    pyramid:
      scales: 4
      base_window_px: 4
      sharpness_weight: 0.6
      snr_weight: 0.4
      score_scale: 1.8
      artifact_sigma: 3.0
      max_artifact_fraction: 0.25

# Astrometry
astrometry:
  enabled: true
  astap_bin: ""
  astap_data_dir: ""
  search_radius: 180

# PCC
pcc:
  enabled: false
  source: auto
  mag_limit: 14.0
  mag_bright_limit: 6.0
  aperture_radius_px: 8.0
  annulus_inner_px: 12.0
  annulus_outer_px: 18.0
  min_stars: 10
  sigma_clip: 2.5
  siril_catalog_dir: ""

# HyperMetric Stretch
hypermetric_stretch:
  enabled: false                 # Default true; ohne erfolgreiche PCC entscheidet require_successful_pcc
  require_successful_pcc: true
  mode: ready_to_use
  sensor_profile: rec709
  fallback_profile: rec709
  adaptive_anchor: true
  target_bg: 0.15
  protect_b: 6.0
  convergence_power: 3.5
  log_d_mode: auto
  fixed_log_d: 2.0
  fixed_color_strategy: 0.0
  color_grip: 1.0
  shadow_convergence: 0.0
  linear_expansion: 0.0
  write_channels: false
  output_rgb: stacked_rgb_hms.fits

# Stacking (Per-Frame-Kosmetik wirkt in NORMALIZATION und in `preprocess`; STACKING ist Pass-Through)
stacking:
  per_frame_cosmetic_correction: false
  per_frame_cosmetic_correction_sigma: 5.0

# Runtime Limits
runtime_limits:
  parallel_workers: 8
  memory_budget: 4096
  hard_abort_hours: 6.0
  acceleration_backend: auto
```

---

## Hinweise

### Abweichungen `tile_compile.yaml` vs. C++ Defaults

Die Datei `tile_compile.yaml` im Repository enthält eine **Beispiel-/Szenario-Konfiguration** und weicht bewusst von den reinen C++ Defaults ab.

| Key | `tile_compile.yaml` | C++ Default | Bemerkung |
|-----|---------------------|-------------|-----------|
| `global_metrics.adaptive_weights` | `true` | `false` | Adaptive Gewichtung aktiv |
| `global_metrics.weight_exponent_scale` | `1.2` | `1.0` | Stärkere Trennschärfe |
| `global_metrics.weights.*` (background/fwhm/gradient/noise/roundness/star_count) | `0.25/0.25/0.2/0.2/0.1/0` | `0.4/0/0.3/0.3/0/0` | Fünf-Metrik-Mix inkl. FWHM/Roundness |
| `registration.star_topk` | `80` | `150` | Weniger Sterne im Matching |
| `reconstruction.diagnostics.level` | `full` | `summary` | Volle Diagnostik |
| `reconstruction.drizzle.robust_passes` | `4` | `2` | Zwei zusätzliche Passes |
| `reconstruction.drizzle.full_frame_estimator` | `true` | `false` | Alle Frames bestimmen den Wert |
| `reconstruction.clipping.clip_sigma_low` / `clip_sigma_high` | `5` / `5` | `3.0` / `3.0` | Weite, symmetrische Grenzen für den Vollframe-Schätzer |
| `reconstruction.quality.pyramid.score_scale` | `0.6` | `1.8` | Flachere Score-Sigmoid |
| `runtime_limits.parallel_workers` | `8` | `4` | Mehr Worker |
| `runtime_limits.memory_budget` | `16384` | `512` | Größeres Speicherbudget |

Die Tabelle ist eine Auswahl: Die Datei weicht in vielen weiteren Werten von den C++-Defaults ab, u. a. bei der Dark-Auswahl (`dark_auto_select: false`, Toleranzen 10 % / 5 °C), `dithering`, `registration.transform_model: affine`, `chroma_denoise`, `bge` (`method: auto`, Autotune), `pcc` (an, `source: siril`), `astrometry.enabled: true` und `hypermetric_stretch` (Sensorprofil, festes log D). Sie setzt auch `stacking.per_frame_cosmetic_correction: true` (Hotpixel-Korrektur je Frame in NORMALIZATION, §20).

### Schema-Validierung

Die Schema-Dateien (`tile_compile.schema.json`, `tile_compile.schema.yaml`) definieren die erlaubten Typen und Wertebereiche. Die C++ Implementierung in `Config::validate()` prüft zusätzlich:

- **Gewichts-Normierung:** Summe aller `global_metrics.weights.*` = 1.0
- **Clamp-Ordnung:** clamp[0] < clamp[1]
- **Normalisierung Pflicht:** `normalization.enabled` muss `true` sein

### Quellen

- **C++ Defaults:** `tile_compile_cpp/include/tile_compile/config/configuration.hpp`
- **Config Parsing:** `tile_compile_cpp/src/io/config.cpp`
- **JSON-Schema:** `tile_compile_cpp/tile_compile.schema.json`
- **YAML-Schema:** `tile_compile_cpp/tile_compile.schema.yaml`
- **Beispiel-Config:** `tile_compile_cpp/tile_compile.yaml`

---

## 23. Raw Stack / Preprocessing {#raw-stack-preprocessing}

Raw Stack ist ein separater Preprocessing-Prozess und gehoert nicht zum normalen `tile_compile.yaml`-Hauptstrang. Die Konfiguration wird ueber die Preprocessing-API und den Raw-Stack-Parametereditor verwendet:

- `GET /api/tools/preprocessing/defaults`
- `GET /api/tools/preprocessing/parameters`
- `PATCH /api/tools/preprocessing/parameters`
- `POST /api/tools/preprocessing/check`
- `POST /api/tools/preprocessing/run`

Der Prozess teilt Code und Algorithmen mit Tile-Compile, erscheint aber nicht im normalen Run Studio oder normalen Parameter Studio.

### `preprocessing.mode`

| Eigenschaft | Wert |
|-------------|------|
| **Typ** | string |
| **Default** | `linear_prestack` |
| **Werte** | `linear_prestack` |

**Zweck:** Aktiviert den klassischen linearen Pre-Stack-Pfad ohne Tile-Grid, Tile-Rekonstruktion, Synthetic Frames oder State Clustering.

### Input und CFA/Mono

| Parameter | Typ | Default | Zweck |
|-----------|-----|---------|-------|
| `lights_dir` | string | `""` | Light-/Raw-Eingabeordner; in der GUI 1:1 ueber `Input & Scan`-Controls. |
| `lights_pattern` | string | `*` | Dateinamen der Lights als Glob-Muster, mehrere mit `;` getrennt, z. B. `light_*.fits;*.fit`; Gross- und Kleinschreibung zaehlt. `*` nimmt alle FITS-Dateien; andere Dateien zaehlen nie. Passt keine, bricht der Lauf in INPUT_SCAN ab. |
| `bias_dir`, `darks_dir`, `flats_dir`, `darkflats_dir` | string | `""` | Kalibrierordner. Wirken nur mit eingeschaltetem `calibration.use_<typ>`, `darkflats_dir` mit `use_flat`. |
| `input_mode` | string | `auto` | `auto`, `cfa_osc`, `mono`. |
| `raw_formats` | string | `tile_compile` | Nutzt denselben Raw-/FITS-Importumfang wie Tile-Compile. |
| `bayer_pattern` | string | `auto` | Bayer-Pattern aus Header oder explizit `RGGB`, `GBRG`, `GRBG`, `BGGR`. |
| `cfa_mode` | string | `tile_compile` | CFA-/OSC-Behandlung ueber Tile-Compile-Logik. |
| `mono_mode` | string | `auto` | Mono ohne kuenstliche RGB-/Bayer-Annahmen. |
| `registration_reference` | string | `best_quality` | Referenzframe-Auswahl. |

### `calibration.*`

| Parameter | Typ | Default |
|-----------|-----|---------|
| `calibration.use_bias` | boolean | `false` |
| `calibration.use_dark` | boolean | `false` |
| `calibration.use_flat` | boolean | `false` |
| `calibration.bias_use_master`, `dark_use_master`, `flat_use_master`, `darkflat_use_master` | boolean | `false` |
| `calibration.dark_auto_select` | boolean | `true` |
| `calibration.dark_scale` | boolean | `false` |
| `calibration.dark_match_use_temp` | boolean | `false` |
| `calibration.dark_match_exposure_tolerance_percent` | number | `8.0` |
| `calibration.dark_match_temp_tolerance_c` | number | `3.0` |
| `calibration.bias_master`, `dark_master`, `flat_master`, `darkflat_master` | string | `""` |
| `calibration.pattern` | string | `*.fit;*.fits;*.fts;*.fit.fz;*.fits.fz;*.fts.fz` |

Diese Defaults stammen aus dem Preprocessing-Vertrag (`web_backend_cpp/src/services/preprocessing_service.cpp`, `tile_compile_cpp/include/tile_compile/preprocessing/contract.hpp`) und weichen bei den Dark-Toleranzen bewusst vom Hauptlauf ab: Raw Stack nutzt `8.0` % / `3.0` °C, `tile_compile.yaml` bzw. `configuration.hpp` `5.0` % / `2.0` °C (§5). `calibration.sensor_pattern.*` gehört nicht zum Preprocessing-Vertrag; nur `tile_compile_runner reconstruct` wendet es an (§5).

### Quality und Stacking

| Parameter | Typ | Default | Werte |
|-----------|-----|---------|-------|
| `quality_filter.mode` | string | `auto` | `auto`, `strict`, `relaxed`, `off` |
| `quality_filter.min_stars` | integer | `30` | >= 0 |
| `quality_filter.max_fwhm_sigma` | number | `2.0` | > 0 |
| `quality_filter.max_eccentricity` | number | `0.65` | 0 - 1 |
| `quality_filter.min_correlation` | number | `0.75` | 0 - 1 |
| `quality_filter.manual_overrides` | object | `{}` | Optionale Frame-Overrides nach Index oder Dateiname, z. B. `"0": {"include": false}`. |
| `rejection.method` | string | `sigma` | `sigma`, `median`, `winsor` |
| `rejection.low`, `rejection.high` | number | `3.0` | > 0 |
| `stacking.normalization` | string | `addscale` | `addscale`, `background`, `median`, `none` |
| `stacking.weighting` | string | `quality` | `quality`, `uniform` |
| `stacking.per_frame_cosmetic_correction` | boolean | `false` | Hotpixel-Korrektur je Frame vor PREWARP; wirkt hier und im Hauptlauf (in NORMALIZATION, §20) |
| `stacking.per_frame_cosmetic_correction_sigma` | number | `5.0` | > 0 |

### Postprocess und HMS

| Parameter | Typ | Default |
|-----------|-----|---------|
| `postprocess.astrometry` | boolean | `true` |
| `postprocess.bge` | boolean | `true` |
| `postprocess.pcc` | boolean | `true` |
| `postprocess.hypermetric_stretch` | boolean | `true` |

HMS ist per Default aktiv. Die Detailparameter entsprechen dem normalen Tile-Compile-HMS-Vertrag und sind im Raw-Stack-Screen nur im Parametereditor editierbar:

| Parameter | Typ | Default |
|-----------|-----|---------|
| `hypermetric_stretch.require_successful_pcc` | boolean | `true` |
| `hypermetric_stretch.mode` | string | `ready_to_use` |
| `hypermetric_stretch.sensor_profile` | string | `rec709` |
| `hypermetric_stretch.fallback_profile` | string | `rec709` |
| `hypermetric_stretch.adaptive_anchor` | boolean | `true` |
| `hypermetric_stretch.params_from_pre_denoise` | boolean | `true` |
| `hypermetric_stretch.target_bg` | number | `0.15` |
| `hypermetric_stretch.protect_b` | number | `6.0` |
| `hypermetric_stretch.convergence_power` | number | `3.5` |
| `hypermetric_stretch.log_d_mode` | string | `auto` |
| `hypermetric_stretch.fixed_log_d` | number | `2.0` |
| `hypermetric_stretch.fixed_color_strategy` | number | `0.0` |
| `hypermetric_stretch.color_grip` | number | `1.0` |
| `hypermetric_stretch.shadow_convergence` | number | `0.0` |
| `hypermetric_stretch.linear_expansion` | number | `0.0` |
| `hypermetric_stretch.highlight_ceiling_percentile` | number | `100.0` |
| `hypermetric_stretch.local_contrast.enabled` | boolean | `false` |
| `hypermetric_stretch.local_contrast.radius_px` | number | `40` |
| `hypermetric_stretch.local_contrast.strength` | number | `0.6` |
| `hypermetric_stretch.local_contrast.local_noise_shrink` | boolean | `false` |
| `hypermetric_stretch.local_contrast.detail_noise_k` | number | `1.0` |
| `hypermetric_stretch.local_contrast.protect_highlights` | boolean | `true` |
| `hypermetric_stretch.write_channels` | boolean | `false` |
| `hypermetric_stretch.output_rgb` | string | `stacked_rgb_hms.fits` |

Ein Raw-Stack hat keine Deckungskarte: `local_noise_shrink` nimmt hier die Rauschskala aus dem lokalen Himmelsrauschen des linearen HMS-Eingangs (`support_source: local_sky_noise` in `hms_diagnostics.json`).

### Report

| Parameter | Typ | Default |
|-----------|-----|---------|
| `report.detailed` | boolean | `true` |
| `report.formats` | list | `[json, markdown, html]` |

Raw Stack schreibt Reportdaten unter `artifacts/preprocess/`:

- `preprocessing_report.json`
- `preprocessing_report.md`
- `preprocessing_report.html`
- `frame_quality.csv`
- `rejected_frames.txt`
- `events.jsonl`
- `artifacts_manifest.json`

## Anhang A — Funktionsdetails für alle Optionen

Dieser Anhang beschreibt pro Schlüssel explizit das **Laufzeitverhalten** (Wirkung in der Pipeline, Interaktionen, Nebenwirkungen).

### A.1 Pipeline / Output / Data

- `output.registered_dir`: Ziel-Unterordner (unter `runs/<run_id>/`) für registrierte Frame-Ausgaben.
- `output.write_registered_frames`: schreibt pro Frame registrierte FITS (`frame_NNNN.fits`, Default aus); erhöht IO- und Speicherbedarf stark.
- `data.image_width`, `data.image_height`: Ersatzwerte, nur wenn der FITS-Header keine Größe liefert.
- `data.color_mode`: Ersatz-Aufnahmemodus ohne Farbhinweis im Header; die Laufzeit-Erkennung hat Vorrang (Warnung bei Abweichung); `RGB` lehnt SCAN_INPUT ab.
- `data.bayer_pattern`: CFA-Layout für OSC-Verarbeitung, nur wenn der Header keines nennt; unbekannte Werte wirken wie `auto`.

### A.2 Linearity / Calibration

- `linearity.enabled`: aktiviert Linearitätsdiagnostik in Scan/Frühvalidierung.
- `linearity.max_frames`: Stichprobengröße der Linearitätsprüfung (Speed vs. Sicherheit).
- `linearity.min_overall_linearity`: Mindestanteil linearer Frames der Stichprobe; darunter Warnung (kein Abbruch) und `below_min_overall_linearity` im Linearitäts-Artefakt.
- `linearity.strictness`: Schwellenpreset für robuste Verteilungs- und Clippingdiagnostik.
- `calibration.use_bias`, `use_dark`, `use_flat`: schaltet jeweilige Master-Kalibrierstufe ein.
- `calibration.bias_use_master`, `dark_use_master`, `flat_use_master`: Reihenfolge der Quellen (Master zuerst, sonst Verzeichnis zuerst; die jeweils andere ist Ersatz).
- `calibration.dark_auto_select`: automatische Dark-Auswahl nach Gain, Belichtungszeit (optional Temperatur); ohne Treffer alle Darks.
- `calibration.dark_scale`: skaliert das Master-Dark auf die Stärke, die seine Hotpixel in den Lights haben (für ein Dark von einem anderen Tag oder anderer Temperatur); nur Rekonstruktion.
- `calibration.dark_match_exposure_tolerance_percent`: erlaubte Belichtungsabweichung beim Dark-Matching.
- `calibration.dark_match_use_temp`: aktiviert temperaturbasiertes Dark-Matching.
- `calibration.dark_match_temp_tolerance_c`: erlaubte Temperaturabweichung bei aktivem Temp-Matching.
- `calibration.bias_dir`, `darks_dir`, `flats_dir`: Quellordner für Kalibrierframe-Findung.
- `calibration.bias_master`, `dark_master`, `flat_master`: explizite Pfade zu Master-Kalibrierframes.
- `calibration.pattern`: Glob-Muster für Kalibrierdatei-Lookup.
- `calibration.sensor_pattern.*`: misst das auf dem Sensor feste Muster aus den Lights (je Zeitabschnitt) und entfernt es vor der Registrierung gegen Walking Noise; abgesichert durch einen Bewegungs- und einen Gewinntest.

### A.3 Normalization / Registration / Dithering

- `normalization.enabled`: methodikgetrieben verpflichtend (normalerweise aktiv lassen).
- `normalization.mode`: Schätzung des abgezogenen Niveaus (maskierter Hintergrund-Median vs. Median aller Pixel).
- `normalization.per_channel`: kanalweise (OSC) Normalisierung zur Balance-Erhaltung.
- `registration.engine`: erste Stufe der Kaskade; danach AKAZE, Robust Phase+ECC, Identität.
- `registration.enable_star_pair_fallback`: aktiviert/deaktiviert die zusätzliche (nicht-normative) Sternpaar-Stufe nach dem Dreiecks-Abgleich.
- `registration.allow_rotation`: erlaubt Rotationsanteile in globalen Warps (Pflicht für Alt/Az).
- `registration.star_topk`: Anzahl starker Sterne für sternbasierte Engines.
- `registration.star_min_inliers`: minimale akzeptierte Inlier-Korrespondenzen.
- `registration.star_inlier_tol_px`: geometrische Inlier-Toleranz.
- `registration.star_dist_bin_px`: Distanzhistogramm-Quantisierung der Sternpaar-Stufe.
- `registration.reject_outliers`: robustes Verwerfen unplausibler Warps nach Matching.
- `registration.reject_cc_min_abs`: absolute NCC-Untergrenze in Outlier-Logik.
- `registration.reject_shift_px_min`: absolute Shift-Untergrenze für Shift-Outlier.
- `registration.model_prediction_max_residual_px`: Grenze für den Median-Sternfehler modell-vorhergesagter Warps; darüber oder unmessbar fällt der Frame weg.
- `registration.reject_shift_median_multiplier`: relativer Shift-Schwellwert zur Median-Shift.
- `registration.reject_scale_min`, `reject_scale_max`: erlaubtes Similarity-Scale-Band.
- `registration.debayer_first`: OSC — erlaubt die lokale Feinregistrierung; kein Demosaicing-Schritt mehr.
- `dithering.enabled`: aktiviert Dither-Diagnostik im Registration-Artefakt.
- `dithering.min_shift_px`: Mindest-Shift gegenüber dem Referenz-Frame, um als Dither zu zählen.

### A.4 Chroma Denoise


- `chroma_denoise.enabled`: aktiviert chroma-fokussierte Denoise (OSC-Pfad). Standard: `false` (opt-in).
- `chroma_denoise.mode`: Aktivierungsmodus (`off` | `manual` | `auto`). Standard: `manual` (gesteuert über `enabled`; `off` schaltet unabhängig von `enabled` ab). `auto` ignoriert `enabled` und skaliert `blend.amount` mit dem **Chroma-Rauschüberschuss**: dem gemessenen Verhältnis `chroma_sigma / luma_sigma` (Hochpass-Sigma auf den gültigen Pixeln) geteilt durch das Verhältnis, das unabhängiges Rauschen mit den gemessenen Kanal-Sigmas in diesem `color_space` ergäbe. Überschuss `1` = Rauschen der Kanäle unabhängig, `< 1` = von den Kanälen geteiltes Rauschen (wenig Farbrauschen), `> 1` = zusätzliches Farbrauschen (z. B. gegenläufiges R/B-Rauschen aus dem Debayering). Der Überschuss hängt weder von `color_space` noch von den Kanal-Verstärkungen (PCC) noch von der Rauschstärke ab; da der Stretch die Farbe relativ zur Luminanz überträgt, bestimmt dieses Verhältnis die Sichtbarkeit des Farbrauschens. Das Sigma ist ein Pixel-Hochpass: großflächiges Farb-Mottling (15–40 px) sieht die Messung nicht. Im JSON stehen `measured_chroma_to_luma_ratio`, `expected_chroma_to_luma_ratio`, `chroma_noise_excess`, `auto_mode_scale` und bei einem Skip `skip_reason`.
- `chroma_denoise.auto_min_excess`: Chroma-Rauschüberschuss, bei oder unter dem `auto` den Pass überspringt (`skip_reason: chroma_noise_below_threshold`, Bild unverändert). Dimensionslos, `>= 0`. Standard: `0.5` — vorläufig, noch nicht an einer Reihe von Läufen geeicht.
- `chroma_denoise.auto_full_excess`: Chroma-Rauschüberschuss, ab dem `auto` den vollen `blend.amount` anwendet; dazwischen linear (`> auto_min_excess`). Standard: `1.0` (unabhängiges Kanalrauschen bekommt die volle Stärke) — vorläufig, noch nicht geeicht.
- `chroma_denoise.adaptation_reference_excess`: Chroma-Rauschüberschuss, bei dem Wavelet-Schwelle, Bilateral-Bereich und Blend so bleiben wie konfiguriert. `adaptation = clamp(Überschuss / adaptation_reference_excess, 0,8, 1,4)`: Wavelet-Schwelle ×adaptation, Bilateral-Bereich ×√adaptation, Blend ×adaptation (höchstens 1). Gilt in `manual` und `auto`. `> 0`. Standard: `1.0` (unabhängiges Kanalrauschen = konfigurierte Stärke). Ersetzt `adaptation_reference_ratio` (wird beim Laden umbenannt), das das rohe Verhältnis auswertete: unabhängiges Kanalrauschen ergibt dort in `ycbcr_linear` etwa 1,9, sodass fast jeder Lauf mit 1,4 lief. **Ergebniswirkung:** Läufe mit gewöhnlichem Rauschen (Überschuss um 1) laufen jetzt mit 1,0 statt 1,4 — bei den Standardwerten Blend 0,85 statt 1,0 und Wavelet-Schwelle 2,5 statt 3,5. Im JSON: `adaptation`.
- `chroma_denoise.preserve_luminance`: Luminanz, die der Pass unverändert lässt (`color_space` | `hms_profile`). `color_space` erhält das Y von `color_space` (0,25/0,5/0,25 in `ycbcr_linear`, je 1/3 in `opponent_linear`), das bisherige Verhalten. HMS streckt aber die Luminanz von `hypermetric_stretch.sensor_profile` (IMX415: 0,2703/0,5405/0,1892), sodass ein Teil des Farbrauschens, das der Pass verschiebt, in der gestreckten Luminanz landet. `hms_profile` stellt diese Luminanz nach dem Pass mit einem gemeinsamen Offset je Pixel wieder her (`(L_w(vorher) − L_w(nachher)) / Σw`); keine Kanaldifferenz ändert sich, die Farbe bleibt genau so entrauscht. Gewichte aus derselben Tabelle wie HMS (`auto` → `fallback_profile`). Im JSON: `luminance_preserved`, `luminance_weights`. Standard: `hms_profile` (seit 2026-11-23; `color_space` war das Verhalten davor).
- `chroma_denoise.excess_from_pre_denoise`: misst den Chroma-Rauschüberschuss (`mode: auto`, `adaptation`) am Bild, wie es ohne die vorigen Denoise-Pässe wäre. `luma_denoise` senkt nur das Luma-Rauschen; am entrauschten Bild gemessen erscheint der Überschuss deshalb als zusätzliches Farbrauschen (M42: 0,97 → 2,40). Bei `apply_stage: post_stack_linear` misst der Pass an seiner Eingabe vor `luma_denoise`, bei `post_pcc` am aus dem Post-Stack-Delta zurückgerechneten Vor-Denoise-Zustand (siehe `hypermetric_stretch.params_from_pre_denoise`). Fehlt dieser Zustand, wird das Bild gemessen. Im JSON: `excess_source` (`image` | `pre_denoise`). Standard: `true` (seit 2026-11-23).
- `chroma_denoise.color_space`: Chroma/Luma-Transform (`ycbcr_linear` oder `opponent_linear`).
- `chroma_denoise.apply_stage`: wählt genau eine unterstützte Stelle: nach dem finalen linearen Stack oder nach PCC (`post_pcc` läuft nicht, wenn PCC aus ist oder kein WCS vorliegt).
- `chroma_denoise.protect_luma`: aktiviert die luminanzbasierten Schutzmasken; die lineare Luminanz bleibt immer unverändert.
- `chroma_denoise.luma_guard_strength`: Stärke der Luma-Schutzmaske.
- `chroma_denoise.star_protection.enabled`: Sternmasken-Schutz für Kerne/Halos.
- `chroma_denoise.star_protection.threshold_sigma`: Schwelle für Sternmaskenbildung.
- `chroma_denoise.star_protection.dilate_px`: Ausdehnungsradius der Sternmaske.
- `chroma_denoise.structure_protection.enabled`: kanten-/strukturabhängiger Chroma-Schutz.
- `chroma_denoise.structure_protection.gradient_percentile`: Gradient-Cutoff für Strukturmaske.
- `chroma_denoise.chroma_wavelet.enabled`: Wavelet-basierte Chroma-Dämpfung.
- `chroma_denoise.chroma_wavelet.levels`: Anzahl Wavelet-Zerlegungsebenen.
- `chroma_denoise.chroma_wavelet.threshold_scale`: Wavelet-Schwellen-Multiplikator.
- `chroma_denoise.chroma_wavelet.soft_k`: Exponent der Shrinkage-Form; 1 entspricht klassischem Soft-Thresholding.
- `chroma_denoise.chroma_bilateral.enabled`: bilaterale Glättung auf Chroma-Komponenten.
- `chroma_denoise.chroma_bilateral.sigma_spatial`: räumliche bilaterale Stärke.
- `chroma_denoise.chroma_bilateral.sigma_range`: Farbdistanz-Selektivität bilateral.
- `chroma_denoise.chroma_guided.enabled`: Luminanz-geführter Joint Guided Filter (32-Bit-Float, `O(N)`) für Chroma-Kanäle mit `Y` als Kanten-Führungsbild. Läuft nach Wavelet- und Bilateral-Pass, stoppt Farbbluten an Stern- und Nebelkanten; die Luminanz bleibt unverändert (`Y_out == Y_in`), die Farbsäume der Sterne können sich ändern. Standard: `false` (aus, damit bestehende `chroma_denoise`-Konfigurationen dasselbe Ergebnis liefern).
- `chroma_denoise.chroma_guided.radius`: Fensterradius in Pixeln für den Guided Filter (Fenstergröße `2*radius+1`, Bereich `[1, 64]`). Standard: `4`.
- `chroma_denoise.chroma_guided.eps_sigma_scale`: Regularisierungsfaktor relativ zur gemessenen Luma-Rauschsigma (`eps = (eps_sigma_scale * sigma_y)^2`, Bereich `(0, 50]`, skaleninvariant). Standard: `2.0`.
- `chroma_denoise.blend.mode`: aktuell chroma-only Blending-Modus.
- `chroma_denoise.blend.amount`: Mischanteil Original vs. denoised Chroma.
- `chroma_denoise.extended_source_protection.enabled`: Schutz für Extended Sources (Galaxien-Discs, große Nebel) vor Chroma-Denoising. Aktivieren, wenn das Feld eine Galaxie oder einen großen Nebel enthält, damit der Denoiser die echte Farbe der Quelle nicht als Rauschen behandelt.
- `chroma_denoise.extended_source_protection.luma_sigma`: Detektionsschwelle über dem Himmelshintergrund in σ-Einheiten (0–5). Niedrigere Werte schützen mehr; höhere nur den hellsten Kern.
- `chroma_denoise.extended_source_protection.dilate_px`: Dilations-Radius (Pixel) nach der Erkennung, um PSF-Halos abzudecken.
- `chroma_denoise.large_scale_bias.enabled`: entfernt großflächige Chroma-Fehlfarben (Himmels-Farbgradienten, die breiter sind als die gröbste Wavelet-Ebene), bevor Wavelet/Bilateral laufen.
- `chroma_denoise.large_scale_bias.block_size`: Blockgröße in Pixeln für die Block-Median-Schätzung der Bias-Oberfläche (>= 4).
- `chroma_denoise.large_scale_bias.blur_sigma`: Glättungs-σ in Pixeln, mit dem das Block-Raster zu einer kontinuierlichen Oberfläche interpoliert wird (>= 0).
- `chroma_denoise.large_scale_bias.strength`: Anteil der geschätzten Abweichung, der subtrahiert wird ([0,1]; der globale Hintergrund-Median bleibt erhalten, nur räumliche Variation wird geebnet). Die Schätzung nutzt ausschließlich ungeschützte Pixel, und die Korrektur wird innerhalb der Schutzmaske ausgeblendet — dort ist die Oberfläche nur interpoliert und kann durch ungeschützte Halo-Ränder kontaminiert sein. Erfordert daher für große Extended Sources eine ausreichend dilatierte `extended_source_protection`-Maske.

### A.4b Luma Denoise

Eigenständige Luminanz-Rauschunterdrückung auf dem linearen RGB-Stack nach der
Rekonstruktion (nach MULTIBAND), vor `chroma_denoise` (`post_stack_linear`), BGE
und PCC (Standard: deaktiviert). Adressiert Rauschen, das bereits im
rekonstruierten Luminanzsignal steckt — anders als `chroma_denoise`, das nur die
Farbkomponenten glättet.

- `luma_denoise.enabled`: aktiviert die Luma-Wavelet-Denoise-Stufe. Standard: `false` (opt-in).
- `luma_denoise.luma_guard_strength`: Stärke des Luma-Schutzes gegen Detailverlust ([0,1]).
- `luma_denoise.blend_amount`: Mischanteil Original vs. denoised Luma ([0,1]).
- `luma_denoise.star_protection.enabled`: Sternmasken-Schutz, damit Sternkerne/-halos scharf bleiben.
- `luma_denoise.star_protection.threshold_sigma`: Schwelle für Sternmaskenbildung.
- `luma_denoise.star_protection.dilate_px`: Ausdehnungsradius der Sternmaske.
- `luma_denoise.star_protection.local_background_px`: Sternschnitt gegen einen lokalen Hintergrund statt gegen den bildweiten Himmelsmedian (Pixel, `0` = bildweit). Der Hintergrund ist ein morphologisches Opening mit einem Quadrat der Seite 2r+1 (leicht vorgeglättet, danach mit r/2 geglättet); geschnitten wird `threshold_sigma` darüber, gemessen am lokalen Rauschen (64-px-Blöcke wie bei `wavelet.local_noise`). Als Stern gilt damit nur, was schmaler als etwa 2r ist: Ein heller Nebel- oder Galaxienkern, der den bildweiten Schnitt allein durch seine Helligkeit überschreitet, wird nicht mehr pauschal geschützt und bleibt nicht als unentrauschte Insel stehen; verrauschte Stackränder werden nicht zu Sternen. r sollte größer sein als der Radius des größten Sternkerns; ein gesättigter Kern, der breiter als das Opening ist, hinterlässt einen Ring, der gefüllt wird. Der äußere Halo heller Sterne wird dann wie glattes Licht entrauscht. Gemessen am Wahrheitstest (`tests/test_denoise_ground_truth.cpp`, Nebelkern mit 10σ): Fehler auf Struktur 0,55σ statt 0,83σ bei r = 12 (0,52σ ganz ohne Sternschutz), Sterne unverändert (Fehler 0,93σ, Fluss, FWHM, Peak); geschützter Anteil 5 % statt 10 %. An echten Stacks fallen die Kerne von M31 und M42 und die verrauschten Ränder aus der Sternmaske, dafür kommen mehr schwache Sterne hinein (geschützter Anteil M42 0,20 → 0,14, M31 0,24 → 0,23, ic434a 0,08 → 0,12). Empfohlen für helle Nebel und Galaxien: `12`. Standard: `0` (bestehende Konfigurationen liefern dasselbe Ergebnis).
- `luma_denoise.structure_protection.enabled`: kanten-/strukturabhängiger Schutz feiner Details (z. B. schwache Nebelstrukturen).
- `luma_denoise.structure_protection.gradient_percentile`: Gradient-Cutoff für die Strukturmaske.
- `luma_denoise.wavelet.enabled`: Wavelet-Soft-Threshold-Denoise.
- `luma_denoise.wavelet.levels`: Anzahl Wavelet-Zerlegungsebenen.
- `luma_denoise.wavelet.threshold_scale`: Wavelet-Schwellen-Multiplikator.
- `luma_denoise.wavelet.soft_k`: Exponent der Shrinkage-Form; 1 entspricht klassischem Soft-Thresholding.
- `luma_denoise.wavelet.boost`: verstärkt (statt nur zu entrauschen) Detailkoeffizienten jeder Wavelet-Ebene, die deutlich über dem Rauschboden liegen. Die Verstärkung `boost · max(0, 1 − 2τ/|d|)` (τ = `threshold_scale` · Rauschsigma der Ebene, mit lokaler Rauschskala) kommt zur Entrauschungsverstärkung hinzu: 0 bei `|d| = 2τ` und darunter, gegen `boost` für sehr große Koeffizienten; Koeffizienten nahe τ werden nie verstärkt. Sinnvoll eher auf groben Ebenen; auf feinen Ebenen bei schwachem Pixel-SNR niedrig oder aus lassen (schwache Nebelstruktur bei etwa 1,5 Rauschsigma pro Pixel lässt sich fein nicht verstärken, ohne das Rauschen um denselben Faktor zu heben). `>= 0`. Standard: `0` (reines Entrauschen). Seit 2026-12-19 im Schema und in der Parameterliste der Weboberfläche.
- `luma_denoise.wavelet.local_noise`: Schwelle je Bildregion nach dem dortigen Rauschen statt einer bildweiten Sigma je Wavelet-Ebene (`true`/`false`). Das lokale Rauschen wird je 64-px-Block aus der feinsten Detailebene der Himmelspixel (gültig und höchstens 3 robuste Sigma über dem Median) robust (MAD) geschätzt; ein heller Nebelkern zählt nicht mit, weil seine Struktur und sein Photonenrauschen als Rauschen gelesen würden (an einem echten M42-Stack wurden so die Trapez-Sterne geglättet), überwiegend helle Blöcke erhalten den Median. Die Schätzung wird auf die bildweite Sigma bezogen, auf `[0.25, 4]` begrenzt und zwischen den Blöcken bilinear interpoliert; Blöcke mit weniger als einem Viertel gültiger Pixel erhalten den Median der gemessenen Blöcke. Dieselbe Skala normiert den Gradienten von `structure_protection`, der sonst die verrauschtere Region pauschal schützt. Gedacht für Stacks mit ungleicher Abdeckung (Ränder, Mosaiknähte, starkes Dithering/Rotation). Gemessen am Wahrheitstest (`tests/test_denoise_ground_truth.cpp`, eine Bildhälfte mit doppeltem Rauschen): Restfehler auf Himmel in der verrauschten Hälfte 0,39 statt 0,62 des lokalen Sigma; ein gleichmäßig abgedecktes Bild erreicht 0,36 und bleibt praktisch unverändert. Der Preis: Die ruhigere Hälfte wird nicht mehr mit der von der verrauschten Hälfte angehobenen bildweiten Schwelle geglättet; ihr Restfehler auf Himmel steigt von 0,29 auf 0,36 ihres Sigma, den Wert eines gleichmäßigen Bildes. An echten Stacks mit ungleicher Abdeckung (Mosaik ic434a, gedrehtes M42) sinkt das Hochpass-Rauschen des Himmels im verrauschtesten Zehntel der Blöcke auf 0,22 statt 0,44 bzw. 0,39 der Eingabe, das ruhigste Drittel behält 0,22 statt 0,19; ein gleichmäßig abgedeckter M31-Stack ändert sich kaum. `bilateral` nutzt weiter die bildweite Sigma, `star_protection` ebenso, außer mit `local_background_px` > 0 (dann misst der Sternschnitt sein eigenes lokales Rauschen). Lässt sich nichts messen, gilt die bildweite Schwelle. Standard: `false` (bestehende Konfigurationen liefern dasselbe Ergebnis). Am fertigen IC434-Bild (ic434a, Clip 5/5, luma + chroma an) kostete die Option dagegen: Himmelsrauschen 0,0015 → 0,0017, Nebel-SNR 11,6 → 9,9, weil die ruhigeren Regionen, die den größten Teil des Himmels ausmachen, schwächer geglättet werden; deshalb ist sie seit 14.12.2026 wieder aus (am 13.12. war sie kurz Standard).
- `luma_denoise.wavelet.noise_source`: Herkunft der pixelweisen Rauschskala der Schwellen: `global` (keine), `image` (lokales Himmelsrauschen wie `local_noise`; `local_noise: true` wählt es unabhängig von diesem Wert) oder `effective_support` (aus der Deckungskarte des Stacks). `effective_support` liest `outputs/effective_support.fits`, die effektive Frame-Zahl `n_eff` je Ausgabepixel (Minimum über die Kanäle, beim MULTIBAND-Schritt geschrieben; ältere Runs leiten sie beim Resume aus dem v2-Store ab), bezieht sie auf das P90 von `n_eff` im gemeinsamen Überlapp (`u`, maskiert mit 8 px geglättet) und setzt `s = clamp(sqrt(0,85/u), 1, 4)`. Im voll gedeckten Kern (`u >= 0,85`) ist `s` genau 1; alle bildweiten Schwellen (`sigma_n`, Bilateral-`sigma_noise`, Struktur-Schwelle `p`, Sternschnitt) werden wie bei `global` bestimmt und erst danach am Rand mit `s` angewandt. Der Schärfe-Guard ist geteilt: Der Kern-Guard läuft unverändert auf dem `global`-Ergebnis, ein Rand-Guard prüft bis zu 60 Sterne in den unterdeckten Bereichen (Schnitt `10 sigma * s`) gegen die Eingabe und nimmt nur den Rand-Zuschlag zurück (`s_step = 1 + (s-1)·0,5^k`), zuletzt bis zum `global`-Ergebnis. Außerhalb von `guard_band_px` (in `artifacts/luma_denoise.json`) um `s > 1` ist das Ergebnis bitgleich zu `global`. Ohne Deckungskarte bleibt das Ergebnis das von `global` (`noise_source_used: global_fallback`). Am synthetischen Test (Rand mit dreifachem Rauschen) sinkt der Himmelsfehler am Rand von 0,0055 auf 0,0033; an den dünnsten Rändern (Deckung unter 0,2) der Stacks vom 16.12.2026 fiel das Himmelsrauschen auf 0,34–0,57 statt 0,69–0,90 der Eingabe (IC434) und auf 0,59–0,81 statt 0,78–0,93 (M42). Standard: `effective_support` (seit 17.12.2026, vorher `global`).
- `luma_denoise.extended_source_protection.enabled`: Schutz für diffuse Nebel/große Galaxien vor Luma-Denoise, analog zu `chroma_denoise.extended_source_protection`. Default: `false`. Nötig, weil weder `star_protection` (nur Punktquellen) noch `structure_protection` (nur steile lokale Gradienten) breitflächige, kontrastarme aber reale Nebelstruktur erkennt.
- `luma_denoise.extended_source_protection.luma_sigma`: Erkennungsschwelle über dem Himmelshintergrund in σ. Recommended: 2.5.
- `luma_denoise.extended_source_protection.dilate_px`: Dilatationsradius nach Erkennung. Recommended: 30.
- `luma_denoise.bilateral.enabled`: Bilateraler Filter nach der Wavelet-Stufe, analog zu `chroma_denoise.chroma_bilateral`. Default: `false`. Die Wavelet-Rekonstruktion addiert ihre gröbste Approximationsebene immer unverändert zurück — dieser Rest trägt reales Hintergrundrauschen, das keine Wavelet-Stärke entfernt; Bilateral adressiert das direkt.
- `luma_denoise.bilateral.sigma_spatial`: Räumliches Sigma. Recommended: 1.5; für Hintergrundrauschen nahe DWARF-Onboard-Niveau eher 6–10.
- `luma_denoise.bilateral.sigma_range`: Multiplikator der gemessenen Hintergrund-Luma-Sigma. Recommended: 2.0.
- `luma_denoise.sharpness_guard.enabled`: Schärfe-Gate auf identischen Sternpositionen. Sucht helle Sterne (`>= 10 sigma`, höchstens 120, Patch 15×15 px) einmal auf dem Eingangs-`Y` und misst mediane FWHM und Sternpeak an denselben Positionen vor und nach dem Blend. Steigt die FWHM um mehr als `max_fwhm_increase_pct` oder fällt der Peak um mehr als `max(3 %, 3 × max_fwhm_increase_pct)`, wird `blend_amount` halbiert (bis `max_backoff_steps`); scheitert es danach weiter, wird der Pass verworfen (Bild unverändert). Prüft nur helle Sterne, keine schwachen flächigen Details. `guard_reason` im JSON: `disabled`, `passed`, `insufficient_stars`, `fwhm_regression`, `star_peak_erosion`. Standard: `false` (aus, damit bestehende `luma_denoise`-Konfigurationen dasselbe Ergebnis liefern).
- `luma_denoise.sharpness_guard.max_fwhm_increase_pct`: Maximal erlaubte Zunahme der medianen FWHM in Prozent (`[0, 100]`). Standard: `1.0`.
- `luma_denoise.sharpness_guard.min_matched_stars`: Mindestanzahl vorher und nachher messbarer Sterne (`>= 1`). Darunter verwirft das Gate den Pass (`guard_reason: insufficient_stars`, Bild unverändert), weil sich ein Schärfeverlust nicht ausschließen lässt; für sternarme Felder das Gate ausschalten. Standard: `15`.
- `luma_denoise.sharpness_guard.max_backoff_steps`: Anzahl der Blend-Halbierungsschritte vor Fail-Closed-Verwerfung (`[0, 10]`). Standard: `2`.

Die Rekonstruktion ist additiv (`R_neu = R + (Y_mix − Y)` usw., mit dem
gemischten Luma `Y_mix = Y + blend_amount · (Y_denoised − Y)`, durch die
Schutzmasken weiter gesenkt), nicht ratio-basiert — Letzteres verstärkt Rauschen in schwachen/teilgeschützten
Bereichen und erzeugt dunkle Pixel/Chroma-Fransen an Sternrändern.

### A.5 Global Metrics / Reconstruction

- `global_metrics.weights.background`, `noise`, `gradient`, `fwhm`, `roundness`, `star_count`: gewichtete Terme der globalen Frame-Qualität.
- `global_metrics.clamp`: harte Grenzen vor exponentiellem Weight-Mapping.
- `global_metrics.adaptive_weights`: Auto-Anpassung der Gewichte von Hintergrund, Rauschen und Gradient aus ihrer Korrelation mit dem Konsens der anderen beiden (Default aus).
- `global_metrics.weight_exponent_scale`: Trennschärfe in `exp(k*Q)`.
- `reconstruction.common_overlap_required_fraction`: Abdeckungs-Schwelle für `COMMON_OVERLAP`.
- `reconstruction.delete_source_cache_after_run`: Cache-Lebenszyklus nach dem Lauf.
- `reconstruction.diagnostics.level`: Diagnoseumfang (`summary`/`full`).
- `reconstruction.drizzle.internal_scale`, `output_scale`: internes vs. Ausgabe-Drizzle-Raster.
- `reconstruction.drizzle.kernel`, `pixfrac`: Kernel und Tropfen-Schrumpfung der Forward-Drizzle-Beiträge.
- `reconstruction.drizzle.robust_passes`: robuste Reprojektions-Durchläufe.
- `reconstruction.drizzle.min_clip_contributors`: Mindestbeitraege für Sample-Clipping.
- `reconstruction.drizzle.full_frame_estimator`: alle Frames statt nur des Reservoirs bestimmen den Wert (Pilot-Clip-Grenzen eingefroren, Standard aus).
- `reconstruction.drizzle.chunk_rows`, `chunk_halo_rows`, `memory_budget_mb`: Streaming-/Speicherprofil des Reprojekters.
- `reconstruction.clipping.clip_sigma_low`, `clip_sigma_high`: MAD-Rejection-Schwellen.
- `reconstruction.clipping.shared_frame_rejection`, `shared_frame_rejection_consensus`: kanalübergreifender Konsens gegen anti-korreliertes CFA-Chroma-Rauschen (CPU und CUDA); siehe §14-Tabelle oben.
- `reconstruction.clipping.bimodal_veto`, `bimodal_veto_gap_sigma`: verwirft eine kohärente Minderheitspopulation (z. B. eine von Registrierungsdrift betroffene Frame-Untermenge), die die gewöhnliche weite Clip-Grenze allein zulässt; siehe §14-Tabelle oben.
- `reconstruction.coverage_gate.*`: Fail-closed Deckungs-/Qualitäts-Gates vor FORWARD_DRIZZLE; ein gescheitertes Gate bricht den Run ab (`FORWARD_STAGE_COVERAGE_GATE_FAILED`).
- `reconstruction.multiband.*`: Bandfusion-Steuerung (Ebenen, Alpha-Cap, Qualitäts-/N_eff-Schwellen); `multiband.enabled: false` bricht FORWARD_DRIZZLE ab.
- `reconstruction.quality.pyramid.*`: Lokale Qualitaetskarten (siehe §14).

### A.6 Debayer / Astrometry / PCC / HMS / Stacking / Runtime

- Es gibt keinen eigenen `debayer`-Block und keinen Demosaicing-Schritt vor dem Prewarp; OSC wird als CFA rekonstruiert (siehe §15).
- `astrometry.enabled`: aktiviert die Plate-Solving-Phase ASTROMETRY nach dem Stacken (nicht die Registrierungsrettung).
- `astrometry.astap_bin`: Pfad zur ASTAP-Binary.
- `astrometry.astap_data_dir`: Pfad zu ASTAP-Katalogdaten.
- `astrometry.search_radius`: Blind-Solve vs. eingeschränkter Suchradius.
- `pcc.enabled`: aktiviert photometrische Farbkalibrierung (braucht WCS; ohne sie entscheidet `hypermetric_stretch.require_successful_pcc` über HMS).
- `pcc.source`: Katalog-/Provider-Auswahl (`auto`: lokaler Siril-Gaia, VizieR Gaia DR3, VizieR APASS DR9).
- `pcc.mag_limit`, `mag_bright_limit`: Magnitudengrenzen für Sternselektion.
- `pcc.aperture_radius_px`, `annulus_inner_px`, `annulus_outer_px`: Photometrie-Aperturgeometrie.
- `pcc.min_stars`: Mindestanzahl gültiger Sterne für stabilen PCC-Fit.
- `pcc.sigma_clip`: Outlier-Rejection im PCC-Fit.
- `pcc.background_model`: lokales Hintergrundmodell fuer Sternphotometrie.
- `pcc.max_condition_number`, `pcc.max_residual_rms`: Stabilitaetsgrenzen fuer Matrix/Fit.
- `pcc.radii_mode`, `pcc.aperture_fwhm_mult`, `pcc.annulus_inner_fwhm_mult`, `pcc.annulus_outer_fwhm_mult`, `pcc.min_aperture_px`: adaptive Radiussteuerung.
- `pcc.siril_catalog_dir`: optionaler lokaler Siril-Katalogpfad.
- `pcc.background_neutralization_mode`, `pcc.chroma_strength`, `pcc.k_max`, `pcc.highlight_protection`, `pcc.highlight_knee`, `pcc.highlight_color`, `pcc.saturation_rule`, `pcc.saturation_white_fraction`: optionale PCC-Apply-/Hintergrundneutralisierungs-Kontrollen.
- `hypermetric_stretch.enabled`: aktiviert VeraLux HyperMetric Stretch nach PCC (Default an; ohne erfolgreiche PCC entscheidet `require_successful_pcc`).
- `hypermetric_stretch.require_successful_pcc`: `true` überspringt HMS ohne erfolgreiche PCC (eine eingeschaltete, gescheiterte PCC lässt den Lauf scheitern), `false` streckt das unkalibrierte RGB, und ein PCC-Fehler ist nicht fatal.
- `hypermetric_stretch.mode`: `ready_to_use` mit finalem Scaling/Soft-Clip oder `scientific` (gleicher hyperbolischer Stretch, ohne Ready-to-Use-Polish).
- `hypermetric_stretch.sensor_profile`, `fallback_profile`: Luminanzgewichte für VeraLux (`fallback_profile` nur bei `sensor_profile: auto`).
- `hypermetric_stretch.adaptive_anchor`: adaptiver Histogramm-Anchor statt statistischem 0,5-%-Perzentil-Anker.
- `hypermetric_stretch.target_bg`: Zielhintergrund fuer Auto-LogD und Ready-to-Use-Scaling.
- `hypermetric_stretch.protect_b`, `convergence_power`: VeraLux-Stretch- und Farbkonvergenzparameter.
- `hypermetric_stretch.log_d_mode`, `fixed_log_d`: automatische oder fixe Stretch-Stärke.
- `hypermetric_stretch.fixed_color_strategy`, `color_grip`, `shadow_convergence`: Farbstrategie und Hybrid-Grip-Parameter (`fixed_color_strategy` nur in `ready_to_use`, `color_grip`/`shadow_convergence` nur in `scientific`).
- `hypermetric_stretch.linear_expansion`: nur in `mode: scientific` wirksame lineare Expansion.
- `hypermetric_stretch.highlight_ceiling_percentile`: Perzentil-Ceiling (statt des tatsächlichen Max-Pixels) für den Highlight-Schutz in `ready_to_use`; niedriger als 100 tauscht begrenztes Clipping gegen mehr Kontrast, ohne den an `target_bg` gepinnten Hintergrund zu bewegen.
- `hypermetric_stretch.write_channels`, `output_rgb`: HMS-Ausgabeoptionen.
- `annotation.enabled`, `annotation.output`, `annotation.max_width`, `annotation.bright_stars`, `annotation.faint_stars`, `annotation.object_catalog_dir`: beschriftete JPEG-Vorschau nach HMS (Objekte, hellste und schwächste verifizierte Sterne, Panel mit Bilddaten); braucht ein WCS, lässt den Lauf nie scheitern (Abschnitt 21).
- `stacking.per_frame_cosmetic_correction`, `per_frame_cosmetic_correction_sigma`: sigma-basierte Hotpixel-Korrektur je Frame, im Hauptlauf in NORMALIZATION vor der Normalisierung und in `tile_compile_runner preprocess`.
- `stacking.static_defect_map.*`: statische Defektkarte im CFA-Sensorraum (Hauptlauf).
- `runtime_limits.parallel_workers`: Obergrenze für Worker-Threads.
- `runtime_limits.memory_budget`: Startwert des Speicherbudgets der Rekonstruktion (wächst bei Bedarf in 1-GiB-Schritten); begrenzt nicht die Zahl der Worker.
- `runtime_limits.hard_abort_hours`: absolute Runtime-Sicherheitsgrenze (> 0).
- `runtime_limits.acceleration_backend`: GPU-Backend; `opencv_*`/`opencl` nur PREWARP, `cuda` nur FORWARD_DRIZZLE.

## Forward-Drizzle v2: Streaming und Speicherbudget

FORWARD_DRIZZLE verwendet ausschließlich den transaktionalen v2-Bandpfad; es
gibt keinen Methoden- oder Umgebungsvariablen-Schalter zum alten Produzenten.
Source-, Qualitäts- und gestartete Samplebereiche werden bandbegrenzt gelesen,
der CPU-/CUDA-Workspace wird über alle Bänder wiederverwendet und MULTIBAND
verlangt den publizierten v2-Store fail-closed. CUDA-Gerätefehler starten die
gesamte unveröffentlichte Phase auf `cpu_v2` neu.

| Parameter | Einheit, Bereich und Default | Verhalten |
|---|---|---|
| `reconstruction.drizzle.memory_budget_mb` | MiB, Ganzzahl >=0, Default 0 | 0 übernimmt `runtime_limits.memory_budget`; direkte Bibliotheksaufrufe verwenden 512 MiB. Berücksichtigt zurückgehaltene Ergebnisse/Masken, Quellbild samt temporärer Ladekopie, Arbeitsstreifen und Reserve. Verfügbarer Host-/cgroup-Speicher kann das Budget zusätzlich begrenzen. Ist das Budget zu klein, wächst es automatisch in 1-GiB-Schritten (mit Warnung im Log) bis zum Headroom-Cap; siehe `runtime_limits.memory_budget`. |
| `reconstruction.drizzle.chunk_rows` | interne Zielzeilen, Ganzzahl >=0, Default 0 | Auto wählt höchstens 256 Zeilen innerhalb des Budgets. Ein expliziter zu großer Wert wird abgelehnt; passt nicht einmal eine Zeile, erfolgt ein kontrollierter Fehler vor der großen Allokation. |
| `reconstruction.drizzle.chunk_halo_rows` | Zeilen, Ganzzahl `-1` oder `>= 1`, Default -1 | Kompatibilitätsfeld; `0` wird abgelehnt. Die exakte Quellfootprint-Aufzählung erfasst auch über Streifengrenzen ragende Droplets; im CPU-Uniform-/Coverage-Pfad werden keine Ausgabe-Halozeilen benötigt. |
| `reconstruction.common_overlap_required_fraction` | Anteil, (0,1], Default 1 | Anteil akzeptierter dichter Frame-Footprints für die unabhängige Analysefläche. Keine Schnittmenge aller dünnen R/G/B-Droplets. |

Coverage und Uniform benutzen denselben Polygonkernel. `n_eff=(sum B)^2/sum(B^2)`
verwendet geometrische Framegewichte; fehlender Support zählt in der Analysefläche
als null. Eine leere Analysefläche ist ein Gatefehler, kein impliziter Pass.
Coverage hält produktiv nur zwei Vollbild-Bytemasken; Framepuffer sind streifenweise.
Exakte Perzentile verwenden temporäre Floatspools mit begrenztem Lesepuffer,
maximal etwa `4 * aktive_Kanäle * interne_Pixelzahl` Byte Diskdaten. Vorab werden
zusätzlich 64 MiB freier Temporärspeicher verlangt. Die Lochsuche benötigt nur
zwei Scanlines. FITS-Maskenexport benötigt eine Floatzeile statt eines Floatbildes.

CPU-Referenz: ein Worker, feste Framefolge. Streaming kann Quellframes pro Streifen
neu laden; affine Quellzeilen werden geometrisch eingeschränkt, lokale Warps
konservativ erneut geprüft. Mehr I/O ist der bewusste Tausch gegen begrenzten RAM.
`sampling_geometry.json` gibt `estimated_peak_bytes`, `resolved_chunk_rows` und `workers_used`
aus. Dies ist eine Allokationsschätzung, kein gemessener Gesamtprozess-RSS; bereits
vorhandene Registrierungsdaten und konkurrierende Prozesse bleiben gesondert zu
berücksichtigen. Es gibt keinen automatischen Methoden- oder Skalenfallback.
Ein Beispiel steht in `tile_compile_cpp/examples/forward_drizzle_streaming.example.yaml`.

Der gemeinsame M3-Uniform/Raw-Bibliothekspfad rechnet zusätzlich im Worst Case einen Clipping-Kandidaten je Frame, Pixel und Kanal sowie zwei Ausgabestreifen an. Die materialisierende Komfortfunktion rechnet beide Vollausgaben zusätzlich an. Eine nachträgliche Kandidatenprüfung ist kein Ersatz für diese Vorabplanung. Der aktuelle Diagnose-Profilstore materialisiert noch Uniform, exportiert seine Ebenen aber ohne zusätzliche Vollbildkopien.

Der geprüfte Quellqualitäts-Bibliothekspfad besitzt ein explizites MiB-Budget und prüft konservativ 128 Byte je Quellpixel zuzüglich Quell-/Ladepuffern, Metadaten und Metrik-Scratch vorab. Große native Bilder können früh abgelehnt werden. Das gemeinsame Drizzle-Budget berücksichtigt zusätzlich den übergebenen dichten Quellgewichtsvektor. Store-Commit-Schema 2 bindet Cache- und Qualitätsplanhash; ältere Diagnosestores werden nicht stillschweigend als geprüfte Vorgänger übernommen. Diese Bibliotheks-APIs schalten kein Pipeline-Resume frei.

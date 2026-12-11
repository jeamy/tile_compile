# Pipeline- und Optimierungsanalyse `tile_compile_cpp` (End-to-End)

**Datum:** 2026-12-08  
**Scope:** `tile_compile_cpp/` (`apps/`, `include/tile_compile/`, `src/`)  
**Aktiver Pipeline-Vertrag:** `cfa_forward_drizzle_multiband` (`pipeline_contract_version = 1`, `execution_scope = "forward_drizzle_m1_m3"`)  
**Revision (2026-12-08):** Alle Funde wurden statisch gegen den Code geprüft; die vorgeschlagenen Änderungen selbst sind noch nicht gemessen. Korrigiert sind: Nutzenschätzungen, die Page-Cache-Zugriffe als Disk-I/O zählten; die Einstufung von A3.2 und B4-GPU als verlustfrei (beides nicht bit-identisch); der In-RAM-Quantilweg von A8 (in einem Durchlauf nicht exakt); B1 (CUDA-Pfad ist bereits gepuffert); A1 (die Freigabe ist eine gemessene Absicht). Neu: die Bewertung je Fund (Abschnitt 3/4), Nebenbefunde (Abschnitt 7) und ein neu geordneter Fahrplan (Abschnitt 6). Stufe 0 enthält archivierte Phasen- und Providerzeiten zweier Läufe vom 23.11.2026 als Ausgangswerte; Vorher-/Nachher-Messungen der Änderungen stehen aus.

---

## 1. Architekturkontext und Rahmenbedingungen

Die C++20-Rekonstruktionspipeline in `tile_compile_cpp` implementiert genau eine Produktionsmethode: **CFA Forward Drizzle v2 + À-Trous Multiband-Fusion** (`tile_compile_runner reconstruct` sowie `tile_compile_runner resume-reconstruction`, definiert in [pipeline_contract.hpp](../tile_compile_cpp/include/tile_compile/core/pipeline_contract.hpp#L24-L45) und [runner_main.cpp](../tile_compile_cpp/apps/runner_main.cpp#L17-L113)). Ältere Methodenblöcke (`aqmh`, `classic`, Top-Level-`method:`) werden durch die Konfigurationsmigration ([legacy_config_migration.hpp](../tile_compile_cpp/include/tile_compile/config/legacy_config_migration.hpp)) entfernt bzw. fail-closed abgewiesen.

Jede Optimierung an dieser Pipeline unterliegt vier harten Architektur-Invarianten:

1. **Numerischer Bit-Paritätsvertrag zwischen CPU und CUDA:** Alle Übersetzungseinheiten auf dem Forward-Drizzle-Geometrie- und Clipping-Pfad werden auf CPU mit `-ffp-contract=off` und auf CUDA mit `--fmad=false` übersetzt ([CMakeLists.txt](../tile_compile_cpp/CMakeLists.txt#L498-L545)). FMA-Kontraktionen dürfen auf diesem Pfad nicht aktiviert werden, da diskrete Clipping-, Veto- und Maskenentscheidungen zwischen Host-Referenz und Device bit-identisch übereinstimmen müssen.
2. **Fail-Closed Resume-Verträge:** `resume-reconstruction` unterstützt Einstiege ab `GLOBAL_QUALITY`, `FORWARD_DRIZZLE`, `ASTROMETRY`, `BGE`, `PCC` und `HYPERMETRIC_STRETCH` ([runner_forward_drizzle.cpp](../tile_compile_cpp/apps/runner_forward_drizzle.cpp#L180-L297), [Zeilen 1434–1571](../tile_compile_cpp/apps/runner_forward_drizzle.cpp#L1434-L1571)). Eine Phase darf nur dann als fortsetzbar gelten, wenn alle Vorgänger-Artefakte und Caches vollständig vorhanden und über ihre Checkpoint-Hashes bzw. Dateigrößen validiert sind.
3. **Bounded-Memory-Vertrag:** Keine Phase ab `SAMPLING_GEOMETRY` darf unbeschränkt mit $N \cdot W \cdot H$ im Hauptspeicher skalieren. Vollbilder liegen in disk-basierten Stores (`cache/normalized_frames`, `cache/source_quality_maps`, `artifacts/forward_drizzle_v2`), während Rekonstruktion und Fusion streifen- bzw. bandweise gegen `memory_budget_mb` geplant werden.
4. **Matched-Star-Validierung:** Vergleichende PSF-, Schweif- und Elongationsmetriken zwischen `drizzle_uniform`, `drizzle_raw` und `drizzle_multiband` müssen auf identischen, einmalig auf der Uniform-Kontrolle detektierten Sternpositionen ausgewertet werden ([multiband_validation.cpp](../tile_compile_cpp/src/reconstruction/multiband_validation.cpp#L138-L175)).

---

## 2. End-to-End-Ablauf: Alle Schritte bis zum finalen Output

### 2.1 Gesamtübersicht (Daten- und Artefaktfluss)

```mermaid
flowchart TD
    A["Input FITS Frames (MONO / OSC Raw)"] --> B["Preflight & Provenance<br/>(SHA-256, Header-Metadaten, Pfad-Check)"]
    B --> C["Phase 0: SCAN_INPUT<br/>(Dimensionen, Bayer/Mode, Linearität, opt. Kalibrierung)"]
    C -->|"opt. outputs/calibrated/cal_*.fit"| D["Phase 1 & 2: CHANNEL_SPLIT + NORMALIZATION<br/>(Hintergrund/Skala pro Frame & Kanal)"]
    D -->|"cache/normalized_frames/*.raw"| E["Interne GLOBAL_METRICS<br/>(Frame-Rauschen, Gradient, Stern-FWHM -> global_weights)"]
    E --> F["Phase 3: REGISTRATION<br/>(auto_engine, Multi-Anker-Kaskade, Affine & Local Star Refinement)"]
    F -->|"registration_sampling.json"| G["Phase 4: NORMALIZED_CACHE<br/>(Unmap + Trusted Manifest v2)"]
    G --> H["Phase 5 & 6: SAMPLING_GEOMETRY + COMMON_OVERLAP<br/>(opt. DrizzleGeometryCache, Coverage-Gate, Masken, Checkpoint)"]
    H --> I["Phase 7 & 8: SOURCE_QUALITY_MAPS + GLOBAL_QUALITY<br/>(Edge-Aware Proxy, Multiskalen-Q-Maps SQM1, g_eff Plan)"]
    I -->|"cache/source_quality_maps/*/*.bin"| J["Phase 9: FORWARD_DRIZZLE v2<br/>(Banded Polygon-Scatter, Reservoir/Full-Frame Clip, 4 Profile)"]
    J -->|"artifacts/forward_drizzle_v2/band-*.{bin,profiles.bin}"| K["Phase 10: MULTIBAND<br/>(Fallback-Veto, Adaptives Alpha, À-Trous-Fusion, 3-Wege-Validierung)"]
    K -->|"outputs/reconstructed_{R,G,B|L}.fit"| L["Phase 11: STACKING<br/>(Photometrische Rückskalierung -> stacked_rgb.fits + Masken)"]
    L --> M["Phase 12a: ASTROMETRY<br/>(ASTAP CLI / Lokaler Gaia-DR3-Solver -> stacked_rgb.wcs)"]
    M --> N["Phase 12b: Post-Stack Denoise + BGE<br/>(opt. Luma/Chroma-Denoise, AutoBGE / Classic BGE)"]
    N --> O["Phase 12c: PCC + Post-PCC Denoise<br/>(Gaia-Farbkalibrierung, Speckle-Suppressor, opt. Chroma-Denoise)"]
    O --> P["Phase 12d: HYPERMETRIC_STRETCH & QA<br/>(HMS, Color-Cast, Large-Scale-Contrast, post_run_star_shape)"]
```

---

### 2.2 Detailanalyse der einzelnen Schritte

Im Folgenden bezeichnet $N$ die Anzahl der Eingabe-Frames, $P_s = W_s \cdot H_s$ die Sensorpixelzahl eines Quellframes, $P_c = W_c \cdot H_c$ die native Ziel-Canvas-Pixelzahl nach Feldrotations-/Dither-Ausdehnung und $s \in \{1, 2\}$ den internen Drizzle-Skalierungsfaktor (`internal_scale`, bei `output_scale = 1`).

#### Schritt 0: CLI-Dispatch, Config-Migration, Preflight & Provenance
- **Code:** [runner_main.cpp](../tile_compile_cpp/apps/runner_main.cpp#L43-L192), [runner_pipeline.cpp](../tile_compile_cpp/apps/runner_pipeline.cpp#L891-L1122)
- **Ablauf:**
  1. Einlesen und Migrieren der Konfiguration (`Config::from_yaml_text_migrated` + `cfg.validate()`), optionales Schreiben von `artifacts/config_migration.json`.
  2. Dateisuche (`discover_frames`), FITS-Filterung (`is_fits_image_path`), lexikografische Sortierung und Begrenzung auf `max_frames`.
  3. Anlegen des frischen Run-Verzeichnisses (`logs/`, `outputs/`, `artifacts/`) bzw. Übernahme eines vom Web-Backend vorreservierten Verzeichnisses (`run_dir_contains_only_backend_claim`).
  4. **`make_run_provenance`** ([runner_pipeline.cpp](../tile_compile_cpp/apps/runner_pipeline.cpp#L121-L179)): Iteriert **seriell (1 Thread)** über alle $N$ Eingabedateien:
     - `provenance_file_json` liest jede Datei vollständig von Disk und berechnet `core::sha256_file(frame)`.
     - `acquisition_metadata` öffnet jede Datei ein weiteres Mal über CFITSIO (`io::read_fits_header`), um Belichtungszeit, Sensortemperatur, Gain, Binning, Filter, Bayer-Pattern und Objektmetadaten auszulesen.
  5. Schreiben von `artifacts/run_provenance.json`, `artifacts/effective_config.json` und `artifacts/acceleration_context.json` sowie Prüfung konfigurierter externer Pfade (`run_path_preflight` $\rightarrow$ `artifacts/path_check.json`).

#### Phase 0: `SCAN_INPUT` & Optionale Kalibrierung
- **Code:** [runner_pipeline.cpp](../tile_compile_cpp/apps/runner_pipeline.cpp#L1124-L1562), Kalibrierung in [Zeilen 669–854](../tile_compile_cpp/apps/runner_pipeline.cpp#L669-L854)
- **Ablauf:**
  1. Liest Header und Pixeldaten von Frame 0 (`get_fits_dimensions`, `read_fits_float`), bestimmt `ColorMode` und `BayerPattern`. Bereits debayerte `RGB`-Cubes oder `OSC`-Daten ohne auflösbares Bayer-Muster werden über `classify_input_for_single_method` fail-closed abgelehnt.
  2. Öffnet **seriell** alle weiteren Frames $1 \dots N-1$ via `io::get_fits_dimensions(frames[idx])` zur Dimensionsprüfung (**2. Header-Open pro Datei**).
  3. **Linearitätstest** (`cfg.linearity.enabled`, [runner_pipeline.cpp](../tile_compile_cpp/apps/runner_pipeline.cpp#L1350-L1425)): Lädt bis zu `linearity.max_frames` Stichproben-Frames (`read_fits_pixels_float`) und prüft Sättigungs-/Nichtlinearitätsmerkmale (`validate_linearity_frame`, reiner Warn-Modus).
  4. **Optionale Kalibrierung** (`run_scan_input_calibration`):
     - Lädt explizite Master-FITS oder mittelt Kalibrierverzeichnisse in `double`-Akkumulatoren (`average_calibration_frames` in [runner_shared.cpp](../tile_compile_cpp/apps/runner_shared.cpp)) für Bias, Dark (inkl. automatischer `GAIN`-, `EXPTIME`- und `CCD-TEMP`-Selektion in `select_dark_inputs`) und Flat (normiert auf den positiven Median `normalize_flat_master`).
     - Liest **seriell (1 Thread)** jedes Light-Frame `input_frames[i]` (`read_fits_float`), berechnet `(light - bias - dark) / flat` und schreibt **$N$ vollständige Float32-FITS-Dateien** `outputs/calibrated/cal_00001.fit ... cal_NNNNN.fit` auf Disk. Nachfolgende Phasen arbeiten dann auf diesem Verzeichnis.
  5. **Ressourcen-Preflight:** Prüft freien Speicherplatz auf dem Ziel-Laufwerk (`available >= 4 * scan_input_total_bytes`) und reserviert über `plan_drizzle_memory_autogrow` das effektive `memory_budget_mb` unter Einrechnung des Registration-Proxy-Sets ($N \cdot \frac{P_s}{4} \cdot 4\text{ B}$).

#### Phase 1: `CHANNEL_SPLIT`
- **Code:** [runner_phase_metrics.cpp](../tile_compile_cpp/apps/runner_phase_metrics.cpp#L37-L50)
- **Ablauf:** Reine Metadaten-Phase zur Protokollierung der aktiven Kanäle (`R, G, B` mit `deferred_to_forward_drizzle_cfa` bei `OSC`, `L` bei `MONO`). Keine Bildoperationen.

#### Phase 2: `NORMALIZATION` & Interne `GLOBAL_METRICS`
- **Code:** [runner_phase_metrics.cpp](../tile_compile_cpp/apps/runner_phase_metrics.cpp#L52-L677), [metrics.cpp](../tile_compile_cpp/src/metrics/metrics.cpp#L19-L265)
- **Ablauf (`NORMALIZATION`):**
  1. Öffnet **seriell** für alle $N$ Frames erneut die FITS-Header (`io::read_fits_header`, **3. Header-Open pro Datei**), um aus `EXPTIME` den relativen photometrischen Skalierungsfaktor $P_f = T_f / T_0$ zu berechnen (Fallback: $1.0$).
  2. Legt `RunnerFrameCache` über `cache/normalized_frames` an ([runner_shared.hpp](../tile_compile_cpp/apps/runner_shared.hpp#L382-L427)).
  3. Startet `normalization_workers` Threads (`compute_adaptive_worker_count(..., MixedIo)` mit gedrosseltem `ScopedOpenCvThreadLimit`):
     - Jeder Worker liest `Matrix2Df img = io::read_fits_pixels_float(frames[i])`.
     - Erzeugt über `metrics::build_background_mask_sigma_clip(img, 3.0f, 3)` auf dem **vollen Quellbild** eine Hintergrundmaske (kopiert alle $P_s$ Pixel in einen `std::vector<float>`, berechnet In-Place-Median + `robust_sigma_mad` [intern eine weitere Kopie], schwellwertet bei $3\sigma$ und dilatiert mit $7\times 7$-Ellipse).
     - Extrahiert die maskierten Hintergrundpixel getrennt nach Bayer-Subkanälen (`r_samples`, `g_samples`, `b_samples`) **sowie** bedingungslos in `shared_samples` ([runner_phase_metrics.cpp](../tile_compile_cpp/apps/runner_phase_metrics.cpp#L227-L249)) und bestimmt die Kanal-Mediane $B_{r,i}, B_{g,i}, B_{b,i}$ (bzw. $B_{\text{mono},i}$).
     - Transformiert `img` in-place auf den normierten linearen Arbeitsraum: $I'(y,x) = (I(y,x) - B_{c,i}) / P_{c,i}$.
     - Schreibt `img` als rohe Float32-Matrix nach `cache/normalized_frames/<i>.raw` (`P_s * 4` Bytes pro Frame).
     - Berechnet `build_registration_proxy(img)` (2×2 CFA-Grün-Mittelwert bei `OSC`, 2×2-Mittelwert bei `MONO`) und kopiert den Proxy in `frame_cache->store_registration_proxy(i, ...)` im RAM.
  4. Schreibt `artifacts/normalization.json`.
- **Ablauf (interne `GLOBAL_METRICS`, ohne eigenes Phasen-Event):**
  1. Startet `global_metrics_workers` Threads ([runner_phase_metrics.cpp](../tile_compile_cpp/apps/runner_phase_metrics.cpp#L508-L597)).
  2. Jeder Worker ruft `load_or_build_normalized(i)` auf $\rightarrow$ `DiskCacheFrameStore::load(i)` ([runner_shared.cpp](../tile_compile_cpp/apps/runner_shared.cpp#L1554-L1635)) mappt `cache/normalized_frames/<i>.raw` per `mmap` in `mapped_views_[i]` und kopiert alle $P_s \cdot 4$ Bytes per `memcpy` in eine neue `Matrix2Df`.
  3. Berechnet `metrics::calculate_frame_metrics(img)` (skaliert auf max. 1024 px Kantenlänge, berechnet erneut `build_background_mask_sigma_clip`, Quadranten-Himmelsgradient und Sobel-Gradientenenergie) sowie `metrics::measure_frame_stars(img, 0)` (Shi-Tomasi-Ecken + 2D-Gauß-PSF-Fits für `fwhm`, `roundness`, `star_count`, `wfwhm`).
  4. Kombiniert die Metriken (optional mit Leave-One-Out-Adaptivgewichtung) zu `global_weights` und schreibt `artifacts/global_metrics.json`. Diese Gewichte dienen in der Single-Method-Pipeline ausschließlich der Referenz-/Ankerauswahl in `REGISTRATION` (die eigentlichen Rekonstruktionsgewichte `g_eff` berechnet später `SOURCE_QUALITY_MAPS`/`GLOBAL_QUALITY`).

#### Phase 3: `REGISTRATION` (Multi-Anker-Kaskade, Star Refinement & Sampling Plan)
- **Code:** [runner_pipeline.cpp](../tile_compile_cpp/apps/runner_pipeline.cpp#L1582-L1598), [runner_phase_registration.cpp](../tile_compile_cpp/apps/runner_phase_registration.cpp#L549-L4202)
- **Ablauf:**
  1. **Freigabe vor Phasenstart:** [runner_pipeline.cpp](../tile_compile_cpp/apps/runner_pipeline.cpp#L1591) ruft `frame_cache->release_registration_proxies()` auf, wodurch alle in Phase 2 gebauten Proxies verworfen werden.
  2. **`auto_engine`-Probe** ([runner_phase_registration.cpp](../tile_compile_cpp/apps/runner_phase_registration.cpp#L593-L766)): Prüft bei rotationsblinden Engines (`robust_phase_ecc`, `hybrid_phase_ecc`) anhand von bis zu 4 über die Sequenz verteilten Frames per `triangle_star_matching` + ECC, ob starke Bildfeldrotation (Alt/Az-Montierung) oder geringe ECC-Korrelation vorliegt, und schaltet bei Bedarf automatisch auf `triangle_star_matching` + `affine` um.
  3. **Zeitsegmentierung & Multi-Anker-Wahl** ([Zeilen 1019–1313](../tile_compile_cpp/apps/runner_phase_registration.cpp#L1019-L1313)): Erkennt Aufnahmelücken aus Dateinamen-Zeitstempeln und wählt qualitätsgewichtete (`global_weights`), zeitlich verteilte Referenzanker sowie den zentralen Master-Referenzframe `global_ref_idx`.
  4. **6-stufige Registrierungskaskade auf 2×2-Proxies:**
     - Da `frame_cache` geleert wurde, kopiert `load_registration_proxy` für jeden Frame erneut das volle `.raw`-Bild (memcpy aus den seit `GLOBAL_METRICS` bestehenden `mmap`-Views, in der Regel Page-Cache), baut den 2×2-Proxy neu und hält ihn in `in_memory_proxies` ([Zeilen 787–807](../tile_compile_cpp/apps/runner_phase_registration.cpp#L787-L807)); Sternlisten werden per `std::call_once` in `in_memory_star_lists` gecacht.
     - *Sektion 1:* Parallele direkte Multi-Anker-Registrierung.
     - *Sektionen 2–6:* Sequenzielle Nachbar-Verkettung (`sequential_refined` / `sequential_rescue`), temporale Polynom-Prädiktion (`temporal_rescue` / `model_*`), `seeded_ecc_rescue`, `local_reference_rescue`, topologische/geometrische Ausreißerfilterung (Skala, Rotation, Shift, Spiegelung, Meridian-Flip, Zusammenhangskomponenten) sowie optionale ASTAP-Plate-Solving-Rettung (`astrometric_rescue`, [Zeilen 3501–3623](../tile_compile_cpp/apps/runner_phase_registration.cpp#L3501-L3623)).
  5. **Serielle Post-Registration-Verfeinerung & Residuenmessung** ([Zeilen 3691–3992](../tile_compile_cpp/apps/runner_phase_registration.cpp#L3691-L3992)):
     - Iteriert **seriell (1 Thread)** über alle $N$ Frames: warpt den Proxy mit dem globalen affinen Warp, detektiert Sterne (`detect_stars_simple`) und misst Sternresiduen gegen `ref_stars` (`measure_registration_residuals`).
     - *Affine Star Refinement:* Falls `p90_px > 0.8` Proxy-px, fittet `estimate_affine_star_refinement` eine affine Nachkorrektur und akzeptiert sie nur, wenn `overlap_ratio >= 0.995` und `ncc_after >= ncc_before - 0.002`.
     - *Smooth Local Refinement:* Falls `p90_px > 0.55` Proxy-px und der Farbpfad unterstützt wird (`MONO` oder `OSC` mit `registration.debayer_first`), fittet `estimate_smooth_local_star_refinement` ein glattes $4\times 4$-Gauß-Gittermodell mit Trainings-/Validierungs-Split und Jacobi-Schranken.
     - Berechnet aus `median_px` und `p90_px` den Dämpfungsfaktor `registration_residual_factor` $\in [0.55, 1.0]$.
  6. **Common-Canvas & Sampling-Plan** ([Zeilen 4108–4201](../tile_compile_cpp/apps/runner_phase_registration.cpp#L4108-L4201), [Zeilen 308–476](../tile_compile_cpp/apps/runner_phase_registration.cpp#L308-L476)):
     - Bestimmt die umschließende Bounding-Box aller aufgelösten Frames, rundet `canvas_width`, `canvas_height`, `offset_x`, `offset_y` auf gerade Pixel (zwingend für Bayer-Phasenerhalt), korrigiert die Warps um den Offset, verwirft Modell-prädizierte Frames mit zu großem Sternresiduum (`drop_model_predicted_frame`) und schreibt `artifacts/global_registration.json` sowie `artifacts/registration_sampling.json` (`RegistrationSamplingPlan` mit `canvas_to_source` und invertiertem `source_to_canvas`). Es findet **kein Bild-Prewarp** statt.

#### Phase 4: `NORMALIZED_CACHE`
- **Code:** [runner_forward_drizzle.cpp](../tile_compile_cpp/apps/runner_forward_drizzle.cpp#L406-L408), [runner_shared.cpp](../tile_compile_cpp/apps/runner_shared.cpp#L1748-L1759), [normalized_source_cache.cpp](../tile_compile_cpp/src/reconstruction/normalized_source_cache.cpp#L58-L76)
- **Ablauf:** Hebt alle `mmap`-Mappings des `DiskCacheFrameStore` auf (`clear_mappings`), prüft die exakte Bytegröße aller `<fi>.raw`-Dateien und publiziert `cache/normalized_frames/normalized_source_manifest.json` im Trusted-Run-Schema v2 (Metadaten-Hash ohne erneutes Pixel-SHA-256).

#### Phase 5 & 6: `SAMPLING_GEOMETRY` & `COMMON_OVERLAP`
- **Code:** [runner_forward_drizzle.cpp](../tile_compile_cpp/apps/runner_forward_drizzle.cpp#L409-L510), [drizzle_geometry_cache.cpp](../tile_compile_cpp/src/reconstruction/drizzle_geometry_cache.cpp#L197-L550), [sampling_geometry.cpp](../tile_compile_cpp/src/registration/sampling_geometry.cpp#L375-L796)
- **Ablauf:**
  1. **`DrizzleGeometryCache` (nur falls mindestens ein Frame `has_smooth_local_model` besitzt):** Baut parallel über `(Variante, Frame)` für `pixfrac` (und `1.0f`, falls `pixfrac != 1.0f`) die adaptiv unterteilten Quellpixel-Quads (`sample_leaves`), schreibt zeilenweise `.leaves` (72 B/Leaf) und `.rows` (32 B/Zeile) inkl. `fsync` nach `artifacts/forward_drizzle_geometry/` und aktiviert den Reader über `ScopedActiveGeometryCache`.
  2. **Geometrische Coverage (`compute_geometric_coverage`):**
     - Teilt das interne Canvas ($s W_c \times s H_c$) in `band_count` Bänder (~$4 \times \text{workers}$) und verarbeitet sie OpenMP-parallel:
       - Für affine Frames auf GPU: `gather_coverage_stripe_cuda_affine` (unter einem prozessweiten `static std::mutex cuda_mutex`), sonst CPU `rasterize_drizzle_stripe`.
       - Akkumuliert pro Kanal Unterstützungszähler `count[c]`, Gewichtssumme $w_c = \sum B_c$ und Quadratsumme $w_{2,c} = \sum B_c^2$, woraus $n_{\text{eff}} = w_c^2 / w_{2,c}$ folgt.
       - Bestimmt die volle Frame-Footprint-Überdeckung über `dense_footprint_touched_stripe` (analytischer Halbraum-Klassifikator für affine Frames, Raster-Fallback für Local-Warp-Frames).
       - Schreibt für alle Pixel der Common-Overlap-Region ($\ge \lceil \text{fraction} \cdot N_{\text{valid}} \rceil$ Frames) den Float-Wert $n_{\text{eff}}$ in band-lokale Tempfiles (`DiskQuantile`).
     - Nach dem Parallelblock: führt alle Band-Tempfiles per `DiskQuantile::absorb` in ein Gesamt-Tempfile pro Kanal zusammen, bestimmt $p_{10}(n_{\text{eff}})$ über 4–8 sequenzielle Datei-Radix-Scans, ermittelt die größte zusammenhängende Innenlochfläche pro Kanal (`StripeHoles`), berechnet die zirkuläre Dither-Spread-Diagnostik und prüft das `coverage_gate`.
     - Schreibt `sampling_geometry_analysis_common_mask.fits`, `sampling_geometry_reconstruction_support_mask.fits`, `sampling_geometry.json`, in `COMMON_OVERLAP` `forward_common_overlap.json` sowie `forward_drizzle_checkpoint.json`.

#### Phase 7 & 8: `SOURCE_QUALITY_MAPS` & `GLOBAL_QUALITY`
- **Code:** [runner_forward_drizzle.cpp](../tile_compile_cpp/apps/runner_forward_drizzle.cpp#L565-L618), [source_quality_proxy.cpp](../tile_compile_cpp/src/reconstruction/source_quality_proxy.cpp#L123-L180), [source_quality_maps.cpp](../tile_compile_cpp/src/reconstruction/source_quality_maps.cpp#L30-L113), [source_quality_map_cache.cpp](../tile_compile_cpp/src/reconstruction/source_quality_map_cache.cpp#L745-L940), [source_quality_artifact.cpp](../tile_compile_cpp/src/reconstruction/source_quality_artifact.cpp#L146-L221)
- **Ablauf:**
  1. **`SOURCE_QUALITY_MAPS`:** Verarbeitet alle validen Frames OpenMP-parallel (jeder Thread mit eigenem `VerifiedNormalizedSourceCache`-LRU-Klon):
     - Lädt das volle `.raw`-Bild (`wc.load(source_index)`).
     - Baut `compute_source_quality_proxy_v1`: für `OSC` zuerst das halbaufgelöste Quad-Green-Gitter + B3-Spline-Hochpass-MAD (`sigma_green`), danach den vollaufgelösten richtungsadaptiven Edge-Aware-Green-Proxy (`proxy_full`).
     - Berechnet über `compute_source_quality_maps` (aktuell hart auf `AccelerationBackend::cpu`) die Multiskalen-Qualitätskarten (`scale_0`, `scale_1`, ..., `composite` als geometrisches Mittel, `artifact` aus der feinsten Skala).
     - Downsamplet jeden Stream im Faktor `storage_divisor` (Standard 2 $\rightarrow \frac{W_s}{2} \times \frac{H_s}{2}$), quantisiert positive Mittelwerte auf `uint16` und exakte $Q \le 0$-Pixel separat in ein `uint8`-Hard-Veto-Array und schreibt pro Stream und Frame eine eigene `.bin`-Datei via `AtomicOutput` (je ein Stream für jede berechnete Skala sowie `composite` und `artifact`; in den archivierten Läufen sechs Streams, also `6 * N` Dateien).
     - Berechnet auf demselben `proxy_full` im selben Durchlauf `calculate_frame_metrics` + `measure_frame_stars` und speichert alle Frame-Metriken in `cache/source_quality_maps/source_quality_metrics-v1.json`.
  2. **`GLOBAL_QUALITY`:** Liest ausschließlich `source_quality_metrics-v1.json` (kein erneuter `.raw`-Zugriff), berechnet die globalen Qualitätsgewichte der validen Frames, multipliziert sie mit `registration_residual_factor` und `model_prediction_factor` zu `g_eff` und schreibt `artifacts/source_quality_plan.json`.

#### Phase 9: `FORWARD_DRIZZLE` (v2 Banded Transactional Store)
- **Code:** [runner_forward_drizzle.cpp](../tile_compile_cpp/apps/runner_forward_drizzle.cpp#L619-L891), [forward_drizzle_v2_production.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_production.cpp#L310-L905), [forward_drizzle_v2_driver.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_driver.cpp#L127-L564), [forward_drizzle_v2_cpu.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_cpu.cpp), [forward_drizzle_cuda_device.cu](../tile_compile_cpp/src/reconstruction/forward_drizzle_cuda_device.cu)
- **Ablauf:**
  1. **Band-Planung (`make_forward_drizzle_v2_run_plan`):** Berechnet den exakten Speicherbedarf pro nativem Pixel (inkl. bis zu 128 Reservoir-Slots $\times (32 + 16)\text{ B}$, internen $s^2$-Doppelpräzisions-Ebenen und Ergebnisstrukturen) und bestimmt `band_rows` aus `min(host_budget / 2, 2 GiB VRAM bei CUDA)`.
  2. **Band-äußere, Frame-innere Schleife (`attempt_backend`):**
     - Reserviert den Kernel-Workspace **einmalig** für die gesamte Phase (`kernel->reserve(...)`, 0 Hotpath-Allokationen pro Band/Frame).
     - Für jedes Band `0 .. band_count - 1` und jeden Frame in `frame_seq`:
       - **Serieller CPU-Provider:**
         - *Affine Frames:* Berechnet über `drizzle_affine_source_spans_into` exakt die Quellzeilen-Intervalle `[x_begin, x_end)`, deren `pixfrac`-Droplet das aktuelle Zielband schneidet (keine AABB-Aufblähung bei Feldrotation), erweitert sie um einen 1-Pixel-Ring für Zentraldifferenzen, liest nur diese Intervalle via `cache.read_row_intervals_into` aus `<fi>.raw`, berechnet das Varianzmodell $\sigma^2 = \sigma_{\text{noise}}^2 + (g_x^2 + g_y^2)\sigma_{\text{reg}}^2$ (`forward_drizzle_v2_build_affine_samples`) und liest für Reservoir-selektierte Frames (bzw. alle Frames im `pilot_full_frame`-Modus) aus den 4 SQM-`.bin`-Dateien die zugehörigen Qualitätszellen (`read_packed_samples_into`).
         - *Local-Warp-Frames:* Liest die vorberechneten Leaf-Polygone des Bandes aus `DrizzleGeometryCacheReader::read_stripe_leaves_into`, lädt das Quellrechteck via `cache.read_rect_into` und die gepackten Qualitätsfenster via `read_packed_rect_into`.
       - **Kernel-Akkumulation (`cuda_v2` oder `cpu_v2`):**
         - Schneidet jedes CFA-Quellpixel-Quadrat (`pixfrac`) exakt per Sutherland-Hodgman/Spalten-Zeilen-Clip mit den internen Zielzellen ($s \times s$ pro nativem Pixel), trennt nach Bayer-Farbkanal und faltet die Fläche-mal-Wert-Summen pro Frame in die nativen Pixel-Reservoirs (deterministischer SplitMix64-Hash-Keep-Set; optional 2-Pass Pilot-Bounds + Full-Frame-Akkumulator).
     - **Band-Finalize & Transaktionaler Commit:**
       - Führt am Bandende Shared-Frame-Rejection, mehrstufiges Sigma-Clipping (MAD-Skala) und Bimodal-Gap-Veto aus.
       - Reduziert die akzeptierten Kandidaten gleichzeitig in **4 Rekonstruktionsprofile**:
         - `Uniform`: reine Überlappungsfläche $b$
         - `Raw`: $b \cdot g_{\text{eff}} \cdot q_c$
         - `Fine`: $b \cdot g_{\text{eff}} \cdot q_0^{\gamma_{\text{fine}}}$
         - `Medium`: $b \cdot g_{\text{eff}} \cdot q_1^{\gamma_{\text{medium}}}$
         sowie die drei $\alpha$-Konfidenzkarten (`a_separation`, `a_artifact`, `a_registration`).
       - Schreibt atomar `band-XXXX.bin` (`ForwardDrizzleV2PixelResult`, 64 B/px/ch) und `band-XXXX.profiles.bin` (`ForwardDrizzleV2ProfileResult`, 80 B/px/ch) nach `artifacts/forward_drizzle_v2/` (inkl. Band-Resume-Fähigkeit und komplettem CPU-Neustart bei einem GPU-Device-Fehler).

#### Phase 10: `MULTIBAND` (Wavelet-Fusion, 3-Wege-Validierung & Auslieferung)
- **Code:** [runner_forward_drizzle.cpp](../tile_compile_cpp/apps/runner_forward_drizzle.cpp#L909-L1351), [source_quality_artifact.cpp](../tile_compile_cpp/src/reconstruction/source_quality_artifact.cpp#L383-L798), [multiband_fusion.cpp](../tile_compile_cpp/src/reconstruction/multiband_fusion.cpp), [atrous_decomposition.cpp](../tile_compile_cpp/src/reconstruction/atrous_decomposition.cpp), [multiband_validation.cpp](../tile_compile_cpp/src/reconstruction/multiband_validation.cpp)
- **Ablauf:**
  1. **Streifenweise Fusion (`fuse_multiband_v2_store_to_image`):**
     - Iteriert in Streifen `chunk_rows` mit beidseitigem Halo (`atrous_reach + energy_guard_radius + 2` Zeilen) über das Canvas; ein Rolling-Cache dekodiert jedes Store-Band höchstens einmal.
     - Liest für jedes Band sowohl `band-XXXX.profiles.bin` als auch `band-XXXX.bin`, um Pixel im `too_few_candidates_fallback` / `too_few_groups_fallback` (`robust_state`) bei $N_{\text{frames}} \ge \text{min\_clip\_contributors}$ vor der Fusion auf `NaN` zu setzen (Schutz vor ungeclippten Hotpixeln am Mosaikrand).
     - Berechnet pro Streifen `compute_adaptive_alpha` (aus $n_{\text{eff}}$, Gewichtsabdeckung $w_P/w_U$, `a_separation`, `a_artifact`, `a_registration`), zerlegt `Uniform`, `Raw`, `Fine`, `Medium` per maskierter separabler B3-À-Trous-Wavelet-Transformation (`[1, 4, 6, 4, 1] / 16` in `double`), begrenzt Überschwinger über `apply_energy_guard` auf der Arbeitsluminanz ($0.25 R + 0.5 G + 0.25 B$), glättet $\alpha$ mit B3-Kernel und synthetisiert pro Kanal:
       $$X_{\text{out}} = C_{U,L} + \sum_{j=1}^{L} \Big( D_{R,j} + \alpha_j \cdot (D_{P(j),j} - D_{R,j}) \Big), \quad P(1)=\text{Fine},\; P(2)=\text{Medium},\; P(\ge 3)=\text{Raw}\;(\alpha_j=0).$$
     - Hält `out[0..2]` im RAM, schreibt alle 3 Kandidaten (`uniform`, `raw`, `multiband` $\times$ Kanäle) parallel als rohe `.f32`-Dateien in `artifacts/multiband_candidate_spool/`, baut die 3 Vollbild-Arbeitsluminanzen im RAM auf und schreibt `artifacts/reconstruction_multiband.fits`.
  2. **3-Wege-Kandidatenselektion (`select_reconstruction_candidate`):**
     - Detektiert Sterne **einmal** auf `uniform_luma`, misst auf identischen Stern-Patches für alle drei Kandidaten Median-FWHM (inkl. 1000× SplitMix64-Bootstrap-Konfidenzintervall), p90-FWHM, Sternschweife, Elongation, Hintergrund-RMS und den Boundary-Seam-Score (Laplace-Verhältnis an morphologisch geschlossener Support-Innenkante vs. tiefes Inneres).
     - Wählt `drizzle_multiband` falls alle Sicherheits-Gates gegen `raw`/`uniform` halten, sonst `drizzle_raw` falls gegen `uniform` valide, sonst `drizzle_uniform`.
  3. **Export:** Liest `raw` sowie den gewählten Kandidaten kanalweise aus dem Spool zurück und schreibt `outputs/forward_drizzle_raw_{R,G,B|L}.fit` und `outputs/reconstructed_{R,G,B|L}.fit` (bei `diagnostics.level == "full"` zusätzlich `forward_drizzle_uniform_*` und `forward_drizzle_multiband_*`) sowie `artifacts/forward_drizzle.json`. `SpoolGuard` löscht das Spool-Verzeichnis beim Verlassen des Scopes.

#### Phase 11: `STACKING` (Downstream-Brücke & Photometrische Rückskalierung)
- **Code:** [runner_forward_drizzle.cpp](../tile_compile_cpp/apps/runner_forward_drizzle.cpp#L1353-L1361), [runner_forward_output.cpp](../tile_compile_cpp/apps/runner_forward_output.cpp#L13-L181)
- **Ablauf (nur wenn mindestens eine Downstream-Phase aktiviert ist):**
  1. Liest `outputs/reconstructed_{R,G,B|L}.fit` und `artifacts/normalization.json` von Disk, restauriert pro Kanal den linearen Flussraum $I_{\text{lin}} = I_{\text{norm}} \cdot \text{median}(P_c) + \text{median}(B_c)$.
  2. Liest `sampling_geometry_analysis_common_mask.fits`, reduziert sie im Verhältnis `internal_scale / output_scale` (UND-Verknüpfung mit Pixel-Support), übernimmt Pointing-/Optik-Hints (`RA`, `DEC`, `FOCALLEN`, `XPIXSZ`, `YPIXSZ`, ohne altes Quell-WCS) aus dem ersten Eingabe-Header.
  3. Schreibt atomar `outputs/stacked.fits` (Luma), bei `OSC` zusätzlich `outputs/stacked_rgb.fits` + eine vollständige Dateikopie `outputs/stacked_rgb_solve.fits` sowie `outputs/canvas_mask.fits`, `outputs/common_overlap_mask.fits` und `artifacts/forward_downstream_inputs.json`.

#### Phase 12: Downstream RGB Post-Processing (`ASTROMETRY` $\rightarrow$ `BGE` $\rightarrow$ `PCC` $\rightarrow$ `HYPERMETRIC_STRETCH`)
- **Code:** [runner_downstream.cpp](../tile_compile_cpp/apps/runner_downstream.cpp#L150-L1846), [runner_phase_post_stack_output.cpp](../tile_compile_cpp/apps/runner_phase_post_stack_output.cpp)
- **Ablauf (für `OSC`; bei `MONO` als `skipped` markiert):**
  1. Lädt `outputs/stacked_rgb_solve.fits` (`io::read_fits_rgb`).
  2. **`ASTROMETRY`:** Startet extern `astap_cli` auf `stacked_rgb_solve.fits` mit Output nach `/tmp/tile_compile_astap_*` (bei Fehlschlag bis zu 4 Retries mit skalierten Sensor-FOV-Schätzungen). Schlägt ASTAP fehl, löst `solve_with_local_gaia_catalog` nativ über Sternpaar-Voting gegen den lokalen Siril-Gaia-DR3-Katalog. Kopiert die Lösung nach `artifacts/stacked_rgb.wcs`.
  3. **Post-Stack Linear Denoise (optional):** Führt `luma_denoise_rgb_inplace` (mit Matched-Star-FWHM-Guard und automatischem Backoff) und/oder `chroma_denoise_rgb_inplace` (`apply_stage == "post_stack_linear"`) aus. Falls Pre-Denoise-Referenzierung benötigt wird, speichert der Runner die Differenz als `outputs/post_stack_denoise_delta_{R[,G,B]}.fit`.
  4. **`BGE` (Background Extraction):** Baut bei Bedarf ein synthetisches Kachelgitter + Tile-Metriken über das RGB-Bild auf und entfernt additive Himmelsgradienten via `AutoBGE` oder `Classic` (Polynom/RBF mit Schutzmasken). Schreibt `artifacts/bge.json` sowie `outputs/stacked_rgb_bge_linear.fits` und `outputs/stacked_rgb_bge.fits`.
  5. **`PCC` (Photometric Color Calibration) + Post-PCC Denoise:**
     - Lädt (sofern vorhanden) `stacked_rgb_bge_linear.fits` erneut von Disk, fragt Gaia-DR3-Katalogsterne im gelösten WCS-Feld ab (lokale Siril-Shards oder Online-VizieR/Gaia), bestimmt bei `radii_mode == "auto_fwhm"` den Apertur-FWHM aus dem RGB-Bild und fittet die Farbkalibrierungsmatrix (`astro::run_pcc`).
     - Rekonstruiert bei Bedarf den unentrauschten Referenzzustand (`remove_denoise_delta_inplace`), entfernt isolierte Farb-Ausreißer (`suppress_isolated_chroma_speckles_rgb_inplace`) und führt optional `chroma_denoise_rgb_inplace` (`apply_stage == "post_pcc"`) aus.
     - Schreibt `outputs/pcc_{R,G,B}.fit`, `outputs/stacked_rgb_pcc.fits` und optional `outputs/pcc_predenoise_{R,G,B}.fit`.
  6. **`HYPERMETRIC_STRETCH` (HMS) & Abschluss:**
     - Streckt bei `params_from_pre_denoise == true` zuerst eine Kopie von `pcc_predenoise_{R,G,B}`, übernimmt die abgeleiteten Parameter `ref_diag.derived` für den Stretch des eigentlichen `rgb`-Bildes (`run_hypermetric_stretch_rgb`), wendet optional `apply_color_cast_correction` und `apply_large_scale_contrast` an und schreibt das finale Ergebnis nach `outputs/<hypermetric_stretch.output_rgb>` (optional plus `hms_{R,G,B}.fit`).
     - `write_post_run_star_shape_artifact` vermisst das finale Bild für `artifacts/post_run_star_shape.json`; optional löscht `delete_source_cache_after_run` die Quell-Caches `cache/normalized_frames` und `cache/source_quality_maps`.

---

### 2.3 Aktuelle I/O-Bilanz über einen vollständigen Lauf

Für einen typischen OSC-Lauf mit $N$ Frames der Größe $P_s$ (je $4 P_s$ Bytes als `float32`) und Ziel-Canvas $P_c$:

| Datensatz | Aktuelle Zugriffe im Standardlauf (ohne Kalibrierung / mit Kalibrierung) | Dominante Ursache |
| :--- | :--- | :--- |
| **Input-FITS-Header ($N$ Dateien)** | **3× seriell** geöffnet (mit Kalibrierung ebenfalls 3× je Datei: Dark-Auswahl und Gain-Prüfung lesen nur Stichproben, `NORMALIZATION` liest dann die Header der `cal_*.fit`) | `make_run_provenance`, `SCAN_INPUT`, `NORMALIZATION` öffnen dieselben Header unabhängig via CFITSIO |
| **Input-FITS-Pixel ($N$ Dateien)** | **2× komplett gelesen** (mit Kalibrierung **3× gelesen + 1× als `cal_*.fit` geschrieben**), dazu Frame 0 in `SCAN_INPUT` und die Linearitäts-Stichproben | `sha256_file` (seriell) + (`calibration` seriell R/W) + `NORMALIZATION` (parallel) |
| **Normalisierter Cache (`N × <fi>.raw`)** | **1× geschrieben, 4× komplett gelesen** | Geschrieben in `NORMALIZATION`; komplett gelesen in `GLOBAL_METRICS` (1×), `REGISTRATION` wegen gelöschter Proxies (1×), `SOURCE_QUALITY_MAPS` (1×), `FORWARD_DRIZZLE` über Band-Spans (~1× effektiv). Die Lesungen in `GLOBAL_METRICS` und `REGISTRATION` sind memcpy aus offenen `mmap`-Views direkt nach dem Schreiben, also überwiegend Page-Cache, nicht Disk. |
| **Forward-Drizzle-Band-Store (`P_c × 3`)** | **144 B/px/ch geschrieben; in `MULTIBAND` bei aktivem Fallback-Veto 432 B/px/ch verarbeitet** | `inspect_forward_drizzle_v2_store` hasht beide Dateien jedes Bandes komplett (144 B), jeder Reader hasht seine Datei vor dem Lesen nochmals (`profiles.bin` 2× 80 B, `band-XXXX.bin` 2× 64 B). `band-XXXX.bin` wird nur gelesen, wenn `frame_count >= min_clip_contributors`, und dann nur für das 1-Byte-Feld `robust_state`. |
| **Vollbild-RGB-Planes ab `MULTIBAND` (`P_c × 3 × 4 B`)** | **Bis zu 11–14× geschrieben und 4–6× wieder eingelesen** | `CandidateSpool` (3 Kandidaten × 3 Kanäle), `reconstruction_multiband.fits`, `forward_drizzle_raw_*.fit`, `reconstructed_*.fit`, `stacked.fits`, `stacked_rgb.fits`, Kopie `stacked_rgb_solve.fits`, `stacked_rgb_bge_linear.fits` + Duplikat `stacked_rgb_bge.fits` + Reload in `PCC`, `pcc_*.fit` + `stacked_rgb_pcc.fits` (+ `pcc_predenoise_*.fit`), `hms_rgb` + Reload in `post_run_star_shape` (`forward_drizzle_uniform_*`/`forward_drizzle_multiband_*` nur bei `diagnostics.level == "full"`) |

---

## 3. Verlustfreie Abkürzungen (Kategorie A: 0,0 % Qualitätsverlust)

Die Maßnahmen dieser Kategorie sollen **exakte Abkürzungen** sein: **bit-identische** (bzw. bis auf Dateimetadaten identische) Pixelwerte, Gewichte, Masken und Validierungsentscheidungen, weil nur ungenutzte Zwischenergebnisse, verworfene Berechnungen oder redundante Datei-Roundtrips entfallen. **Ausnahme nach Prüfung:** A3.2 (Kalibrierung im RAM) ist in der beschriebenen Form nicht bit-identisch, siehe dort. Jeder Fund trägt am Ende eine **Bewertung** (Urteil, realer Nutzen, Fallstricke).

**Übersicht der Bewertung:**

| Fund | Urteil | Nutzen und Evidenz |
| :--- | :--- | :--- |
| A2 | richtig, echter Fehler | Indiz aus IC434a (4 lokale Frames): `SAMPLING_GEOMETRY` deutlich über der Hochrechnung aus M31, siehe A2; Gewinn per Vorher-/Nachher-Lauf belegen |
| A4 | richtig, bit-identisch; Validierung profilspezifisch anpassen | bei L=3 rechnerisch 9 statt 12 Zerlegungsstufen je Kanal |
| B3 | Parallelisierung teilweise richtig; Suchgitter ohne erkennbaren Nutzen | serieller Block ungemessen |
| A7 | teilweise richtig; Ableitung braucht die transformierte Referenz | nur mit aktiver Pre-Denoise-Referenz; Anteil an HMS ungemessen |
| A5 | teilweise richtig | bei aktivem Veto 128 von 432 logischen Lesebytes je Pixel und Kanal |
| A1 | Mechanismus richtig; nur per Move umsetzbar | weniger Vollbildkopien und Proxy-Neuberechnungen; Peak-RSS mitprüfen |
| A3 | 1, 3, 4 richtig; **2 falsch** | gering (Page-Cache, I/O-gebundenes SHA-256) |
| A6 | 2–5 richtig; 1 braucht API-Änderung | gering (je ein Lese-/Schreibvorgang von 3 Ebenen) |
| A8 | Problem richtig, **ursprüngliche Lösung falsch** | gering; Hauptgewinn ist der kleinere Platzbedarf (7.2) |
| B5 | teilweise richtig | nur affine Läufe mit CUDA; ungemessen |
| B1 | für CUDA großteils falsch | Providerzeit 135–166 s je Lauf (Teilmaß, überlappt den Kernel); Gewinn ungemessen |
| B2 | richtig; sechs gespeicherte, bis zu vier gelesene Streams | Anteil der Dateizugriffe an der Providerzeit offen |
| B4 | SIMD-Teil richtig; **GPU-Teil nicht verlustfrei** | gering (Blur auf dem viertelgroßen Gitter) |

---

### A1. Reparatur des Registration-Proxy-Lebenszyklus (Wegfall eines kompletten $N$-Frame-Disk-Reloads + doppelten Proxy-Baus)

- **Code-Stellen:**
  - [runner_phase_metrics.cpp](../tile_compile_cpp/apps/runner_phase_metrics.cpp#L383-L386) (`store_registration_proxy` während `NORMALIZATION`)
  - [runner_pipeline.cpp](../tile_compile_cpp/apps/runner_pipeline.cpp#L1588-L1591) (`frame_cache->release_registration_proxies()`)
  - [runner_shared.cpp](../tile_compile_cpp/apps/runner_shared.cpp#L1742-L1746), [Zeilen 1798–1806](../tile_compile_cpp/apps/runner_shared.cpp#L1798-L1806)
  - [runner_phase_registration.cpp](../tile_compile_cpp/apps/runner_phase_registration.cpp#L622-L663), [Zeilen 782–807](../tile_compile_cpp/apps/runner_phase_registration.cpp#L782-L807)
- **Ist-Zustand (dreifache Ineffizienz):**
  1. In `NORMALIZATION` berechnet jeder Worker für jedes der $N$ Frames `build_registration_proxy(img)` und legt es in `RunnerFrameCache::registration_proxies_` ab (belegt $N \cdot \frac{P_s}{4} \cdot 4\text{ B}$ RAM während `NORMALIZATION` und `GLOBAL_METRICS`).
  2. Unmittelbar vor `REGISTRATION` ruft `runner_pipeline.cpp:1591` `frame_cache->release_registration_proxies()` auf. Das ist eine **gemessene Absicht** (Commit 6d5e5eaf, Kommentar in `runner_pipeline.cpp:1588-1590`): Die Übernahme der Normalisierungs-Proxies hob den Spitzen-RSS des M31-Laufs von 13,8 auf 21,1 GB bei identischem Ergebnis. Ursache: `try_load_registration_proxy` **kopiert** (`out = registration_proxies_[fi]`, `runner_shared.cpp:1819`), sodass `registration_proxies_` und `in_memory_proxies` beide einen vollen Satz halten, während `plan_drizzle_memory_autogrow` nur **einen** Proxy-Satz einplant (`runner_pipeline.cpp:1536-1551`).
  3. `release_registration_proxies()` leert `has_registration_proxy_` per `.swap()` auf Länge `0`. Dadurch schlägt in `REGISTRATION` nicht nur der Cache-Hit fehl, sondern auch das explizit für `auto_engine` eingebaute T7-Proxy-Caching (`frame_cache->store_registration_proxy(fi, probe_mov)` in Zeile 626/662) kehrt wegen `if (fi >= has_registration_proxy_.size()) return;` als **stummer No-Op** zurück.
  4. In der Folge kopiert `REGISTRATION` **alle $N$ vollen `.raw`-Frames erneut** (`load_frame_normalized` $\rightarrow$ `memcpy` aus den `mmap`-Views) und berechnet `build_registration_proxy` für alle $N$ Frames ein zweites Mal. Die Views selbst öffnet nicht erst `REGISTRATION`: `mapped_frame_ptr` legt sie dauerhaft in `mapped_views_` ab, `GLOBAL_METRICS` hat bereits alle $N$ gemappt, und erst `seal_normalized_cache` $\rightarrow$ `clear_mappings` (`runner_shared.cpp:1754`) gibt sie frei.
- **Verlustfreie Abkürzung:**
  - `RunnerFrameCache` behält die in `NORMALIZATION` berechneten Proxies und übergibt sie **per Move** (`take_registration_proxy(fi)`) oder per `const Matrix2Df&` an `REGISTRATION`, sodass zu keinem Zeitpunkt zwei Sätze existieren. **Die bestehende Kopier-API darf nicht verwendet werden**, und ein bloßes Weglassen von `release_registration_proxies()` bringt die gemessenen +7 GB RSS zurück. Nach `REGISTRATION` gibt `seal_normalized_cache()` den Vektor ohnehin frei.
  - Vollbild-Reads bleiben in `REGISTRATION` trotzdem: die `auto_engine`-Proben (`runner_phase_registration.cpp:616`, `:652`), optional `write_registered_frames` (`:2408`). `ref_full` (`:1327`) wird nur für die Abmessungen geladen und kann entfallen.
- **Ersparnis (Beispiel $N=250$, $3840 \times 2160$):** $250 \times 33{,}2\text{ MB} \approx 8{,}3\text{ GB}$ memcpy (Disk-Read nur bei Speicherdruck) und $250\times$ CFA-Proxy-Downsampling — **bit-identisch**. Die offenen `mmap`-Views und deren RSS bleiben von A1 unberührt.
- **Bewertung:** Mechanismus richtig (der No-Op in `store_registration_proxy`, `runner_shared.cpp:1801`, ist bestätigt). Die Laufzeitersparnis ist ungemessen. Zusätzlich zur Phasenzeit die Zahl der Vollbildkopien und Proxy-Neuberechnungen erfassen. Vor der Umsetzung den M31-Vergleich vom 2026-11-21 wiederholen und `VmHWM` vergleichen.

---

### A2. Weitergabe des `thread_local` `DrizzleGeometryCacheReader` an OpenMP-Worker in `SAMPLING_GEOMETRY`

- **Code-Stellen:**
  - [drizzle_geometry_cache.cpp](../tile_compile_cpp/src/reconstruction/drizzle_geometry_cache.cpp#L1030-L1043) (`thread_local const DrizzleGeometryCacheReader *g_active_geometry_cache`)
  - [runner_forward_drizzle.cpp](../tile_compile_cpp/apps/runner_forward_drizzle.cpp#L399-L473)
  - [sampling_geometry.cpp](../tile_compile_cpp/src/registration/sampling_geometry.cpp#L607-L658), [Zeilen 707–719](../tile_compile_cpp/src/registration/sampling_geometry.cpp#L707-L719)
  - [forward_drizzle.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle.cpp#L720-L743), [Zeilen 876–886](../tile_compile_cpp/src/reconstruction/forward_drizzle.cpp#L876-L886)
- **Ist-Zustand:**
  - `open_geometry_cache` setzt `ScopedActiveGeometryCache` auf dem Main-Thread. Da `g_active_geometry_cache` als `thread_local` deklariert ist, sehen in `compute_geometric_coverage` bei `workers > 1` (`#pragma omp parallel for`) **alle Worker-Threads außer Thread 0 `active_geometry_cache() == nullptr`**.
  - Sobald ein Lauf Frames mit `has_smooth_local_model == true` enthält, baut `SAMPLING_GEOMETRY` zunächst den gesamten Geometrie-Cache auf Disk, berechnet dann aber in der anschließenden Coverage-Schleife (`#pragma omp parallel for schedule(dynamic,1)`, `sampling_geometry.cpp:708`) auf allen Threads außer dem primären für **jedes Band** die komplette iterative lokale Warp-Inversion und rekursive Quad-Subdivision (`sample_leaves`, `forward_drizzle.cpp:768-773`) über das gesamte Quellbild erneut, sowohl für `pixfrac` als auch für `1.0f` im `exact_reference`-Pfad von `dense_footprint_touched_stripe`. Lokale Frames werden von der Band-Box nie übersprungen (`sampling_geometry.cpp:251/262`). Bei `band_count ≈ 4W` sind das grob $8(W-1)$ volle Durchläufe pro lokalem Frame, gegenüber 2 beim Cache-Aufbau.
  - Produktionsrelevant: Standard ist `parallel_workers = 4` (`configuration.hpp:728`), `cov_workers` folgt dem.
  - Unbemerkt, weil das Ergebnis korrekt bleibt: Die Paritätstests Cache vs. Neuberechnung laufen nur mit `workers = 1` (`tests/test_forward_drizzle_geometry_scaling.cpp:441-480`), die Tests mit W = 1/4/7 (`tests/test_sampling_geometry.cpp:294-296`) laufen ohne Cache, kein Test prüft `enumerate_calls()`, und `geomstats` ist bei W>1 abgeschaltet (`sampling_geometry.cpp:524-531`).
  - Phase 9 (`FORWARD_DRIZZLE` v2) ist **nicht** betroffen: Sie übergibt den Reader explizit (`forward_drizzle_v2_production.cpp:421`, `:759`) und bricht ohne Cache fail-closed ab (`:473`).
- **Verlustfreie Abkürzung:**
  - Den Reader explizit an `compute_geometric_coverage` und weiter an `rasterize_drizzle_stripe`/`dense_footprint_touched_stripe` übergeben, wie es v2 bereits tut. Alternative mit minimalem Eingriff: vor der Schleife `const auto *geom_cache = reconstruction::active_geometry_cache();` lesen und **im Schleifenkörper bzw. in `run_band`** `reconstruction::ScopedActiveGeometryCache guard(geom_cache);` setzen (ein Zeigertausch pro Iteration). Ein Guard „zu Beginn der parallelen Region“ ist mit dem kombinierten `parallel for` nicht ausdrückbar. `DrizzleGeometryCacheReader::enumerate_stripe` ist für diesen Gebrauch thread-safe (lokaler `std::ifstream` pro Aufruf, `:836`; atomare Zähler, `:633-635`).
  - Regression mit aktivem Cache und mehreren tatsächlich beteiligten Workern: Bei identischen Bandgrenzen und lokalen Frames das Delta der Cache-Aufrufe gegen die erwartete volle Anzahl prüfen und Masken, Kanal-p10 und Gate-Entscheidung mit W=1 vergleichen. Ein positiver Gesamtzähler allein kann vom Hauptthread stammen. Der Test muss beim Weglassen der Reader-Weitergabe fehlschlagen.
- **Ersparnis:** Entfernt nahezu alle `sample_leaves`-Neuberechnungen der Coverage-Schleife in `SAMPLING_GEOMETRY` bei Läufen mit lokalem Warp — **bit-identisch** (Cache- und Neuberechnungspfad sind byte-gleich getestet).
- **Indiz aus den archivierten Läufen:** M31 hat keinen Frame mit lokalem Warp (`prepared_local_frames: 0`), IC434a hat 4 (`forward_drizzle_geometry_profile.json`). Beide liefen mit 32 Bändern auf 8 Workern. `SAMPLING_GEOMETRY` brauchte bei M31 310 s für 645 Frames auf 3926×2312, bei IC434a 562 s für 359 Frames auf 4288×3114 (Cache-Aufbau davon 19,6 s). Linear nach Frames und Canvas-Fläche hochgerechnet wären für IC434a etwa 250 s zu erwarten. Der Überschuss von rund 300 s passt zu 7 von 8 Workern, die für 4 lokale Frames in jedem Band `sample_leaves` neu rechnen. Das ist ein Indiz, kein Beweis: Die Hochrechnung ist grob, und andere Unterschiede der Datensätze sind nicht ausgeschlossen. Belegen lässt es ein Lauf auf IC434a vor und nach dem Fix.
- **Bewertung:** Richtig, ein echter Fehler. Der wichtigste Fund des Dokuments; zuerst umsetzen, IC434a als Vorher-/Nachher-Messung.
- **Umgesetzt (2026-12-08):** `compute_geometric_coverage` liest den aktiven Reader vor der parallelen Schleife und setzt ihn in jeder Iteration per `ScopedActiveGeometryCache` (Variante mit minimalem Eingriff; keine Signaturänderung). Regressionstest „SAMPLING_GEOMETRY coverage consults the geometry cache on every worker“ in `tests/test_forward_drizzle_geometry_scaling.cpp`: Mit `chunk_rows = 2` haben W = 1 und W = 4 dieselbe Bandaufteilung; die Cache-Aufrufe müssen gleich sein und Masken sowie Gate-Werte identisch. Vor dem Fix schlug er in fünf von fünf Läufen fehl (42 statt 48 Cache-Aufrufe), danach fünfmal grün. Gemessen 2026-12-09 auf IC434a (Stufe 0): `SAMPLING_GEOMETRY` 700 → 349 s Wandzeit, 3825 → 861 CPU-s (−77,5 %), Ergebnisse identisch.

---

### A3. Single-Pass-Ingest: Fusion von Provenance, Header-Scan, In-Memory-Kalibrierung, Normalisierung und `GLOBAL_METRICS`

- **Code-Stellen:**
  - [runner_pipeline.cpp](../tile_compile_cpp/apps/runner_pipeline.cpp#L83-L179) (`make_run_provenance`), [Zeilen 669–854](../tile_compile_cpp/apps/runner_pipeline.cpp#L669-L854) (`run_scan_input_calibration`), [Zeilen 1266–1308](../tile_compile_cpp/apps/runner_pipeline.cpp#L1266-L1308) (`SCAN_INPUT`)
  - [runner_phase_metrics.cpp](../tile_compile_cpp/apps/runner_phase_metrics.cpp#L80-L112), [Zeilen 164–435](../tile_compile_cpp/apps/runner_phase_metrics.cpp#L164-L435) (`NORMALIZATION`), [Zeilen 499–605](../tile_compile_cpp/apps/runner_phase_metrics.cpp#L499-L605) (`GLOBAL_METRICS`)
- **Ist-Zustand (vier verlustfrei eliminierbare Redundanzen):**
  1. **Serielles `sha256_file` + dreifaches serielles CFITSIO-Header-Parsing:** `make_run_provenance` liest alle $N$ Dateien auf 1 Thread für SHA-256 und öffnet alle $N$ FITS-Header; `SCAN_INPUT` öffnet alle $N$ FITS-Header erneut für `width/height`; `NORMALIZATION` öffnet alle $N$ FITS-Header ein drittes Mal für `EXPTIME`.
  2. **Serielles Zwischenschreiben von `outputs/calibrated/cal_*.fit`:** Bei aktiver Kalibrierung liest `run_scan_input_calibration` alle $N$ Rohframes auf 1 Thread, wendet Bias/Dark/Flat an und schreibt $N$ neue FITS-Dateien auf Disk, die unmittelbar danach in `NORMALIZATION` wieder eingelesen und als `<fi>.raw` ein zweites Mal geschrieben werden.
  3. **Bedingungsloses Befüllen von `shared_samples` in `NORMALIZATION`:** Im OSC-Pfad ([runner_phase_metrics.cpp](../tile_compile_cpp/apps/runner_phase_metrics.cpp#L227-L242)) reserviert jeder Worker `shared_samples` für `pixel_count` Floats und führt für jedes Hintergrundpixel `shared_samples.push_back(v)` aus — obwohl `per_channel_norm` standardmäßig `true` ist (`cfg.normalization.per_channel`) und `shared_samples` in Zeile 304–314 dann komplett ignoriert wird.
  4. **Kompletter Disk-Reload aller $N$ Frames in `GLOBAL_METRICS`:** Direkt nachdem `NORMALIZATION` `img` normalisiert und nach `cache/normalized_frames/<i>.raw` geschrieben hat, verwirft der Worker `img` aus dem RAM, und die unmittelbar folgende Schleife `global_metrics_worker` lädt alle $N$ `.raw`-Dateien wieder komplett von Disk (`mmap` + `memcpy`), um `calculate_frame_metrics(img)` und `measure_frame_stars(img, 0)` auszuführen.
- **Verlustfreie Abkürzung:**
  1. **Einmaliger paralleler Metadaten- & Provenance-Scan:** `sha256_file` parallelisieren (Einträge in Indexreihenfolge) und die beim ersten Header-Read gelesenen Felder (`width`, `height`, `naxis`, `EXPTIME`, `GAIN`, `CCD-TEMP`, `BAYERPAT`, `acquisition_metadata`) in einem `std::vector<FrameHeaderInfo>` für `SCAN_INPUT`, Dark-Matching und `NORMALIZATION` wiederverwenden. `io` hat keine CFITSIO-Sperre, aber die `NORMALIZATION`-Worker lesen FITS bereits parallel; das ist also kein neues Risiko. Die Provenance muss vor `run_start` vollständig sein (`runner_pipeline.cpp:1014-1050`, der Manifest-Hash geht ins Event und später in `source_identity_hash`): parallelisieren ja, aufschieben nein. Ein paralleler `SCAN_INPUT` muss den kleinsten fehlerhaften Index melden, damit die Fehlermeldung gleich bleibt.
  2. ~~**In-Memory-Kalibrierung im Normalisierungs-Worker**~~ — **in dieser Form nicht bit-identisch, gestrichen.** Die Pixel wären zwar gleich (Float32-Roundtrip exakt, BZERO/BSCALE/ROWORDER werden nicht kopiert), aber nach der Kalibrierung gilt `frames = calibrated_frames` (`runner_pipeline.cpp:1447`), und spätere Phasen hängen an diesen Pfaden: Die Zeitsegmentierung liest Zeitstempel aus den Dateinamen (`parse_frame_timestamp_seconds`, `runner_phase_registration.cpp:158`, `:1028`, Schwelle 80 % bei `:1051`) — mit den Originalnamen änderten sich Segmente und Anker. Die ASTAP-Rettung übergibt `frames[fi]` als FITS-Pfad an den Solver (`:3559-3563`); ohne `cal_*.fit` würde sie scheitern oder unkalibrierte Pixel lösen. Auch `frame_name` in den Registrierungsartefakten (`:2888`) ändert sich. Möglich wäre nur eine Variante, die diese Pfadabhängigkeiten ausdrücklich klärt (und damit ein bewusst geändertes Ergebnis). Siehe auch Nebenbefund 7.1.
  3. **`if (!per_channel_norm)`-Guard um `shared_samples`** in [runner_phase_metrics.cpp](../tile_compile_cpp/apps/runner_phase_metrics.cpp#L227-L242): `per_channel` ist standardmäßig `true` (`configuration.hpp:56`), `shared_samples` wird nur im `else`-Zweig gelesen (`:304-314`). Die Allokation passiert nur einmal pro Worker (Kapazität bleibt erhalten); gespart werden die rund $P_s$ `push_back` pro Frame.
  4. **Fusion von `NORMALIZATION` + `GLOBAL_METRICS`:** Solange das normalisierte `Matrix2Df img` im Worker im RAM liegt, werden `store_normalized(i, img)`, `build_registration_proxy(img)`, `calculate_frame_metrics(img)` und `measure_frame_stars(img, 0)` direkt hintereinander im selben Worker-Task berechnet. Die nachträgliche `wfwhm`-Normierung auf `ref_star_count` ([Zeilen 608–619](../tile_compile_cpp/apps/runner_phase_metrics.cpp#L608-L619)) und `calculate_global_weights_with_stars` laufen unverändert nach dem `join()`. Beide Phasen berechnen ihre Worker-Zahl gleich (`compute_adaptive_worker_count(..., MixedIo)`, `:396`, `:509`), das OpenCV-Thread-Limit bleibt also gleich. `measure_frame_stars` braucht das volle Bild (31×31-Blur, `goodFeaturesToTrack`, Patches in voller Auflösung). **Risiko:** Der Spitzen-RAM pro Worker steigt von etwa 3–4 $P_s$ auf etwa 5–6 $P_s$ Floats (Sample-Puffer plus Blur/Residuum), was der Budgetplan nicht einrechnet.
- **Ersparnis:** Eliminiert $2N$ FITS-Header-Opens, $N$ `.raw`-Reloads (memcpy aus dem Page-Cache, da die Dateien gerade geschrieben wurden; $8{,}3\text{ GB}$ memcpy bei $250 \times 4\text{K}$) und parallelisiert SHA-256 — **bit-identisch für 1, 3, 4**. Der Kalibrierungs-I/O von Punkt 2 bleibt.
- **Bewertung:** Punkte 1, 3, 4 richtig, Nutzen klein (SHA-256 ist auf einer HDD I/O-gebunden, die Reloads kommen aus dem Page-Cache). Punkt 2 falsch eingestuft.
- **Umgesetzt (2026-12-09), nur Punkt 3:** `reset_samples(shared_samples, …)` und `shared_samples.push_back(v)` laufen nur noch bei `!per_channel_norm`; `per_channel_norm` hängt nur an Farbmodus und Konfiguration und ist für den ganzen Lauf gleich. Der Puffer wird weiterhin nur im `else`-Zweig gelesen, das Ergebnis ist unverändert. Einen Test, der `NORMALIZATION` mit `per_channel = false` fährt, gibt es nicht; die Änderung ist durch Lesen des Datenflusses abgesichert.

---

### A4. À-Trous-Wavelet-Abkürzung in `MULTIBAND`: Weglassen ungenutzter Zerlegungsstufen für `Fine`, `Medium` und `Uniform`

- **Code-Stellen:**
  - [multiband_fusion.cpp](../tile_compile_cpp/src/reconstruction/multiband_fusion.cpp#L28-L32) (`band_source`), [Zeilen 125–155](../tile_compile_cpp/src/reconstruction/multiband_fusion.cpp#L125-L155) (`fuse_multiband_channel`), [Zeilen 173–182](../tile_compile_cpp/src/reconstruction/multiband_fusion.cpp#L173-L182) (`decompose_channels`), [Zeilen 238–282](../tile_compile_cpp/src/reconstruction/multiband_fusion.cpp#L238-L282) (`fuse_multiband`)
  - [atrous_decomposition.cpp](../tile_compile_cpp/src/reconstruction/atrous_decomposition.cpp#L85-L154)
- **Ist-Zustand:**
  - In jedem Fusions-Streifen ruft `fuse_multiband` für alle 4 Profile `decompose_channels(..., L)` mit der vollen Stufenanzahl $L$ (typisch $L=3$ oder $L=4$) über alle Kanäle auf ($4 \cdot 3 \cdot L$ maskierte 2D-Double-Faltungen bei OSC).
  - Die exakte Datenflussprüfung von `fuse_multiband` und `fuse_multiband_channel` zeigt jedoch:
    - **`Fine` (`fine_dec`)** wird ausschließlich bei $j = 1$ (`bands[0]`) in `luma_band` (Zeile 252) und `fuse_multiband_channel` (Zeile 147) gelesen. Die Stufen $j = 2 \dots L$ sowie `fine_dec.coarse` werden **nirgendwo gelesen**.
    - **`Medium` (`medium_dec`)** wird ausschließlich bei $j = 2$ (`bands[1]`) gelesen. Die Stufen $j = 3 \dots L$, `medium_dec.coarse` sowie der `float`-Vektor `medium_dec.bands[0].detail` werden **nirgendwo gelesen**.
    - **`Uniform` (`uniform_dec`)** liefert in Zeile 128/134 ausschließlich `du.coarse` und `du.coarse_support` ($C_{U,L}$). Kein einziges Detailband `du.bands[0..L-1]` (`detail` + `support`) wird je gelesen (`compute_adaptive_alpha` arbeitet auf den unzerlegten `ProfilePlane`-Werten, nicht auf `uniform_dec`).
    - Nur **`Raw` (`raw_dec`)** benötigt tatsächlich alle Detailbänder `bands[0..L-1]` sowie `coarse_support` (der Wert `dr.coarse` selbst wird nie gelesen).
    - Energy-Guard und Alpha-Glättung laufen nur für $j = 1, 2$ (`multiband_fusion.cpp:246-265`); `compute_adaptive_alpha` liest keine Zerlegung (`adaptive_alpha.cpp:64-100`). `atrous_reconstruction_max_error` hat keinen Aufrufer in `src/` oder `apps/`.
- **Verlustfreie Abkürzung:**
  - `fine_dec` nur mit `levels = 1` zerlegen (ohne `coarse`-Kopie).
  - `medium_dec` nur mit `levels = 2` zerlegen (und `bands[0].detail`-Speicherung überspringen, da für Stufe 2 nur `c_prev`/`m_prev` aus Stufe 1 benötigt wird).
  - Für `uniform_dec` eine `atrous_decompose_coarse_only(..., L)`-Variante nutzen, die nur die Iteration $C_0 \to C_L$ und `coarse_support` berechnet. **Das spart keine Faltung** (die $L$ Glättungsschritte bleiben nötig), nur die Allokation und das Beschreiben der Detail- und Support-Vektoren.
  - **Voraussetzung, die bisher fehlte:** Die Validierung in `fuse_multiband_channel` verlangt für `du`, `dr`, `df` `levels == L`, `bands.size() == L` und `coarse.size() == n` (`multiband_fusion.cpp:90-94`), für `dm` `levels == L` und `bands.size() == L` (`:95-98`); der Header-Vertrag (`multiband_fusion.hpp:76`) sagt ebenfalls volles $L$. Beides profilspezifisch anpassen. Für jede gelesene Ebene sind Geometrie, Länge und Support vor dem Pixelzugriff zu prüfen.
- **Ersparnis:** Reduziert die Faltungsstufen in `MULTIBAND` um **25 % bei $L=3$** (Standard; $9$ statt $12$: Raw 3 + Uniform 3 + Fine 1 + Medium 2) bzw. **31,25 % bei $L=4$** ($11$ statt $16$), bei $L=2$ um 12,5 %, bei $L=1$ gar nicht. Die gesamte Einsparung kommt aus dem Kürzen von Fine und Medium. Rund die Hälfte der `AtrousBand`-Allokationen entfällt (bei $L=3$ 6 von 12). Stufe $j$ liest nur `c_prev`/`m_prev` aus Stufe $j-1$ (`atrous_decomposition.cpp:119-143`), die Faltung ist ein Gather mit fester Tap-Reihenfolge (`:31-65`): **bit-identisch**. Auf die ganze Phase bezogen ist der Gewinn kleiner, da Store-Lesen, SHA-256, Luma, Guard, Glättung und Konvertierung bleiben.
- **Bewertung:** Richtig. Nach A2 der lohnendste rein lokale Eingriff.
- **Umgesetzt (2026-12-09):** `atrous_decompose` hat eine Überladung mit `AtrousKeep` (ab welcher Stufe Detailbänder gespeichert werden, ob `coarse` gespeichert wird); gerechnet werden weiter alle Stufen bis `levels`, nur die Speicherungen entfallen. `fuse_multiband` und die `ProfilePlane`-Überladung von `fuse_multiband_channel` zerlegen Fine mit `levels = 1` ohne `coarse`, Medium mit `levels = 2` ohne Band 1 und `coarse`, Uniform ohne Detailbänder. Die Validierung prüft je Profil genau das Gelesene (Uniform: `levels == L`, `coarse` und `coarse_support`; Raw: `levels == L`, alle Bänder, `coarse_support`; Fine: Band 1; Medium bei $L \ge 2$: Band 2, je mit Stufe, Länge und Support), der Header-Vertrag ist angepasst; volle Zerlegungen bleiben gültig. Nachweis: Ein Fingerabdruck (FNV über Werte, Supports und `alpha_final`) von `fuse_multiband` und `fuse_multiband_streamed` für $L = 1 \dots 4$, MONO und OSC, mit Löchern in allen Profilen war vor und nach der Änderung gleich. Bleibende Tests: Die gekürzte Zerlegung ist feldweise bitgleich zur vollen (`tests/test_atrous_decomposition.cpp`), die Kanalfusion über gekürzte und volle Zerlegungen ist bitgleich, und die neue Validierung lehnt jede fehlende gelesene Ebene ab (`tests/test_multiband_fusion.cpp`). Gemessen 2026-12-09 auf IC434a (Stufe 0): `MULTIBAND` 396 → 343 CPU-s (−13,5 %), Ergebnisse identisch.

---

### A5. `MULTIBAND` Store-Verkehr um ~30 % senken: `robust_state` in `ForwardDrizzleV2ProfileResult` mitführen

- **Code-Stellen:**
  - [source_quality_artifact.cpp](../tile_compile_cpp/src/reconstruction/source_quality_artifact.cpp#L531-L651) (`band_robust_states`, `apply_fallback_veto`)
  - [forward_drizzle_v2.hpp](../tile_compile_cpp/include/tile_compile/reconstruction/forward_drizzle_v2.hpp), [forward_drizzle_v2_store.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_store.cpp)
- **Ist-Zustand:**
  - Für jedes Band schreibt `FORWARD_DRIZZLE` v2 zwei Dateien: `band-XXXX.bin` (`ForwardDrizzleV2PixelResult`, **64 B** pro Pixel/Kanal) und `band-XXXX.profiles.bin` (`ForwardDrizzleV2ProfileResult`, **80 B** pro Pixel/Kanal).
  - In `MULTIBAND` wird `band-XXXX.profiles.bin` für die eigentliche Fusion gelesen, **zusätzlich** wird aber — nur bei aktivem Fallback-Veto, also `frame_count >= min_clip_contributors` (`source_quality_artifact.cpp:551-552`, `:597-599`) — über `read_forward_drizzle_v2_band` die komplette `band-XXXX.bin` von Disk eingelesen und geparst, einzig um das 1-Byte-Feld `recs[i].robust_state` auf `too_few_candidates_fallback` / `too_few_groups_fallback` zu prüfen (die übrigen 63 Bytes jedes Records werden sofort verworfen). Das bläht das Lesevolumen in `MULTIBAND` von 80 B auf **144 B pro Pixel und Kanal** (+80 %) auf und erzwingt einen zusätzlichen Transientspeicher-Term `one_band_pixel_result_bytes` im Memory-Plan ([source_quality_artifact.cpp](../tile_compile_cpp/src/reconstruction/source_quality_artifact.cpp#L440-L445)).
- **Verlustfreie Abkürzung:**
  - `robust_state` (1 Byte) im Padding von `ForwardDrizzleV2ProfileResult` speichern: Der Record hat 77 B Nutzdaten + 3 B Tail-Padding = 80 B (`forward_drizzle_v2.hpp:428-447`; für diesen Typ fehlt ein `static_assert`, anders als für `PixelResult`, `forward_drizzle_v2_store.cpp:42`). Das Padding wird für den Content-Hash bewusst genullt (`zero_padding`, `forward_drizzle_v2_cpu.cpp:496-530`). Anzupassen sind daher `zero_padding`, das Finalize auf CPU und CUDA (`forward_drizzle_cuda_device.cu:1581`, `:1761`) und die Prüfungen `schema_version != 1` (`forward_drizzle_v2_store.cpp:658`, `:692`), mit Schema-Version-Bump.
  - Der Veto-Reader für `band-XXXX.bin` entfällt. Die Store-Inspektion liest die Datei weiterhin zur Integritätsprüfung.
- **Ersparnis:** Die bisherige Rechnung 144 → 80 B (−44,4 %) übersah die SHA-256-Pässe: `inspect_forward_drizzle_v2_store` hasht beide Dateien jedes Bandes komplett (`forward_drizzle_v2_store.cpp:299`, `:314`), und jeder Reader hasht seine Datei vor dem Lesen erneut (`:649`, `:683`). Pro Pixel und Kanal sind das bei aktivem Veto 144 + 160 + 128 = **432 B**; A5 spart 128 B, also **etwa 30 %**. Die 44 % erreicht man nur, wenn auch `inspect` `band-XXXX.bin` nicht mehr hasht — das ist aber der gemeinsame fail-closed-Vertrag, den auch der Driver nutzt (`forward_drizzle_v2_driver.cpp:134`). Da der Hash-Pass den Page-Cache vorwärmt, ist die Einsparung überwiegend SHA-256-CPU und memcpy, nicht Disk. Veto-Verhalten **bit-identisch**.
- **Bewertung:** Fakten richtig, Nutzen überschätzt; Eingriff in ein On-Disk-Schema.

---

### A6. Eliminierung redundanter FITS-Kopien und unnötiger Disk-Roundtrips ab `MULTIBAND` bis `DOWNSTREAM`

- **Code-Stellen:**
  - [source_quality_artifact.cpp](../tile_compile_cpp/src/reconstruction/source_quality_artifact.cpp#L478-L508), [Zeilen 697–796](../tile_compile_cpp/src/reconstruction/source_quality_artifact.cpp#L697-L796)
  - [runner_forward_drizzle.cpp](../tile_compile_cpp/apps/runner_forward_drizzle.cpp#L1067-L1086), [Zeilen 1353–1388](../tile_compile_cpp/apps/runner_forward_drizzle.cpp#L1353-L1388)
  - [runner_forward_output.cpp](../tile_compile_cpp/apps/runner_forward_output.cpp#L54-L73), [Zeilen 154–173](../tile_compile_cpp/apps/runner_forward_output.cpp#L154-L173)
  - [runner_downstream.cpp](../tile_compile_cpp/apps/runner_downstream.cpp#L281-L306), [Zeilen 931–936](../tile_compile_cpp/apps/runner_downstream.cpp#L931-L936), [Zeilen 1529–1540](../tile_compile_cpp/apps/runner_downstream.cpp#L1529-L1540)
- **Ist-Zustand (fünf konkrete Datei-/Reload-Redundanzen):**
  1. **`MULTIBAND`-Spooling für `multiband` trotz Vollbild-Residenz im RAM:** `fuse_multiband_v2_store_to_image` hält `out[0..2]` bereits vollständig im RAM (für `artifacts/reconstruction_multiband.fits` in Zeile 795), schreibt exakt dieselben Zeilen aber zusätzlich als `multiband_{0..2}.f32` in den Disk-Spool (Zeile 708) und liest sie bei Auswahl von `drizzle_multiband` in `emit_set("reconstructed", "multiband")` wieder von Disk zurück, um `outputs/reconstructed_{R,G,B}.fit` zu schreiben.
  2. **Physische Vollkopie `stacked_rgb_solve.fits`:** In [runner_forward_output.cpp:158](../tile_compile_cpp/apps/runner_forward_output.cpp#L158) wird `stacked_rgb.fits` per `fs::copy_file` physisch nach `stacked_rgb_solve.fits` dupliziert ($3 \cdot P_c \cdot 4\text{ B}$, bei 4K-Canvas ~100 MB; laut Kommentar bewusst „kopieren statt zweimal kodieren“). In [runner_downstream.cpp:478-483](../tile_compile_cpp/apps/runner_downstream.cpp#L478-L483) wird ASTAP mit `-f <rgb_path> -d <data> -r N -wcs -o /tmp/tile_compile_astap_...` aufgerufen (ohne `-update`) und modifiziert die Eingabedatei nicht. **Aber:** Die Datei ist die eigentliche Eingabe des Downstream-Teils (`rgb_path = stacked_rgb_solve_path`, `:281`; `read_fits_rgb`, `:297`), Resume sucht `stacked_rgb_solve.wcs` daneben (`:395-398`), und sie hat Leser: mit Fallback auf `stacked_rgb.fits` `web_backend_cpp/src/services/bge_preview_service.cpp:67-68`, `web_backend_cpp/src/routes/ai_routes.cpp:1040`, `runner_forward_drizzle.cpp:1490`; **ohne** Fallback `scripts/pcc_diagnostics.py:123-128` und `scripts/optimize_bge_iterative.sh:17`; dazu `web_frontend_v3/js/components/run-image-preview.js:34` und die Doku (`gui3_user_guide_*`, `process_flow/resume_dependencies_*`).
  3. **Zwei identische lineare BGE-RGB-FITS-Dateien:** Bei erfolgreichem BGE schreibt [runner_downstream.cpp:932-935](../tile_compile_cpp/apps/runner_downstream.cpp#L932-L935) zuerst `write_linear_rgb_snapshot(stacked_rgb_bge_linear.fits, ...)` (ruft `write_stretched_rgb_snapshot(..., /*apply_stretch=*/false)`) und unmittelbar danach `write_stretched_rgb_snapshot(stacked_rgb_bge.fits, ..., /*apply_stretch=*/false)`. Beide Aufrufe (derselbe Lambda, `:704-731`, mit identischen Argumenten) laden jeweils `canvas_mask.fits` und `common_overlap_mask.fits` frisch von Disk und schreiben zwei byte-gleiche ungestretchte Float32-RGB-Cubes (der Writer schreibt weder DATE noch CHECKSUM). Leser: `stacked_rgb_bge_linear.fits` von PCC-Resume (`:1529-1546`) und `scripts/pcc_diagnostics.py:124`; `stacked_rgb_bge.fits` von `web_backend_cpp/src/routes/runs_routes.cpp:59` (Lern-Vorschau) und als Fallback in `pcc_diagnostics.py`; `pi_routes.cpp:1354` und `run-image-preview.js:33` treffen beide Namen über den Teilstring `stacked_rgb_bge`.
  4. **Unnötiger Disk-Reload beim In-Memory-Fall-Through `BGE -> PCC`:** Im normalen Komplettlauf fällt `run_rgb_downstream` nach `BGE` (wo `rgb.R/G/B` bereits im RAM aktualisiert wurde, Zeile 832–834) direkt mit `phase_l = "pcc"` (`:1411`) in den PCC-Block weiter. Dort prüft Zeile 1529–1535 `if (have_bge_linear) { rgb = io::read_fits_rgb(stacked_rgb_bge_linear_path); }` **ohne zu prüfen, ob BGE gerade im selben Aufruf gelaufen ist**, und liest das soeben geschriebene FITS komplett wieder von Disk ein. Geprüft: Der Inhalt ist mit dem RAM-Stand identisch — die Datei ist `canvas_mask(rgb)`, und alle erfolgreichen BGE-Pfade setzen dieselbe Maske bereits auf `rgb` (`background_extraction.cpp:3937`, `:3993`, `:4793`; `autobge.cpp:1616`); doppeltes Maskieren ändert nichts, der Float32-Roundtrip ist exakt, NaN bleibt NaN. Denoise ist im Fall-Through schon vor BGE gelaufen, das Delta wird nicht erneut geladen; die WCS-Keys bekommt `out_hdr` ohnehin über `inject_wcs_keywords`.
  5. **Erneute Disk-Reads zwischen `MULTIBAND -> STACKING -> DOWNSTREAM -> post_run_star_shape`:** Jede dieser Grenzen übergibt das RGB-Bild ausschließlich über FITS-Dateien statt das bereits im Speicher liegende `RGBImage` im laufenden Prozess mitzugeben (während die FITS-Artefakte für Resume weiterhin geschrieben werden). `STACKING` ist dabei kein Durchreichen: Es wendet `plane * scale + background` an und leitet die Masken ab (`runner_forward_output.cpp:61-66`).
- **Verlustfreie Abkürzung:**
  - Zu 1: `out` ist lokal in `fuse_multiband_v2_store_to_image` und wird beim Rücksprung freigegeben; der Gewinner wird erst danach im Runner gewählt (~`runner_forward_drizzle.cpp:1040`). Den `multiband`-Spool kann man also nicht vorab weglassen. Nötig ist eine API-Änderung, damit `out` den Aufruf überlebt (der Memory-Plan rechnet `final_image_bytes` bereits zusammen mit `candidate_luma_bytes`, `source_quality_artifact.cpp:322-344`). Einfacher: beim Export `reconstruction_multiband.fits` statt des Spools lesen — spart nur das Spool-Schreiben. Bei `diagnostics.level == "full"` wird `multiband` ohnehin ausgegeben.
  - Zu 2: `stacked_rgb_solve.fits` **nicht löschen** (zwei Skripte ohne Fallback brächen), sondern per Hardlink (`fs::create_hard_link` mit Copy-Fallback) erzeugen. Das ist sicher, weil alle Schreiber atomar per Rename ersetzen.
  - Zu 3: In `BGE` die Masken einmal laden und `stacked_rgb_bge.fits` per Hardlink auf `stacked_rgb_bge_linear.fits` erzeugen statt doppelter CFITSIO-Serialisierung.
  - Zu 4: In `PCC` den Reload nur ausführen, wenn `BGE` **nicht** bereits im selben `run_rgb_downstream`-Aufruf gelaufen ist (`!bge_ran_in_process`). Ein fehlgeschlagenes BGE löscht seine Dateien (`:937-940`), ein veralteter Stand kann also nicht gelesen werden.
  - Zu 5: Optionales In-Memory-Durchreichen für frische Komplettläufe, mit den von `STACKING` transformierten Ebenen (alle Persistenzdateien für `resume-reconstruction` bleiben erhalten).
- **Ersparnis:** Je ein Schreib- und/oder Lesevorgang von 3 Ebenen (~100 MB bei 4K) pro Punkt; die Kopie in Punkt 2 läuft bereits kernelseitig (`copy_file_range`/`sendfile`). Klein gegenüber der Rechenzeit.
- **Bewertung:** Punkte 2–5 sachlich richtig, Punkt 1 braucht eine API-Änderung. Nutzen klein. Punkte 3 und 4 sind risikoarm und können früh umgesetzt werden.
- **Gemessen, zurückgestellt (2026-12-09):** Auf IC434a (Messung von Stufe 1) brauchen ASTROMETRY 9 s, BGE 21 s, PCC 126 s und STACKING 1 s Wandzeit von 1980 s. Jeder Punkt spart einen Schreib- oder Lesevorgang von etwa 100 MB, deutlich unter 1 % der Laufzeit, und jeder braucht zur Prüfung einen Resume-Vergleich. Punkt 4 ist zudem nicht nur ein Reload: `io::read_fits_rgb` ersetzt auch `rgb.header`, aus dem der Header der PCC-Ausgabe (`out_hdr`) entsteht; ohne Reload könnte sich dieser Header ändern. A6 wird deshalb nicht umgesetzt, solange kein Profil I/O in diesen Phasen als relevant ausweist. Auffällig ist dagegen PCC selbst: 126 s Wandzeit bei 125 CPU-s, also seriell.

---

### A7. `HYPERMETRIC_STRETCH`: Reine Parameter-Ableitung auf der Pre-Denoise-Referenz ohne Vollbild-Stretch

- **Code-Stellen:**
  - [runner_downstream.cpp](../tile_compile_cpp/apps/runner_downstream.cpp#L1127-L1147)
  - [hypermetric_stretch.hpp](../tile_compile_cpp/include/tile_compile/image/hypermetric_stretch.hpp), [hypermetric_stretch.cpp](../tile_compile_cpp/src/image/hypermetric_stretch.cpp)
- **Ist-Zustand:**
  - Ist `hypermetric_stretch.params_from_pre_denoise` aktiv (Standard `true`, `configuration.hpp:672`; wirksam aber nur, wenn ein Denoise-Pass konfiguriert ist, `runner_downstream.cpp:997-1001` — Chroma-Denoise ist standardmäßig aus), kopiert `run_hms_phase` alle drei Vollbild-Matrizen (`Matrix2Df ref_R = pcc_predenoise_R, ref_G = ..., ref_B = ...`) und führt `run_hypermetric_stretch_rgb` vollständig inklusive nichtlinearer Pixel-für-Pixel-Transformation, Farbgrip-Mischung und Output-Skalierung aus — nur um `ref_diag.derived` und `ref_diag.output_floor_margin` auszulesen. Die gestretchten Matrizen `ref_R, ref_G, ref_B` werden beim Verlassen des `if`-Blocks verworfen.
- **Verlustfreie Abkürzung:**
  - Ein Flag `derive_only = true` in `run_hypermetric_stretch_rgb` (bzw. eine Funktion `derive_hypermetric_stretch_params`), das nach Bestimmung der abgeleiteten Parameter und des Floor-Margins zurückkehrt.
  - **Korrektur:** Eine „skalare Auswertung der monotonen Stretch-Funktion auf den Kanal-Minima“ reicht **nicht**. Im Standardmodus `ready_to_use` (`configuration.hpp:655`) werden Floors, Skala und MTF-Mittelton auf den **bereits gestreckten** Pixeln bestimmt (`hypermetric_stretch.cpp:529-720`): p20/p99, Standardabweichung und Minimum einer 500k-Stichprobe, ein Vollbild-Max-Scan (`:617-639`, nötig, weil `highlight_ceiling_percentile` standardmäßig 100 ist, `configuration.hpp:689`) und der Luma-Median nach Expansion (`:693-707`). Normierung, L, asinh-Stretch und Farbtransformation (`:1137-1218`) müssen also weiter für jedes gültige Pixel laufen. Entfallen können nur: die vollen `apply_expand`/`apply_mtf`-Pässe (für den MTF-Median genügt die Expansion der Stichprobe), `apply_local_contrast` (standardmäßig aus), 3× `soft_clip`, das Zählen der Clips und das Zurückschreiben. Da `normalize_rgb_input_inplace` in-place arbeitet, bleibt ein Scratch-Puffer oder eine Skalierung im Durchlauf nötig.
  - Exakt nur, wenn dieselben Pixelausdrücke in derselben Übersetzungseinheit wiederverwendet werden. `hypermetric_stretch.cpp` steht nicht in der `-ffp-contract=off`-Liste; auf x86 ohne `-march` gibt es keine FMA, auf aarch64 könnte eine umgebaute Schleife anders kontrahieren — die Datei dann in die Liste aufnehmen.
- **Ersparnis:** Bei aktiver Pre-Denoise-Referenz entfallen mehrere Ausgabepässe. Ihr Anteil an der gesamten HMS-Laufzeit ist ungemessen. Die drei Vollbildkopien entfallen nur bei Skalierung im Durchlauf.
- **Bewertung:** Idee tragfähig, Nutzen deutlich kleiner als ursprünglich angegeben („nahezu die halbe HMS-Zeit“ war falsch).
- **Gemessen, zurückgestellt (2026-12-09):** HYPERMETRIC_STRETCH braucht auf IC434a insgesamt 2,3 s Wandzeit (Messung von Stufe 1). A7 wird nicht umgesetzt.

---

### A8. Exakte p10-Selektion direkt aus den Band-Spools

- **Code-Stellen:**
  - [sampling_geometry.cpp](../tile_compile_cpp/src/registration/sampling_geometry.cpp#L47-L123), [Zeilen 460–466](../tile_compile_cpp/src/registration/sampling_geometry.cpp#L460-L466), [Zeilen 534–539](../tile_compile_cpp/src/registration/sampling_geometry.cpp#L534-L539), [Zeilen 680–682](../tile_compile_cpp/src/registration/sampling_geometry.cpp#L680-L682), [Zeilen 735–738](../tile_compile_cpp/src/registration/sampling_geometry.cpp#L735-L738), [Zeile 767](../tile_compile_cpp/src/registration/sampling_geometry.cpp#L767)
- **Ist-Zustand:**
  - Um für $p_{10}(n_{\text{eff}})$ keinen Vollbild-Float-Vektor ($s^2 P_c \cdot 4\text{ B}$) im RAM zu halten, legt `compute_geometric_coverage` `band_count * channels + channels` temporäre Dateien in `std::filesystem::temp_directory_path()` an (respektiert `TMPDIR`; auf Fedora ist `/tmp` ein tmpfs, der Spool liegt dort also im RAM).
  - Für jedes `analysis_common`-Pixel ruft der Worker `std::fwrite(&v, sizeof(float), 1, file)` auf (gepuffertes stdio: Kosten pro Aufruf, kein I/O pro Pixel). Danach liest `absorb()` alle Band-Dateien sequenziell wieder ein und schreibt sie erneut in die 3 Kanal-Dateien. Anschließend führt `p10()` pro Kanal bis zu zwei `select()`-Aufrufe (`lo` und `hi`, nur einer, wenn `(count-1)` durch 10 teilbar ist) mit **je 4 vollständigen Datei-Scans** (8-Bit-Radix-Pässe über alle 32 Bits) aus. Pro Wert sind das 28–44 B Verkehr; bei $s=2$ auf einem 4K-Canvas (~$10^8$ Werte über 3 Kanäle) **~2,8–4,4 GB Lese-/Schreibverkehr** für drei Skalare.
- **Verlustfreie Abkürzung:**
  - Da alle $n_{\text{eff}} \ge 0$ endliche nichtnegative IEEE-754-Floats sind, ist `std::bit_cast<uint32_t>(v)` streng monoton ordnungserhaltend (genau diese Eigenschaft nutzt `DiskQuantile` bereits). NaN, ±∞ und negative Werte wirft `add` ab (`:90`), −0 kann nicht entstehen (`w2 > 0 ? w²/w2 : 0.0f`, `:680-682`).
  - **Korrektur:** Der ursprünglich beschriebene Weg (Histogramm der oberen 16 Bit in einem Durchlauf, dann „kompakter Puffer der Trefferkandidaten“) ist **nicht exakt**: Welcher Bucket den Rang enthält, steht erst fest, wenn alle Werte da sind; für die unteren 16 Bit braucht man die Werte also ein zweites Mal (zweiter Coverage-Durchlauf, gespeicherte untere Hälften mit 2 B/Wert, oder ~1400 × 65536 Zähler ≈ 370 MB pro Kanal). Auch der Wertebereich war falsch: $n_{\text{eff}} \in \{0\} \cup [1, N]$, da $(\sum w)^2 \ge \sum w^2$ (~11 Exponenten); das ändert aber nichts an den unteren 16 Bit.
  - **Exakter Weg mit beschränktem RAM:** `absorb` streichen und direkt über die Band-Dateien selektieren (die Auswahl hängt nur von der Multimenge ab, wie der Code-Kommentar selbst sagt); 16-Bit-Ziffern statt 8-Bit; `lo` und `hi` in denselben Durchläufen auflösen; optional das Top-16-Histogramm bereits in `add` im RAM bilden, dann genügt ein gefilterter Lesedurchlauf. Verkehr **~0,8 statt ~4 GB**, bit-exakt zu `DiskQuantile`.
- **Bewertung:** Problem richtig, ursprüngliche Lösung falsch, korrigierte Lösung bringt wenig (Sekunden memcpy/Page-Cache, sofern `/tmp` tmpfs ist). Echter Gewinn ist eher der kleinere Platzbedarf, siehe Nebenbefund 7.2.
- **Umgesetzt:** Die Kanal-Spools und `absorb` entfallen. Pro Kanal selektiert `coverage_p10` beide benachbarten Ränge direkt aus den Banddateien: ein Scan über die oberen 16 Bit, ein zweiter für die unteren Bits. Liegen die Ränge in verschiedenen Buckets, genügen deren Maximum bzw. Minimum. Es gibt nur ein seriell wiederverwendetes Histogramm (65.536 Zähler), keines pro Worker. Damit fallen je Wert 4 B Schreiben und 8 B Lesen an (12 B logischer Verkehr, nicht 8 B wie bei der optionalen Histogrammbildung schon beim Schreiben). Die bisherige `double`-Interpolation bleibt erhalten. Regressionstest `[coverage-quantile]`: Vergleich mit sortierten Float-Werten einschließlich leerer Bänder, ganzzahligem Rang, Bucketwechsel und unterschiedlichen unteren Bits. Keine neue Laufzeitmessung.

---

## 4. Strukturelle Architektur- und Hardware-Optimierungen (Kategorie B: ohne Qualitätsverlust)

Diese Optimierungen sollen ebenfalls **nicht** die mathematische Semantik oder Bildqualität verändern, greifen aber tiefer in Threading, Dateilayout oder GPU-Auslastung ein. **Ausnahme nach Prüfung:** Der GPU-Teil von B4 ändert die Numerik und gehört nicht in diese Kategorie.

### B1. Asynchrones Producer/Consumer-Pipelining (Double-Buffering) & paralleler Sample-Bau in `FORWARD_DRIZZLE` v2

- **Code-Stellen:** [forward_drizzle_v2_driver.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_driver.cpp#L242-L399), [forward_drizzle_v2_production.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_production.cpp#L227-L286), [Zeilen 617–873](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_production.cpp#L617-L873)
- **Engpass (korrigiert):**
  - Die Driver-Schleife ist single-threaded: pro Frame `provider(...)` → Sink → Kernel-Aufruf (`forward_drizzle_v2_driver.cpp:242-419`).
  - **Der CUDA-Pfad ist aber bereits asynchron:** `accumulate_frame_affine_samples` kopiert in den pinned Slot `f & 1` und stellt `cudaMemcpyAsync` und die Kernel ohne Sync pro Frame ein (`forward_drizzle_cuda_device.cu:3740-3857`); der Host wartet nur auf `ev_up1` von Frame $f-2$ (`pin_slot_ready`, `:2652-2657`; Designnotizen `:2588-2598`). Provider($f+1$) auf der CPU überlappt also schon die GPU-Arbeit an Frame $f$ — ein Double-Buffer der Tiefe 2 existiert. Streng abwechselnd laufen nur das CPU-Backend, die pageable gebliebenen Pfade (dichte affine Stücke, float-σ²/Q-Ebenen) und der Fall, dass pinned Allokation scheitert.
  - **Die Telemetrie-Aussage war falsch:** `v2_upload_seconds` und `v2_kernel_seconds` sind CUDA-Event-Deltas auf der Device-Zeitleiste (`:4445-4453`), überlappen die Host-Zeit und addieren sich nicht zu `v2_phase_wall_seconds`. `build_affine_samples` (`forward_drizzle_v2_production.cpp:827`) läuft nach dem Stopp des `provider_source_seconds`-Timers (`:805-822`); die σ²-Arbeit steckt in keinem benannten Feld.
- **Optimierung:**
  1. **Prefetch-Thread (Ping-Pong-Scratch-Satz A/B):** Für CUDA verdeckt er nur noch Host-seitiges Staging-memcpy und den Prüfscan der kanonischen Reihenfolge — kleiner Gewinn. Für das CPU-Backend konkurriert er mit dem OpenMP-Team des Kernels. Einschränkungen: Scratch-Satz B muss vorab reserviert und im Hotpath-Kapazitätscheck gezählt werden (`forward_drizzle_v2_production.cpp:654-684`; der Test verlangt 0, `tests/test_runner_forward_drizzle.cpp:1023`). Bei Device-Fehler startet der Driver die ganze Phase auf der CPU mit demselben Provider neu (`forward_drizzle_v2_driver.cpp:123-134`); der Producer muss bei jedem Return und jeder Exception gejoint bzw. geleert und seine Exceptions weitergereicht werden, sonst zählen vorab geladene Frames `provider_*` und `bytes_read` doppelt (gegen eine Baseline getestet, `:1019`). Die `out.*`-Zähler und `VerifiedNormalizedSourceCache` sind nicht thread-safe und müssen bei einem Thread bleiben.
  2. **OpenMP-Parallelisierung von `forward_drizzle_v2_build_affine_samples`:** Die Funktion ist rein pro Sample (`:227-286`). Vorab die kumulativen Ausgabepositionen `span_out_offset[s]` über `active_spans` berechnen ($O(H_s)$), `resize` statt `push_back`, dann füllen mehrere Threads disjunkte Bereiche von `out_samples` (die Datei steht in der `-ffp-contract=off`-Liste $\rightarrow$ **bit-identisch**).
  3. **Optional Verlagerung der $\sigma^2$-Zentraldifferenz auf die GPU (CUDA-Pfad):** Statt auf der CPU für jedes Sample `ForwardDrizzleV2SourceSample { uint32_t sx, sy; float value, sigma2; }` (16 B/Sample) zu bauen und hochzuladen, genügen die kompakten `storage_values` (`4 B/Pixel`) + das kleine `DrizzleAffineSourceSpan`-Array auf dem Device, wo jeder CUDA-Thread seine 4 Nachbarn direkt im Shared/L1-Cache liest. Das viertelt das PCIe-Upload-Volumen für Quellpixel und entlastet die CPU vollständig von der Gradientenberechnung (unter `--fmad=false` bit-identisch zu `forward_drizzle_v2_sigma2_model`).
- **Bewertung:** Punkt 1 für CUDA großteils hinfällig, Punkte 2 und 3 sind die eigentlichen Hebel — aber nur, wenn der Lauf am Provider hängt. Das lässt sich ohne Laufzeitprofil nicht entscheiden; vorher die σ²-Zeit in ein eigenes Telemetriefeld legen und einen echten Lauf messen.

---

### B2. Gemeinsames SQM-Dateiformat und persistente File-Handles

- **Code-Stellen:** [source_quality_map_cache.cpp](../tile_compile_cpp/src/reconstruction/source_quality_map_cache.cpp#L50-L183), [Zeilen 599–688](../tile_compile_cpp/src/reconstruction/source_quality_map_cache.cpp#L599-L688), [forward_drizzle_v2_production.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_production.cpp#L835-L869)
- **Engpass:**
  - Der Writer persistiert jede berechnete Skala sowie `composite` und `artifact`. Beide archivierten Manifeste enthalten sechs Streams einschließlich `scale_2` und `scale_3`. M31 hat 3.870 Dateien für 645 Frames, IC434a 2.154 für 359 Frames. Der affine Provider fragt davon bis zu vier Streams ab. [Writer](../tile_compile_cpp/src/reconstruction/source_quality_map_cache.cpp) · [M31-Manifest](../runs/M31_F2_20261123_182507/cache/source_quality_maps/metadata.json) · [IC434a-Manifest](../runs/ic434a_20261123_203422/cache/source_quality_maps/metadata.json)
  - In `FORWARD_DRIZZLE` öffnet `read_packed_samples_into` für **jedes Band** und **jeden selektierten Frame** bei vier angeforderten und vorhandenen Streams viermal ein neues `std::ifstream`, liest viermal den 28-Byte-Header und führt pro Speicherzeile je zwei `seekg`+`read`-Aufrufe (einmal in den `uint16`-Block, einmal in den `uint8`-Veto-Block) aus. Bei $B = 20$ Bändern und 128 selektierten Frames sind das **10.240 `open()/close()`-Zyklen** und mit dem Standard-Divisor 2 grob **eine Million** `seekg`-Aufrufe. Gleiches gilt für `VerifiedNormalizedSourceCache::read_row_intervals_into` ([normalized_source_cache.cpp](../tile_compile_cpp/src/reconstruction/normalized_source_cache.cpp#L285-L298)), das `<fi>.raw` pro `(Band, Frame)` **immer** neu öffnet, nicht nur bei einem LRU-Fehltreffer: Nur `load()` → `verify_and_insert` füllt den LRU, und in Phase 9 ruft niemand `load()` auf, `resident_` bleibt leer.
- **Optimierung:**
  1. **Gebündeltes Dateiformat SQM2:** Ein versioniertes Streamverzeichnis pro Frame beschreibt Identität, Anwesenheit und Lage aller gespeicherten Werte und Veto-Daten. Der Reader kann die vom Provider angeforderten Streams gemeinsam lesen. Für die Abnahme alle vorhandenen Streams einschließlich höherer Skalen mit dem bisherigen Format vergleichen. Ausgelassene Skalen und das Resume-Verhalten alter Generationen separat prüfen.
  2. **File-Descriptor-Cache mit `pread()`:** Sowohl `VerifiedNormalizedSourceCache` als auch `SourceQualityMapCacheReader` halten geöffnete Read-Only-File-Deskriptoren (`int fd`) in einem kleinen Pool und nutzen `::pread(fd, ...)` (thread-safe ohne Seek-State und ohne wiederholte Kernel-Pfadauflösung).
- **Bewertung:** Zuerst den FD-Pool im bestehenden Format messen. Die Providerzeit umfasst Öffnen, Lesen und Aufbereitung. Für die Formatentscheidung Anzahl der Opens, gelesene Bytes, Schreibzeit und Providerzeit bei vergleichbarem Page-Cache-Zustand erfassen.

---

### B3. Parallelisierung des Post-Registration Star Refinements & $O(N)$ Spatial-Grid für Stern-Matching

- **Code-Stellen:** [runner_phase_registration.cpp](../tile_compile_cpp/apps/runner_phase_registration.cpp#L73-L126), [Zeilen 3691–3992](../tile_compile_cpp/apps/runner_phase_registration.cpp#L3691-L3992), [runner_shared.cpp](../tile_compile_cpp/apps/runner_shared.cpp#L287-L341)
- **Engpass:**
  - Während Sektion 1 der Registrierung parallelisiert ist, läuft die komplette Nachverfeinerung (`Section 6.5`: `apply_warp` auf Proxy, bis zu 3× `detect_stars_simple`, `estimate_affine_star_refinement`, `warp_frame_with_smooth_local_model`, `compute_ncc_masked`, `estimate_smooth_local_star_refinement`, `measure_registration_residuals`) **rein seriell auf 1 Thread** über alle $N$ Frames.
  - `measure_registration_residuals` (`runner_phase_registration.cpp:73-126`) prüft alle Sternpaare in $O(N_{\text{frame}} \cdot N_{\text{ref}})$ — aber mit `refinement_topk = clamp(star_topk, 40, 220)` (`:3699`) sind das höchstens ~48.000 Distanztests pro Aufruf, bis zu 3 Aufrufe pro Frame. Ihr Laufzeitanteil wurde nicht isoliert gemessen. Die zitierte Stelle `runner_shared.cpp:287-341` (`count_catalog_inliers`/`refine_similarity_transform`) gehört zum Gaia-Solve im Downstream-Teil, im Solverpfad, nicht zu dieser Schleife.
- **Optimierung:**
  - **Frame-paralleles Post-Registration-Refinement:** `ref_proxy` und `ref_stars` sind über die Schleife konstant, `global_frame_warps[fi]` und die Statistiken pro Frame werden frame-lokal beschrieben. **Die Schleife ist aber nicht strikt frame-lokal:** Jeder Frame nimmt per `make_refinement_rollback_snapshot(global_frame_warps[fi], refinement_aggregate)` einen Snapshot der **gemeinsamen** Zähler und Vektorgrößen, und `rollback_refinement_frame` setzt diese zurück (`runner_registration_refinement_state.hpp:59-110`); dazu kommen `++reg_*`-Zähler und `push_back` in `residual_medians/p90s/factors` (`:3955-3964`). Nötig sind daher Deltas pro Frame und ein umgeschriebener Rollback; ein bloßes `parallel_for_indices` genügt nicht. Die Vektoren werden nur sortiert über `residual_percentile` ausgewertet (`:4022-4030`), ein Zusammenführen in Frame-Reihenfolge ist also bit-identisch. Außerdem: `reg_timer` addiert in gemeinsame `double` (`:571-579`) — ein Data Race (nur Zeitmessung, aber UB; besteht schon in Sektion 1); `emitter.warning` im `catch` braucht einen Mutex (die Reihenfolge in `run_events.jsonl` ändert sich, die Artefakte nicht); verschachtelte OpenCV-Threads in `apply_warp` mit `ScopedOpenCvThreadLimit` begrenzen wie in Sektion 1 (`:1912`). Kein Problem sind `load_registration_proxy` (`call_once`) und RANSAC (OpenCV seedet lokal pro Aufruf; Sektion 1 läuft schon parallel).
  - **2D-Zellgitter für Nearest-Star-Suche — zurückgestellt:** Bei höchstens 220 Sternen ist kein Nutzen zu erwarten; nur aufgreifen, falls ein Profil des seriellen Blocks die Suche als nennenswerten Anteil zeigt. Hinweis: Der Abgleich ist gierig mit `ref_used`, ein Gitter müsste die Reihenfolge der Frame-Sterne und den `<`-Tie-Break exakt halten; in `refine_similarity_transform` gilt dagegen `<=` (der letzte Index gewinnt), nicht „kleinster Index“.
- **Bewertung:** Vor der Parallelisierung den seriellen Block separat messen. Aggregate, Timer und Logging müssen bei paralleler Verarbeitung konsistent bleiben.

---

### B4. GPU-/SIMD-Aktivierung in `SOURCE_QUALITY_MAPS` und `compute_source_quality_proxy_v1`

- **Code-Stellen:** [source_quality_maps.cpp](../tile_compile_cpp/src/reconstruction/source_quality_maps.cpp#L100-L104), [metrics/source_quality_map.cpp](../tile_compile_cpp/src/metrics/source_quality_map.cpp#L210-L400), [source_quality_proxy.cpp](../tile_compile_cpp/src/reconstruction/source_quality_proxy.cpp#L30-L179)
- **Engpass:**
  - `compute_source_quality_maps` übergibt fest `AccelerationBackend::cpu` an `metrics::compute_source_quality_map`, sodass vorhandene `opencv_cuda`-/OpenCL-Pfade (`accelerated_local_variance`) nie genutzt werden.
  - In `compute_source_quality_proxy_v1` wird `result.quad_green - b3_spline_blur(result.quad_green)` als eigene temporäre Matrix allokiert und danach für `median_absolute_deviation_sigma` nochmals in einen `std::vector<float>` kopiert; `b3_pass_rows`/`b3_pass_cols` klemmen pro innerem Pixel jeden der 5 Taps einzeln mit `std::clamp(x + t, 0, W - 1)`, was Auto-Vektorisierung (AVX2/AVX-512) bremst.
- **Optimierung:**
  - ~~GPU-Pfad in `compute_source_quality_maps` aktivieren~~ — **nicht verlustfrei:** Die CPU-Varianz (`compute_source_local_variance`) rechnet gleitende Fenstersummen in `double` mit exakter ganzzahliger Anzahl (`source_quality_map.cpp:~220-295`); der CUDA/OpenCL-Pfad (`:297-420`) nutzt einen float32-`boxFilter` und rekonstruiert die Anzahl als `support_fraction * area` in float, was auch die Schwellen `< 3`/`>= 3` betrifft. Die Q-Karten und damit die Drizzle-Gewichtung ändern sich. Beschleunigt würde zudem nur die lokale Varianz; die Frames laufen schon parallel über Worker (`source_quality_map_cache.cpp:764-805`). Falls gewünscht, als Kategorie C mit Qualitätsvergleich führen.
  - In `b3_pass_rows` die 2 Randpixel links/rechts separieren und die innere Schleife `x = 2 .. W - 3` ohne `std::clamp` laufen lassen. In `b3_pass_cols` hängt der Clamp nur von $y$ ab und lässt sich ohnehin aus der x-Schleife herausziehen. **Die Akkumulation muss in `double` und in derselben Tap-Reihenfolge bleiben** — ein Wechsel auf `float` ändert die Ergebnisse. Ohne `-march`-Flag gibt es nur SSE2 (2 Doubles pro Vektor); AVX2/AVX-512 sind im aktuellen Build nicht verfügbar.
  - Den Hochpass `quad_green(y, x) - blurred_col` direkt während des vertikalen B3-Passes in den `std::vector<float>` für die MAD-Schätzung schreiben (eliminiert zwei temporäre Matrizen; dieselbe float-Subtraktion, bit-identisch).
  - **Korrektur zum Paritätsvertrag:** `source_quality_cache_hash` (Schema v2, `source_quality_map_cache.cpp:392`) hasht Manifestmetadaten und pro Datei unter anderem Name und Länge (`fe.bytes`, `:226-229`), nicht den Pixelinhalt. Numerische Änderungen würden im Hash **nicht** auffallen, sondern das Ergebnis still verändern. Bit-Identität muss deshalb mit einem eigenen Inhaltsvergleich der `.bin`-Dateien geprüft werden.
- **Bewertung:** GPU-Teil gestrichen (nicht verlustfrei). SIMD-Teil bit-identisch bei `double`, Nutzen gering: Der Blur läuft einmal pro Frame auf dem viertelgroßen Quad-Green-Gitter.
- **Umgesetzt (2026-12-09), SIMD-Teil:** `b3_pass_rows` rechnet die Spalten $2 \dots W-3$ ohne Clamp, nur die je zwei Randspalten klemmen; `b3_pass_cols` wählt die fünf Quellzeilen einmal pro Ausgabezeile und läuft dann über zusammenhängenden Speicher. Jede Ausgabe ist dieselbe `double`-Summe in der Tap-Reihenfolge $-2 \dots 2$, dann `/ 16` und der float-Cast. Der Hochpass für `sigma_green` (MONO und OSC) wird im vertikalen Pass direkt in den MAD-Vektor geschrieben (`highpass_mad_sigma`), ohne die geglättete und die Hochpass-Matrix. Da der Cache-Hash den Inhalt nicht abdeckt (siehe oben), sichert ein Test die Bit-Identität direkt: `b3_spline_blur` und `sigma_green` (MONO, OSC) sind für alle Größen von $1 \times 1$ bis $17 \times 31$, mit und ohne NaN/Inf, bitgleich zur bisherigen Implementierung, die im Test als Referenz steht (`tests/test_source_quality_proxy.cpp`). Gemessen 2026-12-09 auf IC434a (Stufe 0): `SOURCE_QUALITY_MAPS` 2466 → 2278 CPU-s (−7,6 %, knapp über der Rauschgrenze von etwa ±4 %), `.bin`-Dateien inhaltlich identisch.

---

### B5. Entschärfung des globalen CUDA-Mutex in `SAMPLING_GEOMETRY`

- **Code-Stellen:** [sampling_geometry.cpp](../tile_compile_cpp/src/registration/sampling_geometry.cpp#L216-L246), [Zeilen 589–646](../tile_compile_cpp/src/registration/sampling_geometry.cpp#L589-L646), [forward_drizzle_cuda_device.cu](../tile_compile_cpp/src/reconstruction/forward_drizzle_cuda_device.cu#L65-L123)
- **Engpass:**
  - `compute_geometric_coverage` startet `workers` OpenMP-Threads über Bänder, aber jeder Thread ruft pro Frame `gather_coverage_stripe_cuda_affine` unter einem prozessweiten `static std::mutex cuda_mutex` auf (`sampling_geometry.cpp:239-240`, `:589`).
  - **Korrektur:** Es gibt **keine** Device-Allokation und **keinen** Upload pro Frame: `d_b` und das pinned `h_b` sind statisch und wachsen nur (`forward_drizzle_cuda_device.cu:2165-2205`), die Matrizen gehen als Kernel-Argumente. Die zitierten Zeilen `.cu:65-123` sind der Kernel, der Wrapper steht bei `:2140-2296`. Tatsächliche Kosten pro Frame: memset und Kernel-Start; ein D2H-Download von `out_b` über die **volle Bandbreite** (`channels * W * rows * 8` Bytes; das Frame-Fenster `fx0..fx1` wird nicht genutzt, da `target_x_begin = 0, cols = W`, `sampling_geometry.cpp:242-246`) mit `cudaStreamSynchronize` und anschließendem Host-memcpy aus pinned Memory (`.cu:2288-2294`); dazu `cudaGetDeviceCount` und `cudaMemGetInfo` (vor dem Lock) sowie ein `getenv`.
- **Optimierung:**
  - **Günstiger erster Schritt:** nur die Spalten des Frame-Fensters herunterladen und die Device-Abfrage aus dem Pfad pro Frame nehmen.
  - **Weitergehend:** Statt pro `(Band, Frame)` die `double`-Ebene `out_b` herunterzuladen und auf der CPU in `count[c]`, `w[c]`, `w2[c]` zu falten, das `affine6`/`inv6`-Array aller affinen Frames eines Bandes ($N \times 96$ Bytes) in einem Aufruf übergeben und `count`, `w`, `w2` auf der GPU in aufsteigender Frame-Reihenfolge akkumulieren. Einschränkungen: **Bit-identisch nur, wenn alle Frames des Bandes auf der GPU laufen.** Frames mit lokalem Warp und Fehlschläge von `invert_affine_2x3` fallen auf die CPU zurück (`:220-226`); in einem gemischten Band müssten deren Beiträge in Frame-Reihenfolge eingeflochten werden, weil Double-Addition nicht assoziativ ist. `sampling_geometry.cpp` steht nicht in der `-ffp-contract=off`-Liste; mit `-march=native` oder auf aarch64 könnte `w2 += src*src` kontrahiert werden — die Datei aufnehmen. Jeder Worker braucht einen eigenen Device-Workspace, da die statischen Puffer geteilt und nicht thread-safe sind. Der CPU-Footprint-Pass (`dense_footprint_touched_stripe`) läuft weiter pro Frame auf dem Host.
  - Einsparung beim Download: einmal pro Band ~20 B pro Zelle und Kanal gegenüber 8 B pro Frame-Ebene, also etwa **Faktor $N_{\text{Band}}/2{,}5$**, nicht $N$.
- **Bewertung:** Teilweise richtig; Nutzen mäßig und nur für affine Läufe mit CUDA.
- **Umgesetzt (2026-12-10), erster Schritt und Lock-Verkürzung:**
  1. `3441d369`: Der Gather rechnet und lädt nur das Spaltenfenster des Frames (`target_x_begin = fx0`, `cols = win_w`); die Geräteabfrage läuft einmal pro Prozess. Ein Zellwert hängt nicht vom Fenster ab (Gather: kanonische Reihenfolge je Zelle; Scatter: ein Tropfen je Paritätsdurchgang in fester Startreihenfolge); ein neuer Test vergleicht gefensterte Ebenen byteweise mit den Spalten der vollen Ebene, für Gather und Scatter. Im vollen Lauf auf IC434a ohne messbaren Gewinn: Die Frames sind dort fast so breit wie der Canvas. Inhalt gegen den Profillauf: 3080 Dateien identisch.
  2. Stack-Stichproben im Benchmark `bench: coverage m31-like` (48 Frames, 8 Worker) zeigten danach den Mutex als Engpass: 38 % der Worker-Proben in `futex_wait`, 22 % im CPU-Footprint-Pass, 20 % in der Faltung, etwa 10 % im Gather, davon gut die Hälfte im Host-`memcpy` aus dem gemeinsamen Pinned-Puffer — innerhalb des Locks.
  3. `561d27ca`: Jeder Worker registriert seinen `gathered`-Puffer pro Band per `cudaHostRegister`; der Download geht direkt hinein, das `memcpy` im Lock entfällt (dieselben Bytes, nur ein anderes Ziel der DMA). Benchmark 35,0 → 25,3 s. Voller Lauf auf IC434a (`3fb7e8dd`, mittlere Last 27,5 gegen 29,8): SAMPLING_GEOMETRY 375 → 243 s Wand, 851 → 787 CPU-s. Inhalt gegen den Lauf mit Schritt 1: 3078 Dateien identisch, alle Bänder, Masken und Pixel; die übrigen Abweichungen kommen von den späteren Resumes auf diesem Lauf (angehängte Denoise-Durchgänge, Generationsnamen, Zeitfelder, siehe 7.7).
  - Weiter offen: eigene Streams und Device-Puffer je Worker (ohne Mutex) und die Akkumulation auf der GPU.
- **Vergleich mit und ohne GPU (2026-12-10, `3fb7e8dd`, IC434a, 8 Kerne, mittlere Last 34,6 gegen 33,6; ohne GPU mit `CUDA_VISIBLE_DEVICES=`):**

  | Phase | mit GPU: Wand / CPU-s | ohne GPU: Wand / CPU-s |
  |---|---|---|
  | SCAN_INPUT bis REGISTRATION | 284 / 807 | 289 / 804 |
  | SAMPLING_GEOMETRY | 277 / 849 | 703 / 3722 |
  | SOURCE_QUALITY_MAPS | 627 / 2696 | 617 / 2729 |
  | FORWARD_DRIZZLE | 662 / 495 | 4009 / 14782 |
  | MULTIBAND bis HYPERMETRIC_STRETCH | 255 / 535 | 200 / 498 |
  | Gesamt | 2186 / 5598 | 5894 / 22749 |

  Die GTX 1660 Ti macht FORWARD_DRIZZLE 6,1-mal und SAMPLING_GEOMETRY 2,5-mal schneller, den ganzen Lauf 2,7-mal. Die Phasen ohne GPU-Anteil sind gleich schnell. Mit GPU entfallen jetzt 29 % der Wandzeit auf SOURCE_QUALITY_MAPS und 30 % auf FORWARD_DRIZZLE, dessen Kernel die Karte zu 96,6 % auslasten. Weitere Gewinne sind also eher auf der CPU-Seite zu holen als auf dieser Karte. Die Coverage (Spools, $n_{\text{eff}}$) ist auf beiden Wegen byte-gleich, die Drizzle-Bänder nicht, siehe 7.8.

---

## 5. Konfigurative und algorithmische Abkürzungen (Kategorie C: bewusste Trade-offs)

Im Gegensatz zu Kategorie A und B hängen diese Abkürzungen von den optischen Eigenschaften des Datensatzes oder gewünschten Resume-/Diagnose-Garantien ab:

1. **`reconstruction.drizzle.internal_scale: 1` statt `2` bei starkem Oversampling oder ungeditherten Serien:**
   - Bei starkem Oversampling oder geringer Dither-Streuung beide Skalen mit identischer Eingabesequenz und gleichem `output_scale: 1` vergleichen. Skala 2 vervierfacht die interne Zellzahl. Für die Entscheidung Coverage, PSF und Elongation an denselben Sternpositionen sowie den gewählten Kandidaten und das ausgelieferte Endbild auswerten. FWHM und Dither-Diagnostik allein erlauben keine Aussage über den Informationsgewinn.
2. **Reservoir oder Full-Frame-Schätzer anhand der effektiven Konfiguration vergleichen.**
   - Der C++-Default für `full_frame_estimator` ist `false`. Die mitgelieferte YAML aktiviert den Full-Frame-Schätzer. Die Runner-Warnung „rund 25×“ vergleicht denselben Full-Frame-Schätzer auf CPU und CUDA. Für Reservoir gegen Full-Frame auf derselben CPU ist ein eigener Vergleich von Phasenzeit, Qualität und Kandidatenauswahl erforderlich. [Runner](../tile_compile_cpp/apps/runner_forward_drizzle.cpp) · [Programmdefaults](../tile_compile_cpp/include/tile_compile/config/configuration.hpp) · [Ausgelieferte YAML](../tile_compile_cpp/tile_compile.yaml)
3. **Verwendung vorberechneter Master-Kalibrierframes (`bias_use_master`, `dark_use_master`, `flat_use_master`):**
   - Vermeidet bei wiederholten Läufen auf derselben Kamerasession das erneute Einlesen und Mitteln ganzer Kalibrierverzeichnisse während `SCAN_INPUT`.
4. **Diagnoseumfang über `reconstruction.diagnostics.level` wählen.** Der Programmdefault ist `summary`, die mitgelieferte YAML setzt `full`. Nur diese beiden Werte akzeptiert der Validator. Maßgeblich für einen Lauf ist seine effektive Konfiguration. [Validierung](../tile_compile_cpp/src/io/config.cpp)
   - Mit `summary` entfällt das Ausschreiben der zusätzlichen Kontroll-FITS (`forward_drizzle_uniform_*.fit`, `forward_drizzle_multiband_*.fit`) sowie zahlreicher Vollbild-Denoise-Schutzmasken (`artifacts/protection_mask_*.fits` in [runner_downstream.cpp](../tile_compile_cpp/apps/runner_downstream.cpp#L337-L372)).
5. **`reconstruction.delete_source_cache_after_run: true` bei knappem Massenspeicher:**
   - Entfernt `cache/normalized_frames` und `cache/source_quality_maps` unmittelbar nach Fertigstellung des Endbildes (deaktiviert dokumentiert `resume-reconstruction` ab `GLOBAL_QUALITY`/`FORWARD_DRIZZLE`, erhält aber die volle Downstream-Resume-Fähigkeit ab `ASTROMETRY`, `BGE`, `PCC` und `HYPERMETRIC_STRETCH`).

---

## 6. Umsetzungsfahrplan: Abhängigkeitsreihenfolge, Scope, Risiko, Blast Radius & Verifikation

Die Maßnahmen sind nach statischem Befund, Kopplungsrisiko und technischen Vorbedingungen geordnet (ohne Zeit- oder Aufwandsschätzungen). Gestrichen gegenüber der ersten Fassung: A3.2 (nicht bit-identisch), der GPU-Teil von B4 (nicht verlustfrei), das Sterngitter aus B3 (zurückgestellt) und der ursprüngliche In-RAM-Weg von A8 (nicht exakt).

### Stufe 0: Funktions- und Budgetfehler einplanen, Messbasis herstellen

- Vor dem Subtimer-Profil 7.4 beheben. Worker-Zeit je Thread erfassen und nach dem Join summieren. Verstrichene Phasenzeit separat ausweisen.
- 7.1 mit einer Aufnahmelücke und 7.2/7.3 an ihren Platz- bzw. Speichergrenzen als eigenständige Korrekturen prüfen.
- Archivierte Ausgangswerte vom 23. November 2026 in Sekunden je Lauf und Phase, gerundet. Beide Läufe verwendeten OSC, CUDA-v2 und den Full-Frame-Schätzer. Die Providerzeit ist ein Teilmaß innerhalb von Forward Drizzle.

| Lauf | Frames | Sampling Geometry (s) | Source Quality Maps (s) | Forward Drizzle (s) | Qualitätsdaten-Provider (s) |
|---|---:|---:|---:|---:|---:|
| M31 F2 | 645 | 310 | 720 | 610 | 165,7 |
| IC434a | 359 | 562 | 365 | 669 | 135,4 |

Beide Läufe stammen aus einem Build mit ungespeicherten Änderungen (`git_dirty`, Stand `90e78a1f`) und liefen mit Kalibrierung. M31 enthält keinen Frame mit lokalem Warp und taugt daher nicht als Messbasis für A2; dafür IC434a verwenden. Für belastbare Vorher-Werte einen Lauf mit dem aktuellen Stand wiederholen.

Lokale Laufartefakte: [M31-Phasen](../runs/M31_F2_20261123_182507/artifacts/forward_drizzle.json), [M31-Ereignisse](../runs/M31_F2_20261123_182507/logs/run_events.jsonl), [IC434a-Phasen](../runs/ic434a_20261123_203422/artifacts/forward_drizzle.json), [IC434a-Ereignisse](../runs/ic434a_20261123_203422/logs/run_events.jsonl).

**Messung Stufe 1 (2026-12-09), IC434a, 359 Frames, vorher `5b38c421` gegen nachher `78a99b38`** (A2, A4, A3.3, B4-SIMD, 7.4). Beide Builds sind sauber (`git_dirty: false`) und in eigenen Worktrees gebaut. Konfiguration ist die des archivierten Laufs. Die Läufe liefen nacheinander unter Fremdlast: transitsieve auf den Kernen 0–7, dazu zwei Python-Prozesse mit etwa 3,3 Kernen über alle Kerne verteilt. Der Runner war auf die Kerne 8–15 gepinnt (`OMP_NUM_THREADS=8` = `parallel_workers`, `nice 5`), der Page-Cache vor jedem Lauf mit Eingaben und Dark vorgewärmt. Mittlere 1-min-Last 29,4 (vorher) und 24,9 (nachher), jeweils einschließlich des Laufs selbst. Hauptmaß sind die CPU-Sekunden des Runner-Prozesses je Phase (`utime + stime` aller Threads, 2-s-Stichproben an den Phasenereignissen). Die Wandzeit ist unter dieser Last nur eingeschränkt vergleichbar.

| Phase | Wand vorher (s) | Wand nachher (s) | CPU vorher (s) | CPU nachher (s) | Δ CPU |
|---|---:|---:|---:|---:|---:|
| SAMPLING_GEOMETRY (A2) | 700 | 349 | 3825 | 861 | −77,5 % |
| SOURCE_QUALITY_MAPS (B4) | 514 | 421 | 2466 | 2278 | −7,6 % |
| MULTIBAND (A4) | 154 | 110 | 396 | 343 | −13,5 % |
| NORMALIZATION (A3.3) | 54 | 48 | 193 | 198 | +3,0 % |
| REGISTRATION (unverändert) | 157 | 155 | 513 | 528 | +2,8 % |
| FORWARD_DRIZZLE (unverändert) | 677 | 634 | 587 | 611 | +4,1 % |
| **Gesamt** | **2529** | **1980** | **8352** | **5207** | **−37,7 %** |

Die unveränderten Phasen streuen um +2 bis +4 % CPU. Das ist die Rauschgrenze dieser Messung. A3.3 liegt darunter. B4 hebt sich nur knapp ab. A2 bestätigt die Indikation aus dem archivierten Lauf deutlich. `VmHWM` 16,8 und 17,0 GiB. Inhaltlich sind beide Läufe gleich: 3082 Dateien identisch, darunter alle SQM-Streams, normalisierten Frames, `forward_drizzle_v2`-Bänder, Masken und die Pixel aller FITS-Ausgaben einschließlich `reconstruction_multiband.fits` (bei FITS nur die Datenteile verglichen). Abweichungen gibt es nur in Ressourcen- und Zeitfeldern, Build-Kennungen, aus dem Build abgeleiteten Generationsnamen sowie im Ausgabepfad und in der ASTAP-Lösezeit im Kommentar von `stacked_rgb.wcs`. Es ist ein einzelnes Laufpaar; die Streuung ist nur über die unveränderten Phasen abgeschätzt. Skripte und Protokolle liegen außerhalb des Repositorys (`~/tc-bench/2026-12-09/`: `bench.sh`, `phases.py`, `compare.py`).

**Profillauf (2026-12-09), IC434a, Stand `af6f8772`**, Bedingungen wie oben, mittlere 1-min-Last etwa 19. Gesamt 1754 s Wand, 4851 CPU-s, `VmHWM` 17,0 GiB. Die GPU-Auslastung stammt aus `nvidia-smi` einmal pro Minute (GTX 1660 Ti); sie sagt nur, dass ein Kernel lief, nicht wie gut er die SMs auslastet.

| Phase | Wand (s) | CPU (s) | Kerne im Mittel | GPU |
|---|---:|---:|---:|---|
| REGISTRATION | 115 | 462 | 4,0 | – |
| SAMPLING_GEOMETRY | 274 | 783 | 2,9 | 76–82 % |
| SOURCE_QUALITY_MAPS | 338 | 2119 | 6,3 | 1–18 % |
| FORWARD_DRIZZLE | 638 | 605 | 0,95 | 100 % durchgehend |
| MULTIBAND | 124 | 353 | 2,8 | – |
| PCC | 126 | 125 | 1,0 | – |

- **FORWARD_DRIZZLE hängt an der GPU, nicht am Host.** Die GPU ist die ganze Phase über belegt; der eine Host-Kern wartet und beliefert sie. `v2_kernel_seconds` 429 (CUDA-Events), `v2_finalize_seconds` 95, `v2_commit_seconds` 20, `v2_upload_seconds` 7,6; der Provider (`provider_quality_seconds` 127, `provider_source_seconds` 29) überlappt den Kernel. 3,05 · 10⁹ Quellsamples, 36,9 GB Qualitätsdaten hochgeladen. B1.1 und B1.2 beschleunigen nur den Host und verkürzen die Phase deshalb kaum. B1.3 (σ² auf der GPU) verlagert Arbeit auf die GPU, die schon voll ist; es lohnt nur, wenn der Upload den Kernel bremst. Der nächste Schritt ist ein Kernelprofil (`nsys`/`ncu` sind installiert), kein Umbau des Hosts.
  - **Kernelprofil (2026-12-10, `nsys`, Resume ab FORWARD_DRIZZLE auf dem Lauf `3fb7e8dd`, alle 70 Bänder neu gerechnet; die 142 Banddateien sind bytegleich zum ursprünglichen Store):** Die GPU ist 620,6 von 642,6 s belegt (96,6 %); von 22 s Lücken sind 16 s Pausen über 100 ms, vermutlich zwischen den Bändern. Kernelzeit: `k_scatter_v2_samples` 369 s (62 %, 20 396 Aufrufe, 18 ms im Mittel), `k_fold_accumulate_v2` 61 s, die Finalize-Kernel `k_finalize_v2_sfr_build`/`_reduce`/`_vote` zusammen 135 s, `k_full_seed` 30 s. Transfers sind klein (H2D 7,5 s, Memset 12,7 s, D2H 1,2 s). Der Host wartet 226 s in `cudaEventSynchronize`. B1 (Host-Seite) kann daher höchstens die 22 s Lücken holen.
  - `k_scatter_v2_samples` rechnet je Sample und überlapptem Zellfeld ein Polygon-Clipping in `double` (`d_polygon_rect_area`) und bis zu vier `double`-`atomicAdd`. Auf der GTX 1660 Ti (Turing, Consumer) läuft FP64 mit einem Bruchteil des FP32-Durchsatzes; das ist der wahrscheinliche Engpass, aber unbelegt: `ncu` meldet `ERR_NVGPUCTRPERM` (Leistungszähler nur für Administratoren, Treiberoption `NVreg_RestrictProfilingToAdminUsers=0`). Die `double`-Geometrie ist Teil des CPU/CUDA-Paritätsvertrags; eine Beschleunigung ohne andere Bytes müsste dieselben Ausdrücke in derselben Reihenfolge behalten (etwa weniger Clipping-Aufrufe für Zellen, deren Ergebnis ohnehin exakt feststeht). Vor einem Umbau die Zähler freischalten und Pipe-Auslastung und Stall-Gründe messen.
- **B3:** Der serielle Block nach der Registrierung (Section 6.5) läuft etwa 40 s auf 1,2 Kernen (CPU-Rate aus den 2-s-Stichproben), davon `local_refinement_s` 9 s. Die Subtimer: `registration_s` 70 s; über die Threads summiert `star_detection_s` 40 s und `proxy_build_s` 14 s. Frame-paralleles Refinement könnte höchstens etwa 35 s sparen, rund 2 % des Laufs.
- **SOURCE_QUALITY_MAPS (2026-12-10):** Die Phase ist keine Resume-Phase (`runner_forward_drizzle.cpp:335`). Gemessen wird daher mit `sqm_bench` (`apps/sqm_bench.cpp`, seit d773919b). Das Programm baut nur den SQM-Cache eines vorhandenen Laufs neu, und zwar mit den Argumenten des Runners in ein anderes Verzeichnis. Auf IC434a reproduziert es den Cache des Laufs `3fb7e8dd` Byte für Byte (`diff -r` leer, gleicher `source_quality_cache_hash`).
  - **Messbedingungen:** 8 Worker auf den Kernen 8–15, `nice 5`, Stack-Stichproben mit `eu-stack` einmal pro Sekunde. Die Stichproben bremsen den Prozess etwas, darum die Zeiten nur untereinander vergleichen. Die Fremdlast schwankte (1-min-Last 10 bis 27). Hauptmaß sind die CPU-Sekunden. Es ist je ein einzelner Lauf.
  - **Ausgangsstand:** Die vertikalen Durchgänge der Box-Filter (`local_mean_and_count`, `local_mean_pair_and_count`, `local_variance_linear`) liefen Spalte für Spalte über zeilenweise gespeicherte Matrizen und belegten 37 % der Rechenzeit. Die exakten Medianwahlen über ganze Bilder (`nth_element` in `robust_zscore`, `eps_scale`, `eps_noise` und den Zusammenfassungen, etwa ein Dutzend je Frame und Skala 0) belegten etwa 14 %, `memset` 4 %.
  - **Umgesetzt, Inhalt jeweils bytegleich zum Lauf:**

| Stand | Wand (s) | CPU (s) |
|---|---:|---:|
| 3fb7e8dd/da3ce439 (Ausgangsstand) | 411 | 2838 |
| 29577137: vertikale Durchgänge in Blöcken zu 256 Spalten, zeilenweise gelesen | 350 | 2336 |
| b959e6a9: exakte Radix-Auswahl der Mediane, keine doppelten Medianwahlen, keine Kopien, keine überflüssige Initialisierung | 295 | 1982 |

  - **Bitgleichheit:** Jede Spalte erhält in den Blöcken dieselben Additionen in derselben Reihenfolge. Die Radix-Auswahl liefert dieselbe Ordnungsstatistik wie `nth_element`, kann sich aber im Vorzeichen eines Null-Medians unterscheiden, wenn die Eingabe −0 enthält. Die SQM-Eingaben enthalten kein −0 (Begründung am Aufruf in `robust_zscore`), andere Aufrufer übergeben weniger als 4096 Werte und laufen weiter über `nth_element`.
  - **Tests:** Prüfsummen aller Karten, abgenommen am alten Code; die Auswahl bitweise gegen `nth_element`, einschließlich der Bedingung, dass der Puffer eine Permutation bleibt.
  - **Gesamtlauf (2026-12-10), IC434a mit GPU, `e1e81774` gegen `3fb7e8dd`:** Bedingungen wie oben (`bench.sh`, Kerne 8–15). Mittlere 1-min-Last 16,7 gegen 34,6; während des Laufs wurde ein Fremdprozess (etwa 1 Kern) beendet. Gesamt 1611 gegen 2186 s Wand, 5093 gegen 5598 CPU-s, `VmHWM` 16,7 gegen 16,9 GiB. SOURCE_QUALITY_MAPS 285 gegen 627 s Wand, 1982 gegen 2696 CPU-s (−26,5 %). Die unveränderten Phasen brauchen bei der niedrigeren Last *mehr* CPU-s (NORMALIZATION +19 %, REGISTRATION +15 %, FORWARD_DRIZZLE +23 %) bei kürzerer Wandzeit. Vermutlich warten freie OpenMP-Threads aktiv und der Host-Thread pollt in `cudaEventSynchronize`; auch die CPU-Sekunden hängen also von der Last ab. Der SQM-Gewinn ist deshalb eher unterschätzt. Inhalt: 3081 Dateien identisch, darunter der SQM-Cache, alle FD-v2-Bänder und Profile, Masken und die Pixel aller FITS-Ausgaben. Abweichungen gibt es nur in Zeit-, Ressourcen- und Buildfeldern, in Generationsnamen und in `stacked_rgb.wcs` (ASTAP-Lösezeit, Temp-Pfad). Zwischen den Läufen wurde die CUDA-Runtime von 13.5.37 auf 13.5.79 aktualisiert, ohne Einfluss auf die Bytes. Skripte und Tabellen unter `~/tc-bench/2026-12-10/` (`phases_3fb7e8dd_e1e81774.txt`, `compare_3fb7e8dd_e1e81774.txt`).
  - **Rest:** Zusammen 30 % weniger CPU in der Phase. Im Profil danach führen die Radix-Auswahl (13 %), der vertikale Durchgang von `local_mean_and_count` (10 %), `log` in `accumulate_log_psi` (6 %) und das Hochrechnen auf die Quellgeometrie (`upsample_scale_to_source`, 5 %).
  - **Nachtrag: Vollbildkopien im SQM-Writer vermieden.** Der Cache-Writer liest die hochgerechnete Skalenkarte direkt im synchronen Callback. Nur ohne Writer wird sie für das zurückgegebene Ergebnis kopiert. Die fertige Q-Karte geht per Move an das Ergebnis; seine zuvor genullte Zielebene entfällt.
  - **Isolierter A/B-Vergleich:** `sqm_bench` auf denselben 359 IC434a-Frames (`gpu-e1e81774`), vier Skalen, acht Worker auf Kernen 8–15, `nice 5`, vor jedem Lauf normalisierte Eingaben eingelesen. Vorher → nachher: Spitzen-RSS **6.004.172 → 5.713.644 KiB** (−284 MiB), CPU-Zeit (`user + sys`) **2.106,42 → 2.045,34 s**, Wandzeit **331,57 → 324,52 s**. Ein Laufpaar unter Fremdlast: weniger gemessener Spitzen-RAM, aber kein belastbarer Nachweis einer allgemeinen Beschleunigung. `diff -rq` fand bei allen **2.156 Cache-Dateien** keinen Unterschied, weder zum Vorherlauf noch zum archivierten Produktionscache. Vergleichscaches: `runs/tc-gpucpu-2026-12-10/sqm-copy-ab/{before,after}`.
- **B5:** SAMPLING_GEOMETRY nutzt im Mittel 2,9 von 8 Kernen bei 76–82 % GPU. Das passt zum globalen CUDA-Mutex: Die Worker warten aufeinander.
- **PCC** läuft vollständig seriell (126 s auf einem Kern) und ist in der Analyse nicht behandelt. Die Schrittzeiten (seit 4d63ed7a in `phase_end` als `timing_seconds`; Resume ab PCC auf diesem Lauf, 132 s): `suppress_isolated_chroma_speckles_rgb_inplace` 52 s auf dem Bild und noch einmal etwa 50 s auf dem Pre-Denoise-Zustand (`predenoise_state_s` 50,6), Chroma-Denoise 22 s, `run_pcc` 5 s, alles Übrige unter 1 s je Schritt. **Umgesetzt (2026-12-09):** Der Speckle-Filter läuft zeilenparallel (OpenMP). Jeder Pixel liest nur die Kopie des Durchgangs und schreibt nur sich selbst, die Zähler sind ganzzahlig; das Ergebnis ist daher für jede Threadzahl bitgleich, was ein Test für 1, 2, 3 und 8 Threads prüft (`tests/test_utils.cpp`). Gemessen mit einem zweiten Resume ab PCC auf demselben Lauf (8 Threads, Kerne 8–15, 1-min-Last 14 bis 26): Speckle-Filter 52,3 → 8,3 s, `predenoise_state_s` 50,6 → 8,4 s, PCC gesamt 132 → 47 s. Alle 16 geschriebenen Dateien gegen den seriellen Resume verglichen: Pixel von `pcc_{R,G,B}`, `pcc_predenoise_*`, `stacked_rgb_pcc.fits`, `stacked_rgb_hms.fits` und der vier Schutzmasken identisch, ebenso der neue Durchgang in `chroma_denoise.json`; `stacked_rgb.wcs` unterscheidet sich nur in ASTAP-Lösezeit und Temp-Pfad. Den Rest von PCC trägt der Chroma-Denoise (22 s, ebenfalls ohne OpenMP). **Chroma-Denoise geprüft (2026-12-10), zurückgestellt:** Stack-Stichproben mit `eu-stack` während eines Resumes (64 Proben in diesem Schritt) zeigen ihn vollständig auf dem Hauptthread; die übrigen 14 Threads warten im Futex, auch die OpenCV-Aufrufe (GaussianBlur, Arithmetik) laufen hier also seriell. Verteilung: etwa 27 % `nth_element` in `robust_sigma_mad`/`percentile_of` (gut 20 Medianwahlen über das ganze Bild, viele davon über `high_frequency_sigma`), etwa 23 % Gauß-Filter, etwa 12 % Freigabe großer `cv::Mat` (`munmap`), der Rest elementweise Arithmetik. Bitgleich möglich wären C1 und C2 parallel (die beiden Ebenen sind bis zum Zusammenführen unabhängig) und eine exakte parallele Auswahl statt `nth_element`; erwartet sind etwa 10 s je Lauf, unter 1 % der Laufzeit.

- **Inhalt:** Ein Laufzeitprofil eines echten Laufs pro Konfigurationsklasse (OSC affin mit CUDA, OSC mit lokalem Warp, MONO), mit Phasenzeiten, `VmHWM` und der σ²-Zeit in Phase 9 als eigenes Telemetriefeld.
- **Zweck:** Für B1, B3 und B5 entscheidet erst das Profil, ob sich der Eingriff lohnt.

### Stufe 1: A2 und lokale Abkürzungen ohne Schemaänderung
- **Inhalt:**
  - **A2** mit dem Mehrworker-Regressionstest aus Abschnitt A2. Die erwarteten Cache-Aufrufe und die numerische Parität separat prüfen.
  - **A4** mit profilspezifischer Validierung und angepasstem Header-Vertrag. Abnahme für L=1…4, MONO und OSC, einschließlich fehlendem Support.
  - **A3.3** (`if (!per_channel_norm)`-Guard um `shared_samples`).
  - **B4-SIMD-Teil** (Rand/Innen getrennt, Akkumulation in `double`, Hochpass direkt in den MAD-Vektor).
- **Betroffene Dateien:**
  - [sampling_geometry.cpp](../tile_compile_cpp/src/registration/sampling_geometry.cpp), ggf. [forward_drizzle.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle.cpp)
  - [atrous_decomposition.hpp](../tile_compile_cpp/include/tile_compile/reconstruction/atrous_decomposition.hpp), [atrous_decomposition.cpp](../tile_compile_cpp/src/reconstruction/atrous_decomposition.cpp)
  - [multiband_fusion.hpp](../tile_compile_cpp/include/tile_compile/reconstruction/multiband_fusion.hpp), [multiband_fusion.cpp](../tile_compile_cpp/src/reconstruction/multiband_fusion.cpp)
  - [runner_phase_metrics.cpp](../tile_compile_cpp/apps/runner_phase_metrics.cpp)
  - [source_quality_proxy.cpp](../tile_compile_cpp/src/reconstruction/source_quality_proxy.cpp)
- **Risiko & Blast Radius:** Niedrig; keine Änderung an JSON-/Binärschemata, Checkpoint-Hashes oder CLI/Backend-Verträgen. Bei A4 ändert sich ein Header-Vertrag (Validierung).
- **Pflicht-Verifikation:**
  - Catch2-Auswahl ab `tile_compile_cpp/`: jeden Filter zunächst mit `./build/tests --list-tests FILTER` auf Treffer prüfen und anschließend mit `./build/tests FILTER` ausführen. Tags und Muster einzeln in einfache Anführungszeichen setzen. Geprüfte Mindesttreffer im vorhandenen Binary: `[geometry-cache]` 16, `[geometry-scaling]` 3, `MONO identity warp*` 1, `atrous:*` 7, `multiband:*` 5, `b3_spline_blur*` 2 und `[forward-runner]` 16. Den neu hinzukommenden A2-Test ausdrücklich auswählen.
  - Bit-Identität der fusionierten Ausgangsebenen. Für `SOURCE_QUALITY_MAPS` reicht `source_quality_cache_hash` **nicht** (die Inhaltsbytes gehen nicht in den v2-Manifesthash ein): Die `.bin`-Dateien inhaltlich vergleichen.

---

### Stufe 2: Downstream-I/O und Star-Refinement
- **Stand 2026-12-09:** A6 und A7 nach der Messung zurückgestellt (siehe dort). Über B3 entscheidet das Subtimer-Profil von REGISTRATION (`global_registration.json`, `diag.subtimers`, seit 5a914fa1 geschrieben) aus einem Profillauf auf IC434a; derselbe Lauf liefert die Zeiten für B1. Der Profillauf ist gemessen (Stufe 0, „Profillauf“): B3 könnte höchstens etwa 35 s sparen, und FORWARD_DRIZZLE ist durch die GPU begrenzt, nicht durch den Host.
- **Voraussetzung:** Stufe 1 abgeschlossen.
- **Inhalt:**
  - **A6.3** (`stacked_rgb_bge.fits` als Hardlink, Masken einmal laden) und **A6.4** (kein PCC-Reload, wenn BGE im selben Aufruf lief).
  - **A6.2** als Hardlink (nicht löschen: `scripts/pcc_diagnostics.py` und `scripts/optimize_bge_iterative.sh` lesen die Datei ohne Fallback).
  - **A7** (Referenzdurchlauf ohne Expand/MTF/`soft_clip`/Zurückschreiben; der Max-Scan auf dem gestreckten Bild bleibt).
  - **B3** (frame-paralleles Refinement mit Deltas pro Frame, umgeschriebenem Rollback, Mutex für Warnungen, ohne Race in `reg_timer`), sofern das Profil aus Stufe 0 den seriellen Block als relevant ausweist.
  - Optional **A6.1** (API, damit `out` den Fusionsaufruf überlebt, oder Export aus `reconstruction_multiband.fits`) und **A6.5**.
- **Betroffene Dateien:**
  - [runner_downstream.cpp](../tile_compile_cpp/apps/runner_downstream.cpp), [runner_forward_output.cpp](../tile_compile_cpp/apps/runner_forward_output.cpp), [runner_phase_post_stack_output.cpp](../tile_compile_cpp/apps/runner_phase_post_stack_output.cpp)
  - [hypermetric_stretch.hpp](../tile_compile_cpp/include/tile_compile/image/hypermetric_stretch.hpp), [hypermetric_stretch.cpp](../tile_compile_cpp/src/image/hypermetric_stretch.cpp)
  - [runner_phase_registration.cpp](../tile_compile_cpp/apps/runner_phase_registration.cpp), [runner_registration_refinement_state.hpp](../tile_compile_cpp/apps/runner_registration_refinement_state.hpp)
  - optional [source_quality_artifact.cpp](../tile_compile_cpp/src/reconstruction/source_quality_artifact.cpp), [runner_forward_drizzle.cpp](../tile_compile_cpp/apps/runner_forward_drizzle.cpp)
- **Risiko & Blast Radius:** Mittel (Downstream-Resume, Registrierung). Alle dokumentierten Resume-Artefakte und Dateinamen bleiben erhalten (Hardlinks statt Löschen).
- **Pflicht-Verifikation:**
  - Build von `tile_compile_runner` **und** `tests`.
  - Geprüfte Catch2-Auswahl wie in Stufe 1, Mindesttreffer je Filter: `register_single_frame*` 1, `get_effective_chain_depth*` 2, `plan_hash*` 2, `hypermetric*` 17, `post-run star-shape*` 3 und `[forward-runner]` 16. Zusätzlich die Backend-Vertragstests ausführen.
  - Resume ab ASTROMETRY, BGE, PCC und HYPERMETRIC_STRETCH sowie frischen Durchlauf vergleichen. Pixel, Masken und Kandidatenentscheidung exakt prüfen. Für A7 mit `mode=ready_to_use` und aktiver Pre-Denoise-Referenz einen isolierten hellen Pixel sowie ein räumlich ausgedehntes Highlight prüfen, einschließlich abgeleiteter Parameter und Margin-Quelle.

---

### Stufe 3: Ingest, Proxies, Coverage
- **Voraussetzung:** Stufe 2.
- **Inhalt:**
  - **A3.1** (paralleles SHA-256 in Indexreihenfolge, ein Header-Cache; Provenance vor `run_start` vollständig; kleinster fehlerhafter Index im parallelen `SCAN_INPUT`).
  - **A3.4** (`GLOBAL_METRICS` im Normalisierungs-Worker), mit dem höheren Spitzen-RAM pro Worker im Budgetplan.
  - **A1** nur mit echtem Move/Take der Proxies; vorher und nachher den M31-Vergleich vom 2026-11-21 (`VmHWM`) wiederholen.
  - **A8** in der korrigierten Form (kein `absorb`, 16-Bit-Ziffern, `lo`/`hi` gemeinsam) zusammen mit Nebenbefund 7.2.
  - **B5** erster Schritt (Download nur des Frame-Fensters, Device-Abfrage aus dem Pfad pro Frame).
- **Betroffene Dateien:**
  - [runner_pipeline.cpp](../tile_compile_cpp/apps/runner_pipeline.cpp), [runner_phase_metrics.cpp](../tile_compile_cpp/apps/runner_phase_metrics.cpp), [runner_shared.hpp](../tile_compile_cpp/apps/runner_shared.hpp), [runner_shared.cpp](../tile_compile_cpp/apps/runner_shared.cpp), [runner_phase_registration.cpp](../tile_compile_cpp/apps/runner_phase_registration.cpp)
  - [sampling_geometry.cpp](../tile_compile_cpp/src/registration/sampling_geometry.cpp), [forward_drizzle_cuda_device.cu](../tile_compile_cpp/src/reconstruction/forward_drizzle_cuda_device.cu)
- **Risiko & Blast Radius:** Mittel (Speicherplan, Provenance-Vertrag).
- **Pflicht-Verifikation:**
  - In `run_provenance.json` die geordneten Manifest-Einträge und deren SHA-256 exakt vergleichen. `created_at`, Buildkennung und laufabhängige Pfade separat auf Gültigkeit prüfen. Normalisierungswerte, Gewichte, Warps, Masken und `channel_neff_p10` exakt vergleichen. Laufzeiten separat auswerten.
  - `VmHWM` gegen die Baseline.
  - Native CUDA-Prüfung mit und ohne `TC_COVERAGE_DISABLE_CUDA=1`. Geprüfte Filter mit je mindestens einem Treffer: `[coverage-cuda-gather]` und `SAMPLING_GEOMETRY hotspot*`. Tatsächlich gewählten Backendpfad dokumentieren.

---

### Stufe 4: `FORWARD_DRIZZLE` v2 und Store-/Cache-Formate (nur nach Profil)
- **Voraussetzung je Maßnahme:** Für B1 die Provider-/Kernelzeiten in FORWARD_DRIZZLE, für A5 den Veto-Lese- und Hashaufwand in MULTIBAND, für B2 das Schreiben in SOURCE_QUALITY_MAPS und das Lesen im Drizzle-Provider messen. Für B5 zählen die affinen CUDA-Transfers in SAMPLING_GEOMETRY. Jede Änderung anhand ihres eigenen Phasenprofils entscheiden.
- **Inhalt:**
  - **B1.2/B1.3** (paralleles `build_affine_samples`, σ² auf der GPU); B1.1 (Prefetch-Thread) nur für das CPU-Backend und nur, wenn das Profil es trägt.
  - **A5** (`robust_state` im Padding des Profil-Records, Schema-Bump).
  - **B2** (`SQM2` mit Verzeichnis aller gespeicherten Streams, FD-Pool mit `pread`).
  - **B5** weitergehend (Akkumulation auf der GPU), nur für reine GPU-Bänder oder mit eingeflochtenen CPU-Beiträgen.
- **Betroffene Dateien:**
  - [forward_drizzle_v2.hpp](../tile_compile_cpp/include/tile_compile/reconstruction/forward_drizzle_v2.hpp), [forward_drizzle_v2_driver.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_driver.cpp), [forward_drizzle_v2_production.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_production.cpp), [forward_drizzle_v2_store.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_store.cpp), [forward_drizzle_v2_cpu.cpp](../tile_compile_cpp/src/reconstruction/forward_drizzle_v2_cpu.cpp), [forward_drizzle_cuda_device.cu](../tile_compile_cpp/src/reconstruction/forward_drizzle_cuda_device.cu)
  - [normalized_source_cache.hpp](../tile_compile_cpp/include/tile_compile/reconstruction/normalized_source_cache.hpp), [normalized_source_cache.cpp](../tile_compile_cpp/src/reconstruction/normalized_source_cache.cpp)
  - [source_quality_map_cache.hpp](../tile_compile_cpp/include/tile_compile/reconstruction/source_quality_map_cache.hpp), [source_quality_map_cache.cpp](../tile_compile_cpp/src/reconstruction/source_quality_map_cache.cpp)
  - [source_quality_artifact.cpp](../tile_compile_cpp/src/reconstruction/source_quality_artifact.cpp)
- **Risiko & Blast Radius:** Mittel bis hoch (Rekonstruktionskern und On-Disk-Binärschemata).
  - Jede neue Übersetzungseinheit auf dem Drizzle-Pfad muss in die `-ffp-contract=off`-Liste in [CMakeLists.txt](../tile_compile_cpp/CMakeLists.txt#L510-L534); das gilt auch für `sampling_geometry.cpp`, sobald B5 die Summation verlagert.
  - Formatänderungen an `band-XXXX.profiles.bin` oder `SQM` müssen die jeweilige `schema_version` inkrementieren (fail-closed bei Bestands-Runs, oder der Reader liest das alte Schema weiter). Recordgröße (80 B), Feldposition und Lese-/Schreibkompatibilität von `ForwardDrizzleV2ProfileResult` gemäß 7.6 prüfen.
  - Der Hotpath-Allokationsvertrag (`v2_driver_hotpath_allocations == 0`, `v2_provider_hotpath_allocations == 0`) gilt auch mit einem zweiten Scratch-Satz; der CPU-Neustart nach Device-Fehler darf keine Zähler doppelt buchen.
- **Pflicht-Verifikation:**
  - Komplette Catch2-Testsuite inkl. `[cuda-parity]` in `test_forward_drizzle` und `test_forward_drizzle_v2` (mit nativem GPU-Zugriff), `test_source_quality_map_cache`, `test_source_quality_artifact`, `test_runner_forward_drizzle` sowie Crash-/Band-Resume- und Device-Fallback-Injektionstests (`TILE_COMPILE_FD_V2_CUDA_FAULT_AFTER_BANDS`).

---

## 7. Nebenbefunde aus der Prüfung

Diese Punkte standen nicht in der ersten Fassung; sie sind beim Prüfen der Funde aufgefallen.

### 7.1 Kalibrierte Läufe verlieren die dateinamenbasierte Lückensegmentierung
Nach der Kalibrierung gilt `frames = calibrated_frames` (`runner_pipeline.cpp:1447`). Die Zeitsegmentierung der Registrierung liest Zeitstempel aus den Dateinamen (`parse_frame_timestamp_seconds`, `runner_phase_registration.cpp:158`, `:1028`) und verlangt, dass mindestens 80 % gelingen (`:1051`). `cal_00001.fit` enthält keinen Zeitstempel. Läufe mit Kalibrierung verlieren damit stillschweigend die Erkennung von Aufnahmelücken und die darauf beruhende Ankerwahl. Abhilfe: die Zeitstempel aus den ursprünglichen Dateinamen (oder `DATE-OBS`) neben `frames` mitführen. Das ändert das Ergebnis kalibrierter Läufe und ist daher eine bewusste Korrektur, keine Optimierung. Betroffen sind nur Eingaben, deren Originalnamen einen Zeitstempel `YYYYMMDD-HHMMSS` tragen. Die beiden archivierten Läufe waren zwar kalibriert, ihre Originalnamen (`raw_M 31_10s_80_0000.fits`, `raw_IC434_15s_80_0000.fits`) enthalten aber keinen Zeitstempel; dort hätte die Segmentierung auch ohne Kalibrierung nicht gegriffen. Regressionstest mit denselben Originalaufnahmen und bekannter Aufnahmelücke jeweils mit und ohne Kalibrierung. Die erwarteten Segmentgrenzen müssen übereinstimmen, der Solver muss weiterhin kalibrierte Pixel erhalten.

### 7.2 Platz-Preflight der Coverage zählt nur eine Kopie
`disk_needed = pixels * channels * 4 + 64 MiB` (`sampling_geometry.cpp:419-424`) rechnet mit einer Kopie der $n_{\text{eff}}$-Werte. `band_q` lebt aber bis zum Rücksprung, und seine Dateien werden erst in `~AtomicOutput` gelöscht (`include/tile_compile/core/atomic_output.hpp:42-49`). Während `absorb` liegen Band- und Kanal-Spools gleichzeitig vor, in der Spitze also etwa das Doppelte. Mit der korrigierten A8 (ohne `absorb`) entfällt das; beim bisherigen Verfahren beide Generationen budgetieren. Auch bei sofortigem Löschen eines absorbierten Spools ist während des Kopierens Platz für das jeweils aktuelle Band erforderlich.

**Behoben mit A8:** Die Bänder überdecken disjunkte Canvas-Zeilen; jedes Analysepixel belegt höchstens einen Float je Kanal. Damit deckt der Preflight die maximale Nutzdatenmenge der einzigen Spool-Generation ab, zuzüglich der bisherigen Reserve von 64 MiB. Er prüft den aktuell verfügbaren Platz im Temp-Verzeichnis, reserviert ihn aber nicht.

### 7.3 Ungezählte Vollbild-Temporäre beim Schreiben von `reconstruction_multiband.fits`
Der OSC-Writer materialisiert mit `to_mat(out[0..2])` drei zusätzliche Vollbildebenen, zusammen 12 Byte je Canvas-Pixel. MONO schreibt zeilenweise. Für die Budgetprüfung das Maximum der gleichzeitig lebenden Puffer während Fusion und RGB-Export bestimmen. [Ausgabepfad](../tile_compile_cpp/src/reconstruction/source_quality_artifact.cpp)

### 7.4 Data Race in `reg_timer`
`reg_timer` addiert in gemeinsame `double`-Felder (`runner_phase_registration.cpp:571-579`) und wird in der bereits parallelen Sektion 1 benutzt. Betroffen ist nur die Zeitmessung, formal ist es aber undefiniertes Verhalten. Atomare oder pro Thread geführte Zähler beheben es.

**Umgesetzt (2026-12-09):** Die Felder von `RegistrationSubtimers` sind `std::atomic<double>`, der `ScopedTimer` addiert mit `fetch_add` (relaxed). `fits_read_s`, `proxy_build_s` und `star_detection_s` laufen in den Frame-Loadern der Registrierungs-Worker und enthalten daher die über alle Threads summierte Zeit, die die verstrichene Zeit übersteigen kann; `diag.subtimers.thread_summed` nennt diese drei Felder. Die übrigen Felder messen auf einem Thread. Die verstrichene Zeit der Phase steht weiterhin in den Phasenereignissen.

**Nachtrag (2026-12-09):** Die Subtimer erreichten `global_registration.json` bisher nie. Der T7-Block füllte `global_reg_extra["diag"]["subtimers"]` erst nach `write_global_registration_artifact`, und danach wird das Objekt nicht mehr geschrieben. Der Block steht jetzt vor dem Schreiben, die Werte stehen unter `extra.diag.subtimers`. Kein Test fährt die Registrierungsphase; sichtbar wird es im nächsten Lauf.

### 7.5 `source_quality_cache_hash` prüft keinen Inhalt
Beim SQM-v2-Manifest gehen für jeden Dateieintrag Stream, Quellindex, Name und Länge in den Hash ein. Der Hash erfasst außerdem Schema-, Geometrie-, Quellen- und Konfigurationsmetadaten. Eine Inhaltsänderung bei gleicher Dateilänge bleibt bei der Größenprüfung unentdeckt. Für B4 und B2 die Kartenwerte und Veto-Bits aller Streams vergleichen.

### 7.6 Kein `static_assert` für `ForwardDrizzleV2ProfileResult`
`ForwardDrizzleV2PixelResult` ist auf 64 B gesichert (`forward_drizzle_v2_store.cpp:42`), der 80-B-Profil-Record nicht. Da beide Records als Binärschema auf Disk liegen, sollte auch der zweite gesichert sein. Für A5 zusätzlich die Lage des neuen Feldes im Record und einen Lese-/Schreibtest samt Verhalten bei alten Generationen festlegen.

### 7.7 Resume ab FORWARD_DRIZZLE leert den Kontext des Geometrieprofils
Ein Resume ab FORWARD_DRIZZLE schreibt `artifacts/forward_drizzle_geometry_profile.json` am Ende der Phase neu (`runner_forward_drizzle.cpp:903`). Da SAMPLING_GEOMETRY dabei nicht läuft, stehen in `context` dann `canvas_width_native`, `canvas_height_native`, `internal_scale`, `prepared_frames`, `prepared_local_frames`, `resolved_chunk_rows`, `source_width` und `source_height` auf 0 (beobachtet 2026-12-10 auf IC434a, Lauf `3fb7e8dd`). Nur Diagnose, kein Einfluss auf Pixel; der Kontext sollte aber aus dem Plan kommen oder beim Resume erhalten bleiben.

### 7.8 FORWARD_DRIZZLE v2: CPU und CUDA auf echten Daten nicht bit-gleich

**Abschluss des IC434a-Vergleichs nach dem Hazen-Fix:** Die Alpha-Faktoren sind auf diesem Datensatz bitgleich, die Profilbänder als Ganzes nicht. Gegen denselben CUDA-Store waren vor dem Fix 1.552.549 Profilrecords verschieden, danach nur noch **2 von 40.058.496**. Alle 70 Pixelbänder und 68 von 70 Profilbändern stimmen byteweise überein (Header und Nutzdaten). Die beiden verbleibenden Unterschiede betragen je 1 ULP; Record-Indizes sind nullbasiert innerhalb des Bands:

| Band | Record | Feld | CPU (Float32-Bits, hex) | CUDA (Float32-Bits, hex) |
|---:|---:|---|---|---|
| 11 | 429334 | `fine.value` | `40adaa34` | `40adaa33` |
| 12 | 13598 | `fine.weight_sum` | `3fef89c4` | `3fef89c5` |

**Bild und Entscheidung:** Die FITS-Pixeldaten aller drei Kandidaten (Uniform, Raw, Multiband), von `reconstruction_multiband.fits`, den ausgelieferten `reconstructed_{R,G,B}.fit` und dem Endbild `stacked_rgb_hms.fits` sind bitgleich. Der Validierungsblock und die Auswahlbegründung sind gleich: Multiband erreicht die geforderte Median-FWHM-Verbesserung gegenüber Raw nicht; beide Backends wählen `drizzle_raw`. Die zwei Fine-Unterschiede ändern hier also auch das *nicht ausgewählte* Multiband-Bild nicht. Ihre Rechenursache wurde nicht nachgewiesen.

**Versuchsaufbau:** Archivierte CUDA-Referenz `gpu-e1e81774/20261210_204852_45696a10` unter `/media/tc_500/tc-gpucpu-2026-12-10/`. CPU-Resume ab `FORWARD_DRIZZLE` mit `CUDA_VISIBLE_DEVICES=` auf einer unabhängigen Kopie der Vordaten ohne Drizzle-Store. CPU-Build `2a0b4251` mit lokalen A8-Änderungen (Coverage lief beim Resume nicht). Beide Checkpoints: 359 teilnehmende Frames, 70 Bänder geschrieben, 0 wiederverwendet; `cpu_v2` bzw. `cuda_v2`, identische Konfigurations-, Geometrie-, Sampling-, Qualitäts- und FD-Plan-Hashes. Lokaler CPU-Lauf, Buildkennung und Vergleichsprotokolle: `tile_compile_cpp/build/ic434a-profile-parity/`.

**Chronologie vor dem Abschluss:**

Beim Vergleich mit und ohne GPU (2026-12-10, `3fb7e8dd`, IC434a, siehe B5) unterscheiden sich 64 der 70 Bänder (`band-XXXX.bin` und `.profiles.bin`) zwischen `cuda_v2` und `cpu_v2`, obwohl der Paritätsvertrag (Abschnitt 1, Punkt 1) bit-gleiche Entscheidungen verlangt. Die Coverage davor ist byte-gleich. In `forward_drizzle_raw_*` weichen 0,08 bis 0,12 % der Pixel ab (R: 8420 von 13,4 Mio.), dort aber deutlich: Median 0,72, p99 7,6, maximal 70 bei einem Pixelmedian von 3,7; 3348 Pixel um mehr als 1. Die Abweichungen liegen gehäuft an den Rändern des Feldes (oberste und unterste Zeilen, linke und rechte Spalten), also dort, wo wenige Frames beitragen. Das deutet auf gekippte Clipping- oder Veto-Entscheidungen bei kleiner Stichprobe hin, nicht auf Rundung. Nachgelagert (BGE, PCC, Denoise) unterscheiden sich dann fast alle Pixel geringfügig. Die `[cuda-parity]`-Tests laufen auf kleinen synthetischen Daten und fangen das nicht. Nächster Schritt: für ein abweichendes Pixel, etwa (152, 536) in R, die Beiträge, Gewichte und Clipping-Entscheidungen beider Backends ausgeben und vergleichen. Ergebnisse: `~/tc-bench/2026-12-09/gpucpu_compare.txt`, Läufe unter `/media/tc_500/tc-gpucpu-2026-12-10/`.

**Ursache und Korrektur (2026-12-10):** In allen 70 Bändern weichen 28473 Records ab. Feldweise verglichen sind `b` und `contributors` überall gleich, `robust_state` bis auf 9 Records. Abweichend sind `value`, `n_eff` und `confidence`. In 28417 Fällen ist `n_eff` auf CUDA höher: CUDA nimmt einen Kandidaten mehr an (Uniform-Gewicht in Stichproben im Median +0,45). Auf CUDA tragen alle abweichenden Records `primary_reservoir_pilot_full_frame`. Die Ursache liegt im Pilot-Abschluss des Full-Frame-Schätzers, wenn das Bimodal-Veto (`bimodal_veto: true`) feuert. Beide Backends frieren danach neu berechnete Grenzen ein. Die CPU (`end_pilot`) nutzte dafür einen weiteren Clip-Durchgang auf dem akzeptierten Set. Dieser verwarf dabei auch Pilotkandidaten außerhalb der neuen, engeren Grenzen. Das Device (`d_recompute_bounds`) berechnet laut Kommentar und Konfigurationsreferenz nur die Grenzen neu. Am Feldrand mit wenigen, uneinheitlichen Frames trifft das häufig zu. Korrektur: Die CPU rechnet den Durchgang auf einer Kopie und behält das akzeptierte Set. Damit bleiben die GPU-Ergebnisse unverändert, nur CPU-Läufe ändern sich. Neuer Test `bimodal veto refresh leaves the pilot's accepted set alone` (`[cuda-parity]`): Eine dritte, mildere Population (+6 neben der vetierten +16, `clip_sigma` 8) löst den Fall aus. Vor der Korrektur scheiterte er, danach ist die ganze Suite grün. Die bisherigen Paritätstests mit `clip_sigma` 20 und gleichverteiltem Rauschen erreichten den Fall nicht. **Nachweis und zweite Ursache (2026-12-10):** CPU-Resume ab FORWARD_DRIZZLE mit `6f513d88` auf dem CPU-Lauf, Store vorher ausgelagert. Alle 70 `band-XXXX.bin` sind jetzt byte-gleich mit CUDA. Ebenso gleich sind alle `reconstructed_*`, `stacked*`, `pcc_*` und die BGE- und HMS-Ausgaben. Weiter verschieden waren 59 `band-XXXX.profiles.bin`: `a_registration` in 1.551.907 Records (3,8 %), `a_artifact` in 702 Records, dazu ein einzelner ULP in `fine`. Daher wichen auch `forward_drizzle_multiband_*` und `reconstruction_multiband.fits` ab, in 7,3 % der Pixel, aber klein (p99,9 0,003, Maximum 3 bei einem Pixelmedian von 3,7). Ursache: Die gewichteten Hazen-Perzentile der Alpha-Faktoren (`alpha_confidence.cpp`) sortierten mit `std::sort` nur nach dem Wert. Das ist in libstdc++ erst ab 17 Elementen nicht mehr stabil. Gleiche `residual_factor`-Werte mit unterschiedlichen Gewichten landeten so in anderer Reihenfolge als im stabilen Insertion Sort des Device (`d_hazen_percentile`), und die Interpolation hängt am Gewicht des letzten gleichen Eintrags. Außerdem summierte der Host das Gesamtgewicht in Eingabe- statt in sortierter Reihenfolge (1 ULP). Korrektur: `std::stable_sort` und Summe in sortierter Reihenfolge. `alpha_confidence.cpp` steht jetzt in der `-ffp-contract=off`-Liste. Neuer Test `weighted_percentile orders tied values like the device's insertion sort for any count` gegen eine Nachbildung des Device-Algorithmus: ohne die Korrektur scheitert er, mit ihr ist die ganze Suite grün. Auch hier bleibt die GPU unverändert. Der Nachweis der Profile auf echten Daten braucht ein weiteres CPU-Resume.

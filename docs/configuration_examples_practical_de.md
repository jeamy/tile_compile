# Praktische Konfigurationsbeispiele für tile_compile

**[🇬🇧 English Version](configuration_examples_practical_en.md)**

Dieser Leitfaden ergänzt die Konfigurationsreferenz mit praktischen Beispielen, Grenzbereichen und Anwendungsfällen basierend auf der Methodik v3.3.

## Änderungsstand (Single-Method-Cutover)

- Die Pipeline ist fest auf **CFA Forward Drizzle + Multiband** ausgelegt (`tile_compile_runner reconstruct`); es gibt keinen Methoden-Selektor mehr.
- `method`, `pipeline.mode`, `aqmh.*`, `tile.*`, `tile_denoise.*`, `local_metrics.*`, `synthetic.*`, `validation.*`, `assumptions.*` und die Classic-`stacking.*`-Felder wurden entfernt; die Zuordnung alter auf neue Schluessel steht in der Konfigurationsreferenz §1.
- Die ehemaligen `aqmh.reconstruction.*`-Tuningwerte leben unter `reconstruction.drizzle.*` / `reconstruction.clipping.*` weiter; die Prewarp-/Debayer-Schlüssel unter `registration.*` wurden am 2026-11-23 entfernt.
- `aqmh.pyramid.*` heisst jetzt `reconstruction.quality.pyramid.*`.
- `stacking.common_overlap_required_fraction` heisst jetzt `reconstruction.common_overlap_required_fraction`.

**Basis-Snippet (Single-Method):**

```yaml
registration:
  engine: triangle_star_matching
  enable_star_pair_fallback: true
  debayer_first: true

reconstruction:
  common_overlap_required_fraction: 1.0
  diagnostics:
    level: full
  drizzle:
    robust_passes: 4
  clipping:
    clip_sigma_low: 2.0
    clip_sigma_high: 4.0
```

---

## Rekonstruktion (CFA Forward Drizzle + Multiband)

Die Rekonstruktion ist die einzige Methode und immer aktiv. Relevant sind
v. a. die robuste Beitragskontrolle (`clipping.*`), die
Streaming-/Speichersteuerung (`drizzle.*`) und die lokalen Qualitaetskarten
(`quality.pyramid.*`).

**Produktions-Profil (empfohlen, angelehnt an `tile_compile.yaml`):**

```yaml
registration:
  affine_refinement_enabled: true       # nur bei vollständig bestandenen Residual-/NCC-/Overlap-Gates anwenden
  smooth_local_refinement_enabled: true # zusätzlicher Held-out-/Jacobian-Guard; sonst atomarer Warp-Fallback
  debayer_first: true                   # OSC: vor dem Prewarp debayern, RGB direkt rekonstruieren

reconstruction:
  delete_source_cache_after_run: true   # Cache nach erfolgreichem Lauf loeschen (Plattenplatz)
  diagnostics:
    level: full
  drizzle:
    robust_passes: 4                    # robuste Reprojektions-Passes
  clipping:
    clip_sigma_low: 2.0                 # untere MAD-Schwelle (aggressiver)
    clip_sigma_high: 4.0                # obere MAD-Schwelle (toleranter)
  quality:
    pyramid:
      scales: 4
      base_window_px: 4
      sharpness_weight: 0.6   # Schärfe-Gewicht im Qualitätsindex
      snr_weight: 0.4         # SNR-Gewicht im Qualitätsindex
      score_scale: 1.8        # Selektivität der lokalen Qualitätskarten
      artifact_sigma: 3.0     # MAD-Multiplikator für Artefakt-Erkennung
      max_artifact_fraction: 0.25  # max. Artefaktanteil pro Fenster
```

**Toleranter gegenüber Artefakten (Satelliten, Wolken):**

```yaml
reconstruction:
  quality:
    pyramid:
      artifact_sigma: 5.0
      max_artifact_fraction: 0.35
  clipping:
    clip_sigma_low: 1.5
```

**Speichersparend (grosse Sessions, RAM-knapp):**

```yaml
reconstruction:
  drizzle:
    memory_budget_mb: 1024   # explizites Budget; 0 erbt runtime_limits.memory_budget
    chunk_rows: 0            # 0 = budgetierte Streifen (<=256 Zeilen)

runtime_limits:
  parallel_workers: 2
  memory_budget: 1024
```

**Feldfuellende Objekte (z. B. grosse Galaxien):**

Der `background_rms`-Gate misst Rauschen in Regionen, die bei feldfuellenden
Objekten echte schwache Struktur enthalten. Der gewichtete Stack kann dann
mehr "RMS" zeigen, obwohl er mehr Signal bewahrt - und das Gate verwirft ihn
zugunsten der ungewichteten Kontrolle (Detailverlust). Diagnose: im Report /
`forward_drizzle.json` pruefen, ob `selected_candidate` auf
`drizzle_uniform` zurueckfiel, obwohl `background_rms` nur knapp ueber dem
Schwellwert lag.

```yaml
reconstruction:
  multiband_validation:
    background_rms_ratio_max: 1.15   # toleranter, wenn "Hintergrund" Struktur enthaelt
```

Die uebrigen `multiband_validation.*`-Gates (FWHM, Elongation, Naht)
sollten nur mit Beleg aus den Validierungsartefakten gelockert werden.

---

## Background Gradient Extraction (BGE) - NEU in v3.3

**Wann aktivieren:**
- Sichtbare Hintergrundgradienten (Lichtverschmutzung, Mondlicht)
- PCC zeigt Farbverschiebungen über das Bildfeld
- Städtische/vorstädtische Standorte

**Empfohlene Konfiguration:**

```yaml
bge:
  method: classic
  autotune:
    enabled: false
    strategy: conservative
    max_evals: 24
    holdout_fraction: 0.25
    alpha_flatness: 0.25
    beta_roughness: 0.10
  tile_weight_lambda_structure: 1.0  # Aktueller Default: moderates Down-Weighting für strukturreiche Tiles
  sample_quantile: 0.20  # Konservativ, resistent gegen schwache Objekte
  min_valid_sample_fraction_for_apply: 0.30  # Kanal-Apply-Grenze (rel. Anteil)
  min_valid_samples_for_apply: 96  # Kanal-Apply-Grenze (absolute Samples)
  fit:
    method: rbf  # Flexibel, empfohlen
    robust_loss: huber  # huber | tukey
    huber_delta: 1.5
    rbf_phi: multiquadric  # Guter Kompromiss
    rbf_mu_factor: 1.0  # Standard-Glättung
```

**Für starke Gradienten (z.B. Stadtrand):**

```yaml
bge:
  method: classic
  sample_quantile: 0.15  # Noch konservativer
  structure_thresh_percentile: 0.95  # Mehr Tiles ausschließen
  min_valid_sample_fraction_for_apply: 0.30
  min_valid_samples_for_apply: 96
  fit:
    method: rbf
    robust_loss: tukey  # aggressivere Outlier-Daempfung
    rbf_phi: multiquadric
    rbf_mu_factor: 0.8  # Etwas weniger Glättung für Details
```

**Für großflächige diffuse Vordergrundobjekte (z.B. M31 / M42):**

```yaml
bge:
  method: classic
  min_valid_sample_fraction_for_apply: 0.28  # Toleranter fuer dichte Nebel-/Sternfelder
  min_valid_samples_for_apply: 96
  fit:
    method: modeled_mask_mesh  # Vordergrundbewusstes Mesh-Himmelsmodell
```

**Für schwache Gradienten (z.B. Mondlicht):**

```yaml
bge:
  method: classic
  sample_quantile: 0.25  # Weniger konservativ
  min_valid_sample_fraction_for_apply: 0.30
  min_valid_samples_for_apply: 96
  fit:
    method: poly  # Einfacher für schwache Gradienten
    polynomial_order: 2
```

**AutoBGE explizit wählen (geplant, opt-in):**

```yaml
bge:
  method: autobge    # none | classic | autobge
  autobge:
    num_sample_points: 0
    poly_degree: 2
    rbf_smooth: 0.1
    downsample_scale: 4
    patch_size: 15
    patch_estimator: median
    stretch_mode: linear  # none | linear | mtf
    stretch_target_median: 0.25
    border_margin: 10
    bright_exclusion_fraction: 0.5
    gradient_descent_max_iters: 100
    random_seed: 42
    normalize_between_stages: true
    apply_guards: true
    mono_mode: rgb_duplicate
```

**Wichtig:** BGE läuft **vor** PCC. Wenn BGE aktiviert ist, sollte PCC danach bessere Ergebnisse liefern.

Seit dem Forward-Drizzle-Cutover verankert AutoBGE alle drei Kanaele an
einem gemeinsamen Sockel (dunkelster Modell-Median) statt pro Kanal am
eigenen Modell-Median. Damit werden kanalabhaengige
Hintergrund-Pedestale vor PCC/HMS egalisiert. Feuert der Slope-Guard
dennoch (typischerweise weil das Modell einen Kanal-Offset nicht
absorbiert hat), wird ein re-anchored Apply getestet, das die
Residuen-Mediane aller Kanaele exakt ausgleicht; es wird nur
akzeptiert, wenn die Kanal-Level-Streuung messbar sinkt und der
Rest-Tilt begrenzt bleibt (Verhaeltnis-Bound oder absolute
Amplitude <= 25 % der entfernten Streuung). Das steht dann als
`guard_override: "level_equalization"` in `artifacts/bge.json`
(pro Kanal `guard_reason: "slope_worsened_but_level_equalized"`).
Ohne Level-Verbesserung verwirft der Guard die Korrektur weiterhin
vollstaendig.

**PCC-v3.3.6-Optionen (empfohlen mit BGE):**

```yaml
pcc:
  background_model: plane      # median | plane
  max_condition_number: 3.0
  max_residual_rms: 0.35
  radii_mode: auto_fwhm        # fixed | auto_fwhm
  aperture_fwhm_mult: 1.8
  annulus_inner_fwhm_mult: 3.0
  annulus_outer_fwhm_mult: 5.0
  min_aperture_px: 4.0
  chroma_strength: 1.0
  background_neutralization_mode: auto  # always | auto | off
  k_max: 3.2
  highlight_protection: auto   # auto | off
  highlight_knee: 0.85
  highlight_color: ring        # ring | neutral
  saturation_rule: percentile  # percentile | white_level
  saturation_white_fraction: 0.70
```

`chroma_strength` begrenzt die PCC-Farb-Gains, nicht die Hintergrundneutralisierung. `auto` neutralisiert einen raeumlich kohaerenten globalen Farbstich vollstaendig, schuetzt aber lokal variierende Nebel- oder Feldfarbe.

**Gesaettigte Kerne (Schutz nach PCC):** Ein Kern, in dem ein Kanal am Weisspunkt abschneidet (meist Gruen zuerst), hat keine echte Farbe mehr; die PCC-Gains faerben ihn sonst magenta. `highlight_protection: auto` findet den Weisspunkt selbst als Plateau im Histogramm und gibt nur Pixel ab `highlight_knee` des Weisspunkts bei gleicher Luminanz die Farbe ihrer nicht abgeschnittenen Umgebung (`highlight_color: ring`) oder Grau (`neutral`). Ohne Clipping bleibt alles bitgleich.

```yaml
pcc:
  highlight_protection: auto   # auto | off
  highlight_knee: 0.85         # (0.5, 0.99): kleiner = weicherer Uebergang in den Halo
  highlight_color: ring        # ring | neutral
```

**Wenige helle Sterne im Fit (sternarme Felder wie M66):** Die Default-Regel haelt Sterne ab dem 99,9. Perzentil des Bildes fuer gesaettigt. In einem Feld mit wenigen Sternpixeln liegt das weit unter dem Weisspegel, und fuer den Fit bleiben fast nur schwache Sterne. `white_level` nimmt stattdessen 70 % des echten Weisspegels des Sensors:

```yaml
pcc:
  saturation_rule: white_level     # percentile (Default) | white_level
  saturation_white_fraction: 0.70  # [0.30, 0.95]
```

Zum Vergleich einen fertigen Lauf auf einer Kopie seines Ordners ab PCC fortsetzen und `saturation`, `stars_used`, `residual_rms` und `matrix` der beiden PCC-Ereignisse vergleichen. Ist `saturation.fallback_reason` nicht leer, liess sich der Weisspegel nicht belegen, und die Default-Regel wurde benutzt. In sternreichen Feldern aendert sich wenig. Nicht fuer Stacks verwenden, deren Sternkerne ein frueherer Schritt beschaedigt hat.

---

## Chroma-Denoise / Hintergrund-Farbbias (`chroma_denoise.*`)

Default: deaktiviert (Opt-in), wie alle Denoise-Stufen (`chroma_denoise.enabled: false`).

**Wann aktivieren:**
- Farbrauschen ("Konfetti") im Hintergrund nach dem Stack
- Breitflächige Farbstiche/-flecken, die `chroma_wavelet`/`chroma_bilateral`
  allein nicht entfernen

**`large_scale_bias` — nur für Objekte, deren gesamte Fläche die Maske abdeckt:**

`large_scale_bias` schätzt eine glatte "Hintergrund"-Farbfläche aus allen
Pixeln **außerhalb** von `extended_source_protection` (plus Stern-/
Struktur-Schutz) und zieht sie ab. Das ist nur sicher, wenn diese Maske das
sichtbare Objekt vollständig abdeckt — sonst wird echte Objektfarbe
außerhalb der Maske als "Bias" fehlinterpretiert und herausgerechnet.

```yaml
# Kompaktes Objekt (z.B. Galaxie M31): außerhalb bleibt echter, flacher
# Himmelshintergrund — extended_source_protection kann das Objekt
# vollständig abdecken.
chroma_denoise:
  extended_source_protection:
    enabled: true
    luma_sigma: 2.5
    dilate_px: 15
  large_scale_bias:
    enabled: true
    block_size: 32
    blur_sigma: 24.0
    strength: 1.0
```

```yaml
# Großflächiger diffuser Emissionsnebel (M42-Klasse): der Nebel füllt
# einen Großteil des Bildfelds und geht graduell in den Himmel über —
# kein Schwellenwert trennt "nur den Nebel" vom Hintergrund.
# large_scale_bias deaktiviert lassen.
chroma_denoise:
  extended_source_protection:
    enabled: true
    luma_sigma: 2.5
    dilate_px: 15
  large_scale_bias:
    enabled: false
```

- **Hintergrund:** In einem realen M42-Run deckte `luma_sigma: 2.5`
  (Schema-Default) nur `extended_source_protected_fraction ≈ 0.01`
  (`artifacts/chroma_denoise.json`) ab — nur der helle Trapez-Kern. Die
  übrigen ~99% des Bildes, größtenteils echter, farbiger Nebel, wurden als
  Hintergrund behandelt und herausgerechnet: Ergebnis war ein blauer Ring
  an der Maskengrenze und gelbgrüne Flecken über den gesamten Nebel
  (`large_scale_bias_removed_rms_c1`/`_c2` war deutlich > 0). Ein
  `luma_sigma`-Scan auf demselben Frame fand ebenfalls keinen brauchbaren
  Mittelweg: `1.0` → ~7% Abdeckung, `0.75` → bereits ~49% — es gibt keinen
  Schwellenwert zwischen "verfehlt den Nebel" und "schützt halbes Bild".
- **Diagnose:** `extended_source_protected_fraction` in
  `artifacts/chroma_denoise.json` gegen den tatsächlichen sichtbaren
  Objektumfang prüfen (nicht nur gegen `extended_source_sky_sigma`). Eine
  große Lücke zusammen mit `large_scale_bias_removed_rms_c1`/`_c2` > 0 ist
  genau dieses Fehlerbild.
- Sowohl der C++-Struct-Default als auch der Schema-Default von
  `large_scale_bias.enabled` sind `false` (Opt-in); nur bei kompakten
  Zielen aktivieren, bei denen die Maskenabdeckung verifiziert ist.
- Bei `reconstruction.diagnostics.level: full` werden neben der kombinierten
  Schutzmaske auch Stern-, Struktur- und Extended-Source-Maske sowie die
  tatsaechlich angewandte Denoise-Mengenkarte als FITS unter `artifacts/`
  geschrieben. Damit lassen sich Halo- und Maskengrenzen getrennt pruefen.

**Automatisch statt fest (`mode: auto`) und Guided Filter (`chroma_guided`):**

```yaml
chroma_denoise:
  mode: auto            # ignoriert enabled
  auto_min_excess: 0.5  # bei/unter diesem Überschuss: übersprungen
  auto_full_excess: 1.0 # ab hier voller blend.amount
  chroma_guided:
    enabled: true       # Guided Filter mit Y als Führung, nach Wavelet/Bilateral
```

- `auto` misst den **Chroma-Rauschüberschuss**: gemessenes
  `chroma_sigma / luma_sigma` geteilt durch den Wert, den unabhängiges
  Rauschen der drei Kanäle ergäbe. `1` heißt „gewöhnliches, unabhängiges
  Kanalrauschen“ und bekommt mit den Standardwerten die volle Stärke; nur
  Stacks, deren Rauschen weitgehend von allen Kanälen geteilt wird
  (Überschuss `<= 0.5`), werden übersprungen. Ein Maß für „wie stark rauscht
  das Bild“ ist das bewusst nicht: der Stretch überträgt die Farbe relativ zur
  Luminanz, sichtbar ist also das Verhältnis.
- Die Schwellen sind vorläufig. `artifacts/chroma_denoise.json` schreibt
  `chroma_noise_excess`, `expected_chroma_to_luma_ratio` und `auto_mode_scale`
  in jedem Lauf mit — daran lassen sie sich später eichen.
- Großflächiges Farb-Mottling (15–40 px) sieht die Messung nicht (Pixel-Hochpass);
  dafür bleibt `large_scale_bias` zuständig.
- `chroma_guided` ist Standard `false`; eingeschaltet ändert es das Ergebnis
  bestehender Konfigurationen (Luminanz bleibt exakt, Sternfarbsäume nicht).

**Endbild schützen (Standard seit 2026-11-23):**

```yaml
chroma_denoise:
  preserve_luminance: hms_profile   # color_space | hms_profile
  excess_from_pre_denoise: true
hypermetric_stretch:
  params_from_pre_denoise: true
```

- `preserve_luminance: hms_profile`: Der Chroma-Pass lässt die Luminanz
  unverändert, die HMS streckt (Gewichte von `sensor_profile`), nicht nur das
  Y seines Farbraums. Sonst landet ein Teil des Farbrauschens in der
  gestreckten Helligkeit (M42 +6 %, M31 +19 %).
- `excess_from_pre_denoise: true`: Der Überschuss für `auto` und die
  Adaption wird ohne den vorigen `luma_denoise` gemessen. Der Luma-Pass senkt
  nur das Luma-Rauschen und lässt das Farbrauschen größer erscheinen
  (M42 0,97 → 2,40, IC434 0,98 → 2,68).
- `params_from_pre_denoise: true`: HMS nimmt alle Stretch-Parameter aus dem
  Zustand ohne Denoise (siehe unten bei HMS). Ohne ihn verschieben die
  Denoise-Pässe Himmel, Mittelton und Sterngröße des Endbilds (Luma + Chroma:
  Sterne bis +9,5 % breiter); mit ihm ±0 %.
- Ohne aktiven Denoise-Pass ändern die drei Schlüssel nichts. Das Verhalten
  vor 2026-11-23: `color_space`, `false`, `false`.

---

## Luminanz-Denoise (`luma_denoise.*`)

**Wann aktivieren:** feinkörniges Luminanzrauschen im rekonstruierten Bild,
das bereits auf dem rekonstruierten linearen Bild vor BGE/PCC sichtbar ist (nicht nur Farbrauschen —
dafür ist `chroma_denoise` zuständig).

```yaml
luma_denoise:
  enabled: true
  luma_guard_strength: 0.85
  blend_amount: 0.85
  star_protection:
    enabled: true
    threshold_sigma: 6
    dilate_px: 8
    local_background_px: 0   # 12 for bright nebula/galaxy cores
  structure_protection:
    enabled: true
    gradient_percentile: 90
  wavelet:
    enabled: true
    levels: 3
    threshold_scale: 1.5
    soft_k: 1.0
    local_noise: false
```

- **Hintergrund:** Die vorherige Architektur hatte eine Luminanz-Denoise-Stufe,
  die bei einem Cutover entfernt und nie ersetzt wurde. `luma_denoise` läuft
  standardmäßig **auf dem rekonstruierten linearen Bild vor BGE/PCC** — vor `chroma_denoise`, das nur
  die Farbkomponenten glättet.
- Die Rekonstruktion ist additiv (`R_neu = R + (Y_denoised − Y)` usw.), nicht
  ratio-basiert. Eine frühere Implementierung nutzte `R * (Y_denoised / Y)`;
  das verstärkt das Rauschen in schwachen oder teilweise geschützten
  Bildbereichen und erzeugte in echten M42-Testläufen dunkle Einzelpixel und
  Chroma-Fransen an Sternrändern. Die additive Form ist für die
  0.25/0.5/0.25-Luma-Gewichtung exakt und erhält jede Farbdifferenz.
- `star_protection`/`structure_protection` verhindern, dass Sternschärfe
  oder feine, schwache Nebeldetails (z. B. bei M42) durch das Wavelet-
  Soft-Thresholding weichgezeichnet werden — vor einer Aktivierung an
  strukturreichen Zielen die Crop-Vorschau prüfen.
- **Helle Nebel- und Galaxienkerne (`star_protection.local_background_px`,
  Standard 0):** Der Sternschnitt liegt `threshold_sigma` über dem
  bildweiten Himmelsmedian; ein heller Kern (M42, M31) überschreitet ihn
  allein durch seine Helligkeit, wird wie ein Stern geschützt und bleibt als
  scharf begrenzte, nicht entrauschte Insel stehen.
  `luma_denoise.star_protection.local_background_px: 12` schneidet gegen
  einen lokalen Hintergrund und das lokale Rauschen: Nur Quellen schmaler
  als etwa 24 px gelten als Sterne, verrauschte Stackränder nicht mehr.
- **Ungleiche Abdeckung (`wavelet.local_noise`, Standard aus):** Bei Stacks,
  deren Ränder oder Mosaiknähte weniger Frames haben, ist das Rauschen dort
  höher. Mit einer bildweiten Schwelle bleibt diese Region unterentrauscht,
  und `structure_protection` hält ihr Rauschen für Struktur.
  `luma_denoise.wavelet.local_noise: true` schätzt das Rauschen je 64-px-Block
  auf Himmelspixeln (helle Nebelkerne zählen nicht mit) und schwellt jede
  Region nach ihrem eigenen Wert. Bei gleichmäßiger Abdeckung ändert die
  Option praktisch nichts. Am fertigen IC434-Bild senkte sie das Nebel-SNR
  von 11,6 auf 9,9, weil der ruhigere, größere Teil des Himmels schwächer
  geglättet wird; deshalb ist sie seit 14.12.2026 wieder aus.
- **Unterdeckte Ränder nach der Deckungskarte (`wavelet.noise_source:
  effective_support`, Standard seit 17.12.2026):** Die Rauschskala kommt aus der
  effektiven Frame-Zahl des Stacks (`outputs/effective_support.fits`), nicht
  aus dem Bild. Im voll gedeckten Kern ist sie genau 1: Dort bleibt das
  Ergebnis bitgleich zu `global` (außerhalb von `guard_band_px` um die
  unterdeckten Bereiche, siehe `artifacts/luma_denoise.json`), so dass der
  ruhige Himmel nicht schwächer geglättet wird als heute. Nur unterdeckte
  Rotations- und Mosaikränder werden stärker geschwellt. Mit
  `sharpness_guard` prüft ein eigener Rand-Guard die Sterne am Rand und
  nimmt nur den Rand-Zuschlag zurück. Ohne Deckungskarte bleibt das Ergebnis
  das von `global`. Zurück zu einer bildweiten Schwelle:

  ```yaml
  luma_denoise:
    wavelet:
      noise_source: global
  ```

  Dieselbe Karte nutzt der lokale Kontrast von HMS: Mit
  `local_noise_shrink` wird an unterdeckten Rändern das Überschussrauschen
  vor der Anhebung vom Detail abgezogen; der Kern bleibt bitgleich.

  ```yaml
  hypermetric_stretch:
    local_contrast:
      enabled: true
      local_noise_shrink: true
      detail_noise_k: 1.0
      protect_highlights: true
  ```

  Gemessen an IC434 und M42 (17.12.2026): `local_contrast` verstärkt nur
  innerhalb erkannter Objekte und hebt das Himmelsrauschen kaum an; der
  Shrink nimmt davon am Rand höchstens 1,3 % zurück. Wichtiger auf hellen
  Objekten ist `protect_highlights` (Standard an): Ohne den Schutz brannten
  bei M42 der Trapezbereich und die Sterne darin aus.
- **Schärfe-Gate (`sharpness_guard`, Standard aus):**

  ```yaml
  luma_denoise:
    sharpness_guard:
      enabled: true
      max_fwhm_increase_pct: 1.0
      min_matched_stars: 15
      max_backoff_steps: 2
  ```

  Misst FWHM und Peak heller Sterne (`>= 10 sigma`) an denselben Positionen
  vor und nach dem Denoise, halbiert bei Verschlechterung `blend_amount` und
  verwirft den Pass, wenn es nicht reicht. Bei weniger als
  `min_matched_stars` messbaren Sternen wird ebenfalls verworfen
  (`guard_reason: insufficient_stars` in `artifacts/luma_denoise.json`) — bei
  sternarmen Feldern das Gate ausschalten. Es prüft nur helle Sterne, nicht
  schwache flächige Nebeldetails; dafür bleibt die Crop-Vorschau nötig.
- Default: deaktiviert (Opt-in), wie alle Denoise-Stufen.

---

## CFA-Kanal-Konsens gegen Chroma-Rauschen (`reconstruction.clipping.shared_frame_rejection`)

**Wann aktivieren:** feines Farb-Speckle/-Fleckenmuster um Sterne oder in
strukturreichen Bereichen, das auch nach `chroma_denoise`/`luma_denoise`
bestehen bleibt und sich mit sinkender Kanal-Kreuzkorrelation deckt
(negative `corr(R,B)` im Crop ist das charakteristische Signal, nicht
positive — echte punktförmige Quellen korrelieren positiv über Kanäle).

```yaml
reconstruction:
  clipping:
    shared_frame_rejection: true
    shared_frame_rejection_consensus: 0.5
```

- **Ursache:** R/G/B werden aus disjunkten Sensor-Pixeln rekonstruiert
  (CFA-aware Forward-Drizzle, ohne vorheriges Debayering: R≈1/4, G≈1/2,
  B≈1/4 der Pixel). Der Sigma-Clip in `finalize()` entscheidet pro
  (Pixel, Kanal) unabhängig, welche Frames als Ausreißer verworfen werden —
  eine bewusste Architekturentscheidung, die aber dazu führt, dass ein
  Frame in einem Kanal verworfen und im anderen behalten werden kann, obwohl
  beide dieselbe physische Szene an leicht versetzten Sensorpositionen
  abtasten. Das erzeugt anti-korreliertes Rauschen zwischen den Kanälen, das
  wie Farb-Speckle aussieht.
- `shared_frame_rejection` gleicht diese Entscheidung über die Kanäle ab:
  ein Frame wird auch in einem Kanal verworfen, der es selbst behalten
  hätte, wenn der Anteil der Kanäle, die es unabhängig ablehnten, über
  `shared_frame_rejection_consensus` liegt (Default `0.5` = Mehrheit). Ein
  Frame, das nur in einem einzigen Kanal als Kandidat auftritt, bleibt von
  der Konsens-Regel unberührt — es gibt nichts, worüber abgestimmt werden
  könnte.
- Läuft sowohl CPU- als auch CUDA-beschleunigt (CUDA nutzt eine eigene
  Drei-Kernel-Implementierung — Build, kanalübergreifende Abstimmung,
  Reduktion —, gegen den ursprünglichen Nicht-SFR-CUDA-Kernel bei
  `consensus: 1.0` bit-genau verifiziert).
- `shared_frame_rejection_consensus: 1.0` deaktiviert die Konsens-Revision
  effektiv (bit-identisch zu `shared_frame_rejection: false`) — nützlich als
  Kontroll-Lauf.
- Default: deaktiviert (Opt-in).

---

## Farbrauschen um Sterne (`chroma_denoise`/`luma_denoise`-Schutzmaske)

**Symptom:** sichtbare farbige Ringe/Halos um Sterne und erhöhtes
Farbrauschen innerhalb der Schutzzonen (`star_protection`,
`structure_protection`, `extended_source_protection`), mit einem
erkennbaren Übergang genau an der Maskengrenze.

**Ursache:** `star_protection`/`extended_source_protection` reduzieren die
Denoise-Stärke innerhalb ihrer Maske (`luma_guard_strength`), verwerfen sie
aber nicht auf 0 — Ziel ist "innerhalb schwächer, nicht aus". Zwei separate
Probleme trugen zum sichtbaren Übergang bei:

1. **Harte Maskenkante:** `structure_protection` wurde (anders als die
   beiden anderen Masken) nie geglättet — ein reiner Pixel-für-Pixel-
   Schwellenwert. Seit dieser Session sind alle drei Masken-Komponenten
   auf ihrer eigenen Skala weichgezeichnet, bevor sie kombiniert werden.
2. **Großer Stärke-Sprung:** Mit den Default-Werten (`blend.amount: 1.0`,
   `luma_guard_strength: 0.85`) fällt die Denoise-Stärke von ~100% außerhalb
   auf ~15% innerhalb einer vollständig geschützten Zone — ein großer
   Sprung, den auch eine weichgezeichnete Maskenkante nicht vollständig
   kaschiert.

**Beide Enden näher zusammenziehen:**

```yaml
chroma_denoise:
  blend:
    amount: 0.9        # war 1.0 — etwas weniger aggressiv außerhalb
  luma_guard_strength: 0.5   # war 0.85 — deutlich mehr Wirkung innerhalb
luma_denoise:
  blend_amount: 0.8     # war 0.85
  luma_guard_strength: 0.5   # war 0.85
```

- **Gemessen** (reale M42-Testläufe, Farbrausch-Standardabweichung R−G/B−G
  in einem Ring um einen Teststern, gleicher Run, nur diese Parameter
  geändert):

  | Konfiguration | std(R−G) | std(B−G) |
  |---|---|---|
  | Default (`amount: 1.0`, `guard: 0.85`) | 21.05 | 25.26 |
  | Aggressiv (`amount: 0.8`, `guard: 0.5`) | 7.92 | 9.24 |
  | Empfohlen (`amount: 0.9`, `guard: 0.5`) | 8.22 | 9.58 |

- **Kompromiss:** ein niedrigeres `blend.amount` reduziert die Denoise-
  Stärke *überall*, nicht nur am Übergang — im aggressiven Fall stieg die
  Anzahl isolierter dunkler Speckle-Pixel in einem Testcrop von 65 auf 206
  (bei `amount: 0.9` nur auf 151). `amount: 0.85–0.9` ist meist ein guter
  Mittelweg zwischen Ring-Reduktion und Hintergrundrauschen.
- Default bleibt unverändert (`blend.amount: 1.0`, `luma_guard_strength:
  0.85`) — diese Werte sind Opt-in-Tuning für Ziele mit sichtbaren
  Stern-Halos, keine neue Grundeinstellung.

---

## HyperMetric Stretch nach PCC

HMS ist optional und läuft nach PCC. Deaktiviert lassen, wenn nur das lineare kalibrierte Ergebnis benötigt wird; aktivieren, wenn der Run zusätzlich ein direkt betrachtbares VeraLux-gestretchtes RGB erzeugen soll.

**Ready-to-use-Ausgabe:**

```yaml
hypermetric_stretch:
  enabled: true
  require_successful_pcc: true
  mode: ready_to_use
  adaptive_anchor: true
  target_bg: 0.15
  log_d_mode: auto
  fixed_color_strategy: 0
  output_rgb: stacked_rgb_hms.fits
```

`ready_to_use` folgt dem VeraLux-GUI-Default: Auto LogD, adaptives Output-Scaling auf den Zielhintergrund und finaler Soft Clip. Das ist der empfohlene Modus für normale finale RGB-Ausgaben.

Ohne erfolgreiche PCC (PCC aus, kein WCS, keine Katalogsterne, Fit gescheitert) überspringt `require_successful_pcc: true` HMS (`skipped`, `reason: pcc_not_successful`); eine eingeschaltete, gescheiterte PCC lässt den Lauf scheitern. Mit `require_successful_pcc: false` streckt HMS das unkalibrierte RGB, und ein PCC-Fehler ist nicht fatal.

Mit Denoise: `params_from_pre_denoise: true` (Standard) streckt zuerst das Bild ohne Denoise und wendet dessen Parameter (Anker, `log D`, Floors, Skalierung, Mittelton) auf das entrauschte Bild an. Das Output-Scaling hängt an den Extremwerten des Rauschens; ohne diesen Schalter würde weniger Rauschen den Himmel steiler anheben. `phase_end` von HYPERMETRIC_STRETCH nennt in `params_from_pre_denoise` und `pre_denoise_post_stack`, ob und wie es angewandt wurde (in den PCC-Modi `attenuated` lässt sich `luma_denoise` nicht herausrechnen).

**Scientific-Modus:**

```yaml
hypermetric_stretch:
  enabled: true
  mode: scientific
  log_d_mode: auto
  linear_expansion: 0.25
  color_grip: 1.0
  shadow_convergence: 0.0
```

`scientific` überspringt das finale Ready-to-Use-Scaling und den Soft Clip und erlaubt `linear_expansion`. Sinnvoll, wenn ein weniger poliertes, kontrollierteres Stretch-Ergebnis für weitere Bearbeitung gewünscht ist.

**Mehr Dynamik/"Punch" (Consumer-Stack-artiger Look):**

Im `ready_to_use`-Modus berechnet `adaptive_output_scaling` den finalen Kontrast-Scale als `min(contrast_scale, physical_scale)`, wobei `physical_scale` standardmäßig so gewählt wird, dass der **hellste einzelne reale Pixel** (z. B. ein sehr heller, kompakter Nebelkern) nie über 1.0 geht. Auf einem realen M42-Run war `physical_scale` dadurch nur **0,6 %** von `contrast_scale` — der komplette Rest des Bildes wurde auf einen winzigen Bruchteil des möglichen Kontrasts gestaucht, obwohl `black_clip_percent`/`white_clip_percent` beide exakt `0.0` blieben. Consumer-Stacks (z. B. das DWARF-II-Onboard-Processing) gehen den umgekehrten Weg: sie lassen den Kern bewusst ausbrennen, um dem Rest mehr Kontrast zu geben.

```yaml
hypermetric_stretch:
  enabled: true
  mode: ready_to_use
  target_bg: 0.140                    # hebt Himmel/schwachen Nebel gleichmäßig an
  highlight_ceiling_percentile: 99.9  # 100 = nie clippen (Default); niedriger = bewusstes, begrenztes Clipping der hellsten Pixel für mehr Kontrast
```

Wichtig, mit Zahlen aus derselben Simulation belegt:
- `highlight_ceiling_percentile` allein bewegt **nur die obersten ~1–2 %** der Helligkeitsverteilung (Sterne, Kernrand) — der Median/Hintergrund bleibt exakt bei `target_bg` (der finale MTF-Abgleich pinnt ihn dorthin, unabhängig vom Ceiling-Wert). p20/p50/p90-Perzentile ändern sich um < 2 %.
- Um auch den **dunklen/mittleren Bereich** (Himmel, schwache Nebelschwaden) heller/"voller" zu machen, muss zusätzlich `target_bg` angehoben werden — es skaliert p20/p50/p90 praktisch proportional mit.
- Beide Hebel sind unabhängig und **additiv**, keine Alternativen.
- Verbleibender Rest-Unterschied zu einem stark sättigenden Consumer-Look (z. B. DWARF II): reine **Farbsättigung** — dafür gibt es aktuell keinen HMS-Parameter; `color_grip`/`chroma_strength` steuern nur, wie stark Farbe beim Stretch mitgezogen wird, nicht die globale Sättigung danach.
- `highlight_ceiling_percentile` ist auf `[90, 100]` begrenzt (Validierung); Werte darunter würden einen zu großen Anteil des Bildes clippen.

---

## Gemeinsamer Overlap (`reconstruction.common_overlap_required_fraction`)

**Aktueller sinnvoller Standardwert:**

```yaml
reconstruction:
  common_overlap_required_fraction: 1.0
```

- `1.0` erzwingt die strikte Schnittmenge aller nutzbaren Frames.
- Niedrigere Werte lassen wieder teilweise überdeckte Randpixel in Metriken, BGE/PCC und Hintergrundstatistiken einsickern.

**Empfehlungen nach Setup:**

- **Alt/Az mit Feldrotation:** `1.0` (empfohlen)
- **EQ mit sehr stabiler Nachfuehrung:** `1.0` (empfohlen, wenn Randbias vermieden werden soll)
- **Nur wenn bewusst mehr Randflaeche zugelassen werden soll:** z. B. `0.98` oder `0.95`

---

## Sichtbare Grenzen / Artefakte diagnostizieren

Die Forward-Drizzle-Pipeline erzeugt keine Kachel-Seams mehr (kein
Overlap-Add-Stacking). Wenn sichtbare Artefakte auftreten, pruefe:

- `reconstruction.coverage_gate.*` — Deckungs-Gates vor FORWARD_DRIZZLE
- `reconstruction.clipping.*` — bei zu aggressiven Sigma-Werten kann Signal
  verworfen werden; bei zu losen Werten bleiben Ausreisser stehen
- `reconstruction.diagnostics.level: full` — maximale Diagnose-Artefakte
- nachgelagerte Unterschiede aus `BGE` oder `PCC`

---

## Hotpixel / RGB-Einzelpixel-Artefakte (fixe Sensordefekte)

Wenn im finalen Bild **isolierte rote/grüne/blaue Einzelpixel** bleiben, sind das meist **fixe Hot Pixel** (Sensorfehler), die in jedem Frame an der gleichen Position auftreten. Diese überleben Sigma-Clipping im Stack, weil sie nicht als Ausreißer über Frames hinweg erscheinen.

**Empfehlung:** Hotpixel **pro Frame vor dem Stack** korrigieren. Im Hauptlauf geschieht das in NORMALIZATION vor der Normalisierung; eine Änderung verlangt einen neuen Lauf ab NORMALIZATION (ein Resume wird mit `PER_FRAME_COSMETIC_REQUIRES_NORMALIZATION` abgelehnt).

```yaml
stacking:
  per_frame_cosmetic_correction: true
  per_frame_cosmetic_correction_sigma: 5.0
```

Alternativ erkennt die statische Defektkarte solche Pixel aus der Drift
zwischen den Frames und korrigiert nur die gelisteten Positionen:

```yaml
stacking:
  static_defect_map:
    enabled: true
```

---

## Streifen entlang der Drift (Walking Noise)

Zeigt der Hintergrund feine Streifen in der Richtung, in der die Frames über
die Nacht über den Sensor gewandert sind (oft senkrecht oder schräg, einige
hundert Pixel lang), und werden sie nach dem Denoise deutlicher, ist die
Ursache meist ein auf dem Sensor festes Muster, das die langsame, gerichtete
Drift zu Streifen verschmiert. Typisch für Alt-Az-Smart-Teleskope ohne
Dithering. Eine Master-Dark aus wenigen Frames entfernt es nur zum Teil.

**Empfehlung:** das Muster aus den Lights selbst messen und vor der
Registrierung abziehen:

```yaml
calibration:
  sensor_pattern:
    enabled: true
```

Es braucht mindestens `min_frames_per_segment` Frames (60) und echte Bewegung
des Himmels auf dem Sensor; geführte Sitzungen mit wenig Dithering bleiben
unverändert (`skipped_insufficient_motion` in `artifacts/sensor_pattern.json`).
Auf der M31-Referenzsitzung (645 x 10 s, DWARF II) senkte es die
Streifenamplitude des fertigen Bildes um 40 % und sein Himmelsrauschen um 11 %
(mit einem Master-Dark aus 10 Frames; ein großer Teil davon war das Rauschen
dieses Darks, das die Korrektur wieder herausnimmt: ohne Dark oder mit
`dark_scale` fällt der gemessene Gewinn von 23 auf 3 bis 4); auf
einer Canon-Sitzung mit 30 Frames ließ der Gewinntest die Frames unverändert.
Auf M42 (Gewinn 6–7) sank das Rauschen um 2–3 %; IC434 (Gewinn 2,8–3,0,
feine Nebelstruktur) kam mit 3–6 % mehr Rauschen heraus. Deshalb überspringt
der Default `min_gain: 5` Sitzungen mit so kleinem Gewinn (`skipped_low_gain`).

`coarse` (Default an) nimmt zusätzlich das feste Muster oberhalb von
`smooth_px` heraus, gemessen einmal für die Sitzung aus der Bewegung des
Himmels, und lässt nur noch etwa 1 % des Bildes (statt 8–9 % auf M31)
unkorrigiert. Im M31-Endbild wurden die Farbflecken des Himmels bei
24–200 px dadurch um etwa 11 % kleiner, die Helligkeitsstreifen um etwa 4 %;
breite Bänder, die danach bleiben, sind kein festes Sensor-Muster.
`coarse: false` stellt das frühere Verhalten her.

**Dark von einem anderen Tag:** Stammt das Master-Dark nicht aus derselben
Nacht, passt seine Stärke selten zu den Lights. Dann zusätzlich:

```yaml
calibration:
  use_dark: true
  dark_scale: true
```

Der Faktor steht als `calibration.steps.dark.scale.scale` im
SCAN_INPUT-Ereignis. Auf M31 war das Dark 3,6-mal zu stark (Faktor 0,28); mit
`dark_scale` wurden die großflächigen Farbflecken (200–800 px) im linearen
Stapel um 21–22 % kleiner, die bei 24–200 px um 7–8 %, bei unveränderter
Helligkeit; im gestreckten Endbild sind es 55 % und 26–29 %. Der Schalter gilt
nur für die Rekonstruktion, nicht für den getrennten Raw-Stack.

---

## Audit-Hinweis zu entfernten Parametern

Mit dem Single-Method-Cutover wurden die Bloecke `aqmh.*`, `tile.*`,
`tile_denoise.*`, `local_metrics.*`, `synthetic.*`, `validation.*`,
`assumptions.*`, `pipeline.*`, `method` sowie die Classic-`stacking.*`-Felder
(`method`, `sigma_clip.*`, `cluster_quality_weighting.*`, `output_stretch`,
`tile_common_valid_min_fraction`, `cosmetic_correction*`) entfernt.
Am 2026-11-23 folgten `registration.prewarp_interpolation` und
`registration.pre_debayer_method` (gelesen, aber nie verwendet); `bge.enabled`
gibt es nicht mehr, BGE schaltet allein `bge.method` (`none` = aus).
Die Zuordnung migrierter Schluessel steht in der Konfigurationsreferenz §1.

Die folgenden Praxisbeispiele verwenden nur noch aktuell aktive Parameter aus Code und Schema.

---

## Photometrische Skala (`normalization.photometric_scale`)

Seit 2026-12-17 misst die Pipeline die photometrische Skala jedes Frames und Kanals nach der Registrierung an einer festen Sternmenge (Methodik §5.2 Schritt 3a). Sessions mit unterschiedlicher Belichtung, Optik oder Transparenz landen so auf einem gemeinsamen Signalniveau.

**Default:**
```yaml
normalization:
  photometric_scale: ensemble_star_flux
```

**Nur Belichtungsverhältnis (identische Optik, klare Nacht):**
```yaml
normalization:
  photometric_scale: exposure_ratio
```

- Auf M16 mit gemischten VIS- und Astro-Frames sank das Himmelsrauschen von 0.52 auf 0.31, die Verwerfungsquote im Drizzle von 23 % auf unter 4 %.
- Ergebnis pro Frame und Kanal in `artifacts/photometric_scale.json`; findet die Messung zu wenige Sterne, bleibt das Belichtungsverhältnis (Status `not_applied`).

---

## Registrierung (`registration.*`)

Der aktive Schlüssel ist `registration.engine`, nicht mehr `registration.method`.

**Strikt / normnah:**
```yaml
registration:
  engine: triangle_star_matching
  enable_star_pair_fallback: false
  allow_rotation: true
```

**Alt/Az / Feldrotation / schwierige Sterne:**
```yaml
registration:
  engine: triangle_star_matching
  allow_rotation: true
  enable_star_pair_fallback: true
  star_topk: 150
  star_min_inliers: 4
  star_inlier_tol_px: 4.0
  star_dist_bin_px: 5.0
  reject_outliers: true
  reject_cc_min_abs: 0.25
  reject_shift_px_min: 100.0
  reject_shift_median_multiplier: 5.0
  reject_scale_min: 0.92
  reject_scale_max: 1.08
  use_astrometry: true            # Astrometrische Rescue bei Bedarf
  enable_local_background_subtraction: false
  star_shift_radius_px: 200       # Alt/Az: 200-400, Äquatorial: 60
  affine_refinement_enabled: true  # gegatet; bei Ablehnung bleibt der globale Warp unverändert
  smooth_local_refinement_enabled: true # Held-out/Jacobian/NCC-gegatet; MONO oder debayer-first
```

**Sternenarm / Nebel / wolkige Daten:**
```yaml
registration:
  engine: robust_phase_ecc
  allow_rotation: true
  reject_outliers: true
  use_astrometry: true
  enable_local_background_subtraction: true  # Bei Mondlicht/Gradienten
  star_shift_radius_px: 200
```

**Gut nachgefuehrte EQ-Montierung:**
```yaml
registration:
  engine: triangle_star_matching
  allow_rotation: true
  # Neue Parameter (v2.0) — Defaults
  use_astrometry: true
  enable_local_background_subtraction: false
  star_shift_radius_px: 60        # Äquatorial mit gutem Tracking
```

**Praxisprofil: M104 / Alt-Az / etwas staerkere Rotation / schlechtes Seeing:**
```yaml
registration:
  engine: triangle_star_matching
  auto_engine: true
  transform_model: affine
  enable_star_pair_fallback: true
  allow_rotation: true
  star_topk: 150
  star_min_inliers: 4
  star_inlier_tol_px: 4.0
  star_shift_radius_px: 200
  reject_outliers: true
  reject_cc_min_abs: 0.25
  use_astrometry: true
  enable_local_background_subtraction: true

global_metrics:
  adaptive_weights: true
  weight_exponent_scale: 1.3
  clamp: [-2.5, 2.5]
```

- Konkretes Vollbeispiel: [`reconstruction_tuning.example.yaml`](https://github.com/jeamy/tile_compile/blob/master/tile_compile_cpp/examples/reconstruction_tuning.example.yaml)
- Sinn dieses Profils: Multi-Anchor-Registration fuer Alt/Az-Rotation aktiv lassen, schwache Frames nicht wegwerfen, aber gute Frames bei der globalen Gewichtung klar bevorzugen.

---

## Globale Gewichtung (`global_metrics.*`)

Die globale Gewichtung nutzt aktuell die drei Metrikgewichte `background`, `noise`, `gradient` sowie `adaptive_weights`, `clamp` und `weight_exponent_scale`.

**Ausgewogen / Default-nah:**
```yaml
global_metrics:
  adaptive_weights: true
  weight_exponent_scale: 1.2
  weights:
    background: 0.40
    noise: 0.35
    gradient: 0.25
  clamp: [-3.0, 3.0]
```

**Staerkere Trennung guter/schlechter Frames:**
```yaml
global_metrics:
  adaptive_weights: true
  weight_exponent_scale: 1.3
  weights:
    background: 0.40
    noise: 0.35
    gradient: 0.25
  clamp: [-2.5, 2.5]
```

- Empfehlenswert fuer Sessions mit sichtbar wechselhaftem Seeing oder transparenzbedingten Qualitaetsschwankungen.
- Genau diese staerkere Trennung zeigt auch [`reconstruction_tuning.example.yaml`](https://github.com/jeamy/tile_compile/blob/master/tile_compile_cpp/examples/reconstruction_tuning.example.yaml).

**Weichere Gewichtung bei homogener Session:**
```yaml
global_metrics:
  adaptive_weights: false
  weight_exponent_scale: 0.8
```

**Frames durch Wolken (`noise_variance_weighting`):**
```yaml
global_metrics:
  noise_variance_weighting: capped   # Default; full | off
```

- Die photometrische Skala hebt einen Frame durch dünne Wolken auf das gemeinsame Signalniveau und sein Rauschen mit. `capped` multipliziert das Gewicht mit `(median σ / σ_f)²` und senkt nur Frames, die stärker rauschen als der Median; kein Frame wird verworfen.
- Auf M42 (76 Frames durch Wolken) fiel deren Gewichtsanteil von 17.7 % auf 2.4 %; `full` hebt auch ruhigere Frames an und war auf M16 schlechter (Himmelsrauschen 0.357 statt 0.310).

---

## Lokale Qualitätskarten (`reconstruction.quality.pyramid.*`)

Die lokale Pixelgewichtung erfolgt ueber die Source-Quality-Pyramide
(Phase `SOURCE_QUALITY_MAPS`), nicht mehr ueber Tile-Metriken.

**Default-nah / robust:**
```yaml
reconstruction:
  quality:
    pyramid:
      scales: 4
      base_window_px: 4
      sharpness_weight: 0.6
      snr_weight: 0.4
      score_scale: 1.8
      artifact_sigma: 3.0
      max_artifact_fraction: 0.25
```

**Schaerfe staerker gewichten (Seeing-Sessions):**
```yaml
reconstruction:
  quality:
    pyramid:
      sharpness_weight: 0.7
      snr_weight: 0.3
      score_scale: 2.5
```

**SNR staerker gewichten (verrauschte, heterogene Sessions):**
```yaml
reconstruction:
  quality:
    pyramid:
      sharpness_weight: 0.4
      snr_weight: 0.6
```

**Mehr Raumfrequenzen erfassen:**
```yaml
reconstruction:
  quality:
    pyramid:
      scales: 6
      base_window_px: 4
```

---

## Laufzeitgrenzen (`runtime_limits.*`)

Das fruehere Reduced-/Emergency-Mode-Gating (`assumptions.*`,
`runtime_limits.allow_emergency_mode`) entfaellt; die Pipeline hat nur noch
einen Modus. Relevant bleiben die Laufzeitgrenzen:

```yaml
runtime_limits:
  parallel_workers: 8        # parallele Worker
  memory_budget: 4096        # MeB; deckelt zusaetzlich die Parallelitaet
  hard_abort_hours: 6.0      # hartes Laufzeitlimit
  acceleration_backend: auto # auto | cpu | opencv_cuda | opencv_opencl | opencl | cuda | metal
```

---

## Kamera-spezifische Hinweise (`data.*`, `pcc.*`)

Der aktive Farbmodus-Schluessel ist `data.color_mode`, nicht mehr `data.mode`.

**OSC / Bayer-Kamera:**
```yaml
data:
  color_mode: OSC
  bayer_pattern: auto

pcc:
  enabled: true
  source: auto
  background_model: plane
  radii_mode: auto_fwhm
```

**Mono:**
```yaml
data:
  color_mode: MONO
```

---

## Performance-Optimierung (`runtime_limits.*`, `output.*`)

**Schneller Debug-Lauf:**
```yaml
linearity:
  max_frames: 4

runtime_limits:
  parallel_workers: 2
  memory_budget: 256
  acceleration_backend: cpu

output:
  write_registered_frames: false
```

**Produktion / hohe Qualitaet:**
```yaml
runtime_limits:
  parallel_workers: 8
  memory_budget: 4096
  acceleration_backend: auto
  hard_abort_hours: 6.0

output:
  write_registered_frames: true
```

**Speicher-limitiert:**
```yaml
runtime_limits:
  parallel_workers: 2
  memory_budget: 256
  acceleration_backend: cpu

output:
  write_registered_frames: false
```

---

## Zusammenfassung: Typische Setups

### DWARF II / Seestar S50

```yaml
data:
  color_mode: OSC
  bayer_pattern: auto

```

### DSLR auf EQ-Montierung

```yaml
data:
  color_mode: OSC
  bayer_pattern: auto

```

Fertige Profile im Repository:
- `tile_compile_cpp/examples/reconstruction_tuning.example.yaml` (OSC, kanonisch)
- `tile_compile_cpp/examples/mono.example.yaml` (MONO)

### Mono auf grossem Teleskop

```yaml
data:
  color_mode: MONO

```

### Flats je Filter (MONO)

Liegen die Flats aller Filter in einem Ordner, waehlt `calibration.flat_pattern` die des Filters aus (leer = `calibration.pattern`).

```yaml
calibration:
  use_flat: true
  flats_dir: /data/session/flats
  flat_pattern: "*Ha*.fit;*Ha*.fits"
```

In einer Queue mit mehreren Filtern braucht jeder Eintrag eigene Flats (`flats_dir`, `flat_master` oder `flat_pattern`), sonst wird der Start mit `FLAT_PER_FILTER_REQUIRED` abgelehnt.

## Raw Stack / Preprocessing

Raw Stack verwendet eine separate Preprocessing-Konfiguration ueber die GUI/API, nicht den normalen `tile_compile.yaml`-Hauptstrang. Eingabeordner und Kalibrierframes werden in der GUI 1:1 wie in `Input & Scan` gewaehlt.

### CFA/OSC mit Kalibrierung und Default-Postprocess

```json
{
  "mode": "linear_prestack",
  "lights_dir": "/data/session/lights",
  "bias_dir": "/data/session/bias",
  "darks_dir": "/data/session/darks",
  "flats_dir": "/data/session/flats",
  "input_mode": "cfa_osc",
  "raw_formats": "tile_compile",
  "bayer_pattern": "auto",
  "cfa_mode": "tile_compile",
  "calibration": {
    "use_bias": true,
    "use_dark": true,
    "use_flat": true,
    "dark_auto_select": true
  },
  "quality_filter": {
    "mode": "auto",
    "min_stars": 30,
    "max_fwhm_sigma": 2.0,
    "max_eccentricity": 0.65,
    "min_correlation": 0.75
  },
  "rejection": {
    "method": "sigma",
    "low": 3.0,
    "high": 3.0
  },
  "stacking": {
    "normalization": "addscale",
    "weighting": "quality"
  },
  "postprocess": {
    "astrometry": true,
    "bge": true,
    "pcc": true,
    "hypermetric_stretch": true
  },
  "hypermetric_stretch": {
    "require_successful_pcc": true,
    "mode": "ready_to_use",
    "sensor_profile": "rec709",
    "fallback_profile": "rec709",
    "target_bg": 0.15,
    "output_rgb": "stacked_rgb_hms.fits"
  },
  "report": {
    "detailed": true,
    "formats": ["json", "markdown", "html"]
  }
}
```

### Mono ohne Kalibrierframes

```json
{
  "mode": "linear_prestack",
  "lights_dir": "/data/session/mono_lights",
  "input_mode": "mono",
  "raw_formats": "tile_compile",
  "bayer_pattern": "auto",
  "mono_mode": "auto",
  "quality_filter": {
    "mode": "relaxed",
    "min_stars": 15,
    "min_correlation": 0.65
  },
  "stacking": {
    "normalization": "median",
    "weighting": "quality"
  },
  "postprocess": {
    "astrometry": true,
    "bge": true,
    "pcc": true,
    "hypermetric_stretch": true
  }
}
```

---

Diese Beispiele basieren jetzt auf den aktiven Parametern von Code und Schema (`v3.3.9`-Stand) und sind enger an die gepflegten Repository-Profile angelehnt.

Passen Sie die Werte an Ihre spezifische Hardware und Bedingungen an.

## Forward-Drizzle: Streaming und Speicherbudget (Entwicklungsstand 2026-09-05)

Der CPU-Coverage-/Uniform-Pfad verarbeitet Zielstreifen statt Vollbild-
Akkumulatoren pro Frame oder Worker.

| Parameter | Einheit, Bereich und Default | Verhalten |
|---|---|---|
| `reconstruction.drizzle.memory_budget_mb` | MiB, Ganzzahl >=0, Default 0 | 0 übernimmt `runtime_limits.memory_budget`; direkte Bibliotheksaufrufe verwenden 512 MiB. Berücksichtigt zurückgehaltene Ergebnisse/Masken, Quellbild samt temporärer Ladekopie, Arbeitsstreifen und Reserve. Verfügbarer Host-/cgroup-Speicher kann das Budget zusätzlich begrenzen. |
| `reconstruction.drizzle.chunk_rows` | interne Zielzeilen, Ganzzahl >=0, Default 0 | Auto wählt höchstens 256 Zeilen innerhalb des Budgets. Ein expliziter zu großer Wert wird abgelehnt; passt nicht einmal eine Zeile, erfolgt ein kontrollierter Fehler vor der großen Allokation. |
| `reconstruction.drizzle.chunk_halo_rows` | Zeilen, Ganzzahl, -1 oder >= 1 (0 wird abgelehnt), Default -1 | Kompatibilitätsfeld. Die exakte Quellfootprint-Aufzählung erfasst auch über Streifengrenzen ragende Droplets; im CPU-Uniform-/Coverage-Pfad werden keine Ausgabe-Halozeilen benötigt. |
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

Für gemeinsame Uniform/Raw-Bibliotheksaufrufe empfiehlt sich ebenfalls `chunk_rows: 0`: Der Kandidatenspeicher wächst mit der Framezahl, deshalb können dieselben Bilddimensionen bei mehr Frames kleinere Streifen erfordern. Passt eine Zeile nicht, erfolgt eine frühe Ablehnung. Die Streaming-API vermeidet beide vollständigen Ausgaben im RAM; ihr Sink muss Streifen unmittelbar verbrauchen.

Die geprüfte Vorgänger-Bibliotheks-API verwendet ein explizites Quellqualitätsbudget in MiB (Default 512 MiB). Große native Frames können wegen der konservativen Scratch-Schätzung früh abgelehnt werden; diese Prüfung nicht umgehen. Cachemanifeste identifizieren vorhandene normalisierte Float-Rohdateien und führen keine Kalibrierung aus. Store-Commit-Schema 2 bindet Cache- und Qualitätsplanhash.

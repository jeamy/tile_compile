# Plan: Metal-Backend für FORWARD_DRIZZLE auf Apple Silicon

Stand: 2026-12-23 (Revision 4). Grundlage ist eine Durchsicht des Codes auf
Commit `70fb3371`; gebaut oder gemessen wurde für diesen Plan nichts. Alle
Aussagen über Metal, die nicht aus dem Repository stammen, sind in Abschnitt 10
als zu prüfen markiert.

Revision 4: Es gibt keine Abnahme auf einem Mindestgerät mehr. Das Backend muss
auf zwei Geräten laufen (E2): auf einem M2 mit 8 GB, das ist der Testrechner
aus Abschnitt 8a, und auf einem M1 Max.

**Scope:** `tile_compile_cpp/` (neuer Kernel, Band-Planung, Backend-Auswahl,
Store, CMake, Tests), `web_backend_cpp/` und `web_frontend_v3/` (Anzeige und
Auswahl des Backends), `packaging/gui3/` und der Release-Workflow (macOS-Paket),
`docs/` (Konfigurationsreferenz, Build-Anleitung).

**Ziel:** FORWARD_DRIZZLE und die Coverage-Berechnung von SAMPLING_GEOMETRY
laufen auf der GPU eines Apple-Silicon-Macs. Das Backend muss auf einem M2 mit
8 GB und auf einem M1 Max korrekt laufen.

**Nicht-Ziele:** kein Ersatz für `cuda_v2`, keine Änderung der CPU-Referenz,
kein Metal für PREWARP (läuft über OpenCV), keine Unterstützung für Intel-Macs,
keine Nachbildung von fp64 auf der GPU.

## 1. Ergebnis der Prüfung

Die Portierung ist machbar, aber nicht als Übersetzung des CUDA-Kernels. Metal
rechnet nur in `float` und `half`; der CUDA-Kernel rechnet durchgehend in fp64
und ist per Vertrag bit-gleich mit der CPU-Referenz. Ein Metal-Backend rechnet
deshalb in float32 und weicht numerisch von `cpu_v2` ab.

Drei Dinge machen das Vorhaben überschaubar:

- **Die Schnittstelle gibt es schon.** `ForwardDrizzleV2Kernel`
  (`include/tile_compile/reconstruction/forward_drizzle_v2_cpu.hpp`) hat zwei
  Implementierungen, CPU und CUDA. Metal wird die dritte. Treiber
  (`forward_drizzle_v2_driver.cpp`), Provider und Store bleiben im Ablauf
  unverändert.
- **Der Rückfall ist schon geregelt.** Ein Gerätefehler verwirft die offene
  Generation und startet die ganze Phase auf `cpu_v2` neu
  (`ForwardDrizzleCudaError`, Treiber Zeile 526–545).
- **Die Produktion nutzt nur einen Teil der Einstiege.** Der Treiber ruft
  `accumulate_frame_affine_samples`, `accumulate_frame_cached_leaves`,
  `accumulate_frame_local_window`, die Affin-Stücke
  (`begin_affine_frame`/`accumulate_affine_piece`/`finish_affine_frame`),
  `skip_frame`, `end_pilot` und `finalize`. Die übrigen Einstiege der
  CUDA-Klasse sind Kompatibilitäts- und Testpfade.

## 2. Getroffene Entscheidungen

| Nr. | Entscheidung | Quelle |
|---|---|---|
| E1 | Das Metal-Backend darf von der Bit-Gleichheit mit `cpu_v2` abweichen; es gilt eine Toleranz. | Eigentümer, 2026-12-22 |
| E2 | Zielgeräte: M2 mit 8 GB und M1 Max. Das Backend muss auf beiden laufen. Eine Abnahme mit Geschwindigkeitsvorgabe gibt es nicht (Revision 1: Mindestgerät M2 mit 16 GB). | Eigentümer, 2026-12-23 |
| E3 | `cpu_v2` bleibt Referenz, `cuda_v2` bleibt bit-gleich mit ihr. Der Vertrag aus `CMakeLists.txt` Zeile 505–516 wird nicht aufgeweicht. | folgt aus E1 |

## 3. Ausgangslage im Code

| Teil | Datei | Umfang |
|---|---|---|
| CUDA-Gerätecode | `src/reconstruction/forward_drizzle_cuda_device.cu` | 4501 Zeilen, 16 Kernels |
| Polygon-Clip (geteilt) | `src/reconstruction/forward_drizzle_cuda_clip.cuh` | 127 Zeilen |
| Schnittstelle, Strukturen | `include/tile_compile/reconstruction/forward_drizzle_cuda.hpp` | 611 Zeilen |
| CPU-Kernel | `src/reconstruction/forward_drizzle_v2_cpu.cpp` | 2830 Zeilen |
| Backend-Auswahl | `src/core/acceleration.cpp`, `include/tile_compile/core/acceleration.hpp` | Aufzählung `cpu`, `opencv_cuda`, `opencv_opencl`, `cuda` |
| Band-Planung | `src/reconstruction/forward_drizzle_v2_production.cpp` Zeile 507–528 | fester Gerätebedarf, in `plan_hash` gebunden |
| Coverage in SAMPLING_GEOMETRY | `src/registration/sampling_geometry.cpp` ab Zeile 495 | CUDA-Gather unter einem Mutex |
| Paritätstests | `tests/test_forward_drizzle_v2.cpp`, `tests/test_forward_drizzle.cpp` | rund 20 Fälle mit CUDA-Bezug |

Die Kernels in Gruppen:

| Gruppe | Kernels | Aufgabe |
|---|---|---|
| Coverage | `k_affine_coverage_gather`, `k_affine_coverage_scatter` | Summe der Überlappungsflächen je Zielzelle, ohne Quelldaten |
| Scatter | `k_scatter_v2`, `k_scatter_v2_cached`, `k_scatter_v2_samples`, `k_scatter_v2_local` | Quellpixel als Viereck in die Frame-Ebenen (A, B_src, B_geo, S2, Qualität) |
| Hilfen | `k_clear_planes_x`, `k_clear_plane_rows`, `k_sum_kept_contrib` | Ebenen löschen, Zähler reduzieren |
| Fold | `k_fold_accumulate_v2` | Frame-Ebenen auf native Pixel falten, Akkumulatoren und Reservoir füllen |
| Finalize | `k_finalize_v2`, `k_finalize_v2_sfr_build`/`_vote`/`_reduce` | Median/MAD-Clip je Pixel, Profile, gemeinsame Frame-Rejection |
| Full-Frame-Schätzer | `k_full_seed`, `k_full_apply` | Pilot-Grenzen einfrieren, übrige Frames dagegen prüfen |

## 4. Hindernisse

| Nr. | Hindernis | Heute | Folge für Metal |
|---|---|---|---|
| H1 | Kein `double` | rund 380 `double`-Stellen im Gerätecode | float32; an drei Stellen Gegenmaßnahmen (Abschnitt 6) |
| H2 | Strukturen mit `double` im Puffer | `ForwardDrizzleV2CachedLeaf` (Ecken als `double`), `ForwardDrizzleV2PixelResult`, `V2ReservoirRecord`, `V2FullAcc` | eigene Metal-Layouts; der Host wandelt beim Hoch- und Herunterladen |
| H3 | `atomicAdd` auf `double` | 21 Stellen, u. a. `d_scatter_quad` | Compare-Exchange-Schleife auf dem Bitmuster eines `float`, oder Gather statt Scatter |
| H4 | 64-Bit-Ganzzahlen | rund 280 Stellen: `frame_order`, Zähler, `d_splitmix64`, Bitmasken für 128 Reservoir-Plätze | Zähler und Masken als Paare von 32-Bit-Werten; der Keep-Test hängt nur vom Frame ab und wandert auf den Host |
| H5 | Warp-Funktionen | 4 Stellen (`__shfl_down_sync`, `__popc`) | `popcount` gibt es; die Reduktion in `k_sum_kept_contrib` wird ein eigener Durchlauf |
| H6 | Lokale Felder im Kernel | Finalize sortiert bis zu 128 Reservoir-Einträge je Pixel und Kanal im Thread | Stapelgröße je Thread prüfen; sonst Arbeitsfelder in einen Gerätepuffer legen |
| H7 | Schnelle Mathematik | CUDA mit `--fmad=false` | Shader ohne Fast-Math übersetzen, sonst sind die NaN-Prüfungen (`!(area > 0.0)`, `isfinite`) nicht verlässlich |
| H8 | Speicherplanung | fester Gerätebedarf von 2 GiB, in `plan_hash` gebunden | eigener fester Wert für Metal; GPU und Host teilen sich den Speicher |
| H9 | Ergebnis hängt vom Backend ab | bei CUDA nicht (bit-gleich) | Bänder verschiedener Backends dürfen in einem Store nicht gemischt werden (Abschnitt 7) |
| H10 | Host-Code | Streams, Events, Pinned-Buffer, `cudaHostRegister` | entfällt oder wird einfacher: Puffer liegen im gemeinsamen Speicher, es gibt keine Kopie zum Gerät |

## 5. Zielarchitektur

```
ForwardDrizzleV2Kernel            (bestehende Schnittstelle)
├── ForwardDrizzleV2CpuKernel     (Referenz, unverändert)
├── ForwardDrizzleV2CudaKernel    (bit-gleich, unverändert)
└── ForwardDrizzleV2MetalKernel   (neu, float32, Toleranz)
        └── Impl in Objective-C++ (forward_drizzle_metal_device.mm)
                └── Shader (forward_drizzle_metal.metal, vorab übersetzt)
```

Neue Dateien:

| Datei | Inhalt |
|---|---|
| `include/tile_compile/reconstruction/forward_drizzle_metal.hpp` | `ForwardDrizzleV2MetalKernel`, `forward_drizzle_metal_runtime_available()`, Gerätespeicher-Abfrage, Coverage-Einstieg, `ForwardDrizzleMetalError` |
| `src/reconstruction/forward_drizzle_metal.cpp` | Stubs für Builds ohne Metal (wie `forward_drizzle_cuda.cpp`) |
| `src/reconstruction/forward_drizzle_metal_device.mm` | Gerät, Puffer, Pipelines, Befehlswarteschlange, Umwandlung der Strukturen |
| `src/reconstruction/forward_drizzle_metal.metal` | die Kernels in Metal Shading Language |
| `include/tile_compile/reconstruction/forward_drizzle_device_math.hpp` | Geometrie und Clip mit Typparameter, von CPU-Studie und Shader-Vorlage geteilt |
| `tests/test_forward_drizzle_metal.cpp` | `[metal-parity]`-Fälle |

Grundsätze:

- **Ein Fehlertyp für den Treiber.** `ForwardDrizzleCudaError` wird zu einem
  gemeinsamen Gerätefehler (Alias für den alten Namen), damit der Neustart auf
  der CPU für beide Geräte denselben Weg nimmt.
- **Puffer im gemeinsamen Speicher.** Der Provider schreibt Quellfenster,
  Samples, Leaves und Qualitätscodes direkt in Metal-Puffer. Die
  Pinned-Slot-Logik des CUDA-Kernels hat kein Gegenstück.
- **Eine Reservierung, dann keine Allokation.** Wie bei CUDA legt `reserve()`
  alle Puffer für die größte Bandhöhe an; `begin_band()` löscht nur.
- **Eine Befehlswarteschlange je Arbeitsbereich.** Die Reihenfolge der Frames
  bleibt die des Treibers; synchronisiert wird nur in `end_pilot()` und
  `finalize()`.

## 6. Numerik-Vertrag des Metal-Backends

float32 ist an den meisten Stellen unkritisch. An vier Stellen entsteht ohne
Gegenmaßnahme mehr als Rauschen in der letzten Stelle.

| Nr. | Stelle | Problem | Maßnahme |
|---|---|---|---|
| N1 | Koordinaten der Vierecke | Bei internen Koordinaten über 8192 löst float32 nur noch auf rund ein Tausendstel Pixel auf; die Flächen aus dem Polygon-Clip werden ungenau. | Kachel-relative Geometrie: Der Host rechnet je Kachel (z. B. 128 × 128 Quellpixel) die Basis in fp64 und trennt sie in ganzzahlige Zellkoordinate und Bruchteil. Der Shader rechnet nur Zuwächse relativ zur Basis. Die Leaves des Geometrie-Caches wandelt der Host genauso (ganzzahliger Ursprung, lokale Ecken als `float`). |
| N2 | Quadratsummen (`accB2`, `covB2`, `w2`, `cb2`) und daraus gebildete Differenzen | Auslöschung fast gleich großer Zahlen. | Diese Akkumulatoren als Zwei-float-Paar führen (kompensierte Summe). Die übrigen bleiben einfache `float`. |
| N3 | Lokale Warp-Inversion (`d_invert_local`, Toleranz `tol_px = 1e-3`) | In Canvas-Koordinaten liegt die Auflösung von float32 in der Größe der Toleranz; Verwerfen eines Samples könnte kippen. | Erste Stufe: Lokale Frames laufen auf Metal nur über den Geometrie-Cache (`accumulate_frame_cached_leaves`), dessen Leaves die CPU in fp64 baut. `accumulate_frame_local_window` meldet auf Metal „nicht unterstützt" und der Treiber nimmt den Cache-Pfad. Ob das die Produktion vollständig abdeckt, klärt M1. |
| N4 | Clip-Schwellen (Median ± σ·MAD), Bimodal-Veto, Pilot-Grenzen | Werte knapp an einer Schwelle fallen auf die andere Seite. | Wird hingenommen (E1). Die Tests zählen die abweichenden Entscheidungen und begrenzen ihren Anteil. |

Was exakt bleibt, weil es ganzzahlig ist oder auf dem Host gerechnet wird:
CFA-Kanal je Quellpixel, Reservoir-Auswahl (`splitmix64` je Frame),
Sortierreihenfolge bei Gleichstand (Schlüssel `(x, order)`), alle Zähler,
Support- und Footprint-Masken.

**Toleranzklasse.** Die Metal-Tests prüfen gegen `cpu_v2`:

- `value`, `b`, `n_eff`, `confidence`: relative Abweichung unter einer Schwelle,
  die M2 aus der float32-Studie festlegt (Erwartung: Größenordnung 1e-5);
- `contributors` und `robust_state`: gleich bis auf einen begrenzten Anteil der
  Pixel (Schwelle aus M2);
- Masken, `geometry_fraction`, Zähler der Statistik: gleich, soweit sie nicht
  von einer Flächenschwelle abhängen;
- Endbild eines echten Laufs: Vergleich über das `compare`-Kommando des Runners.

## 7. Store, Resume und Provenienz

- **Kein Mischen.** Der Store vermerkt das Backend, das eine Generation
  geschrieben hat (`cpu_v2`, `cuda_v2`, `metal_v2`). `cpu_v2` und `cuda_v2`
  bleiben untereinander austauschbar. Ein Resume mit `metal_v2` auf einen Store
  anderer Herkunft, oder umgekehrt, verwirft die Bänder und beginnt die Phase
  neu. Fail-closed, wie die bestehenden Resume-Verträge.
- **`plan_hash`.** Der feste Gerätebedarf für Metal ist ein eigener Wert und
  geht wie der CUDA-Wert in die Band-Geometrie ein. Ein Wechsel des Backends
  ändert damit ohnehin den Plan.
- **Neustart auf der CPU.** Nach einem Gerätefehler schreibt `cpu_v2` die ganze
  Phase neu; ein halber Metal-Stand bleibt nie stehen.
- **Run-Report und `artifacts/forward_drizzle.json`.** Das gewählte Backend,
  der Gerätename und die Toleranzklasse werden vermerkt, damit zwei Läufe
  vergleichbar bleiben.

## 8. Speicher

GPU und Host teilen sich den Speicher. Die Band-Planung nimmt heute
`min(host_budget / 2, 2 GiB Gerät)`. Maßgeblich ist das kleinere Zielgerät mit
8 GB: System, Host-Budget und Arbeitsbereich müssen dort zusammen in den
Speicher passen, ohne dass das System auslagert. Der CUDA-Wert von 2 GiB ist
dafür zu groß. Der feste Gerätebedarf für Metal wird kleiner; den Wert legt M0
aus der Messung auf dem Testrechner fest (P5). Der M1 Max bekommt denselben
Plan.

- Der Metal-Arbeitsbereich braucht je Pixel etwa die Hälfte des CUDA-Bedarfs,
  weil die Frame-Ebenen und die meisten Akkumulatoren `float` statt `double`
  sind. Die Zwei-float-Akkumulatoren aus N2 bleiben bei 8 Byte.
- Der feste Gerätebedarf für Metal wird so gewählt, dass Host-Budget,
  Arbeitsbereich und die festen Puffer je Quellpixel zusammen unter dem Budget
  des Laufs (`memory_budget_mb`) bleiben. Er wird nicht zur Laufzeit gemessen,
  damit der Plan resume-stabil bleibt.
- Vor `reserve()` prüft der Kernel die Obergrenzen des Geräts (größte
  Pufferlänge, empfohlene Arbeitsmenge). Passt ein Band nicht, schlägt
  `reserve()` fehl und die Phase läuft auf der CPU.
- Geräte mit mehr Speicher bekommen keinen anderen Plan. Ein größerer Wert ist
  eine spätere Konfigurationsfrage, weil er den `plan_hash` ändert.
- M0 stellt fest, welches `memory_budget_mb` auf 8 GB ohne Auslagern läuft und
  ob die Voreinstellung dafür angepasst werden muss.

## 8a. Testrechner

Das kleinere der beiden Zielgeräte; vorgesehen zum Bauen, Testen und Messen.
Stand vom 2026-12-23:

| Punkt | Stand |
|---|---|
| Gerät | Apple M2, 8 GB, 10 GPU-Kerne, Metal 3, macOS 15.7 |
| Werkzeuge | Xcode 26.2 mit Metal-Toolchain, Apple clang 17; über Homebrew cmake, ninja, pkg-config, libomp, openssl@3 |
| Einrichtung | Am 2026-12-23 probeweise eingerichtet und auf Wunsch des Eigentümers wieder entfernt (Checkout, OpenCV-Build, dafür installierte Homebrew-Pakete). Der Rechner hat derzeit keinen Checkout und es fehlen wieder eigen, cfitsio, yaml-cpp, nlohmann-json und OpenCV. |
| Befund des Probe-Builds | `tile_compile_runner` und `tile_compile_cli` bauten mit einem minimalen, statischen OpenCV 4.12.0 (Optionen des Release-Workflows, zusätzlich `-DWITH_OPENEXR=OFF -DWITH_AVIF=OFF`, weil es sonst Homebrew-Bibliotheken einbindet; die Homebrew-Formel `opencv` zieht Qt, VTK und ffmpeg nach). CMake fand OpenMP nicht, obwohl `libomp` installiert ist: Der Build lief ohne OpenMP (M0 Punkt 2 trifft zu, im Run-Report noch zu bestätigen). Die Tests wurden nicht gebaut (Catch2 nicht gefunden). |
| Platte | rund 14 GiB frei; reicht für Build und Fixtures, für einen realen Datensatz mit Store muss Platz geschaffen werden |
| Speicher | der Auslagerungsspeicher war im Leerlauf schon weitgehend belegt; Messungen brauchen ein sonst unbenutztes System |

In einer ssh-Sitzung ohne Login-Shell liegt Homebrew nicht im Suchpfad; die
Aufrufe setzen ihn selbst.

## 9. Arbeitspakete

Reihenfolge wie nummeriert. Jedes Paket hat ein Ergebnis, an dem es gemessen
wird. M0 bis M2 und Teile von M3 und M8 laufen unter Linux; ab M4 braucht es
einen Mac.

### M0 — Bestandsaufnahme auf dem Mac

0. Testrechner vorbereiten: fehlende Bibliotheken installieren, Repository
   auschecken, Platz für einen Datensatz schaffen (Abschnitt 8a).
1. Lauf eines realen Datensatzes mit `cpu_v2` auf dem Testrechner, Phasenzeiten aus
   dem Run-Report. Gesucht: Anteil von FORWARD_DRIZZLE und SAMPLING_GEOMETRY an
   der Gesamtzeit, und innerhalb von FORWARD_DRIZZLE die Anteile von Scatter und
   Fold (`cpu_scatter_seconds`, `cpu_fold_seconds`) gegen Lesen und Schreiben.
2. Prüfen, ob der macOS-Build OpenMP hat. Der Release-Workflow installiert kein
   `libomp`, und `omp_effective_threads` gibt ohne OpenMP immer 1 zurück. Trifft
   das zu, läuft `cpu_v2` auf dem Mac heute mit einem Thread
   (`max_scatter_threads_used` im Report zeigt es).
3. Die Metal-Fragen aus Abschnitt 10 mit einem kleinen Testprogramm klären.

**Ergebnis:** Zahlen für den Vergleich und eine Liste der bestätigten
Metal-Eigenschaften. Fehlt OpenMP, wird zuerst `libomp` in Build und Paket
aufgenommen und neu gemessen; das hilft unabhängig von Metal und verschiebt die
Vergleichszahl.

### M1 — Abgrenzung der Produktionspfade

1. Für jeden `accumulate_*`-Einstieg feststellen, unter welcher Konfiguration
   der Treiber ihn wählt (Treiber Zeile 340–375).
2. Festlegen, welche Einstiege Metal in der ersten Stufe anbietet. Vorschlag:
   Affin-Samples, Cache-Leaves, `skip_frame`, `end_pilot`, `finalize`; die
   Affin-Stücke nur, wenn die Produktion sie ohne Samples-Pfad noch braucht;
   lokale Frames nur über den Cache (N3).
3. Für jeden nicht angebotenen Einstieg das Verhalten festlegen: Der Kernel
   meldet es vor dem ersten Frame, und die Phase läuft auf der CPU.

**Ergebnis:** eine Tabelle Einstieg → angeboten/abgelehnt, im Kopf von
`forward_drizzle_metal.hpp`.

### M2 — Gemeinsame Geräte-Mathematik und float32-Studie (Linux)

1. Polygon-Clip, Viereck-Bounding-Box, CFA-Kanal, Sigma²-Modell, Hazen-Perzentil,
   Median/MAD-Clip, Bimodal-Veto und Profil-Reduktion aus dem `.cu` in
   `forward_drizzle_device_math.hpp` herauslösen, mit einem Typparameter für die
   Gleitkommazahl. Der CUDA-Code bindet die Datei mit `double` ein; die
   bestehenden `[cuda-parity]`-Tests müssen unverändert bestehen.
2. Einen float32-Kernel als reinen CPU-Code bauen (nur für Tests), der dieselbe
   Schnittstelle bedient und die Maßnahmen N1 und N2 enthält.
3. Auf den vorhandenen Test-Fixtures messen: Abweichung der Werte, Anteil
   abweichender Clip-Entscheidungen, jeweils mit und ohne N1/N2.

**Ergebnis:** die Schwellen der Toleranzklasse aus Abschnitt 6, und der Beleg,
dass N1 und N2 nötig und ausreichend sind. Dieser CPU-float32-Kernel ist danach
das Orakel für Metal: Metal muss ihm sehr viel näher sein als `cpu_v2`, weil
beide dieselbe Rechnung in derselben Genauigkeit ausführen.

### M3 — Build und Backend-Auswahl

1. CMake: Option `TILE_COMPILE_ENABLE_METAL` (Standard an auf Apple Silicon),
   Objective-C++ aktivieren, Shader vorab zu einer Bibliothek übersetzen und
   neben die Programme legen, Frameworks Metal und Foundation binden.
2. Die neuen Übersetzungseinheiten in die Liste mit `-ffp-contract=off`
   aufnehmen, soweit sie Host-Geometrie rechnen (N1).
3. `AccelerationBackend::metal`, Name `metal`, Fähigkeit
   `tile_compile_with_metal`, Reihenfolge bei `auto`:
   `cuda`, `metal`, `opencv_cuda`, `opencv_opencl`, `cpu`. `metal` gilt nur für
   FORWARD_DRIZZLE.
4. Konfiguration: `runtime_limits.acceleration_backend` nimmt `metal` an
   (`io/config.cpp`, `preprocessing/contract.cpp`, Schema-Dateien).
5. Build-Info: Feature-Flag `metal=` neben `cuda=`.

**Ergebnis:** Ein Build auf dem Mac mit Stub-Kernel, der sich sauber ablehnt;
`test_acceleration_backend.cpp` deckt die neue Auswahl ab. Unter Linux und
Windows ändert sich nichts.

### M4 — Hostschicht

1. Gerät wählen, Verfügbarkeit und Speichergrenzen abfragen.
2. Pufferverwaltung nach dem Muster von `Impl` im CUDA-Kernel, mit den
   Metal-Layouts aus H2.
3. Pipelines je Kernel, einmal beim ersten `reserve()` gebaut.
4. Fehlerbehandlung: Jeder Fehler eines Befehlspuffers wird zum Gerätefehler
   mit Klartext in `last_device_error()`.
5. Zeitmessung über die Zeitstempel der Befehlspuffer für `kernel_seconds`.

**Ergebnis:** `reserve()`, `begin_band()` und ein leeres `finalize()` laufen;
die Speicherabrechnung (`reserved_device_bytes`) stimmt mit der Planung überein.

### M5 — Coverage

1. `k_affine_coverage_gather` als erster Kernel. Er ist reine Geometrie, hat ein
   bestehendes Harness und prüft N1 isoliert.
2. Einbau in `sampling_geometry.cpp` neben dem CUDA-Zweig; der Schalter
   `TC_COVERAGE_DISABLE_CUDA` bekommt ein Gegenstück.

**Ergebnis:** Coverage-Ebenen innerhalb der Toleranz. Zu entscheiden nach der
Messung: Die Coverage bestimmt die Masken von SAMPLING_GEOMETRY. Weichen Masken
an Rändern ab, bleibt die Coverage auf der CPU und Metal beschleunigt nur
FORWARD_DRIZZLE.

### M6 — Scatter und Fold

1. `k_scatter_v2_samples` und `k_scatter_v2_cached` mit der Akkumulation aus H3.
   Zuerst die Compare-Exchange-Variante; wenn sie auf dem Testrechner zu langsam ist,
   Gather je Zielzelle wie beim Coverage-Kernel.
2. Ebenen löschen, `k_fold_accumulate_v2` mit Reservoir, Support- und
   Footprint-Masken, Zählern als 32-Bit-Paaren.
3. Qualitätsströme (gepackte Codes und Veto-Bytes) für Profile.

**Ergebnis:** Nach dem letzten Frame eines Bandes stimmen Akkumulatoren und
Reservoir-Inhalt mit dem CPU-float32-Orakel überein; Zähler und Masken exakt.

### M7 — Finalize, Frame-Rejection, Full-Frame-Schätzer

1. `k_finalize_v2` mit Sortierung, Median/MAD-Clip, Bimodal-Veto, Profilen.
2. Die drei Kernels der gemeinsamen Frame-Rejection.
3. `k_full_seed` und `k_full_apply`.
4. Host: Ergebnisse von `float` in `ForwardDrizzleV2PixelResult` und
   `ForwardDrizzleV2ProfileResult` wandeln.

**Ergebnis:** Alle `[metal-parity]`-Fälle bestehen in der Toleranzklasse; ein
Band läuft von `reserve()` bis `finalize()`.

### M8 — Treiber, Store, Planung

1. Treiber: `prefer_cuda` wird zu einer Geräteauswahl; Fehlerweg wie bisher.
2. Fester Gerätebedarf für Metal in `make_forward_drizzle_v2_run_plan`.
3. Backend-Vermerk im Store und die Regel „kein Mischen" aus Abschnitt 7.
4. Fehlerinjektion wie im Test „gate10 cuda fault restarts on cpu".

**Ergebnis:** `tile_compile_runner reconstruct` läuft auf dem Mac mit
`acceleration_backend: metal` durch; Resume innerhalb von Metal funktioniert,
Resume über die Backend-Grenze beginnt die Phase neu.

### M9 — Läufe auf den Zielgeräten, Paket, Dokumentation

1. Echter Lauf auf dem Testrechner (M2, 8 GB): Metal gegen `cpu_v2`, Vergleich
   über `compare`, Phasenzeiten gegen M0.
2. Derselbe Lauf auf einem M1 Max.
3. macOS-Paket: Shader-Bibliothek ins Bundle, `build_local_macos.sh` und
   Release-Workflow anpassen; nur die Apple-Silicon-Variante baut mit Metal.
4. Frontend und Backend: Auswahl und Anzeige des Backends, i18n.
5. Dokumentation: Konfigurationsreferenz (`acceleration_backend`),
   `docs/reference/build.md`, Changelog. Der Satz „CUDA is not practical" für
   macOS wird durch den Hinweis auf Metal ersetzt.

**Ergebnis:** Der Lauf endet auf beiden Zielgeräten ohne Rückfall auf die CPU,
und das Endbild liegt in der Toleranz. Die Phasenzeiten werden gemessen und
vermerkt; sie sind keine Bedingung. Ist Metal auf einem Gerät nicht schneller
als `cpu_v2` mit OpenMP, bleibt `metal` aus der `auto`-Reihenfolge heraus und
wird nur auf ausdrücklichen Wunsch gewählt (Frage 2 in Abschnitt 12).

## 10. Zu prüfen (M0)

Diese Punkte stammen aus Kenntnis von Metal, nicht aus einer Prüfung auf dem
Gerät.

| Nr. | Frage | Bedeutung |
|---|---|---|
| P1 | Gibt es 64-Bit-Ganzzahlen im Shader auf beiden Zielgeräten? | Sonst alle Zähler und Masken als 32-Bit-Paare (der Plan nimmt das ohnehin an). |
| P2 | Welche atomaren Typen und Operationen gibt es (32-Bit-Compare-Exchange, atomare `float`)? | Entscheidet zwischen Scatter mit Compare-Exchange und Gather (H3). |
| P3 | Wie wird Fast-Math beim Übersetzen und beim Laden abgeschaltet, und gilt das auch für das Zusammenziehen von `a*b+c`? | NaN-Prüfungen und Wiederholbarkeit (H7). |
| P4 | Wie groß darf der Stapel eines Kernel-Threads sein? | Sortierfelder für 128 Einträge in Finalize (H6). |
| P5 | Größte Pufferlänge und empfohlene Arbeitsmenge auf 8 GB, und welcher Gerätebedarf läuft neben dem Host-Budget ohne Auslagern? | Fester Gerätebedarf (Abschnitt 8). |
| P6 | Haben die macOS-Runner des Release-Workflows ein Metal-Gerät? | Ob `[metal-parity]` in der CI läuft oder nur lokal. Ohne Gerät überspringen sich die Tests wie die CUDA-Tests. |
| P7 | Sind zwei Läufe desselben Kernels auf demselben Gerät bit-gleich? | Die Compare-Exchange-Summe hängt von der Reihenfolge ab; Gather wäre wiederholbar. Wichtig für Resume innerhalb von Metal. |

## 11. Risiken

| Risiko | Auswirkung | Umgang |
|---|---|---|
| Der GPU-Anteil der Phase ist auf dem Mac klein (Lesen und Schreiben dominieren). | Metal bringt wenig. | M0 misst es vor jeder Entwicklung. |
| `cpu_v2` läuft heute ohne OpenMP auf dem Mac. | Der größte Gewinn liegt dann im CPU-Pfad. | M0 Punkt 2; `libomp` zuerst. |
| Scatter mit Compare-Exchange ist auf den Zielgeräten langsam. | Kein Gewinn im teuersten Kernel. | Gather-Variante (M6). |
| Metal-Läufe sind nicht wiederholbar (P7). | Resume innerhalb von Metal liefert an der Bandgrenze andere letzte Stellen. | Gather-Variante, oder Resume mit Metal beginnt die Phase immer neu. |
| Die Abweichung ist an Bildrändern oder bei wenigen Frames größer als erwartet. | Sichtbare Unterschiede zu `cpu_v2`. | M2 misst es auf Fixtures mit wenigen Frames; die Coverage bleibt notfalls auf der CPU (M5). |
| Zwei Gerätekernels müssen bei jeder Änderung der Methode nachgezogen werden. | Dauerhafter Pflegeaufwand. | Gemeinsame Geräte-Mathematik aus M2; neue Funktionen erst in CPU, dann in beiden Geräten, mit Tests je Gerät. |
| Kein M1 Max erreichbar. | Der Lauf aus M9 Punkt 2 steht; Unterschiede der GPU-Generation (P1, P2, P4) bleiben auf dem M1 Max ungeprüft. | Vor M9 zu klären; alles andere läuft auf dem Testrechner. |
| Auf 8 GB werden die Bänder so klein, dass Lesen und Schreiben dominieren. | Metal bringt dort wenig. | M0 legt den Gerätebedarf fest und misst die Anteile. |
| Der Testrechner ist nicht frei (Platte, Auslagerungsspeicher). | Messungen sind nicht belastbar. | Vor M0 aufräumen; Messläufe auf sonst unbenutztem System. |

## 12. Offene Fragen an den Eigentümer

1. Teilweise beantwortet (2026-12-23): Gebaut, getestet und gemessen wird auf
   dem Testrechner aus Abschnitt 8a. Offen: Welcher M1 Max steht für den Lauf
   aus M9 zur Verfügung, und wer führt ihn dort aus?
2. Soll `metal` nach den Läufen aus M9 in `auto` stehen, oder nur auf
   ausdrückliche Wahl laufen?
3. Wenn M0 zeigt, dass der macOS-Build kein OpenMP hat: `libomp` als
   zusätzliche Abhängigkeit ins macOS-Paket aufnehmen?

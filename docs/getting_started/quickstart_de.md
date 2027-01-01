# Schnellstart

## Installation

### Option 1: Vorgefertigte Binaries (Schnellster Weg)

Von [GitHub Releases](https://github.com/jeamy/tile_compile/releases) herunterladen:

```bash
# Linux (GUI3 mit Web-Oberfläche)
curl -L -o tile_compile.zip \
  https://github.com/jeamy/tile_compile/releases/latest/download/tile_compile_gui3-linux-v0.6.3.zip
unzip tile_compile.zip
cd tile_compile_gui3-linux-v0.6.3

# GUI3 starten (Browser öffnet sich automatisch)
./start_gui3.sh  # http://127.0.0.1:8080/
```

### Option 2: Aus dem Quellcode bauen

```bash
# Repository klonen
git clone https://github.com/jeamy/tile_compile.git
cd tile_compile

# C++-Pipeline bauen
cd tile_compile_cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)

# Optional: Web-Backend (aus tile_compile_cpp/build)
cd ../../web_backend_cpp
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)
```

## Ablauf im Browser

1. **Lights** — Ordner mit FITS-Lights wählen und **Scannen** drücken
2. **Kalibrierung** und **Parameter** — freiwillig: Dark, Bias und Flat angeben, eine Situation wählen oder ein Preset laden
3. **Run-Monitor** — **Neuer Lauf** drücken, Prüfung lesen, **Jetzt starten**, Phasen verfolgen
4. **Statistik** und **Live-Editor** — Ergebnis und Prüfpunkte ansehen, Bild bearbeiten und exportieren; alle Dateien liegen in `runs/<run_id>/outputs/`

Vollständige Anleitung, auch für Telefon und Tablet: [Web v4 Benutzerhandbuch](../web_v4_user_guide_de.md). Die alte Oberfläche: [GUI3 Benutzerhandbuch](../gui3_user_guide_de.md)

Wenn `runtime_limits.acceleration_backend: auto` verwendet wird, zeigen die
Live-Fortschrittsmeldungen die effektiv genutzten Ausführungsressourcen, z.B.:

```text
PREWARP | progress (50%) | cpu_workers=8 gpu=yes backend=opencv_cuda
REGISTRATION | progress (50%) | cpu_workers=8 gpu=no backend=cpu
```

Die GPU ist optional; `gpu=no` bei REGISTRATION ist normal. Alle ausgewählten
Phasen-Backends in `runs/<run_id>/artifacts/acceleration_context.json` überprüfen.

## CLI — Erster Run

```bash
./tile_compile_cpp/build/tile_compile_runner \
  reconstruct \
  --config tile_compile_cpp/tile_compile.yaml \
  --input-dir /pfad/zu/lights \
  --runs-dir ./runs
```

## Run fortsetzen (Resume)

```bash
./tile_compile_cpp/build/tile_compile_runner \
  resume-reconstruction \
  --run-dir runs/<run_id> \
  --from-phase PCC
```

Siehe [CLI-Referenz](cli_reference.md) für alle Befehle.

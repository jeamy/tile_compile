# tile_compile GUI3 Release-Bundle

Dieses Verzeichnis enthält die Starter-Skripte und Paketierungshilfen für das GUI3-Release-Bundle. Es besteht aus der Oberfläche (`web_frontend_v4/`), der alten Oberfläche (`web_frontend_v3/`), dem Crow/C++-Backend und dem nativen C++-Runner/CLI.

## Bundle-Layout

Das generierte Release-Archiv enthält:

- `start_gui.sh` für Linux
- `start_gui.command` für macOS
- `start_gui.bat` und `start_gui.ps1` für Windows
- `payload/` mit:
  - `web_backend_cpp/`
  - `web_frontend_v3/`
  - `web_frontend_v4/`, wenn es beim Bauen vorhanden war
  - `tile_compile_cpp/build/` mit `tile_compile_runner` und `tile_compile_cli`
  - `web_backend_cpp/build/` mit `tile_compile_web_backend`
  - `tile_compile_cpp/lib/` mit gebündelten nativen Runtime-Bibliotheken
  - `tile_compile_cpp/examples/`
  - `tile_compile_cpp/tile_compile.yaml`
  - `tile_compile_cpp/tile_compile.schema.yaml`
  - `tile_compile_cpp/tile_compile.schema.json`

Die Starter antworten nur diesem Rechner. `--host 0.0.0.0` öffnet die GUI für Heimnetz und VPN, für Telefon und Tablet; eine Anmeldung gibt es nicht, jeder in diesen Netzen kann sie also benutzen.

## Erster Start

Der Starter läuft nicht dauerhaft direkt aus dem entpackten Archiv. Beim Start kopiert er die gebündelte Payload in ein benutzerspezifisches Installationsverzeichnis:

- Linux/macOS: `~/tilecompile`
- Windows: `%USERPROFILE%\\tilecompile`

Anschließend:

1. kopiert er die gebündelte Payload in das Benutzerverzeichnis
2. verwendet die gebündelten nativen Bibliotheken weiter
3. startet das Crow-Backend im Vordergrund
4. öffnet den Browser auf der Oberfläche (`/ui/`); die alte Oberfläche (v3) liegt unter `/v3/`

Es wird keine Python-Runtime, keine virtuelle Umgebung und keine pip-Installation im produktiven Release-Pfad benötigt.

Das Backend wird bewusst unter der Starter-Shell gestartet, damit das Terminal-Fenster nach dem Start verbunden bleibt und der Server direkt mit `Ctrl+C` auf Linux/macOS oder im Starter-Konsolenfenster auf Windows gestoppt werden kann.

## Mindestbetriebssysteme

Aktuelle praktische Mindestvoraussetzungen für die gepackten GUI3-Release-Bundles:

- Linux: x86_64-Linux mit `glibc >= 2.39` (der aktuelle Release-Workflow baut auf Ubuntu 24.04; Ubuntu 24.04 oder äquivalent ist die sichere Basis)
- macOS: macOS 15
- Windows: Windows 10 x64 oder neuer

Hinweise:

- macOS-Release-Bundles werden mit explizitem Deployment-Target gebaut und sind ab macOS 15 lauffähig, nicht nur auf der exakten Build-Host-Version.
- Linux-Kompatibilität unterhalb der CI-Build-Basis ist für die aktuellen ZIP-Bundles nicht garantiert, da `glibc` nicht gebündelt wird.
- Windows-Paketierung wird auf `windows-2022` gebaut und per Smoke-Test geprüft; Windows 10/11 x64 ist die vorgesehene Basis.

## Build-Abhängigkeiten

Die aktuellen nativen C++-Build-Voraussetzungen für das GUI3-Release sind:

- Linux: `libcurl4-openssl-dev`
- macOS: `libcurl` (im macOS SDK enthalten, kein Homebrew-Paket nötig)
- Windows MSYS2 (UCRT64): `mingw-w64-ucrt-x86_64-curl`

Weitere Kern-Abhängigkeiten umfassen Eigen, OpenCV, cfitsio, yaml-cpp, nlohmann-json und OpenSSL.

macOS-Hinweise:

- `packaging/gui3/build_local_macos.sh` erfordert `xcode-select --install`, `cmake`, `ninja`, `pkg-config` und `python3`.
- Auf macOS 12 wird die Standard-`opencv`-Formel von Homebrew nicht unterstützt. Der Homebrew-basierte Paketierungspfad erfordert daher faktisch macOS 15, sofern OpenCV nicht aus einer anderen funktionierenden Installation bereitgestellt wird.
- Die gebündelte asio-Version ist nicht mit OpenSSL 4 kompatibel. `openssl@3` installieren und OpenSSL-4-Header aus `/opt/homebrew/include` fernhalten (`brew unlink openssl@4`). Das Skript setzt `OPENSSL_ROOT_DIR` automatisch, wenn `openssl@3` vorhanden ist.
- Der Release-Workflow baut ein minimales statisches OpenCV 4 (core, imgproc, imgcodecs, calib3d, features2d, flann, photo) statt der Homebrew-Formel, deren Abhängigkeitsbaum (numpy/ffmpeg/qt/vtk) auf den Runner-Images regelmäßig bricht. Für lokale Builds funktioniert `brew install opencv`, oder `OpenCV_DIR` auf eine beliebige OpenCV-4-Installation setzen.

## CI-Workflow

Der GitHub-Actions-Workflow ist:

- `.github/workflows/release-tile-compile-gui3.yml`

Er baut die Runner-Binaries und das Crow-Backend, bündelt die GUI3-Dateien, kopiert native Runtime-Bibliotheken, führt einen Smoke-Test durch und lädt die Release-ZIP-Artefakte hoch, benannt `tile_compile_gui-<plattform>-<tag>`. Was bei einem Release von Hand umzustellen ist: [Build-Referenz](../../docs/reference/build.md#release-build--packaging).

## Lokale Paketierung

Um das Release-Paketieren lokal zu reproduzieren, verwenden Sie die Skripte in diesem Verzeichnis:

- Linux: `packaging/gui3/build_local_linux.sh`
- macOS: `packaging/gui3/build_local_macos.sh`
- Windows (MSYS2 UCRT64): `packaging/gui3/build_local_windows_msys2.sh`

Sie spiegeln den Release-Workflow eng:

1. `tile_compile_cpp` bauen (`tile_compile_runner`, `tile_compile_cli`)
2. `tile_compile_web_backend` bauen
3. GUI3-Bundle mit `payload/` zusammenstellen
4. native Runtime-Bibliotheken sammeln
5. Smoke-Test gegen `/api/app/state` ausführen
6. ZIP-Artefakt in `artifacts/` erzeugen

Beispiele:

```bash
packaging/gui3/build_local_linux.sh --tag dev
packaging/gui3/build_local_macos.sh --tag dev
packaging/gui3/build_local_windows_msys2.sh --tag dev
```

Allgemeine Optionen:

- `--skip-build` – vorhandene Build-Verzeichnisse wiederverwenden
- `--skip-smoke` – Start-Test überspringen
- `--build-type <type>` – CMake-Konfiguration wechseln
- `--port <port>` – Port für den Smoke-Test ändern

## Umgebungsvariablen-Beispiel

Eine Beispiel-Umgebungsdatei ist verfügbar unter:

- `packaging/gui3/.env.example`

Sie dokumentiert die unterstützten GUI3-Starter-Variablen und die Backend-Speicher-Guard-Limits.
Die Starter-Skripte laden diese Datei nicht automatisch; sourcen Sie sie manuell vor dem Start von GUI3, wenn Sie Defaults überschreiben möchten.

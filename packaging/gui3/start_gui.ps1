$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$PayloadDir = Join-Path $ScriptDir "payload"
$InstallRoot = Join-Path $env:USERPROFILE "tilecompile"
$LogDir = Join-Path $InstallRoot "logs"
$RunsDir = Join-Path $InstallRoot "runs"
$Port = if ($env:TILE_COMPILE_GUI3_PORT) { [int]$env:TILE_COMPILE_GUI3_PORT } else { 8080 }
$HostName = "127.0.0.1"
# --host 0.0.0.0 opens it to the own network, without a login.
for ($i = 0; $i -lt $args.Count - 1; $i++) {
  if ($args[$i] -eq "--host" -or $args[$i] -eq "-host") { $HostName = [string]$args[$i + 1] }
}
$OpenHost = if ($HostName -eq "0.0.0.0") { "127.0.0.1" } else { $HostName }
$Url = "http://${OpenHost}:${Port}/"
$BackendBin = Join-Path $InstallRoot "web_backend_cpp\build\tile_compile_web_backend.exe"

function Write-Info($Message) {
  Write-Host "[gui3] $Message"
}

function Test-ServerReady {
  try {
    $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
    return $response.StatusCode -lt 500
  } catch {
    return $false
  }
}

function Open-BrowserIfEnabled {
  if ($env:TILE_COMPILE_GUI3_NO_BROWSER -eq "1") {
    return
  }
  Start-Process $Url
}

function Sync-Payload {
  New-Item -ItemType Directory -Path $InstallRoot -Force | Out-Null
  
  # Check if this is an update (installation already exists)
  $IsUpdate = $false
  if ((Test-Path (Join-Path $InstallRoot "web_backend_cpp")) -or 
      (Test-Path (Join-Path $InstallRoot "web_frontend_v3")) -or 
      (Test-Path (Join-Path $InstallRoot "tile_compile_cpp"))) {
    $IsUpdate = $true
    Write-Info "Existierende Installation gefunden - fuehre selektives Update durch"
  } else {
    Write-Info "Neue Installation - kopiere alle Dateien"
  }
  
  if ($IsUpdate) {
    # Selective update: only replace app directories, preserve user data
    # Values, orders and config versions lie in the backend's runtime folder. Older releases kept it
    # among the app files, where an update would delete it.
    $OldRuntime = Join-Path $InstallRoot "web_backend_cpp\runtime"
    $NewRuntime = Join-Path $InstallRoot "runtime"
    if ((Test-Path $OldRuntime) -and -not (Test-Path $NewRuntime)) {
      Move-Item -Path $OldRuntime -Destination $NewRuntime
    }
    # Remove old app directories
    $AppDirs = @("web_frontend_v3", "web_frontend_v4", "web_backend_cpp", "tile_compile_cpp", "agent_service")
    foreach ($dir in $AppDirs) {
      $targetDir = Join-Path $InstallRoot $dir
      if (Test-Path $targetDir) {
        Remove-Item -Path $targetDir -Recurse -Force
      }
    }
    
    # Copy only app directories from payload
    foreach ($dir in $AppDirs) {
      $sourceDir = Join-Path $PayloadDir $dir
      $targetDir = Join-Path $InstallRoot $dir
      if (Test-Path $sourceDir) {
        $null = robocopy $sourceDir $targetDir /E /NFL /NDL /NJH /NJS /NP
        if ($LASTEXITCODE -ge 8) {
          throw "robocopy fehlgeschlagen fuer $dir (ExitCode=$LASTEXITCODE)"
        }
      }
    }
    
    Write-Info "App-Dateien aktualisiert. User-Daten (configs, runs, astap, pcc) bleiben erhalten."
  } else {
    # Fresh install: mirror everything
    $null = robocopy $PayloadDir $InstallRoot /MIR /NFL /NDL /NJH /NJS /NP
    if ($LASTEXITCODE -ge 8) {
      throw "robocopy fehlgeschlagen (ExitCode=$LASTEXITCODE)"
    }
  }
}

function Install-LauncherScripts {
  # Their names up to v0.6.3.
  Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $InstallRoot "start_gui3.ps1"), (Join-Path $InstallRoot "start_gui3.bat")
  $srcPs1 = Join-Path $ScriptDir "start_gui.ps1"
  $dstPs1 = Join-Path $InstallRoot "start_gui.ps1"
  if (Test-Path $srcPs1) {
    Copy-Item -Path $srcPs1 -Destination $dstPs1 -Force
  }
  $srcBat = Join-Path $ScriptDir "start_gui.bat"
  $dstBat = Join-Path $InstallRoot "start_gui.bat"
  if (Test-Path $srcBat) {
    Copy-Item -Path $srcBat -Destination $dstBat -Force
  }
}

$HasPayload = Test-Path $PayloadDir
$ScriptInInstall = (Test-Path (Join-Path $ScriptDir "web_backend_cpp")) -or (Test-Path (Join-Path $ScriptDir "tile_compile_cpp"))

if ($HasPayload) {
  Sync-Payload
  Install-LauncherScripts
} elseif (-not $ScriptInInstall) {
  throw "payload\ fehlt und Installationslayout unvollstaendig."
}

New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
New-Item -ItemType Directory -Path $RunsDir -Force | Out-Null

if (-not (Test-Path $BackendBin)) {
  throw "Backend-Binary nicht gefunden: $BackendBin"
}

$env:TILE_COMPILE_PROJECT_ROOT = $InstallRoot
$env:TILE_COMPILE_HOST = $HostName
$env:TILE_COMPILE_PORT = "$Port"
$env:TILE_COMPILE_CLI = Join-Path $InstallRoot "tile_compile_cpp\build\tile_compile_cli.exe"
$env:TILE_COMPILE_RUNNER = Join-Path $InstallRoot "tile_compile_cpp\build\tile_compile_runner.exe"
$env:TILE_COMPILE_RUNS_DIR = $RunsDir
$env:TILE_COMPILE_CONFIG = Join-Path $InstallRoot "tile_compile_cpp\tile_compile.yaml"
$env:TILE_COMPILE_SCHEMA = Join-Path $InstallRoot "tile_compile_cpp\tile_compile.schema.yaml"
$env:TILE_COMPILE_PRESETS_DIR = Join-Path $InstallRoot "tile_compile_cpp\examples"
$env:TILE_COMPILE_UI_DIR = Join-Path $InstallRoot "web_frontend_v3"
# An installation that wasn't updated since still has it among the app files.
if (-not $env:TILE_COMPILE_RUNTIME_DIR -and ((Test-Path (Join-Path $InstallRoot "runtime")) -or -not (Test-Path (Join-Path $InstallRoot "web_backend_cpp\runtime")))) {
  $env:TILE_COMPILE_RUNTIME_DIR = Join-Path $InstallRoot "runtime"
}
$AllowedRoots = @($InstallRoot, $env:USERPROFILE)
if ($env:TEMP) { $AllowedRoots += $env:TEMP }
if ($env:TMP -and $env:TMP -ne $env:TEMP) { $AllowedRoots += $env:TMP }
$env:TILE_COMPILE_ALLOWED_ROOTS = ($AllowedRoots | Where-Object { $_ } | Select-Object -Unique) -join ";"
$env:TILE_COMPILE_INPUT_SEARCH_ROOTS = $env:TILE_COMPILE_ALLOWED_ROOTS
if (-not $env:TILE_COMPILE_SIRIL_CATALOG_DIR) {
  $SirilCatDir = Join-Path $env:LOCALAPPDATA "tile_compile\siril_cat1_healpix8_xpsamp"
  if (-not (Test-Path $SirilCatDir)) {
    $SirilCatDir = Join-Path $env:LOCALAPPDATA "siril\siril_cat1_healpix8_xpsamp"
  }
  if (Test-Path $SirilCatDir) {
    $env:TILE_COMPILE_SIRIL_CATALOG_DIR = $SirilCatDir
  }
}
# Optionale Backend-Memory-Guard Overrides:
# TILE_COMPILE_BACKEND_SUBPROCESS_CAPTURE_BYTES (default 1048576)
# TILE_COMPILE_BACKEND_JOB_STDIO_STORE_BYTES (default 131072)
# TILE_COMPILE_BACKEND_SCAN_FRAMES_PREVIEW (default 256)
# TILE_COMPILE_BACKEND_SCAN_PER_DIR_FRAMES_PREVIEW (default 32)
# TILE_COMPILE_BACKEND_SCAN_PER_DIR_RESULTS_PREVIEW (default 64)
# TILE_COMPILE_BACKEND_SCAN_MESSAGES_PREVIEW (default 128)
# TILE_COMPILE_BACKEND_SCAN_COLOR_CANDIDATES_PREVIEW (default 32)
# TILE_COMPILE_BACKEND_REPORT_EVENTS_MAX (default 4096)
# TILE_COMPILE_BACKEND_REPORT_LOG_TAIL (default 128)
# TILE_COMPILE_BACKEND_REPORT_TEXT_BYTES (default 262144)
# TILE_COMPILE_BACKEND_REPORT_JSON_FILE_BYTES (default 4194304)
# TILE_COMPILE_BACKEND_RETAINED_JOBS (default 128)
$LibDir = Join-Path $InstallRoot "tile_compile_cpp\lib"
if (Test-Path $LibDir) {
  if ($env:PATH) {
    $env:PATH = "$LibDir;$env:PATH"
  } else {
    $env:PATH = $LibDir
  }
}

if (Test-ServerReady) {
  Write-Info "GUI3-Backend laeuft bereits."
  Open-BrowserIfEnabled
  exit 0
}

Write-Info "Starte Crow-Backend im Vordergrund auf $Url (Ctrl+C zum Beenden)."
Write-Info "Alte Oberflaeche (v3): ${Url}v3/"
Write-Info ""
Write-Info "Installationsverzeichnis: $InstallRoot"
Write-Info "  - Runs / Ergebnisse:     $RunsDir"
Write-Info "  - Logs:                  $LogDir"
Write-Info "  - Konfigurationen:       $(Join-Path $InstallRoot 'tile_compile_cpp\tile_compile.yaml')"
Write-Info "  - Beispiel-Konfigs:      $(Join-Path $InstallRoot 'tile_compile_cpp\examples')"
Write-Info "User-Daten (Runs, Konfigurationen, ASTAP, PCC) bleiben bei Updates erhalten."
Write-Info ""
$BrowserUrl = $Url
if ($env:TILE_COMPILE_GUI3_NO_BROWSER -ne "1") {
  Start-Job -ScriptBlock {
    param([string]$url)
    for ($i = 0; $i -lt 30; $i++) {
      try {
        $resp = Invoke-WebRequest -Uri $url -UseBasicParsing -TimeoutSec 2
        if ($resp.StatusCode -lt 500) {
          Start-Process $url
          return
        }
      } catch {}
      Start-Sleep -Seconds 1
    }
  } -ArgumentList $BrowserUrl | Out-Null
}

$backendProcess = $null
$exitCode = 0
try {
  $backendProcess = Start-Process -FilePath $BackendBin -WorkingDirectory $InstallRoot -NoNewWindow -PassThru
  Write-Info "Crow-Backend laeuft mit PID $($backendProcess.Id)."
  Wait-Process -Id $backendProcess.Id
  $backendProcess.Refresh()
  $exitCode = $backendProcess.ExitCode
} finally {
  if ($backendProcess) {
    $backendProcess.Refresh()
    if (-not $backendProcess.HasExited) {
      Write-Info "Beende Crow-Backend."
      Stop-Process -Id $backendProcess.Id
      Wait-Process -Id $backendProcess.Id -ErrorAction SilentlyContinue
    }
  }
}

if ($exitCode -ne 0) {
  throw "Backend-Prozess mit ExitCode $exitCode beendet."
}

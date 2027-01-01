@echo off
setlocal enabledelayedexpansion

rem ============================================================
rem  start_gui3_docker.bat  -  Windows equivalent of start_gui3_docker.sh
rem  Starts the tile_compile Docker container with proper mounts.
rem ============================================================

set "SCRIPT_DIR=%~dp0"
if "%SCRIPT_DIR:~-1%"=="\" set "SCRIPT_DIR=%SCRIPT_DIR:~0,-1%"
set "PROJECT_ROOT=%SCRIPT_DIR%"

rem --- Load .env for defaults (INPUT_DIR, RUNS_DIR, HOST_PORT, etc.) ---
set "ENV_FILE=%PROJECT_ROOT%\.env"
if exist "%ENV_FILE%" (
  for /f "usebackq tokens=1,* delims==" %%a in ("%ENV_FILE%") do (
    set "line=%%a"
    if not "!line:~0,1!"=="#" (
      if not "%%a"=="" set "%%a=%%b"
    )
  )
)

set "IMAGE_TAG=tile-compile-web-backend:ubuntu24.04"
if not defined CONTAINER_NAME set "CONTAINER_NAME=tile-compile-web-backend"
if not defined HOST_PORT set "HOST_PORT=8080"
rem Host address the port is published on. 127.0.0.1 keeps the backend (no login) off
rem the LAN and is the condition for the built-in KI and /mcp.
if not defined TILE_COMPILE_DOCKER_BIND set "TILE_COMPILE_DOCKER_BIND=127.0.0.1"
if not defined DATA_DIR set "DATA_DIR=%PROJECT_ROOT%\tmp\docker-data"
if not defined KI_DIR set "KI_DIR=%PROJECT_ROOT%\tmp\docker-ki"
if not defined MCP_TOKEN_FILE set "MCP_TOKEN_FILE=%PROJECT_ROOT%\.tile_compile_mcp_token"
if not defined INPUT_DIR set "INPUT_DIR=%PROJECT_ROOT%\tmp\docker-input"
if not defined RUNS_DIR set "RUNS_DIR=%PROJECT_ROOT%\tmp\docker-runs"
if not defined ASTAP_DATA_DIR set "ASTAP_DATA_DIR=%PROJECT_ROOT%\tmp\docker-astap"
if not defined SIRIL_CATALOG_DIR set "SIRIL_CATALOG_DIR=%PROJECT_ROOT%\tmp\docker-siril"
set "DO_BUILD=1"

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--image-tag" ( set "IMAGE_TAG=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--name" ( set "CONTAINER_NAME=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--port" ( set "HOST_PORT=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--bind" ( set "TILE_COMPILE_DOCKER_BIND=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--network" ( set "TILE_COMPILE_NETWORK=1" & set "TILE_COMPILE_DOCKER_BIND=0.0.0.0" & shift & goto parse_args )
if /i "%~1"=="--input-dir" ( set "INPUT_DIR=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--runs-dir" ( set "RUNS_DIR=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--no-build" ( set "DO_BUILD=0" & shift & goto parse_args )
if /i "%~1"=="-h" ( call :usage & exit /b 0 )
if /i "%~1"=="--help" ( call :usage & exit /b 0 )
echo [docker] Unknown option: %~1
call :usage
exit /b 1
:args_done

if not "%TILE_COMPILE_DOCKER_BIND%"=="127.0.0.1" if not "%TILE_COMPILE_NETWORK%"=="1" (
  echo [docker] Not started: published on %TILE_COMPILE_DOCKER_BIND%, anyone in the network could start and delete runs.
  echo [docker] Use --network to let in paired devices only ^(docs\reference\access.md^).
  exit /b 1
)
if "%TILE_COMPILE_NETWORK%"=="1" if not defined TILE_COMPILE_PUBLIC_ADDRESSES (
  echo [docker] Set TILE_COMPILE_PUBLIC_ADDRESSES to the address of this computer that the phone opens, see ipconfig.
)
if not exist "%DATA_DIR%" mkdir "%DATA_DIR%"
if not exist "%INPUT_DIR%" mkdir "%INPUT_DIR%"
if not exist "%RUNS_DIR%" mkdir "%RUNS_DIR%"

if "%DO_BUILD%"=="1" (
  echo [docker] Building %IMAGE_TAG%
  docker build -t "%IMAGE_TAG%" -f "%PROJECT_ROOT%\docker\ubuntu24.04\Dockerfile" "%PROJECT_ROOT%"
  if errorlevel 1 (
    echo [docker] ERROR: Docker build failed.
    exit /b 1
  )
)

docker ps -a --format "{{.Names}}" | findstr /x "%CONTAINER_NAME%" >nul 2>&1
if not errorlevel 1 (
  echo [docker] Removing existing container %CONTAINER_NAME%
  docker rm -f "%CONTAINER_NAME%" >nul 2>&1
)

set "ALLOWED_ROOTS=/opt/tile_compile:/data/input:/data/runs:/data/astap:/data/siril:/data/app/config:/tmp"
set "MOUNT_EXTRA="

rem KI and /mcp only when the port is published on the host's loopback
rem (docs/api/ki_mcp_contract_de.md, section 8).
set "KI_FLAGS="
if "%TILE_COMPILE_DOCKER_BIND%"=="127.0.0.1" (
  if not defined TILE_COMPILE_MCP_TOKEN (
    if not exist "%MCP_TOKEN_FILE%" (
      powershell -NoProfile -Command "[guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')" > "%MCP_TOKEN_FILE%"
      echo [docker] MCP token written to %MCP_TOKEN_FILE%
    )
    set /p TILE_COMPILE_MCP_TOKEN=<"%MCP_TOKEN_FILE%"
  )
  if not exist "%KI_DIR%" mkdir "%KI_DIR%"
  rem The token is passed by name: its value comes from the environment.
  set "KI_FLAGS=-v "%KI_DIR%:/data/ki" --add-host=host.docker.internal:host-gateway -e TILE_COMPILE_KI_CONTAINER=1 -e TILE_COMPILE_KI_CONFIG_DIR=/data/ki/config -e TILE_COMPILE_KI_DATA_DIR=/data/ki/data -e TILE_COMPILE_MCP_TOKEN"
  rem Provider keys by name only: ANTHROPIC_API_KEY and TILE_COMPILE_KI_<NAME>_KEY (one per offering).
  if defined ANTHROPIC_API_KEY set "KI_FLAGS=!KI_FLAGS! -e ANTHROPIC_API_KEY"
  for /f "tokens=1 delims==" %%V in ('set TILE_COMPILE_KI_ 2^>nul ^| findstr /r /b /c:"TILE_COMPILE_KI_[A-Z0-9_]*_KEY="') do set "KI_FLAGS=!KI_FLAGS! -e %%V"
  echo [docker] KI and /mcp enabled ^(port published on 127.0.0.1 only^)
) else (
  echo [docker] Port published on %TILE_COMPILE_DOCKER_BIND%: built-in KI and /mcp are off
)

echo [docker] Starting %CONTAINER_NAME% on http://127.0.0.1:%HOST_PORT%/ui/
docker run -d ^
  --name "%CONTAINER_NAME%" ^
  -p "%TILE_COMPILE_DOCKER_BIND%:%HOST_PORT%:8080" ^
  -v "%INPUT_DIR%:/data/input" ^
  -v "%RUNS_DIR%:/data/runs" ^
  -v "%ASTAP_DATA_DIR%:/data/astap" ^
  -v "%SIRIL_CATALOG_DIR%:/data/siril" ^
  !KI_FLAGS! ^
  -v "%DATA_DIR%:/data/app" ^
  -e TILE_COMPILE_RUNTIME_DIR="/data/app/runtime" ^
  -e TILE_COMPILE_ALLOWED_ROOTS_FILE="/data/app/runtime/allowed_roots" ^
  -e TILE_COMPILE_CONTAINER=1 ^
  -e TILE_COMPILE_NETWORK="%TILE_COMPILE_NETWORK%" ^
  -e TILE_COMPILE_PUBLIC_PORT="%HOST_PORT%" ^
  -e TILE_COMPILE_PUBLIC_ADDRESSES="%TILE_COMPILE_PUBLIC_ADDRESSES%" ^
  -e TILE_COMPILE_DOCKER_BIND="%TILE_COMPILE_DOCKER_BIND%" ^
  -e TILE_COMPILE_ALLOWED_HOSTS="%TILE_COMPILE_ALLOWED_HOSTS%" ^
  -e TILE_COMPILE_ALLOWED_ORIGINS="%TILE_COMPILE_ALLOWED_ORIGINS%" ^
  -e TILE_COMPILE_PROJECT_ROOT="/opt/tile_compile" ^
  -e TILE_COMPILE_HOST="0.0.0.0" ^
  -e TILE_COMPILE_PORT="8080" ^
  -e TILE_COMPILE_ALLOWED_ROOTS="%ALLOWED_ROOTS%" ^
  -e TILE_COMPILE_RUNS_DIR="/data/runs" ^
  -e TILE_COMPILE_INPUT_DIR="/data/input" ^
  -e TILE_COMPILE_ASTAP_DATA_DIR="/data/astap" ^
  -e TILE_COMPILE_SIRIL_CATALOG_DIR="/data/siril" ^
  -e TILE_COMPILE_UI_DIR="/opt/tile_compile/web_frontend_v3" ^
  -e TILE_COMPILE_CONFIG="/data/app/config/tile_compile.yaml" ^
  -e TILE_COMPILE_SCHEMA="/opt/tile_compile/tile_compile_cpp/tile_compile.schema.yaml" ^
  -e TILE_COMPILE_PRESETS_DIR="/opt/tile_compile/tile_compile_cpp/examples" ^
  -e TILE_COMPILE_CLI="/opt/tile_compile/tile_compile_cpp/build/tile_compile_cli" ^
  -e TILE_COMPILE_RUNNER="/opt/tile_compile/tile_compile_cpp/build/tile_compile_runner" ^
  "%IMAGE_TAG%" >nul

if errorlevel 1 (
  echo [docker] ERROR: docker run failed.
  exit /b 1
)

echo [docker] Container logs:
docker logs --tail 30 "%CONTAINER_NAME%" 2>&1
if "%TILE_COMPILE_NETWORK%"=="1" (
  timeout /t 3 /nobreak >nul
  echo [docker] Open once in the browser of this computer: http://127.0.0.1:%HOST_PORT%/pair/#owner=^<key^> with this key:
  docker exec "%CONTAINER_NAME%" cat /data/app/runtime/access/owner_key
)
echo [docker] Open: http://127.0.0.1:%HOST_PORT%/ui/
exit /b 0

:usage
echo Usage: %~nx0 [options]
echo.
echo Options:
echo   --image-tag ^<tag^>        Docker image tag (default: %IMAGE_TAG%)
echo   --name ^<name^>            Container name (default: %CONTAINER_NAME%)
echo   --port ^<port^>            Host port mapped to container 8080 (default: %HOST_PORT%)
echo   --bind ^<address^>         Host address the port is published on (default: 127.0.0.1);
echo                            anything else needs --network
echo   --network                Let paired phones and tablets in; built-in KI and /mcp are off then
echo   --input-dir ^<path^>       Host input data directory mount (default: %INPUT_DIR%)
echo   --runs-dir ^<path^>        Host runs output directory mount (default: %RUNS_DIR%)
echo   --no-build               Skip docker build
echo   -h, --help               Show this help
goto :eof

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
if not defined KI_DIR set "KI_DIR=%PROJECT_ROOT%\tmp\docker-ki"
if not defined MCP_TOKEN_FILE set "MCP_TOKEN_FILE=%PROJECT_ROOT%\.tile_compile_mcp_token"
if not defined INPUT_DIR set "INPUT_DIR=%PROJECT_ROOT%\tmp\docker-input"
if not defined RUNS_DIR set "RUNS_DIR=%PROJECT_ROOT%\tmp\docker-runs"
if not defined ASTAP_DATA_DIR set "ASTAP_DATA_DIR=%PROJECT_ROOT%\tmp\docker-astap"
if not defined SIRIL_CATALOG_DIR set "SIRIL_CATALOG_DIR=%PROJECT_ROOT%\tmp\docker-siril"
set "NO_AGENT=0"
set "DO_BUILD=1"

:parse_args
if "%~1"=="" goto args_done
if /i "%~1"=="--image-tag" ( set "IMAGE_TAG=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--name" ( set "CONTAINER_NAME=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--port" ( set "HOST_PORT=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--bind" ( set "TILE_COMPILE_DOCKER_BIND=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--input-dir" ( set "INPUT_DIR=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--runs-dir" ( set "RUNS_DIR=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--env-file" ( set "ENV_FILE=%~2" & shift & shift & goto parse_args )
if /i "%~1"=="--no-agent" ( set "NO_AGENT=1" & shift & goto parse_args )
if /i "%~1"=="--no-build" ( set "DO_BUILD=0" & shift & goto parse_args )
if /i "%~1"=="-h" ( call :usage & exit /b 0 )
if /i "%~1"=="--help" ( call :usage & exit /b 0 )
echo [docker] Unknown option: %~1
call :usage
exit /b 1
:args_done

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

set "ALLOWED_ROOTS=/opt/tile_compile:/data/input:/data/runs:/data/astap:/data/siril:/tmp"
set "MOUNT_EXTRA="
set "ENV_FILE_FLAGS="
set "AGENT_FLAGS="

rem Check for .env file(s)
set "ENV_FILE_FLAGS="
if exist "%ENV_FILE%" (
  echo [docker] Mounting .env from %ENV_FILE%
  set "ENV_FILE_FLAGS=-v "%ENV_FILE%:/opt/tile_compile/.env:ro""
) else (
  echo [docker] WARNING: .env not found at %ENV_FILE% - sidecar will run without API keys
)
if "%NO_AGENT%"=="1" (
  set "AGENT_FLAGS=-e TILE_COMPILE_AI_AGENT_AUTOSTART=0"
  echo [docker] PI AI sidecar disabled
)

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
  set "KI_FLAGS=-v "%KI_DIR%:/data/ki" --add-host=host.docker.internal:host-gateway -e TILE_COMPILE_KI_CONTAINER=1 -e TILE_COMPILE_PUBLIC_PORT=%HOST_PORT% -e TILE_COMPILE_KI_CONFIG_DIR=/data/ki/config -e TILE_COMPILE_KI_DATA_DIR=/data/ki/data -e TILE_COMPILE_MCP_TOKEN"
  rem Provider key by name only; further offerings: TILE_COMPILE_KI_<NAME>_KEY in docker-compose.yml.
  if defined ANTHROPIC_API_KEY set "KI_FLAGS=!KI_FLAGS! -e ANTHROPIC_API_KEY"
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
  !ENV_FILE_FLAGS! ^
  !AGENT_FLAGS! ^
  !KI_FLAGS! ^
  -e TILE_COMPILE_DOCKER_BIND="%TILE_COMPILE_DOCKER_BIND%" ^
  -e TILE_COMPILE_PROJECT_ROOT="/opt/tile_compile" ^
  -e TILE_COMPILE_HOST="0.0.0.0" ^
  -e TILE_COMPILE_PORT="8080" ^
  -e TILE_COMPILE_ALLOWED_ROOTS="%ALLOWED_ROOTS%" ^
  -e TILE_COMPILE_RUNS_DIR="/data/runs" ^
  -e TILE_COMPILE_INPUT_DIR="/data/input" ^
  -e TILE_COMPILE_ASTAP_DATA_DIR="/data/astap" ^
  -e TILE_COMPILE_SIRIL_CATALOG_DIR="/data/siril" ^
  -e TILE_COMPILE_UI_DIR="/opt/tile_compile/web_frontend_v3" ^
  -e TILE_COMPILE_CONFIG="/opt/tile_compile/tile_compile_cpp/tile_compile.yaml" ^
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
echo                            anything else switches the built-in KI and /mcp off
echo   --input-dir ^<path^>       Host input data directory mount (default: %INPUT_DIR%)
echo   --runs-dir ^<path^>        Host runs output directory mount (default: %RUNS_DIR%)
echo   --env-file ^<path^>        Path to .env file with API keys (default: %ENV_FILE%)
echo   --no-agent               Disable PI AI sidecar in container
echo   --no-build               Skip docker build
echo   -h, --help               Show this help
goto :eof

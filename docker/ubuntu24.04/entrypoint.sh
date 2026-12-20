#!/bin/bash
set -e

# entrypoint.sh – starts the C++ backend (foreground)
echo "[entrypoint] Starting tile_compile_web_backend"
exec /opt/tile_compile/web_backend_cpp/build/tile_compile_web_backend

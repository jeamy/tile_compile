#!/bin/bash
set -e

# entrypoint.sh – starts the C++ backend (foreground)

# The shared config lies in the data folder when the start script or compose say so: it is put there from the image, and
# follows the image's for as long as nobody has changed it.
default_config="${TILE_COMPILE_DEFAULT_CONFIG:-/opt/tile_compile/tile_compile_cpp/tile_compile.yaml}"
config="${TILE_COMPILE_CONFIG:-${default_config}}"
if [[ "${config}" != "${default_config}" && -f "${default_config}" ]]; then
  mkdir -p "$(dirname "${config}")"
  seed="${config}.from_image"
  if [[ ! -e "${config}" ]] || { [[ -f "${seed}" ]] && cmp -s "${config}" "${seed}" && ! cmp -s "${default_config}" "${seed}"; }; then
    echo "[entrypoint] Taking the config of the image: ${config}"
    cp "${default_config}" "${config}.tmp" && mv "${config}.tmp" "${config}"
    cp "${default_config}" "${seed}"
  fi
fi

echo "[entrypoint] Starting tile_compile_web_backend"
exec "${TILE_COMPILE_BACKEND_BIN:-/opt/tile_compile/web_backend_cpp/build/tile_compile_web_backend}"

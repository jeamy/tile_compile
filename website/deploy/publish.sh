#!/bin/sh
# Copies the site to big. Usage: website/deploy/publish.sh [--dry-run]
# website/www/media/ (the ten M42 frames for download) and website/www/video/ (the films, written by
# website/film/record.mjs) are not in git; they are copied when present.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
test -f "$here/www/index.html" || { echo "no website/www/index.html" >&2; exit 1; }
rsync -rlt --delete --exclude="*.part" --exclude="*.py" --exclude="__pycache__/" --exclude="img/*.json" \
  --chmod=D755,F644 ${1:+"$1"} "$here/www/" bigi:/var/www/tile-compile.eibrain.org/

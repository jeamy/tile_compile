#!/bin/sh
# Copies the site to big. Usage: website/deploy/publish.sh [--dry-run]
# website/www/media/ (the zip of 30 raw M42 frames, written by website/www/make_frames.py) and website/www/video/ (the films, written by
# website/film/record.mjs) are not in git; they are copied when present.
# Cloudflare and browsers keep images for hours, so img/ and video/ are published as img-<hash>/ and
# video-<hash>/ (hash of their contents) and index.html is rewritten to point there: a changed picture
# gets a new address and is never served from an old cache.
set -eu
here=$(cd "$(dirname "$0")/.." && pwd)
test -f "$here/www/index.html" || { echo "no website/www/index.html" >&2; exit 1; }
stage=$(mktemp -d); trap 'rm -rf "$stage"' EXIT
rsync -rlt --exclude="*.part" --exclude="*.py" --exclude="__pycache__/" --exclude="img/*.json" --exclude="media/*.json" "$here/www/" "$stage/"
cp "$here/www/index.html" "$stage/index.html.src"
for d in img video; do
  test -d "$stage/$d" || continue
  h=$(cd "$stage/$d" && find . -type f -print0 | sort -z | xargs -0 sha1sum | sha1sum | cut -c1-10)
  mv "$stage/$d" "$stage/$d-$h"
  sed -E "s#([\"'\`(])$d/#\\1$d-$h/#g" "$stage/index.html" > "$stage/index.html.tmp" && mv "$stage/index.html.tmp" "$stage/index.html"
done
rm "$stage/index.html.src"
if grep -Eq "[\"'\`(](img|video)/" "$stage/index.html"; then echo "unversioned img/ or video/ left in index.html" >&2; exit 1; fi
rsync -rlt --delete --chmod=D755,F644 ${1:+"$1"} "$stage/" bigi:/var/www/tile-compile.eibrain.org/

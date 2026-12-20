#!/bin/bash
# Extract the pinned upstream AlphaFold 3 source into an empty DEST and apply our patches.
# Uses the bundled archive if present, otherwise clones the pinned commit.
#
#     unpack_src.sh DEST
set -euo pipefail
HERE=$(CDPATH= builtin cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
DEST=${1:?usage: unpack_src.sh DEST}
PY=$(command -v python3 || command -v python || true)
[ -n "$PY" ] || { echo "unpack_src.sh: python3 is needed to read stock/PINS.json" >&2; exit 3; }
read -r ARCHIVE REPO COMMIT < <("$PY" -I -c 'import json, sys; u = json.load(open(sys.argv[1]))["upstream"]; print(u["archive"]["file"], u["repo"], u["commit"])' "$HERE/PINS.json")
mapfile -t PATCHES < <("$PY" -I -c 'import json, sys; [print(p["file"]) for p in json.load(open(sys.argv[1]))["upstream"]["patches"]]' "$HERE/PINS.json")
mkdir -p "$DEST"
[ -z "$(ls -A "$DEST")" ] || { echo "unpack_src.sh: $DEST is not empty" >&2; exit 2; }
if [ -f "$HERE/$ARCHIVE" ]; then
  tar -xzf "$HERE/$ARCHIVE" -C "$DEST" --strip-components=1
  echo "[af3-jax-opt] STOCK SOURCE route=archive file=stock/$ARCHIVE dest=$DEST"
else
  command -v git >/dev/null || { echo "unpack_src.sh: stock/$ARCHIVE not found, and git isn't installed. Install git so that the source can be cloned from $REPO at commit $COMMIT." >&2; exit 3; }
  git clone --quiet --no-checkout "$REPO" "$DEST"
  git -C "$DEST" -c advice.detachedHead=false checkout --quiet "$COMMIT"
  rm -rf "$DEST/.git"
  echo "[af3-jax-opt] STOCK SOURCE route=clone repo=$REPO commit=$COMMIT dest=$DEST"
fi
for p in "${PATCHES[@]}"; do patch -d "$DEST" -p1 --quiet < "$HERE/$p"; done
echo "[af3-jax-opt] STOCK SOURCE patches=${#PATCHES[@]} applied (stock/PINS.json upstream.patches)"

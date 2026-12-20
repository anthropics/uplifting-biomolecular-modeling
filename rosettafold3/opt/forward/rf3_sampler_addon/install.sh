#!/bin/bash
# Install, check or uninstall the kit's patched rf3 files in the active Python environment.
#
# Usage:
#     bash install.sh [apply|--classify|--rebind|--check|--uninstall|--status] [--force]
#
# The 5 files: graph_flags.py [new], inference_sampler.py, RF3_structure.py,
# af3_diffusion_transformer.py, loss.py  -  upstream's at the pin plus the edits marked
# [rf3_cudagraph] / [rf3_hoist] in each.
set -eo pipefail
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path.
HERE=$(cd "$(dirname "$0")" && pwd); MODE="${1:-apply}"; FORCE=""; [ "${2:-}" = "--force" ] || [ "${1:-}" = "--force" ] && { FORCE=1; [ "$MODE" = "--force" ] && MODE=apply; }
case "$MODE" in apply|--classify|--rebind|--check|--uninstall|--status) ;; *) echo "usage: bash install.sh [apply|--classify|--rebind|--check|--uninstall|--status] [--force]"; exit 2 ;; esac
SP=$(python -c "import rf3, os; print(os.path.dirname(os.path.dirname(os.path.abspath(rf3.__file__))))" | tail -1)
[ -d "$SP/rf3" ] || { echo "rf3 package not found (does python -c 'import rf3' work?)"; exit 2; }
FILES="rf3/graph_flags.py rf3/diffusion_samplers/inference_sampler.py rf3/model/RF3_structure.py rf3/model/layers/af3_diffusion_transformer.py rf3/loss/loss.py"
NEW="rf3/graph_flags.py"
STOCK_SRC="${STOCK_SRC:-$HERE/../../../stock/src}"
MARKER="$SP/rf3/.rosettafold3_opt_overlay.json"  # Records the sha256 of each installed file.
NAME="rosettafold3_opt patched rf3 files"
TAG='\[rf3_cudagraph\]|\[[a-z0-9]+_hoist\]'  # Every patched file contains at least one of these tags.
sha(){ [ -f "$1" ] && sha256sum "$1" | awk '{print $1}' || echo "absent"; }
is_new(){ local n; for n in $NEW; do [ "$n" = "$1" ] && return 0; done; return 1; }
stock_file(){ echo "$STOCK_SRC/models/rf3/src/$1"; }
is_stock_bytes(){
  [ -f "$(stock_file "$1")" ] && cmp -s "$2" "$(stock_file "$1")"; }
state_of(){
  local f=$1
  [ -f "$SP/$f" ] || { is_new "$f" && { echo absent-ok; return; }; echo unknown; return; }
  cmp -s "$SP/$f" "$HERE/patched/$f" && { echo patched; return; }
  is_stock_bytes "$f" "$SP/$f" && { echo stock; return; }
  echo unknown; }
files_match(){ for f in $FILES; do [ "$(state_of $f)" = patched ] || return 1; done; return 0; }
overlay_id(){ local f; for f in $FILES; do echo "$(sha "$HERE/patched/$f")  $f"; done | sort | sha256sum | awk '{print $1}'; }
this_id(){ overlay_id | cut -c1-12; }
marker_field(){
  [ -f "$MARKER" ] || { echo ""; return 0; }
  python - "$MARKER" "$1" <<'PYEOF' 2>/dev/null || echo ""
import json, sys
d = json.load(open(sys.argv[1])); k = sys.argv[2]
v = (d.get("files") or {}).get(k[len("files."):]) if k.startswith("files.") else d.get(k)
print("" if v is None else v)
PYEOF
}
write_marker(){
  local f lines=""; for f in $FILES; do lines="$lines$f $(sha "$SP/$f")"$'\n'; done
  python - "$MARKER" "$(overlay_id)" "$lines" "$NAME" <<'PYEOF'
import json, sys
files = dict(tuple(l.split(" ", 1)) for l in sys.argv[3].splitlines() if l.strip())
json.dump({"name": sys.argv[4], "overlay_id": sys.argv[2], "files": files}, open(sys.argv[1], "w"), indent=1, sort_keys=True)
PYEOF
}
previous_evidence(){  # Print `marker` or `sidecar` if a modified file is from an earlier install, else nothing.
  local f=$1 got rec; got=$(sha "$SP/$f")
  if [ -f "$MARKER" ]; then  # With a marker, the file must match its recorded sha256.
    rec=$(marker_field "files.$f")
    case "$(marker_field name)" in "$NAME") [ -n "$rec" ] && [ "$rec" = "$got" ] && { echo marker; return 0; } ;; esac
    echo ""; return 0; fi
  # Without a marker, require the edit tags and this installer's backup sidecar.
  grep -qE "$TAG" "$SP/$f" 2>/dev/null || { echo ""; return 0; }
  if is_new "$f"; then [ -f "$SP/$f.hoist_absent" ] && { echo sidecar; return 0; }
  else [ -f "$SP/$f.hoist_orig" ] && is_stock_bytes "$f" "$SP/$f.hoist_orig" && { echo sidecar; return 0; }; fi
  echo ""; }
classify(){
  local f s e n_patched=0 n_pristine=0 n_marker=0 n_sidecar=0 foreign=""
  for f in $FILES; do s=$(state_of $f)
    case "$s" in patched) n_patched=$((n_patched+1)) ;; stock|absent-ok) n_pristine=$((n_pristine+1)) ;;
      *) e=$(previous_evidence $f); case "$e" in marker) n_marker=$((n_marker+1)) ;; sidecar) n_sidecar=$((n_sidecar+1)) ;; *) foreign="${foreign:+$foreign,}$f" ;; esac ;; esac; done
  if [ -n "$foreign" ]; then echo "foreign:$foreign"
  elif [ $n_patched -eq 5 ]; then echo current
  elif [ $n_pristine -eq 5 ]; then echo pristine
  # A mix of patched and pristine files, as left by an interrupted install or uninstall.
  elif [ $((n_marker+n_sidecar)) -eq 0 ]; then echo "previous:partial"
  elif [ $n_sidecar -eq 0 ]; then local i; i=$(marker_field overlay_id); echo "previous:${i:0:12}"
  else echo "previous:unmarked"; fi; }
do_apply(){  # Back up originals, install patched files, verify bytes and write the marker.
  local f
  for f in $FILES; do
    # Save unrecognized edits, since an existing .hoist_orig backup is never overwritten.
    if [ -n "$FORCE" ] && [ -f "$SP/$f" ] && [ "$(state_of $f)" = unknown ] && [ "$(previous_evidence $f)" != marker ]; then cp --backup=numbered "$SP/$f" "$SP/$f.edited"; echo "Saved your version as $SP/$f.edited"; fi
    if [ -f "$SP/$f" ]; then [ -f "$SP/$f.hoist_orig" ] || [ -f "$SP/$f.hoist_absent" ] || { is_new "$f" && touch "$SP/$f.hoist_absent" || cp "$SP/$f" "$SP/$f.hoist_orig"; }
    else mkdir -p "$(dirname "$SP/$f")"; touch "$SP/$f.hoist_absent"; fi
    cp --remove-destination "$HERE/patched/$f" "$SP/$f"; done
  find "$SP/rf3" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
  files_match || { echo "installed files do not match patched/ after install"; exit 3; }
  write_marker || { echo "patched rf3 files installed but the marker could not be written: $MARKER"; exit 3; }
  [ "${1:-}" = quiet ] || echo "Installed 5 patched rf3 files (RF3_CUDAGRAPH / RF3_HOIST) into $SP. To restore your previous files, run 'bash install.sh --uninstall'."; }
case "$MODE" in
  --status) echo "site-packages: $SP"; for f in $FILES; do echo "  $(state_of $f)  $f"; done; exit 0 ;;
  --classify) echo "OVERLAY_PRESTATE: $(classify)"; exit 0 ;;
  --rebind) class=$(classify); echo "OVERLAY_PRESTATE: $class"
     case "$class" in
       current) exit 0 ;;
       pristine|previous:*) do_apply quiet; echo "OVERLAY_APPLIED: 5 files id=$(this_id)"; exit 0 ;;
       *) echo "ERROR: the listed files are not the original rf3 files (4010e3e), these patched files, or an earlier install of them. No files were changed."; exit 4 ;;
     esac ;;
  --check) files_match && { echo "Patched rf3 files (RF3_CUDAGRAPH / RF3_HOIST) are installed in $SP. All 5 files match patched/."; exit 0; } || { echo "patched rf3 files are not installed in $SP, or differ from patched/. Run bash install.sh --status for details."; exit 1; } ;;
  --uninstall) n=0; for f in $FILES; do if [ -f "$SP/$f.hoist_orig" ]; then mv -f "$SP/$f.hoist_orig" "$SP/$f"; n=$((n+1)); elif [ -f "$SP/$f.hoist_absent" ]; then rm -f "$SP/$f" "$SP/$f.hoist_absent"; n=$((n+1)); fi; done
     rm -f "$MARKER"; find "$SP/rf3" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true; echo "restored $n file(s) in $SP"; exit 0 ;;
  apply)
     class=$(classify)
     case "$class" in pristine|current) ;;
       *) [ -n "$FORCE" ] || { echo "ERROR: OVERLAY_PRESTATE: $class. These files are not the original rf3 files (4010e3e) or this kit's patched files. To replace an earlier install of this kit, run bash install.sh --rebind. Otherwise, run bash install.sh --status, then rerun with --force to back up and overwrite the files."; exit 4; } ;;
     esac
     do_apply ;;
esac

#!/bin/bash
# Install, verify or remove the rfd3 optimization overlay in the active Python environment.
#
# Usage: bash install.sh [apply|--classify|--rebind|--check-only|--uninstall|--status] [--force]
#
# The overlay installs 8 edited upstream files and 2 new files, backing up the originals as
# <file>.hoist_orig. Installing over the newer upstream commit faf4299 reverts that commit's change
# to layer_utils.py.
set -eo pipefail
export PYTHONSAFEPATH=1  # Keep the current directory off sys.path.
HERE=$(cd "$(dirname "$0")" && pwd); MODE="${1:-apply}"; FORCE=""; [ "${2:-}" = "--force" ] || [ "${1:-}" = "--force" ] && { FORCE=1; [ "$MODE" = "--force" ] && MODE=apply; }
case "$MODE" in apply|--classify|--rebind|--check-only|--uninstall|--status) ;; *) echo "usage: bash install.sh [apply|--classify|--rebind|--check-only|--uninstall|--status] [--force]"; exit 2 ;; esac
SP=$(python -c "import rfd3, os; print(os.path.dirname(os.path.dirname(os.path.abspath(rfd3.__file__))))" | tail -1)
[ -d "$SP/rfd3" ] || { echo "Can't find the rfd3 package. Activate the environment that has RFdiffusion3 installed."; exit 2; }
FILES="rfd3/model/cudagraph_sampler.py rfd3/model/hoist.py rfd3/model/inference_sampler.py rfd3/model/layers/attention.py rfd3/model/layers/blocks.py rfd3/model/layers/block_utils.py rfd3/model/layers/encoders.py rfd3/model/layers/layer_utils.py rfd3/model/layers/pairformer_layers.py rfd3/model/RFD3_diffusion_module.py"
NEW="rfd3/model/hoist.py rfd3/model/cudagraph_sampler.py"
MARKER="$SP/rfd3/.kit_overlay.json"  # Written on install: name, version, overlay id and file hashes.
for m in "$SP"/rfd3/.*_overlay.json; do [ ! -f "$m" ] || MARKER=$m; done
TAG='\[RFD3_'  # Every overlay file contains an `[RFD3_<NAME>]` tag.
sha(){ [ -f "$1" ] && sha256sum "$1" | awk '{print $1}' || echo "absent"; }
want(){ grep " $1\$" "$2" 2>/dev/null | awk '{print $1}'; }
is_new(){ local n; for n in $NEW; do [ "$n" = "$1" ] && return 0; done; return 1; }
is_stock_sha(){  # Return 0 if hash $2 matches upstream 4010e3e or faf4299 for file $1.
  { [ -n "$(want $1 $HERE/STOCK_SHA256_upstream_4010e3e.txt)" ] && [ "$2" = "$(want $1 $HERE/STOCK_SHA256_upstream_4010e3e.txt)" ]; } ||
  { [ -n "$(want $1 $HERE/STOCK_SHA256_upstream_faf4299_extra.txt)" ] && [ "$2" = "$(want $1 $HERE/STOCK_SHA256_upstream_faf4299_extra.txt)" ]; }; }
state_of(){
  local f=$1 got; got=$(sha "$SP/$f")
  [ "$got" = "$(sha "$HERE/patched/$f")" ] && { echo patched; return; }
  [ -n "$(want $f $HERE/STOCK_SHA256_upstream_4010e3e.txt)" ] && [ "$got" = "$(want $f $HERE/STOCK_SHA256_upstream_4010e3e.txt)" ] && { echo stock; return; }
  [ -n "$(want $f $HERE/STOCK_SHA256_upstream_faf4299_extra.txt)" ] && [ "$got" = "$(want $f $HERE/STOCK_SHA256_upstream_faf4299_extra.txt)" ] && { echo stock-head; return; }
  [ "$got" = "absent" ] && is_new "$f" && { echo absent-ok; return; }
  echo unknown; }
files_match(){ for f in $FILES; do [ "$(state_of $f)" = patched ] || return 1; done; return 0; }
overlay_id(){  # Hash identifying the patched/ file set.
  local f; for f in $FILES; do echo "$(sha "$HERE/patched/$f")  $f"; done | sort | sha256sum | awk '{print $1}'; }
marker_field(){
  [ -f "$MARKER" ] || { echo ""; return 0; }
  python - "$MARKER" "$1" <<'EOF' 2>/dev/null || echo ""
import json, sys
d = json.load(open(sys.argv[1])); k = sys.argv[2]
v = (d.get("files") or {}).get(k[len("files."):]) if k.startswith("files.") else d.get(k)
print("" if v is None else v)
EOF
}
write_marker(){
  local f lines=""; for f in $FILES; do lines="$lines$f $(sha "$SP/$f")"$'\n'; done
  python - "$HERE/MANIFEST.json" "$MARKER" "$(overlay_id)" "$lines" <<'EOF'
import json, sys
m = json.load(open(sys.argv[1]))
files = dict(tuple(l.split(" ", 1)) for l in sys.argv[4].splitlines() if l.strip())
json.dump({"name": m.get("name"), "version": str(m.get("version")), "overlay_id": sys.argv[3], "files": files}, open(sys.argv[2], "w"), indent=1, sort_keys=True)
EOF
}
previous_evidence(){  # Print `marker` or `sidecar` if a changed file is from an earlier install.
  local f=$1 got rec; got=$(sha "$SP/$f")
  if [ -f "$MARKER" ]; then  # If a marker exists, accept a file only if its hash matches the recorded one.
    rec=$(marker_field "files.$f")
    case "$(marker_field name)" in RFD3_*) [ -n "$rec" ] && [ "$rec" = "$got" ] && { echo marker; return 0; } ;; esac
    echo ""; return 0; fi
  # Without a marker, require an overlay tag and a .hoist_orig or .hoist_absent sidecar file.
  grep -q "$TAG" "$SP/$f" 2>/dev/null || { echo ""; return 0; }
  if is_new "$f"; then [ -f "$SP/$f.hoist_absent" ] && { echo sidecar; return 0; }
  else [ -f "$SP/$f.hoist_orig" ] && is_stock_sha "$f" "$(sha "$SP/$f.hoist_orig")" && { echo sidecar; return 0; }; fi
  echo ""; }
classify(){
  local f s e n_patched=0 n_pristine=0 n_marker=0 n_sidecar=0 foreign=""
  for f in $FILES; do s=$(state_of $f)
    case "$s" in patched) n_patched=$((n_patched+1)) ;; stock|stock-head|absent-ok) n_pristine=$((n_pristine+1)) ;;
      *) e=$(previous_evidence $f); case "$e" in marker) n_marker=$((n_marker+1)) ;; sidecar) n_sidecar=$((n_sidecar+1)) ;; *) foreign="${foreign:+$foreign,}$f" ;; esac ;; esac; done
  if [ -n "$foreign" ]; then echo "foreign:$foreign"
  elif [ $n_patched -eq 10 ]; then echo current
  elif [ $n_pristine -eq 10 ]; then echo pristine
  elif [ $((n_marker+n_sidecar)) -eq 0 ]; then echo "previous:partial"  # An interrupted apply or uninstall.
  elif [ $n_sidecar -eq 0 ]; then local v i; v=$(marker_field version); i=$(marker_field overlay_id); echo "previous:${v:-unknown}/${i:0:12}"
  else echo "previous:unmarked"; fi; }
this_id(){ local v; v=$(python -c "import json,sys; print(json.load(open(sys.argv[1])).get('version'))" "$HERE/MANIFEST.json" 2>/dev/null || echo unknown); echo "$v/$(overlay_id | cut -c1-12)"; }
# Back up originals, install patched/, verify hashes and write the marker.
#
# Existing backups are never overwritten, so they keep the original files.
do_apply(){
  local f
  for f in $FILES; do
    # Existing backups hold originals, so save user edits separately.
    if [[ ",${1#foreign:}," == *",$f,"* && -f "$SP/$f" ]] && { is_new "$f" || [ -f "$SP/$f.hoist_orig" ] || [ -f "$SP/$f.hoist_absent" ]; }; then
      cp --backup=numbered "$SP/$f" "$SP/$f.edited" || exit 3; echo "Saved your version as $SP/$f.edited"; fi
    if [ -f "$SP/$f" ]; then [ -f "$SP/$f.hoist_orig" ] || [ -f "$SP/$f.hoist_absent" ] || { is_new "$f" && touch "$SP/$f.hoist_absent" || cp "$SP/$f" "$SP/$f.hoist_orig"; }
    else mkdir -p "$(dirname "$SP/$f")"; touch "$SP/$f.hoist_absent"; fi
    # Unlink first, since the file may be a link shared with other environments.
    cp --remove-destination "$HERE/patched/$f" "$SP/$f"; done
  find "$SP/rfd3" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true
  files_match || { echo "Install failed. The copied files don't match the ones in $HERE/patched."; exit 3; }
  write_marker || { echo "The patches were installed, but $MARKER couldn't be written."; exit 3; }
  [ "${2:-}" = quiet ] || echo "Patched 10 files in $SP/rfd3 (previous state: $1). To undo this, run: bash $HERE/install.sh --uninstall"; }
case "$MODE" in
  --status) echo "site-packages: $SP"; for f in $FILES; do echo "  $(state_of $f)  $f"; done; exit 0 ;;
  --classify) echo "OVERLAY_PRESTATE: $(classify)"; exit 0 ;;
  --rebind) class=$(classify); echo "OVERLAY_PRESTATE: $class"
     case "$class" in
       current) exit 0 ;;
       pristine|previous:*) do_apply "$class" quiet; echo "OVERLAY_APPLIED: 10 files id=$(this_id)"; exit 0 ;;
       *) echo "Nothing was changed, because the files listed above are missing, edited or from an unsupported RFdiffusion3 version. Reinstall RFdiffusion3 (see STOCK.md), or overwrite them with: bash $HERE/install.sh --force"; exit 4 ;;
     esac ;;
  --check-only) files_match && { echo "The patches are installed in $SP."; exit 0; } || { echo "The patches in $SP are missing or don't match this version of the kit. For details, run: bash $HERE/install.sh --status"; exit 1; } ;;
  --uninstall) n=0; for f in $FILES; do if [ -f "$SP/$f.hoist_orig" ]; then mv -f "$SP/$f.hoist_orig" "$SP/$f"; n=$((n+1)); elif [ -f "$SP/$f.hoist_absent" ]; then rm -f "$SP/$f" "$SP/$f.hoist_absent"; n=$((n+1)); fi; done
     rm -f "$MARKER"; find "$SP/rfd3" -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null || true; echo "restored $n file(s) in $SP"; exit 0 ;;
  apply)
     class=$(classify)
     case "$class" in pristine|current) ;;
       *) [ -n "$FORCE" ] || { echo "Can't apply the patches, because some rfd3 files aren't the expected originals ($class). To update a previous or interrupted install, run 'bash $HERE/install.sh --rebind'. Otherwise, reinstall RFdiffusion3 (see STOCK.md), or run that script with --force to overwrite the files."; exit 4; } ;;
     esac
     do_apply "$class" ;;
esac

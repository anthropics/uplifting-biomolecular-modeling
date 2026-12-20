#!/bin/bash
# Run ChromBPNet's pred_bw with optimizations.
set -euo pipefail
# An empty entry in PYTHONPATH also means the working directory.
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH="$(printf %s "$PYTHONPATH" | sed 's/::*/:/g; s/^://; s/:$//')"
HERE=$(CDPATH='' cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); export MODEL_OPT=$HERE
usage() {
  echo "Usage:
  run.sh install [--weights DIR]
      Install chrombpnet-opt and check the package versions. With --weights, also check the example model files in DIR.
  run.sh pred_bw [--config NAME] [--mode MODE] [--det 0|1] [--items FILE] <chrombpnet pred_bw arguments>
      Get model prediction bigWigs.
  run.sh check [--config NAME] [--mode MODE] [--det 0|1]
      Check that a mode can run on this machine, without making predictions.
  run.sh warm [--config NAME] [--mode exact|fast] [--regions BED] [--n N] [--out DIR]
      Predict a few regions to compile and cache the GPU kernels.

Options:
  --mode fast     Fastest. Predictions can differ slightly from the original's. The default, unless CHROMBPNET_OPT is set.
  --mode exact    Should match --mode off --det 1.
  --mode off      Run the original ChromBPNet.
  --det 1         Turn on TensorFlow's determinism settings (--mode off only).
  --config NAME   Load the default paths and expected GPU from configs/NAME.env (a100, h100 or h200).
  --items FILE    Predict several regions files in one run (fast or exact). Replaces -r, -op and -os.
                  Each line is: regions<TAB>output_prefix[<TAB>stats]

Set MODEL_OPT_VERBOSE=1 for more detailed output.
Exit codes: 0 success, 1 failed or incomplete, 2 invalid arguments, 3 cannot run in this mode or environment." >&2
  exit 2
}
CFG=""; CMD=""; MODE=""; DET=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)    [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*)  CFG=${1#--config=}; shift ;;
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
    --det)       [ $# -ge 2 ] || { echo "run.sh: --det takes 0 or 1 (--mode off only)" >&2; exit 2; }; case "$2" in 0|1) DET=$2 ;; *) echo "run.sh: --det takes 0 or 1, got '$2'" >&2; exit 2 ;; esac; shift 2 ;;
    --det=*)     DET=${1#--det=}; case "$DET" in 0|1) ;; *) echo "run.sh: --det takes 0 or 1, got '$DET'" >&2; exit 2 ;; esac; shift ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in pred_bw|check|warm|install) ;; *) usage ;; esac
# Run Python from the kit directory so that modules in the caller's directory cannot shadow imports.
case "$CMD" in install|check) builtin cd -P .; CALLED_IN=$PWD; cd "$HERE" ;; esac
if [ "$CMD" = install ]; then  # Handle `install` before the checks that need the installed package.
  WEIGHTS=""
  [ -z "$CFG" ] && [ -z "$MODE" ] && [ -z "$DET" ] || { echo "run.sh: install does not accept --config, --mode or --det (usage: run.sh install [--weights DIR])" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: unknown argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  case "$WEIGHTS" in ""|/*) ;; *) WEIGHTS=${CALLED_IN%/}/$WEIGHTS ;; esac
  command -v python >/dev/null || { echo "run.sh: python was not found on PATH. Activate your ChromBPNet environment first." >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; d=os.path.realpath(sys.argv[1]); x=u.find_spec('chrombpnet_opt'); sys.exit(0 if x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) else 1)" "$HERE/opt" 2>/dev/null; then
    # Container images ship the package preinstalled, and a read-only image cannot rerun pip.
    echo "run.sh: chrombpnet_opt is already installed from $HERE/opt. Skipping pip install."
  else
    python -m pip install -e "$HERE/opt" || { echo "run.sh: could not install $HERE/opt. See pip's error above." >&2; exit 1; }
  fi
  python "-E${PYTHONNOUSERSITE:+s}" "$HERE/stock/check_pins.py" || { echo "run.sh: chrombpnet_opt is installed, but ChromBPNet is missing or is not the supported version (see above). Install ChromBPNet 1.0.1." >&2; exit 3; }
  if [ -n "$WEIGHTS" ]; then python -m chrombpnet_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: no such config: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
# A first run needs room to build kernels. The spare folder must be private, and short enough for socket paths.
has_room() (set -C; f=$(mktemp -up "$1") && trap 'rm "$f"' EXIT && echo > "$f") 2>/dev/null
U=$EUID _TMP=${TMPDIR:-/tmp} _SPARE=${XDG_CACHE_HOME:-~/.cache}/model_opt_tmp
if [ ! -e "$_TMP/model_opt_jit-uid$U" ] && [ -w "$_TMP" ] && ! has_room "$_TMP" && [ -O ~ ] && [ ${#_SPARE} -le 75 ] &&
  mkdir -p -m 700 "$_SPARE" 2>/dev/null && [[ $(stat -c '%u %a' "$_SPARE") == "$EUID "*700 ]] && has_room "$_SPARE"; then
  echo "WARNING: $_TMP is full, so temporary files go to $_SPARE." >&2; export TMPDIR=$_SPARE
fi
# Save the original MODEL_OPT_JIT_ROOT, which may be replaced if read-only.
KIT=chrombpnet; _J0="${MODEL_OPT_JIT_ROOT:-}"
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a noexec or world-writable, non-sticky temp directory.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[${KIT:-kit}-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
}
# Copy the cache $1 (or its subdirectory $2) into $J. A .seeding file marks an unfinished copy.
seedcopy() {
  # Copy anyway if flock times out or fails.
  mkdir -p "$J$2" && {
    flock -w 600 9 2>/dev/null || :
    # cp -a keeps source modes, so restore 0700 on the private root. The first chmod lets a retry
    # overwrite read-only files from an interrupted copy.
    [ -e "$J/.seeded" ] || { chmod -R u+w "$J$2" 2>/dev/null; cp -a --remove-destination "$1$2/." "$J$2/" && chmod -R u+w "$J" && { [ "$J" != "$T" ] || chmod 700 "$T"; } && find "$J" -name '__grp__*.json' -exec sed -i "s#$1/#$J/#g" {} + && touch "$J/.seeded"; } ||
      # Remove a failed subdirectory copy while still holding the lock.
      { [ -z "$2" ] || { chmod -R u+w "$J$2"; rm -rf "$J$2"; } 2>/dev/null; false; }
  } 9>>"$J/.seeding" && rm -f "$J/.seeding"  # Open in append mode so an existing file is not truncated.
}
# If the preset root is read-only, copy its cache for MODEL_OPT_STACK_KEY into a writable per-user
# root when small enough.
if [ -n "$J" ] && ! { mkdir -p "$J" && [ -w "$J" ]; } 2>/dev/null; then
  R="$J"; J="$T"; K="${MODEL_OPT_STACK_KEY:-}"; W=""
  if ! seedroot; then :
  elif [ -e "$J/.seeded" ]; then W="seeded from read-only root"
  elif [ -n "$K" ] && [ -d "$R/$K" ] && [ "$(find "$R/$K" -type f 2>/dev/null | head -n $((N+1)) | wc -l)" -le "$N" ]; then
    if seedcopy "$R" "/$K"; then W="seeded from read-only root"; fi
  fi; if [ -n "$W" ]; then mkdir -p "$J"; else J="$R"; fi  # If nothing was seeded, keep the caller's read-only root.
fi
if [ -d "$I" ] && [ -n "$(ls -A "$I" 2>/dev/null)" ]; then
  if [ -z "$J" ]; then if [ -w "$I" ]; then J="$I"; W="in-image"; elif seedroot; then J="$T"; W="seeded from image"; fi
  elif [ -z "$(ls -A "$J" 2>/dev/null)" ] || { [ -O "$J" ] && [ -w "$J" ] && [ -f "$J/.seeding" ] && [ ! -L "$J/.seeding" ] && [ -O "$J/.seeding" ] && [ ! -e "$J/.seeded" ]; }; then W="seeded from image"; elif [ -z "$W" ]; then W="user"; fi
  if [ "$W" = "seeded from image" ]; then [ -e "$J/.seeded" ] || seedcopy "$I" "" || W="unseeded"; fi
# With no image cache and no root set, use the per-user root.
elif [ -z "$J" ] && seedroot; then J="$T"; export MODEL_OPT_JIT_ROOT="$J"; fi
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[${KIT:-kit}-kit] jit cache: $J ($W)"; }
# Put the Triton cache under the compile-cache root unless TRITON_CACHE_DIR points elsewhere.
[ -z "${MODEL_OPT_JIT_ROOT:-}" ] || case "${TRITON_CACHE_DIR:-}" in ""|"${_J0:-//unset//}"/*) export TRITON_CACHE_DIR="$MODEL_OPT_JIT_ROOT/torch2.4.1-cu124-$([ "${MODEL_OPT_TARGET_GPU:-}" = A100 ] && echo sm80 || echo sm90)/triton";; esac
FROM="the environment"; [ -n "$CFG" ] && FROM="configs/$CFG.env"
ENVMODE=${CHROMBPNET_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE disagrees with CHROMBPNET_OPT=$ENVMODE from $FROM. Set only one of them." >&2; exit 2
fi
MODE_FROM_CLI=$MODE
MODE=${MODE:-$ENVMODE}
case "$MODE" in ""|fast|exact|off) ;; *) echo "run.sh: '$MODE' is not a mode (off|exact|fast)" >&2; exit 2 ;; esac
if [ -n "$DET" ] && [ "$MODE" != off ]; then
  echo "run.sh: --det is only for --mode off. Remove it to use --mode ${MODE:-fast}." >&2; exit 2
fi
if [ "$MODE" != off ] && [ -n "${MODEL_OPT_TARGET_GPU:-}" ] && command -v nvidia-smi >/dev/null 2>&1; then
  GPUNAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)
  # Only warn, since the package detects the GPU itself.
  if [ -n "$GPUNAME" ] && [[ "$GPUNAME" != *"$MODEL_OPT_TARGET_GPU"* ]]; then
    echo "run.sh: NOTE: expected GPU $MODEL_OPT_TARGET_GPU (MODEL_OPT_TARGET_GPU from $FROM), but found '$GPUNAME'. Using the settings for the GPU found." >&2
  fi
fi
[ -f "$HERE/stock/check_pins.py" ] || { echo "run.sh: stock/check_pins.py is missing from $HERE. Restore it and run again." >&2; exit 3; }
python "$HERE/stock/check_pins.py" || { echo "run.sh: ChromBPNet is missing or is not the supported version (see above). Install ChromBPNet 1.0.1." >&2; exit 3; }
if [ "$MODE" = off ]; then
  case "$CMD" in pred_bw|check) ;; *) echo "run.sh: warm needs --mode fast or --mode exact." >&2; exit 2 ;; esac
fi
NO_CWD="import sys; sys.path[:] = filter(None, sys.path)"  # Import nothing from the working directory.
python -c "$NO_CWD; import chrombpnet_opt" 2>/dev/null || { echo "run.sh: chrombpnet_opt is not installed for $(command -v python || echo 'python (not on PATH)'). Run: pip install -e $HERE/opt" >&2; exit 3; }
if [ -z "$MODE_FROM_CLI" ] && [ -n "$ENVMODE" ] && [ "$ENVMODE" != off ]; then
  # A plain `chrombpnet pred_bw` call applies CHROMBPNET_OPT only through the autoload hook, so
  # check that the hook runs at startup.
  HOOKDIAG=$(env -u CHROMBPNET_OPT python "-E${PYTHONNOUSERSITE:+s}" - "$HERE/opt/chrombpnet_opt_autoload.pth" <<'PYEOF' 2>&1
import sys
sys.path[:] = filter(None, sys.path)
import os, site
if "chrombpnet_opt._autoload" in sys.modules:
    sys.exit(0)
F = "chrombpnet_opt_autoload.pth"
want = open(sys.argv[1], "rb").read().strip() if os.path.isfile(sys.argv[1]) else None
sites = list(dict.fromkeys(site.getsitepackages() + [site.getusersitepackages()]))
present = [d for d in sites if os.path.isfile(os.path.join(d, F))]
beside = [d for d in (os.environ.get("PYTHONPATH") or "").split(os.pathsep) if d and os.path.isfile(os.path.join(d, F))]
stale = [d for d in present + beside if want is not None and open(os.path.join(d, F), "rb").read().strip() != want]
if stale:
    print(F + " is out of date (it differs from " + sys.argv[1] + ") in: " + ", ".join(stale))
elif present:
    print(F + " was not loaded at startup from: " + ", ".join(present))
elif beside:
    print(F + " must be in site-packages, but is only on PYTHONPATH: " + ", ".join(beside))
else:
    print(F + " was not found in: " + ", ".join(sites))
sys.exit(1)
PYEOF
) || { echo "run.sh: CHROMBPNET_OPT=$ENVMODE has no effect in $(command -v python) because $HOOKDIAG. Pass --mode $ENVMODE, or run: pip install -e $HERE/opt" >&2; exit 3; }
fi
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
DETARG=();  [ -n "$DET" ] && DETARG=(--det "$DET")
exec python -c "$NO_CWD; import runpy; runpy.run_module('chrombpnet_opt', None, '__main__', True)" "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${DETARG[@]+"${DETARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

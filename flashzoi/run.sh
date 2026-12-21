#!/bin/bash
# Faster inference for Flashzoi (borzoi-pytorch). Usage:
#   run.sh install [--weights DIR]   Install the package. With --weights, also download the weights (then export FLASHZOI_WEIGHTS=DIR).
#   run.sh check [--config GPU] [--mode MODE]   Check that this machine can run the mode.
#   run.sh warm [--config GPU] [--mode MODE]    Run one prediction to compile the kernels ahead of time.
#   run.sh pred [--config GPU] [--mode MODE] --input DIR --out DIR [options]   Predict tracks.
#     --config GPU      h100, h200 or a100. Sets the locations of the weights and the kernel cache.
#     --mode MODE       exact (default, should match off) or off (the original code, pred only). Or set FLASHZOI_OPT.
#     --input DIR       One <name>.npy per sequence, one-hot encoded, with shape (4, 524288) and rows A, C, G, T.
#     --out DIR         Where to write <name>.npy, rows.jsonl and opt_manifest.json.
#     --items a,b       Predict only these sequences.
#     --tracks LIST     all (default), indices and ranges such as 5,10-20, or @file with one entry per line.
#     --jobs FILE       One 'input<TAB>out' pair of directories per line, used instead of --input, --out and --items.
#     --det             Use PyTorch's deterministic algorithms.
#     --allow-partial   Has no effect (kept for compatibility).
# Exit codes: 0 success, 1 a prediction or the installation failed, 2 wrong usage or not installed, 3 a setup error.
set -euo pipefail
HERE=$(CDPATH='' builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd); export MODEL_OPT=$HERE
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path on Python 3.11+.
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH=$(printf %s "${PYTHONPATH:-}" | sed 's/::*/:/g; s/^://; s/:$//')  # An empty entry means that directory too.
# Python 3.10 ignores PYTHONSAFEPATH, so also drop the working directory from sys.path.
NO_CWD='import sys; sys.path[:] = filter(None, sys.path)'
RUN_MODULE=(python -c "$NO_CWD; import runpy; runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")
stack_note() {  # Warn, without failing, if installed versions differ from stock/PINS.json.
  local d; d="$(python "$@" "$HERE/stock/check_pins.py" --quiet 2>&1 >/dev/null)" && return 0
  echo "run.sh: NOTE: some versions differ from the tested ones ($(printf %s "$d" | sed 's/^check_pins: //' | paste -sd ';' - | sed 's/;/; /g')). Continuing, but results have not been checked with these versions." >&2
}
usage() { sed -n '2,16p' "$0" >&2; exit 2; }
CFG=""; CMD=""; MODE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)    [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*)  CFG=${1#--config=}; shift ;;
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in pred|check|warm|install) ;; *) usage ;; esac
if [ "$CMD" = install ]; then
  WEIGHTS=""
  [ -z "$CFG" ] && [ -z "$MODE" ] || { echo "run.sh: install does not take --config or --mode (usage: run.sh install [--weights DIR])" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: --weights needs a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: --weights needs a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: unknown argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python was not found on PATH. Activate the environment that you want to install into." >&2; exit 2; }
  if python -I -c "import os,sys,importlib.util as u; d=os.path.realpath(sys.argv[1]); x=u.find_spec('flashzoi_opt'); sys.exit(0 if x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) else 1)" "$HERE/opt" 2>/dev/null; then
    # Skip pip, which cannot run again in a read-only image.
    echo "run.sh: flashzoi_opt is already installed from $HERE/opt, skipping pip install"
  else
    "${RUN_MODULE[@]}" pip install -e "$HERE/opt" || { echo "run.sh: could not install $HERE/opt. See pip's error above." >&2; exit 1; }
  fi
  python -E${PYTHONNOUSERSITE:+s} "$HERE/stock/check_pins.py" --package-only || { echo "run.sh: flashzoi_opt is installed, but it needs an unmodified borzoi-pytorch 0.5.1. See the error above." >&2; exit 3; }
  stack_note -E${PYTHONNOUSERSITE:+s}
  if [ -n "$WEIGHTS" ]; then HF_HUB_OFFLINE=0 HF_TOKEN_PATH=${HF_TOKEN_PATH:-/dev/null} HF_HUB_DISABLE_TELEMETRY=${HF_HUB_DISABLE_TELEMETRY:-1} "${RUN_MODULE[@]}" flashzoi_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: unknown config '$CFG'. Choose one from $HERE/configs/" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
# Save the original cache root to check later whether TRITON_CACHE_DIR was derived from it.
KIT=flashzoi; J0="${MODEL_OPT_JIT_ROOT:-}"
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a temp directory that is noexec, or world-writable without the sticky bit.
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
if [ -n "${MODEL_OPT_JIT_ROOT:-}" ] && [ -n "${MODEL_OPT_STACK_KEY:-}" ] && { [ -z "${TRITON_CACHE_DIR:-}" ] || { [ "$MODEL_OPT_JIT_ROOT" != "$J0" ] && [ "${TRITON_CACHE_DIR:-}" = "$J0/$MODEL_OPT_STACK_KEY/triton" ]; }; }; then
  # Derive the Triton cache directory from the chosen root, as configs/<gpu>.env does.
  export TRITON_CACHE_DIR="$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/triton"
fi
ENVMODE=${FLASHZOI_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE conflicts with FLASHZOI_OPT=$ENVMODE in the environment. Set only one of them." >&2; exit 2
fi
MODE=${MODE:-$ENVMODE}
python -c "$NO_CWD; import flashzoi_opt" 2>/dev/null || { echo "run.sh: flashzoi_opt is not installed on $(command -v python || echo 'python (not on PATH)'). Run: pip install -e $HERE/opt" >&2; exit 2; }
# No -I here, so that the check sees packages on PYTHONPATH.
python "$HERE/stock/check_pins.py" --package-only >/dev/null || { echo "run.sh: every mode needs an unmodified borzoi-pytorch 0.5.1. See the error above." >&2; exit 3; }
stack_note
if [ "$MODE" = off ]; then
  case "$CMD" in pred) ;; *) echo "run.sh: --mode off only works with pred" >&2; exit 2 ;; esac
fi
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec "${RUN_MODULE[@]}" flashzoi_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

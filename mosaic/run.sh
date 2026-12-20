#!/bin/bash
# Faster binder design with mosaic. Usage:
#   run.sh install [--weights DIR]
#       Install into the current Python environment. --weights also downloads and verifies the Boltz-2 weights; set MOSAIC_CACHE_DIR=DIR to use them.
#   run.sh design --out DIR [--config GPU] [--mode M] [inputs] [--seed S] [--tag T] [--steps1 N] [--steps2 N] [--det 0|1]
#       Design one binder. This is only a demo, based on mosaic's tutorial.
#   run.sh check [--config GPU] [--mode M] [inputs] [--json]
#       Check the installation, cache and GPU without running a design.
#   run.sh warm [--config GPU] [--mode M] [inputs] [--seed S]
#       Fill the cache for these inputs ahead of time. The default mode here is exact, and mode off is not supported.
#
#   inputs:    [--binder-length L] [--target-copies N] [--target-fasta FILE [--first-record] --msa FILE|empty] [--epitope 12,15,40-48]
#   --config:  h100, h200 or a100. Loads that GPU's settings. warm needs this or MOSAIC_OPT_CACHE_ROOT.
#   --mode:    fast (default; less precise, so designs differ), exact (the original's precision), big (less GPU memory)
#              or off (no optimizations). MOSAIC_OPT also sets the mode. If you use both, they must agree.
# Run `mosaic-opt --help` for a description of the other options.
# Exit codes: 0 success, 1 failure, 2 usage error, 3 wrong package versions, or the mode could not be enabled.
[[ ! ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE-} =~ ^\ *0*[0-9][0-9]?([^0-9]|$) ]] || echo "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. On those GPUs, request a whole GPU." >&2
set -euo pipefail
HERE=$(CDPATH= builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd); export MODEL_OPT=$HERE
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path.
# Remove empty PYTHONPATH entries, since python treats them as the working directory.
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH=$(sed -E 's/:+/:/g; s/^:|:$//g' <<< "$PYTHONPATH")
usage() { sed -n '2,17p' "$0" >&2; exit 2; }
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
case "$CMD" in design|check|warm|install) ;; *) usage ;; esac
if [ "$CMD" = install ]; then
  WEIGHTS=""
  [ -z "$CFG" ] && [ -z "$MODE" ] || { echo "run.sh: install does not accept --config or --mode (usage: run.sh install [--weights DIR])" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: --weights requires a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: --weights requires a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: unknown argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python not found on PATH. Activate the environment that you want to install into." >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('mosaic_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # The container image preinstalls both packages, possibly read-only.
    echo "run.sh: mosaic_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core. Skipping pip install."
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: pip could not install $HERE/../common/opt_core and $HERE/opt. See the error above." >&2; exit 1; }
  fi
  python -I "$HERE/stock/check_pins.py" || { echo "run.sh: mosaic_opt is installed, but mosaic, joltz or boltz is missing or at the wrong commit. Install the versions listed above." >&2; exit 3; }
  python -m mosaic_opt.leverfiles || exit $?  # Copy the kit's optimization files into the installed mosaic package.
  # Download the Boltz-2 checkpoint and CCD molecules into DIR, and verify the checkpoint.
  if [ -n "$WEIGHTS" ]; then python -m mosaic_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: config '$CFG' not found in $HERE/configs/" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
JIT_ROOT_PRESET="${MODEL_OPT_JIT_ROOT:-}"  # Save MODEL_OPT_JIT_ROOT, which the code below may replace.
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a noexec or world-writable, non-sticky temp directory.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[mosaic-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[mosaic-kit] jit cache: $J ($W)"; }
# With --config, set MOSAIC_OPT_CACHE_ROOT under the JIT cache root unless the user set it.
# Use the same path layout as configs/*.env.
[ -z "$CFG" ] || [ -z "${MODEL_OPT_JIT_ROOT:-}" ] || [ -z "${MODEL_OPT_STACK_KEY:-}" ] || { [ -n "${MOSAIC_OPT_CACHE_ROOT:-}" ] && [ "${MOSAIC_OPT_CACHE_ROOT}" != "$JIT_ROOT_PRESET/$MODEL_OPT_STACK_KEY/mosaic" ]; } || [ "${MOSAIC_OPT_CACHE_ROOT:-}" = "$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/mosaic" ] || export MOSAIC_OPT_CACHE_ROOT="$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/mosaic"
FROM="the environment"; [ -n "$CFG" ] && FROM="configs/$CFG.env"
ENVMODE=${MOSAIC_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE conflicts with MOSAIC_OPT=$ENVMODE from $FROM. Remove one of them." >&2; exit 2
fi
MODE=${MODE:-$ENVMODE}
# Clear MOSAIC_OPT so this checks importability only.
MOSAIC_OPT= python -c "import mosaic_opt" 2>/dev/null || { echo "run.sh: cannot import mosaic_opt with $(command -v python || echo 'python (not on PATH)'). Run: bash $HERE/run.sh install" >&2; exit 3; }
# Check the opt_core version in every mode, including `off`.
python -c "from mosaic_opt import core_gate; core_gate()" >/dev/null || exit 3
python -I "$HERE/stock/check_pins.py" --quiet || { echo "run.sh: mosaic, joltz or boltz is missing or at the wrong commit. Install the versions listed above." >&2; exit 3; }
if [ "$MODE" = off ]; then
  [ "$CMD" = design ] || [ "$CMD" = check ] || { echo "run.sh: --mode off supports only design and check." >&2; exit 2; }
fi
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec python -m mosaic_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

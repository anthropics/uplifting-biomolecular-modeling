#!/bin/bash
# Design protein sequences with Caliby. See README.md for examples.
#
# Usage:
#   run.sh install [--weights DIR]
#   run.sh design --input PATH [PATH ...] --out_dir DIR [options]
#   run.sh check [options]
#   run.sh warm [options]
#
# Commands:
#   install  Install caliby_opt and opt_core, and check the installed version of Caliby.
#            With --weights, also download any missing weights to DIR and verify them.
#   design   Design sequences. See "run.sh design --help" for all options.
#   check    Check your setup without running the model.
#   warm     Compile the GPU kernels ahead of time by designing one small example.
#
# Options:
#   --config GPU       Load the settings for your GPU: h100, h200 or a100.
#   --mode MODE        fast (default), exact (speeds up ensemble32 only) or off (the original Caliby).
#   --variant VARIANT  single (default) or ensemble32.
#
# Exit codes: 0 success, 1 failure or missing designs, 2 invalid arguments, 3 a setup check failed.
set -euo pipefail
[ -z "${MODEL_OPT-}" ] || [ ! -f "$MODEL_OPT/run.sh" ] || [ -f "$MODEL_OPT/opt/forward/model_overlay/fast/potts.py" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
# Follow a link to this script if it leads into a kit, unless the link is itself in a kit that isn't a shared folder.
HERE=$(dirname "${BASH_SOURCE[0]}") && [[ -k $HERE || ! -d $HERE/opt/caliby_opt ]] && SELF=$(readlink -f "${BASH_SOURCE[0]}") && [ -d "${SELF%/*}/opt/caliby_opt" ] || SELF=${BASH_SOURCE[0]}
# Resolve symlinks so that pip finds the real $HERE/../common.
HERE=$(CDPATH='' builtin cd -P "$(dirname "$SELF")" && pwd); export MODEL_OPT=$HERE
[ ! -k "$HERE" ] || [ "$(stat -c %u "${BASH_SOURCE[0]}" "$HERE"/{configs,opt,stock} 2>&1 | uniq | wc -l)" = 1 ] || { echo "run.sh: the kit's folders in $HERE are missing or belong to another user. Run the run.sh that is in your own caliby/ folder." >&2; exit 2; }
export PYTHONSAFEPATH=1  # Keep the current directory, which may be a Caliby clone, off sys.path.
usage() { sed -n '2,22s/^# \{0,1\}//p' "$0" >&2; exit 2; }
if [ "${1:-}" = install ]; then
  shift; WEIGHTS=""
  unset CALIBY_OPT  # Keep optimizations disabled while the weight download imports Caliby.
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; shift ;;
      *) echo "run.sh: unknown argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python not found on PATH. Activate your Python environment and try again." >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('caliby_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # The container image ships caliby_opt and opt_core preinstalled, possibly read-only.
    echo "run.sh: caliby_opt and opt_core are already installed ($HERE/opt, $HERE/../common/opt_core). Skipping pip install."
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: pip install failed (see the error above). Check that $HERE/../common/opt_core and $HERE/opt both exist. If your environment was made with 'uv venv' and has no pip, run 'uv pip install pip' first." >&2; exit 1; }
  fi
  PYTHONPATH= python "$HERE/stock/check_pins.py" || { echo "run.sh: caliby_opt is installed, but the packages listed above are missing or are not the required versions. See STOCK.md for how to install them." >&2; exit 3; }
  if [ -n "$WEIGHTS" ]; then python -m caliby_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
CFG=""; CMD=""; MODE=""; VARIANT=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)    [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*)  CFG=${1#--config=}; shift ;;
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
    --variant)   [ $# -ge 2 ] || usage; VARIANT=$2; shift 2 ;;
    --variant=*) VARIANT=${1#--variant=}; shift ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in design|check|warm) ;; *) usage ;; esac
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: no such config: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
_J0="${MODEL_OPT_JIT_ROOT:-}"  # Original JIT cache root, which the block below may change.
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid temp directories that are noexec, or world-writable without the sticky bit.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[caliby-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[caliby-kit] jit cache: $J ($W)"; }
if [ -n "${MODEL_OPT_JIT_ROOT:-}" ] && [ -n "${MODEL_OPT_STACK_KEY:-}" ]; then
  if [ -z "${TRITON_CACHE_DIR:-}" ] || [ "${TRITON_CACHE_DIR:-}" = "$_J0/$MODEL_OPT_STACK_KEY/triton" ]; then export TRITON_CACHE_DIR="$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/triton"; fi
  if [ -z "${TORCHINDUCTOR_CACHE_DIR:-}" ] || [ "${TORCHINDUCTOR_CACHE_DIR:-}" = "$_J0/$MODEL_OPT_STACK_KEY/inductor" ]; then export TORCHINDUCTOR_CACHE_DIR="$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/inductor"; fi
fi
ENVMODE=${CALIBY_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE conflicts with CALIBY_OPT=$ENVMODE in your environment. Remove --mode or unset CALIBY_OPT." >&2; exit 2
fi
MODE=${MODE:-$ENVMODE}
ENVVARIANT=${CALIBY_VARIANT:-}
if [ -n "$VARIANT" ] && [ -n "$ENVVARIANT" ] && [ "$VARIANT" != "$ENVVARIANT" ]; then
  echo "run.sh: --variant $VARIANT conflicts with CALIBY_VARIANT=$ENVVARIANT in your environment. Remove --variant or unset CALIBY_VARIANT." >&2; exit 2
fi
VARIANT=${VARIANT:-$ENVVARIANT}
case "$VARIANT" in ""|single|ensemble32) ;; *) echo "run.sh: unknown variant '$VARIANT'. Use single or ensemble32." >&2; exit 2 ;; esac
python -c "import caliby_opt" 2>/dev/null || { echo "run.sh: cannot import caliby_opt with $(command -v python || echo 'python (not on PATH)'). Activate your Python environment, or install it with: pip install -e $HERE/../common/opt_core -e $HERE/opt" >&2; exit 3; }
# Check opt_core against its pin in every mode, including `--mode off`.
python -c "from caliby_opt.stack import core_gate; core_gate()" >/dev/null || exit 3
PYTHONPATH= python "$HERE/stock/check_pins.py" --quiet || { echo "run.sh: the packages listed above are missing or are not the required versions. See STOCK.md for how to install them." >&2; exit 3; }
if [ "$MODE" = off ]; then
  case "$CMD" in design|warm|check) ;; *) echo "run.sh: --mode off has three commands: design, warm and check" >&2; exit 2 ;; esac
fi
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
VARARG=();  [ -n "$VARIANT" ] && VARARG=(--variant "$VARIANT")
exec python -m caliby_opt "$CMD" ${VARARG[@]+"${VARARG[@]}"} ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

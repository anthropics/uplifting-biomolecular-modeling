#!/bin/bash
# Usage:
#   run.sh install [--weights DIR]   Install the kit. With --weights, also download the weights to DIR (then set HF_HOME=DIR)
#   run.sh score [options] --parent-path FASTA --mutants-path FASTA --output-path CSV
#                                    Score mutants of a parent sequence
#   run.sh check [options]           Check the setup without running the model
#   run.sh warm [options]            Run a small example to fill the compile cache
#
# Options:
#   --config h100|h200|a100          Load the settings for this GPU from configs/
#   --variant 150m|300m|600m         Model size (required unless E1_VARIANT is set)
#   --mode off|exact                 Mode (default: E1_OPT if set, otherwise exact)
#   --det 0|1                        Set to 1 for deterministic results (score and warm)
#   --model-name NAME                Model name, such as Profluent-Bio/E1-600m, instead of --variant (score)
#
# score also takes E1's --context-path, --context-reduction, --scoring-method and --max-batch-tokens.
# Set MODEL_OPT_JIT_ROOT to choose the compile cache directory (with --config), and MODEL_OPT_VERBOSE=1 for more detail.
# Exit codes: 0 success, 1 failure, 2 invalid arguments, 3 setup error

set -euo pipefail
# A first run needs room to build kernels. The spare folder must be private, and short enough for socket paths.
has_room() (set -C; f=$(mktemp -up "$1") && trap 'rm "$f"' EXIT && echo > "$f") 2>/dev/null
U=$EUID _TMP=${TMPDIR:-/tmp} _SPARE=${XDG_CACHE_HOME:-~/.cache}/model_opt_tmp
if [ ! -e "$_TMP/model_opt_jit-uid$U" ] && [ -w "$_TMP" ] && ! has_room "$_TMP" && [ -O ~ ] && [ ${#_SPARE} -le 75 ] &&
  mkdir -p -m 700 "$_SPARE" 2>/dev/null && [[ $(stat -c '%u %a' "$_SPARE") == "$EUID "*700 ]] && has_room "$_SPARE"; then
  echo "WARNING: $_TMP is full, so temporary files go to $_SPARE." >&2; export TMPDIR=$_SPARE
fi
[ -z "${MODEL_OPT-}" ] || [ -d "$MODEL_OPT/opt/e1_opt" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
HERE=$(CDPATH='' builtin cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); export MODEL_OPT=$HERE
[ -z "${PYTHONPATH-}" ] || PYTHONPATH=$(printf %s "$PYTHONPATH" | sed 's/::*/:/g; s/^://; s/:$//')  # An empty entry means the working directory.
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path.
usage() { sed -n '2,18p' "$0" >&2; exit 2; }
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
case "$CMD" in score|check|warm|install) ;; *) usage ;; esac
echo "[e1-kit] Built with Profluent-E1 (Profluent Bio Inc.), used under the Profluent-E1 Clickthrough License Agreement: $HERE/stock/src/LICENSE (NOTICE and ATTRIBUTION beside it)" >&2
if [ "$CMD" = install ]; then
  WEIGHTS=""
  [ -z "$CFG" ] && [ -z "$MODE" ] && [ -z "$VARIANT" ] || { echo "run.sh: install doesn't take --config, --mode or --variant (usage: run.sh install [--weights DIR])" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: unknown install argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python was not found on PATH. Activate your Python environment first" >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; d=os.path.realpath(sys.argv[1]); x=u.find_spec('e1_opt'); sys.exit(0 if x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) else 1)" "$HERE/opt" 2>/dev/null; then
    # Skip pip, which would fail in a read-only container.
    echo "run.sh: e1_opt is already installed from $HERE/opt, so skipping pip"
  else
    python -m pip install -e "$HERE/opt" || { echo "run.sh: pip couldn't install $HERE/opt. See its output above" >&2; exit 1; }
  fi
  ISOLATE=-I; python -I -c "import importlib.metadata as m; m.version('E1')" 2>/dev/null || ISOLATE=-E${PYTHONNOUSERSITE:+s}  # E1 may be in pip's per-user directory.
  python $ISOLATE "$HERE/stock/check_pins.py" --checks package,stack || { echo "run.sh: the kit is installed, but E1 or a dependency doesn't match stock/PINS.json. See the failed checks above" >&2; exit 3; }
  if [ -n "$WEIGHTS" ]; then python -m e1_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
PRE_E1_OPT=${E1_OPT:-}
# [install]-jitcache v4.3: seed the compile caches
# Set MODEL_OPT_JIT_ROOT before sourcing the config, which derives cache dirs from it.
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a noexec or world-writable, non-sticky temp directory.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[e1-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[e1-kit] jit cache: $J ($W)"; }
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: no such config: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
FROM="the environment"; { [ -n "$CFG" ] && [ "${E1_OPT:-}" != "$PRE_E1_OPT" ]; } && FROM="configs/$CFG.env"
ENVMODE=${E1_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "[e1-opt] NOT ACTIVE: mode $MODE conflicts with E1_OPT=$ENVMODE from $FROM. Use only one of them"; exit 2
fi
MODE=${MODE:-$ENVMODE}
ENVVARIANT=${E1_VARIANT:-}
if [ -n "$VARIANT" ] && [ -n "$ENVVARIANT" ] && [ "$VARIANT" != "$ENVVARIANT" ]; then
  echo "[e1-opt] NOT ACTIVE: variant $VARIANT conflicts with E1_VARIANT=$ENVVARIANT from $FROM. Use only one of them"; exit 2
fi
VARIANT=${VARIANT:-$ENVVARIANT}
case "$VARIANT" in ""|150m|300m|600m) ;; *) echo "run.sh: '$VARIANT' is not a variant. Choose 150m, 300m or 600m" >&2; exit 2 ;; esac
python -c "import e1_opt" 2>/dev/null || { echo "[e1-opt] NOT ACTIVE: e1_opt is not installed on $(command -v python || echo 'python (not on PATH)'). Run: bash $HERE/run.sh install"; exit 3; }
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
VARARG=();  [ -n "$VARIANT" ] && VARARG=(--variant "$VARIANT")
exec python -m e1_opt "$CMD" ${VARARG[@]+"${VARARG[@]}"} ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

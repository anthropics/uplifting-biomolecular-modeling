#!/bin/bash
# Usage: bash run.sh <command> [options]
#
# Commands:
#   install [--weights DIR]
#       Install the kit in the current Python environment and check your RFdiffusion3 version.
#       With --weights, also download the checkpoint to DIR if it's missing, and verify it.
#   design inputs=FILE out_dir=DIR [KEY=VALUE ...] [--ckpt FILE] [--det 0|1]
#       Generate designs. Takes the same settings as 'rfd3 design', such as n_batches=2 or seed=101.
#       A summary of the run (opt_manifest.json) is saved with the designs.
#   check [--json]
#       Check the GPU and the installed software, without loading the model.
#   warm [--ckpt FILE] [--json]
#       Test that the model loads, without generating designs.
#
# Options for design, check and warm:
#   --mode MODE   fast   Fastest, with small numerical differences (the default).
#                 exact  A smaller speedup, but can match the original's designs with --det 1, except on large inputs.
#                 off    Runs the original RFdiffusion3.
#   --config GPU  Load the settings in configs/GPU.env (a100, h100 or h200).
#
# Other options:
#   --ckpt FILE   The checkpoint to load (default: $RFD3_CKPT).
#   --det 1       Use deterministic algorithms, for repeatable results with the same seed. Off by default.
#   --json        Print the full report as JSON.
#   --allow-partial  No longer needed. A run that loses an optimization prints a warning.
#
# Environment variables:
#   RFD3_CKPT                  The checkpoint file, such as DIR/rfd3_latest.ckpt.
#   RFDIFFUSION3_OPT           The mode to use if you don't pass --mode.
#   RFDIFFUSION3_STOCK_PYTHON  The Python to use for --mode off. It must have an unmodified RFdiffusion3.
#   MODEL_OPT_VERBOSE          Set to 1 to print detailed status lines.
#
# Exit codes:
#   0  Success, even if there were warnings.
#   1  The run, installation or download failed.
#   2  Invalid arguments, no checkpoint, or the config couldn't be loaded.
#   3  A setup problem, such as a missing package or GPU.
#   5  The mode couldn't use the GPU kernels that it needs.
set -euo pipefail
# Resolve symlinks so that ../common is relative to the real directory.
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
# A link to this script can have its own configs, but not in a sticky directory, where anyone can add files.
CONFIGS=$(CDPATH= builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)/configs
[ -e "$HERE/opt/pyproject.toml" ] || HERE=${CONFIGS%/*}  # Some tools store every file as a link to a blob.
[[ ! -d ${CONFIGS%/*}/opt/rfdiffusion3_opt || -k ${CONFIGS%/*} ]] || HERE=${CONFIGS%/*}  # A copy made of links can hold edited files.
[[ ! -d $CONFIGS || ! -k ${CONFIGS%/*} || $CONFIGS -ef $HERE/configs ]] || echo "run.sh: WARNING: ignoring $CONFIGS, since it is in a shared directory." >&2
[[ -d $CONFIGS && ! -k ${CONFIGS%/*} ]] || CONFIGS=$HERE/configs
[[ ! -k $HERE || $(stat -c %u "$HERE/opt" 2>/dev/null) = $(stat -Lc %u "${BASH_SOURCE[0]}") ]] || { echo "run.sh: this copy is in a shared directory. Use the one in the kit, or a link to it." >&2; exit 3; }
usage() { sed -n '2,/^set -euo pipefail$/p' "$0" | sed '$d; s/^# \{0,1\}//' >&2; exit 2; }
CMD=""; CFG=""; MODE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)   [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*) CFG=${1#--config=}; shift ;;
    --mode)     [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)   MODE=${1#--mode=}; shift ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in design|check|warm) ;; install) ;; *) usage ;; esac
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path.
[[ -z ${PYTHONPATH:-} || :$PYTHONPATH: != *::* || ! ( -f rfd3/__init__.py || -f foundry/__init__.py ) ]] || (set -f; IFS=:; for d in $PYTHONPATH; do [ ! "$d" -ef . ] || exit 0; done; echo "run.sh: WARNING: the copy of RFdiffusion3 in this folder may not be used. To use it, put the folder's path in PYTHONPATH" >&2)
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')  # Drop empty entries, which mean the current directory.
# A first run needs room to build kernels. The spare folder must be private, and short enough for socket paths.
has_room() (set -C; f=$(mktemp -up "$1") && trap 'rm "$f"' EXIT && echo > "$f") 2>/dev/null
U=$EUID _TMP=${TMPDIR:-/tmp} _SPARE=${XDG_CACHE_HOME:-~/.cache}/model_opt_tmp
if [ ! -e "$_TMP/model_opt_jit-uid$U" ] && [ -w "$_TMP" ] && ! has_room "$_TMP" && [ -O ~ ] && [ ${#_SPARE} -le 75 ] &&
  mkdir -p -m 700 "$_SPARE" 2>/dev/null && [[ $(stat -c '%u %a' "$_SPARE") == "$U "*700 ]] && has_room "$_SPARE"; then
  echo "WARNING: $_TMP is full, so temporary files go to $_SPARE." >&2; export TMPDIR=$_SPARE
fi
if [ "$CMD" = install ]; then  # Handle install first, since later steps need the installed package.
  WEIGHTS=""
  [ -z "$CFG" ] && [ -z "$MODE" ] || { echo "run.sh: install doesn't accept --config or --mode. Usage: run.sh install [--weights DIR]" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: --weights needs a directory. Usage: run.sh install [--weights DIR]" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: unknown argument '$1'. Usage: run.sh install [--weights DIR]" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python not found on PATH. Activate the environment that you want to install into." >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('rfdiffusion3_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # Skip pip, which would fail in a read-only container image.
    echo "run.sh: rfdiffusion3_opt and opt_core are already installed from this repository for $(command -v python). Skipping pip install."
  else
    python -P -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: pip couldn't install $HERE/../common/opt_core and $HERE/opt. See the error above." >&2; exit 1; }
  fi
  python -E${PYTHONNOUSERSITE:+s} "$HERE/stock/check_pins.py" --expect any || { echo "run.sh: the kit is installed, but the RFdiffusion3 version check failed for $(command -v python) (see above). STOCK.md explains how to install the supported version." >&2; exit 3; }
  if [ -n "$WEIGHTS" ]; then python -m rfdiffusion3_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Prefer the user's cache directory if the temp directory is noexec, or world-writable without the sticky bit.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[rfdiffusion3-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[rfdiffusion3-kit] jit cache: $J ($W)"; }
if [ -n "$CFG" ]; then
  [ -f "$CONFIGS/$CFG.env" ] || { echo "run.sh: no such config: $CFG (see $CONFIGS/)" >&2; exit 2; }
  # The sourced config finds the kit directory via MODEL_OPT, since configs/ may be a symlink.
  MODEL_OPT=${MODEL_OPT:-$HERE}
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $CONFIGS/, not a path" >&2; exit 2; }
  source "$CONFIGS/$CFG.env" || exit $?  # Sourcing the config runs checks that can fail.
elif [[ -w ${MODEL_OPT_JIT_ROOT:-} && ${MODE:-${RFDIFFUSION3_OPT:-fast}} = fast ]]; then
  export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$MODEL_OPT_JIT_ROOT/triton}
  export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$MODEL_OPT_JIT_ROOT/inductor}
fi
MODE=${MODE:-${RFDIFFUSION3_OPT:-}}
# Unset RFDIFFUSION3_OPT* so that a bad setting isn't mistaken for a missing package.
(unset "${!RFDIFFUSION3_OPT@}"; python -P -c "import rfdiffusion3_opt") 2>/dev/null || { echo "run.sh: can't import rfdiffusion3_opt with $(command -v python || echo 'python (not on PATH)'). Activate its environment, or install it with: bash $HERE/run.sh install" >&2; exit 3; }
# Exit if opt_core is missing or fails its version check.
python -c "from rfdiffusion3_opt._autoload import core_gate; core_gate()" >/dev/null || exit 3
if [ "$CMD" = check ]; then  # Report mismatches with the pinned versions, but don't fail on them.
  if [ "$MODE" = off ]; then "${RFDIFFUSION3_STOCK_PYTHON:-python}" -E${PYTHONNOUSERSITE:+s} "$HERE/stock/check_pins.py" --expect pristine >&2 || true; else python -E${PYTHONNOUSERSITE:+s} "$HERE/stock/check_pins.py" --expect any >&2 || true; fi
fi
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec python -m rfdiffusion3_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

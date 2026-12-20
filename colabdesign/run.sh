#!/bin/bash
# Run BindCraft's binder design step with a faster ColabDesign.
#
# Usage:
#   run.sh install [--weights DIR]
#       Install into the active Python environment, download DSSP, and check package versions.
#       With --weights, also download the AlphaFold-Multimer v3 weights to DIR/params/ (then set COLABDESIGN_PARAMS_DIR=DIR).
#   run.sh design [--config h100] [--mode MODE] --starting-pdb PDB --chains A[,B,C] --binder-len N --out DIR
#                 [--target-hotspot-residues SPEC] [--seed N] [--params-dir DIR] [--binder-name NAME] [--advanced FILE] [--filters FILE]
#       Design one binder. Writes design.pdb, design.fasta, trajectory.jsonl and run.log to --out.
#   run.sh check [--config h100] [--mode MODE] [--json] [--params-dir DIR]
#       Check the installation, GPU and weights without running a design.
#   run.sh warm [--config h100] [--mode MODE] --out DIR [--params-dir DIR] [--starting-pdb PDB --chains A --binder-len N] [--seed N]
#       Run one design (default: BindCraft's example) in DIR/warm/ to fill the compile cache and report startup times.
#
# Options:
#   --config NAME   Load configs/NAME.env (a100, h100 or h200).
#   --mode MODE     off (the original code), exact (same outputs for a seed) or fast (small numerical differences).
#                   Add -no-<optimization> to turn one off, as in fast-no-trimul.
#                   Default: COLABDESIGN_OPT, or fast. If both --mode and COLABDESIGN_OPT are set, they must match.
#
# Exit codes:
#   0  Success. If an optimization could not be used, a warning says so.
#   1  The design or installation failed, or output files are missing.
#   2  Invalid arguments.
#   3  The mode could not start (unknown mode, or a problem with the installation or settings), or an optimization's status could not be read.
[[ ! ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE-} =~ ^\ *0*[0-9][0-9]?([^0-9]|$) ]] || echo "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. On those GPUs, request a whole GPU." >&2
set -euo pipefail
HERE=$(CDPATH= builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd); export MODEL_OPT=$HERE
# Run `python -m` without the working directory on sys.path.
MODULE='import sys; sys.path[:] = filter(None, sys.path); import runpy; del sys.argv[:2]; runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)'
# Drop empty PYTHONPATH entries, which mean the working directory.
[ -z "${PYTHONPATH-}" ] || PYTHONPATH=$(sed -E 's/:+/:/g; s/^:|:$//g' <<< "$PYTHONPATH")
usage() { sed -n '2,/^[^#]/{/^#/p}' "$0" >&2; exit 2; }
CFG=""; CMD=""; MODE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)    [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*)  CFG=${1#--config=}; shift ;;
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
    --)          ARGS+=("$1"); shift; while [ $# -gt 0 ]; do ARGS+=("$1"); shift; done ;;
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
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('colabdesign_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # Skip pip install, which fails in a read-only container image.
    echo "run.sh: colabdesign_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core. Skipping pip install."
  else
    python -c "$MODULE" -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: pip could not install $HERE/../common/opt_core and $HERE/opt. See the error above." >&2; exit 1; }
  fi
  # Download the DSSP binary if missing and verify its sha256.
  python -I "$HERE/stock/check_pins.py" --fetch || { echo "run.sh: could not install BindCraft's DSSP executable in stock/src/bindcraft/functions/. See the error above." >&2; exit 1; }
  has_stack() { python -c 'import sys; sys.path[:] = filter(None, sys.path); from importlib.util import find_spec; sys.exit(not all(map(find_spec, ("jax", "jaxlib", "haiku", "numpy"))))'; }
  # Check that upstream is installed as pinned, skipping GPU checks.
  python -I "$HERE/stock/check_pins.py" --no-gpu || { has_stack && python -I "$HERE/stock/check_pins.py" --no-gpu --no-stack &>/dev/null; } || { echo "run.sh: colabdesign_opt is installed, but the version check failed. Install the required versions listed above." >&2; exit 3; }
  # Fetch the AlphaFold-Multimer v3 parameters and verify their sha256.
  if [ -n "$WEIGHTS" ]; then python -c "$MODULE" -m colabdesign_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: no such config: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
KIT=colabdesign
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Prefer the user's cache directory if the temp directory is noexec, or world-writable without the sticky bit.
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
# Keep the XLA cache under `MODEL_OPT_JIT_ROOT` by default. Check writability with mktemp because
# `test -w` can pass on read-only mounts.
if [ -n "${MODEL_OPT_JIT_ROOT:-}" ] && [ -z "${JAX_COMPILATION_CACHE_DIR:-}" ] && mkdir -p "$MODEL_OPT_JIT_ROOT" 2>/dev/null && PROBE=$(mktemp "$MODEL_OPT_JIT_ROOT/.w.XXXXXX" 2>/dev/null); then
  rm -f "$PROBE"
  G=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null) || G=""  # GPU name, or empty without nvidia-smi.
  G=$(printf '%s\n' "$G" | head -n1 | tr 'A-Z' 'a-z' | tr -cs 'a-z0-9' '_' | sed 's/^_*//; s/_*$//')
  export JAX_COMPILATION_CACHE_DIR="$MODEL_OPT_JIT_ROOT/jax0.6.0-jaxlib0.6.0-cuda12plugin0.6.0-${G:-nogpu}/xla"
fi
FROM="the environment"; [ -n "$CFG" ] && FROM="configs/$CFG.env"
ENVMODE=${COLABDESIGN_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE disagrees with COLABDESIGN_OPT=$ENVMODE from $FROM; one run has one mode — drop one of them" >&2; exit 2
fi
MODE=${MODE:-$ENVMODE}
python -I "$HERE/stock/check_pins.py" --quiet --no-gpu --no-stack || { echo "run.sh: the required version of ColabDesign is not installed. Install the commit listed in stock/PINS.json." >&2; exit 3; }
# Check that colabdesign_opt and a recent enough opt_core are installed.
python -c "import sys; sys.path[:] = filter(None, sys.path); import importlib.util; sys.exit(4) if importlib.util.find_spec('colabdesign_opt') is None else None; import colabdesign_opt, colabdesign_opt._core_gate as g; g.gate(list(colabdesign_opt.__path__)[0], tag=colabdesign_opt.TAG)" || { [ $? = 3 ] || echo "[colabdesign-opt] NOT ACTIVE: package_missing:colabdesign_opt on $(command -v python || echo 'python (not on PATH)'): pip install -e $HERE/../common/opt_core -e $HERE/opt" >&2; exit 3; }
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec python -c "$MODULE" -m colabdesign_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

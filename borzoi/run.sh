#!/bin/bash
# Run Borzoi variant scoring with speed optimizations.
#   run.sh install [--weights DIR]                  Install into the current Python. --weights also downloads DIR/f0/model0_best.h5.
#   run.sh check [options]                          Check the setup without running the model.
#   run.sh sad [options] <borzoi_sad.py arguments>  Score the variants in a VCF file and write <out_dir>/sad.h5.
# Options:
#   --mode exact|off         exact: faster, and should match off with --det 1. off: the original script. [Default: $BORZOI_OPT, or exact]
#   --config h100|a100|h200  Load the settings for this GPU from configs/.
#   --det 0|1                1 makes runs reproducible: fixed CPU instruction set, one BLAS thread, no cuDNN autotuning. [Default: 0]
#   --allow-partial          No longer needed, and has no effect.
# Exit codes: 0 success, 1 failure, 2 usage error, 3 a setup check failed.
# If borzoi_sad.py fails, its exit code is returned. Set MODEL_OPT_VERBOSE=1 to print detailed status lines.
set -euo pipefail
HERE=$(CDPATH='' builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd); export MODEL_OPT=$HERE
usage() { sed -n '2,12p' "$0" >&2; exit 2; }
# Keep python -c from importing modules from the current directory.
NO_CWD='import sys; sys.path[:] = filter(None, sys.path)'
RUN_MODULE=(python -c "$NO_CWD; import runpy; runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")
# An empty entry of PYTHONPATH also means the current directory.
[ -z "${PYTHONPATH-}" ] || PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^://; s/:$//')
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
case "$CMD" in sad|check|install) ;; *) usage ;; esac
if [ "$CMD" = install ]; then
  [ -z "$CFG" ] && [ -z "$MODE" ] || { echo "run.sh: install does not take --config or --mode. Pass them to sad or check." >&2; exit 2; }
  WDIR=""; set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights)   [ $# -ge 2 ] && [ -n "$2" ] || usage; WDIR=$2; shift 2 ;;
      --weights=*) WDIR=${1#--weights=}; [ -n "$WDIR" ] || usage; shift ;;
      *) echo "run.sh: install: unexpected argument $1 (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python > /dev/null || { echo "run.sh: python not found on PATH. Activate your Borzoi environment." >&2; exit 3; }
  if python -I -c "import os,sys,borzoi_opt; sys.exit(0 if os.path.realpath(borzoi_opt.__file__).startswith(os.path.realpath(sys.argv[1])+os.sep) else 1)" "$HERE/opt" 2>/dev/null; then
    echo "[borzoi-opt install] already installed from $HERE/opt; skipping pip install"
  else
    echo "[borzoi-opt install] installing $HERE/opt in editable mode with $(command -v python)"
    "${RUN_MODULE[@]}" pip install --no-deps --no-build-isolation -e "$HERE/opt" || { echo "run.sh: pip install failed (exit $?)" >&2; exit 1; }
  fi
  python -E ${PYTHONNOUSERSITE:+-s} "$HERE/stock/check_pins.py" || exit $?  # Fails if upstream code differs from the pinned versions.
  if [ -n "$WDIR" ]; then "${RUN_MODULE[@]}" borzoi_opt.weights "$WDIR" || exit $?; fi
  echo "[borzoi-opt install] done.${WDIR:+ Use $(printf %q "$WDIR")/f0/model0_best.h5 as <model_file>.} To check the setup, run: bash run.sh check --config h100"
  exit 0
fi
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: no such config: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
FROM="the environment"; [ -n "$CFG" ] && FROM="configs/$CFG.env"
ENVMODE=${BORZOI_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE conflicts with BORZOI_OPT=$ENVMODE from $FROM. Set only one of them." >&2; exit 2
fi
MODE=${MODE:-$ENVMODE}
python -c "$NO_CWD; import borzoi_opt" 2>/dev/null || { echo "run.sh: borzoi_opt is not installed for $(command -v python || echo 'python (not on PATH)'). Run: pip install -e $HERE/opt" >&2; exit 3; }
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec "${RUN_MODULE[@]}" borzoi_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

#!/bin/bash
# Sample protein sequences for a given structure with ESM-IF1.
#
# Usage:
#   run.sh install [--weights DIR]
#   run.sh check [--mode off|fast] [--config GPU]
#   run.sh design (PDBFILE | --input PATH) [--outpath FILE | --out DIR] [options]
#
# Commands:
#   install  Install this package and opt_core in the current Python environment (pip install -e),
#            and check the fair-esm version. With --weights, also download the checkpoint to DIR if
#            needed, and check it. To use that copy, set ESM_IF1_WEIGHTS to
#            DIR/esm_if1_gvp4_t16_142M_UR50.pt.
#   check    Show the installed packages, the checkpoint's checksum and the GPU without running the model.
#   design   Sample sequences. See "run.sh design --help" for details.
#
# Options:
#   --mode off|fast  "fast" samples sequences in batches.
#                    "off" runs the original sample_sequences.py once per structure.
#                    Default: $ESM_IF1_OPT if set, otherwise fast.
#   --config GPU     Load configs/GPU.env (h100, a100 or h200), which sets the GPU that "check" expects.
#   --input PATH     A .pdb or .cif file, or a directory of them.
#   --out DIR        Write one FASTA file per structure to DIR/seqs.
#   --seed N         Random seed (default: a new seed for each run). Fast mode only.
#   --det [0|1]      1 sets the default seed to 37 and has no other effect. Fast mode only.
#   --batch_size B   Batch size (default: 64). Fast mode only.
#
# These work as in the original script: PDBFILE, --chain, --temperature (default: 1.0), --outpath,
# --num-samples (default: 1), --multichain-backbone and --nogpu.
#
# Set MODEL_OPT_VERBOSE=1 to print detailed status lines.
#
# Exit codes:
#   0  Success.
#   1  The run or installation failed, or some sequences are missing.
#   2  Invalid arguments, or the input was not found.
#   3  A required package or file is missing, or --mode off found optimizations already loaded.
set -u
if [[ :${PYTHONPATH:-x}: == *::* ]]; then
  echo "[esm_if1-opt] NOTE: ignoring the empty entry in PYTHONPATH, which stands for the current folder." >&2
  PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')
fi
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
[ ! -L "${BASH_SOURCE[0]}" ] || echo "[esm_if1-opt] NOTE: run.sh is a symlink, so the files in $HERE will be used." >&2
SAFE='import sys; sys.path[:] = filter(None, sys.path)'
# Locate the kit via the installed package when run.sh is copied elsewhere.
# In a sticky folder such as /tmp, anyone can add an opt/, so it must have the same owner as run.sh.
[ -d "$HERE/opt/esm_if1_opt" ] && { [ ! -k "$HERE" ] || [ "$(stat -c %u "$HERE/opt")" = "$(stat -Lc %u "${BASH_SOURCE[0]}")" ]; } || {
  [ ! -d "$HERE/opt/esm_if1_opt" ] || echo "[esm_if1-opt] WARNING: looking for the installed kit, since $HERE is a shared folder whose run.sh and opt/ have different owners." >&2
  HERE=$(PYTHONSAFEPATH=1 python -c "$SAFE; import esm_if1_opt; print(esm_if1_opt.__path__[0] + '/../..')") || exit 3
}
export MODEL_OPT="$HERE"
usage() { sed '1d; /^#/!Q' "$0" >&2; exit 2; }
[ . -ef "$HERE" ] || export PYTHONSAFEPATH=1
M=(-m)  # Python 3.10 lacks both PYTHONSAFEPATH and -P.
[ . -ef "$HERE" ] || python -I -S -P -c '' 2>/dev/null || M=(-c "$SAFE; import runpy; runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")
if [ "${1:-}" = install ]; then
  shift; WEIGHTS_DIR=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] || usage; WEIGHTS_DIR="$2"; shift 2 ;;
      --weights=*) WEIGHTS_DIR="${1#--weights=}"; [ -n "$WEIGHTS_DIR" ] || usage; shift ;;
      *) usage ;;
    esac
  done
  # Skip pip if both packages are already installed from this checkout, since pip cannot rerun in read-only images.
  if python -I -c "import importlib.util as u, os, sys
want = {'esm_if1_opt': sys.argv[1], 'opt_core': sys.argv[2]}
for name, root in want.items():
    s = u.find_spec(name)
    if s is None or not s.origin or not os.path.realpath(s.origin).startswith(os.path.realpath(root) + os.sep):
        sys.exit(1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    echo "[esm_if1-opt] install: esm_if1_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core. Skipping pip install."
  else
    python "${M[@]}" pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "[esm_if1-opt] install FAILED: pip install -e ../common/opt_core -e opt (exit $?)" >&2; exit 1; }
  fi
  PINNED=1
  python -I "$HERE/stock/check_pins.py" || {
    PINNED=""
    echo "[esm_if1-opt] WARNING: could not confirm that the expected version of fair-esm is installed (see above). Continuing anyway, but other versions may fail." >&2
  }
  if [ -n "$WEIGHTS_DIR" ]; then python "${M[@]}" esm_if1_opt.weights "$WEIGHTS_DIR" || exit $?; fi
  [ -n "$PINNED" ] || python -c "$SAFE; sys.path.insert(0, sys.argv[1]); import esm.inverse_folding" "$HERE" || { echo "[esm_if1-opt] install FAILED: could not import fair-esm (see above)." >&2; exit 3; }
  exit 0
fi
CMD=""; CFG=""; MODE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config) [ $# -ge 2 ] || usage; CFG="$2"; shift 2 ;;
    --config=*) CFG="${1#--config=}"; shift ;;
    --mode) [ $# -ge 2 ] || usage; MODE="$2"; shift 2 ;;
    --mode=*) MODE="${1#--mode=}"; shift ;;
    --) shift; while [ $# -gt 0 ]; do ARGS+=("$1"); shift; done ;;
    *) if [ -z "$CMD" ] && [[ "$1" != -* ]]; then CMD="$1"; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in design|check) ;; *) usage ;; esac
if [ -n "$CFG" ]; then
  [[ $CFG != *..* && -f "$HERE/configs/$CFG.env" ]] || { echo "run.sh: unknown --config '$CFG'. Choose from: $(ls "$HERE/configs" | sed 's/\.env$//' | tr '\n' ' ')" >&2; exit 2; }
  # shellcheck disable=SC1090
  source "$HERE/configs/$CFG.env" || exit 2
fi
python -c "$SAFE; import esm_if1_opt" 2>/dev/null || { echo "[esm_if1-opt] NOT ACTIVE: esm_if1_opt is not installed in this Python environment ($(command -v python || echo 'python is not on PATH')). To install it, run: bash $HERE/run.sh install" >&2; exit 3; }
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec python "${M[@]}" esm_if1_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

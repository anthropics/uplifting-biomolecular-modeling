#!/bin/bash
# Usage: bash run.sh install [--weights DIR]
#        bash run.sh design --out DIR [--input FILE] [--mode MODE] [--config GPU] [-- OVERRIDES]
#        bash run.sh check [--mode MODE] [--config GPU]
#
#   install        Install the kit in the active Python environment, which must already have Proteina-Complexa.
#   design         Generate binders with 'complexa generate'. Reusing an output folder can overwrite its designs.
#   check          Check the installation, the sizes of the weight files and the GPU, without loading the model.
#
#   --weights DIR  Download any missing weights to DIR, and verify them.
#   --out DIR      Output folder. Designs are saved in DIR/inference, and the log in DIR/design.log.
#   --input FILE   JSON or YAML file with one target (see README.md). For a built-in one, pass ++generation.task_name=NAME.
#   --mode MODE    fast   Fastest, with small numerical differences (the default, unless you set COMPLEXA_OPT).
#                  exact  A smaller speedup, but matches off.
#                  big    Uses less GPU memory, for large inputs.
#                  off    Runs the original code.
#   --config GPU   Load the settings in configs/GPU.env (a100, h100 or h200).
#   OVERRIDES      Passed to 'complexa generate', such as ++seed=5 ++generation.dataloader.dataset.nres.nsamples=32.
#                  To skip scoring, add ++generation.search.algorithm=single-pass ++generation.reward_model=null.
#
# Set LOCAL_CODE_PATH to the Proteina-Complexa source folder, and CKPT_PATH to the weights folder.
# Set MODEL_OPT_VERBOSE=1 to print detailed status lines.
#
# Exit codes: 0 success, 1 a failed or incomplete run, install or download, 2 invalid arguments,
#             3 a setup problem, such as missing weights.
set -euo pipefail
HERE=$(CDPATH='' builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd); export MODEL_OPT=$HERE
COPY=$HERE
[ ! -L "${BASH_SOURCE[0]}" ] || { HERE=$(readlink -f "${BASH_SOURCE[0]}"); HERE=${HERE%/*}; MODEL_OPT=$HERE; }  # If this script is a link, use the folder of the real one.
# A copy of the kit that is made of links keeps its own configs, if the link's owner owns them and the folder isn't sticky.
[ "$COPY" != "$HERE" ] && [ ! -k "$COPY" ] && [ "$COPY/stock/PINS.json" -ef "$HERE/stock/PINS.json" ] && [ -d "$COPY/configs" ] &&
  [ "$(stat -c %u -- "$COPY/configs")" = "$(stat -c %u -- "${BASH_SOURCE[0]}")" ] || COPY=$HERE
export PYTHONSAFEPATH=1
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')  # Drop empty entries.
usage() { sed -n '2,25p' "$0" | cut -c3- >&2; exit 2; }
if [ "${1:-}" = install ]; then
  shift; WEIGHTS=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: --weights needs a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: --weights needs a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; shift ;;
      *) echo "run.sh: unknown argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python not found on PATH. Activate the environment where Proteina-Complexa is installed." >&2; exit 3; }
  if python -I -c "import os,sys,site,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('complexa_opt','opt_core')]; pth=any(os.path.isfile(os.path.join(d,'complexa_opt_autoload.pth')) for d in site.getsitepackages()+[site.getusersitepackages()]); sys.exit(0 if pth and all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    echo "run.sh: complexa_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core, so pip install was skipped."
  else
    PIP=(python -m pip install)
    # Upstream's environment has no pip.
    if command -v uv >/dev/null && ! python -P -c 'import pip' 2>/dev/null; then PIP=(uv --directory / pip install --python "$(command -v python)"); fi
    "${PIP[@]}" -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: the install failed (see above). Check that pip or uv is available, and that $HERE/../common/opt_core and $HERE/opt exist." >&2; exit 1; }
  fi
  python -I "$HERE/stock/check_pins.py" || { echo "run.sh: the kit is installed, but the Proteina-Complexa version check failed (see above). Make sure the supported version is installed, and that LOCAL_CODE_PATH points to its source folder." >&2; exit 3; }
  if [ -n "$WEIGHTS" ]; then python -m complexa_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
CFG=""; CMD=""; MODE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)    [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*)  CFG=${1#--config=}; shift ;;
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
    --) ARGS+=("$1"); shift; while [ $# -gt 0 ]; do ARGS+=("$1"); shift; done ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in design|check) ;; *) usage ;; esac
[[ ! ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE-} =~ ^\ *0*[0-9][0-9]?([^0-9]|$) ]] || echo "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. On those GPUs, request a whole GPU." >&2
probe_err=$(python -c "import complexa_opt" 2>&1 >/dev/null) || { case "$probe_err" in *"[complexa-opt] NOT ACTIVE"*) echo "$probe_err" >&2 ;; *) echo "[complexa-opt] NOT ACTIVE: complexa_opt is not installed for $(command -v python || echo 'python (not on PATH)'). Activate its environment, or run: bash $HERE/run.sh install" >&2 ;; esac; exit 3; }
# Check the opt_core pin before sourcing any config.
python -c "from complexa_opt import core_gate; core_gate()" >/dev/null || exit 3
[ "$CMD" = check ] || [ -n "$CFG${COMPLEXA_INIT:-}" ] || CFG=h100  # Upstream needs the variables that a config sets.
if [ -n "$CFG" ]; then
  [ -f "$COPY/configs/$CFG.env" ] || COPY=$HERE
  [ -f "$COPY/configs/$CFG.env" ] || { echo "run.sh: unknown config '$CFG'. Choose from: $(ls "$COPY/configs" | sed 's/\.env$//' | tr '\n' ' ')" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $COPY/configs/, not a path" >&2; exit 2; }
  # shellcheck disable=SC1090
  source "$COPY/configs/$CFG.env"
  [ -d "${MODEL_OPT-}/opt" ] && [ ! -k "${MODEL_OPT-}" ] || MODEL_OPT=$HERE  # Don't use an incomplete copy or a sticky folder as the kit.
fi
MODE_ARGS=(); [ -n "$MODE" ] && MODE_ARGS=(--mode "$MODE")
exec python -m complexa_opt "$CMD" "${MODE_ARGS[@]}" "${ARGS[@]}"

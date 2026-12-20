#!/bin/bash
# Usage: bash run.sh install [--weights DIR [--model KEY|REPO]]
#        bash run.sh check
#   install           Install gpnstar_opt and opt_core, then check the versions of gpn and its dependencies.
#   --weights DIR     Also download the model weights to DIR and verify them. Afterward, set HF_HOME=DIR.
#   --model KEY|REPO  Model name or Hugging Face repository ID to download (default: v100-200m).
#   check             Check the GPU, the installed packages and the v100-200m weights (if downloaded).
# To use the optimizations, run `GPNSTAR_OPT=exact gpn star vep ...`,
# or call gpnstar_opt.enable() in Python before loading a model with gpn.star.inference.
# Set PYTHON to choose the interpreter (default: python).
# Exit codes: 0 success, 1 installation failed, 2 usage error, 3 a check failed.
set -euo pipefail
HERE="$(CDPATH='' builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
export PYTHONSAFEPATH=1  # Keep the working directory off the import path.
PYTHONPATH=$(printf %s "${PYTHONPATH:-}" | sed -E 's/:+/:/g; s/^:|:$//g')  # An empty entry would put it back.
usage() { sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'; }
install_verb() {  # Install opt_core and this kit, check version pins, and optionally stage weights.
  local WEIGHTS="" WMODEL=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "[gpnstar-opt] run.sh: --weights requires a directory (usage: run.sh install [--weights DIR [--model KEY|REPO]])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "[gpnstar-opt] run.sh: --weights requires a directory" >&2; exit 2; }; shift ;;
      --model) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "[gpnstar-opt] run.sh: --model requires a model name or repository ID, such as v100-200m" >&2; exit 2; }; WMODEL=$2; shift 2 ;;
      --model=*) WMODEL=${1#*=}; [ -n "$WMODEL" ] || { echo "[gpnstar-opt] run.sh: --model requires a model name or repository ID, such as v100-200m" >&2; exit 2; }; shift ;;
      *) echo "[gpnstar-opt] run.sh: unknown argument '$1' (usage: run.sh install [--weights DIR [--model KEY|REPO]])" >&2; exit 2 ;;
    esac
  done
  [ -z "$WMODEL" ] || [ -n "$WEIGHTS" ] || { echo "[gpnstar-opt] run.sh: --model requires --weights DIR" >&2; exit 2; }
  command -v "$PY" >/dev/null || { echo "[gpnstar-opt] run.sh: $PY was not found on PATH. Activate your Python environment or set PYTHON." >&2; exit 3; }
  local CORE="$HERE/../common/opt_core"
  if "$PY" -I -c "import os,sys,importlib.util as u; d=os.path.realpath(sys.argv[1]); x=u.find_spec('gpnstar_opt'); sys.exit(0 if x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) else 1)" "$HERE/opt" 2>/dev/null; then
    # Skip pip, since the container image may be read-only.
    echo "[gpnstar-opt] run.sh: gpnstar_opt is already installed from $HERE/opt, skipping pip install"
  else
    [ -f "$CORE/pyproject.toml" ] || { echo "[gpnstar-opt] run.sh: opt_core was not found at $CORE. Keep the common/ directory next to gpnstar/." >&2; exit 1; }
    "$PY" -m pip install --no-deps --no-build-isolation -e "$CORE" -e "$HERE/opt" || { echo "[gpnstar-opt] run.sh: pip could not install $CORE and $HERE/opt (see its output above). This step downloads nothing, so setuptools must already be installed (it is listed in environment/requirements.lock)." >&2; exit 1; }
  fi
  "$PY" -I "$HERE/stock/check_pins.py" || { echo "[gpnstar-opt] run.sh: gpnstar_opt is installed, but the check of gpn and its dependencies failed. Fix the errors above and run this command again." >&2; exit 3; }
  if [ -n "$WEIGHTS" ]; then local WM=(); [ -n "$WMODEL" ] && WM=(--model "$WMODEL"); "$PY" -m gpnstar_opt.weights "$WEIGHTS" ${WM[@]+"${WM[@]}"} || exit $?; fi
  "$PY" -c "import gpnstar_opt; print('[gpnstar-opt] installed gpnstar_opt', gpnstar_opt.__version__, 'from', gpnstar_opt.__file__)"
}
[ $# -ge 1 ] || { usage >&2; exit 2; }
CMD="$1"; shift
case "$CMD" in
  install) install_verb "$@" ;;
  check)
    [ $# -eq 0 ] || { echo "[gpnstar-opt] run.sh: check takes no arguments" >&2; usage >&2; exit 2; }
    "$PY" -c "import gpnstar_opt" 2>/dev/null || { echo "[gpnstar-opt] NOT ACTIVE: gpnstar_opt is not installed on $(command -v "$PY" || echo "$PY (not on PATH)"). Run: bash $HERE/run.sh install" >&2; exit 3; }
    exec "$PY" -m gpnstar_opt check
    ;;
  -h|--help|help) usage ;;
  *) echo "[gpnstar-opt] run.sh: unknown command '$CMD' (install | check)" >&2; usage >&2; exit 2 ;;
esac

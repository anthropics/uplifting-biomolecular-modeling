#!/usr/bin/env bash
# Entry point for the ProGen2 kit, a thin wrapper over `python -m progen2_opt`.
#
# Usage:
#     run.sh install [--weights DIR [--model M]]
#     run.sh check|sample|score [--mode exact|off] [--model M] ...
set -euo pipefail
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path on Python 3.11+.
while [[ ":${PYTHONPATH:-x}:" == *::* ]]; do  # An empty entry in PYTHONPATH also means the working directory.
  PYTHONPATH=${PYTHONPATH//::/:}; PYTHONPATH=${PYTHONPATH#:}; PYTHONPATH=${PYTHONPATH%:}
done
# On Pythons before 3.11, drop the working directory from sys.path.
SAFE='import sys; sys.path[0] = sys.path[0] or "/dev/null"'
MODULE=(-c "$SAFE; import runpy; runpy._run_module_as_main(sys.argv.pop(1))")  # Used in place of `python -m`.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ARGS=("$@")
CMD="${ARGS[0]:-}"
case "$CMD" in
  install)
    PY="${PROGEN2_PYTHON:-python}"; WEIGHTS=""; MODEL=()
    set -- "${ARGS[@]:1}"
    while [ $# -gt 0 ]; do
      case "$1" in
        --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: --weights needs a directory (usage: run.sh install [--weights DIR [--model M]])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
        --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: --weights needs a directory" >&2; exit 2; }; shift ;;
        --model) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: --model needs a model name (usage: run.sh install --weights DIR --model progen2-<size>)" >&2; exit 2; }; MODEL=(--model "$2"); shift 2 ;;
        --model=*) MODEL=(--model "${1#*=}"); shift ;;
        *) echo "run.sh: unknown argument '$1' (usage: run.sh install [--weights DIR [--model M]])" >&2; exit 2 ;;
      esac
    done
    [ -z "${MODEL[*]:-}" ] || [ -n "$WEIGHTS" ] || { echo "run.sh: install --model also needs --weights DIR" >&2; exit 2; }
    command -v "$PY" >/dev/null || { echo "run.sh: '$PY' not found. Set PROGEN2_PYTHON to the Python to install into, or put it on PATH" >&2; exit 3; }
    if "$PY" -I -c "import os,sys,importlib.util as u; d=os.path.realpath(sys.argv[1]); x=u.find_spec('progen2_opt'); sys.exit(0 if x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) else 1)" "$HERE/opt" 2>/dev/null; then
      # Rerunning pip would fail in a read-only container image.
      echo "run.sh: progen2_opt is already installed from $HERE/opt, skipping pip"
    else
      "$PY" "${MODULE[@]}" pip install --no-deps --no-build-isolation -e "$HERE/opt" || { echo "run.sh: could not install $HERE/opt (see pip's error above). If setuptools is missing or too old, run '$PY -m pip install --no-deps -r $HERE/environment/requirements.lock' first" >&2; exit 1; }
    fi
    "$PY" -I "$HERE/stock/check_pins.py" || { echo "run.sh: installed, but the check of the required packages and original ProGen2 files failed (see above)" >&2; exit 3; }
    # Download the checkpoints and verify their sha256 checksums.
    if [ -n "$WEIGHTS" ]; then "$PY" "${MODULE[@]}" progen2_opt.weights "$WEIGHTS" ${MODEL[@]+"${MODEL[@]}"} || exit $?; fi
    exit 0 ;;
esac
export PYTHONDONTWRITEBYTECODE=1
PY="${PROGEN2_PYTHON:-python}"
if ! "$PY" -c "$SAFE; import progen2_opt" 2>/dev/null; then
  echo "[progen2-opt] NOT ACTIVE: progen2_opt is not installed for $PY. Install it with: $PY -m pip install -e $HERE/opt" >&2
  exit 3
fi
exec "$PY" "${MODULE[@]}" progen2_opt "${ARGS[@]}"

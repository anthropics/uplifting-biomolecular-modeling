#!/bin/bash
# Usage: bash run.sh <command>
#   install         Install enformer-pytorch 0.8.12 and enformer_opt, and list packages that differ from the tested versions.
#   check [--json]  Check whether the optimizations can run on this machine, without running a model.
#
# To speed up your own script, run: ENFORMER_OPT=exact python your_script.py (or call enformer_opt.enable() in it).
# Set PYTHON to choose the interpreter (default: python).
# Exit codes: 0 success, 2 invalid arguments, 3 a check failed.
set -euo pipefail
HERE="$(CDPATH='' builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
export PYTHONSAFEPATH=1  # Keep the working directory off the import path (Python 3.11+).
# An empty entry in PYTHONPATH also means the working directory.
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH="$(printf %s "$PYTHONPATH" | tr -s : | sed 's/^://; s/:$//')"
NO_CWD='import sys; sys.path[:] = filter(None, sys.path)'  # Drop the working directory from sys.path on Python 3.10.
RUN_MODULE=("$PY" -c "$NO_CWD; import runpy; runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")
usage() { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; }
[ $# -ge 1 ] || { usage; exit 2; }
CMD="$1"; shift
case "$CMD" in
  install)
    [ $# -eq 0 ] || { echo "[enformer-opt] run.sh: install takes no arguments" >&2; usage >&2; exit 2; }
    "${RUN_MODULE[@]}" pip install --no-deps "$HERE/stock/enformer_pytorch-0.8.12-py3-none-any.whl"
    # Install the kit in editable mode. Its kernels are located relative to the package.
    "${RUN_MODULE[@]}" pip install --no-deps --no-build-isolation -e "$HERE/opt"
    # Fail if upstream's version differs from the pin or a pinned file is missing.
    "$PY" -I "$HERE/stock/check_pins.py" || exit $?
    # Library version mismatches (exit 4) are not an error.
    rc=0; "$PY" -I "$HERE/stock/check_pins.py" --quiet --stack kit || rc=$?
    [ "$rc" -eq 0 ] || [ "$rc" -eq 4 ] || exit "$rc"
    "$PY" -c "$NO_CWD; import enformer_opt; print('[enformer-opt] installed enformer_opt', enformer_opt.__version__, 'from', enformer_opt.__file__)"
    ;;
  check)
    exec "${RUN_MODULE[@]}" enformer_opt check "$@"
    ;;
  -h|--help|help) usage ;;
  *) echo "[enformer-opt] run.sh: unknown command '$CMD' (use install or check)" >&2; usage >&2; exit 2 ;;
esac

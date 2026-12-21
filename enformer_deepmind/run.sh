#!/bin/bash
# Faster inference for DeepMind's Enformer (the TensorFlow Hub model). Usage:
#   bash run.sh install         Install this package, check dependency versions, and check the weights if they are in TFHUB_CACHE_DIR.
#   bash run.sh check [--json]  Check that the optimizations can run here. Prints DRY (dry run) if so, or NOT ACTIVE and the reason.
# To turn the optimizations on, call enformer_deepmind_opt.enable() in your script, or run:
#   ENFORMER_DEEPMIND_OPT=exact python your_script.py
# Set PYTHON to choose the interpreter that run.sh uses (default: python).
# Exit codes of run.sh: 0 success, 2 usage error, 3 the optimizations cannot run or the weights check failed.
set -euo pipefail
HERE="$(CDPATH='' builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python}"
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path (Python 3.11+).
# An empty entry in PYTHONPATH also means the working directory.
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH="$(printf %s "$PYTHONPATH" | sed 's/::*/:/g; s/^://; s/:$//')"
# Drop the working directory on Python 3.10, which ignores PYTHONSAFEPATH.
NO_CWD='import sys; sys.path[:] = filter(None, sys.path)'
RUN_MODULE=("$PY" -c "$NO_CWD; import runpy; runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")
usage() { sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; }
[ $# -ge 1 ] || { usage; exit 2; }
CMD="$1"; shift
case "$CMD" in
  install)
    [ $# -eq 0 ] || { echo "[enformer-deepmind-opt] run.sh: install takes no arguments" >&2; usage >&2; exit 2; }
    "${RUN_MODULE[@]}" pip install --no-deps --no-build-isolation -e "$HERE/opt"
    rc=0; "$PY" -I "$HERE/stock/check_pins.py" --stack || rc=$?  # Version mismatches (exit 4) are informational.
    [ "$rc" -eq 0 ] || [ "$rc" -eq 4 ] || exit "$rc"
    MODEL="${TFHUB_CACHE_DIR:-}/c444fdff3e183daf686869692c26e00391f6773c"
    if [ -n "${TFHUB_CACHE_DIR:-}" ] && [[ -e $MODEL || -L $MODEL ]]; then "$PY" -I "$HERE/stock/check_pins.py" --quiet --weights "$TFHUB_CACHE_DIR" || exit $?
    else echo "[enformer-deepmind-opt] no model found in TFHUB_CACHE_DIR, so no weights were checked"; fi
    "$PY" -c "$NO_CWD; import enformer_deepmind_opt as k; print('[enformer-deepmind-opt] installed enformer_deepmind_opt', k.__version__, 'from', k.__file__)"
    ;;
  check)
    exec "${RUN_MODULE[@]}" enformer_deepmind_opt check "$@"
    ;;
  -h|--help|help) usage ;;
  *) echo "[enformer-deepmind-opt] run.sh: unknown command '$CMD' (use install or check)" >&2; usage >&2; exit 2 ;;
esac

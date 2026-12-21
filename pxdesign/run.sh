#!/usr/bin/env bash
print_help() {
  cat <<'EOF'
Usage: bash run.sh COMMAND [options]

Run PXDesign binder design with inference optimizations.

Commands:
  install [--weights DIR]   Install the kit. With --weights, also download the weights to DIR.
  design -i FILE -o DIR     Design binders for the tasks in FILE (YAML or JSON), writing to DIR.
                            Also accepts the options of 'pxdesign infer'.
  check                     Check the installation and GPU without running the model.
  warm                      Compile the GPU code ahead of time by running one small design.

Options:
  --mode MODE    fast   Fastest (default). Results differ slightly from the original code.
                 exact  Should match --mode off when both runs use --det 1 and the same --seeds.
                 big    Uses less GPU memory, for large inputs.
                 off    Runs the original code.
  --config NAME  Load GPU settings from configs/NAME.env: h100 (default), a100 or h200.
  --det 0|1      With 1 and --seeds, design runs are deterministic. Default: 0.

Before running design, check or warm, set PXDESIGN_CKPT_DIR=DIR/checkpoint and
PROTENIX_DATA_ROOT_DIR=DIR/ccd_cache, where DIR is the weights directory.
Use a new output directory for each run.

Run 'pxdesign-opt design --help' for all options. See README.md for setup and examples.
Set MODEL_OPT_VERBOSE=1 to print detailed status lines.

Exit codes: 0 success, 1 run failed, 2 usage error, 3 setup error or mode unavailable.
EOF
}
case "${1:-} ${2:-}" in "-h "*|"--help "*|"install -h"|"install --help") print_help; exit 0 ;; esac
# A first run needs room to build kernels. The spare folder must be private, and short enough for socket paths.
has_room() (set -C; f=$(mktemp -up "$1") && trap 'rm "$f"' EXIT && echo > "$f") 2>/dev/null
_TMP=${TMPDIR:-/tmp} _SPARE=${XDG_CACHE_HOME:-~/.cache}/model_opt_tmp
if [ -w "$_TMP" ] && ! has_room "$_TMP" && [ -O ~ ] && [ ${#_SPARE} -le 75 ] &&
  mkdir -p -m 700 "$_SPARE" 2>/dev/null && [[ $(stat -c '%u %a' "$_SPARE") == "$EUID "*700 ]] && has_room "$_SPARE"; then
  echo "WARNING: $_TMP is full, so temporary files go to $_SPARE." >&2; export TMPDIR=$_SPARE
fi
set -euo pipefail
[ -z "${MODEL_OPT-}" ] || [ -d "$MODEL_OPT/opt/pxdesign_opt" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
HERE=$(f=${BASH_SOURCE[0]-}; d=$(cd "$(dirname "$f")" && pwd); [[ ! -L $f && ! -L $d && $d -ef $(dirname "$f") ]] && echo "$d" || dirname "$(readlink -f "$f")")
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path on Python 3.11+.
if [[ :${PYTHONPATH:-x}: == *::* ]]; then  # Python reads an empty entry as the working directory.
  PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')
  for _name in pxdesign protenix; do [ ! -f $_name/__init__.py ] || (set -f; IFS=:; for d in $PYTHONPATH; do [ ! "$d" -ef . ] || exit 0; done; echo "[pxdesign-opt] WARNING: this run uses the installed $_name, which may not be ./$_name. To use that copy, rerun with '.' in PYTHONPATH" >&2); done
fi
usage() { print_help >&2; exit 2; }
[ $# -ge 1 ] || usage
VERB=$1; shift
case "$VERB" in design|check|warm|install) ;; *) usage ;; esac
if [ "$VERB" = install ]; then
  WEIGHTS=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: install: unknown argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python not found on PATH. Activate the environment you want to install the kit into. See README.md." >&2; exit 3; }
  # Python before 3.11 ignores PYTHONSAFEPATH, so run from configs/ unless that changes the interpreter.
  old_python() { python -IS -c 'import sys; sys.version_info < (3, 11) and print(sys.executable)' 2>/dev/null; }
  if [[ -d $WEIGHTS || -e $(command -v python)3.10 ]] && [ -n "$(old_python)" ] && [ "$(old_python)" = "$(cd "$HERE/configs"; old_python)" ]; then [[ $WEIGHTS != [!/]* ]] || WEIGHTS=$(pwd -P)/$WEIGHTS; cd "$HERE/configs"; fi
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('pxdesign_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # Skip pip, since the container image may be read-only.
    echo "run.sh: pxdesign_opt and opt_core are already installed from this checkout ($HERE/opt, $HERE/../common/opt_core). Skipping pip install."
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: install failed (see the pip output above). Expected the shared library at $HERE/../common/opt_core and the kit package at $HERE/opt" >&2; exit 1; }
  fi
  python -I "$HERE/stock/check_pins.py" || { echo "run.sh: installed, but the version check failed (see the output above). A required package is missing or does not match the expected version. See STOCK.md." >&2; exit 3; }
  # Download weights and the CCD cache into DIR, then verify checksums.
  if [ -n "$WEIGHTS" ]; then python -m pxdesign_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
CONFIG=h100; MODE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config) CONFIG=$2; shift 2 ;;
    --config=*) CONFIG=${1#--config=}; shift ;;
    --mode) MODE=$2; ARGS+=("--mode" "$2"); shift 2 ;;
    --mode=*) MODE=${1#--mode=}; ARGS+=("--mode" "$MODE"); shift ;;
    *) ARGS+=("$1"); shift ;;
  esac
done
if [ -n "$MODE" ]; then
  case "$MODE" in off|exact|fast|big) ;; *) echo "[pxdesign-opt] unknown --mode $MODE (modes: off|exact|fast|big)" >&2; exit 2 ;; esac
  if [ -n "${PXDESIGN_OPT:-}" ] && [ "${PXDESIGN_OPT}" != "$MODE" ]; then echo "[pxdesign-opt] --mode $MODE disagrees with PXDESIGN_OPT=$PXDESIGN_OPT" >&2; exit 2; fi
fi
# Clear PXDESIGN_OPT so the installed .pth hook stays inactive here.
PXDESIGN_OPT= python -c "import pxdesign_opt" 2>/dev/null || { echo "run.sh: pxdesign_opt is not importable with $(command -v python || echo 'python (not on PATH)'). Install it with: pip install -e $HERE/../common/opt_core -e $HERE/opt" >&2; exit 3; }
python -c "import pxdesign_opt as k; k.core_gate()" >/dev/null || exit 3  # Exit if opt_core is missing or too old.
CFG="$HERE/configs/$CONFIG.env"
[ -f "$CFG" ] || { echo "[pxdesign-opt] configuration not found: $CFG (available in configs/: $(ls "$HERE/configs" | tr '\n' ' '))" >&2; exit 2; }
[[ $CONFIG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
# shellcheck disable=SC1090
source "$CFG"
exec python -m pxdesign_opt "$VERB" "${ARGS[@]}"

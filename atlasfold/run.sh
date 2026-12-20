#!/usr/bin/env bash
print_help() {
  cat <<'EOF'
Usage: bash run.sh COMMAND [options] [-- monomer|multimer atlasfold options]

Run AtlasFold with inference optimizations.

Commands:
  install [--weights DIR]   Install the kit. With --weights, also report whether the weights in
                            DIR match. They are not downloaded, and a mismatch is not an error.
  pred [options] -- monomer|multimer --input-fasta FILE --out-dir DIR
                            Predict structures. Everything after -- goes to 'atlasfold'.
  check                     Check the installation and GPU without running the model.
  warm [--multimer]         Compile the GPU kernels of a mode ahead of time.

Options (before --):
  --mode MODE      fast   Fastest on large inputs. Results differ slightly from the original code.
                   exact  Designed to match the original code when both runs use --det 1.
                   big    Uses less GPU memory, for large inputs.
                   off    Runs the original code (default).
  --det 0|1        1 makes the run deterministic (default 0). For pred, check and warm.
  --config NAME    Load GPU settings from configs/NAME.env, for example h100, h200 or a100.
                   Default: h100. Not for install.
  --weights DIR    Weights directory. Default: $ATLASFOLD_WEIGHTS_DIR.
  --allow-partial  Continue even if an optimization finds edited code or fails to install.
  --multimer       warm: use the multimer model.

Run 'atlasfold monomer --help' for the options after --. See README.md for setup and examples.
Set MODEL_OPT_VERBOSE=1 to print detailed status lines.

Exit codes: 0 success, 1 run failed, 2 usage error, 3 mode not enabled or stopped.
EOF
}
case "${1:-} ${2:-}" in "-h "*|"--help "*|"install -h"|"install --help") print_help; exit 0 ;; esac
set -euo pipefail
# A first run needs room to build kernels. The spare folder must be private, and short enough for socket paths.
has_room() (set -C; f=$(mktemp -up "$1") && trap 'rm "$f"' EXIT && echo > "$f") 2>/dev/null
_TMP=${TMPDIR:-/tmp} _SPARE=${XDG_CACHE_HOME:-~/.cache}/model_opt_tmp
if [ -w "$_TMP" ] && ! has_room "$_TMP" && [ -O ~ ] && [ ${#_SPARE} -le 75 ] &&
  mkdir -p -m 700 "$_SPARE" 2>/dev/null && [[ $(stat -c '%u %a' "$_SPARE") == "$EUID "*700 ]] && has_room "$_SPARE"; then
  echo "WARNING: $_TMP is full, so temporary files go to $_SPARE." >&2; export TMPDIR=$_SPARE
fi
[[ ! ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE-} =~ ^\ *0*[0-9][0-9]?([^0-9]|$) ]] || echo "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. On those GPUs, request a whole GPU." >&2
[ -z "${MODEL_OPT-}" ] || [ -d "$MODEL_OPT/opt/atlasfold_opt" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
HERE="$(f=${BASH_SOURCE[0]-}; d=$(cd "$(dirname "$f")" && pwd); [[ ! -L $f && ! -L $d && $d -ef $(dirname "$f") ]] && echo "$d" || dirname "$(readlink -f "$f")")"
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path on Python 3.11+.
[[ :${PYTHONPATH:-x}: != *::* ]] || PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')  # Python reads an empty entry as the working directory.
CFG_FILE="${ATLASFOLD_KIT_CONFIG:-$HERE/configs/h100.env}"; CFG_NAME=""; ARGS=()
while [ $# -gt 0 ]; do  # Arguments after `--` are passed on unchanged.
  case "$1" in
    --config)   [ $# -ge 2 ] && [ -n "$2" ] || { echo "run.sh: --config takes a name (see $HERE/configs/)" >&2; exit 2; }; CFG_NAME=$2; shift 2 ;;
    --config=*) CFG_NAME=${1#--config=}; [ -n "$CFG_NAME" ] || { echo "run.sh: --config= takes a name (see $HERE/configs/)" >&2; exit 2; }; shift ;;
    --)         ARGS+=("$@"); break ;;
    *)          ARGS+=("$1"); shift ;;
  esac
done
set -- ${ARGS[@]+"${ARGS[@]}"}
verb="${1:-}"; shift || true
if [ -n "$CFG_NAME" ]; then
  [ "$verb" != install ] || { echo "run.sh: install takes no --config (usage: run.sh install [--weights DIR])" >&2; exit 2; }
  CFG_FILE="$HERE/configs/$CFG_NAME.env"
  [ -f "$CFG_FILE" ] || { echo "run.sh: config not found: $CFG_NAME (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG_NAME != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
fi
[ -f "$CFG_FILE" ] && source "$CFG_FILE"
export ATLASFOLD_KIT_CONFIG="$CFG_FILE"
[ ! -f "$HERE/configs/h100.env" ] || export PYTHONPATH="$HERE/opt:$HERE/stock/src/src:$HERE/../common/opt_core${PYTHONPATH:+:$PYTHONPATH}"
case "$verb" in
  install)
    [[ ${1-} != --weights=* ]] || set -- --weights "${1#*=}" "${@:2}"
    # Python before 3.11 ignores PYTHONSAFEPATH, so run from configs/, which has no Python code.
    old_python() { python3 -IS -c 'import sys; sys.version_info < (3, 11) and print(sys.executable)' 2>/dev/null; }
    if [[ (${1-} == --weights && -d ${2-}) || -e $(command -v python3).10 ]] && [ -n "$(old_python)" ] && [ "$(old_python)" = "$(cd "$HERE/configs"; old_python)" ]; then [[ ${1-} != --weights || ${2-} != [!/]* ]] || set -- "$1" "$(pwd -P)/$2" "${@:3}"; [[ ${ATLASFOLD_WEIGHTS_DIR-} != [!/]* ]] || ATLASFOLD_WEIGHTS_DIR=$(pwd -P)/$ATLASFOLD_WEIGHTS_DIR; cd "$HERE/configs"; fi
    python3 -m pip install --no-deps -e "$HERE/stock/src" >/dev/null || echo "[atlasfold-opt] WARNING: pip could not install AtlasFold (see above). run.sh still works, but your own scripts may not find AtlasFold."
    python3 -m pip install --no-deps --no-build-isolation -e "$HERE/opt" >/dev/null 2>&1 || python3 -m pip install --no-deps -e "$HERE/opt" >/dev/null || echo "[atlasfold-opt] WARNING: pip could not install the kit (see above). run.sh still works, but other commands and scripts may ignore ATLASFOLD_OPT."
    # check_pins.py fails only on a stock/src checksum mismatch.
    python3 "$HERE/stock/check_pins.py" "$@" ${ATLASFOLD_WEIGHTS_DIR:+--weights "$ATLASFOLD_WEIGHTS_DIR"} || exit 1
    if [ -n "${ATLASFOLD_WEIGHTS_DIR:-}$*" ]; then python3 -m atlasfold_opt install "$@" || true; fi ;;
  check|warm|pred) exec python3 -m atlasfold_opt "$verb" "$@" ;;
  *) print_help >&2; exit 2 ;;
esac

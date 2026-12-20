#!/bin/bash
print_help() {
  cat <<'EOF'
Usage: bash run.sh COMMAND [options]

Run BoltzGen with inference optimizations.

Commands:
  install [--weights DIR]                 Install the kit. With --weights, also download the weights
                                          to DIR, or verify them if they are already there.
  design SPEC.yaml... --output DIR        Run the BoltzGen design pipeline. Also accepts most options
                                          of 'boltzgen run', except --models_token.
  check                                   Check the installation and GPU without running the model.
  warm                                    Compile the GPU kernels ahead of time.

Options:
  --mode MODE    fast   Fastest (default). Results can differ from the original code.
                 exact  Same results as the original code on the same GPUs, at the same seed and batch size.
                 big    Uses less GPU memory, for large inputs.
                 off    Runs the original code.
  --config NAME  Load GPU settings from configs/NAME.env: h100, a100 or h200. Needs BOLTZGEN_CACHE.
  --seed N       Random seed for design. Give one to make the run repeatable.
  --cache DIR    Weights directory filled by 'install --weights'. Default: $BOLTZGEN_CACHE.
  --devices N    Number of GPUs to use. Default: all visible GPUs.
  -- ARGS        Pass the remaining arguments to BoltzGen. Use this for BoltzGen's own --config.

check and warm accept --mode and --config.

Run 'bash run.sh design --help' for the design options. See README.md for setup and examples.
Set MODEL_OPT_VERBOSE=1 to print detailed status lines.

Exit codes: 0 success, 1 run failed, 2 usage error,
            3 setup error, or an optimization failed and the results may be wrong.
EOF
}
case "${1:-} ${2:-}" in "-h "*|"--help "*|"install -h"|"install --help") print_help; exit 0 ;; esac
set -euo pipefail
# A first run needs room to build kernels. The spare folder must be private, and short enough for socket paths.
has_room() (set -C; f=$(mktemp -up "$1") && trap 'rm "$f"' EXIT && echo > "$f") 2>/dev/null
U=$EUID _TMP=${TMPDIR:-/tmp} _SPARE=${XDG_CACHE_HOME:-~/.cache}/model_opt_tmp
if [ ! -e "$_TMP/model_opt_jit-uid$U" ] && [ -w "$_TMP" ] && ! has_room "$_TMP" && [ -O ~ ] && [ ${#_SPARE} -le 75 ] &&
  mkdir -p -m 700 "$_SPARE" 2>/dev/null && [[ $(stat -c '%u %a' "$_SPARE") == "$U "*700 ]] && has_room "$_SPARE"; then
  echo "WARNING: $_TMP is full, so temporary files go to $_SPARE." >&2; export TMPDIR=$_SPARE
fi
[[ ! ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE-} =~ ^\ *0*[0-9][0-9]?([^0-9]|$) ]] || echo "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. On those GPUs, request a whole GPU." >&2
[ -z "${MODEL_OPT-}" ] || [ -d "$MODEL_OPT/opt/boltzgen_opt" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
HERE=$(f=${BASH_SOURCE[0]-}; d=$(cd "$(dirname "$f")" && pwd); [[ ! -L $f && ! -L $d && $d -ef $(dirname "$f") ]] && echo "$d" || dirname "$(readlink -f "$f")"); export MODEL_OPT=$HERE
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path on Python 3.11+.
[[ :${PYTHONPATH:-x}: != *::* ]] || PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')  # Python reads an empty entry as the working directory.
usage() { print_help >&2; exit 2; }
[[ ${MPLBACKEND:-} != module://* ]] || unset MPLBACKEND  # A backend inherited from a notebook may not be installed here.
CFG=""; CMD=""; MODE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    # Everything after `--` is passed to upstream unchanged.
    --)          [ -n "$CMD" ] || usage; ARGS+=("$@"); break ;;
    --config)    [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*)  CFG=${1#--config=}; shift ;;
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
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
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: install: unknown argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python not found on PATH. Activate the environment you want to install the kit into. See README.md." >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('boltzgen_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # Skip pip, since the container image may be read-only.
    echo "run.sh: boltzgen_opt and opt_core are already installed from this checkout ($HERE/opt, $HERE/../common/opt_core). Skipping the pip install."
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: install failed (see the pip output above). Expected the shared library at $HERE/../common/opt_core and the kit package at $HERE/opt" >&2; exit 1; }
  fi
  python -I "$HERE/stock/check_pins.py" || { echo "run.sh: installed, but the version check failed (see the stock/check_pins.py output above). The required version of the original code is not installed" >&2; exit 3; }
  if [ -n "$WEIGHTS" ]; then HF_HUB_DISABLE_TELEMETRY=1 python -m boltzgen_opt.weights "$WEIGHTS" || exit $?; fi
  echo "Installation finished." >&2
  exit 0
fi
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: config not found: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
_JIT_PRESET="${MODEL_OPT_JIT_ROOT:-}"  # Save the preset cache root, which the code below may replace.
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a noexec or world-writable, non-sticky temp directory.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[boltzgen-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[boltzgen-kit] jit cache: $J ($W)"; }
# Point compile cache variables that are unset, or inside a replaced read-only root, into MODEL_OPT_JIT_ROOT.
if [ -n "${MODEL_OPT_JIT_ROOT:-}" ] && [ -n "${MODEL_OPT_STACK_KEY:-}" ]; then for _v in TRITON_CACHE_DIR:triton TORCH_EXTENSIONS_DIR:torch_extensions TORCHINDUCTOR_CACHE_DIR:inductor NUMBA_CACHE_DIR:numba; do _n=${_v%%:*}; eval "_c=\${$_n:-}"; if [ -z "$_c" ] || { [ -n "$_JIT_PRESET" ] && [ "$MODEL_OPT_JIT_ROOT" != "$_JIT_PRESET" ] && [ "${_c#"$_JIT_PRESET"/}" != "$_c" ]; }; then export "$_n=$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/${_v#*:}"; fi; done; unset _v _n _c; fi; unset _JIT_PRESET
FROM="the environment"; [ -n "$CFG" ] && FROM="configs/$CFG.env"
ENVMODE=${BOLTZGEN_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE disagrees with BOLTZGEN_OPT=$ENVMODE from $FROM. Set only one of them." >&2; exit 2
fi
MODE=${MODE:-$ENVMODE}
env -u BOLTZGEN_OPT python -c "import boltzgen_opt" 2>/dev/null || { echo "[boltzgen-opt] NOT ACTIVE: boltzgen_opt cannot be imported by $(command -v python || echo 'python (not on PATH)'). Install it with: bash $HERE/run.sh install (same as pip install -e $HERE/../common/opt_core -e $HERE/opt)" >&2; exit 3; }
# Check the opt_core version pin in every mode, including `off`.
python -c "import boltzgen_opt as k; k.core_gate()" >/dev/null || exit 3
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec python -m boltzgen_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

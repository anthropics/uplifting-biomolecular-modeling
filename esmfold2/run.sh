#!/bin/bash
print_help() {
  cat <<'EOF'
Usage: bash run.sh COMMAND [options]

Run ESMFold2 with inference optimizations.

Commands:
  install [--weights DIR]  Install the kit. With --weights, also download the weights to DIR.
  pred --variant V --input FILE --out_dir DIR
                           Predict structures from a JSON input file.
  check --variant V        Check the installation, GPU and weights without running the model.
  warm --variant V         Compile the GPU kernels for this mode ahead of time.

Options:
  --variant V      Model: fast (ESMFold2-Fast), full_msa or full_nomsa (ESMFold2 with or
                   without MSAs).
  --mode MODE      fast   Fastest (default). Results can differ from the original code.
                   exact  Designed to match '--mode off --backend fused' if both use --det 1.
                   big    Uses less GPU memory, for large inputs.
                   off    Runs the original code. pred only.
  --config NAME    Load GPU settings from configs/NAME.env: a100, h100 or h200.
  --seeds LIST     Comma-separated random seeds, for example 0,1. pred only.
  --det 1          Deterministic run. Requires seeds (--seeds, or "seeds" in the input). pred only.
  --backend fused  With --mode off, use the original code's fused kernels.
  --n_gpu N        With --mode big, split each prediction across 2, 4 or 8 GPUs. Not for warm.

Before pred, check or warm: export HF_HOME=DIR HF_TOKEN_PATH=~/.cache/huggingface/token
After setup, run 'bash run.sh pred --help' for all options.
See README.md for setup, input format and examples.
Set MODEL_OPT_VERBOSE=1 to print detailed status lines.

Exit codes: 0 success, 1 run failed, 2 usage error,
            3 setup error or a required optimization did not run.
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
[ -z "${MODEL_OPT-}" ] || [ -d "$MODEL_OPT/opt/esmfold2_opt" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
HERE=$(f=${BASH_SOURCE[0]-}; d=$(cd "$(dirname "$f")" && pwd); [[ ! -L $f && ! -L $d && $d -ef $(dirname "$f") ]] && echo "$d" || dirname "$(readlink -f "$f")"); export MODEL_OPT=$HERE
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path on Python 3.11+.
if [[ :${PYTHONPATH:-x}: == *::* ]]; then  # Python reads an empty entry as the working directory.
  PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')
  for _name in esm transformers; do [ ! -f $_name/__init__.py ] || (set -f; IFS=:; for d in $PYTHONPATH; do [ ! "$d" -ef . ] || exit 0; done; echo "[esmfold2-opt] WARNING: this run uses the installed $_name, which may not be ./$_name. To use that copy, rerun with '.' in PYTHONPATH" >&2); done
fi
# Run a command with all ESMFOLD2_OPT* variables unset.
ef2_env_clean() { local u=() v; for v in $(compgen -e); do case "$v" in ESMFOLD2_OPT*) u+=(-u "$v") ;; esac; done; env ${u[@]+"${u[@]}"} "$@"; }
# Exit code 41 distinguishes a missing esmfold2_opt from other Python failures.
ef2_pkg_absent() { local rc=0; ef2_env_clean python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('esmfold2_opt') is not None else 41)" 2>/dev/null || rc=$?; [ "$rc" -eq 41 ]; }
usage() { print_help >&2; exit 2; }
CFG=""; CMD=""; MODE=""; VARIANT=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)    [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*)  CFG=${1#--config=}; shift ;;
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
    --variant)   [ $# -ge 2 ] || usage; VARIANT=$2; shift 2 ;;
    --variant=*) VARIANT=${1#--variant=}; shift ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
if [ "$CMD" = install ]; then  # Handle install before the checks that need the installed package.
  WEIGHTS=""
  [ -z "$CFG" ] && [ -z "$MODE" ] && [ -z "$VARIANT" ] || { echo "run.sh: install does not accept --config, --mode or --variant (usage: run.sh install [--weights DIR])" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: install: unknown argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python not found on PATH. Activate the environment you want to install the kit into. See README.md." >&2; exit 3; }
  # Python before 3.11 ignores PYTHONSAFEPATH, so run from configs/ unless that changes which python is used.
  old_python() { python -IS -c 'import sys; sys.version_info < (3, 11) and print(sys.executable)' 2>/dev/null; }
  if [[ -d $WEIGHTS || -e $(command -v python)3.10 ]] && [ -n "$(old_python)" ] && [ "$(old_python)" = "$(cd "$HERE/configs"; old_python)" ]; then [[ $WEIGHTS != [!/]* ]] || WEIGHTS=$(pwd -P)/$WEIGHTS; cd "$HERE/configs"; fi
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('esmfold2_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # The container image ships both packages preinstalled, and it may be read-only.
    echo "run.sh: esmfold2_opt and opt_core are already installed from this checkout ($HERE/opt, $HERE/../common/opt_core), skipping pip install"
  else
    ef2_env_clean python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: install failed (see the pip output above). Expected the shared library at $HERE/../common/opt_core and the kit package at $HERE/opt" >&2; exit 1; }
  fi
  python -I "$HERE/stock/check_pins.py" || { echo "run.sh: installed, but the version check failed (see the stock/check_pins.py output above). The required version of the original code is not installed." >&2; exit 3; }
  ef2_env_clean python -I "$HERE/opt/forward/fast_inference/driver/ef2_nvjit.py" cubins \
    || { echo "run.sh: installed, but the prebuilt CUDA kernels in opt/forward/fast_inference/driver/prebuilt/sm_90a do not match their manifest or sources (see above). Rebuild them with driver/prebuilt/build_prebuilt.py." >&2; exit 1; }
  # Download the pinned weight snapshots and verify their sha256.
  if [ -n "$WEIGHTS" ]; then ef2_env_clean HF_HUB_DISABLE_TELEMETRY=1 python -m esmfold2_opt.weights "$WEIGHTS" || exit $?; fi
  echo "Installation finished." >&2
  exit 0
fi
case "$CMD" in pred|check|warm) ;; *) usage ;; esac
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a temp directory that is noexec, or world-writable without the sticky bit.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[esmfold2-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[esmfold2-kit] jit cache: $J ($W)"; }
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: config not found: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
FROM="the environment"; [ -n "$CFG" ] && FROM="configs/$CFG.env"
ENVMODE=${ESMFOLD2_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE disagrees with ESMFOLD2_OPT=$ENVMODE from $FROM. Set only one of them." >&2; exit 2
fi
MODE_CLI=$MODE  # Mode from the command line, empty when taken from ESMFOLD2_OPT.
MODE=${MODE:-$ENVMODE}
ENVVARIANT=${ESMFOLD2_VARIANT:-}
if [ -n "$VARIANT" ] && [ -n "$ENVVARIANT" ] && [ "$VARIANT" != "$ENVVARIANT" ]; then
  echo "run.sh: --variant $VARIANT disagrees with ESMFOLD2_VARIANT=$ENVVARIANT from $FROM. Set only one of them." >&2; exit 2
fi
VARIANT=${VARIANT:-$ENVVARIANT}
case "$VARIANT" in ""|fast|full_msa|full_nomsa) ;; *) echo "run.sh: invalid variant '$VARIANT', expected fast, full_msa or full_nomsa" >&2; exit 2 ;; esac
# By default, do not download weights at run time.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-1}
case "$CMD" in pred|warm)  # Commands that load weights require an existing HF_HOME.
  [ -n "${HF_HOME:-}" ] || { echo "[esmfold2-opt] NOT ACTIVE: HF_HOME is not set. Export HF_HOME=<dir> HF_TOKEN_PATH=~/.cache/huggingface/token, where <dir> is the Hugging Face cache with the weights listed in stock/PINS.json. Nothing is fetched with HF_HUB_OFFLINE=1, and the default cache is not used." >&2; exit 3; }
  [ -d "$HF_HOME" ] || { echo "[esmfold2-opt] NOT ACTIVE: weights directory HF_HOME=$HF_HOME not found (see stock/PINS.json \"weights\")" >&2; exit 3; } ;;
esac
if [ -z "$MODE_CLI" ] && [ -n "$ENVMODE" ] && [ "$ENVMODE" != off ]; then case "$CMD" in pred|check)   # Check the .pth hook when the mode comes from ESMFOLD2_OPT (env route only).
  # Without the .pth hook, upstream's Python API silently runs unoptimized.
  # Unset ESMFOLD2_OPT* so the hook cannot make these imports fail.
  if ef2_env_clean python -c "import esmfold2_opt" 2>/dev/null; then
    ef2_env_clean python -c "import esmfold2_opt.pth_gate" 2>/dev/null || { echo "[esmfold2-opt] NOT ACTIVE: the installed esmfold2_opt ($(ef2_env_clean python -c 'import esmfold2_opt, os; print(os.path.dirname(esmfold2_opt.__file__))' 2>/dev/null)) is out of date (cannot import esmfold2_opt.pth_gate). Install this checkout with: pip install -e $HERE/opt" >&2; exit 3; }
    python -m esmfold2_opt.pth_gate || exit $?
  fi ;; esac
fi
# Check the installed packages and upstream pins.
python -m esmfold2_opt._core_gate "$HERE/opt" >/dev/null || { rc=$?; if ef2_pkg_absent; then echo "[esmfold2-opt] NOT ACTIVE: esmfold2_opt is not installed on $(command -v python || echo 'python (not on PATH)'): pip install -e $HERE/opt" >&2; exit 3; fi; exit "$rc"; }
python -m esmfold2_opt._producers || exit 3
python -I "$HERE/stock/check_pins.py" --quiet || { echo "run.sh: the original ESMFold2 packages are not installed at the required commits (see stock/PINS.json)" >&2; exit 3; }
if [ "$MODE" = off ]; then
  [ "$CMD" = pred ] || { echo "run.sh: --mode off supports only the pred command" >&2; exit 2; }
  [ -n "$VARIANT" ] || { echo "run.sh: --variant is required" >&2; exit 2; }
fi
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
VARARG=();  [ -n "$VARIANT" ] && VARARG=(--variant "$VARIANT")
exec python -m esmfold2_opt "$CMD" ${VARARG[@]+"${VARARG[@]}"} ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

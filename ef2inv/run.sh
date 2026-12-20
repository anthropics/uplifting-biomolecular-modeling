#!/bin/bash
# Run optimized ESMFold2 binder design. See README.md for the modes and file formats. Usage:
#   run.sh install [--weights DIR]                                     Install the kit and optionally download weights.
#   run.sh check [--mode M] [--config GPU] [--json]                    Verify the installation, weights and any GPU.
#   run.sh design --target-name NAME --seed S --out DIR [options]      Design a binder.
#   run.sh warm --target-name NAME --binder-len L --out DIR [options]  Compile and cache kernels ahead of time.
# Main options (`run.sh design --help` lists more):
#   --target-sequence SEQ         Target sequence, needed when --target-name is not a preset such as pd-l1.
#   --target-hotspot-ids Y39 M98  Target residues to bind (design only).
#   --binder-len L                Binder length in residues.
#   --mode off|exact|fast|big     Optimization mode (default: $EF2INV_OPT, then fast). It must agree with a set $EF2INV_OPT.
#   --config h100|a100|h200       GPU type.
# Environment:
#   HF_HOME                       Hugging Face cache directory with the model weights.
#   MODEL_OPT_VERBOSE=1           Show which optimizations are active.
# Exit codes: 0 success, 1 failed install or missing output, 2 usage error, 3 a check failed, 4 design failed.
set -euo pipefail
HERE="$(CDPATH= builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
COPY=$HERE
# Resolve a symlink to run.sh itself.
[ ! -L "${BASH_SOURCE[0]}" ] || { HERE=$(readlink -f "${BASH_SOURCE[0]}"); HERE=${HERE%/*}; }
# A copy of the kit that is made of links keeps its own configs, if the link's owner owns them and the folder isn't sticky.
[ "$COPY" != "$HERE" ] && [ ! -k "$COPY" ] && [ "$COPY/stock/PINS.json" -ef "$HERE/stock/PINS.json" ] && [ -d "$COPY/configs" ] &&
  [ "$(stat -c %u -- "$COPY/configs")" = "$(stat -c %u -- "${BASH_SOURCE[0]}")" ] || COPY=$HERE
export PYTHONSAFEPATH=1  # Don't add the working directory to sys.path.
# Ignore a MODEL_OPT that points to another kit, and the cache folders that its config set.
if [ -n "${MODEL_OPT:-}" ] && [ -f "${MODEL_OPT:-}/run.sh" ] && [ ! -d "${MODEL_OPT:-}/opt/ef2inv_opt" ]; then unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR'); fi
CMD="${1:-}"; [ -n "$CMD" ] || { sed -n '2,16p' "$0" >&2; exit 2; }; shift
CFG=""; MODE=""; ARGS=(); OWN_ROOT="${MODEL_OPT_JIT_ROOT:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --config) CFG="$2"; shift 2;;
    --mode) MODE="$2"; shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')  # Drop empty entries, which mean the working directory.
case "$CMD" in design|check|warm|install) ;; *) echo "run.sh: unknown command $CMD (design|check|warm|install)" >&2; exit 2;; esac
if [ "$CMD" = install ]; then
  WEIGHTS=""
  [ -z "$CFG" ] && [ -z "$MODE" ] || { echo "run.sh: install does not accept --config or --mode (usage: run.sh install [--weights DIR])" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights needs a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= needs a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: unknown argument '$1' for install (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: no python on PATH. Activate the Python environment first (see README.md)" >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('ef2inv_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # The container image preinstalls both packages and may be read-only.
    echo "run.sh: ef2inv_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core, so that step is skipped"
  elif python -m pip --version >/dev/null 2>&1; then
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: the install failed (see pip's output above). Check that $HERE/../common/opt_core and $HERE/opt exist" >&2; exit 1; }
  elif command -v uv >/dev/null; then
    # Environments built with uv may have no pip module.
    echo "run.sh: $(command -v python) has no pip module, so installing with uv instead"
    # Run from / so uv ignores local config.
    uv --directory / pip install --python "$(command -v python)" -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: the install failed (see uv's output above). Check that $HERE/../common/opt_core and $HERE/opt exist" >&2; exit 1; }
  else
    echo "run.sh: $(command -v python) has no pip module and uv is not on PATH. Install pip (python -m ensurepip) or uv, then try again" >&2; exit 3
  fi
  ISOLATE=$(python -c 'from ef2inv_opt.launch import isolation_flag; print(isolation_flag())' 2>/dev/null) || :
  [ "$ISOLATE" = -EP ] || ISOLATE=-I
  python "$ISOLATE" "$HERE/stock/check_pins.py" --checks software || { echo "run.sh: the kit is installed, but some required packages are missing or have the wrong version (see above). README.md explains how to install them" >&2; exit 3; }
  if [ -n "$WEIGHTS" ]; then python -m ef2inv_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
# A first run needs room to build kernels. The spare folder must be private, and short enough for socket paths.
has_room() (set -C; f=$(mktemp -up "$1") && trap 'rm "$f"' EXIT && echo > "$f") 2>/dev/null
U=$EUID _TMP=${TMPDIR:-/tmp} _SPARE=${XDG_CACHE_HOME:-~/.cache}/model_opt_tmp
if [ ! -e "$_TMP/model_opt_jit-uid$U" ] && [ -w "$_TMP" ] && ! has_room "$_TMP" && [ -O ~ ] && [ ${#_SPARE} -le 75 ] &&
  mkdir -p -m 700 "$_SPARE" 2>/dev/null && [[ $(stat -c '%u %a' "$_SPARE") == "$U "*700 ]] && has_room "$_SPARE"; then
  echo "WARNING: $_TMP is full, so temporary files go to $_SPARE." >&2; export TMPDIR=$_SPARE
fi
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Prefer the user's cache directory if the temp directory is noexec, or world-writable without the sticky bit.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[ef2inv-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[ef2inv-kit] jit cache: $J ($W)"; }
export MODEL_OPT="${MODEL_OPT:-$HERE}"
if [ -n "$CFG" ]; then
  [ -f "$COPY/configs/$CFG.env" ] || COPY=$HERE
  [ "${CFG##*/}" = "$CFG" ] && [ -f "$COPY/configs/$CFG.env" ] || { echo "run.sh: no configs/$CFG.env" >&2; exit 2; }
  set -a; . "$COPY/configs/$CFG.env"; set +a
fi
if [ -n "$OWN_ROOT" ] && [ -z "${TRITON_CACHE_DIR:-}${TORCHINDUCTOR_CACHE_DIR:-}" ] && [ "${EF2INV_JIT_CACHE:-shared}" = shared ]; then
  KEY=${EF2INV_JIT_KEY:-$(for flag in -I -P; do PYTHONPATH= python $flag -c 'from ef2inv_opt.modes import jit_cache_key; print(jit_cache_key())' 2>/dev/null && break; done)} || KEY=""; D="${MODEL_OPT_JIT_ROOT%/}/$KEY"
  if [ -n "$KEY" ] && mkdir -p "$D"/{triton,inductor} 2>/dev/null && [ -w "$D/triton" ] && [ -w "$D/inductor" ]; then export TRITON_CACHE_DIR="$D/triton" TORCHINDUCTOR_CACHE_DIR="$D/inductor"; fi
elif [ -z "$OWN_ROOT${TORCHINDUCTOR_CACHE_DIR:-}" ]; then  # Use a per-user cache folder, or else a new one.
  T=$T-inductor
  if seedroot || T=$(mktemp -d 2>/dev/null); then export TORCHINDUCTOR_CACHE_DIR=$T; fi
fi
if [ -n "$MODE" ] && [ -n "${EF2INV_OPT:-}" ] && [ "$MODE" != "$EF2INV_OPT" ]; then
  echo "run.sh: --mode $MODE disagrees with EF2INV_OPT=$EF2INV_OPT" >&2; exit 2
fi
# Check the install. `design` and `warm` check the GPU later, in opt/ef2inv_opt/hardware.py.
python -c "import opt_core" 2>/dev/null || { echo "run.sh: opt_core is not installed on $(command -v python || echo 'python (not on PATH)'). Run: bash $HERE/run.sh install (or pip install -e $HERE/../common/opt_core -e $HERE/opt)" >&2; exit 3; }
python -c "import ef2inv_opt" 2>/dev/null || { echo "run.sh: ef2inv_opt is not installed on $(command -v python || echo 'python (not on PATH)'). Run: bash $HERE/run.sh install (or pip install -e $HERE/../common/opt_core -e $HERE/opt)" >&2; exit 3; }
[[ ! ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE-} =~ ^[0-9][0-9]?([.][0-9]*)?$ ]] || echo "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. On those GPUs, request a whole GPU." >&2
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec python -m ef2inv_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

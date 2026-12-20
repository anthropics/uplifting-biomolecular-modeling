#!/usr/bin/env bash
# Faster scoring and generation for Evo 2. Usage:
#   run.sh install [--weights DIR [--model_name evo2_7b|evo2_40b|evo2_1b_base]]
#       Install evo2_opt into the current Python environment and check library versions.
#       --weights also downloads and verifies a checkpoint. Set EVO2_OPT_WEIGHTS=DIR to use it.
#   run.sh check
#       Check whether the optimizations can run here, without loading a model.
#   run.sh score [--mode exact|fast|off] --model_name NAME --input FASTA --out_dir DIR
#                [--batch_size N] [--local_path CHECKPOINT]   (use only Evo 2's own weights, or scores can be wrong)
#       Score the sequences in a FASTA file. The mode defaults to EVO2_OPT, or else exact; off runs the original Evo 2.
# In your own code, set EVO2_OPT=exact before Python starts. Set MODEL_OPT_VERBOSE=1 for more detail.
# Exit codes: 0 success, 1 failure, 2 invalid usage, 3 the kit is not installed, or check or install found a problem.
set -u
HERE=$(CDPATH='' builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd); export EVO2_OPT_HOME=$HERE
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path on Python 3.11+.
# An empty entry in PYTHONPATH also means the working directory.
[ -z "${PYTHONPATH-}" ] || PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')
# Drop the working directory from sys.path on older Pythons.
NO_CWD='import sys; sys.path[:] = filter(None, sys.path)'
RUN_MODULE=(python -c "$NO_CWD; import runpy; runpy.run_module(sys.argv.pop(1), run_name='__main__', alter_sys=True)")
export HF_HUB_DISABLE_TELEMETRY=${HF_HUB_DISABLE_TELEMETRY-1}
# A first run needs room to build kernels. The spare folder must be private, and short enough for socket paths.
has_room() (set -C; f=$(mktemp -up "$1") && trap 'rm "$f"' EXIT && echo > "$f") 2>/dev/null
U=$EUID _TMP=${TMPDIR:-/tmp} _SPARE=${XDG_CACHE_HOME:-~/.cache}/model_opt_tmp
if [ ! -e "$_TMP/model_opt_jit-uid$U" ] && [ -w "$_TMP" ] && ! has_room "$_TMP" && [ -O ~ ] && [ ${#_SPARE} -le 75 ] &&
  mkdir -p -m 700 "$_SPARE" 2>/dev/null && [[ $(stat -c '%u %a' "$_SPARE") == "$EUID "*700 ]] && has_room "$_SPARE"; then
  echo "WARNING: $_TMP is full, so temporary files go to $_SPARE." >&2; export TMPDIR=$_SPARE
fi
KIT=evo2
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a noexec or world-writable, non-sticky temp directory.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[${KIT:-kit}-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[${KIT:-kit}-kit] jit cache: $J ($W)"; }
# Put the Triton cache under the JIT cache root if it is writable.
if [ -n "${MODEL_OPT_JIT_ROOT:-}" ] && [ -z "${TRITON_CACHE_DIR:-}" ]; then
  T="$MODEL_OPT_JIT_ROOT/${MODEL_OPT_STACK_KEY:-$(python -c "$NO_CWD"'; import importlib.util as u; print("img_full" if u.find_spec("transformer_engine") else "img_a100")' 2>/dev/null || echo img_full)}/triton"
  if { mkdir -p "$T" && [ -w "$T" ]; } 2>/dev/null; then export TRITON_CACHE_DIR="$T"; fi
fi
usage() { sed -n '2,12p' "$0" >&2; exit 2; }
[ $# -ge 1 ] || usage
CMD=$1; shift
case "$CMD" in
  install)
    WEIGHTS=""; MODEL="evo2_7b"
    while [ $# -gt 0 ]; do
      case "$1" in
        --weights) [ $# -ge 2 ] || usage; WEIGHTS=$2; shift 2 ;; --weights=*) WEIGHTS=${1#*=}; shift ;;
        --model_name) [ $# -ge 2 ] || usage; MODEL=$2; shift 2 ;; --model_name=*) MODEL=${1#*=}; shift ;;
        *) echo "run.sh: Unknown argument for install: $1" >&2; usage ;;
      esac
    done
    [ "$(python -I -c 'import sys; print(sys.modules["evo2_opt"].__path__[0])' 2>/dev/null)" -ef "$HERE/opt/evo2_opt" ] ||
      "${RUN_MODULE[@]}" pip install -e "$HERE/opt" || { echo "run.sh: pip install -e $HERE/opt failed. See the output above." >&2; exit 1; }
    python "$HERE/stock/check_pins.py" || exit $?
    if [ -n "$WEIGHTS" ]; then "${RUN_MODULE[@]}" evo2_opt.weights "$WEIGHTS" --model_name "$MODEL" || exit $?; fi
    ;;
  check)
    [ $# -eq 0 ] || usage
    python -c "$NO_CWD; import evo2_opt" 2>/dev/null || { echo "run.sh: evo2_opt is not installed for $(command -v python). Run: bash run.sh install" >&2; exit 3; }
    exec "${RUN_MODULE[@]}" evo2_opt check
    ;;
  score)
    MODE=${EVO2_OPT:-exact}; ARGS=()
    while [ $# -gt 0 ]; do
      case "$1" in
        --mode) [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;; --mode=*) MODE=${1#*=}; shift ;;
        *) ARGS+=("$1"); shift ;;
      esac
    done
    case "$MODE" in
      exact) export EVO2_OPT=exact ;;
      fast) export EVO2_OPT=fast ;;  # For scoring, `fast` matches `exact`.
      off) unset EVO2_OPT ;;
      *) echo "run.sh: Invalid mode '$MODE' (from --mode or EVO2_OPT). Should be one of: exact, fast, off." >&2; exit 2 ;;
    esac
    exec python "$HERE/route/evo2_route.py" --mode "$MODE" ${ARGS[@]+"${ARGS[@]}"}
    ;;
  *) usage ;;
esac

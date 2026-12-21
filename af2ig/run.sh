#!/bin/bash
# A faster AF2 initial guess. Usage:
#   run.sh install [--weights DIR]      install the packages, unpack and patch ./dl_binder_design, and download the weights to DIR
#   run.sh pred  [--config GPU] [--mode MODE] --pdbdir DIR --out DIR [--det 1] [--seed N] [--precompile N] [--allow-partial] [-- predict_pdb.py options]
#   run.sh check [--config GPU] [--mode MODE] [--json]      check the setup without running a prediction
#   run.sh warm  [--config GPU] [--mode MODE] [--det 1] [--out DIR] [--lengths 400,800,...]      compile for these lengths (without --lengths, run one example in mode off)
# GPU is h100, h200 or a100. MODE is off, exact, fast or big (default: AF2IG_OPT if set, otherwise fast).
# For pred, check and warm, set AF2IG_DIR to dl_binder_design/af2_initial_guess and AF2_PARAMS to the directory that contains params/.
# Exit codes: 0 success; 1 failure or missing outputs; 2 usage error; 3 setup problem, or a check failed.
set -euo pipefail
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH=$(sed -E 's/:+/:/g; s/^:|:$//g' <<< "$PYTHONPATH")
export PYTHONSAFEPATH=1  # Keep the current directory off sys.path for python -m and -c.
! command -v python >/dev/null || python -IS -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "run.sh: Python 3.11 or newer is required." >&2; exit 3; }  # Older Python versions ignore PYTHONSAFEPATH.
HERE=$(CDPATH= builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd); export MODEL_OPT=$HERE
usage() { sed -n '2,9p' "$0" >&2; exit 2; }
CFG=""; CMD=""; MODE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)    [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*)  CFG=${1#--config=}; shift ;;
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in pred|check|warm|install) ;; *) usage ;; esac
if [ "$CMD" = install ]; then
  WEIGHTS=""
  [ -z "$CFG" ] && [ -z "$MODE" ] || { echo "run.sh: install takes no --config / --mode (usage: run.sh install [--weights DIR])" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: install takes no argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python not found. Activate the environment that you want to install into." >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('af2ig_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # Skip pip if already installed, since the container image may be read-only.
    echo "run.sh: af2ig_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core. Skipping pip install."
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: pip install failed for $HERE/../common/opt_core and $HERE/opt. See the error above." >&2; exit 1; }
  fi
  CHECKOUT=$HERE/dl_binder_design
  if [ -f "$CHECKOUT/af2_initial_guess/predict_pdb.py" ]; then
    echo "run.sh: $CHECKOUT already exists. Checking its files."
  else
    [ ! -e "$CHECKOUT" ] || { echo "run.sh: $CHECKOUT exists but has no af2_initial_guess/predict_pdb.py. Move it aside and install again." >&2; exit 1; }
    ARCHIVE=("$HERE"/stock/dl_binder_design-*.tar.gz)
    [ ${#ARCHIVE[@]} -eq 1 ] && [ -f "${ARCHIVE[0]}" ] || { echo "run.sh: expected exactly one stock/dl_binder_design-*.tar.gz, found: ${ARCHIVE[*]}" >&2; exit 1; }
    command -v tar >/dev/null && command -v patch >/dev/null || { echo "run.sh: tar and GNU patch are needed to unpack and patch ${ARCHIVE[0]##*/}. Install them and try again." >&2; exit 3; }
    tar -xzf "${ARCHIVE[0]}" -C "$HERE" || { echo "run.sh: could not unpack ${ARCHIVE[0]} into $HERE. See the error above." >&2; exit 1; }
    for p in "$HERE"/opt/forward/af2ig_kit/patches/[0-9][0-9]_*.diff; do
      patch -d "$CHECKOUT" -p1 -s < "$p" || { echo "run.sh: $p did not apply to $CHECKOUT. Move that folder aside and install again." >&2; exit 1; }
    done
    echo "run.sh: unpacked and patched ${ARCHIVE[0]##*/} in $CHECKOUT"
  fi
  python -I "$HERE/stock/check_pins.py" --checkout "$CHECKOUT" || { echo "run.sh: $CHECKOUT has missing, extra or modified files (listed above). Move it aside and install again." >&2; exit 1; }
  python -I "$HERE/stock/check_pins.py" --gpu || { echo "run.sh: some packages are missing or at the wrong version. Install the versions listed above, then rerun run.sh install." >&2; exit 3; }
  # Fetch the AlphaFold 2 parameters and verify their sha256.
  if [ -n "$WEIGHTS" ]; then python -m af2ig_opt.weights "$WEIGHTS" || exit $?; fi
  [ -z "${WEIGHTS:-}" ] || printf -v WEIGHTS %q "$WEIGHTS"
  echo "run.sh: installation complete. Before you use pred, check or warm, run:"
  echo "  export AF2_PARAMS=${WEIGHTS:-<directory that contains params/>}"
  echo "  export AF2IG_DIR=$(printf %q "$CHECKOUT")/af2_initial_guess   # already set in the container image"
  exit 0
fi
# Record whether the caller set a JIT cache root, which overrides JAX_COMPILATION_CACHE_DIR below.
JIT_ROOT_PRESET="${MODEL_OPT_JIT_ROOT:-}${AF2IG_OPT_JIT_ROOT:-}"
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: no such config: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
[ -n "${MODEL_OPT_JIT_ROOT:-}" ] || [ -z "${AF2IG_OPT_JIT_ROOT:-}" ] || export MODEL_OPT_JIT_ROOT="$AF2IG_OPT_JIT_ROOT"
JIT_ROOT_BEFORE="${MODEL_OPT_JIT_ROOT:-}"
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a noexec or world-writable, non-sticky temp directory.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[af2ig-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[af2ig-kit] jit cache: $J ($W)"; }
# Sync AF2IG_OPT_JIT_ROOT to MODEL_OPT_JIT_ROOT unless the caller gave them different values.
[ -z "${MODEL_OPT_JIT_ROOT:-}" ] || { [ -n "${AF2IG_OPT_JIT_ROOT:-}" ] && [ "$AF2IG_OPT_JIT_ROOT" != "$JIT_ROOT_BEFORE" ]; } || export AF2IG_OPT_JIT_ROOT="$MODEL_OPT_JIT_ROOT"
[ -z "${JAX_COMPILATION_CACHE_DIR:-}" ] || { [ -z "$JIT_ROOT_PRESET" ] && [ -z "$W" ]; } || { echo "[af2ig-kit] jit cache: ignoring JAX_COMPILATION_CACHE_DIR=$JAX_COMPILATION_CACHE_DIR because MODEL_OPT_JIT_ROOT=$MODEL_OPT_JIT_ROOT takes precedence"; unset JAX_COMPILATION_CACHE_DIR; }
# Check that af2ig_opt and a recent enough opt_core are installed.
python -c "import importlib.util, sys; sys.exit(4) if importlib.util.find_spec('af2ig_opt') is None else None; import af2ig_opt, af2ig_opt._core_gate as g; g.gate(list(af2ig_opt.__path__)[0], tag=af2ig_opt.TAG)" || { rc=$?; [ $rc != 4 ] || { echo "[af2ig-opt] NOT ACTIVE: package_missing:af2ig_opt on $(command -v python || echo 'python (not on PATH)'). Install it with: pip install -e $HERE/../common/opt_core -e $HERE/opt" >&2; rc=3; }; exit $rc; }
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec python -m af2ig_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

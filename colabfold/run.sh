#!/bin/bash
# Run ColabFold with speed and memory optimizations.
# Usage:
#   run.sh pred [--config NAME] [--mode MODE] [--n_gpu N] <input> <results> [colabfold_batch options]
#       Predict structures. <input> is an A3M, FASTA or CSV file, or a directory. Other options are passed to colabfold_batch.
#       Online MSA and template searches are opt-in, and send your sequences to a server. See README.md.
#   run.sh check [--config NAME] [--mode MODE] [--n_gpu N] [--json]
#       Check that the mode can run on this machine, without predicting anything.
#   run.sh warm [--config NAME] [--mode MODE] [--out DIR]
#       Run a test prediction on an example complex.
#   run.sh install [--weights DIR]
#       Install into the active Python environment and check package versions.
#       --weights downloads the AlphaFold2-Multimer v3 parameters to DIR and verifies them. Afterward, set COLABFOLD_OPT_DATA_DIR=DIR.
#
# Options:
#   --config NAME  Load GPU and cache settings from configs/NAME.env (h100, h200 or a100). Requires COLABFOLD_OPT_DATA_DIR.
#   --mode MODE    off (the original ColabFold), exact, fast or big. Default: COLABFOLD_OPT, or fast if that is unset. If both are set, they must match.
#   --n_gpu N      Number of GPUs: 1 (default), 2, 4 or 8. More than 1 requires --mode big.
#   --det 0        Has no effect. --det 1 is not supported.
#
# Exit codes: 0 success, 1 failure or missing results, 2 usage error, 3 a setup check failed or the mode could not run.
set -u
export PYTHONSAFEPATH=1   # Keep the current directory off sys.path.
HERE=$(CDPATH= builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)
[[ ! ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE-} =~ ^\ *0*[0-9][0-9]?([^0-9]|$) ]] || echo "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. On those GPUs, request a whole GPU." >&2
usage() { sed -n '2,21p' "$0" >&2; exit 2; }
CMD=""; CFG=""; MODE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config) [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*) CFG=${1#*=}; shift ;;
    --mode) [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*) MODE=${1#*=}; shift ;;
    -h|--help) (usage) || exit 0 ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in pred|check|warm|install) ;; *) usage ;; esac
if [ "$(python -IS -c 'import sys; print(sys.version_info < (3, 11))' 2>/dev/null)" = True ]; then   # Older versions ignore PYTHONSAFEPATH.
  echo "run.sh: Python 3.11 or newer is required." >&2; exit 3
fi
[[ -z ${PYTHONPATH:-} || :$PYTHONPATH: != *::* || ! ( -f alphafold/__init__.py || -f colabfold/batch.py ) ]] || echo "run.sh: WARNING: the copy of AlphaFold or ColabFold in this folder is not used. To use it, put the folder's path in PYTHONPATH" >&2
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH=$(sed -E 's/:+/:/g; s/^:|:$//g' <<< "$PYTHONPATH")   # Drop empty entries, which mean the current directory.
if [ "$CMD" = install ]; then
  WEIGHTS=""
  [ -z "$CFG" ] && [ -z "$MODE" ] || { echo "run.sh: install does not accept --config or --mode (usage: run.sh install [--weights DIR])" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: --weights requires a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: --weights requires a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: unknown argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python was not found on PATH. Activate the environment that you want to install into." >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('colabfold_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # The container image preinstalls both packages, possibly read-only.
    echo "run.sh: colabfold_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core, so pip install is skipped."
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: the install failed. See pip's output above, and check that $HERE/../common/opt_core and $HERE/opt exist." >&2; exit 1; }
  fi
  python -I "$HERE/stock/check_pins.py" --checks packages,files || { echo "run.sh: colabfold_opt is installed, but ColabFold or its dependencies do not match the required versions. See the details above." >&2; exit 3; }
  # Download the AlphaFold2-Multimer v3 parameters and verify their sha256.
  if [ -n "$WEIGHTS" ]; then python -m colabfold_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
[[ ${MPLBACKEND:-} != *inline ]] || unset MPLBACKEND  # A notebook's inline backend isn't installed in this environment.
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: no such config: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  OWN_JIT_ROOT=${COLABFOLD_OPT_JIT_ROOT:-}
  source "$HERE/configs/$CFG.env" || exit $?
  [ -z "${MODEL_OPT_JIT_ROOT:-}" ] || [ -n "$OWN_JIT_ROOT" ] || { CONFIG_JIT_ROOT=${COLABFOLD_OPT_JIT_ROOT:-}; unset COLABFOLD_OPT_JIT_ROOT; }   # MODEL_OPT_JIT_ROOT overrides the config's default.
fi
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a noexec or world-writable, non-sticky temp directory.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[colabfold-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[colabfold-kit] jit cache: $J ($W)"; }
[ -z "${MODEL_OPT_JIT_ROOT:-}" ] || export COLABFOLD_OPT_JIT_ROOT="${COLABFOLD_OPT_JIT_ROOT:-$MODEL_OPT_JIT_ROOT}"
# The JIT cache needs a writable root.
[ -z "${CONFIG_JIT_ROOT:-}" ] || [ -w "$COLABFOLD_OPT_JIT_ROOT" ] || COLABFOLD_OPT_JIT_ROOT=$CONFIG_JIT_ROOT
# With a prebuilt cache, point JAX at the JIT cache root instead of the image default.
if [ "${JAX_COMPILATION_CACHE_DIR:-}" = /root/.cache/jax ] && [ -n "${MODEL_OPT_STACK_KEY:-}" ] && [ -n "${MODEL_OPT_JIT_ROOT:-}" ]; then
  case "$W" in in-image|"seeded from image"|"seeded from read-only root"|user) export JAX_COMPILATION_CACHE_DIR="$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/default/jax";; esac
fi
# The image is read-only under Apptainer.
if [ "${JAX_COMPILATION_CACHE_DIR:-}" = /root/.cache/jax ] && ! mkdir -p /root/.cache/jax 2>/dev/null; then unset JAX_COMPILATION_CACHE_DIR; fi
ENVMODE=${COLABFOLD_OPT:-}; FROM="the environment"
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE disagrees with COLABFOLD_OPT=$ENVMODE from $FROM. Remove one of them." >&2; exit 2
fi
CLIMODE=$MODE; MODE=${MODE:-$ENVMODE}
PROBE_ERR=$(python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('colabfold_opt') else 4)" 2>&1 >/dev/null); PROBE_RC=$?; case $PROBE_RC in 0) ;; 4|126|127) echo "run.sh: colabfold_opt is not installed for $(command -v python || echo 'python (not on PATH)'). Run: pip install -e $HERE/../common/opt_core -e $HERE/opt" >&2; exit 3 ;; *) [ -n "$PROBE_ERR" ] && printf '%s\n' "$PROBE_ERR" >&2; exit "$PROBE_RC" ;; esac
python -c "import sys, colabfold_opt._autoload as a
a.gate_core()
try:
    from colabfold_opt import stack
except ImportError as e:
    sys.exit(a.core_missing(e))" || exit $?
# With COLABFOLD_OPT set to a mode other than `off` and no --mode, check that the .pth autoload hook works.
if [ -z "$CLIMODE" ] && [ -n "$ENVMODE" ] && [ "$ENVMODE" != off ]; then
  python -c "import sys; from colabfold_opt import report, stack; r, d = stack.autoload_pth_check(); r and (sys.stderr.write(report.NOT_ACTIVE_FMT.format(prefix=report.PREFIX, reason=r[0]) + chr(10)), sys.exit(report.EXIT_NOT_ACTIVE))" || exit $?
fi
if [ -z "$MODE" ]; then
  MODE=$(python -c "from colabfold_opt import modes; print(modes.DEFAULT_MODE)") || { echo "run.sh: could not read the default mode from colabfold_opt. See the error above." >&2; exit 3; }
  echo "run.sh: using the default mode, $MODE. Use --mode to choose another." >&2
fi
case "$MODE" in
  off|exact|fast|big) ;;
  *) echo "run.sh: unknown mode '$MODE' (choose from off, exact, fast, big)" >&2; exit 2 ;;
esac
CHECKS=packages,files,env; [ "$CMD" = pred ] || CHECKS+=,weights  # pred checks the weights itself when it needs them.
python -I "$HERE/stock/check_pins.py" --quiet --checks $CHECKS || { echo "run.sh: required packages or files are missing or do not match the expected versions. See the details above." >&2; exit 3; }
exec python -m colabfold_opt "$CMD" --mode "$MODE" ${ARGS[@]+"${ARGS[@]}"}

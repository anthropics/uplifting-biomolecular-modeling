#!/bin/bash
# Optimized AlphaFold 3 (JAX) with OpenFold3 weights.
#   run.sh pred    [--config h100] --variant p2 [--mode M] --output_dir OUT (--json_path FILE | --input_dir IN) [run_alphafold.py's flags]
#   run.sh check   [--config h100] --variant p2 [--mode M] [--json]             checks whether the mode can run here, without running the model
#   run.sh warm    [--config h100] --variant p2 [--mode M] [--input_dir IN]     compiles for these inputs ahead of time
#   run.sh install [--config h100] [--variant p2] [--weights DIR] [--checkpoint_dir D]
# install adds af3_jax_opt and opt_core to the Python on PATH. With --weights DIR (default: AF3_JAX_PARAMS_ROOT),
# install downloads the checkpoint into DIR/checkpoints (or D) and converts it into DIR/p2. Set AF3_JAX_PARAMS_ROOT=DIR for the other commands.
# M is off, exact, fast (the default) or big. --config reads configs/<name>.env.
# AF3_JAX_OPT and AF3_JAX_VARIANT can be used instead of --mode and --variant. If you set both, they must match.
# Exit codes: 0 done; 1 failed; 2 wrong usage; 3 something needed is missing, or the wrong kernels or GPUs were used;
# 5 a check of the GPU kernels failed.
set -euo pipefail
# A first run needs room to build kernels. The spare folder must be private, and short enough for socket paths.
has_room() (set -C; f=$(mktemp -up "$1") && trap 'rm "$f"' EXIT && echo > "$f") 2>/dev/null
U=$EUID _TMP=${TMPDIR:-/tmp} _SPARE=${XDG_CACHE_HOME:-~/.cache}/model_opt_tmp
if [ ! -e "$_TMP/model_opt_jit-uid$U" ] && [ -w "$_TMP" ] && ! has_room "$_TMP" && [ -O ~ ] && [ ${#_SPARE} -le 75 ] &&
  mkdir -p -m 700 "$_SPARE" 2>/dev/null && [[ $(stat -c '%u %a' "$_SPARE") == "$U "*700 ]] && has_room "$_SPARE"; then
  echo "WARNING: $_TMP is full, so temporary files go to $_SPARE." >&2; export TMPDIR=$_SPARE
fi
HERE=$(CDPATH= builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd); export MODEL_OPT=$HERE
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path.
# Python before 3.11 ignores PYTHONSAFEPATH.
[[ $(readlink -f "$(command -v python)") != *python@(2.7|3.?|3.10) ]] || { echo "run.sh: this kit needs Python 3.11 or later. Activate such an environment, then run 'bash run.sh install'." >&2; exit 3; }
# Empty PYTHONPATH entries mean the working directory.
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH=$(sed -E 's/:+/:/g; s/^:|:$//g' <<< "$PYTHONPATH")
[[ ! ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE-} =~ ^\ *0*[0-9][0-9]?([^0-9]|$) ]] || echo "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. On those GPUs, request a whole GPU." >&2
usage() { sed -n '2,12p' "$0" >&2; exit 2; }
CFG=""; CMD=""; MODE=""; VARIANT=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)    [[ ${2--} != -* ]] || usage; CFG=$2; shift 2 ;;
    --config=*)  CFG=${1#--config=}; shift ;;
    --mode)      [[ ${2--} != -* ]] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
    --variant)   [[ ${2--} != -* ]] || usage; VARIANT=$2; shift 2 ;;
    --variant=*) VARIANT=${1#--variant=}; shift ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in pred|check|warm|install) ;; *) usage ;; esac
if [ -n "$CFG" ]; then
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: no such config: $CFG (see $HERE/configs/)" >&2; exit 2; }
  # The config needs af3_jax_opt, so `install` sources it after pip.
  [ "$CMD" = install ] || { source "$HERE/configs/$CFG.env" || exit $?; }
fi
[ -n "${MODEL_OPT_JIT_ROOT:-}" ] || [ -z "${AF3_JAX_CACHE_ROOT:-}" ] || export MODEL_OPT_JIT_ROOT="$AF3_JAX_CACHE_ROOT"
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Prefer the user's cache directory if the temp directory is noexec, or world-writable without the sticky bit.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[af3_jax-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[af3_jax-kit] jit cache: $J ($W)"; }
[ -z "${MODEL_OPT_JIT_ROOT:-}" ] || export AF3_JAX_CACHE_ROOT="${AF3_JAX_CACHE_ROOT:-$MODEL_OPT_JIT_ROOT}"
FROM="the environment"; [ -n "$CFG" ] && FROM="configs/$CFG.env"
ENVMODE=${AF3_JAX_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE conflicts with AF3_JAX_OPT=$ENVMODE from $FROM. Remove one of them." >&2; exit 2
fi
MODE_GIVEN=$MODE
MODE=${MODE:-$ENVMODE}
ENVVARIANT=${AF3_JAX_VARIANT:-}
if [ -n "$VARIANT" ] && [ -n "$ENVVARIANT" ] && [ "$VARIANT" != "$ENVVARIANT" ]; then
  echo "run.sh: --variant $VARIANT conflicts with AF3_JAX_VARIANT=$ENVVARIANT from $FROM. Remove one of them." >&2; exit 2
fi
VARIANT=${VARIANT:-$ENVVARIANT}
if [ "$CMD" = install ]; then
  [ -z "$MODE" ] || { echo "run.sh: install takes no --mode (usage: run.sh install [--config h100] [--variant p2] [--weights DIR] [--checkpoint_dir D])" >&2; exit 2; }
  WEIGHTS=""; STEPARGS=()
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--config h100] [--variant p2] [--weights DIR] [--checkpoint_dir D])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory" >&2; exit 2; }; shift ;;
      *) STEPARGS+=("$1"); shift ;;  # Pass other flags, such as --checkpoint_dir, to the conversion step.
    esac
  done
  command -v python >/dev/null || { echo "run.sh: no python on PATH. Activate the environment that you want to install into." >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('af3_jax_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # Skip pip, which can't run in a read-only container image.
    echo "run.sh: af3_jax_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core. Skipping pip install."
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: pip failed to install $HERE/../common/opt_core and $HERE/opt. See the error above." >&2; exit 1; }
  fi
  # Source the config now that af3_jax_opt is installed.
  if [ -n "$CFG" ]; then source "$HERE/configs/$CFG.env" || exit $?; fi
  python -I "$HERE/stock/check_pins.py" || { echo "run.sh: the kit was installed, but the environment check failed (see above). Check that AF3_JAX_PY and AF3_JAX_REPO point to your installation of sokrypton/alphafold3 v3.1.4 (README.md, Setup)." >&2; exit 3; }
  [ -z "$WEIGHTS" ] || export AF3_JAX_PARAMS_ROOT=$WEIGHTS
  # Fetch and convert the checkpoint, verifying checksums against stock/PINS.json.
  if [ -n "${AF3_JAX_PARAMS_ROOT:-}" ]; then
    VARARGS=(); [ -n "$VARIANT" ] && VARARGS=(--variant "$VARIANT")
    python -m af3_jax_opt.convert install ${VARARGS[@]+"${VARARGS[@]}"} ${STEPARGS[@]+"${STEPARGS[@]}"} || exit $?
  elif [ ${#STEPARGS[@]} -gt 0 ] || [ -n "$VARIANT" ]; then
    echo "run.sh: install ${VARIANT:+--variant $VARIANT }${STEPARGS[*]-}: no weights directory was given. Pass --weights DIR or set AF3_JAX_PARAMS_ROOT." >&2; exit 2
  else
    echo "run.sh: installed without weights. To download them, run: bash run.sh install --weights DIR"
  fi
  exit 0
fi
_PROBE=$(python -c "import af3_jax_opt" 2>&1) || { _RC=$?  # Check that af3_jax_opt can be imported.
  case "$_PROBE" in *"No module named 'af3_jax_opt'"*) echo "run.sh: af3_jax_opt is not installed on $(command -v python || echo 'python (not on PATH)'). Install it with: pip install -e $HERE/../common/opt_core -e $HERE/opt" >&2; exit 3 ;; esac
  printf '%s\n' "$_PROBE" >&2; echo "run.sh: importing af3_jax_opt failed on $(command -v python || echo 'python (not on PATH)') (exit code $_RC). See the error above." >&2; exit "$_RC"; }
python -I "$HERE/stock/check_pins.py" --quiet >&2 || { echo "run.sh: the environment check failed (see above). Check that AF3_JAX_PY and AF3_JAX_REPO point to your installation of sokrypton/alphafold3 v3.1.4 (README.md, Setup), and that no files are missing." >&2; exit 3; }
if [ "$MODE" = off ]; then  # Mode `off` runs upstream's run_alphafold.py.
  case "$CMD" in pred|warm|check) ;; *) echo "run.sh: --mode off only works with pred, warm and check" >&2; exit 2 ;; esac
elif [ -z "$MODE_GIVEN" ] && [ -n "$ENVMODE" ]; then
  # Without the startup hook, running run_alphafold.py directly would silently ignore AF3_JAX_OPT.
  case "$CMD" in pred|check)
    HOOK=$(env -u AF3_JAX_OPT python -c '
import os, site, sys
if "af3_jax_opt._autoload" in sys.modules:
    print("live"); sys.exit(0)
pth = "af3_jax_opt_autoload.pth"
user = site.getusersitepackages(); sites = list(site.getsitepackages()) + [user]
here = [d for d in sites if os.path.isfile(os.path.join(d, pth))]
if here:
    import re
    got = open(os.path.join(here[0], pth)).read().strip(); kit = open(sys.argv[1]).read().strip()
    hook = lambda text: (re.search(r"import (\w+\._autoload)", text) or [None, text[:60]])[1]
    if got != kit:
        print(f"{pth} is out of date: {os.path.join(here[0], pth)} " + (f"imports {hook(got)!r} instead of {hook(kit)!r}" if hook(got) != hook(kit) else f"differs from {sys.argv[1]}")); sys.exit(0)
    if here[0] == user and not site.ENABLE_USER_SITE:
        print(f"{pth} is in {user}, but user packages are disabled (for example, by PYTHONNOUSERSITE)"); sys.exit(0)
    print(f"{pth} is in {here[0]}, but it failed to import af3_jax_opt"); sys.exit(0)
on_path = [d for d in os.environ.get("PYTHONPATH", "").split(os.pathsep) if d and os.path.isfile(os.path.join(d, pth))]
if on_path:
    print(f"{pth} is on PYTHONPATH at {on_path[0]}, but Python only loads it from site-packages"); sys.exit(0)
print(f"{pth} was not found in: {chr(32).join(sites)}" + ("" if site.ENABLE_USER_SITE else " (user packages are disabled)"))
' "$HERE/opt/af3_jax_opt_autoload.pth" 2>/dev/null)
    [ "$HOOK" = live ] || { echo "run.sh: AF3_JAX_OPT=$ENVMODE from $FROM could be ignored without an error, because $(command -v python) does not load the kit's start-up hook. $HOOK. Pass --mode $ENVMODE, or install the hook: python -m pip install -e $HERE/../common/opt_core -e $HERE/opt" >&2; exit 3; } ;;
  esac
fi
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
VARARG=();  [ -n "$VARIANT" ] && VARARG=(--variant "$VARIANT")
exec python -m af3_jax_opt "$CMD" ${VARARG[@]+"${VARARG[@]}"} ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

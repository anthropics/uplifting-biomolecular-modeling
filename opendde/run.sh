#!/bin/bash
print_help() {
  cat <<'EOF'
Usage: bash run.sh COMMAND [options]

Run OpenDDE with inference optimizations.

Commands:
  install [--weights DIR]  Install the kit. With --weights, also download the weights to DIR.
  pred -i PATH -o DIR      Predict structures. PATH is a query .json file or a directory.
  check                    Check the setup, weights and GPU without running the model.
  warm                     Compile some GPU kernels ahead of time.

Options:
  --mode MODE    fast   Fastest (default). Results can differ from the original code.
                 exact  Same results as --mode off, when both runs use --det 1.
                 big    Uses less GPU memory, for large inputs.
                 off    Runs the original code. pred only.
  --config NAME  Load GPU settings from configs/NAME.env, for example h100.

Options for pred:
  --root DIR     Directory with checkpoint/opendde.pt and common/. Default: OPENDDE_ROOT_DIR.
  --det 1        Use OpenDDE's deterministic mode. Can be slower.
  --n_gpu N      With --mode big, split each prediction over N GPUs on one machine.

pred also accepts OpenDDE's own options, such as --seeds, --sample and --use_msa.
OpenDDE options not listed by 'pred --help' must come after '--'.
Run 'bash run.sh pred --help' for all options. See README.md for setup and examples.
Set MODEL_OPT_VERBOSE=1 to print detailed status lines.

Exit codes: 0 success, 1 run failed, 2 usage error,
            3 setup error, results could be wrong or outputs contain NaN, 5 required kernels missing.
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
[ -z "${MODEL_OPT-}" ] || [ -d "$MODEL_OPT/opt/opendde_opt" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
HERE=$(f=${BASH_SOURCE[0]-}; d=$(cd "$(dirname "$f")" && pwd); [[ ! -L $f && ! -L $d && $d -ef $(dirname "$f") ]] && echo "$d" || dirname "$(readlink -f "$f")"); export MODEL_OPT=$HERE
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path on Python 3.11+.
[[ :${PYTHONPATH:-x}: != *::* ]] || PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')  # Python reads an empty entry as the working directory.
usage() { print_help >&2; exit 2; }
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
  # Python before 3.11 ignores PYTHONSAFEPATH, so run from configs/.
  # Skip the cd if it would select a different Python interpreter.
  old_python() { python -IS -c 'import sys; sys.version_info < (3, 11) and print(sys.executable)' 2>/dev/null; }
  if [[ -d $WEIGHTS || -e $(command -v python)3.10 ]] && [ -n "$(old_python)" ] && [ "$(old_python)" = "$(cd "$HERE/configs"; old_python)" ]; then [[ $WEIGHTS != [!/]* ]] || WEIGHTS=$(pwd -P)/$WEIGHTS; cd "$HERE/configs"; fi
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('opendde_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # The container image preinstalls both packages, possibly read-only.
    echo "run.sh: opendde_opt and opt_core are already installed from this checkout ($HERE/opt, $HERE/../common/opt_core). Skipping pip install."
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: install failed (see the pip output above). Expected the shared library at $HERE/../common/opt_core and the kit package at $HERE/opt" >&2; exit 1; }
  fi
  python -I "$HERE/stock/check_pins.py" || { echo "run.sh: the kit is installed, but the check for the required OpenDDE wheel failed in this environment (see the stock/check_pins.py message above)" >&2; exit 3; }
  if [ -n "$WEIGHTS" ]; then python -m opendde_opt.weights "$WEIGHTS" || exit $?; fi  # Download the weights into DIR.
  echo "Installation finished." >&2
  exit 0
fi
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: config not found: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
_J0="${MODEL_OPT_JIT_ROOT:-}"  # Save the original JIT cache root.
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a TMPDIR that is noexec, or world-writable without the sticky bit.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[opendde-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[opendde-kit] jit cache: $J ($W)"; }
# If the cache root changed, update the paths derived from it.
if [ -n "$_J0" ] && [ "${MODEL_OPT_JIT_ROOT:-}" != "$_J0" ]; then
  for _v in TRITON_CACHE_DIR TORCH_EXTENSIONS_DIR MODEL_OPT_WEIGHTS_DIGEST_DIR; do
    case "${!_v:-}" in "$_J0"/*) export "$_v=$MODEL_OPT_JIT_ROOT${!_v#"$_J0"}" ;; esac
  done
fi
FROM="the environment"; [ -n "$CFG" ] && FROM="configs/$CFG.env"
ENVMODE=${OPENDDE_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE disagrees with OPENDDE_OPT=$ENVMODE from $FROM. Set only one of them." >&2; exit 2
fi
CLI_MODE=$MODE
MODE=${MODE:-$ENVMODE}
case "$MODE" in ""|off|exact|fast|big) ;; *) echo "run.sh: '$MODE' is not a mode (off|exact|fast|big)" >&2; exit 2 ;; esac
if [ "$MODE" = off ]; then
  [ "$CMD" = pred ] || { echo "run.sh: --mode off supports only the pred command" >&2; exit 2; }
fi
_PROBE_ERR=$(python -m opendde_opt help 2>&1 >/dev/null) || {  # Stop early if opendde_opt fails to start.
  _rc=$?; [ -n "$_PROBE_ERR" ] && printf '%s\n' "$_PROBE_ERR" >&2
  if printf '%s' "$_PROBE_ERR" | grep -qE "No module named '?opendde_opt"; then
    echo "run.sh: opendde_opt is not installed on $(command -v python || echo 'python (not on PATH)') (pip install -e $HERE/../common/opt_core -e $HERE/opt)" >&2; exit 3
  fi
  echo "run.sh: opendde_opt failed to start on $(command -v python || echo python) (exit code $_rc). See the message above." >&2; exit "$_rc"
}
unset _PROBE_ERR
python -I "$HERE/stock/check_pins.py" --quiet || { _rc=$?; echo "run.sh: the installed OpenDDE does not match the required wheel in stock/PINS.json (exit code $_rc). See the stock/check_pins.py message above." >&2; exit "$_rc"; }
# When only OPENDDE_OPT sets the mode, check that the opendde_opt_autoload.pth hook runs and imports
# opendde_opt from this kit.
# Omit -I so that a user-site install counts.
if [ -z "$CLI_MODE" ] && [ -n "$ENVMODE" ] && [ "$ENVMODE" != off ]; then
  LIVE_FROM=$(env -u OPENDDE_OPT python -c 'import os, sys; m = sys.modules.get("opendde_opt._autoload"); print(os.path.realpath(os.path.dirname(os.path.dirname(m.__file__))) if m else "")' 2>/dev/null)
  if [ -n "$LIVE_FROM" ] && [ "$LIVE_FROM" != "$(python -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$HERE/opt")" ]; then
    echo "run.sh: OPENDDE_OPT=$ENVMODE would run an outdated copy: the autoload hook in $(command -v python) imports opendde_opt from $LIVE_FROM, not from this checkout ($HERE/opt). Install this checkout (pip install -e $HERE/../common/opt_core -e $HERE/opt) or use --mode $ENVMODE." >&2; exit 3
  fi
  [ -n "$LIVE_FROM" ] || {
    DIAG=$(env -u OPENDDE_OPT HERE="$HERE" python - <<'PY'
import os, site
sites = [d for d in list(site.getsitepackages()) + ([site.getusersitepackages()] if site.ENABLE_USER_SITE else []) if os.path.isdir(d)]
insite = [d for d in sites if os.path.isfile(os.path.join(d, "opendde_opt_autoload.pth"))]
onpath = [d for d in os.environ.get("PYTHONPATH", "").split(os.pathsep) if d and d not in sites and os.path.isfile(os.path.join(d, "opendde_opt_autoload.pth"))]
usersite = site.getusersitepackages()
if not insite and not site.ENABLE_USER_SITE and os.path.isfile(os.path.join(usersite, "opendde_opt_autoload.pth")):
    print(f"opendde_opt_autoload.pth present in the user site {usersite} but the user site is disabled for this interpreter (a venv without system site packages, PYTHONNOUSERSITE, or python -s/-I): not processed"); raise SystemExit(0)
if insite:
    print(f"opendde_opt_autoload.pth present in the site {insite[0]} but not processed at start (site.py skipped it: python -S, or the site dir is not on this interpreter's path)")
elif onpath:
    print(f"opendde_opt_autoload.pth present at {onpath[0]} but not processed (a PYTHONPATH entry is not a site dir)")
else:
    print(f"opendde_opt_autoload.pth absent from the searched sites {sites}")
PY
    )
    echo "run.sh: OPENDDE_OPT=$ENVMODE has no effect without the autoload hook, which is not loaded in $(command -v python) ($(python -c 'import sys; print(sys.prefix)')): $DIAG. Install the kit into this interpreter (pip install -e $HERE/../common/opt_core -e $HERE/opt) or use --mode $ENVMODE." >&2; exit 3; }
fi
# Warn if a copy of the model in the working directory differs from the one in use.
if [ -f opendde/__init__.py ] && _used=$(python -c 'import importlib.util as u; print(u.find_spec("opendde").origin)' 2>/dev/null) &&
  [ -n "$(for d in opendde runner; do [ ! -d $d ] || LC_ALL=C diff -rq -x __pycache__ $d "${_used%/*/*}/$d"; done 2>&1 | grep -v '^Only in')" ]; then
  echo "[opendde-opt] WARNING: this run uses the installed opendde, which may not be ./opendde. To use that copy, rerun with '.' in PYTHONPATH" >&2
fi
SEL=(); [ -n "$MODE" ] && SEL=(--mode "$MODE")
exec python -m opendde_opt "$CMD" ${SEL[@]+"${SEL[@]}"} ${ARGS[@]+"${ARGS[@]}"}

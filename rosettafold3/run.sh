#!/bin/bash
print_help() {
  cat <<'EOF'
Usage: bash run.sh COMMAND [options]

Run RoseTTAFold3 with inference optimizations.

Commands:
  install [--make-venv] [--weights DIR]  Install the kit into opt/venv (--make-venv creates it).
                                         With --weights, also download the weights to DIR.
  pred --input PATH --out_dir DIR        Predict structures. Accepts rf3 fold key=value settings.
  check                                  Check the installation and GPU without running the model.
  warm                                   Compile the GPU kernels ahead of time.

Options:
  --mode MODE    fast   Fastest (default). Results differ slightly from the original code.
                 exact  Runs the original's calculations faster.
                 big    Uses less GPU memory, for large inputs.
                 off    Runs the original code (pred and check only).
  --config NAME  Load GPU settings from configs/NAME.env: h100, h200 or a100.

install options:
  --stock-python P  The Python that has the original RoseTTAFold3.
  --opt-python P    The Python to install the kit into. Default: opt/venv/bin/python.
  --no-addon        Leave the rf3 files unpatched until a later install.

pred options:
  --input PATH      A JSON input file, a CIF or PDB file, or a directory of such files.
  --seeds S[,S...]  Run one prediction per seed, into OUT_DIR/seed-S/.
  --n_gpu P         Split one prediction across P GPUs of this machine (2, 4 or 8, big mode only).
  --ckpt FILE       Checkpoint file. Default: $ROSETTAFOLD3_OPT_CKPT.
  --log FILE        Log file. Default: OUT_DIR/pred.log.

The mode can also be set with ROSETTAFOLD3_OPT. pred needs ROSETTAFOLD3_OPT_CKPT or --ckpt.

Run 'bash run.sh pred --help' for all options. See README.md for setup and examples.
Set MODEL_OPT_VERBOSE=1 to print detailed status lines.

Exit codes: 0 success, 1 run failed, 2 usage error,
            3 setup error, other: from rf3 fold.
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
[ -z "${MODEL_OPT-}" ] || [ -d "$MODEL_OPT/opt/rosettafold3_opt" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
HERE=$(f=${BASH_SOURCE[0]-}; d=$(cd "$(dirname "$f")" && pwd); [[ ! -L $f && ! -L $d && $d -ef $(dirname "$f") ]] && echo "$d" || dirname "$(readlink -f "$f")"); export MODEL_OPT=$HERE
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path.
if [[ :${PYTHONPATH:-x}: == *::* ]]; then  # Python reads an empty entry as the working directory.
  PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')
  for _name in rf3 foundry; do [ ! -f $_name/__init__.py ] || (set -f; IFS=:; for d in $PYTHONPATH; do [ ! "$d" -ef . ] || exit 0; done; echo "[rosettafold3-opt] WARNING: this run uses the installed $_name, which may not be ./$_name" >&2); done
fi
usage() { print_help >&2; exit 2; }
CFG=""; CMD=""; MODE=""; CLIMODE=""; NOCOMPILE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)    [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*)  CFG=${1#--config=}; shift ;;
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; CLIMODE=1; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; CLIMODE=1; shift ;;
    --no-compile) NOCOMPILE=1; shift ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in pred|check|warm|install) ;; *) usage ;; esac
# `--no-compile` is a no-op, since this kit has no compile optimization.
[ -n "$NOCOMPILE" ] && export MODEL_OPT_LEVERS_OFF="${MODEL_OPT_LEVERS_OFF:+${MODEL_OPT_LEVERS_OFF},}compile"
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a noexec or world-writable, non-sticky temp directory.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[rosettafold3-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[rosettafold3-kit] jit cache: $J ($W)"; }
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: config not found: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?  # The config can fail if the package or opt_core cannot be imported.
fi
FROM="the environment"; [ -n "$CFG" ] && FROM="configs/$CFG.env"
ENVMODE=${ROSETTAFOLD3_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE disagrees with ROSETTAFOLD3_OPT=$ENVMODE from $FROM. Set only one of them." >&2; exit 2
fi
MODE=${MODE:-$ENVMODE}
if [ "$CMD" = install ]; then  # Install into the patched interpreter and leave the upstream one unmodified.
  CORE=$HERE/../common/opt_core
  WEIGHTS=""; MAKEVENV=""; STOCKPY=""; OPTPY=""; PASS=()
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights)        [ $# -ge 2 ] || usage; WEIGHTS=$2; shift 2 ;;
      --weights=*)      WEIGHTS=${1#--weights=}; shift ;;
      --make-venv)      MAKEVENV=1; PASS+=("$1"); shift ;;
      --stock-python)   [ $# -ge 2 ] || usage; STOCKPY=$2; shift 2 ;;
      --stock-python=*) STOCKPY=${1#--stock-python=}; shift ;;
      --opt-python)     [ $# -ge 2 ] || usage; OPTPY=$2; shift 2 ;;
      --opt-python=*)   OPTPY=${1#--opt-python=}; shift ;;
      *)                PASS+=("$1"); shift ;;
    esac
  done
  STOCK=${STOCKPY:-${ROSETTAFOLD3_OPT_STOCK_PYTHON:-}}
  if [ -z "$STOCK" ]; then if [ -x "$HERE/stock/venv/bin/python" ]; then STOCK=$HERE/stock/venv/bin/python; else STOCK=$(command -v python || true); fi; fi
  OPT=${OPTPY:-${ROSETTAFOLD3_OPT_PYTHON:-$HERE/opt/venv/bin/python}}
  [ -f "$CORE/pyproject.toml" ] || { echo "run.sh: shared library not found at $CORE. Unpack or clone the full release so that common/ is next to rosettafold3/. See README.md." >&2; exit 3; }
  [ -n "$STOCK" ] && [ -x "$STOCK" ] || { echo "run.sh: Python interpreter for the original code not found. Provide one that has the original rc-foundry and the required library versions installed, using --stock-python, ROSETTAFOLD3_OPT_STOCK_PYTHON, stock/venv/bin/python or python on PATH. See README.md." >&2; exit 3; }
  if [ ! -x "$OPT" ]; then
    [ -n "$MAKEVENV" ] || { echo "run.sh: optimized Python interpreter not found at $OPT. Run run.sh install --make-venv to create it from $STOCK, or create one with the required library versions and set ROSETTAFOLD3_OPT_PYTHON or --opt-python." >&2; exit 3; }
    PYTHONPATH=$HERE/opt${PYTHONPATH:+:$PYTHONPATH} "$STOCK" -m rosettafold3_opt install --stock-python "$STOCK" --opt-python "$OPT" ${PASS[@]+"${PASS[@]}"} || exit $?
  fi
  # A read-only venv, as in an Apptainer image, is already installed, so only fetch weights.
  if [ -n "$WEIGHTS" ] && [ ! -w "${OPT%/*}" ]; then "$OPT" -m rosettafold3_opt.weights "$WEIGHTS" || exit 1; exit 0; fi
  "$OPT" -m pip install -q --no-build-isolation --no-deps -e "$CORE" || { echo "run.sh: pip install -e $CORE into $OPT failed" >&2; exit 1; }
  "$OPT" -m pip install -q --no-build-isolation --no-deps -e "$HERE/opt" || { echo "run.sh: pip install -e $HERE/opt into $OPT failed" >&2; exit 1; }
  for _p in "$OPT" "$STOCK"; do
    "$_p" -I "$HERE/stock/check_pins.py" || { echo "run.sh: the required rc-foundry version is not installed for $_p (see stock/PINS.json)" >&2; exit 3; }
  done
  "$OPT" -m rosettafold3_opt install --stock-python "$STOCK" --opt-python "$OPT" ${PASS[@]+"${PASS[@]}"} || exit $?
  if [ -n "$WEIGHTS" ]; then "$OPT" -m rosettafold3_opt.weights "$WEIGHTS" || exit 1; fi
  _w="${WEIGHTS:-<dir>}/rf3_foundry_01_24_latest_remapped.ckpt"; [ -n "$WEIGHTS" ] && printf -v _w %q "$_w" || _w="$_w (run.sh install --weights <dir> fetches it)"
  echo "[rosettafold3-opt install] DONE stock=$STOCK opt=$OPT. Next: export ROSETTAFOLD3_OPT_STOCK_PYTHON=$(printf %q "$STOCK") ROSETTAFOLD3_OPT_CKPT=$_w; then run: bash run.sh check --config h100"
  exit 0
fi
PY=${ROSETTAFOLD3_OPT_PYTHON:-}
if [ -z "$PY" ]; then if [ -x "$HERE/opt/venv/bin/python" ]; then PY=$HERE/opt/venv/bin/python; else PY=$(command -v python || true); fi; fi
[ -n "$PY" ] && [ -x "$PY" ] || { echo "run.sh: Python interpreter not found. Set ROSETTAFOLD3_OPT_PYTHON or create opt/venv with run.sh install --make-venv." >&2; exit 3; }
export ROSETTAFOLD3_OPT_PYTHON=$PY
if [ "$MODE" = off ]; then
  case "$CMD" in pred|check) ;; *) echo "run.sh: --mode off supports only the pred and check commands" >&2; exit 2 ;; esac
fi
_rc=0; _imp=$("$PY" -m rosettafold3_opt._require 2>&1) || _rc=$?  # Check that the package and opt_core import.
if [ "$_rc" -ne 0 ]; then
  [ -n "$_imp" ] && echo "$_imp" >&2
  # The subshell exits with 41 if the package is not installed.
  _abs=0; [ "$_rc" -eq 3 ] || { ( for _v in $(compgen -e | grep '^ROSETTAFOLD3_OPT' || true); do unset "$_v"; done; exec "$PY" -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("rosettafold3_opt") is not None else 41)' ) 2>/dev/null || _abs=$?; }
  if [ "$_abs" -eq 41 ]; then echo "run.sh: rosettafold3_opt is not installed for $PY. Install it with: $PY -m pip install -e $HERE/opt" >&2; exit 3; fi
  exit "$_rc"
fi; unset _imp _rc
# Check that the .pth hook is loaded when ROSETTAFOLD3_OPT alone sets a mode other than `off`.
if [ -z "$CLIMODE" ] && [ -n "$ENVMODE" ] && [ "$ENVMODE" != off ]; then case "$CMD" in pred|check|warm)
  env -u ROSETTAFOLD3_OPT "$PY" - "$HERE/opt" <<'PY' || exit 3
import os, site, sys
MOD, NAME = "rosettafold3_opt._autoload", "rosettafold3_opt_autoload.pth"
LINE = open(os.path.join(sys.argv[1], NAME)).read()
if MOD in sys.modules:
    sys.exit(0)
searched = []
for d in list(site.getsitepackages() if hasattr(site, "getsitepackages") else []) + [site.getusersitepackages()] + [p for p in sys.path if p.rstrip("/").endswith(("site-packages", "dist-packages"))] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]:
    if d and d not in searched:
        searched.append(d)
hits = [os.path.join(d, NAME) for d in searched if os.path.isfile(os.path.join(d, NAME))]
stale = [h for h in hits if open(h).read() != LINE]
if stale:
    why = f"{stale[0]} is a stale copy (it differs from opt/{NAME})"
elif hits:
    why = f"{hits[0]} is present but not processed (it is outside site-packages, in a disabled user site (ENABLE_USER_SITE={site.ENABLE_USER_SITE}), or its import failed)"
else:
    why = f"{NAME} was not found in {', '.join(searched)}"
print(f"[rosettafold3-opt] NOT ACTIVE: the kit is not loaded at startup by {sys.executable}, so ROSETTAFOLD3_OPT would have no effect: {why}. Install the kit with: {sys.executable} -m pip install -e {os.environ['MODEL_OPT']}/opt", file=sys.stderr)
sys.exit(3)
PY
;; esac; fi
"$PY" -I "$HERE/stock/check_pins.py" >/dev/null || { echo "run.sh: the required rc-foundry version is not installed for $PY (see stock/PINS.json)" >&2; exit 3; }
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec "$PY" -m rosettafold3_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

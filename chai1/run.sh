#!/bin/bash
print_help() {
  cat <<'EOF'
Usage: bash run.sh COMMAND [options]

Run Chai-1 with inference optimizations.

Commands:
  install [--weights DIR]          Install the kit, and download or verify the weights in DIR.
  pred --input PATH --out_dir DIR  Predict structures. Also accepts the options of 'chai-lab fold'.
  check                            Check the installation and GPU without running the model.
  warm                             Compile the GPU kernels ahead of time (optional).

Options:
  --mode MODE     fast   Fastest (default). Results differ slightly from the original code.
                  exact  Same results as --mode off on an H100 when both runs use --det 1 and the same seed.
                  big    Uses less GPU memory than fast, for large inputs.
                  off    Runs the original code.
                  CHAI1_OPT=MODE also sets the mode. If both are set, they must match.
  --config NAME   Load GPU settings from configs/NAME.env: h100, h200 or a100.
  --det 0|1       pred, warm: 1 uses deterministic algorithms. Default: 0.
  --seed S        pred: random seed. --seeds S,S,... runs several seeds.
                  Default: the items JSON file's seeds, or else an unseeded run.
  --tag NAME      pred: output subdirectory name. Default: the mode name.
  --msa_dir DIR   pred: directory of chai-lab .aligned.pqt MSA files.

PATH is a FASTA file or an items JSON file. Results are written to DIR/TAG/NAME/seed_S/.
The pred options --use-msa-server and --use-templates-server (off by default) send your sequences
to a server and any template hit IDs to RCSB.

Run 'chai1-opt pred --help' for all options. See README.md for setup and examples.
Set MODEL_OPT_VERBOSE=1 to print detailed status lines.

Exit codes: 0 success, 1 run failed, 2 usage error,
            3 setup error.
With the official weights, a prediction that only loses optimizations warns, and exits with 0.
EOF
}
case "${1:-} ${2:-}" in "-h "*|"--help "*|"install -h"|"install --help") print_help; exit 0 ;; esac
set -u
# A first run needs room to build kernels. The spare folder must be private, and short enough for socket paths.
has_room() (set -C; f=$(mktemp -up "$1") && trap 'rm "$f"' EXIT && echo > "$f") 2>/dev/null
U=$EUID _TMP=${TMPDIR:-/tmp} _SPARE=${XDG_CACHE_HOME:-~/.cache}/model_opt_tmp
if [ ! -e "$_TMP/model_opt_jit-uid$U" ] && [ -w "$_TMP" ] && ! has_room "$_TMP" && [ -O ~ ] && [ ${#_SPARE} -le 75 ] &&
  mkdir -p -m 700 "$_SPARE" 2>/dev/null && [[ $(stat -c '%u %a' "$_SPARE") == "$U "*700 ]] && has_room "$_SPARE"; then
  echo "WARNING: $_TMP is full, so temporary files go to $_SPARE." >&2; export TMPDIR=$_SPARE
fi
[[ ! ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE-} =~ ^\ *0*[0-9][0-9]?([^0-9]|$) ]] || echo "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. On those GPUs, request a whole GPU." >&2
[ -z "${MODEL_OPT-}" ] || [ -d "$MODEL_OPT/opt/chai1_opt" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
HERE=$(f=${BASH_SOURCE[0]-}; d=$(cd "$(dirname "$f")" && pwd); [[ ! -L $f && ! -L $d && $d -ef $(dirname "$f") ]] && echo "$d" || dirname "$(readlink -f "$f")")
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path on Python 3.11+.
if [[ :${PYTHONPATH:-x}: == *::* ]]; then  # Python reads an empty entry as the working directory.
  PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')
  [ ! -f chai_lab/__init__.py ] || (set -f; IFS=:; for d in $PYTHONPATH; do [ ! "$d" -ef . ] || exit 0; done; echo "[chai1-opt] WARNING: this run uses the installed chai_lab, which may not be ./chai_lab. To use that copy, rerun with '.' in PYTHONPATH" >&2)
fi
usage() { print_help >&2; exit 2; }
CMD=""; CFG=""; MODE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config) CFG=$2; shift 2 ;;
    --config=*) CFG=${1#*=}; shift ;;
    --mode) MODE=$2; shift 2 ;;
    --mode=*) MODE=${1#*=}; shift ;;
    --strict-stack) export CHAI1_OPT_STRICT_STACK=1; shift ;;
    -h|--help) usage ;;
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
      *) echo "run.sh: install: unknown argument '${1/*@/***@}' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python not found on PATH. Activate the environment you want to install the kit into. See README.md." >&2; exit 3; }
  # Python before 3.11 ignores PYTHONSAFEPATH, so cd to configs/ unless that would select a different interpreter.
  old_python() { python -IS -c 'import sys; sys.version_info < (3, 11) and print(sys.executable)' 2>/dev/null; }
  if [[ -d $WEIGHTS || -e $(command -v python)3.10 ]] && [ -n "$(old_python)" ] && [ "$(old_python)" = "$(cd "$HERE/configs"; old_python)" ]; then [[ $WEIGHTS != [!/]* ]] || WEIGHTS=$(pwd -P)/$WEIGHTS; cd "$HERE/configs"; fi
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('chai1_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # Skip pip, which would fail in a read-only container image.
    echo "run.sh: chai1_opt and opt_core are already installed from this checkout ($HERE/opt, $HERE/../common/opt_core), skipping pip install"
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: install failed (see the pip output above). Expected the shared library at $HERE/../common/opt_core and the kit package at $HERE/opt" >&2; exit 1; }
  fi
  python -I "$HERE/stock/check_pins.py" || { echo "run.sh: installed, but the version check failed (see the stock/check_pins.py output above). The required version of the original code is not installed" >&2; exit 3; }
  # Download upstream's weights into DIR and verify their sha256.
  if [ -n "$WEIGHTS" ]; then python -m chai1_opt.weights "$WEIGHTS" || exit $?; fi
  echo "Installation finished." >&2
  exit 0
fi
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: config not found: ${CFG/*@/***@} (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?  # The config exits 2 if chai1_opt is not installed.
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
  echo "[chai1-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[chai1-kit] jit cache: $J ($W)"; }
ENVMODE=${CHAI1_OPT:-}; FROM="the environment"
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode ${MODE/*@/***@} disagrees with CHAI1_OPT=$ENVMODE from $FROM. Set only one of them." >&2; exit 2
fi
MODE_GIVEN=$MODE; MODE=${MODE:-$ENVMODE}
command -v python >/dev/null || { echo "run.sh: chai1_opt is not installed: python not found on PATH. Install it with: pip install -e $HERE/opt" >&2; exit 3; }
# On failure, relay the import's own output and exit code.
_PROBE=$(python -c "import chai1_opt" 2>&1 >/dev/null); _RC=$?
if [ "$_RC" -ne 0 ]; then
  # Report "not installed" only if chai1_opt itself is missing.
  if printf '%s' "$_PROBE" | grep -q "ModuleNotFoundError: No module named 'chai1_opt'"; then
    echo "run.sh: chai1_opt is not installed for $(command -v python). Install it with: pip install -e $HERE/opt" >&2; exit 3
  fi
  printf '%s\n' "$_PROBE" >&2; exit "$_RC"
fi
unset _PROBE _RC
if [ -z "$MODE" ]; then
  MODE=$(python -c "from chai1_opt import modes; print(modes.DEFAULT_MODE)") || { echo "run.sh: the package default mode could not be read" >&2; exit 3; }
  [ "${MODEL_OPT_VERBOSE:-}" != 1 ] || echo "run.sh: neither --mode nor CHAI1_OPT is set, using the default mode $MODE (opt/chai1_opt/modes.py DEFAULT_MODE)" >&2
fi
case "$MODE" in off|exact|fast|big) ;; *) echo "run.sh: invalid mode '${MODE/*@/***@}', expected one of exact, fast, big, off" >&2; exit 2 ;; esac
# autoload gate: CHAI1_OPT without --mode requires the chai1_opt_autoload.pth hook. Without the
# hook, other processes that rely on CHAI1_OPT would silently run upstream code.
if [ -z "$MODE_GIVEN" ] && [ -n "$ENVMODE" ] && [ "$MODE" != off ]; then
  # Unset CHAI1_OPT so the probe tests only whether the hook loads. Omit -I to match how the run invokes python.
  HOOK=$(env -u CHAI1_OPT python -c "import sys, os; print(('live' if 'chai1_opt._autoload' in sys.modules else 'dead') + ' ' + (os.path.dirname(os.path.realpath(sys.modules['chai1_opt'].__file__)) if 'chai1_opt' in sys.modules else '-'))" 2>/dev/null || echo "dead -")
  case "$HOOK" in
    "live $(realpath "$HERE/opt/chai1_opt")") ;;
    live\ *) echo "run.sh: CHAI1_OPT=$ENVMODE is set, but chai1_opt is imported from ${HOOK#live } instead of $HERE/opt/chai1_opt. Reinstall it with: pip install -e <release>/common/opt_core -e $HERE/opt" >&2; exit 3 ;;
    *) DIAG=$(python -c "
import os, site, sys, sysconfig
name = 'chai1_opt_autoload.pth'
sites = [sysconfig.get_paths()['purelib']] + list(site.getsitepackages()) + [site.getusersitepackages()]
hit = next((d for d in sites if os.path.isfile(os.path.join(d, name))), None)
if hit: print(f'the .pth is present in the site {hit} but not processed (site.py did not import chai1_opt._autoload there: a broken install, the user site disabled — PYTHONNOUSERSITE / -s — or a site-less interpreter)'); sys.exit()
other = [d for d in os.environ.get('PYTHONPATH', '').split(os.pathsep) if d and os.path.isfile(os.path.join(d, name))]
print(f'the .pth is present at {other[0]}/{name} but not in a site directory of this interpreter (site.py processes .pth files in site-packages only; a copy on PYTHONPATH is not processed)' if other else f'the .pth is absent from the sites searched: ' + ', '.join(sites))
" 2>/dev/null || echo "the search for the .pth file failed")
       echo "run.sh: CHAI1_OPT=$ENVMODE is set, but $(command -v python) does not load chai1_opt_autoload.pth at startup: $DIAG. In this environment, CHAI1_OPT would be ignored and the original code would run. Install the kit (pip install -e <release>/common/opt_core -e $HERE/opt), or unset CHAI1_OPT and pass --mode $MODE." >&2; exit 3 ;;
  esac
fi
# /autoload gate
python -I "$HERE/stock/check_pins.py" --quiet || { echo "run.sh: version check failed (see the line above): Chai-1 is not installed at the required version, or the library versions differ and --strict-stack / CHAI1_OPT_STRICT_STACK=1 is set" >&2; exit 3; }
exec python -m chai1_opt "$CMD" --mode "$MODE" ${ARGS[@]+"${ARGS[@]}"}

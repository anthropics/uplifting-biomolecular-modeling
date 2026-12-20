#!/bin/bash
print_help() {
  cat <<'EOF'
Usage: bash run.sh COMMAND [options]

Run OpenFold3 0.5.0 (OpenBind-0) with inference optimizations.

Commands:
  install [--weights DIR]         Install the kit. With --weights, also download the weights to DIR.
  install --wheel FILE --src TARBALL --ccd FILE
                                  Install from local files. pip may still need the network.
  pred --query-json FILE --output-dir DIR
                                  Predict structures. Also accepts 'run_openfold predict' options.
  check                           Check the installation and GPU without running the model.
  warm --out DIR                  Compile the GPU kernels ahead of time (not with --mode off).

Options:
  --mode MODE          fast   Fastest (default). Has small numerical differences and bug fixes.
                       exact  Should match --mode off when both runs use --det 1.
                       big    Uses less GPU memory, for large inputs.
                       off    Runs the original code, in 16-bit.
  --config NAME        Load GPU settings from configs/NAME.env, for example h100 or a100.
  --n_gpu P            With --mode big, split one prediction across P GPUs (2, 4 or 8).
  --det 1              Run deterministically (pred, check).
  --ckpt FILE          The checkpoint file. Default: the OPENFOLD3_OB0_CKPT variable.
  --use-msa-server true|false
                       For proteins, pred needs true or false. false uses only your own MSAs.
                       true sends your protein sequences (even those with your own MSAs) to
                       api.colabfold.com and the names of template hits to the RCSB.
  --runner-yaml FILE   OpenFold3 settings. fast and big override some. May be repeated.

Run 'bash run.sh pred --help' for all options. See README.md for setup and examples.
Set MODEL_OPT_VERBOSE=1 to print detailed status lines.

Exit codes: 0 success, 1 run failed, 2 usage error,
            3 setup error or a check failed, 5 templates dropped.
EOF
}
case "${1:-} ${2:-}" in "-h "*|"--help "*|"install -h"|"install --help") print_help; exit 0 ;; esac
set -euo pipefail
# A first run needs room to build kernels. The spare folder must be private, and short enough for socket paths.
has_room() (set -C; f=$(mktemp -up "$1") && trap 'rm "$f"' EXIT && echo > "$f") 2>/dev/null
U=$EUID _TMP=${TMPDIR:-/tmp} _SPARE=${XDG_CACHE_HOME:-~/.cache}/model_opt_tmp
if [ ! -e "$_TMP/model_opt_jit-uid$U" ] && [ -w "$_TMP" ] && ! has_room "$_TMP" && [ -O ~ ] && [ ${#_SPARE} -le 45 ] &&
  mkdir -p -m 700 "$_SPARE" 2>/dev/null && [[ $(stat -c '%u %a' "$_SPARE") == "$U "*700 ]] && has_room "$_SPARE"; then
  echo "WARNING: $_TMP is full, so temporary files go to $_SPARE." >&2; export TMPDIR=$_SPARE
fi
[[ ! ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE-} =~ ^\ *0*[0-9][0-9]?([^0-9]|$) ]] || echo "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. On those GPUs, request a whole GPU." >&2
[ -z "${MODEL_OPT-}" ] || [ -d "$MODEL_OPT/opt/openfold3_ob0_opt" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
HERE=$(f=${BASH_SOURCE[0]-}; d=$(cd "$(dirname "$f")" && pwd); [[ ! -L $f && ! -L $d && $d -ef $(dirname "$f") ]] && echo "$d" || dirname "$(readlink -f "$f")"); export MODEL_OPT=$HERE
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path on Python 3.11+.
[[ :${PYTHONPATH:-x}: != *::* ]] || PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')  # Python reads an empty entry as the working directory.
usage() { print_help >&2; exit 2; }
CFG=""; CMD=""; MODE=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)       [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*)     CFG=${1#--config=}; shift ;;
    --mode)         [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)       MODE=${1#--mode=}; shift ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in pred|check|warm|install) ;; *) usage ;; esac
if [ "$CMD" = install ]; then
  { [ -z "$CFG" ] && [ -z "$MODE" ]; } || { echo "run.sh: install does not accept --config or --mode (usage: run.sh install [--weights DIR] [--ccd FILE] [--wheel FILE] [--src TARBALL])" >&2; exit 2; }
  WEIGHTS=""; CCD=""; WHL=""; SRC=""; set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights)   { [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ]; } || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--weights DIR] [--ccd FILE] [--wheel FILE] [--src TARBALL])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#--weights=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory (usage: run.sh install [--weights DIR] [--ccd FILE] [--wheel FILE] [--src TARBALL])" >&2; exit 2; }; shift ;;
      --ccd)       { [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ]; } || { echo "run.sh: install --ccd takes a file (usage: run.sh install [--weights DIR] [--ccd FILE] [--wheel FILE] [--src TARBALL])" >&2; exit 2; }; CCD=$2; shift 2 ;;
      --ccd=*)     CCD=${1#--ccd=}; [ -n "$CCD" ] || { echo "run.sh: install --ccd= takes a file (usage: run.sh install [--weights DIR] [--ccd FILE] [--wheel FILE] [--src TARBALL])" >&2; exit 2; }; shift ;;
      --wheel)     { [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ]; } || { echo "run.sh: install --wheel takes a file (usage: run.sh install [--weights DIR] [--ccd FILE] [--wheel FILE] [--src TARBALL])" >&2; exit 2; }; WHL=$2; shift 2 ;;
      --wheel=*)   WHL=${1#--wheel=}; [ -n "$WHL" ] || { echo "run.sh: install --wheel= takes a file (usage: run.sh install [--weights DIR] [--ccd FILE] [--wheel FILE] [--src TARBALL])" >&2; exit 2; }; shift ;;
      --src)       { [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ]; } || { echo "run.sh: install --src takes a file (usage: run.sh install [--weights DIR] [--ccd FILE] [--wheel FILE] [--src TARBALL])" >&2; exit 2; }; SRC=$2; shift 2 ;;
      --src=*)     SRC=${1#--src=}; [ -n "$SRC" ] || { echo "run.sh: install --src= takes a file (usage: run.sh install [--weights DIR] [--ccd FILE] [--wheel FILE] [--src TARBALL])" >&2; exit 2; }; shift ;;
      *) echo "run.sh: install does not accept the argument '$1' (usage: run.sh install [--weights DIR] [--ccd FILE] [--wheel FILE] [--src TARBALL])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python not found on PATH. Activate the environment this kit installs into. See README.md." >&2; exit 3; }
  # Python before 3.11 ignores PYTHONSAFEPATH, so run from configs/.
  # Skip this if changing directory would select a different Python interpreter.
  old_python() { python -IS -c 'import sys; sys.version_info < (3, 11) and print(sys.executable)' 2>/dev/null; }
  if [[ -d $WEIGHTS || -e $(command -v python)3.10 ]] && [ -n "$(old_python)" ] && [ "$(old_python)" = "$(cd "$HERE/configs"; old_python)" ]; then for v in WEIGHTS CCD WHL SRC; do [[ ${!v} != [!/]* ]] || printf -v $v %s "$(pwd -P)/${!v}"; done; cd "$HERE/configs"; fi
  # Skip pip if both packages are already installed from this kit, as in a read-only image.
  if python -I -c "
import os, sys, importlib.util as u
want = {'openfold3_ob0_opt': sys.argv[1], 'opt_core': sys.argv[2]}
for name, root in want.items():
    spec = u.find_spec(name)
    if spec is None or not spec.origin or not os.path.realpath(spec.origin).startswith(os.path.realpath(root) + os.sep): sys.exit(1)
" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    echo "run.sh: openfold3_ob0_opt and opt_core are already installed from this checkout ($HERE/opt, $HERE/../common/opt_core). Skipping pip install."
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: pip install -e ../common/opt_core -e opt failed (see above). The environment must have pip and be writable. See README.md." >&2; exit 1; }
  fi
  UPSTREAM=(); [ -z "$WHL" ] || UPSTREAM+=(--wheel "$WHL"); [ -z "$SRC" ] || UPSTREAM+=(--src "$SRC")
  python -I "$HERE/stock/install_upstream.py" ${UPSTREAM[@]+"${UPSTREAM[@]}"} || exit $?
  python -I "$HERE/stock/check_pins.py" || { echo "run.sh: installed, but the version check failed (see above): openfold3 is not installed at the required version with unmodified files. Install the required package versions first. See README.md." >&2; exit 3; }
  if [ -n "$CCD" ]; then
    # Offline: check the CCD file's sha256, then copy it into biotite.
    python -m openfold3_ob0_opt.weights --ccd "$CCD" || exit $?
  else
    python -m openfold3_ob0_opt.weights --ccd || exit $?
  fi
  if [ -n "$WEIGHTS" ]; then
    python -m openfold3_ob0_opt.weights "$WEIGHTS" || exit $?  # Download the pinned checkpoint and verify its sha256.
  fi
  echo "Installation finished." >&2
  exit 0
fi
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Prefer ~/.cache to a temp directory that is noexec, or world-writable without the sticky bit.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[openfold3_ob0-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[openfold3_ob0-kit] jit cache: $J ($W)"; }
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: config not found: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
FROM="the environment"; [ -n "$CFG" ] && FROM="configs/$CFG.env"
ENVMODE=${OPENFOLD3_OB0_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE disagrees with OPENFOLD3_OB0_OPT=$ENVMODE from $FROM. Set only one of them." >&2; exit 2
fi
ARGMODE=$MODE; MODE=${MODE:-$ENVMODE}
# When the kit is enabled by OPENFOLD3_OB0_OPT alone, check that its .pth hook is active.
if [ -z "$ARGMODE" ] && [ -n "$ENVMODE" ] && [ "$ENVMODE" != off ]; then
  KIT_PTH="$HERE/opt/openfold3_ob0_opt_autoload.pth" env -u OPENFOLD3_OB0_OPT python - <<'PY' || exit 3
import os, site, sys
name = "openfold3_ob0_opt_autoload.pth"; kit_pth = os.environ["KIT_PTH"]
if "openfold3_ob0_opt._autoload" in sys.modules:
    sys.exit(0)
sites = list(site.getsitepackages()) + ([site.getusersitepackages()] if site.ENABLE_USER_SITE else [])
def text(p):
    try:
        return open(p, encoding="utf-8").read()
    except OSError:
        return ""
in_site = [os.path.join(d, name) for d in sites if os.path.isfile(os.path.join(d, name))]
beside = [os.path.join(d, name) for d in (os.environ.get("PYTHONPATH") or "").split(os.pathsep) if d and os.path.isfile(os.path.join(d, name))]
if in_site and text(in_site[0]) != text(kit_pth):
    diag = f"a stale copy: {in_site[0]} differs from the tree's {kit_pth} (the file the build backend generates) — reinstall the package"
elif in_site:
    diag = f"present but not processed: {in_site[0]} is in site but its import did not run (site.py reported an error running it — the package or the core is not importable from that interpreter's site)"
elif beside:
    diag = f"present but not processed: {beside[0]} sits beside a PYTHONPATH entry, which site.py never processes (a copy on PYTHONPATH proves nothing)"
else:
    diag = f"absent from the searched sites ({', '.join(sites)}; user site {'enabled' if site.ENABLE_USER_SITE else 'disabled'})"
sys.stderr.write(f"[openfold3_ob0-opt] NOT ACTIVE: the kit's hook is not live at interpreter start (a fresh {sys.executable}: openfold3_ob0_opt._autoload not in sys.modules) — {diag}; the env route "
                 f"OPENFOLD3_OB0_OPT=<mode> + the stock CLI would run STOCK silently — install the package into this interpreter: pip install -e {os.environ['MODEL_OPT']}/../common/opt_core -e {os.environ['MODEL_OPT']}/opt\n")
sys.exit(3)
PY
fi
python -I "$HERE/stock/check_pins.py" --quiet || { echo "run.sh: openfold3 is not installed at the required version with unmodified files (stock/PINS.json)" >&2; exit 3; }
if [ "$MODE" = off ]; then
  case "$CMD" in pred|check) ;; *) echo "run.sh: --mode off does not support the $CMD command" >&2; exit 2 ;; esac
fi
_of3_err=$(python -c "import openfold3_ob0_opt" 2>&1 >/dev/null) || { _of3_rc=$?; case "$_of3_err" in *"ModuleNotFoundError: No module named 'openfold3_ob0_opt'"*) echo "[openfold3_ob0-opt] NOT ACTIVE: reason=package_missing: openfold3_ob0_opt cannot be imported by $(command -v python || echo 'python (not on PATH)') (${_of3_err##*$'\n'}). To install it, run: pip install -e $HERE/../common/opt_core -e $HERE/opt" >&2; exit 3 ;; esac; printf '%s\n' "$_of3_err" >&2; exit "$_of3_rc"; }   # Exit unless the optimization package can be imported.
# Exit with code 3 if opt_core is missing or older than the pinned version.
python -c "import openfold3_ob0_opt._core_gate as g, os; g.gate(os.path.dirname(os.path.abspath(g.__file__)), tag='openfold3_ob0-opt')" || { exit 3; }
# Warn if a copy of the model in the working directory differs from the one in use.
if [ -f openfold3/__init__.py ] && _used=$(python -c 'import importlib.util as u; print(u.find_spec("openfold3").origin)' 2>/dev/null) &&
  [ -n "$(LC_ALL=C diff -rq -x __pycache__ openfold3 "${_used%/*}" 2>&1 | grep -v '^Only in')" ]; then
  echo "[openfold3_ob0-opt] WARNING: this run uses the installed openfold3, which may not be ./openfold3. To use that copy, rerun with '.' in PYTHONPATH" >&2
fi
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec python -m openfold3_ob0_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

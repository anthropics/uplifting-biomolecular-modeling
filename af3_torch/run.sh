#!/bin/bash
# Runs an optimized version of xfold (a PyTorch port of AlphaFold 3) with the OpenFold3-preview2 weights.
#
# Usage:
#   run.sh install [--weights DIR [--fetch]]
#       Install this package into the python on PATH, download xfold's source if it is missing, and check package
#       versions. --weights checks the weights in DIR, and --fetch downloads and converts
#       them if they are missing. Afterward, set AF3_TORCH_PARAMS_DIR to DIR.
#   run.sh pred [--config h100] [--mode MODE] --output_dir DIR (--json_path FILE | --input_dir DIR) [options]
#       Predict structures. inputs/2ZTA.json is an example input. 'run.sh pred --help' lists the options.
#   run.sh check [--config h100] [--mode MODE] [--json] [--no-compile]
#       Check the setup without running a prediction.
#   run.sh warm [--config h100] [--mode MODE|all] [FILE ...]
#       Fill the compile caches in AF3_TORCH_CACHE_ROOT by running short predictions. Uses the given JSON files,
#       or synthetic inputs of 448, 832 and 1,216 tokens.
#   run.sh stock [--config h100] --output_dir DIR (--json_path FILE | --input_dir DIR)
#       Run xfold's original run_alphafold.py, without optimizations. Set AF3_TORCH_STOCK_PY to the python of an
#       environment made with 'python -P -m af3_torch_opt.stock_venv --dest DIR'.
#
# Options:
#   --config NAME   Read the settings for your GPU from configs/NAME.env.
#   --mode MODE     Default: AF3_TORCH_OPT if set, otherwise fast. If both are given, they must match.
#                     off     no optimizations
#                     exact   faster, with the same outputs as off
#                     fast    faster still, with small numerical differences
#                     big     uses less GPU memory, for large inputs
#   --no-compile    Turn off torch.compile in pred or check. Same as MODEL_OPT_LEVERS_OFF=compile.
#
# Exit codes: 0 success, 1 failure, 2 usage error, 3 setup problem or failed check.
set -euo pipefail
[[ ! ${CUDA_MPS_ACTIVE_THREAD_PERCENTAGE-} =~ ^\ *0*[0-9][0-9]?([^0-9]|$) ]] || echo "WARNING: CUDA_MPS_ACTIVE_THREAD_PERCENTAGE is below 100, so on an H100 or H200 results can be wrong with no error. On those GPUs, request a whole GPU." >&2
HERE=$(CDPATH= builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd); export MODEL_OPT=$HERE  # Kit root, used by the package.
export KIT_CALLER_SAFEPATH=${PYTHONSAFEPATH-}  # Restored for the user's own search programs.
export PYTHONSAFEPATH=1
# Python 3.10 and older ignore PYTHONSAFEPATH, so the working directory could shadow modules.
[[ $(readlink -f "$(command -v python)") != *python@(2.7|3.?|3.10) ]] || { echo "run.sh: this kit needs Python 3.11 or later. Activate such an environment, then run 'bash run.sh install'." >&2; exit 3; }
# Empty PYTHONPATH entries would add the working directory.
[ -z "${PYTHONPATH:-}" ] || PYTHONPATH=$(sed -E 's/:+/:/g; s/^:|:$//g' <<< "$PYTHONPATH")
usage() { sed -n '2,29s/^# \{0,1\}//p' "$0" >&2; exit 2; }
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
case "$CMD" in pred|check|stock|install|warm) ;; *) usage ;; esac
if [ "$CMD" = install ]; then
  WEIGHTS=""; FETCH=()
  [ -z "$CFG" ] && [ -z "$MODE" ] || { echo "run.sh: install does not accept --config or --mode (usage: run.sh install [--weights DIR [--fetch]])" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights requires a directory (usage: run.sh install [--weights DIR [--fetch]])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights requires a directory" >&2; exit 2; }; shift ;;
      --fetch) FETCH=(--fetch); shift ;;
      *) echo "run.sh: unknown argument for install: '$1' (usage: run.sh install [--weights DIR [--fetch]])" >&2; exit 2 ;;
    esac
  done
  [ ${#FETCH[@]} -eq 0 ] || [ -n "$WEIGHTS" ] || { echo "run.sh: install --fetch requires --weights DIR, the directory to download the weights to" >&2; exit 2; }
  command -v python >/dev/null || { echo "run.sh: python not found on PATH. Activate the environment that you want to install into." >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('af3_torch_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # Skip pip, since the container image may be read-only.
    echo "run.sh: af3_torch_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core. Skipping pip install."
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: pip could not install $HERE/../common/opt_core and $HERE/opt. See the error above." >&2; exit 1; }
  fi
  python -I "$HERE/stock/fetch_upstream.py" || { echo "run.sh: could not get xfold's source archive. See the error above." >&2; exit 1; }
  env -u AF3_TORCH_OPT python -I "$HERE/stock/check_pins.py" || { echo "run.sh: installed, but the version check failed (see above). AF3_TORCH_PY and AF3_TORCH_JAX_PY must point to Python interpreters with the required package versions." >&2; exit 3; }
  # Check the converted checkpoint. With --fetch, download and convert it if missing.
  if [ -n "$WEIGHTS" ]; then env -u AF3_TORCH_OPT python -m af3_torch_opt.weights "$WEIGHTS" ${FETCH[@]+"${FETCH[@]}"} || exit $?; fi
  exit 0
fi
# Seed the JIT cache before sourcing the config, which derives AF3_TORCH_CACHE_ROOT from MODEL_OPT_JIT_ROOT.
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Prefer ~/.cache over a temp directory that is noexec, or world-writable without the sticky bit.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[af3_torch-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[af3_torch-kit] jit cache: $J ($W)"; }
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: no such config: $CFG (the available configs are in $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
FROM="the environment"; [ -n "$CFG" ] && FROM="configs/$CFG.env"
ENVMODE=${AF3_TORCH_OPT:-}
# `warm --mode all` covers every mode, so it never conflicts with AF3_TORCH_OPT.
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ] && ! { [ "$CMD" = warm ] && [ "$MODE" = all ]; }; then
  echo "run.sh: --mode $MODE disagrees with AF3_TORCH_OPT=$ENVMODE from $FROM. Remove --mode or unset AF3_TORCH_OPT." >&2; exit 2
fi
CLIMODE=$MODE; MODE=${MODE:-$ENVMODE}
# Probe the import with AF3_TORCH_OPT unset, leaving mode validation to the package.
# Report "not installed" only when af3_torch_opt itself is missing.
PROBE_RC=0; PROBE_ERR=$(env -u AF3_TORCH_OPT python -c "import af3_torch_opt" 2>&1 >/dev/null) || PROBE_RC=$?
if [ "$PROBE_RC" -ne 0 ]; then
  if printf '%s' "$PROBE_ERR" | grep -q "ModuleNotFoundError: No module named 'af3_torch_opt'"; then
    echo "run.sh: af3_torch_opt is not installed for $(command -v python || echo 'python (not on PATH)'). Install it with: pip install -e $HERE/../common/opt_core -e $HERE/opt" >&2; exit 3
  fi
  printf '%s\n' "$PROBE_ERR" >&2; echo "run.sh: \`import af3_torch_opt\` failed in $(command -v python || echo python) with exit code $PROBE_RC. See the error above." >&2; exit "$PROBE_RC"
fi
# Without --mode, an optimized mode from AF3_TORCH_OPT needs the autoload hook, which exits with an
# error instead of silently running upstream. No -I, to match the exec line below.
if [ -n "$ENVMODE" ] && [ "$ENVMODE" != off ] && [ -z "$CLIMODE" ] && [ "$CMD" != stock ]; then
  DIAG=$(env -u AF3_TORCH_OPT python - "$HERE/opt/af3_torch_opt_autoload.pth" <<'PYH'
import os, site, sys
if "af3_torch_opt._autoload" in sys.modules: sys.exit(0)
F = "af3_torch_opt_autoload.pth"; want = open(sys.argv[1], "rb").read().strip()
sites = list(dict.fromkeys(site.getsitepackages() + [site.getusersitepackages()]))
present = [d for d in sites if os.path.isfile(os.path.join(d, F))]
beside = [d for d in (os.environ.get("PYTHONPATH") or "").split(os.pathsep) if d and os.path.isfile(os.path.join(d, F))]
stale = [d for d in present + beside if open(os.path.join(d, F), "rb").read().strip() != want]
if stale: print(F + " is a stale copy (its line differs from the kit's " + sys.argv[1] + "): " + ", ".join(stale))
elif present: print(F + " present but not processed (in a site dir site.py did not process at start): " + ", ".join(present))
elif beside: print(F + " present but not processed (a copy beside a PYTHONPATH entry, not a site dir): " + ", ".join(beside))
else: print(F + " absent from the searched sites: " + ", ".join(sites))
sys.exit(1)
PYH
) || { echo "run.sh: AF3_TORCH_OPT=$ENVMODE can't be used, because $(command -v python) does not load the startup hook ($DIAG). Pass --mode $ENVMODE instead, or install the package with: pip install -e $HERE/../common/opt_core -e $HERE/opt" >&2; exit 3; }
fi
env -u AF3_TORCH_OPT python -I "$HERE/stock/check_pins.py" --quiet >&2 || { echo "run.sh: the version check failed (see above). AF3_TORCH_PY and AF3_TORCH_JAX_PY must point to Python interpreters with the required package versions." >&2; exit 3; }
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
[ "$CMD" = stock ] && MODEARG=()  # The upstream CLI takes no mode.
exec python -m af3_torch_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

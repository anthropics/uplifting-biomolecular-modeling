#!/bin/bash
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHONSAFEPATH=1  # Keep the working directory off the import path.
# An empty entry in PYTHONPATH also means the working directory.
[ -z "${PYTHONPATH-}" ] || PYTHONPATH=$(printf %s "$PYTHONPATH" | sed -E 's/:+/:/g; s/^:|:$//g')
usage() {
  echo "Usage:
  run.sh install [--weights DIR --variant V]
      Install esmc_opt into the current Python environment, check its dependencies
      and build its CUDA extension (needs nvcc and ninja). With --weights, also
      download and verify the weights. To use them, set HF_HOME=DIR/hf.
  run.sh check --variant V [--mode M]
      Check whether a mode can run on this machine, without loading a model.

To speed up your own ESM C code, run it with ESMC_OPT=exact.

Variants: 300m, 600m or 6b (or esmc_300m, esmc_600m or esmc_6b).

Modes (default: ESMC_OPT, or exact if that is unset; --mode must not conflict with it):
  exact  Faster, with the same outputs as the original.
  off    The original ESM C.

The CUDA extension is cached in ~/.cache/esmc_sdkfused, and Triton kernels in
TRITON_CACHE_DIR (default: ~/.triton).

Exit codes: 0 success, 1 installation failed, 2 invalid arguments, 3 cannot run
(such as an unknown mode, a missing or unsupported dependency, or no GPU)." >&2
  exit 2
}
CMD=""; MODE=""; VARIANT=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
    --variant)   [ $# -ge 2 ] || usage; VARIANT=$2; shift 2 ;;
    --variant=*) VARIANT=${1#--variant=}; shift ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in check|install) ;; *) usage ;; esac
case "${VARIANT,,}" in esmc_300m) VARIANT=300m ;; esmc_600m) VARIANT=600m ;; esmc_6b) VARIANT=6b ;; esac
KIT=esmc  # Log tag for the JIT cache messages.
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid noexec or world-writable, non-sticky temp directories.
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
if [ "$CMD" = install ]; then
  WEIGHTS=""
  [ -z "$MODE" ] || { echo "run.sh: install does not accept --mode (usage: run.sh install [--weights DIR --variant V])" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: --weights needs a directory (usage: run.sh install [--weights DIR --variant V])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: --weights needs a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: unknown argument '$1' (usage: run.sh install [--weights DIR --variant V])" >&2; exit 2 ;;
    esac
  done
  if [ -n "$WEIGHTS" ]; then
    [ -n "$VARIANT" ] || { echo "run.sh: --weights also needs --variant (300m, 600m or 6b)" >&2; exit 2; }
    case "$VARIANT" in 300m|600m|6b) ;; *) echo "run.sh: unknown variant '$VARIANT'. Choose 300m, 600m or 6b." >&2; exit 2 ;; esac
  else
    [ -z "$VARIANT" ] || { echo "run.sh: install accepts --variant only with --weights DIR (usage: run.sh install [--weights DIR --variant V])" >&2; exit 2; }
  fi
  command -v python >/dev/null || { echo "run.sh: python was not found on PATH. Activate the environment you want to install into." >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; d=os.path.realpath(sys.argv[1]); x=u.find_spec('esmc_opt'); sys.exit(0 if x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) else 1)" "$HERE/opt" 2>/dev/null; then
    # Reinstalling would fail in a read-only container.
    echo "run.sh: esmc_opt is already installed from $HERE/opt; skipping pip install."
  else
    python -m pip install -e "$HERE/opt" || { echo "run.sh: pip could not install $HERE/opt. See the error above." >&2; exit 1; }
  fi
  python -I "$HERE/stock/check_pins.py" || { echo "run.sh: esmc_opt is installed, but the dependency check failed (see above). It needs esm and transformers at the required commits, and a working torch." >&2; exit 3; }
  BUILD_FAILED=0
  python -m esmc_opt.kits.residual_ln.build || { echo "run.sh: esmc_opt is installed, but its CUDA extension failed to build (see above). The build needs setuptools, ninja and the CUDA toolkit's nvcc. Without the extension, exact mode uses the slower original forward pass." >&2; BUILD_FAILED=1; }
  # Download the weights even if HF_HUB_OFFLINE is set.
  if [ -n "$WEIGHTS" ]; then HF_HUB_OFFLINE=0 python -m esmc_opt.weights "$WEIGHTS" "$VARIANT" || exit $?; fi
  exit $BUILD_FAILED
fi
ENVMODE=${ESMC_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE disagrees with ESMC_OPT=$ENVMODE. Set only one of them." >&2; exit 2
fi
MODE=${MODE:-$ENVMODE}
[ -n "$VARIANT" ] || { echo "run.sh: --variant is required (300m, 600m or 6b)" >&2; exit 2; }
case "$VARIANT" in 300m|600m|6b) ;; *) echo "run.sh: unknown variant '$VARIANT'. Choose 300m, 600m or 6b." >&2; exit 2 ;; esac
python -I "$HERE/stock/check_pins.py" --quiet || { echo "run.sh: esm or transformers is not installed at the required commit, or torch cannot be imported (see above)." >&2; exit 3; }
python -c "import esmc_opt" 2>/dev/null || { echo "run.sh: esmc_opt is not installed for $(command -v python || echo 'python (not on PATH)'). Install it with: pip install -e $HERE/opt" >&2; exit 3; }
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec python -m esmc_opt "$CMD" --variant "$VARIANT" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

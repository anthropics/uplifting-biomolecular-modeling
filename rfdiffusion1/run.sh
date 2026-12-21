#!/bin/bash
# Run the optimized RFdiffusion kit through `python -m rfdiffusion1_opt`.
#
# Usage:
#   run.sh design [--config h100] [--mode off|exact|fast] KEY=VALUE ... [--pack K] [--det 0|1] [--dry-run]
#   run.sh check  [--config h100] [--mode M] [KEY=VALUE ...] [--pack K] [--json]
#   run.sh warm   [--config h100] [--mode M] [KEY=VALUE ...] --out_dir <dir>
#   run.sh install [--weights DIR]
#
# KEY=VALUE arguments are Hydra overrides, as taken by RFdiffusion's scripts/run_inference.py. Run
# without a command for full help.
set -euo pipefail
# Preserve the caller's values of these variables, which Hydra may read through ${oc.env:...}.
_yours=(); for _v in HERE CFG CMD MODE ENVMODE MODEARG ARGS I J K N R T U W; do [ -z "${!_v+set}" ] || _yours+=("$_v=${!_v}"); done
HERE=$(CDPATH='' builtin cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd); export MODEL_OPT=$HERE
_copy=$HERE
# Follow a symlink to find the kit.
[ ! -L "${BASH_SOURCE[0]}" ] || { HERE=$(readlink -f "${BASH_SOURCE[0]}"); HERE=${HERE%/*}; MODEL_OPT=$HERE; }
# A copy of the kit that is made of links keeps its own configs, if the link's owner owns them and the folder isn't sticky.
[ "$_copy" != "$HERE" ] && [ ! -k "$_copy" ] && [ "$_copy/stock/PINS.json" -ef "$HERE/stock/PINS.json" ] && [ -d "$_copy/configs" ] &&
  [ "$(stat -c %u -- "$_copy/configs")" = "$(stat -c %u -- "${BASH_SOURCE[0]}")" ] || _copy=$HERE
export PYTHONSAFEPATH=1  # Keep the working directory off sys.path.
usage() {
  cat >&2 <<'EOF'
Usage: bash run.sh <command> [options]

Commands:
  install [--weights DIR]
      Install this package in the current Python environment and check your RFdiffusion version.
      With --weights, also download the two main checkpoints to DIR if they are missing, and verify
      them. Then set WEIGHTS=DIR.
  check [KEY=VALUE ...] [--pack K] [--json]
      Check the GPU and the installed software without running the model.
  design KEY=VALUE ... [--pack K] [--det 0|1] [--dry-run]
      Generate designs. Takes the same settings as RFdiffusion's scripts/run_inference.py:
        bash run.sh design inference.input_pdb=target.pdb 'contigmap.contigs=[A1-115/0 80-80]' \
          'ppi.hotspot_res=[A59,A83,A91]' inference.num_designs=4 inference.output_prefix=out/des
      The log and a summary (opt_manifest.json) are saved next to the designs.
  warm [KEY=VALUE ...] --out_dir DIR
      Fill the caches by making one test design for each example target (exact and fast modes only).

Options for check, design and warm:
  --mode MODE   off    The original RFdiffusion.
                exact  Faster, with the same results on the same machine, given --det 1 and no --pack.
                fast   Fastest (the default). Uses lower precision, so the same seed can give a
                       different design.
                With some settings, such as symmetry, design warns and uses --mode off.
                You can also set the mode with RFDIFFUSION1_OPT. If you use both, they must match.
  --config GPU  Load the optional settings in configs/GPU.env (a100, h100 or h200).

Other options:
  --pack K      Split the designs among K workers on one GPU, using CUDA MPS (exact and fast modes only).
  --det 1       Seed each design with its index, like inference.deterministic=True. Off by default.
  --dry-run     Print the commands without running them.
  --json        Print the full report as JSON.

Environment variables:
  WEIGHTS       The directory that contains the checkpoints.
  RFD_ROOT      The RFdiffusion directory. Not needed if you installed it with 'pip install -e'.
  MODEL_OPT_VERBOSE=1  Print details of the optimizations.

Exit codes:
  0  Success.
  1  The run or installation failed, or some designs are missing.
     With --mode off, a failed run returns RFdiffusion's own exit code.
  2  Usage error.
  3  The command can't run with this setup, or a check of the run failed.
     The error message says why. Any finished designs are kept.
EOF
  exit 2
}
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
case "$CMD" in design|check|warm|install) ;; *) usage ;; esac
if [ "$CMD" != install ]; then
if [ -n "$CFG" ]; then
  [ -f "$_copy/configs/$CFG.env" ] || _copy=$HERE
  [ -f "$_copy/configs/$CFG.env" ] || { echo "run.sh: no such config: $CFG (see $_copy/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $_copy/configs/, not a path" >&2; exit 2; }
  # Sourcing a config exits 3 if the package is missing or opt_core fails its version check.
  source "$_copy/configs/$CFG.env" || exit $?
fi
_jit_root_preset="${MODEL_OPT_JIT_ROOT:-}"  # Original JIT root, which the config may have used to set TRITON_CACHE_DIR.
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Prefer the user's cache directory over a noexec or world-writable, non-sticky temp directory.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[rfdiffusion1-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[rfdiffusion1-kit] jit cache: $J ($W)"; }
# If MODEL_OPT_STACK_KEY is set, put the Triton cache under the chosen root unless TRITON_CACHE_DIR points elsewhere.
if [ -n "${MODEL_OPT_JIT_ROOT:-}" ] && [ -n "${MODEL_OPT_STACK_KEY:-}" ] && { [ -z "${TRITON_CACHE_DIR:-}" ] || [ "${TRITON_CACHE_DIR:-}" = "${_jit_root_preset:-}/$MODEL_OPT_STACK_KEY/triton" ]; }; then export TRITON_CACHE_DIR=$MODEL_OPT_JIT_ROOT/$MODEL_OPT_STACK_KEY/triton; fi
ENVMODE=${RFDIFFUSION1_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE disagrees with RFDIFFUSION1_OPT=$ENVMODE. Remove one of them." >&2; exit 2
fi
MODE=${MODE:-$ENVMODE}
# Unset RFDIFFUSION1_OPT so the .pth hook does not check the opt_core version while stderr is hidden.
env -u RFDIFFUSION1_OPT python -c "import rfdiffusion1_opt" 2>/dev/null || { echo "run.sh: rfdiffusion1_opt is not importable on $(command -v python || echo 'python (not on PATH)'): pip install -e $HERE/../common/opt_core -e $HERE/opt" >&2; exit 3; }
# Exit 3 if opt_core is missing or older than the pinned version.
python -c "import rfdiffusion1_opt as k; from rfdiffusion1_opt.report import TAG; from rfdiffusion1_opt._core_gate import gate; gate(k.__file__, tag=TAG)" >/dev/null || exit 3
if [ "$MODE" = off ] && [ "$CMD" = warm ]; then echo "run.sh: warm needs --mode exact or --mode fast." >&2; exit 2; fi
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec env ${_yours[@]+"${_yours[@]}"} python -m rfdiffusion1_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}
fi
# Install opt_core and this kit, check pinned versions, and optionally fetch checkpoints.
[ -z "$CFG" ] && [ -z "$MODE" ] || { echo "run.sh: install takes no --config / --mode (usage: run.sh install [--weights DIR])" >&2; exit 2; }
WEIGHTS_DIR=""
set -- ${ARGS[@]+"${ARGS[@]}"}
while [ $# -gt 0 ]; do
  case "$1" in
    --weights)   [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS_DIR=$2; shift 2 ;;
    --weights=*) WEIGHTS_DIR=${1#--weights=}; [ -n "$WEIGHTS_DIR" ] || { echo "run.sh: install --weights= takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; shift ;;
    *) echo "run.sh: install takes no argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
  esac
done
command -v python >/dev/null || { echo "run.sh: python was not found on PATH. Activate a Python 3.11 environment first (see 'Setup' in README.md)." >&2; exit 3; }
if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('rfdiffusion1_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
  # The container image preinstalls both packages, possibly read-only.
  echo "run.sh: rfdiffusion1_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core. Skipping pip install."
else
  python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: pip could not install $HERE/../common/opt_core and $HERE/opt. See its output above." >&2; exit 1; }
fi
has_stack() { python -c 'import sys; from importlib.util import find_spec; sys.exit(not all(map(find_spec, ("torch", "dgl"))))'; }
PINNED=1; python -E${PYTHONNOUSERSITE:+s} "$HERE/stock/check_pins.py" || { has_stack && python -E${PYTHONNOUSERSITE:+s} "$HERE/stock/check_pins.py" --no-stack &>/dev/null; } || PINNED=
if [ -n "$WEIGHTS_DIR" ]; then python -m rfdiffusion1_opt.weights "$WEIGHTS_DIR" || exit $?; fi
[ -n "$PINNED" ] || { echo "run.sh: rfdiffusion1_opt is installed, but torch, dgl or RFdiffusion is missing, or RFdiffusion is not the supported version (see the check_pins messages above)." >&2; exit 3; }
exit 0

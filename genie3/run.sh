#!/bin/bash
# Entry point for the optimized Genie 3, a wrapper around `python -m genie3_opt`.
#
# Usage:
#     bash run.sh {install|check|design|warm} [options]
set -euo pipefail
[ -z "${MODEL_OPT-}" ] || [ -d "$MODEL_OPT/opt/genie3_opt" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
# Follow a symlink to this script if it leads into a kit, unless the link is itself in a kit that isn't a shared folder.
HERE=$(dirname "${BASH_SOURCE[0]}")
[[ -k $HERE || ! -d $HERE/opt/genie3_opt ]] && SELF=$(readlink -f "${BASH_SOURCE[0]}") && [ -d "${SELF%/*}/opt/genie3_opt" ] || SELF=${BASH_SOURCE[0]}
HERE=$(CDPATH='' builtin cd -P "$(dirname "$SELF")" && pwd)
SAFE='import sys; sys.path[:] = filter(None, sys.path)'  # Keep the current directory off sys.path for python -c.
# A copy of this script in a shared folder such as /tmp uses the installed kit, not another user's files.
if [ -k "$HERE" ] && [ "$(stat -c %u "$HERE/opt" 2>/dev/null)" != "$(stat -Lc %u "$SELF")" ]; then
  HERE=$(MODEL_OPT='' python -c "$SAFE; from genie3_opt.stack import tree_root; print(tree_root())")
fi
export MODEL_OPT=$HERE
usage() {
  cat >&2 <<'EOF'
Usage: bash run.sh <command> [options]

Commands:
  install [--weights DIR]
      Install genie3-opt into the current Python environment and check the Genie 3 installation.
      With --weights, also download the weights to DIR and verify them.
      Then set GENIE3_WEIGHTS=DIR/pretrained/v1.
  check [--json]
      Check the GPU, Genie 3 installation and weights without running the model.
  design --input FILE [--out_dir DIR] [options]
  design [options] -- <genie3 generate arguments>
      Generate designs from a Genie 3 experiment configuration file.
      Run 'bash run.sh design --help' to see all options.
  warm --out_dir DIR [--input FILE] [--n N]
      Run a small job to fill the compile caches (exact and fast modes only).

Options for check, design and warm:
  --mode MODE   off    The original Genie 3.
                exact  Faster, with the same outputs for the same --seed, unless you set generation.compile.
                fast   Fastest. Uses lower precision, so the same seed can give different designs.
                The default is fast. You can also set GENIE3_OPT. If you use both, they must match.
  --config GPU  Load the optional settings in configs/GPU.env (a100, h100 or h200).

Exit codes:
  0  Success.
  1  The run or installation failed, or some designs are missing.
  2  Usage error.
  3  The command can't run, for example because the GPU, Genie 3 or the weights
     were not found, or a batch doesn't fit in GPU memory.
EOF
  exit 2
}
CFG=""; CMD=""; MODE=""; ARGS=()
take_config() {  # Use deployment settings from configs/<name>.env.
  [ -f "$HERE/configs/$1.env" ] || { echo "run.sh: unknown GPU '$1' for --config (see $HERE/configs/). To pass an experiment configuration file, use --input." >&2; exit 2; }
  [[ $1 != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  CFG=$1
}
while [ $# -gt 0 ]; do
  case "$1" in
    --)          shift; ARGS+=("$@"); break ;;  # Arguments after `--` are upstream's own and are passed on unchanged.
    --config)    [ $# -ge 2 ] || usage; take_config "$2"; shift 2 ;;
    --config=*)  take_config "${1#--config=}"; shift ;;
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in design|check|warm|install) ;; *) usage ;; esac
if [ "$CMD" = install ]; then
  WEIGHTS=""
  [ -z "$CFG" ] && [ -z "$MODE" ] || { echo "run.sh: install doesn't accept --config or --mode (usage: run.sh install [--weights DIR])" >&2; exit 2; }
  set -- ${ARGS[@]+"${ARGS[@]}"}
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights) [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory" >&2; exit 2; }; shift ;;
      *) echo "run.sh: unknown argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  command -v python >/dev/null || { echo "run.sh: python not found. Activate the environment where Genie 3 is installed." >&2; exit 3; }
  safe_python() {  # Run python -m without the current directory on sys.path.
    PYTHONSAFEPATH=1 python -c 'import sys; sys.path[:] = filter(None, sys.path); del sys.argv[:2]; import runpy; runpy.run_module(sys.argv[0], run_name="__main__", alter_sys=True)' "$@"
  }
  # Drop empty and relative PYTHONPATH entries, which import from the current directory.
  PYTHONPATH=$(printf '%s\n' "${PYTHONPATH:-}" | tr : '\n' | sed -n '\#^/#p' | paste -sd :)
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('genie3_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # The container image preinstalls both packages, possibly read-only.
    echo "run.sh: genie3_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core. Skipping pip install."
  else
    safe_python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: pip install failed. See the error above, and check that $HERE/../common/opt_core and $HERE/opt exist." >&2; exit 1; }
  fi
  PYTHONPATH='' python "$HERE/stock/check_pins.py" || { echo "run.sh: genie3_opt is installed, but the check of your Genie 3 installation failed. See the messages above." >&2; exit 3; }
  # Download upstream's weights into DIR and verify their checksums.
  if [ -n "$WEIGHTS" ]; then safe_python -m genie3_opt.weights "$WEIGHTS" || exit $?; fi
  exit 0
fi
if [ -n "$CFG" ]; then
  # The config exits with status 3 if genie3_opt can't be imported or opt_core fails its version check.
  source "$HERE/configs/$CFG.env" || exit $?
fi
# [install]-jitcache v4.3: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; N="${MODEL_OPT_JIT_SEED_MAX_FILES:-5000}"; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Prefer the user cache directory if the temp directory is noexec, or world-writable without the sticky bit.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
case "$N" in ''|*[!0-9]*) echo "run.sh: MODEL_OPT_JIT_SEED_MAX_FILES must be a number, got '$N'" >&2; exit 2 ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[genie3-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[genie3-kit] jit cache: $J ($W)"; }
# Keep separate Triton and inductor caches for each software stack.
if [ -n "${MODEL_OPT_JIT_ROOT:-}" ]; then
  _G3_JIT_KEY="${MODEL_OPT_STACK_KEY:-$(command -v python >/dev/null && python -c "$SAFE; from genie3_opt.stack import jit_cache_key; print(jit_cache_key())" 2>/dev/null || true)}"
  case "$_G3_JIT_KEY" in ""|*unknown:*|*[!A-Za-z0-9._+-]*) ;; *)
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$MODEL_OPT_JIT_ROOT/$_G3_JIT_KEY/triton}"
    export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$MODEL_OPT_JIT_ROOT/$_G3_JIT_KEY/inductor}" ;;
  esac
fi
ENVMODE=${GENIE3_OPT:-}
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE conflicts with GENIE3_OPT=$ENVMODE. Remove --mode or unset GENIE3_OPT." >&2; exit 2
fi
MODE=${MODE:-$ENVMODE}
python -c "$SAFE; import genie3_opt" 2>/dev/null || { echo "run.sh: can't import genie3_opt with $(command -v python || echo 'python (not on PATH)'). Activate its environment, or run 'bash run.sh install'." >&2; exit 3; }
# Exit 3 if opt_core is missing or older than the pinned version.
python -c "$SAFE; from genie3_opt._core import core_gate; core_gate()" >/dev/null || exit 3
STACKARG=(); [ "$MODE" = off ] && STACKARG=(--no-stack)
PYTHONPATH='' python "$HERE/stock/check_pins.py" --quiet ${STACKARG[@]+"${STACKARG[@]}"} || echo "run.sh: your installation differs from the tested one (see above). Continuing." >&2
if [ "$MODE" = off ] && [ "$CMD" = warm ]; then
  echo "run.sh: warm needs --mode exact or --mode fast." >&2; exit 2
fi
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
exec python -c "$SAFE; from genie3_opt.__main__ import main; sys.exit(main())" "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

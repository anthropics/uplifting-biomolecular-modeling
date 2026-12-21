#!/bin/bash
# Install and run the optimized ProteinMPNN. Run without arguments for help.
set -euo pipefail
[ -z "${MODEL_OPT-}" ] || [ -d "$MODEL_OPT/opt/proteinmpnn_opt" ] || unset MODEL_OPT MODEL_OPT_STACK_KEY $(env | grep -F "=${MODEL_OPT_JIT_ROOT-}/${MODEL_OPT_STACK_KEY:-none}/" | grep -o '^[A-Z0-9_]*_DIR')  # Drop what another kit's config set in this shell.
# Resolve symlinks so that pip finds ../common next to the kit's real directory.
HERE=${BASH_SOURCE[0]}
if [ -L "$HERE" ] && [ -d "$(dirname "$(readlink -f "$HERE")")/opt" ]; then
  # Stay in a copy of the kit that is made of links, unless its folder is shared (sticky).
  [[ -d $(dirname "$HERE")/opt/proteinmpnn_opt && ! -k $(dirname "$HERE") ]] || HERE=$(readlink -f "$HERE")
fi
HERE=$(CDPATH='' builtin cd -P "$(dirname "$HERE")" && builtin pwd); export MODEL_OPT=$HERE
usage() {
  cat >&2 <<'EOF'
Usage: bash run.sh <command> [options]

Commands:
  install [--weights DIR]
      Install this package and opt_core in the current Python environment (pip install -e), and check
      that ProteinMPNN can be found. With --weights, also clone ProteinMPNN (code and weights) into DIR
      if it isn't there yet, and verify the default weights. Afterward, set MPNN_DIR to DIR.
  check --mode exact [--json]
      Check the GPU, the ProteinMPNN clone and the weights without running the model.
  design --mode exact|off --input PATH --out DIR [options]
      Design sequences. PATH is a folder of PDB files, a parsed .jsonl file or a single PDB file.
      Accepts the options of protein_mpnn_run.py, including --pdb_path, --jsonl_path and --out_folder,
      and writes the same output files, plus a summary of the run (opt_manifest.json).
  warm --mode exact [--keep] [--json]
      Test your setup with a small design run on ProteinMPNN's example inputs.

Options for check, design and warm:
  --mode MODE        exact  Faster on a GPU, with the same results for the same nonzero --seed.
                     off    Run the original ProteinMPNN (design only). Exact mode falls back to this,
                            with a warning, for --ca_only, --score_only, --conditional_probs_only,
                            --unconditional_probs_only, --tied_positions_jsonl and --backbone_noise above 0.
  --variant NAME     Model weights: vanilla (default) or soluble. For design, --use_soluble_model and
                     --path_to_model_weights override this.
  --config GPU       Optional. Load configs/GPU.env (a100, h100 or h200), which sets the expected GPU.
  --bb_batch K       Max number of backbones per batch in exact mode (default: 16). Reduce this if you
                     run out of GPU memory. It doesn't change the results.
  --hybrid_gemm 0|1  Use batched matrix multiplication in exact mode (default: 1). 0 can be slower.
  --allow-partial    Use exact mode even if some optimizations can't run, e.g. on a CPU (not for check).
  --det 0|1          Has no effect. For reproducible results, use a nonzero --seed.

Environment variables:
  MPNN_DIR             Path to your ProteinMPNN clone (required).
  PROTEINMPNN_OPT      Same as --mode. If you use both, they must match.
  PROTEINMPNN_VARIANT  Same as --variant. If you use both, they must match.
  MODEL_OPT_VERBOSE    Set to 1 to print detailed status lines.

Exit codes:
  0  Success, including runs that warn that an optimization was turned off.
  1  The run or installation failed, or some results are missing.
  2  Invalid arguments.
  3  The command can't run with this setup or these options (e.g. the weights are missing, or check
     found no GPU), warm ran without the speedup, or the results can't be trusted.

Run 'bash run.sh design --help' for more details.
EOF
  exit 2
}
# Drop empty PYTHONPATH entries, which Python reads as the working directory.
while [[ :${PYTHONPATH:-x}: == *::* ]]; do PYTHONPATH=${PYTHONPATH//::/:}; PYTHONPATH=${PYTHONPATH#:}; PYTHONPATH=${PYTHONPATH%:}; done
export PYTHONSAFEPATH=1; SAFE=()
if python -P -V &>/dev/null; [ $? = 2 ]; then  # Python 3.10 lacks -P and PYTHONSAFEPATH.
  SAFE=(-c 'import sys; del sys.path[0]; import runpy; how, what = sys.argv.pop(1), sys.argv.pop(1); exec(what) if how == "-c" else runpy.run_module(what, run_name="__main__", alter_sys=True)')
  python() { case $1 in -c|-m) set -- "${SAFE[@]}" "$@" ;; esac; command python "$@"; }
fi
if [ "${1:-}" = install ]; then  # Handle install first, since other commands need the installed package.
  shift; WEIGHTS=""; IVAR=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --weights)   [ $# -ge 2 ] && [ -n "$2" ] && [ "${2#--}" = "$2" ] || { echo "run.sh: install --weights takes a directory (usage: run.sh install [--weights DIR])" >&2; exit 2; }; WEIGHTS=$2; shift 2 ;;
      --weights=*) WEIGHTS=${1#*=}; [ -n "$WEIGHTS" ] || { echo "run.sh: install --weights= takes a directory" >&2; exit 2; }; shift ;;
      --variant)   [ $# -ge 2 ] && [ -n "$2" ] || { echo "run.sh: install --variant takes a name (soluble or vanilla)" >&2; exit 2; }; IVAR=$2; shift 2 ;;
      --variant=*) IVAR=${1#*=}; shift ;;
      *) echo "run.sh: unknown argument '$1' (usage: run.sh install [--weights DIR])" >&2; exit 2 ;;
    esac
  done
  case "${IVAR:-soluble}" in soluble|vanilla) ;; *) echo "run.sh: unknown variant '$IVAR'. Leave --variant out, since install always includes both soluble and vanilla." >&2; exit 2 ;; esac
  command -v python >/dev/null || { echo "run.sh: python not found. Activate the Python environment that you want to install into." >&2; exit 3; }
  if python -I -c "import os,sys,importlib.util as u; t=[os.path.realpath(p) for p in sys.argv[1:3]]; s=[u.find_spec(n) for n in ('proteinmpnn_opt','opt_core')]; sys.exit(0 if all(x and x.origin and os.path.realpath(x.origin).startswith(d+os.sep) for x,d in zip(s,t)) else 1)" "$HERE/opt" "$HERE/../common/opt_core" 2>/dev/null; then
    # Skip pip, which would fail in a read-only container image.
    echo "run.sh: proteinmpnn_opt and opt_core are already installed from $HERE/opt and $HERE/../common/opt_core, so pip install was skipped."
  else
    python -m pip install -e "$HERE/../common/opt_core" -e "$HERE/opt" || { echo "run.sh: pip install failed. See the error above, and check that $HERE/../common/opt_core and $HERE/opt exist." >&2; exit 1; }
  fi
  # Exit 3 if opt_core is missing or older than the kit's pin.
  python -c "from proteinmpnn_opt import core_gate; core_gate()" >/dev/null || exit 3
  if [ -n "$WEIGHTS" ]; then  # Fetch upstream's code and weights into DIR and verify the pinned weights.
    python -m proteinmpnn_opt.weights "$WEIGHTS" || exit $?
    export MPNN_DIR="$WEIGHTS"  # The pin check below reads this directory.
  fi
  python -I "$HERE/stock/check_pins.py" --checks package || { echo "run.sh: proteinmpnn_opt is installed, but the tested version of ProteinMPNN was not found (see above). Set MPNN_DIR to a clone of it, or download it with: bash run.sh install --weights DIR" >&2; exit 3; }
  exit 0
fi
CFG=""; CMD=""; MODE=""; VARIANT=""; ARGS=()
while [ $# -gt 0 ]; do
  case "$1" in
    --config)    [ $# -ge 2 ] || usage; CFG=$2; shift 2 ;;
    --config=*)  CFG=${1#--config=}; shift ;;
    --mode)      [ $# -ge 2 ] || usage; MODE=$2; shift 2 ;;
    --mode=*)    MODE=${1#--mode=}; shift ;;
    --variant)   [ $# -ge 2 ] || usage; VARIANT=$2; shift 2 ;;
    --variant=*) VARIANT=${1#--variant=}; shift ;;
    --) ARGS+=("$1"); shift; while [ $# -gt 0 ]; do ARGS+=("$1"); shift; done ;;
    *) if [ -z "$CMD" ]; then CMD=$1; else ARGS+=("$1"); fi; shift ;;
  esac
done
case "$CMD" in design|check|warm) ;; *) usage ;; esac
PREMODE=${PROTEINMPNN_OPT:-}; PREVAR=${PROTEINMPNN_VARIANT:-}  # Environment values before the config is sourced.
if [ -n "$CFG" ]; then
  [ -f "$HERE/configs/$CFG.env" ] || { echo "run.sh: no such config: $CFG (see $HERE/configs/)" >&2; exit 2; }
  [[ $CFG != */* ]] || { echo "run.sh: --config takes a name from $HERE/configs/, not a path" >&2; exit 2; }
  source "$HERE/configs/$CFG.env" || exit $?
fi
ENVMODE=${PROTEINMPNN_OPT:-}; ENVVAR=${PROTEINMPNN_VARIANT:-}
FROMMODE="the environment"; [ -n "$CFG" ] && [ "$ENVMODE" != "$PREMODE" ] && FROMMODE="configs/$CFG.env"
FROMVAR="the environment"; [ -n "$CFG" ] && [ "$ENVVAR" != "$PREVAR" ] && FROMVAR="configs/$CFG.env"
if [ -n "$MODE" ] && [ -n "$ENVMODE" ] && [ "$MODE" != "$ENVMODE" ]; then
  echo "run.sh: --mode $MODE conflicts with PROTEINMPNN_OPT=$ENVMODE from $FROMMODE. Remove --mode or unset PROTEINMPNN_OPT." >&2; exit 2
fi
MODE=${MODE:-$ENVMODE}
if [ "$MODE" = off ] && [ "$CMD" != design ]; then echo "run.sh: $CMD needs --mode exact. Only the design command supports --mode off." >&2; exit 2; fi
if [ -n "$VARIANT" ] && [ -n "$ENVVAR" ] && [ "$VARIANT" != "$ENVVAR" ]; then
  echo "run.sh: --variant $VARIANT conflicts with PROTEINMPNN_VARIANT=$ENVVAR from $FROMVAR. Remove --variant or unset PROTEINMPNN_VARIANT." >&2; exit 2
fi
VARIANT=${VARIANT:-$ENVVAR}
python -c "import proteinmpnn_opt" 2>/dev/null || { echo "[proteinmpnn-opt] NOT ACTIVE: can't import proteinmpnn_opt with $(command -v python || echo 'python (not on PATH)'). Activate its environment, or install it with: bash $MODEL_OPT/run.sh install" >&2; exit 3; }
# Check the opt_core version pin in every mode, including `off`.
python -c "from proteinmpnn_opt import core_gate; core_gate()" >/dev/null || exit 3
# [install]-jitcache: seed the compile caches
J="${MODEL_OPT_JIT_ROOT:-}"; I="${MODEL_OPT_JIT_IMAGE:-/opt/jit_cache}"; W=""; U=$(id -u); T="${TMPDIR:-/tmp}/model_opt_jit-uid$U"
# Avoid a noexec or world-writable, non-sticky temp directory.
case "$(stat -Lc %A "${TMPDIR:-/tmp}" 2>/dev/null) $(findmnt -no OPTIONS -T "${TMPDIR:-/tmp}" 2>/dev/null)" in ????????w[!tT]*|*noexec*) [ ! -O "${HOME:-}" ] || [ ! -w "$HOME" ] || T="${XDG_CACHE_HOME:-$HOME/.cache}/model_opt_jit-uid$U" ;; esac
# Create the per-user cache root. Reject it if it is a symlink, owned by another user, or writable by group or others.
seedroot() {
  mkdir -p "${T%/*}" 2>/dev/null || :; mkdir -m 700 "$T" 2>/dev/null || :
  if [ -d "$T" ] && [ ! -L "$T" ] && [ -O "$T" ]; then case $(stat -c %a "$T" 2>/dev/null) in ''|*[2367]|*[2367]?) ;; *) touch -c "$T" 2>/dev/null; return 0 ;; esac; fi
  echo "[proteinmpnn-kit] jit cache: $T cannot be used. It must be a directory that only you can write to, and not a symbolic link. Remove it, or set MODEL_OPT_JIT_ROOT to a new private directory." >&2; return 1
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
if [ -d "$I" ] && [ -n "$(ls -A "$I" 2>/dev/null)" ]; then
  if [ -z "$J" ]; then if [ -w "$I" ]; then J="$I"; W="in-image"; elif seedroot; then J="$T"; W="seeded from image"; fi
  elif [ -z "$(ls -A "$J" 2>/dev/null)" ] || { [ -O "$J" ] && [ -w "$J" ] && [ -f "$J/.seeding" ] && [ ! -L "$J/.seeding" ] && [ -O "$J/.seeding" ] && [ ! -e "$J/.seeded" ]; }; then W="seeded from image"; else W="user"; fi
  if [ "$W" = "seeded from image" ]; then [ -e "$J/.seeded" ] || seedcopy "$I" "" || W="unseeded"; fi
# With no image cache and no root set, use the per-user root.
elif [ -z "$J" ] && seedroot; then J="$T"; export MODEL_OPT_JIT_ROOT="$J"; fi
[ -z "$W" ] || { export MODEL_OPT_JIT_ROOT="$J"; echo "[proteinmpnn-kit] jit cache: $J ($W)"; }
if [ -n "${MODEL_OPT_JIT_ROOT:-}" ] && [ -z "${TRITON_CACHE_DIR:-}" ]; then
  JK=$(python -I -c "from opt_core import jit_cache as j; print(j.key(strict=False))" 2>/dev/null) || JK=""
  export TRITON_CACHE_DIR="$MODEL_OPT_JIT_ROOT/${MODEL_OPT_STACK_KEY:-${JK:-unknown}}/triton"
fi
MODEARG=(); [ -n "$MODE" ] && MODEARG=(--mode "$MODE")
VARARG=(); [ -n "$VARIANT" ] && VARARG=(--variant "$VARIANT")
exec python ${SAFE[@]+"${SAFE[@]}"} -m proteinmpnn_opt "$CMD" ${MODEARG[@]+"${MODEARG[@]}"} ${VARARG[@]+"${VARARG[@]}"} ${ARGS[@]+"${ARGS[@]}"}

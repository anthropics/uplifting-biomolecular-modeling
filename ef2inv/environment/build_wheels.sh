#!/bin/bash
# Build flash-attn 2.8.3 and Transformer Engine 2.15.0 from source, and install them in the active Python environment.
#
# Usage:
#   bash environment/build_wheels.sh [--stack NAME] [--jobs N]
#
# Options:
#   --stack NAME   The GPUs to build for: img_ef2inv (H100 and H200, the default) or img_ef2inv_a100 (A100 as well).
#   --jobs N       Run up to N compile jobs at once (default: one per core). Fewer are used if memory is limited.
#
# First install the other packages in environment/requirements.lock, including torch 2.11.0+cu128. See STOCK.md.
# You also need git, a C++ compiler, the CUDA 12.8 toolkit (on PATH or in CUDA_HOME), and access to GitHub and PyPI.
#
# The build is slow and uses a lot of memory. It saves the wheels in ef2inv/stock/wheels/.
# When you run the kit, set XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 and NVTE_FRAMEWORK=pytorch.
#
# Exit codes: 0 success, 1 failure, 2 usage error, 3 missing prerequisite.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
STACK=img_ef2inv; JOBS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --stack) STACK=${2:-}; shift 2 ;;
    --jobs)  JOBS=${2:-0}; shift 2 ;;
    -h|--help) sed -n '2,17p' "${BASH_SOURCE[0]}"; exit 0 ;;
    *) echo "build_wheels.sh: unknown argument $1 (usage: bash environment/build_wheels.sh [--stack img_ef2inv|img_ef2inv_a100] [--jobs N])" >&2; exit 2 ;;
  esac
done
cd "$HERE/environment"  # Keep Python from importing files in the caller's folder.
case "$STACK" in
  img_ef2inv)      TORCH_CUDA_ARCH_LIST="9.0" ;;
  img_ef2inv_a100) TORCH_CUDA_ARCH_LIST="8.0;9.0" ;;
  *) echo "build_wheels.sh: unknown stack: $STACK. Use img_ef2inv (H100, H200) or img_ef2inv_a100 (A100, H100, H200)" >&2; exit 2 ;;
esac
# Arch list without dots, e.g. 90 or 80;90.
export TORCH_CUDA_ARCH_LIST; SM_ARCHS=$(printf %s "$TORCH_CUDA_ARCH_LIST" | tr -d .)
refuse() { echo "build_wheels.sh: NOT BUILT: $1" >&2; exit 3; }
command -v python >/dev/null || refuse "no python on PATH. Activate the environment where you installed environment/requirements.lock"
command -v git >/dev/null    || refuse "git is not on PATH (it is needed to clone TransformerEngine)"
command -v g++ >/dev/null || command -v c++ >/dev/null || refuse "no C++ compiler on PATH"
TORCH=$(python -c "import torch; print(torch.__version__)" 2>/dev/null) || refuse "cannot import torch in $(command -v python). First install environment/requirements.lock without its flash-attn and transformer-engine lines (see STOCK.md)"
[ "$TORCH" = "2.11.0+cu128" ] || refuse "found torch $TORCH, but the build needs torch 2.11.0+cu128 (see environment/requirements.lock)"
if [ -n "${CUDA_HOME:-}" ]; then export PATH="$CUDA_HOME/bin:$PATH"; fi
command -v nvcc >/dev/null   || refuse "nvcc is not on PATH — install the CUDA 12.8 toolkit (or set CUDA_HOME to it)"
NVCC_REL=$(nvcc --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')
case "$NVCC_REL" in 12.*) ;; *) refuse "nvcc is release ${NVCC_REL:-unknown}, but the build needs CUDA 12.8 to match torch 2.11.0+cu128" ;; esac
export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
NCCL_HOME=$(python -c "import nvidia.nccl; print(list(nvidia.nccl.__path__)[0])" 2>/dev/null) || refuse "the nvidia-nccl wheel of environment/requirements.lock is not installed (TransformerEngine builds against its headers)"
CUDNN_HOME=$(python -c "import nvidia.cudnn; print(list(nvidia.cudnn.__path__)[0])" 2>/dev/null) || refuse "the nvidia-cudnn wheel of environment/requirements.lock is not installed (TransformerEngine builds against its headers)"
[ -f "$NCCL_HOME/include/nccl.h" ]   || refuse "$NCCL_HOME/include/nccl.h is missing"
[ -f "$CUDNN_HOME/include/cudnn.h" ] || refuse "$CUDNN_HOME/include/cudnn.h is missing"
FA_SDIST_SHA=$(python -I -c "import json, re, sys; s = json.load(open(sys.argv[1]))['pinned_stack']['image_recipe']['flash_attn_wheel']['source']; m = re.search('[0-9a-f]{64}', s); print(m.group(0) if m else '')" "$HERE/stock/PINS.json")
[ -n "$FA_SDIST_SHA" ] || refuse "the sha256 of the flash-attn source is missing from stock/PINS.json (pinned_stack.image_recipe.flash_attn_wheel.source)"
W="$HERE/stock/wheels"; mkdir -p "$W"
SRC=$(mktemp -d "${TMPDIR:-/tmp}/ef2inv_wheels.XXXXXX"); trap 'rm -rf "$SRC"' EXIT
T0=$(date +%s); J=$JOBS; [ "$J" -gt 0 ] || J=$(env -u OMP_NUM_THREADS nproc)
MEM_GB=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
while IFS=: read -r _ kind dir; do dir=$dir/  # Use the cgroup memory limit, which can be below the machine's.
  while [ -n "$dir" ]; do dir=${dir%/*}
    for limit in $(grep -hsx '[0-9]*' "/sys/fs/cgroup/$kind$dir"/memory.{max,limit_in_bytes}); do [ "$MEM_GB" -le $((limit >> 30)) ] || MEM_GB=$((limit >> 30)); done
  done
done < <(cat /proc/self/cgroup 2>/dev/null)
JFA=$(( MEM_GB / 14 )); [ "$JFA" -ge 1 ] || JFA=1; [ "$JFA" -le "$J" ] || JFA=$J; [ "$J" -le $((JFA * 3)) ] || J=$((JFA * 3))
echo "ef2inv wheels (STACK=$STACK): building flash_attn and transformer_engine for compute capability $TORCH_CUDA_ARCH_LIST with $J jobs (${MEM_GB} GB available; flash-attn capped at $JFA jobs); nvcc: $(nvcc --version | tail -1); torch $TORCH; wheels to $W"
export MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J NVCC_THREADS=4 CFLAGS=${CFLAGS:--g0} NVTE_FRAMEWORK=pytorch XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
# Install build tools, keeping locked packages at their pinned versions.
python -m pip install --no-cache-dir -c <(grep -E '^[A-Za-z0-9_.-]+(\[[^]]*\])?==' "$HERE/environment/requirements.lock" | grep -v -E '^(flash-attn|transformer-engine)==') \
  wheel ninja cmake 'pybind11[global]' nvidia-cudnn-frontend
python -m pip download --no-cache-dir --no-binary :all: --no-deps --no-build-isolation -d "$SRC" --require-hashes -r <(echo "flash-attn==2.8.3 --hash=sha256:$FA_SDIST_SHA")
echo "$FA_SDIST_SHA  $SRC/flash_attn-2.8.3.tar.gz" | sha256sum -c -
T1=$(date +%s); ( cd "$SRC" && MAX_JOBS=$JFA FLASH_ATTN_CUDA_ARCHS="$SM_ARCHS" FLASH_ATTENTION_FORCE_BUILD=TRUE python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w "$W" "$SRC/flash_attn-2.8.3.tar.gz" ); echo "flash_attn built in $(( $(date +%s) - T1 ))s"
git clone --quiet https://github.com/NVIDIA/TransformerEngine.git "$SRC/TransformerEngine"
git -C "$SRC/TransformerEngine" checkout --quiet 42b840051647eef89761a16dfdff87e82bb253ab; git -C "$SRC/TransformerEngine" submodule --quiet update --init --recursive
git -C "$SRC/TransformerEngine" config core.abbrev 7; test "$(git -C "$SRC/TransformerEngine" rev-parse --short HEAD)" = 42b8400
T1=$(date +%s); ( cd "$SRC/TransformerEngine" && export CUDNN_PATH="$CUDNN_HOME" CPATH="$CUDNN_HOME/include:$NCCL_HOME/include" LIBRARY_PATH="$NCCL_HOME/lib:$CUDNN_HOME/lib" && NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS="$SM_ARCHS" NVTE_WITH_NCCL_EP=0 NVTE_BUILD_MAX_JOBS=$J python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w "$W" . ); echo "transformer_engine built in $(( $(date +%s) - T1 ))s"
python -m pip uninstall -y cmake ninja pybind11 pybind11-global nvidia-cudnn-frontend
ls -l "$W"
python -m pip install --no-cache-dir --no-index --no-deps "$W"/flash_attn-2.8.3-*.whl "$W"/transformer_engine-2.15.0+42b8400-*.whl
python -m pip check
echo "ef2inv wheels (STACK=$STACK, compute capability $TORCH_CUDA_ARCH_LIST): built and installed in $(( $(date +%s) - T0 ))s on $(nproc --all) cores; next: export XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 NVTE_FRAMEWORK=pytorch; cd ef2inv && ./run.sh install [--weights DIR]"

#!/bin/bash
print_help() {
  cat <<'EOF'
ESMFold2 kit: build and install the CUDA extension wheels for a custom environment.
Builds xformers 0.0.35+03b91d7, transformer_engine 2.15.0+42b8400 and flash-attn 2.8.3.post1
for torch 2.13.0+cu130 from verified sources into esmfold2/stock/wheels/, installs them
with pip --no-index --no-deps and runs pip check. Build tools (cmake, ninja, pybind11,
nvidia-cudnn-frontend) are installed for the build and uninstalled afterwards.
Usage (from esmfold2/, inside the environment):
  bash environment/build_wheels.sh [--stack img_ef2_fa|img_esmfold2_a100] [--jobs N]
  --stack  img_ef2_fa (default): compute capability 9.0 (H100, H200)
           img_esmfold2_a100: compute capability 8.0 and 9.0 (also A100 80GB)
  --jobs   parallel compile jobs, default all cores (at most 3 per 14 GB of free memory, or 1 for flash-attn)
  TORCH_CUDA_ARCH_LIST, if exported (e.g. 8.0 or '8.0;9.0'), replaces the list chosen by --stack.
Requires python with torch 2.13.0+cu130 and the nvidia-nccl and nvidia-cudnn wheels from
environment/requirements.lock, CUDA 13 nvcc on PATH (or CUDA_HOME), git and a C++ compiler,
plus access to github.com and the Python package index. The build is long and memory-hungry.
Exit codes: 0 success, 1 build or install failed, 2 usage error, 3 prerequisite missing.
EOF
}
set -euo pipefail

HERE=$(CDPATH= cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)  # Kit root (esmfold2/).
cd "$HERE/environment"  # Keep Python from importing from the caller's working directory.
STACK=img_ef2_fa; JOBS=0
while [ $# -gt 0 ]; do
  case "$1" in
    --stack) STACK=${2:-}; shift 2 ;;
    --jobs)  JOBS=${2:-0}; shift 2 ;;
    -h|--help) print_help; exit 0 ;;
    *) echo "build_wheels.sh: unknown argument $1 (usage: bash environment/build_wheels.sh [--stack img_ef2_fa|img_esmfold2_a100] [--jobs N])" >&2; exit 2 ;;
  esac
done
case "$STACK" in  # An exported TORCH_CUDA_ARCH_LIST overrides the arch list chosen by `--stack`.
  img_ef2_fa)        TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}" ;;
  img_esmfold2_a100) TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0;9.0}" ;;
  *) echo "build_wheels.sh: unknown stack $STACK, expected img_ef2_fa (compute capability 9.0, H100 or H200) or img_esmfold2_a100 (8.0 and 9.0, also A100 80GB)" >&2; exit 2 ;;
esac
printf %s "$TORCH_CUDA_ARCH_LIST" | grep -Eq '^[0-9]+\.[0-9]+a?(;[0-9]+\.[0-9]+a?)*$' || { echo "build_wheels.sh: TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST is invalid, expected a list such as 8.0 or 8.0;9.0 (unset it to use the default list for the stack)" >&2; exit 2; }
export TORCH_CUDA_ARCH_LIST; SM_ARCHS=$(printf %s "$TORCH_CUDA_ARCH_LIST" | tr -d .)

refuse() { echo "build_wheels.sh: NOT BUILT: $1" >&2; exit 3; }
command -v python >/dev/null || refuse "python not found on PATH. Activate the environment first."
command -v git >/dev/null    || refuse "git not found on PATH (needed to clone xformers and TransformerEngine at their release tags)"
command -v g++ >/dev/null || command -v c++ >/dev/null || refuse "no C++ compiler on PATH"
TORCH=$(python -c "import torch; print(torch.__version__)" 2>/dev/null) || refuse "torch does not import in $(command -v python). Install environment/requirements.lock first."
[ "$TORCH" = "2.13.0+cu130" ] || refuse "expected torch 2.13.0+cu130 (environment/requirements.lock), got $TORCH"
if [ -n "${CUDA_HOME:-}" ]; then export PATH="$CUDA_HOME/bin:$PATH"; fi
command -v nvcc >/dev/null   || refuse "nvcc not found on PATH. Install the CUDA 13.0 toolkit or set CUDA_HOME to it."
NVCC_REL=$(nvcc --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')
case "$NVCC_REL" in 13.*) ;; *) refuse "expected nvcc from CUDA 13.0 (for torch 2.13.0+cu130), got release ${NVCC_REL:-unknown}" ;; esac
export CUDA_HOME=${CUDA_HOME:-$(dirname "$(dirname "$(command -v nvcc)")")}
NCCL_HOME=$(python -c "import nvidia.nccl; print(list(nvidia.nccl.__path__)[0])" 2>/dev/null) || refuse "the nvidia-nccl wheel of environment/requirements.lock is not installed (TransformerEngine builds against its headers)"
CUDNN_HOME=$(python -c "import nvidia.cudnn; print(list(nvidia.cudnn.__path__)[0])" 2>/dev/null) || refuse "the nvidia-cudnn wheel of environment/requirements.lock is not installed (TransformerEngine builds against its headers)"
[ -f "$NCCL_HOME/include/nccl.h" ]   || refuse "$NCCL_HOME/include/nccl.h is missing"
[ -f "$CUDNN_HOME/include/cudnn.h" ] || refuse "$CUDNN_HOME/include/cudnn.h is missing"

W="$HERE/stock/wheels"; mkdir -p "$W"
SRC=$(mktemp -d "${TMPDIR:-/tmp}/esmfold2_wheels.XXXXXX"); trap 'rm -rf "$SRC"' EXIT
T0=$(date +%s); J=$JOBS; [ "$J" -gt 0 ] || J=$(nproc --all)
MEM_GB=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo); JFA=$(( MEM_GB / 14 )); [ "$JFA" -ge 1 ] || JFA=1; [ "$JFA" -le "$J" ] || JFA=$J; [ "$J" -le $((JFA * 3)) ] || J=$((JFA * 3))
echo "esmfold2 wheels (STACK=$STACK): building xformers, transformer_engine, flash_attn for compute capability $TORCH_CUDA_ARCH_LIST with $J jobs (${MEM_GB} GB available; flash-attn capped at $JFA jobs); nvcc: $(nvcc --version | tail -1)"
export MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J NVCC_THREADS=2 CFLAGS=${CFLAGS:--g0} NVTE_FRAMEWORK=pytorch XFORMERS_IGNORE_FLASH_VERSION_CHECK=1
python -m pip install --no-cache-dir cmake==4.4.3 ninja 'pybind11[global]==3.1.0' nvidia-cudnn-frontend==1.28.0

git clone --quiet --depth 1 --branch v0.0.35 --recurse-submodules --shallow-submodules https://github.com/facebookresearch/xformers.git "$SRC/xformers"
test "$(git -C "$SRC/xformers" rev-parse HEAD)" = 03b91d7d9ff295ae68a320e2e733dd6c2ef8f342
T1=$(date +%s); ( cd "$SRC/xformers" && BUILD_VERSION=0.0.35+03b91d7.d20260904 FORCE_CUDA=1 XFORMERS_BUILD_TYPE=Release python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w "$W" . ); echo "xformers built in $(( $(date +%s) - T1 ))s"

git clone --quiet --depth 1 --branch v2.15 --recurse-submodules --shallow-submodules https://github.com/NVIDIA/TransformerEngine.git "$SRC/TransformerEngine"
test "$(git -C "$SRC/TransformerEngine" rev-parse HEAD)" = 42b840051647eef89761a16dfdff87e82bb253ab; git -C "$SRC/TransformerEngine" config core.abbrev 7; test "$(git -C "$SRC/TransformerEngine" rev-parse --short HEAD)" = 42b8400
T1=$(date +%s); ( cd "$SRC/TransformerEngine" && export CPATH="$NCCL_HOME/include:$CUDNN_HOME/include" LIBRARY_PATH="$NCCL_HOME/lib" && NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS="$SM_ARCHS" NVTE_WITH_NCCL_EP=0 NVTE_BUILD_MAX_JOBS=$J CUDNN_PATH=$CUDNN_HOME python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w "$W" . ); echo "transformer_engine built in $(( $(date +%s) - T1 ))s"

echo "flash-attn==2.8.3.post1 --hash=sha256:55d5103ed846da8b56e0797acf4bde07dee4b1c7e8907fcfc6699c203030c348" > "$SRC/flash-attn.txt"
python -m pip download --no-cache-dir --no-binary :all: --no-deps --no-build-isolation -d "$SRC" --require-hashes -r "$SRC/flash-attn.txt"
T1=$(date +%s); ( cd "$SRC" && MAX_JOBS=$JFA FLASH_ATTN_CUDA_ARCHS="$SM_ARCHS" FLASH_ATTENTION_FORCE_BUILD=TRUE python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w "$W" "$SRC/flash_attn-2.8.3.post1.tar.gz" ); echo "flash_attn built in $(( $(date +%s) - T1 ))s"

python -m pip uninstall -y cmake ninja pybind11 pybind11-global nvidia-cudnn-frontend
ls -l "$W"
python -m pip install --no-cache-dir --no-index --no-deps "$W"/xformers-*.whl "$W"/transformer_engine-*.whl "$W"/flash_attn-*.whl
python -m pip check
echo "esmfold2 wheels (STACK=$STACK, compute capability $TORCH_CUDA_ARCH_LIST): built and installed in $(( $(date +%s) - T0 ))s on $(nproc --all) cores; next: ./run.sh install [--weights DIR]"

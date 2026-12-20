# Container image for the ESMFold2 optimization kit and its pinned dependencies.
#
# WHEELS_FROM=build compiles flash-attn, TransformerEngine and xformers from source. Otherwise,
# checksummed wheels must be in esmfold2/stock/wheels/.
#
# Build from the directory that holds esmfold2/ and common/:
#     docker build -f esmfold2/environment/Dockerfile -t esmfold2-kit:dev .
FROM python:3.12.10-slim-bookworm
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt PIP_USE_DEPRECATED=legacy-certs
ARG STACK=img_ef2_fa
ARG WHEELS_FROM=build
ARG BUILD_JOBS=0

ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    NVTE_FRAMEWORK=pytorch \
    XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1

# Triton needs gcc at run time to compile its launchers.
RUN apt-get update && apt-get install -y ca-certificates gcc gfortran build-essential git && rm -rf /var/lib/apt/lists/* \
 && echo 'debconf debconf/frontend select Noninteractive' | debconf-set-selections

# Install requirements.lock except the three CUDA extensions, which the next step provides.
COPY esmfold2/environment/requirements.lock /tmp/requirements.lock
RUN grep -E '^pip==' /tmp/requirements.lock | xargs python -m pip install --no-cache-dir --no-deps \
 && grep -v -E '^(#|(flash_attn|transformer_engine|xformers)==)' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt && rm -f /tmp/stack.txt /tmp/requirements.lock

# Build or verify the three CUDA extensions, then install them.
#
# The build toolchain is removed in the same layer to keep the image small.
COPY common/opt_core /kit/common/opt_core
COPY esmfold2 /kit/esmfold2
WORKDIR /kit/esmfold2
RUN set -eu; W=/kit/esmfold2/stock/wheels; mkdir -p "$W"; \
 case "$STACK" in \
   img_ef2_fa)        TORCH_CUDA_ARCH_LIST="9.0";     PINS_WHEELS="image wheels" ;; \
   img_esmfold2_a100) TORCH_CUDA_ARCH_LIST="8.0;9.0"; PINS_WHEELS="image_variants a100 wheels" ;; \
   *) echo "esmfold2: no such stack: STACK=$STACK (img_ef2_fa: compute capability 9.0, H100 / H200 | img_esmfold2_a100: 8.0 and 9.0, A100 80GB as well)" >&2; exit 2 ;; \
 esac; export TORCH_CUDA_ARCH_LIST; SM_ARCHS=$(printf %s "$TORCH_CUDA_ARCH_LIST" | tr -d .); \
 if [ "$WHEELS_FROM" = build ]; then \
   T0=$(date +%s); J=${BUILD_JOBS:-0}; [ "$J" -gt 0 ] || J=$(nproc --all); \
   MEM_GB=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo); JFA=$(( MEM_GB / 14 )); [ "$JFA" -ge 1 ] || JFA=1; [ "$JFA" -le "$J" ] || JFA=$J; [ "$J" -le $((JFA * 3)) ] || J=$((JFA * 3)); \
   echo "esmfold2 wheels (STACK=$STACK): building xformers, transformer_engine, flash_attn for compute capability $TORCH_CUDA_ARCH_LIST with $J jobs (nproc --all = $(nproc --all), nproc = $(nproc), ${MEM_GB} GB available; flash-attn capped at $JFA jobs)"; \
   dpkg-query -W -f '${Package}\n' | sort > /tmp/dpkg.before; \
   apt-get update; apt-get install -y --no-install-recommends --no-upgrade ca-certificates curl; \
   curl -fsSL -o /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64/cuda-keyring_1.1-1_all.deb; \
   echo "e7f219eab6fe4819cdb5c15b98233dc3420302d9c00883219cd3d896857cf48d  /tmp/cuda-keyring.deb" | sha256sum -c -; \
   dpkg -i /tmp/cuda-keyring.deb; apt-get update; \
   apt-get install -y --no-install-recommends cuda-compiler-13-0 cuda-libraries-dev-13-0 cuda-cudart-dev-13-0 cuda-nvtx-13-0 cuda-profiler-api-13-0 cuda-nvml-dev-13-0; \
   export CUDA_HOME=/usr/local/cuda-13.0; export PATH="$CUDA_HOME/bin:$PATH" MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J NVCC_THREADS=2; \
   nvcc --version | tail -1; \
   python -m pip install --no-cache-dir cmake==4.4.3 ninja 'pybind11[global]==3.1.0' nvidia-cudnn-frontend==1.28.0; \
   mkdir -p /tmp/src; \
   git clone --quiet --depth 1 --branch v0.0.35 --recurse-submodules --shallow-submodules https://github.com/facebookresearch/xformers.git /tmp/src/xformers; \
   test "$(git -C /tmp/src/xformers rev-parse HEAD)" = 03b91d7d9ff295ae68a320e2e733dd6c2ef8f342; \
   T1=$(date +%s); ( cd /tmp/src/xformers && BUILD_VERSION=0.0.35+03b91d7.d20260904 FORCE_CUDA=1 XFORMERS_BUILD_TYPE=Release python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w "$W" . ); echo "xformers built in $(( $(date +%s) - T1 ))s"; \
   git clone --quiet --depth 1 --branch v2.15 --recurse-submodules --shallow-submodules https://github.com/NVIDIA/TransformerEngine.git /tmp/src/TransformerEngine; \
   test "$(git -C /tmp/src/TransformerEngine rev-parse HEAD)" = 42b840051647eef89761a16dfdff87e82bb253ab; git -C /tmp/src/TransformerEngine config core.abbrev 7; test "$(git -C /tmp/src/TransformerEngine rev-parse --short HEAD)" = 42b8400; \
   NCCL_HOME=$(python -c "import nvidia.nccl; print(list(nvidia.nccl.__path__)[0])"); CUDNN_HOME=$(python -c "import nvidia.cudnn; print(list(nvidia.cudnn.__path__)[0])"); test -f "$NCCL_HOME/include/nccl.h"; test -f "$CUDNN_HOME/include/cudnn.h"; \
   T1=$(date +%s); ( cd /tmp/src/TransformerEngine && export CPATH="$NCCL_HOME/include:$CUDNN_HOME/include" LIBRARY_PATH="$NCCL_HOME/lib" && NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS="$SM_ARCHS" NVTE_WITH_NCCL_EP=0 NVTE_BUILD_MAX_JOBS=$J CUDNN_PATH=$CUDNN_HOME python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w "$W" . ); echo "transformer_engine built in $(( $(date +%s) - T1 ))s"; \
   echo "flash-attn==2.8.3.post1 --hash=sha256:55d5103ed846da8b56e0797acf4bde07dee4b1c7e8907fcfc6699c203030c348" > /tmp/src/flash-attn.txt; \
   python -m pip download --no-cache-dir --no-binary :all: --no-deps --no-build-isolation -d /tmp/src --require-hashes -r /tmp/src/flash-attn.txt; \
   T1=$(date +%s); ( cd /tmp/src && MAX_JOBS=$JFA FLASH_ATTN_CUDA_ARCHS="$SM_ARCHS" FLASH_ATTENTION_FORCE_BUILD=TRUE python -m pip wheel --no-cache-dir --no-build-isolation --no-deps -w "$W" /tmp/src/flash_attn-2.8.3.post1.tar.gz ); echo "flash_attn built in $(( $(date +%s) - T1 ))s"; \
   python -m pip uninstall -y cmake ninja pybind11 pybind11-global nvidia-cudnn-frontend; \
   dpkg-query -W -f '${Package}\n' | sort > /tmp/dpkg.after; comm -13 /tmp/dpkg.before /tmp/dpkg.after > /tmp/dpkg.added; \
   echo "removing the $(wc -l < /tmp/dpkg.added) packages this step installed"; xargs -r apt-get purge -y -qq < /tmp/dpkg.added; \
   rm -rf /var/lib/apt/lists/* /etc/apt/sources.list.d/cuda* /usr/local/cuda* /tmp/src /tmp/cuda-keyring.deb /tmp/dpkg.before /tmp/dpkg.after /tmp/dpkg.added /root/.cache; \
   ls -l "$W"; echo "esmfold2 wheels (STACK=$STACK, compute capability $TORCH_CUDA_ARCH_LIST): built in $(( $(date +%s) - T0 ))s on $(nproc --all) cores"; \
 else \
   python -I -c "import functools, hashlib, json, os, sys; keys = sys.argv[1:]; ws = functools.reduce(lambda d, k: d[k], keys, json.load(open('stock/PINS.json'))); bad = [w['name'] for w in ws if not os.path.isfile(os.path.join('stock/wheels', w['name'])) or hashlib.sha256(open(os.path.join('stock/wheels', w['name']), 'rb').read()).hexdigest() != w['sha256']]; print('stock/wheels: ' + (('MISSING OR OFF THEIR PIN (stock/PINS.json ' + '.'.join(keys) + '): ' + ', '.join(bad)) if bad else 'all %d wheels match stock/PINS.json %s' % (len(ws), '.'.join(keys)))); sys.exit(1 if bad else 0)" $PINS_WHEELS; \
 fi; \
 python -m pip install --no-cache-dir --no-index --no-deps "$W"/*.whl; python -m pip check

RUN bash run.sh install

# Optional prefilled JIT compile caches, used only if a tarball is present.
COPY esmfold2/environment/Dockerfile _jitcach[e]/esmfold2-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

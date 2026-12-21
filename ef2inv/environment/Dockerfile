# Container image for the ef2inv kit on CUDA 12.8.
#
# Mount model weights and set HF_HOME at run time. Build from the directory that holds ef2inv/
# and common/:
#
#     docker build -f ef2inv/environment/Dockerfile -t ef2inv-kit:dev .
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04
# pip's and uv's own certificates include a compromised authority (CVE-2026-144304, CVE-2026-119327), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt UV_SYSTEM_CERTS=1
ARG STACK=img_ef2inv
ARG WHEELS_FROM=build
ARG BUILD_JOBS=0

# Compilers for Triton and inductor at run time, plus git and curl.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git build-essential && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf -o /tmp/uv-install.sh https://astral.sh/uv/0.12.5/install.sh \
 && echo "504511fbbbd811aeaba6738abc79408956b6c7da0ca35437b3dcc24a41efc111  /tmp/uv-install.sh" | sha256sum -c - \
 && sh /tmp/uv-install.sh && rm -f /tmp/uv-install.sh && /root/.local/bin/uv --version
ENV PATH=/opt/ef2inv/.venv/bin:/root/.local/bin:${PATH}

# Python 3.12.14 via uv, the virtual environment, and upstream esm at the pinned commit.
COPY ef2inv/environment/requirements.lock ef2inv/stock/PINS.json /tmp/stack/
RUN UV_PYTHON_INSTALL_DIR=/opt/uv-python uv python install 3.12.14 \
 && UV_PYTHON_INSTALL_DIR=/opt/uv-python uv venv --python 3.12 --python-preference only-managed --prompt ef2inv /opt/ef2inv/.venv \
 && python -V \
 && ESM_REPO=$(python -I -c "import json; print(json.load(open('/tmp/stack/PINS.json'))['upstream']['repo'])") \
 && ESM_COMMIT=$(python -I -c "import json; print(json.load(open('/tmp/stack/PINS.json'))['upstream']['commit'])") \
 && git clone -q "$ESM_REPO" /opt/esmfold2/esm && git -C /opt/esmfold2/esm checkout -q "$ESM_COMMIT" && git -C /opt/esmfold2/esm log -1 --format='esm checkout %H' \
 && rm -rf /opt/esmfold2/esm/.git

# Install the locked requirements except flash-attn and transformer-engine, then esm in editable
# mode. Use pip for the transformers fork, since uv resolves off-branch commits through GitHub's
# rate-limited API.
RUN grep -v -E '^(#|flash-attn==|transformer-engine==|transformers @)' /tmp/stack/requirements.lock > /tmp/stack/stack.txt \
 && PIP_USE_DEPRECATED=legacy-certs /opt/uv-python/cpython-3.12-linux-x86_64-gnu/bin/python -m pip --python /opt/ef2inv/.venv install --no-cache-dir --no-deps "$(grep '^transformers @' /tmp/stack/requirements.lock)" \
 && UV_LINK_MODE=copy uv pip install --python /opt/ef2inv/.venv --no-cache --no-deps -r /tmp/stack/stack.txt \
 && UV_LINK_MODE=copy uv pip install --python /opt/ef2inv/.venv --no-cache --no-deps -e /opt/esmfold2/esm

# Build the flash-attn and transformer_engine wheels, or verify the prebuilt ones, then install them.
# Reinstall the cu12 cuequivariance-ops packages so they own the directories shared with the cu13 ones.
COPY ef2inv/stock/wheels/ /tmp/wheels/
RUN set -e; case "$STACK" in \
      img_ef2inv)      FLASH_ATTN_CUDA_ARCHS=90;      NVTE_CUDA_ARCHS=90;      TORCH_CUDA_ARCH_LIST="9.0" ;; \
      img_ef2inv_a100) FLASH_ATTN_CUDA_ARCHS="80;90"; NVTE_CUDA_ARCHS="80;90"; TORCH_CUDA_ARCH_LIST="8.0;9.0" ;; \
      *) echo "ef2inv/environment/Dockerfile: STACK=$STACK — the stacks are img_ef2inv (the two wheels compiled for sm_90: H100) and img_ef2inv_a100 (sm_80 and sm_90: A100 80GB, H100)" >&2; exit 2 ;; \
    esac; export FLASH_ATTN_CUDA_ARCHS NVTE_CUDA_ARCHS TORCH_CUDA_ARCH_LIST; \
    if [ "$WHEELS_FROM" = build ]; then \
      apt-get update && apt-get install -y --no-install-recommends cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-nvrtc-dev-12-8 \
        cuda-profiler-api-12-8 cuda-nvml-dev-12-8 libcublas-dev-12-8=${NV_LIBCUBLAS_VERSION} libcurand-dev-12-8 libcusparse-dev-12-8 libcusolver-dev-12-8; \
      /usr/local/cuda-12.8/bin/nvcc --version | tail -1; \
      uv pip install --python /opt/ef2inv/.venv --no-cache pip wheel ninja cmake 'pybind11[global]' nvidia-cudnn-frontend; \
      J=${BUILD_JOBS:-0}; [ "$J" -gt 0 ] || J=$(nproc --all); \
      JFA=$(cat /proc/meminfo /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null | awk '/MemAvailable/ {kb = $2} /^[0-9]+$/ && $1 / 1024 < kb {kb = $1 / 1024} END {print int(kb / 1048576 / 14)}'); [ "$JFA" -ge 1 ] || JFA=1; [ "$JFA" -le "$J" ] || JFA=$J; [ "$J" -le $((JFA * 3)) ] || J=$((JFA * 3)); \
      echo "compile jobs: $J (cores: $(nproc --all))"; \
      export CUDA_HOME=/usr/local/cuda-12.8 MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J NVCC_THREADS=4; rm -f /tmp/wheels/*.whl; \
      echo "building flash-attn 2.8.3 from the PyPI sdist: CUDA archs $FLASH_ATTN_CUDA_ARCHS (STACK=$STACK), MAX_JOBS=$JFA"; \
      halve() { cat /tmp/pip.err >&2; [ "$1" -gt 1 ] && grep -q -E 'Killed|signal 9' /tmp/pip.err && echo "WARNING: a compiler was killed, probably for lack of memory. Trying again with half the jobs" >&2 && echo $(($1 / 2)); }; \
      until MAX_JOBS=$JFA FLASH_ATTENTION_FORCE_BUILD=TRUE \
        python -m pip wheel --no-deps --no-build-isolation --no-binary flash-attn --no-cache-dir -w /tmp/wheels "$(grep -E '^flash-attn==' /tmp/stack/requirements.lock)" 2>/tmp/pip.err; \
      do JFA=$(halve "$JFA"); done; \
      git clone -q https://github.com/NVIDIA/TransformerEngine.git /tmp/src/TransformerEngine; \
      git -C /tmp/src/TransformerEngine checkout -q 42b840051647eef89761a16dfdff87e82bb253ab; \
      git -C /tmp/src/TransformerEngine submodule -q update --init --recursive; \
      test "$(git -C /tmp/src/TransformerEngine rev-parse HEAD)" = 42b840051647eef89761a16dfdff87e82bb253ab; \
      git -C /tmp/src/TransformerEngine config core.abbrev 7; \
      echo "building transformer_engine 2.15.0 at 42b84005: CUDA archs $NVTE_CUDA_ARCHS (STACK=$STACK), MAX_JOBS=$J"; \
      until NVTE_FRAMEWORK=pytorch NVTE_WITH_NCCL_EP=0 NVTE_BUILD_MAX_JOBS=$J MAX_JOBS=$J \
      CUDNN_PATH=/opt/ef2inv/.venv/lib/python3.12/site-packages/nvidia/cudnn \
      CPATH=/opt/ef2inv/.venv/lib/python3.12/site-packages/nvidia/cudnn/include:/opt/ef2inv/.venv/lib/python3.12/site-packages/nvidia/nccl/include LIBRARY_PATH=/opt/ef2inv/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:/opt/ef2inv/.venv/lib/python3.12/site-packages/nvidia/nccl/lib \
        python -m pip wheel --no-deps --no-build-isolation --no-cache-dir -w /tmp/wheels /tmp/src/TransformerEngine 2>/tmp/pip.err; \
      do J=$(halve "$J"); done; rm /tmp/pip.err; \
      sha256sum /tmp/wheels/*.whl; \
      uv pip uninstall --python /opt/ef2inv/.venv pip wheel ninja cmake pybind11 pybind11-global nvidia-cudnn-frontend; \
      apt-get purge -y --auto-remove cuda-nvcc-12-8 cuda-cudart-dev-12-8 cuda-nvrtc-dev-12-8 cuda-profiler-api-12-8 cuda-nvml-dev-12-8 \
        libcublas-dev-12-8 libcurand-dev-12-8 libcusparse-dev-12-8 libcusolver-dev-12-8; \
      rm -rf /var/lib/apt/lists/* /tmp/src /root/.cache; \
    elif [ "$STACK" != img_ef2inv ]; then echo "ef2inv/environment/Dockerfile: WHEELS_FROM=$WHEELS_FROM only works with STACK=img_ef2inv. For STACK=$STACK, use WHEELS_FROM=build (the default)" >&2; exit 2; \
    else python -I -c "import hashlib, json, os, sys; d = '/tmp/wheels'; r = json.load(open('/tmp/stack/PINS.json'))['pinned_stack']['image_recipe']; want = {r['flash_attn_wheel']['file']: r['flash_attn_wheel']['sha256'], **r['transformer_engine_wheels']['sha256']}; have = sorted(f for f in os.listdir(d) if f.endswith('.whl')); got = {f: hashlib.sha256(open(os.path.join(d, f), 'rb').read()).hexdigest() for f in have}; bad = ['missing ef2inv/stock/wheels/' + f for f in want if f not in got] + ['unexpected ef2inv/stock/wheels/' + f for f in got if f not in want] + ['ef2inv/stock/wheels/%s: sha256 %s != stock/PINS.json %s' % (f, got[f], want[f]) for f in want if f in got and got[f] != want[f]]; print('\\n'.join(bad or ['wheel OK %s sha256=%s' % (f, got[f]) for f in have])); sys.exit(3 if bad else 0)"; fi; \
    UV_LINK_MODE=copy uv pip install --python /opt/ef2inv/.venv --no-cache --no-deps /tmp/wheels/*.whl; \
    UV_LINK_MODE=copy uv pip install --python /opt/ef2inv/.venv --no-cache --no-deps --reinstall \
      $(grep -E '^cuequivariance-ops(-torch)?-cu12==' /tmp/stack/requirements.lock); \
    python -c "import torch, triton, transformers, importlib.metadata as md; print('torch', torch.__version__, 'triton', triton.__version__, 'transformers', transformers.__version__, 'esm', md.version('esm'), 'flash_attn', md.version('flash_attn'), 'transformer_engine', md.version('transformer_engine'))"; \
    rm -rf /tmp/stack /tmp/wheels

# HMMER 3.4, which upstream's design script can use through ANARCI.
COPY ef2inv/environment/conda-hmmer.lock /tmp/hmmer/conda-hmmer.lock
RUN set -eu; \
    curl -LsSf -o /tmp/hmmer/micromamba https://github.com/mamba-org/micromamba-releases/releases/download/2.9.0-0/micromamba-linux-64; \
    echo "366cd9cd8be14df1ab8ed50352a82111082a36686b2d389fdb79a92c3fafb3e3  /tmp/hmmer/micromamba" | sha256sum -c -; chmod +x /tmp/hmmer/micromamba; \
    MAMBA_ROOT_PREFIX=/tmp/hmmer/root /tmp/hmmer/micromamba create -y -q -p /opt/hmmer -f /tmp/hmmer/conda-hmmer.lock; \
    for p in alimask hmmalign hmmbuild hmmconvert hmmemit hmmfetch hmmlogo hmmpgmd hmmpgmd_shard hmmpress hmmscan hmmsearch hmmsim hmmstat jackhmmer makehmmerdb nhmmer nhmmscan phmmer; do \
      [ -x /opt/hmmer/bin/$p ] || { echo "ef2inv/environment/Dockerfile: /opt/hmmer/bin/$p is missing from the conda-hmmer.lock install" >&2; exit 3; }; ln -s /opt/hmmer/bin/$p /usr/local/bin/$p; \
    done; \
    rm -rf /tmp/hmmer /root/.mamba /root/.conda; \
    command -v hmmscan; hmmscan -h | sed -n 2p; \
    python -c "import abnumber, anarci; from abnumber import Chain; c = Chain('EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRYADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS', scheme='chothia'); assert (c.chain_type, c.cdr3_seq) == ('H', 'WGGDGFYAMDY'), (c.chain_type, c.cdr3_seq); print('antibody numbering OK: abnumber', abnumber.__version__, '| ANARCI', anarci.__version__, '| heavy chain, Chothia CDR3', c.cdr3_seq)"

COPY common/opt_core /kit/common/opt_core
COPY ef2inv /kit/ef2inv
WORKDIR /kit/ef2inv
RUN rm -f stock/wheels/*.whl && bash run.sh install
# torch.compile crashes if any PATH directory is inaccessible.
RUN chmod a+x /root
# Optional prefilled JIT caches. Copying the Dockerfile too keeps COPY from failing when no tarball exists.
COPY ef2inv/environment/Dockerfile _jitcach[e]/ef2inv-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

# transformer_engine loads libcublas and libcudart through LD_LIBRARY_PATH.
ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    XFORMERS_IGNORE_FLASH_VERSION_CHECK=1 \
    NVTE_FRAMEWORK=pytorch

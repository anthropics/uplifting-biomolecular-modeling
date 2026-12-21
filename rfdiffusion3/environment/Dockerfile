# Container image for the RFdiffusion3 optimization kit.
#
# /opt/stock holds unmodified upstream for `--mode off`, and /opt/kit holds the patched package.
# Weights are not included.
#
# The host needs the NVIDIA container toolkit and driver 580 or newer, since PyTorch ships its own
# CUDA 13.0 libraries.
#
# Build from the directory holding rfdiffusion3/ and common/:
#     docker build -f rfdiffusion3/environment/Dockerfile -t rfdiffusion3-kit:dev .
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt
ARG WHEELS_FROM=build
ARG BUILD_JOBS=0

# Triton and torch.compile need a C compiler at run time.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential && rm -rf /var/lib/apt/lists/*

# Install python-build-standalone 3.12.1 into /usr/local.
RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20240107/cpython-3.12.1+20240107-x86_64_v3-unknown-linux-gnu-install_only.tar.gz" \
 && echo "a7bcc6c9f66dbd47ea99615f30f101c5d2dd0084ca333d2f7336e64050951338  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -RLp /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

# Create two identical virtual environments with the pinned dependencies. Build apex from source
# unless WHEELS_FROM=prebuilt.
# The apex archive checksum hardcoded here must match the commit pinned in stock/PINS.json.
COPY rfdiffusion3/environment/requirements.lock /tmp/requirements.lock
COPY rfdiffusion3/stock /tmp/stock
RUN grep -v -E '^(#|apex==|rc-foundry==)' /tmp/requirements.lock > /tmp/stack.txt \
 && printf 'hatchling==1.32.0\nhatch-vcs==0.4.0\nsetuptools-scm==10.2.1\nvcs-versioning==2.3.1\n' > /tmp/build-pins.txt \
 && eval "$(python -c "import json; p = json.load(open('/tmp/stock/PINS.json')); a = p['pinned_stack']['apex']; print('FOUNDRY_VERSION=%s APEX_WHEEL=%s APEX_SHA256=%s APEX_REPO=%s APEX_COMMIT=%s' % (p['upstream']['foundry']['version'], a['wheel'], a['wheel_sha256'], a['repo'], a['commit']))")" \
 && for venv in /opt/stock /opt/kit; do \
      /usr/local/bin/python -m venv "$venv" \
   && "$venv/bin/python" -m pip install --no-cache-dir --no-deps "$(grep -E '^pip==' /tmp/stack.txt)" \
   && "$venv/bin/python" -m pip config --site set global.use-deprecated legacy-certs \
   && "$venv/bin/python" -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
   && SETUPTOOLS_SCM_PRETEND_VERSION="$FOUNDRY_VERSION" PIP_CONSTRAINT=/tmp/build-pins.txt "$venv/bin/python" -m pip install --no-cache-dir --no-deps /tmp/stock/foundry-4010e3e.tar.gz \
   || exit 1; \
    done \
 && if [ "$WHEELS_FROM" = build ]; then \
      J=${BUILD_JOBS:-0}; [ "$J" -gt 0 ] || J=$(nproc --all); P=$(( J < 8 ? J : 8 )); MJ=$(( J / P )); [ "$MJ" -gt 0 ] || MJ=1; \
      echo "Building apex $APEX_COMMIT from source with BUILD_JOBS=$J ($P extensions at a time, $MJ jobs each)" \
   && apt-get update && apt-get install -y --no-install-recommends cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-nvrtc-dev-13-0 cuda-profiler-api-13-0 cuda-nvml-dev-13-0 \
        libcublas-dev-13-0 libcurand-dev-13-0 libcusparse-dev-13-0 libcusolver-dev-13-0 \
   && /usr/local/cuda-13.0/bin/nvcc --version | tail -1 \
   && curl -fsSL -o /tmp/apex.tar.gz "$APEX_REPO/archive/$APEX_COMMIT.tar.gz" && echo "f3cc6e36d357f5c47e39fe6f7ab7282ec7fc19af0b4a8425758ec2f2c6cc038e  /tmp/apex.tar.gz" | sha256sum -c - \
   && mkdir -p /tmp/src /tmp/stock/wheels && tar -xzf /tmp/apex.tar.gz -C /tmp/src \
   && /opt/stock/bin/python -m pip install --no-cache-dir --target /tmp/buildtools ninja==1.13.0 \
   && cd "/tmp/src/apex-$APEX_COMMIT" \
   && PYTHONPATH=/tmp/buildtools PATH=/tmp/buildtools/bin:/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0 CC=gcc CXX=g++ \
      APEX_CPP_EXT=1 APEX_CUDA_EXT=1 APEX_PARALLEL_BUILD=$P MAX_JOBS=$MJ CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J NVCC_APPEND_FLAGS="--threads 4" TORCH_CUDA_ARCH_LIST="8.0;9.0+PTX" \
      /opt/stock/bin/python -m pip wheel --no-deps --no-build-isolation --no-cache-dir -w /tmp/stock/wheels . \
   && cd / && echo "Built the apex wheel: $(sha256sum "/tmp/stock/wheels/$APEX_WHEEL")" \
   && apt-get purge -y --auto-remove cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-nvrtc-dev-13-0 cuda-profiler-api-13-0 cuda-nvml-dev-13-0 \
        libcublas-dev-13-0 libcurand-dev-13-0 libcusparse-dev-13-0 libcusolver-dev-13-0 \
   && rm -rf /var/lib/apt/lists/* /tmp/src /tmp/buildtools /tmp/apex.tar.gz || exit 1; \
    elif [ "$WHEELS_FROM" = prebuilt ]; then echo "$APEX_SHA256  /tmp/stock/wheels/$APEX_WHEEL" | sha256sum -c - || exit 1; \
    else echo "WHEELS_FROM must be 'build' or 'prebuilt', not '$WHEELS_FROM'" >&2; exit 2; fi \
 && for venv in /opt/stock /opt/kit; do \
      "$venv/bin/python" -m pip install --no-cache-dir --no-deps "/tmp/stock/wheels/$APEX_WHEEL" \
   && "$venv/bin/python" -c "import rfd3, apex, importlib; importlib.import_module('apex.normalization.fused_layer_norm'); import fused_layer_norm_cuda" \
   || exit 1; \
    done \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/build-pins.txt /tmp/requirements.lock /root/.cache

# Install the kit in both environments, but patch only /opt/kit.
COPY common/opt_core /kit/common/opt_core
COPY rfdiffusion3 /kit/rfdiffusion3
WORKDIR /kit/rfdiffusion3
RUN PATH=/opt/stock/bin:$PATH bash run.sh install \
 && PATH=/opt/kit/bin:$PATH bash run.sh install \
 && rm -rf /root/.cache
RUN cd /kit/rfdiffusion3 && /opt/kit/bin/python -m rfdiffusion3_opt.install apply && /opt/kit/bin/python -m rfdiffusion3_opt.install check-only
# Unpack optional prebuilt compile caches, if any are present.
COPY rfdiffusion3/environment/Dockerfile _jitcach[e]/rfdiffusion3-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

ENV PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    CFLAGS=-g0 \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    PATH=/opt/kit/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    RFDIFFUSION3_STOCK_PYTHON=/opt/stock/bin/python

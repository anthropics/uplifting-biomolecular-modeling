# Container image for the Protenix v2 optimization kit.
#
# Build from the directory holding protenix_v2/ and common/:
#     docker build -f protenix_v2/environment/Dockerfile -t protenix_v2-kit:dev .
FROM nvidia/cuda:13.0.1-cudnn-devel-ubuntu24.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# Torch extension builds default to compute capability 9.0, plus PTX for newer GPUs.
ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    CUDA_HOME=/usr/local/cuda \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 \
    TORCH_CUDA_ARCH_LIST="9.0+PTX" \
    MAX_JOBS=32

# Wrap kalign to read stdin from /dev/null, since it waits on an open non-terminal stdin.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates wget git build-essential ninja-build kalign && rm -rf /var/lib/apt/lists/* \
 && printf '#!/bin/sh\nexec /usr/bin/kalign "$@" </dev/null\n' > /usr/local/bin/kalign && chmod 755 /usr/local/bin/kalign

RUN wget -q -O /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -rL /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

# Install Protenix with --no-deps because some of its dependency pins conflict with requirements.lock.
ARG BUILD_JOBS=0
COPY protenix_v2/environment/requirements.lock /tmp/requirements.lock
COPY protenix_v2/stock/protenix-2.0.0-py3-none-any.whl /tmp/stock/protenix-2.0.0-py3-none-any.whl
RUN J=${BUILD_JOBS:-0}; [ "$J" -gt 0 ] || J=$(nproc --all); export MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J NVCC_THREADS=4 \
 && echo "build jobs: $J (cores: $(nproc --all))" \
 && grep -E '^pip==' /tmp/requirements.lock | xargs python -m pip install --no-cache-dir \
 && python -m pip config --site set global.use-deprecated legacy-certs \
 && grep -v -E '^(#|protenix==)' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/protenix-2.0.0-py3-none-any.whl \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/requirements.lock \
 && python -c "import protenix.model.layer_norm"

COPY common/opt_core /kit/common/opt_core
COPY protenix_v2 /kit/protenix_v2
WORKDIR /kit/protenix_v2
RUN bash run.sh install
# Unpack optional prebuilt JIT compile caches, if present.
# The bracket globs let COPY succeed when no cache tar exists.
COPY protenix_v2/environment/Dockerfile _jitcach[e]/protenix_v2-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

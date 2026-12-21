# Container image for the Protenix v1 optimization kit.
#
# Keep the devel image: the kit's build of Protenix's fast LayerNorm extension is rebuilt with nvcc
# at run time if its self-test fails.
#
# Build from the directory holding protenix_v1/ and common/:
#     docker build -f protenix_v1/environment/Dockerfile -t protenix_v1-kit:dev .
FROM nvidia/cuda:12.9.1-devel-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    LAYERNORM_TYPE=fast_layernorm \
    CUDA_HOME=/usr/local/cuda

# Wrap kalign to redirect stdin from /dev/null, since it blocks on an open stdin.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y ca-certificates git wget build-essential clang ninja-build kalign && rm -rf /var/lib/apt/lists/* \
 && printf '#!/bin/sh\nexec /usr/bin/kalign "$@" </dev/null\n' > /usr/local/bin/kalign && chmod 755 /usr/local/bin/kalign

RUN wget -q -O /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -a /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

# Install the cu13 wheels in a second pass so the cu12 wheels can't overwrite them.
# Install Protenix with --no-deps, since its torch, triton and cuequivariance pins conflict with
# requirements.lock.
# Build the fast LayerNorm extension with PTX so it also runs on GPUs newer than sm_100.
ARG BUILD_JOBS=0
COPY protenix_v1/environment/requirements.lock /tmp/requirements.lock
COPY protenix_v1/stock/protenix-1.1.0-py3-none-any.whl /tmp/stock/protenix-1.1.0-py3-none-any.whl
RUN J=${BUILD_JOBS:-0}; [ "$J" -gt 0 ] || J=$(nproc --all); echo "build cores: $(nproc --all); build jobs: $J" \
 && export MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J NVCC_THREADS=4 \
 && grep -v -E '^(#|protenix==|torch==|triton==|nvidia-[a-z-]+-cu13==)' /tmp/requirements.lock > /tmp/pass1.txt \
 && grep -E '^(torch==|triton==|nvidia-[a-z-]+-cu13==)' /tmp/requirements.lock > /tmp/pass2.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/pass1.txt \
 && python3.11 -m pip install --no-cache-dir --no-deps -r /tmp/pass2.txt \
 && rm -f /usr/local/lib/python3.11/site-packages/nvidia/__init__.py \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/protenix-1.1.0-py3-none-any.whl \
 && NVCC_APPEND_FLAGS=-gencode=arch=compute_90,code=compute_90 python -c "import protenix.model.layer_norm.layer_norm as m; print('fast LayerNorm extension:', m.fast_layer_norm_cuda_v2.__file__)" \
 && rm -rf /tmp/stock /tmp/pass1.txt /tmp/pass2.txt /tmp/requirements.lock

COPY common/opt_core /kit/common/opt_core
COPY protenix_v1 /kit/protenix_v1
WORKDIR /kit/protenix_v1
RUN bash run.sh install
# Optional prefilled compile caches.
COPY protenix_v1/environment/Dockerfile _jitcach[e]/protenix_v1-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

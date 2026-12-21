# Container image for the Evo 2 kit with pinned libraries.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt
ARG STACK=img_full
# Transformer Engine build jobs, 0 means all cores.
ARG BUILD_JOBS=0

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -aL /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

# Install the pinned packages. Set CC and CXX because this Python defaults to clang, which is not installed.
COPY evo2/environment/ /tmp/environment/
COPY evo2/stock/vtx-1.1.0-py3-none-any.whl evo2/stock/evo2-0.6.0-py3-none-any.whl /tmp/stock/
RUN test -f /tmp/environment/requirements-${STACK}.lock || { echo "no such stack: ${STACK} (evo2/environment/requirements-<stack>.lock: img_full | img_a100)" >&2; exit 2; } \
 && grep -v -E '^(#|evo2==|vtx==|transformer-engine-torch==)' /tmp/environment/requirements-${STACK}.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && { grep -E '^transformer-engine-torch==' /tmp/environment/requirements-${STACK}.lock > /tmp/te.txt || true; } \
 && if [ -s /tmp/te.txt ]; then J=${BUILD_JOBS:-0}; [ "$J" -gt 0 ] || J=$(nproc --all); echo "transformer-engine-torch: compiling with $J parallel jobs ($(nproc --all) cores on this machine)"; \
         export MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J NVTE_BUILD_THREADS_PER_JOB=2; \
         CUDNN_PATH="$(python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/nvidia/cudnn" CC=gcc CXX=g++ NVTE_CUDA_ARCHS=90 \
         python -m pip install --no-cache-dir --no-deps --no-build-isolation -r /tmp/te.txt || exit 1; fi \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/vtx-1.1.0-py3-none-any.whl /tmp/stock/evo2-0.6.0-py3-none-any.whl \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/te.txt /tmp/environment

COPY evo2 /kit/evo2
WORKDIR /kit/evo2
RUN bash run.sh install

# Optional prebuilt compile caches, skipped when no tar is present.
COPY evo2/environment/Dockerfile _jitcach[e]/evo2-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

# Put the cuDNN wheel's libraries first, since Transformer Engine loads cuDNN by library name.
ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.11/site-packages/nvidia/cublas/lib:/usr/local/cuda/lib64

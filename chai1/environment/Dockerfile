# Container image for the Chai-1 optimization kit.
#
# Build from the directory holding chai1/ and common/:
#     docker build -f chai1/environment/Dockerfile -t chai1-kit:dev .
FROM nvidia/cuda:13.0.1-runtime-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# Triton needs gcc and libc headers at run time.
# Wrap kalign so it reads stdin from /dev/null instead of waiting for input.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential kalign && rm -rf /var/lib/apt/lists/* \
 && printf '#!/bin/sh\nexec /usr/bin/kalign "$@" </dev/null\n' > /usr/local/bin/kalign && chmod 755 /usr/local/bin/kalign

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -a /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

# chai_lab declares torch<2.7, so install it without dependencies.
COPY chai1/environment/requirements.lock /tmp/requirements.lock
COPY chai1/stock/chai_lab-0.6.1-py3-none-any.whl /tmp/stock/chai_lab-0.6.1-py3-none-any.whl
RUN grep -v -E '^(#|chai_lab==)' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/chai_lab-0.6.1-py3-none-any.whl \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/requirements.lock

# Headers and static runtime for compiling AOTInductor's C++ launcher.
RUN apt-get update && apt-get install -y --no-install-recommends cuda-cudart-dev-13-0 cuda-crt-13-0 && rm -rf /var/lib/apt/lists/* \
 && ls /usr/local/cuda-13.0/include/cuda.h /usr/local/cuda-13.0/include/cuda_runtime.h /usr/local/cuda-13.0/include/crt/host_config.h /usr/local/cuda-13.0/lib64/libcudart_static.a /usr/local/cuda-13.0/lib64/stubs/libcuda.so
ENV CUDA_HOME=/usr/local/cuda-13.0

COPY common/opt_core /kit/common/opt_core
COPY chai1 /kit/chai1
WORKDIR /kit/chai1
RUN bash run.sh install

# Optional prebuilt compile caches. The build is unchanged when no tar is present.
COPY chai1/environment/Dockerfile _jitcach[e]/chai1-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

ENV PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    CFLAGS=-g0

# Container image for the RFdiffusion-1 optimization kit.
#
# Build from the directory holding rfdiffusion1/ and common/:
#     docker build -f rfdiffusion1/environment/Dockerfile -t rfdiffusion1-kit:dev .
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# Triton needs gcc and libc headers at run time to build the `fast` mode kernels.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -a /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V && echo "build machine cores: $(nproc --all)"

COPY rfdiffusion1/environment/requirements.lock /tmp/requirements.lock
RUN python -m pip install --no-cache-dir --no-deps -r /tmp/requirements.lock && rm -f /tmp/requirements.lock

# Pin setuptools for reproducible builds of upstream and the kit.
RUN printf 'setuptools==84.0.0\n' > /usr/local/share/pip-build-constraints.txt

# Install upstream RFdiffusion. Only root may write its schedule cache.
COPY rfdiffusion1/stock/rfdiffusion-86507b65.tar.gz /tmp/stock/rfdiffusion-86507b65.tar.gz
RUN mkdir -p /opt && tar -xzf /tmp/stock/rfdiffusion-86507b65.tar.gz -C /opt && mv /opt/rfdiffusion-86507b65 /opt/rfd && rm -rf /tmp/stock \
 && export PIP_CONSTRAINT=/usr/local/share/pip-build-constraints.txt \
 && python3.11 -m pip install --no-cache-dir --no-deps /opt/rfd/env/SE3Transformer \
 && python3.11 -m pip install --no-cache-dir --no-deps -e /opt/rfd \
 && mkdir -m 755 /opt/rfd/schedules

# Upstream parses this file when inference.input_pdb is unset, and the archive omits it.
RUN mkdir -p /opt/rfd/examples/input_pdbs && echo 'ATOM      1  CA  GLY Z   1       0.000   0.000   0.000' > /opt/rfd/examples/input_pdbs/1qys.pdb

COPY common/opt_core /kit/common/opt_core
COPY common/mps_packing /kit/common/mps_packing
COPY rfdiffusion1 /kit/rfdiffusion1
WORKDIR /kit/rfdiffusion1
RUN PIP_CONSTRAINT=/usr/local/share/pip-build-constraints.txt bash run.sh install

# Unpack prefilled compile caches, if any are present.
COPY rfdiffusion1/environment/Dockerfile _jitcach[e]/rfdiffusion1-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

# Use gcc because the Python build records clang as its compiler, and the image has no clang.
ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    CC=gcc \
    CXX=g++

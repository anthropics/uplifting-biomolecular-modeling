# Container image for the PXDesign kit, without weights.
# Build from the directory holding pxdesign/ and common/:
#     docker build -f pxdesign/environment/Dockerfile -t pxdesign-kit:dev .
FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl git build-essential \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -a /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
RUN python -m pip config --global set global.cert /etc/ssl/certs/ca-certificates.crt

ENV PYTHONHASHSEED=0 CFLAGS=-g0

# Install exactly the pinned packages, and remove two font files the kit does not use.
COPY pxdesign/environment/requirements.lock /tmp/requirements.lock
RUN grep -v '^#' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps --src /opt -r /tmp/stack.txt \
 && rm /tmp/stack.txt /tmp/requirements.lock \
 && rm -rf /opt/pxdesign/.git \
 && rm /opt/pxdesign/pxdesign/pxd_server/Helvetica-Regular.ttf /opt/pxdesign/pxdesign/pxd_server/TimesNewRoman.ttf

# Compile the LayerNorm CUDA extension at build time by importing protenix/model/layer_norm/layer_norm.py.
# Protenix cannot compile it at first use on a read-only image, such as under Apptainer.
ARG BUILD_JOBS=0
RUN J=${BUILD_JOBS:-0}; [ "$J" -gt 0 ] || J=$(nproc --all); echo "compiling the LayerNorm CUDA extension: $J jobs on $(nproc --all) cores" \
 && MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J NVCC_THREADS=4 \
    python -c "import os, protenix.model.layer_norm.layer_norm as m; p = os.path.join(os.path.dirname(m.__file__), 'fastfold_layer_norm_cuda.so'); assert os.path.isfile(p), p; print('compiled', p)"

COPY common/opt_core /kit/common/opt_core
COPY pxdesign /kit/pxdesign
WORKDIR /kit/pxdesign
RUN bash run.sh install

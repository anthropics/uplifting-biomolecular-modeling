# Container image for the ESM C optimization kit and its pinned dependencies.
# Build from the directory that contains esmc/:
#     docker build -f esmc/environment/Dockerfile -t esmc-kit:dev .
FROM nvidia/cuda:13.0.1-runtime-ubuntu24.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# LD_LIBRARY_PATH puts pip's CUDA libraries before the base image's, since Transformer Engine needs their newer cuBLAS.
ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib:/usr/local/cuda/lib64
# Load weights from the local snapshot without contacting the Hub.
ENV HF_HUB_OFFLINE=1

# Triton needs gcc at run time, and the Python installed below builds C extensions with clang.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl git build-essential clang \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/astral-sh/python-build-standalone/releases/download/20240107/cpython-3.12.1+20240107-x86_64_v3-unknown-linux-gnu-install_only.tar.gz" \
 && echo "a7bcc6c9f66dbd47ea99615f30f101c5d2dd0084ca333d2f7336e64050951338  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -RL --preserve=mode,timestamps /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

# Pin setuptools for pip's isolated source builds. BUILD_JOBS=0 uses all cores.
ARG BUILD_JOBS=0
COPY esmc/environment/requirements.lock /tmp/requirements.lock
RUN J=${BUILD_JOBS:-0}; [ "$J" -gt 0 ] || J=$(nproc --all); export MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J; echo "build jobs: $J (cores: $(nproc --all))" \
 && echo "setuptools==84.0.0" > /tmp/build-constraints.txt \
 && PIP_CONSTRAINT=/tmp/build-constraints.txt python -m pip install --no-cache-dir --no-deps -r /tmp/requirements.lock \
 && rm -f /tmp/build-constraints.txt /tmp/requirements.lock

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends cuda-nvcc-13-0 ninja-build \
 && rm -rf /var/lib/apt/lists/* && /usr/local/cuda/bin/nvcc --version | tail -1

COPY esmc /kit/esmc
WORKDIR /kit/esmc
RUN bash run.sh install
# Unpack prebuilt compile caches if the build context has any.
COPY esmc/environment/Dockerfile _jitcach[e]/esmc-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

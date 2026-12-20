# Container image for the ColabDesign optimization kit.
#
# AlphaFold parameters are not included, but the upstream ColabDesign package ships its ProteinMPNN
# weight files (MIT) — see THIRD_PARTY_NOTICES.md.
#
# Build from the directory holding colabdesign/ and common/:
#     docker build -f colabdesign/environment/Dockerfile -t colabdesign-kit:dev .
FROM mambaorg/micromamba:2.1.1
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

USER root
RUN apt-get update && apt-get install -y --no-install-recommends build-essential ca-certificates git wget bzip2 && rm -rf /var/lib/apt/lists/*

COPY colabdesign/environment/conda-linux-64.lock /tmp/conda-linux-64.lock
RUN micromamba install -y -n base -f /tmp/conda-linux-64.lock \
 && micromamba clean -a -y && rm -f /tmp/conda-linux-64.lock
ARG MAMBA_DOCKERFILE_ACTIVATE=1

ENV PATH=/opt/conda/bin:/opt/conda/condabin:${PATH} \
    LD_LIBRARY_PATH=/opt/conda/lib \
    PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    CFLAGS=-g0 \
    LANG=C.UTF-8 \
    LC_ALL=C.UTF-8 \
    MAMBA_DOCKERFILE_ACTIVATE=1

# BUILD_JOBS sets compile parallelism, and 0 means all cores.
# Keep --no-deps so pip does not replace the dependencies installed by conda.
# The links make jax use pip's newer cuBLAS.
ARG BUILD_JOBS=0
COPY colabdesign/environment/requirements.lock /tmp/requirements.lock
RUN J=${BUILD_JOBS:-0}; [ "$J" -gt 0 ] || J=$(nproc --all); export MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J; echo "build cores: $(nproc --all), jobs: $J" \
 && python -m pip config --site set global.use-deprecated legacy-certs \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/requirements.lock \
 && python -m pip install --no-cache-dir --no-deps nvidia-cublas-cu12==12.9.3.13 \
 && for name in libcublas.so.12 libcublasLt.so.12; do \
      ln -sf /opt/conda/lib/python3.10/site-packages/nvidia/cublas/lib/$name "$(realpath /opt/conda/lib/$name)" || exit; \
    done \
 && rm -f /tmp/requirements.lock

# `run.sh install` fetches the DSSP executable, so it needs network access.
COPY common/opt_core /kit/common/opt_core
COPY colabdesign /kit/colabdesign
WORKDIR /kit/colabdesign
RUN bash run.sh install

# Optional prebuilt compile caches. Copying the Dockerfile and using bracket globs lets COPY succeed
# when no tar is present.
COPY colabdesign/environment/Dockerfile _jitcach[e]/colabdesign-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

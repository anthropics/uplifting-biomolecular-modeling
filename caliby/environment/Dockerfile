# Container image for the Caliby optimization kit. Build from the directory holding caliby/ and common/:
#     docker build -f caliby/environment/Dockerfile -t caliby-kit:dev .
# The host needs an NVIDIA driver for CUDA 12.4 (550 or newer) and the NVIDIA Container Toolkit.
FROM python:3.12.10-slim-bookworm
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt PIP_USE_DEPRECATED=legacy-certs

# Triton needs gcc at run time to build its kernel launcher, so keep this in the final image.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates build-essential && rm -rf /var/lib/apt/lists/*

# Keep Hugging Face offline and wandb disabled so nothing is fetched or reported at run time.
ENV PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    CFLAGS=-g0 \
    HF_HUB_OFFLINE=1 \
    WANDB_MODE=disabled \
    PDB_MIRROR_PATH="" \
    CCD_MIRROR_PATH=""

# Install pinned dependencies, then upstream packages from bundled archives.
COPY caliby/environment/requirements.lock /tmp/requirements.lock
COPY caliby/stock/caliby-41d31560.tar.gz caliby/stock/atomworks-caliby-ea2c998a.tar.gz caliby/stock/protpardelle-1c-7962da09.tar.gz /tmp/stock/
RUN grep -E '^(pip|setuptools|wheel)==' /tmp/requirements.lock > /tmp/installers.txt \
 && grep -v -E '^#|^(pip|setuptools|wheel)==| @ git\+' /tmp/requirements.lock > /tmp/stack.txt \
 && python3.12 -m pip install --no-cache-dir --no-deps -r /tmp/installers.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/atomworks-caliby-ea2c998a.tar.gz /tmp/stock/protpardelle-1c-7962da09.tar.gz /tmp/stock/caliby-41d31560.tar.gz \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/installers.txt /tmp/requirements.lock

COPY common/opt_core /kit/common/opt_core
COPY caliby /kit/caliby
WORKDIR /kit/caliby
RUN bash run.sh install
# Optional prebuilt compile caches. The glob lets the build succeed without them.
COPY caliby/environment/Dockerfile _jitcach[e]/caliby-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

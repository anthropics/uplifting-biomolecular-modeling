# Flashzoi kit image. CUDA comes from pinned pip wheels rather than the base image.
FROM python:3.11.12-slim-bookworm
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# Triton needs gcc at run time.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential && rm -rf /var/lib/apt/lists/*

# Install the fully resolved lock with --no-deps, then upstream borzoi-pytorch from the bundled wheel.
COPY flashzoi/environment/requirements.lock /tmp/requirements.lock
COPY flashzoi/stock/borzoi_pytorch-0.5.1-py3-none-any.whl /tmp/stock/borzoi_pytorch-0.5.1-py3-none-any.whl
RUN grep -E '^(pip|wheel|uv)==' /tmp/requirements.lock > /tmp/tools.txt \
 && python3.11 -m pip install --no-cache-dir --no-deps -r /tmp/tools.txt \
 && python -m pip config --site set global.use-deprecated legacy-certs \
 && grep -v -E '^(#|borzoi-pytorch==)' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/borzoi_pytorch-0.5.1-py3-none-any.whl \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/tools.txt /tmp/requirements.lock

COPY flashzoi /kit/flashzoi
WORKDIR /kit/flashzoi
RUN bash run.sh install
# Optional prebuilt compile caches.
COPY flashzoi/environment/Dockerfile _jitcach[e]/flashzoi-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

ENV PYTHONHASHSEED=0 \
    HF_HUB_OFFLINE=1 \
    CFLAGS=-g0

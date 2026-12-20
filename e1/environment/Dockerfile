# Container image for the E1 optimization kit.
#
# Build from the directory holding e1/:
#     docker build -f e1/environment/Dockerfile -t e1-kit:dev .
FROM python:3.12.10-slim-bookworm
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt PIP_USE_DEPRECATED=legacy-certs

# Triton and torch.compile need this C toolchain at run time.
RUN echo "build host: $(nproc --all) cores" && apt-get update && apt-get install -y --no-install-recommends build-essential git ca-certificates && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    USE_FLASH_ATTN=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    DISABLE_TELEMETRY=1 \
    KERNELS_CACHE=/opt/kernels_cache

COPY e1/environment/requirements.lock /tmp/requirements.lock
RUN python3.12 -m pip install --no-cache-dir "$(grep -E '^pip==' /tmp/requirements.lock)" \
 && echo 'hatchling==1.32.0' > /tmp/build-constraints.txt \
 && PIP_CONSTRAINT=/tmp/build-constraints.txt python3.12 -m pip install --no-cache-dir --no-deps -r /tmp/requirements.lock \
 && rm -f /tmp/requirements.lock /tmp/build-constraints.txt

COPY e1 /kit/e1
WORKDIR /kit/e1
RUN bash run.sh install \
 && python -m e1_opt.weights --kernels-cache "$KERNELS_CACHE"

# Optional prefilled compile caches. The build is unchanged when no tar is present.
COPY e1/environment/Dockerfile _jitcach[e]/e1-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

# Use the installed weights without contacting the Hub.
ENV HF_HUB_OFFLINE=1

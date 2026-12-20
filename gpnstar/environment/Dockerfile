# Container image for the GPN-Star optimization kit.
#
# Build from the directory holding gpnstar/ and common/:
#     docker build -f gpnstar/environment/Dockerfile -t gpnstar-kit:dev .
FROM python:3.13.15-slim-bookworm@sha256:ed86c82274b3c69b52fb5820f358f0bd7df0b603332063cb5c6e32bd220c3e6e
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt PIP_USE_DEPRECATED=legacy-certs

ENV PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1 \
    DISABLE_TELEMETRY=1

# Upstream's `--torch-compile` flag needs a C compiler at run time.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

# Install the upstream archive separately, since its relative path in requirements.lock doesn't resolve here.
COPY gpnstar/environment/requirements.lock /tmp/requirements.lock
COPY gpnstar/stock/gpn-6f28c81b.tar.gz /tmp/stock/gpn-6f28c81b.tar.gz
RUN python3.13 -m pip install --no-cache-dir "$(grep -E '^pip==' /tmp/requirements.lock)" \
 && grep -v -E '^(#|pip==|[.]/gpnstar/stock/)' /tmp/requirements.lock > /tmp/stack.txt \
 && python3.13 -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && echo 'hatchling==1.32.0' > /tmp/build-constraints.txt \
 && PIP_BUILD_CONSTRAINT=/tmp/build-constraints.txt python3.13 -m pip install --no-cache-dir --no-deps /tmp/stock/gpn-6f28c81b.tar.gz \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/requirements.lock /tmp/build-constraints.txt

COPY common/opt_core /kit/common/opt_core
COPY gpnstar /kit/gpnstar
WORKDIR /kit/gpnstar
RUN bash run.sh install

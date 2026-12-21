# Container image for the OpenDDE optimization kit.
#
# Uses the CUDA devel image because kernels and extensions compile at run time.
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# Install build tools, hmmer, kalign and the libraries RDKit needs for drawing.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      build-essential ca-certificates curl git hmmer kalign=1:3.3.5-1 libglib2.0-0 libgl1 libxrender1 pkg-config tzdata \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -aL /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

# The lock file lists every dependency, so install with --no-deps.
COPY opendde/environment/requirements.lock /tmp/requirements.lock
COPY opendde/stock/opendde-1.1.1-py3-none-any.whl /tmp/stock/opendde-1.1.1-py3-none-any.whl
RUN echo "installing the required packages (build host: $(nproc --all) cores; nothing is compiled)" \
 && grep -v -E '^(#|opendde==)' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/opendde-1.1.1-py3-none-any.whl \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/requirements.lock

COPY common/opt_core /kit/common/opt_core
COPY opendde /kit/opendde
WORKDIR /kit/opendde
RUN bash run.sh install

# Optional prebuilt compile caches.
COPY opendde/environment/Dockerfile _jitcach[e]/opendde-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

ENV PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CFLAGS=-g0

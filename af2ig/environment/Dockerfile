# Container image for the AF2 initial guess kit.
# Build from the directory holding af2ig/ and common/:
#     docker build -f af2ig/environment/Dockerfile -t af2ig-kit:dev .
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential patch && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -a /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

# The lock pins every package, so install with --no-deps.
COPY af2ig/environment/requirements.lock /tmp/requirements.lock
RUN echo "build host: $(nproc --all) cores" \
 && grep -v -E '^#' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && rm -f /tmp/stack.txt /tmp/requirements.lock

COPY common/opt_core /kit/common/opt_core
COPY af2ig /kit/af2ig
WORKDIR /kit/af2ig
RUN bash run.sh install

COPY af2ig/environment/Dockerfile _jitcach[e]/af2ig-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

# Weights are not included. Set AF2_PARAMS at run time.
ENV PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    CFLAGS=-g0 \
    AF2IG_DIR=/kit/af2ig/dl_binder_design/af2_initial_guess

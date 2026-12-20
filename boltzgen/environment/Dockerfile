# Container image for the BoltzGen optimization kit, without weights.
#
# Build from the directory containing boltzgen/ and common/:
#     docker build -f boltzgen/environment/Dockerfile -t boltzgen-kit:dev .
FROM nvidia/cuda:13.0.1-base-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# Triton needs a C compiler at run time.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -a /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

# Install pinned dependencies from requirements.lock, then upstream BoltzGen.
COPY boltzgen/environment/requirements.lock /tmp/requirements.lock
COPY boltzgen/stock/boltzgen-0.3.2-py3-none-any.whl /tmp/stock/boltzgen-0.3.2-py3-none-any.whl
RUN echo "build cores: $(nproc --all)" && grep -E '^(pip|setuptools|wheel)==' /tmp/requirements.lock | xargs python -m pip install --no-cache-dir --no-deps \
 && python -m pip config --site set global.use-deprecated legacy-certs \
 && grep -v -E '^(#|boltzgen==)' /tmp/requirements.lock > /tmp/stack.txt && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/boltzgen-0.3.2-py3-none-any.whl \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/requirements.lock

COPY common/opt_core /kit/common/opt_core
COPY boltzgen /kit/boltzgen
WORKDIR /kit/boltzgen
RUN bash run.sh install
# Copy prebuilt JIT caches, if any.
COPY boltzgen/environment/Dockerfile _jitcach[e]/boltzgen-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

ENV PYTHONHASHSEED=0 CFLAGS=-g0

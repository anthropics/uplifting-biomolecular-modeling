# Container image for the ColabFold optimization kit.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

# ColabFold's template search needs hhsuite and kalign.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl hhsuite kalign && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -RL --preserve=mode,timestamps /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
RUN python -m pip config --global set global.cert /etc/ssl/certs/ca-certificates.crt

# The lock is complete, so skip dependency resolution.
COPY colabfold/environment/requirements.lock /tmp/requirements.lock
COPY colabfold/stock/*.whl /tmp/stock/
RUN grep -v -E '^(#|colabfold==|alphafold-colabfold==)' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/*.whl \
 && python -m pip check && rm -rf /tmp/stock /tmp/stack.txt /tmp/requirements.lock

COPY common/opt_core /kit/common/opt_core
COPY colabfold /kit/colabfold
WORKDIR /kit/colabfold
RUN bash run.sh install

# Optional prebuilt compile caches, if a tar is present.
COPY colabfold/environment/Dockerfile _jitcach[e]/colabfold-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

# ColabFold enables unified memory and a 4.0 memory fraction when these are unset.
# Runs can stall with those settings.
ENV JAX_PLATFORMS=cuda \
    JAX_COMPILATION_CACHE_DIR=/root/.cache/jax \
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 \
    TF_FORCE_UNIFIED_MEMORY=0 \
    PYTHONHASHSEED=0 \
    CFLAGS=-g0

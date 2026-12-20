# Container image for the mosaic optimization kit and its pinned dependencies.
#
# No Boltz-2 or AlphaFold weights are included, but the upstream mosaic package installed here ships
# its own small ProteinMPNN/AbMPNN weight files — see THIRD_PARTY_NOTICES.md.
#
# Build from the directory holding mosaic/ and common/:
#     docker build -f mosaic/environment/Dockerfile -t mosaic-kit:dev .
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git build-essential && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20240107/cpython-3.12.1+20240107-x86_64_v3-unknown-linux-gnu-install_only.tar.gz" \
 && echo "a7bcc6c9f66dbd47ea99615f30f101c5d2dd0084ca333d2f7336e64050951338  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -a /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

COPY mosaic/environment/requirements.lock /tmp/requirements.lock
RUN /usr/local/bin/python3 -m venv /kit/venv \
 && /kit/venv/bin/python -m pip install --no-cache-dir $(grep -E '^(pip|setuptools|wheel)==' /tmp/requirements.lock) \
 && /kit/venv/bin/python -m pip config --site set global.use-deprecated legacy-certs \
 && /kit/venv/bin/python -m pip install --no-cache-dir --no-deps -r /tmp/requirements.lock \
 && /kit/venv/bin/python -m pip freeze > /kit/venv/pip_freeze_built.txt && rm -f /tmp/requirements.lock \
 && echo "the pinned stack is installed; nothing in this image is compiled ($(nproc --all) cores visible to the build)"
ENV PATH=/kit/venv/bin:$PATH

COPY common/opt_core /kit/common/opt_core
COPY mosaic /kit/mosaic
WORKDIR /kit/mosaic
RUN bash run.sh install

# Optional prefilled compile caches.
COPY mosaic/environment/Dockerfile _jitcach[e]/mosaic-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    LD_LIBRARY_PATH=/usr/local/nvidia/lib:/usr/local/nvidia/lib64

# Container image for the ProteinMPNN optimization kit.
#
# The image does not contain a ProteinMPNN checkout or weights. Mount a clone at /opt/ProteinMPNN.
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04

ENV PYTHONHASHSEED=0

# Triton needs gcc at run time, and `run.sh install --weights` needs git to clone ProteinMPNN.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git build-essential && rm -rf /var/lib/apt/lists/*

# Python 3.11.5 from python-build-standalone.
RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -RL /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

COPY proteinmpnn/environment /tmp/environment
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
RUN cp /etc/ssl/certs/ca-certificates.crt "$(python -m pip._vendor.certifi)"
RUN python -m pip install --no-cache-dir --no-deps -r /tmp/environment/requirements-mpnn.lock && rm -rf /tmp/environment

COPY common/opt_core /kit/common/opt_core
COPY proteinmpnn /kit/proteinmpnn
WORKDIR /kit/proteinmpnn
RUN python -m pip install --no-cache-dir -e /kit/common/opt_core -e /kit/proteinmpnn/opt && python -c "from proteinmpnn_opt import core_gate; core_gate()"

# Optional pre-filled compile caches. The build works without them.
COPY proteinmpnn/environment/Dockerfile _jitcach[e]/proteinmpnn-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

# Mount the ProteinMPNN clone and weights here.
ENV MPNN_DIR=/opt/ProteinMPNN

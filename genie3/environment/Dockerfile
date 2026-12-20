# Container image for the Genie 3 kit and its pinned Python dependencies.
#
# Weights are not included. Build from the directory holding genie3/ and common/:
#     docker build -f genie3/environment/Dockerfile -t genie3-kit:dev .
#
# Keep build-essential, because Triton compiles the `fast` mode's fused kernel at first use.
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git build-essential && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.10.13+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "ba512bcca3ac6cb6d834f496cd0a66416f0a53ff20b05c4794fa82ece185b85a  /tmp/python.tar.gz" | sha256sum -c - \
 && mkdir /tmp/py && tar -xzf /tmp/python.tar.gz -C /tmp/py && cp -RL /tmp/py/python/. /usr/local/ && rm -rf /tmp/py /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python3 -V

RUN /usr/local/bin/python3 -m venv /opt/venv_g3
ENV PATH=/opt/venv_g3/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

COPY genie3/environment/requirements.lock /tmp/requirements.lock
RUN python -m pip install --no-cache-dir "$(grep '^pip==' /tmp/requirements.lock)" \
 && python -m pip config --site set global.use-deprecated legacy-certs \
 && grep -v -E '^(#|-e )' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps --no-build-isolation --src /opt $(grep '^-e ' /tmp/requirements.lock) \
 && python -m pip check \
 && git -C /opt/genie3 log -1 --format='genie3 checkout %H' && rm -rf /opt/genie3/.git \
 && rm -f /tmp/stack.txt /tmp/requirements.lock

COPY common/opt_core /kit/common/opt_core
COPY genie3 /kit/genie3
WORKDIR /kit/genie3
ENV GENIE3_ROOT=/opt/genie3
RUN bash run.sh install
# Unpack optional prebuilt compile caches. Copying the Dockerfile keeps COPY from failing without them.
COPY genie3/environment/Dockerfile _jitcach[e]/genie3-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0

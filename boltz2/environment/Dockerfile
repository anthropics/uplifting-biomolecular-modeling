# Boltz-2 optimization kit image.
#
# The host needs an NVIDIA driver that supports CUDA 13.0, version 580 or newer.
#
# Build from the directory holding boltz2/ and common/:
#     docker build -f boltz2/environment/Dockerfile -t boltz2-kit:dev .
FROM python:3.11.12-slim-bookworm
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# Triton needs a C compiler at run time.
RUN apt-get update && apt-get install -y ca-certificates build-essential gfortran && rm -rf /var/lib/apt/lists/*

# Install the pinned dependencies, then upstream Boltz from the bundled wheel.
COPY boltz2/environment/requirements.lock /tmp/requirements.lock
COPY boltz2/stock/boltz-2.2.1-py3-none-any.whl /tmp/stock/boltz-2.2.1-py3-none-any.whl
RUN grep -E '^(pip|wheel)==' /tmp/requirements.lock > /tmp/pip.txt && python3.11 -m pip install --no-cache-dir --no-deps -r /tmp/pip.txt \
 && python -m pip config --site set global.use-deprecated legacy-certs \
 && printf 'setuptools==82.0.1\n' > /tmp/build-constraints.txt \
 && grep -v -E '^(#|pip==|wheel==|boltz==)' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps --build-constraint /tmp/build-constraints.txt -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/boltz-2.2.1-py3-none-any.whl \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/pip.txt /tmp/build-constraints.txt /tmp/requirements.lock

COPY common/opt_core /kit/common/opt_core
COPY boltz2 /kit/boltz2
WORKDIR /kit/boltz2
RUN bash run.sh install

# Optional prebuilt compile caches. The build works without them.
COPY boltz2/environment/Dockerfile _jitcach[e]/boltz2-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

# LD_LIBRARY_PATH lets compiled extensions without their own RPATH find the CUDA 13 libraries.
ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    LD_LIBRARY_PATH=/usr/local/lib/python3.11/site-packages/nvidia/cu13/lib

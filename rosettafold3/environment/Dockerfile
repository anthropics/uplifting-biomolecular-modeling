# Container image for the RoseTTAFold3 kit.
#
# The host needs an NVIDIA driver that supports CUDA 13.0 (580 or newer).
#
# Build from the directory holding rosettafold3/ and common/:
#     docker build -f rosettafold3/environment/Dockerfile -t rosettafold3-kit:dev .
FROM nvidia/cuda:12.6.3-runtime-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# Triton needs gcc and libc headers at run time to build kernels.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates wget git build-essential && rm -rf /var/lib/apt/lists/*

RUN wget -q -O /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20240107/cpython-3.12.1+20240107-x86_64_v3-unknown-linux-gnu-install_only.tar.gz" \
 && echo "a7bcc6c9f66dbd47ea99615f30f101c5d2dd0084ca333d2f7336e64050951338  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -a /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

# Reinstall cu13 cuDNN and NCCL last, since the cu12 wheels install into the same directories.
COPY rosettafold3/environment/requirements.lock /tmp/requirements.lock
RUN echo "build cores: $(nproc --all)" && grep -v -E '^#' /tmp/requirements.lock > /tmp/stack.txt \
 && printf 'hatchling==1.31.0\nhatch-vcs==0.4.0\n' > /tmp/build-pins.txt \
 && PIP_CONSTRAINT=/tmp/build-pins.txt python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps --force-reinstall nvidia-cudnn-cu13==9.20.0.48 nvidia-nccl-cu13==2.29.7 \
 && rm -f /tmp/stack.txt /tmp/build-pins.txt /tmp/requirements.lock

# Install the kit into a venv, keeping /usr/local unpatched for `--mode off`.
COPY common/opt_core /kit/common/opt_core
COPY rosettafold3 /kit/rosettafold3
WORKDIR /kit/rosettafold3
RUN bash run.sh install --make-venv
# Unpack prebuilt compile caches, if there are any.
COPY rosettafold3/environment/Dockerfile _jitcach[e]/rosettafold3-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0
ENV ROSETTAFOLD3_OPT_STOCK_PYTHON=/usr/local/bin/python

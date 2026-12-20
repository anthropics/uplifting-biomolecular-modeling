# Container image for the ProGen2 optimization kit. Weights are not included, so mount them and set
# PROGEN2_WEIGHTS at run time.
#
#     docker build -f progen2/environment/Dockerfile -t progen2-kit:dev .
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

RUN echo "build host: $(nproc --all) cores" && apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/uv.tar.gz "https://github.com/astral-sh/uv/releases/download/0.8.13/uv-x86_64-unknown-linux-gnu.tar.gz" \
 && echo "8ca3db7b2a3199171cfc0870be1f819cb853ddcec29a5fa28dae30278922b7ba  /tmp/uv.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/uv.tar.gz -C /tmp && install -m 0755 /tmp/uv-x86_64-unknown-linux-gnu/uv /usr/local/bin/uv \
 && UV_PYTHON_INSTALL_DIR=/opt/python UV_PYTHON_BIN_DIR=/tmp/uv-bin UV_CACHE_DIR=/tmp/uv-cache uv python install 3.12 \
 && UV_PYTHON_INSTALL_DIR=/opt/python UV_CACHE_DIR=/tmp/uv-cache uv venv /opt/venv --python 3.12 --python-preference only-managed \
 && rm -rf /tmp/uv.tar.gz /tmp/uv-x86_64-unknown-linux-gnu /tmp/uv-bin /tmp/uv-cache /usr/local/bin/uv && /opt/venv/bin/python -V
ENV PATH="/opt/venv/bin:${PATH}"

# The lock file is complete, so install with --no-deps.
COPY progen2/environment/requirements.lock /tmp/requirements.lock
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt PIP_USE_DEPRECATED=legacy-certs
RUN python -m ensurepip --default-pip >/dev/null && grep -E '^pip==' /tmp/requirements.lock > /tmp/pip.lock \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/pip.lock \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/requirements.lock \
 && rm -f /tmp/requirements.lock /tmp/pip.lock

COPY progen2 /kit/progen2
WORKDIR /kit/progen2
RUN bash run.sh install

ENV PYTHONHASHSEED=0 \
    PYTHONDONTWRITEBYTECODE=1 \
    CFLAGS=-g0 \
    TOKENIZERS_PARALLELISM=false \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64

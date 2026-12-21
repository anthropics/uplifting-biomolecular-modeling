# Container image for the Enformer kit and its pinned dependencies.
#
# The host GPU driver must support CUDA 13.0, which means driver 580 or newer.
#
# Download the weights before running, as the image sets HF_HUB_OFFLINE=1.
#
# Build from the repository root:
#     docker build -f enformer/environment/Dockerfile -t enformer-kit:dev .
FROM python:3.11.12-slim-bookworm
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# Triton builds launchers with gcc at run time.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates build-essential && rm -rf /var/lib/apt/lists/*

COPY enformer/environment/requirements.lock /tmp/requirements.lock
RUN grep -E '^(pip|wheel|uv)==' /tmp/requirements.lock > /tmp/tools.txt \
 && python3.11 -m pip install --no-cache-dir --no-deps -r /tmp/tools.txt \
 && python -m pip config --site set global.use-deprecated legacy-certs

COPY enformer/stock/enformer_pytorch-0.8.12-py3-none-any.whl /tmp/stock/enformer_pytorch-0.8.12-py3-none-any.whl
RUN grep -v -E '^(#|(pip|wheel|uv|enformer-pytorch)==|nvidia-cudnn-frontend @ )' /tmp/requirements.lock > /tmp/stack.txt \
 && grep -E '^nvidia-cudnn-frontend @ ' /tmp/requirements.lock > /tmp/named.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/enformer_pytorch-0.8.12-py3-none-any.whl -r /tmp/named.txt \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/named.txt /tmp/tools.txt /tmp/requirements.lock

COPY enformer /kit/enformer
WORKDIR /kit/enformer
RUN bash run.sh install

ENV PYTHONHASHSEED=0 \
    HF_HUB_OFFLINE=1 \
    CFLAGS=-g0

# Container image for the Enformer kit: Python 3.11 with pinned TensorFlow dependencies.
#
# The host driver must support CUDA 12.3.
#
# Build from the repository root:
#     docker build -f enformer_deepmind/environment/Dockerfile -t enformer-deepmind-kit:dev .
FROM python:3.11.12-slim-bookworm
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates && rm -rf /var/lib/apt/lists/*

COPY enformer_deepmind/environment/requirements.lock /tmp/requirements.lock
RUN grep -E '^(pip|wheel|setuptools)==' /tmp/requirements.lock > /tmp/tools.txt \
 && python3.11 -m pip install --no-cache-dir --no-deps -r /tmp/tools.txt \
 && python -m pip config --site set global.use-deprecated legacy-certs \
 && grep -v -E '^(#|(pip|wheel|setuptools)==)' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && rm -f /tmp/stack.txt /tmp/tools.txt /tmp/requirements.lock

# Install the kit.
COPY enformer_deepmind /kit/enformer_deepmind
WORKDIR /kit/enformer_deepmind
RUN bash run.sh install

ENV PYTHONHASHSEED=0 \
    TF_CPP_MIN_LOG_LEVEL=1

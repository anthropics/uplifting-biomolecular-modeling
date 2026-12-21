# Container image for the ESM-IF1 optimization kit. Weights are not included.
#
# Build from the directory containing esm_if1/ and common/:
#     docker build -f esm_if1/environment/Dockerfile -t esm_if1-kit:dev .
FROM nvidia/cuda:12.1.1-runtime-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential && rm -rf /var/lib/apt/lists/* \
 && echo "build cores: $(nproc --all)"

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -a /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

# Install the locked requirements with --no-deps, then fair-esm from its bundled archive.
COPY esm_if1/environment/requirements.lock /tmp/requirements.lock
COPY esm_if1/stock/fair-esm-2b369911.tar.gz /tmp/stock/fair-esm-2b369911.tar.gz
RUN grep -v -E '^(#|fair-esm @)' /tmp/requirements.lock > /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && python -m pip install --no-cache-dir --no-deps /tmp/stock/fair-esm-2b369911.tar.gz \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/requirements.lock

COPY common/opt_core /kit/common/opt_core
COPY esm_if1 /kit/esm_if1
WORKDIR /kit/esm_if1
RUN bash run.sh install && python -I stock/check_pins.py

ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0

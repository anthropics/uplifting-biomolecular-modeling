# Container image for the Borzoi optimization kit.
# BORZOI_DIR, PATH and PYTHONPATH are set as in upstream's env_vars.sh.
# Build from the repository root:
#     docker build -f borzoi/environment/Dockerfile -t borzoi-kit:dev .
FROM python:3.10.17-slim-bookworm
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    TF_CPP_MIN_LOG_LEVEL=1

RUN apt-get update && apt-get install -y ca-certificates bedtools build-essential gfortran git libbz2-dev libcurl4-openssl-dev liblzma-dev libssl-dev zlib1g-dev \
 && rm -rf /var/lib/apt/lists/*

# Install pinned dependencies, using setuptools 84.0.0 for isolated builds.
COPY borzoi/environment/requirements.lock /tmp/requirements.lock
RUN echo "build machine: $(nproc --all) cores" \
 && grep -E '^pip==' /tmp/requirements.lock | xargs python -m pip install --no-cache-dir --no-deps \
 && python -m pip config --site set global.use-deprecated legacy-certs \
 && echo 'setuptools==84.0.0' > /tmp/build-constraints.txt \
 && grep -v -E '^(#|-e |setuptools==)' /tmp/requirements.lock > /tmp/stack.txt \
 && PIP_CONSTRAINT=/tmp/build-constraints.txt python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && grep -E '^setuptools==' /tmp/requirements.lock | xargs python -m pip install --no-cache-dir --no-deps \
 && rm -f /tmp/stack.txt /tmp/requirements.lock

# Install upstream code and make its scripts executable, as upstream runs them from PATH.
COPY borzoi/stock/baskerville-544073b.tar.gz borzoi/stock/borzoi-5c93582.tar.gz /tmp/stock/
RUN mkdir -p /opt/baskerville /opt/borzoi \
 && tar -xzf /tmp/stock/baskerville-544073b.tar.gz -C /opt/baskerville --strip-components=1 \
 && tar -xzf /tmp/stock/borzoi-5c93582.tar.gz -C /opt/borzoi --strip-components=1 \
 && chmod +x /opt/borzoi/src/scripts/*.py /opt/baskerville/src/baskerville/scripts/*.py \
 && PIP_CONSTRAINT=/tmp/build-constraints.txt \
    SETUPTOOLS_SCM_PRETEND_VERSION_FOR_BASKERVILLE=1.0.0 SETUPTOOLS_SCM_PRETEND_VERSION_FOR_BORZOI=1.0.1.dev7+g5c9358222 \
    python -m pip install --no-cache-dir --no-deps -e /opt/baskerville -e /opt/borzoi \
 && rm -rf /tmp/stock /tmp/build-constraints.txt /root/.cache/pip
ENV BORZOI_DIR=/opt/borzoi \
    BASKERVILLE_DIR=/opt/baskerville \
    PATH=/opt/borzoi/src/scripts:/opt/baskerville/src/baskerville/scripts:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONPATH=/opt/borzoi/src/scripts:/opt/baskerville/src/baskerville/scripts

COPY borzoi /kit/borzoi
WORKDIR /kit/borzoi
RUN bash run.sh install

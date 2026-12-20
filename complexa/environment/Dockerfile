# Container image for the Proteina-Complexa optimization kit.
# Installs upstream Proteina-Complexa 1.1.0 (github.com/NVIDIA-Digital-Bio/proteina-complexa
# @916eaaed) from the archive in complexa/stock/.
# `run.sh install --weights DIR` downloads complexa.ckpt + complexa_ae.ckpt (NVIDIA Open Model
# License) into a mounted directory. Set CKPT_PATH to that directory at run time.
# Build from the repository root:
#     docker build -f complexa/environment/Dockerfile -t complexa-kit:dev .
FROM python:3.12.10-slim-bookworm
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt PIP_USE_DEPRECATED=legacy-certs

# Keep recommended packages, which pull in the X11 libraries that openbabel's format plugins link against.
# Upstream's weight downloader needs wget.
RUN apt-get update && apt-get install -y ca-certificates build-essential git wget gfortran libxrender1 && rm -rf /var/lib/apt/lists/*

# Install requirements.lock, pinning build dependencies through PIP_CONSTRAINT.
COPY complexa/environment/requirements.lock /tmp/requirements.lock
RUN grep -v '^-e ' /tmp/requirements.lock > /tmp/stack.txt \
 && { grep -E '^[A-Za-z0-9._-]+==' /tmp/stack.txt; echo 'hatchling==1.31.0'; } > /tmp/build-pins.txt \
 && grep -E '^pip==' /tmp/stack.txt | xargs python3.12 -m pip install --no-cache-dir \
 && PIP_CONSTRAINT=/tmp/build-pins.txt python3.12 -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt

COPY complexa/stock/proteina-complexa-916eaaed.tar.gz /tmp/stock/proteina-complexa-916eaaed.tar.gz
RUN tar -xzf /tmp/stock/proteina-complexa-916eaaed.tar.gz -C /opt && mv /opt/proteina-complexa-916eaaed /opt/pc \
 && PIP_CONSTRAINT=/tmp/build-pins.txt python3.12 -m pip install --no-cache-dir --no-deps -e /opt/pc -e /opt/pc/community_models/colabdesign \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/build-pins.txt /tmp/requirements.lock

ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    LOCAL_CODE_PATH=/opt/pc

COPY common/opt_core /kit/common/opt_core
COPY complexa /kit/complexa
WORKDIR /kit/complexa
RUN bash run.sh install

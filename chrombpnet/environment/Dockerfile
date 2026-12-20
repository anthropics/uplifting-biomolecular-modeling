# Container image for the ChromBPNet optimization kit. Weights are mounted at run time.
# The host needs NVIDIA driver 550 or newer, or 460 if only the TensorFlow path is used.
FROM tensorflow/tensorflow:2.8.2-gpu
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# The base image's CUDA apt list is signed with a key NVIDIA has since rotated, so remove it before
# apt runs, as upstream's dockerfile does.
# The apt line below is upstream's own (from its dockerfile) and includes the libraries its report
# rendering loads.
RUN rm -f /etc/apt/sources.list.d/cuda.list \
 && apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y wget bzip2 ca-certificates curl git jq libcairo2 libpango-1.0-0 libpangocairo-1.0-0 libgdk-pixbuf2.0-0 libffi-dev \
 && sed -i '/emSign_ECC_Root_CA_-_G3/s/^/!/' /etc/ca-certificates.conf && update-ca-certificates \
 && rm -rf /var/lib/apt/lists/*

COPY chrombpnet/environment/requirements.lock /tmp/requirements.lock
COPY chrombpnet/stock/chrombpnet-eaa0fe58.tar.gz /tmp/chrombpnet-eaa0fe58.tar.gz
RUN grep -E '^(pip|setuptools)==' /tmp/requirements.lock | xargs python3 -m pip install --no-cache-dir \
 && grep -v -E '^(#|$)' /tmp/requirements.lock > /tmp/stack.txt \
 && python3 -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && mkdir -p /scratch && tar -xzf /tmp/chrombpnet-eaa0fe58.tar.gz -C /scratch && mv /scratch/chrombpnet-eaa0fe58 /scratch/chrombpnet \
 && python3 -m pip install --no-cache-dir --no-deps /scratch/chrombpnet \
 && rm -f /tmp/stack.txt /tmp/requirements.lock /tmp/chrombpnet-eaa0fe58.tar.gz

# PyTorch and Triton for the kit's kernels, kept off the default sys.path.
COPY chrombpnet/environment/requirements-opt-torch.lock /tmp/requirements-opt-torch.lock
RUN python -m pip install --no-cache-dir --no-deps --target /opt/torch -r /tmp/requirements-opt-torch.lock && rm -f /tmp/requirements-opt-torch.lock

COPY chrombpnet /kit/chrombpnet
WORKDIR /kit/chrombpnet
RUN bash run.sh install
# Unpack the prebuilt compile caches, if any.
COPY chrombpnet/environment/Dockerfile _jitcach[e]/chrombpnet-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0

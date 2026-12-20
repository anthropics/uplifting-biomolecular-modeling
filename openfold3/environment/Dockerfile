# Container image for the OpenFold3 optimization kit, without model weights.
#
# Use the devel base, since this build compiles CUDA code with nvcc.
#
# Build from the directory that holds openfold3/ and common/:
#     docker build -f openfold3/environment/Dockerfile -t openfold3-kit:dev .
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04
# pip's own certificates include a compromised authority (CVE-2026-144304), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# Triton needs gcc at run time, and rdkit needs the X libraries.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl build-essential libxrender1 libxext6 libsm6 libgl1 \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20230826/cpython-3.11.5+20230826-x86_64-unknown-linux-gnu-install_only.tar.gz" \
 && echo "fbed6f7694b2faae5d7c401a856219c945397f772eea5ca50c6eb825cbc9d1e1  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -a /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python -V

ENV PYTHONHASHSEED=0 \
    CFLAGS=-g0 \
    CUDA_HOME=/usr/local/cuda

# Install the pinned dependencies and openfold3. DeepSpeed is built separately below.
COPY openfold3/environment/requirements.lock /tmp/requirements.lock
COPY openfold3/stock /tmp/stock
RUN grep -v -E '^(#|openfold3==|deepspeed==)' /tmp/requirements.lock > /tmp/stack.txt && grep -E '^deepspeed==' /tmp/requirements.lock > /tmp/deepspeed.txt \
 && python -m pip install --no-cache-dir --no-deps -r /tmp/stack.txt \
 && if [ -f /tmp/stock/openfold3-0.4.1-py3-none-any.whl ]; then python -m pip install --no-cache-dir --no-deps /tmp/stock/openfold3-0.4.1-py3-none-any.whl; \
    else grep -E '^openfold3==' /tmp/requirements.lock > /tmp/stock.txt && python -m pip install --no-cache-dir --no-deps -r /tmp/stock.txt; fi \
 && rm -rf /tmp/stock /tmp/stack.txt /tmp/stock.txt

# Build DeepSpeed from source with its evoformer_attn op compiled for DS4SCI_ARCHS.
# If no listed architecture runs on the GPU, the op fails with "no kernel image is available".
ARG DS4SCI_ARCHS="8.0;9.0"
ARG BUILD_JOBS=0
RUN J=${BUILD_JOBS:-0}; [ "$J" -gt 0 ] || J=$(nproc --all); echo "deepspeed DS4Sci evoformer_attn op: sm ${DS4SCI_ARCHS}, ${J} build jobs, $(nproc --all) cores on this builder" \
 && export MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J DS_NVCC_THREADS=4 \
 && CC=gcc CXX=g++ LDSHARED='gcc -pthread -shared' LDCXXSHARED='g++ -pthread -shared' \
    DS_ACCELERATOR=cuda DS_BUILD_EVOFORMER_ATTN=1 TORCH_CUDA_ARCH_LIST="${DS4SCI_ARCHS}" \
    python -m pip install --no-cache-dir --no-deps --no-build-isolation --no-binary deepspeed -r /tmp/deepspeed.txt \
 && python -c "from deepspeed.git_version_info import installed_ops; assert installed_ops.get('evoformer_attn'), installed_ops; print('DS4Sci evoformer_attn op: installed')" \
 && rm -f /tmp/deepspeed.txt /tmp/requirements.lock

COPY common/opt_core /kit/common/opt_core
COPY openfold3 /kit/openfold3
WORKDIR /kit/openfold3
RUN bash run.sh install

# Optional prefilled compile caches. Copying the Dockerfile lets COPY succeed without them.
COPY openfold3/environment/Dockerfile _jitcach[e]/openfold3-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

# Container image for the AF3-torch kit.
# Includes the sokrypton/alphafold3 fork with the OpenFold3 empty-template convention applied
# (af3_torch/stock/patches/04_of3_empty_template_restype_gap.diff, STOCK.md).
# The host needs NVIDIA driver 580 or newer for PyTorch's CUDA 13.0 build.
# Build from the directory that holds af3_torch/ and common/:
#     docker build -f af3_torch/environment/Dockerfile -t af3_torch-kit:dev .
FROM nvidia/cuda:12.6.3-base-ubuntu24.04
# pip's and uv's own certificates include a compromised authority (CVE-2026-144304, CVE-2026-119327), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt UV_NATIVE_TLS=1
# WHEELS_FROM: `build` compiles the fork's wheel here, and `prebuilt` uses checksummed files from
# af3_torch/stock/wheels/.
# BUILD_JOBS: parallel compile jobs, 0 for all cores.
ARG WHEELS_FROM=build
ARG BUILD_JOBS=0

# Triton needs a C compiler at run time.
RUN apt-get update --quiet \
 && DEBIAN_FRONTEND=noninteractive apt-get install --yes --quiet --no-install-recommends \
      ca-certificates wget git build-essential zlib1g-dev zstd patch \
 && rm -rf /var/lib/apt/lists/*

RUN wget -q -O /tmp/python.tgz https://github.com/indygreg/python-build-standalone/releases/download/20240107/cpython-3.12.1+20240107-x86_64_v3-unknown-linux-gnu-install_only.tar.gz \
 && echo "a7bcc6c9f66dbd47ea99615f30f101c5d2dd0084ca333d2f7336e64050951338  /tmp/python.tgz" | sha256sum -c - \
 && tar xzf /tmp/python.tgz -C /tmp && cp -a /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tgz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python \
 && /usr/local/bin/python3 -m pip install --no-cache-dir uv==0.9.24

COPY af3_torch/environment/requirements-torch.lock af3_torch/environment/requirements-jax.lock /tmp/env/
RUN uv venv --python /usr/local/bin/python3.12 /torch_venv \
 && grep -v '^#' /tmp/env/requirements-torch.lock > /tmp/env/torch.txt \
 && uv pip install --no-cache --python /torch_venv/bin/python --no-deps -r /tmp/env/torch.txt

# For the AlphaFold 3 fork, fetch its source tree at the pinned commit from GitHub with the patch
# applied, then build its wheel.
# Build with GCC, since the standalone Python records clang as its compiler.
COPY af3_torch/stock/PINS.json af3_torch/stock/patches/04_of3_empty_template_restype_gap.diff /tmp/stock/
COPY af3_torch/stock/wheels/ /tmp/wheels/
RUN uv venv --python /usr/local/bin/python3.12 --prompt alphafold3-open /alphafold3_venv \
 && grep -v -E '^(#|alphafold3-open==)' /tmp/env/requirements-jax.lock > /tmp/env/jax.txt \
 && uv pip install --no-cache --python /alphafold3_venv/bin/python --no-deps -r /tmp/env/jax.txt \
 && git clone --quiet https://github.com/sokrypton/alphafold3 /app/alphafold && cd /app/alphafold \
 && git checkout --quiet bc32b22ff5902e3daffd5d1f7203d7f2ab6cb997 && git rev-parse HEAD > COMMIT \
 && [ "$(cat COMMIT)" = bc32b22ff5902e3daffd5d1f7203d7f2ab6cb997 ] && rm -rf .git \
 && patch -p1 < /tmp/stock/04_of3_empty_template_restype_gap.diff \
 && { J="${BUILD_JOBS:-0}"; [ "$J" -gt 0 ] || J=$(nproc --all); } \
 && echo "af3_torch environment: WHEELS_FROM=$WHEELS_FROM, $J build jobs on a $(nproc --all)-core builder" \
 && if [ "$WHEELS_FROM" = build ]; then \
      export CC=gcc CXX=g++ MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J \
      && grep -E '^numpy==' /tmp/env/jax.txt > /tmp/env/build-constraints.txt \
      && uv build --wheel --no-cache --python /usr/local/bin/python3.12 --build-constraint /tmp/env/build-constraints.txt --out-dir /tmp/wheels /app/alphafold \
      && rm -rf /app/alphafold/dist /app/alphafold/build; \
    elif [ "$WHEELS_FROM" = prebuilt ]; then \
      /usr/local/bin/python3 -c 'import hashlib, json, os, sys; arts = json.load(open("/tmp/stock/PINS.json"))["reference"]["artefacts"]["files"]; bad = [a["file"] for a in arts if not os.path.isfile("/tmp/wheels/" + a["file"]) or hashlib.sha256(open("/tmp/wheels/" + a["file"], "rb").read()).hexdigest() != a["sha256"]]; print("af3_torch/stock/wheels: " + (("missing file or checksum mismatch: " + ", ".join(bad)) if bad else "%d files match their checksums in stock/PINS.json" % len(arts))); sys.exit(65 if bad else 0)'; \
    else echo "WHEELS_FROM must be build or prebuilt, not '$WHEELS_FROM'"; exit 64; fi \
 && uv pip install --no-cache --python /alphafold3_venv/bin/python --no-deps /tmp/wheels/alphafold3_open-3.1.4-cp312-cp312-linux_x86_64.whl \
 && if [ "$WHEELS_FROM" = build ]; then /alphafold3_venv/bin/build_data; \
    else tar xzf /tmp/wheels/alphafold3-build_data.tar.gz -C /alphafold3_venv/lib/python3.12/site-packages; fi \
 && ls -l /alphafold3_venv/lib/python3.12/site-packages/alphafold3/constants/converters/ccd.pickle \
 && rm -rf /tmp/wheels /tmp/stock /tmp/env /root/.cache

ENV PATH="/kit/venv/bin:/alphafold3_venv/bin:${PATH}" \
    AF3_TORCH_PY=/torch_venv/bin/python \
    AF3_TORCH_JAX_PY=/alphafold3_venv/bin/python \
    AF3_TORCH_JAX_REPO=/app/alphafold \
    XLA_FLAGS="--xla_gpu_enable_triton_gemm=false" \
    XLA_PYTHON_CLIENT_PREALLOCATE=true \
    XLA_CLIENT_MEM_FRACTION=0.95 \
    PYTHONHASHSEED=0 \
    CFLAGS=-g0

COPY common/opt_core /kit/common/opt_core
COPY af3_torch /kit/af3_torch
WORKDIR /kit/af3_torch
RUN uv venv --seed --python /usr/local/bin/python3.12 /kit/venv && bash run.sh install
# Optionally copy prefilled compile caches.
COPY af3_torch/environment/Dockerfile _jitcach[e]/af3_torch-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit
# Use /opt/jit_cache to seed the kit's compile cache.
RUN mkdir -p /torch_venv/share && ln -s /opt/jit_cache /torch_venv/share/af3_torch_cache

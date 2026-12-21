# Container image for the AlphaFold 3 (JAX) optimization kit.
#
# Build from the directory holding af3_jax/ and common/:
#     docker build -f af3_jax/environment/Dockerfile -t af3_jax-kit:dev .
FROM nvidia/cuda:12.6.3-base-ubuntu24.04
# pip's and uv's own certificates include a compromised authority (CVE-2026-144304, CVE-2026-119327), so use the system's.
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt UV_NATIVE_TLS=1

# Build tools matching what upstream's Dockerfile has, plus download tools.
RUN apt-get update --quiet \
 && DEBIAN_FRONTEND=noninteractive apt-get install --yes --quiet git wget curl ca-certificates gcc g++ make zlib1g-dev zstd patch \
 && rm -rf /var/lib/apt/lists/*

# Python 3.12.1 from python-build-standalone, plus uv.
RUN curl -fsSL -o /tmp/python.tar.gz "https://github.com/indygreg/python-build-standalone/releases/download/20240107/cpython-3.12.1+20240107-x86_64_v3-unknown-linux-gnu-install_only.tar.gz" \
 && echo "a7bcc6c9f66dbd47ea99615f30f101c5d2dd0084ca333d2f7336e64050951338  /tmp/python.tar.gz" | sha256sum -c - \
 && tar -xzf /tmp/python.tar.gz -C /tmp && cp -RL --preserve=mode,timestamps /tmp/python/. /usr/local/ && rm -rf /tmp/python /tmp/python.tar.gz \
 && ln -sf /usr/local/bin/python3 /usr/local/bin/python && python3 -V \
 && python3 -m pip install --no-cache-dir uv==0.9.24

# `stock/check_pins.py` warns if these XLA settings are unset or different.
# Set CC and CXX because this Python build defaults to clang, which is not installed.
ENV PYTHONHASHSEED=0 \
    PYTHONUNBUFFERED=1 \
    CFLAGS=-g0 \
    CC=/usr/bin/gcc \
    CXX=/usr/bin/g++ \
    XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
    XLA_PYTHON_CLIENT_PREALLOCATE=true \
    XLA_CLIENT_MEM_FRACTION=0.95

# Upstream environment. WHEELS_FROM=build compiles the AlphaFold 3 wheel, and `prebuilt` installs a checksummed one.
ARG WHEELS_FROM=build
ARG STOCK_WHEEL_SHA256
ARG BUILD_JOBS=0
ENV PATH=/alphafold3_venv/bin:$PATH
COPY af3_jax/environment/requirements.lock /tmp/stock/
COPY af3_jax/stock /tmp/stock/tree
RUN uv venv --python /usr/local/bin/python3.12 /alphafold3_venv \
 && grep -v -E '^(torch|sympy)([ =@]|$)' /tmp/stock/requirements.lock > /tmp/stock/upstream.lock && grep -E '^(torch|sympy)([ =@]|$)' /tmp/stock/requirements.lock > /tmp/stock/converter.lock \
 && uv pip install --python /alphafold3_venv/bin/python3 --no-cache --no-deps -r /tmp/stock/upstream.lock \
 && uv pip install --python /alphafold3_venv/bin/python --no-cache --no-deps -r /tmp/stock/converter.lock \
 && uv pip install --python /alphafold3_venv/bin/python --no-cache --no-deps --target /alphafold3_venv/msa_client requests==2.34.2 urllib3==2.7.0 idna==3.19 certifi==2026.10.18 charset-normalizer==3.5.1 \
 && bash /tmp/stock/tree/unpack_src.sh /app/alphafold \
 && if [ "$WHEELS_FROM" = build ]; then J=${BUILD_JOBS:-0}; [ "$J" -gt 0 ] || J=$(nproc --all); echo "Compiling the AlphaFold 3 wheel with $J parallel jobs ($(nproc --all) cores available)"; export MAX_JOBS=$J CMAKE_BUILD_PARALLEL_LEVEL=$J MAKEFLAGS=-j$J; \
      cp -a /app/alphafold /tmp/af3src && uv build --wheel --python /usr/local/bin/python3.12 --out-dir /tmp/stock/tree/wheels /tmp/af3src && rm -rf /tmp/af3src /root/.cache; \
    elif [ "$WHEELS_FROM" != prebuilt ]; then echo "WHEELS_FROM must be build or prebuilt, not $WHEELS_FROM" >&2; exit 2; fi \
 && python3 -c "import hashlib, json, os, sys; w = json.load(open('/tmp/stock/tree/PINS.json'))['upstream']['wheel']; p = '/tmp/stock/tree/wheels/' + w['file']; route = os.environ.get('WHEELS_FROM', 'build'); own = os.environ.get('STOCK_WHEEL_SHA256', ''); os.path.isfile(p) or sys.exit(w['file'] + ' is not in af3_jax/stock/wheels/. Put the wheel there first, or build with WHEELS_FROM=build'); h = hashlib.sha256(open(p, 'rb').read()).hexdigest(); built = route == 'build'; ok = built or h == (own or w['sha256']); print('AlphaFold 3 wheel ' + w['file'] + ': sha256 ' + h + (' (built from source)' if built else ' (matches STOCK_WHEEL_SHA256)' if own else ' (matches stock/PINS.json)') if ok else w['file'] + ': sha256 ' + h + ' does not match ' + ('STOCK_WHEEL_SHA256=' + own if own else w['sha256'] + ' in stock/PINS.json. If you built this wheel yourself, pass --build-arg STOCK_WHEEL_SHA256=<its sha256>'), file=sys.stderr); sys.exit(0 if ok else 1)" \
 && uv pip install --python /alphafold3_venv/bin/python3 --no-cache --no-deps /tmp/stock/tree/wheels/alphafold3_open-3.1.4-cp312-cp312-linux_x86_64.whl \
 && build_data \
 && rm -rf /tmp/stock

# Kit environment, separate from upstream's /alphafold3_venv.
COPY common/opt_core /kit/common/opt_core
COPY af3_jax /kit/af3_jax
RUN /usr/local/bin/python3.12 -m venv /kit/venv
ENV PATH=/kit/venv/bin:$PATH
WORKDIR /kit/af3_jax
RUN bash run.sh install \
 && python -c "from af3_jax_opt.cli import ensure_fast_script; r = ensure_fast_script(); print('[af3-jax-opt install]', r['path'], r['state'])" \
 && rm -f /kit/af3_jax/stock/wheels/*.whl
# Optional prefilled compile caches, skipped when no tar is present.
COPY af3_jax/environment/Dockerfile _jitcach[e]/af3_jax-*-jit.ta[r] /tmp/jit/
RUN set -e; mkdir -p /opt/jit_cache; \
    for t in /tmp/jit/*-jit.tar; do [ -f "$t" ] && tar -xf "$t" -C /opt/jit_cache; done; \
    chmod -R a+rX,u+w /opt/jit_cache; rm -rf /tmp/jit

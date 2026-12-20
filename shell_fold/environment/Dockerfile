# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# ShellFold runs both models in one process, so this adds the OpenFold3 kit to the ESMFold2 kit's image.
FROM esmfold2-kit:dev

# OpenFold3 imports RDKit's drawing code, which needs these libraries.
RUN apt-get update && apt-get install -y --no-install-recommends libxext6 libxrender1 && rm -rf /var/lib/apt/lists/*

COPY shell_fold/environment/requirements.lock /tmp/requirements.lock
COPY openfold3 /kit/openfold3
RUN python -m pip install --no-cache-dir --no-deps -r /tmp/requirements.lock /kit/openfold3/stock/*.whl \
 && bash /kit/openfold3/run.sh install

ENV MODEL_OPT_JIT_ROOT=/cache \
    TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
    TRITON_CACHE_DIR=/cache/triton \
    OMP_NUM_THREADS=2 \
    PYTHONDONTWRITEBYTECODE=1

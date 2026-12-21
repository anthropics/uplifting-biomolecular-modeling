# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
import os
import sys
from pathlib import Path

TOP = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(TOP), str(TOP / "src")]
# Pin BLAS threads to 1 before NumPy loads.
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

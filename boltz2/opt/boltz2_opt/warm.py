"""Precompile a mode's Triton kernels by predicting four bundled inputs.

Later `pred` runs on this machine reuse the Triton cache.
"""

from __future__ import annotations

import os

from . import stack, worker

WARM_INPUT = os.path.join("inputs", "1BRS_x2_barnase_barstar.yaml")
WARM_INPUT_2 = os.path.join("inputs", "1BRS_a2b4_barnase_barstar.yaml")
WARM_INPUT_3 = os.path.join("inputs", "1BRS_a4t2_barnase_trpcage.yaml")
WARM_INPUT_4 = os.path.join("inputs", "1BRS_a6b4t2_barnase_barstar_trpcage.yaml")
# In ascending token count, covering counts divisible and not divisible by 16, which Triton specializes on.
WARM_INPUTS = (WARM_INPUT, WARM_INPUT_3, WARM_INPUT_2, WARM_INPUT_4)


def warm_input(rel: str = WARM_INPUT) -> str:
    p = os.path.join(stack.tree_dir(), rel)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"Warm-up input not found: {p}")
    return p


def warm_inputs() -> list:
    return [warm_input(rel) for rel in WARM_INPUTS]


def run(mode: str, out_dir: str, seed: int = 0, allow_partial: bool = False, n_gpu=1) -> int:
    return worker.run(
        mode,
        warm_inputs(),
        out_dir,
        [seed],
        tag="warm",
        extra_record={"warm": True},
        allow_partial=allow_partial,
        n_gpu=n_gpu,
    )

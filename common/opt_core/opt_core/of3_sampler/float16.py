# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run the denoiser in float16 where that is safe, since bfloat16's coarser rounding adds clashes."""

import functools
import os
import sys

from .. import gates, of3_guard, of3_users_code
from . import rollout_memo

ALLOWED = os.environ.get("MODEL_OPT_PLAIN_SUMS", "") in ("", "0")
IN_USE = False
# With these options, OpenFold3's attention can fail or use more memory in float16.
_ROUTES = "use_deepspeed_evo_attention", "use_cueq_triangle_kernels", "use_triton_triangle_kernels", "use_lma"


def dtype(torch):
    return torch.float16 if IN_USE else torch.bfloat16


def sampling(torch, sample, prefix: str):
    """Wrap the sampler to use float16, and to run again in bfloat16 if its coordinates aren't finite."""

    @functools.wraps(sample)
    def forward(sampler, *args, **keywords):
        global ALLOWED, IN_USE
        graphed = rollout_memo.graphs_active() and rollout_memo.active()  # Graphed steps never use DeepSpeed.
        # A user's steering code may not expect to run twice, so it keeps bfloat16.
        plain = not of3_users_code.steered() and not any(map(keywords.get, _ROUTES[1:] if graphed else _ROUTES))
        if ALLOWED and plain and torch.cuda.is_initialized():
            gates.keep_float32_sums()
            draws = torch.get_rng_state(), torch.cuda.get_rng_state()
            IN_USE = True
            try:
                made = sample(sampler, *args, **keywords)
            finally:
                IN_USE = False
            if made.isfinite().all():
                return made
            print(f"{prefix} NOTE the coordinates were not finite in float16. Continuing in bfloat16.", file=sys.stderr)
            ALLOWED = False
            of3_guard._forget(sampler)  # Its CUDA graphs and cached weights are in float16.
            rollout_memo._EPOCH["n"] += 1
            torch.set_rng_state(draws[0]), torch.cuda.set_rng_state(draws[1])
        return sample(sampler, *args, **keywords)

    return forward

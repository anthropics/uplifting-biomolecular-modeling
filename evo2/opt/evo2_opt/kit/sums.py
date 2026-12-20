# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Check that PyTorch sums rows in the order the fused norm and decode step follow.

PyTorch 2.11 uses a different order.
"""

import functools

import torch


@functools.lru_cache(maxsize=None)
def as_expected() -> bool:
    if torch.__version__.split("+")[0] == "2.7.1":
        return True
    x = torch.randn(256, 4096, dtype=torch.bfloat16, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    total = partial = sum(sum(x.float().square().view(len(x), -1, 32, 4).unbind(1)).unbind(2))
    while total.shape[1] > 1:
        total = total[:, 0::2] + total[:, 1::2]
    return torch.equal(total[:, 0], partial.sum(1)) and torch.equal(
        total[:, 0].sqrt(), torch.linalg.vector_norm(x, dim=1, dtype=torch.float32)
    )

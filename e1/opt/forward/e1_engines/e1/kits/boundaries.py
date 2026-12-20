# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Where this file follows upstream code, that part keeps upstream's licence: see THIRD_PARTY_NOTICES.md.
# Restates code from Profluent-E1's E1/model/flash_attention_utils.py
# (Copyright 2025 Profluent Bio Inc.; adapted from FlashAttention, BSD-3-Clause).
# Modified by Anthropic PBC (last changed 2026-12-10): finds sequence boundaries with integers
# instead of floats.
"""Fix merged sequence boundaries in E1's batched attention."""

from __future__ import annotations

import functools
import sys

MOST_ROWS = 168


@functools.cache
def _note_once() -> None:
    print(
        "[e1-opt] NOTE: The original E1 gives incorrect results for some rows of this batch. They were corrected, so "
        "they differ from the original's.",
        file=sys.stderr,
        flush=True,
    )


def install() -> None:
    """Patch `_get_unpad_data` to split merged sequences."""
    import torch
    from E1.model import flash_attention_utils as utils

    upstream = utils._get_unpad_data

    @functools.wraps(upstream)
    def checked(sequence_ids):
        places, bounds, longest = upstream(sequence_ids)
        if len(sequence_ids) > MOST_ROWS or torch.get_default_dtype() != torch.float32:
            rows = places // sequence_ids.shape[1]
            lengths = (rows * 2**32 + sequence_ids.flatten()[places]).unique_consecutive(return_counts=True)[1]
            if len(lengths) > len(bounds) - 1:
                _note_once()
                return places, torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0)), int(lengths.max())
        return places, bounds, longest

    if getattr(upstream, "__globals__", None) is vars(utils):
        utils._get_unpad_data = checked

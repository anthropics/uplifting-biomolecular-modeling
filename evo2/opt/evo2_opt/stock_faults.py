# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Warn when upstream batch scoring would count padding."""

import functools
import inspect
import sys


@functools.cache
def _warn_once():
    print(
        "[evo2-opt] WARNING: When a batch has sequences of different lengths, the original score_sequences "
        "includes a pad token in the shorter ones' scores, which makes them too low in every mode. "
        "Use batch_size=1, or score one length per call.",
        file=sys.stderr,
        flush=True,
    )


def warn_of_padding() -> None:
    """Wrap upstream's `_score_sequences` to warn, unless already wrapped, replaced or fixed."""
    scoring = sys.modules.get("evo2.scoring")
    stock = getattr(scoring, "_score_sequences", None)
    try:
        if stock.__globals__ is not vars(scoring) or "[:seq_lengths[idx]]" not in inspect.getsource(stock):
            return
    except (AttributeError, OSError):
        return

    @functools.wraps(stock)
    def _score_sequences(seqs, *args, **kwargs):
        if not kwargs.get("prepend_bos", any(args[2:3])) and len(set(map(len, seqs))) > 1:
            _warn_once()
        return stock(seqs, *args, **kwargs)

    scoring._score_sequences = _score_sequences


def use_each_blocks_gpu(evo2) -> None:
    """Run each block of a split model with its own GPU as the current device."""
    import torch

    def on_its_gpu(stock):
        @functools.wraps(stock)
        def forward(block, *args, **kwargs):
            with torch.cuda.device_of(next(block.parameters())):
                return stock(block, *args, **kwargs)

        return forward

    blocks = getattr(getattr(evo2, "model", None), "blocks", ())
    if len({weight.device for block in blocks for weight in block.parameters()}) > 1:
        for cls in set(map(type, blocks)):
            # Leave a user's patch unwrapped, so that it is still recognized as one.
            if getattr(cls.forward, "__globals__", {}).get("__name__", "").startswith("vortex."):
                cls.forward = on_its_gpu(cls.forward)

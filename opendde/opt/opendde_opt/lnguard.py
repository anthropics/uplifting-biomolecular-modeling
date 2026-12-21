# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Wrap layer_norm to chunk huge inputs and cast weights to the input dtype.

Before version 2.13, PyTorch's layer_norm gives wrong results for CUDA inputs above 2^32 elements.
Weights are cast only on CUDA with autocast off.
"""

from __future__ import annotations

from opt_core import autoload

STATS = {"limit": 1 << 31, "calls": 0, "hits": 0}


def guarded(stock):
    import torch

    def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):  # noqa: A002
        STATS["calls"] += 1
        if input.is_cuda and not torch.is_autocast_enabled("cuda"):
            weight, bias = (p if p is None or p.dtype == input.dtype else p.to(input.dtype) for p in (weight, bias))
        lead = input.dim() - len(normalized_shape)
        if input.numel() < STATS["limit"] or lead < 1:
            return stock(input, normalized_shape, weight, bias, eps)
        STATS["hits"] += 1
        rows = input.flatten(0, lead - 1)
        per = max(1, STATS["limit"] // 8 // rows[0].numel())
        out = None
        for i in range(0, rows.shape[0], per):
            piece = stock(rows[i : i + per], normalized_shape, weight, bias, eps)
            if out is None:
                # Use the output dtype, which autocast may change.
                out = piece.new_empty(rows.shape)
            out[i : i + per] = piece
            del piece
        return out.view(input.shape)

    return layer_norm


def install() -> None:
    autoload.patch_attr_at_import(
        "torch.nn.functional", "layer_norm", guarded, tag="opendde-opt", name="layer_norm_guard"
    )

# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Compute trunk weight gradients by rerunning upstream's trunk during backward.

The kit's kernels have no gradients, and most calls made outside torch.no_grad() never ask for any.
"""

from __future__ import annotations

import contextlib

import torch
from torch.backends import cuda, cudnn

CHANGED = (
    "cannot compute these gradients, because weights, hooks or code changed after the forward pass. Call "
    "enformer_opt.disable() before that pass"
)
SETTINGS = (
    (cuda.matmul, "fp32_precision"),
    (cudnn.conv, "fp32_precision"),
    (cudnn, "enabled"),
    (cudnn, "benchmark"),
    (cudnn, "deterministic"),
)


def expected(model, x, had_backward: bool) -> bool:
    """Return whether a backward pass is likely enough to justify running upstream directly."""
    if not torch.is_grad_enabled():
        return False
    checkpointed = model.use_checkpointing or torch._C._autograd._top_saved_tensors_default_hooks(True)
    return x.requires_grad or (
        bool(had_backward or checkpointed) and any(w.requires_grad for w in model._trunk.parameters())
    )


def attached(embedding, x, snapshot, on_backward, warn):
    """Attach `embedding` to autograd so weight gradients come from upstream's trunk."""
    if torch.is_inference_mode_enabled() or not (
        torch.is_grad_enabled() and (weights := [w for w in snapshot.weights if w.requires_grad])
    ):
        return embedding
    snapshot.copy = snapshot.copy or _copy(snapshot.trunk, {})  # The model may change before the backward pass.
    statistics = [w for w in snapshot.weights if type(w) is torch.Tensor and not w.requires_grad]
    return StockBackward.apply((embedding, snapshot.copy, statistics, on_backward, warn), x.clone(), *weights)


class StockBackward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, call, x, *weights):
        embedding, ctx.trunk, ctx.statistics, ctx.on_backward, ctx.warn = call
        ctx.copies = ctx.statistics and torch._foreach_mul(ctx.statistics, 1)
        ctx.ids, ctx.checksum, ctx.sample = list(map(id, weights)), _checksum(embedding), embedding[..., ::64].clone()
        ctx.settings = [getattr(*setting) for setting in SETTINGS]
        ctx.save_for_backward(x, *weights)
        return embedding.detach()

    @staticmethod
    def backward(ctx, grad):
        x, *weights = ctx.saved_tensors
        ctx.on_backward()
        with torch.enable_grad(), torch.autocast("cuda", enabled=False), _under(ctx.settings):
            # Use views so that a hook on a weight does not run twice.
            weights = [w.view_as(w).requires_grad_() for w in weights]
            statistics = {id(now): then.clone() for now, then in zip(ctx.statistics, ctx.copies)}
            embedding = _copy(ctx.trunk, statistics | dict(zip(ctx.ids, weights)))(x)
        for now in ctx.statistics:  # Upstream's backward reads the current batch norm statistics.
            statistics[id(now)].data.copy_(now)
        if _checksum(embedding) != ctx.checksum:
            if (embedding[..., ::64] - ctx.sample).norm() > 0.01 * ctx.sample.norm():
                raise RuntimeError(CHANGED)
            ctx.warn(
                "these gradients may differ from the original model's because rerunning the trunk for the backward "
                "pass gave a different output. This can happen if weights or code change after the forward pass"
            )
        if torch.is_grad_enabled():
            ctx.warn("a second derivative through this call may differ slightly from the original model's")
        # When backward is called directly, the autograd engine cannot tell which gradients are needed.
        by_hand = torch._C._current_autograd_node() is not ctx
        # Request only the needed gradients, because asking for more can change the rounding.
        asked = [
            w for w, (node, _) in zip(weights, ctx.next_functions[-len(weights) :]) if by_hand or _is_asked_for(node)
        ] or weights
        found = dict(
            zip(
                map(id, asked),
                torch.autograd.grad(embedding, asked, grad, create_graph=torch.is_grad_enabled(), allow_unused=True),
            )
        )
        return None, None, *(found.get(id(w)) for w in weights)


@contextlib.contextmanager
def _under(settings: list):
    with contextlib.ExitStack() as stack:
        for (owner, name), value in zip(SETTINGS, settings):
            if (now := getattr(owner, name)) != value:
                stack.callback(setattr, owner, name, now)
                setattr(owner, name, value)
        yield


def _checksum(t):
    return t.detach().view(torch.int32).sum(dtype=torch.int32)


def _is_asked_for(node) -> bool:
    try:
        return torch._C._will_engine_execute_node(node)
    except RuntimeError:  # Raised when the node is an input to torch.autograd.grad, so its gradient is wanted.
        return True


def _copy(v, swap: dict):
    if isinstance(v, torch.nn.Module):
        new = object.__new__(type(v))
        vars(new).update(_copy(vars(v), swap))
        return new
    return {name: _copy(inner, swap) for name, inner in v.items()} if isinstance(v, dict) else swap.get(id(v), v)

# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Defer upstream's forward pass until a backward pass needs it.

Most calls made outside torch.no_grad() never ask for gradients.
"""

import weakref

import torch
from torch import nn

from . import shadow
from .report import PREFIX, emit, warning


def can_wait(model) -> bool:
    """Return whether upstream's forward pass can be deferred to the backward pass."""
    every = nn.modules.module
    saving_hooks = getattr(torch._C._autograd, "_top_saved_tensors_default_hooks", None)
    return not (
        vars(model).get("_had_backward")
        or torch.is_autocast_enabled()
        or saving_hooks is None
        or saving_hooks(True)
        or every._global_backward_hooks
        or every._global_backward_pre_hooks
    )


def _checksums(hidden):
    bits = hidden.detach().view(torch.int32).flatten(0, -2)
    return torch.cat([bits.sum(dim, dtype=torch.int32) for dim in (1, 0)])


class _Recomputed(torch.autograd.Function):
    """Return a value whose backward pass recomputes it from the weights."""

    @staticmethod
    def forward(ctx, call, *weights):
        value, ctx.recompute = call
        ctx.checksums = _checksums(value)
        ctx.save_for_backward(*weights)
        return value.detach()

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled() or shadow.intercepted():
            warning(
                "this backward pass recomputes the forward pass, so second derivatives may differ from the original "
                "by rounding, and any active PyTorch mode or replaced function also applies to the recomputation. "
                "To get the original result, repeat the forward and backward passes."
            )
        needed = ctx.needs_input_grad[1:]
        with torch.enable_grad(), torch.autocast("cuda", enabled=False):
            # Use views so that hooks on the weights run only in the outer backward pass.
            weights = [
                w.view_as(w).requires_grad_() if need else w.detach() for w, need in zip(ctx.saved_tensors, needed)
            ]
            value = ctx.recompute(*weights)
        if not torch.equal(_checksums(value), ctx.checksums):
            emit(
                f"{PREFIX} WARNING: these gradients differ from the original because the model's weights, code or "
                "precision settings changed between the forward and backward passes. Run both again to get the "
                "original gradients."
            )
        wanted = [w for w in weights if w.requires_grad]
        grads = iter(torch.autograd.grad(value, wanted, grad, create_graph=torch.is_grad_enabled(), allow_unused=True))
        return None, *(next(grads) if need else None for need in needed)


class Snapshot:
    """A weight-sharing copy of a model, for backward passes after the model changes."""

    def __init__(self, model):
        self.model, self.copy = weakref.ref(model), shadow.copy_model(model, lambda weight: weight)
        # Upstream reads the position table without gradients.
        self.weights = [p for p in self.copy.parameters() if p is not self.copy.encoder.embed_positions.weight]

    def attach(self, out, inputs) -> None:
        inputs = {name: torch.as_tensor(inputs[name]).clone() for name in ("input_ids", "source_ids", "target_species")}

        def recompute(*weights):
            if (model := self.model()) is not None:
                model._had_backward = True
            given = dict(zip(self.weights, weights))
            return shadow.copy_model(self.copy, lambda p: given.get(p, p)).forward(**inputs).last_hidden_state

        out.last_hidden_state = _Recomputed.apply((out.last_hidden_state, recompute), *self.weights)

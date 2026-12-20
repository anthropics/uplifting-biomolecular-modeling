# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Autograd for the optimized E1 forward, whose kernels have no backward pass.

The upstream forward is rerun only if backward runs.
"""

from __future__ import annotations

import copy
import weakref

import torch

from .. import stand_aside

_TRAINED = weakref.WeakSet()


def untrained(inner) -> list | None:
    """Return the model's modules, or None if a backward pass seems likely."""
    hooks = torch.nn.modules.module
    if (
        inner.training
        or inner in _TRAINED
        or hooks._global_backward_hooks
        or hooks._global_backward_pre_hooks
        or torch.distributed.is_initialized()
        or torch._C._autograd._top_saved_tensors_default_hooks(False)
    ):
        return None
    modules, seen = [inner], set()
    for module in modules:
        if (
            module._backward_hooks
            or module._backward_pre_hooks
            or module._buffers
            and any(t is not None and t.requires_grad for t in module._buffers.values())
        ):
            return None
        # Expand each module once, since a submodule may refer back to its parent.
        if module._modules and id(module) not in seen:
            seen.add(id(module))
            modules += [child for child in module._modules.values() if child is not None]
    return modules


def weights(modules: list) -> dict | None:
    """Return the modules' weights, or None if any is frozen, shared or has a gradient."""
    found = {module: module._parameters["weight"] for module in modules if "weight" in module._parameters}
    fresh = {
        id(weight)
        for weight in found.values()
        if weight.requires_grad and weight.grad is None and not weight.is_inference()
    }
    return found if len(fresh) == len(found) and len(set(modules)) == len(modules) else None


def _bare(inner):
    """Return a copy of the model with only what its forward reads.

    If the graph held the model's hooks or other attributes, outputs they reference could never be freed.
    """
    bare = object.__new__(type(inner))
    torch.nn.Module.__init__(bare)
    vars(bare).update(_modules=dict(inner._modules), config=inner.config, gradient_checkpointing=False)
    return bare


def _twin(module, weights):
    """Return a copy of the module that uses the given weights and has no hooks.

    Hooks registered after the original call then do not run when the forward is rerun.
    """
    twin = copy.copy(module)
    torch.nn.Module.__init__(twin)
    for name in ("forward", "prepare_qkv"):  # Another thread's call may have bound these methods on the instance.
        vars(twin).pop(name, None)
    vars(twin).update(
        training=False,
        _buffers=dict(module._buffers),
        _parameters=module._parameters | ({"weight": weights[module]} if module in weights else {}),
        _modules={name: _twin(child, weights) for name, child in module._modules.items()},
    )
    return twin


class Backward(torch.autograd.Function):
    """Rerun E1's forward during backward to compute gradients.

    The weights are passed twice: by module, and then one by one for autograd.
    """

    @staticmethod
    def forward(ctx, hidden, upstream, inner, ids, weights, *_):
        ctx.model = weakref.ref(inner)
        ctx.call, ctx.versions = (
            (upstream, _bare(inner), [t.clone() for t in ids], weights),
            [weight._version for weight in weights.values()],
        )
        ctx.save_for_backward(hidden)
        return hidden.clone()

    @staticmethod
    def backward(ctx, gradient):
        (upstream, inner, ids, weights), (hidden,) = ctx.call, ctx.saved_tensors
        _TRAINED.update(filter(None, [ctx.model()]))
        stand_aside(
            "optimized forward pass with gradients on",
            "the program ran a backward pass",
            "The original forward pass is rerun for the gradients, and is used for such calls from now on. "
            "If several calls feed this loss, this step's gradients can differ from the original's in their last bits.",
        )
        with torch.enable_grad(), torch.autocast("cuda", torch.bfloat16):
            # A view keeps the weight's hooks from running twice.
            aliases = {module: weight.view_as(weight).requires_grad_() for module, weight in weights.items()}
            again = upstream(_twin(inner, aliases), *ids).last_hidden_state
        if (
            ctx.versions != [weight._version for weight in weights.values()]
            or (again.float() - hidden).norm() > 0.05 * hidden.float().norm()
        ):
            raise RuntimeError(
                "[e1-opt] The model was changed between a call and its backward pass. To allow that, call "
                "model.train() before the call."
            )
        # Only warn, as torch.compile may have picked another kernel since the first pass.
        if not torch.equal(again, hidden):
            print(
                "[e1-opt] WARNING: The repeated forward pass differed from the first, so this step's gradients may "
                "too. To avoid that, call model.train() first.",
                flush=True,
            )
        return *[None] * 5, *torch.autograd.grad(
            again, list(aliases.values()), gradient, create_graph=torch.is_grad_enabled()
        )

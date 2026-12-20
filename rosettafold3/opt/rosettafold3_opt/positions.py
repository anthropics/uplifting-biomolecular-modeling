# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""In `fast` and `big` modes on one GPU, keep sampler atom positions in float32.

Rounding positions to bfloat16 distorts bond lengths.
"""

from __future__ import annotations

import contextlib

from .changes import CALL, FAILED, unmodified
from .swaps import Swaps, hidden

FIX = Swaps()


def unrounded(denoiser):
    """Return a context where the denoiser reads float32 positions, when possible."""
    import torch

    layer = getattr(getattr(denoiser, "atom_attention_encoder", None), "process_r", None)
    plain = (
        isinstance(denoiser, torch.nn.Module)
        and type(layer) is torch.nn.Linear
        and layer.bias is None
        and (not (CALL.wary or FAILED) or unmodified(denoiser))
    )
    if not plain or torch.is_grad_enabled() or not layer.weight.is_cuda:
        return contextlib.nullcontext()

    def again(layer, args, made):
        if args and made.dtype == torch.bfloat16:
            return (args[0].float()[..., None] * layer.weight.to(made.dtype).T).sum(-2)

    layers = {
        name: x for name, x in denoiser.named_modules() if name.startswith("atom_") and "attention_pair_bias" in name
    }
    changed = any("forward" in vars(x) for x in layers.values())
    with contextlib.ExitStack() as stack:
        stack.enter_context(layer.register_forward_hook(again, prepend=True))
        # Run atom attention in float32 but keep its weights rounded to bfloat16 as usual.
        if not changed and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16:
            for name, x in layers.items():
                if name.endswith("attention_pair_bias"):
                    stack.enter_context(hidden(x, forward=torch.autocast("cuda", torch.float32)(x.forward)))
                elif isinstance(x, torch.nn.Linear):
                    stack.enter_context(hidden(x, **{part: p.bfloat16().float() for part, p in x.named_parameters()}))
        CALL.unrounded = stack.pop_all()  # It hides some weights, so it is closed early if a hook changes the model.
        return CALL.unrounded


@FIX("rf3.diffusion_samplers.inference_sampler", "SampleDiffusion.sample_diffusion_like_af3")
def sample(stock, self, *, diffusion_module, **given):
    with unrounded(diffusion_module):
        return stock(self, diffusion_module=diffusion_module, **given)


def arm(rep: dict, install_watch) -> None:
    if rep["row"] != "exact" and rep["n_gpu"] == 1:
        FIX.watch(rep, install_watch)

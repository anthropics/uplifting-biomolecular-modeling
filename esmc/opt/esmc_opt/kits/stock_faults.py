# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Work around upstream bugs without changing outputs."""

import contextlib
import functools
import hashlib
import inspect
import json
import pathlib
import sys
from atexit import register as at_exit

MODULES = (
    "esm.models.esmc.layers",
    "esm.models.esmc.sae",
    "transformers.models.esmc.modeling_esmc",
    "transformers.models.esmc.modeling_esmc_sae",
)
# SHA-256 of the supported esm/models/esmc/layers.py.
LAYERS_SHA256 = "5a850fa105a40de514122d46a00cf8a5ec84094baeba012b0283bebb3ccb0a92"


@functools.cache
def warn(text: str) -> None:
    def say():
        print(f"[esmc-opt] WARNING: {text}", file=sys.stderr, flush=True)

    say()
    at_exit(say)


def with_gradient(rotate):
    import torch

    class Rotation(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, turn, inplace, back):
            ctx.turn, ctx.back = turn, back
            if inplace:
                ctx.mark_dirty(x)
            return turn(x, inplace=inplace, conjugate=back)

        @staticmethod
        def backward(ctx, gradient):
            return Rotation.apply(gradient, ctx.turn, False, not ctx.back), None, None, None

    optional = list(inspect.signature(rotate).parameters)[3:]

    @functools.wraps(rotate)
    def call(x, cos, sin, *args, **kwargs):
        kwargs.update(zip(optional, args))
        inplace = kwargs.pop("inplace", False)
        if not (x.requires_grad and torch.is_grad_enabled()):
            thin = sys.modules[rotate.__module__].apply_rotary  # May be the `ThinRotary` wrapper.
            return (thin if getattr(thin, "orig", None) is rotate else rotate)(x, cos, sin, inplace=inplace, **kwargs)
        back = kwargs.pop("conjugate", False)
        turn = functools.partial(rotate, cos=cos, sin=sin, **kwargs)
        if inplace and torch.compiler.is_compiling():  # torch.compile ignores mark_dirty, losing the gradient.
            return x.copy_(Rotation.apply(x, turn, False, back))
        return Rotation.apply(x, turn, inplace, back)

    return call


def with_one_rotation(forward, module):
    """With gradients on, rotate queries and keys together so that they take one backward step."""
    if (
        module.__name__.startswith("esm.")
        and hashlib.sha256(pathlib.Path(module.__file__).read_bytes()).hexdigest() != LAYERS_SHA256
    ):
        return forward  # An edited layers.py may have changed `forward` too.
    ours = module.apply_triton_rotary

    @functools.wraps(forward)
    def call(rotary, qkv, cu_seqlens, max_seqlen):
        if not (qkv.requires_grad and qkv.dim() == 4 and qkv.is_contiguous() and module.apply_triton_rotary is ours):
            return forward(rotary, qkv, cu_seqlens, max_seqlen)
        rotary._update_cos_sin_cache(max_seqlen, device=qkv.device, dtype=qkv.dtype)
        both = qkv[:, :2].flatten(1, 2)
        ours(both, rotary._cos_cached, rotary._sin_cached, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, inplace=True)
        return qkv

    return call if getattr(forward, "__globals__", None) is vars(module) else forward


def with_backward_hooks(forward):
    """Clone the rotary input when a full backward hook forbids in-place operations."""
    import torch

    @functools.wraps(forward)
    def call(rotary, qkv, *args, **kwargs):
        hooked = not torch.compiler.is_compiling() and type(qkv.grad_fn).__name__ == "BackwardHookFunctionBackward"
        if hooked:
            warn(
                "attn.rotary has a backward hook, so it returns a rotated copy and leaves its input unchanged. "
                "ESM C's own layers are unaffected, but your code must use that layer's output, not its input."
            )
        return forward(rotary, qkv.clone() if hooked else qkv, *args, **kwargs)

    return call


def checked_sae_loader(load):
    @functools.wraps(load)
    def call(sae, *args, **kwargs):
        with contextlib.suppress(AttributeError, OSError, TypeError, ValueError):
            if json.loads(pathlib.Path(sae._snapshot_dir, "config.json").read_bytes()).get(
                "use_residual_update_instead_of_states"
            ):
                warn(
                    "this SAE was trained on residual updates, but esm's add_sae_models passes it hidden states, so "
                    "its features are incorrect above layer 0. Instead, call sae(h[N] - h[N - 1], layer=N), where h "
                    "is hidden_states from client.model, then mask and normalize the features yourself."
                )
        return load(sae, *args, **kwargs)

    return call


def with_warning(init):
    @functools.wraps(init)
    def call(*args, **kwargs):
        warn(
            "ESM C models from transformers are not sped up. For the speedup, load the model with "
            "esm's ESMC.from_pretrained."
        )
        init(*args, **kwargs)

    return call


def watch(module) -> None:
    if module.__name__ == "transformers.models.esmc.modeling_esmc" and (encoder := vars(module).get("ESMCModel")):
        encoder.__init__ = with_warning(encoder.__init__)
    rotate = vars(module).get("apply_triton_rotary")
    # Modules imported after a model loads get a wrapped `apply_triton_rotary`, so unwrap it.
    rotate = getattr(rotate, "orig", rotate)
    if getattr(rotate, "__module__", None) == "flash_attn.ops.triton.rotary":
        module.apply_triton_rotary = with_gradient(rotate)
        if layer := vars(module).get("EsmcTritonRotaryEmbedding") or vars(module).get("_TritonRotaryEmbedding"):
            layer.forward = with_backward_hooks(with_one_rotation(layer.forward, module))
    saes = vars(module).get("EsmcSaeModel") or vars(module).get("ESMCSAEModel")
    if hasattr(saes, "initialize_layers"):
        saes.initialize_layers = checked_sae_loader(saes.initialize_layers)

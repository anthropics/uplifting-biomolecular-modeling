# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Keep Linear weights in bfloat16 until their values are used outside the optimized forward."""

from __future__ import annotations

import os
import sys
import threading
import weakref

import torch

from . import pins, stand_aside

SEES_EDITS = "Unlike in the original, changes to the weights can take effect between calls inside one autocast block."
IN_FLOAT32 = "The weights are float32, so they take more GPU memory and calls are a little slower. " + SEES_EDITS
# Tensor metadata queries that don't depend on the dtype.
_METADATA = {torch.Tensor.numel, torch.Tensor.size, torch.Tensor.dim}
_METADATA |= {getattr(torch.Tensor, name).__get__ for name in ("shape", "ndim", "device", "is_cuda", "requires_grad")}
_HELD: list = []
_LOCK = threading.Lock()


class Precast(torch.nn.Parameter):
    def __new__(cls, *args, **kwargs):
        # deepcopy calls type(weight)(...), so return a plain Parameter.
        return torch.nn.Parameter(*args, **kwargs)

    def __reduce_ex__(self, protocol):
        step_aside()
        return self.__reduce_ex__(protocol)

    def as_subclass(self, cls):
        step_aside()
        return self.as_subclass(cls)

    def detach(self):
        step_aside()
        # Parameter(weight) checks that detach() returns the weight's own type.
        in_constructor = sys._getframe(1).f_code is torch.nn.Parameter.__new__.__code__
        return torch.nn.Parameter(self) if in_constructor else self.detach()

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        if func in _METADATA:
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **(kwargs or {}))
        step_aside()
        return func(*args, **(kwargs or {}))


def _in_the_unedited_tool() -> bool:
    """Return True if running E1's unmodified score tool.

    Bfloat16 rounding is allowed there because that tool uses the weights only in bfloat16.
    """
    from E1 import modeling
    from .eager.dispatch import FILES

    files = FILES | {
        "predictor.py": "49b2e9dd972ba902",
        "scorer.py": "6216f39b8a0df811",
        "tools/score.py": "f34538372a8de7c9",
    }
    return getattr(getattr(sys.modules.get("__main__"), "__spec__", None), "name", None) == "E1.tools.score" and all(
        pins.sha256_file(os.path.join(os.path.dirname(modeling.__file__), name)).startswith(digest) for name, digest in files.items()
    )


@torch.no_grad()
def cast(model) -> str | None:
    weights = dict.fromkeys(module.weight for module in model.model.modules() if type(module) is torch.nn.Linear)
    may_round = _in_the_unedited_tool()
    for weight in weights:
        if type(weight) is not torch.nn.Parameter or weight.dtype != torch.float32 or weight.is_meta:
            return "a weight isn't a plain float32 parameter"
        if not (may_round or torch.equal(weight, weight.bfloat16().float())):
            return "bfloat16 would round these weights"
        if weight._use_count() > 1 or torch._C._storage_Use_Count(weight.untyped_storage()._cdata) > 1:
            return (
                "something else refers to the weights, such as a state_dict, an autograd graph "
                "or DistributedDataParallel"
            )
    for weight in weights:
        with _LOCK, torch.inference_mode(weight.is_inference()):
            old, new = weight.data, weight.detach().bfloat16()
            wait = torch.cuda.synchronize if old.is_cuda else id  # Other streams may still use either copy.
            wait(old.device)
            weight.data = weight.bf16 = new
            wait(old.device)
            _HELD.append(weakref.ref(weight))
            weight.__class__ = Precast
    return None


def restore() -> None:
    with _LOCK, torch._C.DisableTorchFunction(), torch._C._DisableTorchDispatch():
        for weight in (ref() for ref in _HELD):
            if type(weight) is Precast:
                with torch.inference_mode(weight.is_inference()):
                    weight.data = weight.bf16.float()
                if weight.is_cuda:
                    torch.cuda.synchronize(weight.device)  # Other streams may still use either copy.
                weight.__class__ = torch.nn.Parameter
                del weight.bf16
        _HELD.clear()


@torch.compiler.disable
def step_aside() -> None:
    if _HELD:
        restore()
        stand_aside("bfloat16 weights", "the weights are used outside the optimized forward pass", IN_FLOAT32)

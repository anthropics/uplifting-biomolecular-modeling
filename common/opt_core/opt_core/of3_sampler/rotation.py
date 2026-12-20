# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Compute OpenFold3's augmentation rotation elementwise on GPUs, avoiding TF32 rounding."""

import functools
import types


def install(torch, diffusion_module) -> None:
    stock = diffusion_module.centre_random_augmentation
    if type(stock) is not types.FunctionType or not stock.__globals__.get("__name__", "").startswith("openfold3."):
        return

    class Elementwise(torch.overrides.TorchFunctionMode):
        # Unlike torch's TF32 flag, this mode is thread-local.
        def __torch_function__(self, function, _, args=(), kwargs=None):
            if function is torch.Tensor.matmul and not kwargs and args[0].dim() > 1 and args[1].shape[-2:] == (3, 3):
                return (args[0][..., None] * args[1][..., None, :, :]).sum(-2)
            return function(*args, **(kwargs or {}))

    @functools.wraps(stock)
    def rotated(xl, *args, **kwargs):
        if not xl.is_cuda:
            return stock(xl, *args, **kwargs)
        with Elementwise():
            return stock(xl, *args, **kwargs)

    diffusion_module.centre_random_augmentation = rotated

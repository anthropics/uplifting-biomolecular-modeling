# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Use PyTorch LayerNorm where Protenix's fused kernel doesn't run.

This module also runs in mode `off`, so it must not import kit code.
"""

import functools
import sys
from importlib.machinery import PathFinder
from types import SimpleNamespace

MODULE = "protenix.model.layer_norm.layer_norm"


@functools.cache
def runs(card: int) -> bool:
    import torch

    if torch.cuda.get_device_capability(card)[0] in (8, 9):
        return True
    # The kernel may fail silently, so check that [1, 3] normalizes to [-1, 1].
    x = torch.tensor([[1, 3] * 64], dtype=torch.float32, device=card)
    try:
        if (x - sys.modules[MODULE].fast_layer_norm_cuda_v2.forward_none_affine(x, [128], 1e-5)[0]).round().eq(2).all():
            return True
    except RuntimeError as error:
        if "no kernel image" not in str(error):
            raise
    print(
        "[protenix-v1-opt] NOTE the fused LayerNorm doesn't run on this GPU, so PyTorch's is used instead. On a B200 "
        "or B300, the fused one must be built with nvcc 12.8 or later",
        file=sys.stderr,
    )
    return False


def _unfused(norm, x):
    from protenix.model.triangular.layers import OpenFoldLayerNorm

    return OpenFoldLayerNorm.forward(
        SimpleNamespace(c_in=norm.normalized_shape, weight=norm.weight, bias=norm.bias, eps=norm.eps), x
    )


class _AtImport:
    def find_spec(self, name, path=None, target=None):
        if name == MODULE and (spec := PathFinder.find_spec(name, path)):
            load = spec.loader.exec_module
            spec.loader.exec_module = lambda module: (load(module), guard())
            return spec


def guard() -> None:
    if not (module := sys.modules.get(MODULE)):
        sys.meta_path.insert(0, _AtImport())
    elif getattr(module, "fast_layer_norm_cuda_v2", None):  # Some upstream versions may lack this extension.
        fused = module.FusedLayerNorm.forward

        @functools.wraps(fused)
        def forward(self, input, *more, **named):
            return (_unfused if input.is_cuda and not runs(input.device.index) else fused)(self, input, *more, **named)

        module.FusedLayerNorm.forward = forward

"""Boltz-2 entry points for the fused MSA outer-product mean and pair-weighted averaging kernels."""

import torch
import os as _os
from ._compat import FPFFallback
from opt_core.ops import msa_opm as _O, msa_pwa as _P


def outer_product_mean(module, m, mask, chunk_size=None):
    if m.dim() != 4 or not m.is_cuda:
        raise FPFFallback("rank_or_device")
    if (module.c_hidden, module.proj_o.out_features) not in {(32, 128)}:
        raise FPFFallback("dims_not_pinned")
    return _O.forward_mask_norm(module, m, mask, chunk_size)


def msa_pair_weighted_avg(module, m, z, mask, chunk_heads=False):
    if m.dim() != 4 or not m.is_cuda:
        raise FPFFallback("rank_or_device")
    if (module.c_h, module.num_heads, m.shape[-1]) != (32, 8, 64):
        raise FPFFallback("dims_not_pinned")
    return _P.forward_masked(module, m, z, mask, chunk_heads)

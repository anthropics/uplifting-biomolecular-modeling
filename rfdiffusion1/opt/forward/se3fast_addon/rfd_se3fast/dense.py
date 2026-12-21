# A dense (all-pairs) re-formulation of the SE3Transformer layer for RFdiffusion's full-graph
# Str2Str blocks.
#
# Repeats the math of NVIDIA SE3Transformer (MIT), vendored in RFdiffusion @86507b65. Dense slot (d,
# k) holds the edge from source k + (k >= d) to d. Precision matches upstream (all fp32) only with
# TF32 off. Results are not bit-identical to upstream's.
import math
from typing import Dict, Optional
import torch
from torch import Tensor

_PERM_CACHE = {}


def dst_major_perm(L: int, device) -> Tensor:
    """Return indices that reorder edges from source-major to destination-major."""
    key = (L, str(device))
    p = _PERM_CACHE.get(key)
    if p is None:
        d = torch.arange(L, device=device).view(L, 1)
        k = torch.arange(L - 1, device=device).view(1, L - 1)
        s = k + (k >= d).long()
        p = s * (L - 1) + (d - (d > s).long())
        _PERM_CACHE[key] = p
    return p


def src_index(L: int, device) -> Tensor:
    d = torch.arange(L, device=device).view(L, 1)
    k = torch.arange(L - 1, device=device).view(1, L - 1)
    return k + (k >= d).long()


def permute_edge_tensor(x: Tensor, perm_flat: Tensor) -> Tensor:
    return x.index_select(0, perm_flat)


# Apply VersatileConvSE3 to dense per-edge tensors.
#
# It repeats the upstream SE3Transformer's contraction order exactly, with PyTorch batched matmuls.
def versatile_conv_dense(
    features: Tensor,
    radial_weights: Tensor,
    basis: Optional[Tensor],
    channels_in: int,
    freq_sum: int,
    channels_out: int,
    fuse_full: bool = False,
) -> Tensor:
    E = features.shape[0]
    in_dim = features.shape[2]
    R = radial_weights.view(E, channels_out, channels_in * freq_sum)
    if basis is None:
        return R @ features
    out_dim = basis.shape[-1]
    if not fuse_full:
        out_dim += out_dim % 2 - 1
    basis_view = basis.view(E, in_dim, -1)
    tmp = (features @ basis_view).view(E, -1, basis.shape[-1])
    return (R @ tmp)[:, :, :out_dim]


# Compute softmax attention over each node's incoming edges, replacing AttentionSE3.forward on a
# full graph.
#
# `key` and `value` are dense per-edge tensors in destination-major order, and `query` is per node.
def attention_dense(key: Tensor, value: Tensor, query: Tensor, L: int, num_heads: int, scale: float) -> Tensor:
    Lm = L - 1
    k = key.view(L, Lm, num_heads, -1)
    logits = torch.einsum('lshf,lhf->lhs', k, query) * scale
    w = torch.softmax(logits, dim=-1)
    v = value.view(L, Lm, num_heads, value.shape[-2], value.shape[-1])
    out = torch.einsum('lhs,lshcd->lhcd', w, v)
    return out

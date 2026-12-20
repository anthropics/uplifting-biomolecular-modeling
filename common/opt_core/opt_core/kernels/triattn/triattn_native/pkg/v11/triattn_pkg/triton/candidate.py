"""Entry points for the Triton (k10) and Gluon (k12) triangle attention kernels.

Inputs q, k and v are [B, N, H, S, D]. `tri` uses k12 for large square inputs with D in (16, 32) on
sm_90, and k10 otherwise. Unsupported inputs raise `Unsupported`.

Masks: any [B,N,1,1,S] bool key mask (padding prefixes per row, interior zeros, fully-masked rows ->
uniform average of v like
cuEquivariance); the batch OR pattern is folded into the staged bias so rows equal to it run
mask-free and skip dead key tiles
(masking.py).
"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from triattn.k10 import triattn_k10  # noqa: E402
from triattn.k11 import Unsupported  # noqa: E402
from triattn.k12 import triattn_k12  # noqa: E402

BIAS_STAGING = (
    "fp32 in; k12: 16-bit tiles (exact for bf16-representable bias), k10: 16-bit tiles only when lossless else fp32"
)
K10_CONFIG = {
    16: dict(ROWS=4, BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2, PIPE=1),
    32: dict(ROWS=4, BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2, PIPE=1),
    64: dict(ROWS=2, BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=2, PIPE=1),
    128: dict(ROWS=1, BLOCK_M=64, BLOCK_N=32, num_warps=4, num_stages=2, PIPE=0),
}
K12_CONFIG = dict(ROWS=3, BLOCK_N=64, STAGES=3)
K12_MIN_S_16 = 256  # Minimum S for k12 when the bias has q's dtype.
K12_MIN_S_32 = 320  # Minimum S for k12 with an fp32 bias.
K12_DIMS = (16, 32)  # K12_CONFIG fits in shared memory and registers only for D in {16, 32}.
K10_DIMS = (16, 32, 64, 128)


def _check(q, k, v):
    if q.dim() != 5 or k.dim() != 5 or v.dim() != 5:
        raise Unsupported(f"unsupported rank: q/k/v must be [B,N,H,S,D], got {q.dim()}/{k.dim()}/{v.dim()}")
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise Unsupported(f"unsupported dtype {q.dtype} (bf16 / fp16 only)")
    if q.shape[-1] not in K10_DIMS:
        raise Unsupported(f"unsupported head_dim {q.shape[-1]} (supported: {K10_DIMS})")
    if not q.is_cuda:
        raise Unsupported("CUDA tensors only")


def k10(q, k, v, bias, mask=None, scale=None):
    _check(q, k, v)
    return triattn_k10(q, k, v, bias, mask, scale, config=K10_CONFIG[q.shape[-1]])


def k12(q, k, v, bias, mask=None, scale=None):
    _check(q, k, v)
    return triattn_k12(q, k, v, bias, mask, scale, config=K12_CONFIG)


def tri(q, k, v, bias, mask=None, scale=None):
    _check(q, k, v)
    S_q, S_k, D = q.shape[-2], k.shape[-2], q.shape[-1]
    min_s = K12_MIN_S_16 if bias.dtype == q.dtype else K12_MIN_S_32
    if S_q == S_k and S_q >= min_s and D in K12_DIMS and _is_sm90(q.device):
        return triattn_k12(q, k, v, bias, mask, scale, config=K12_CONFIG)
    return triattn_k10(q, k, v, bias, mask, scale, config=K10_CONFIG[q.shape[-1]])


_SM90 = {}


def _is_sm90(dev) -> bool:
    r = _SM90.get(dev)
    if r is None:
        r = torch.cuda.get_device_capability(dev) == (9, 0)
        _SM90[dev] = r
    return r

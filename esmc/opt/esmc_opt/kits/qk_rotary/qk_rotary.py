"""Fused q/k LayerNorm and in-place rotary embedding for packed QKV, in one Triton launch.

The LayerNorm reduction follows aten NT-128 order (128 threads per row).
"""

import torch

from ..fused._patch import _CACHE
from . import qk_ln_rope as K


def _gamma2(ln_q, ln_k):
    return torch.stack([ln_q.weight, ln_k.weight])


def ops(model):
    def qk_ln_rotary(rot, ln_q, ln_k, qkv_packed, cu_seqlens, max_seqlen):
        g = _CACHE["gains"].get(ln_q)
        if g is None:
            g = _gamma2(ln_q, ln_k)
        if rot._sin_cached is None or rot._sin_cached.shape[0] < max_seqlen:
            rot._seq_len_cached = 0  # Force a rebuild so the kernel never reads past a short table.
        rot._update_cos_sin_cache(max_seqlen, device=qkv_packed.device, dtype=qkv_packed.dtype)
        K.qk_ln_rope_packed(qkv_packed, g, rot._cos_cached, rot._sin_cached, cu_seqlens, eps=float(ln_q.eps))
        return None

    return {"qk_ln_rotary": qk_ln_rotary}

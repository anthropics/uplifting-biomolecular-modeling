"""Triangle attention forward with only the attention kernel replaced by Triton."""

import os, sys

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
import triatt_k2b as K2B
import flash_triattn_k2 as K2

MIN_TOKENS = int(os.environ.get("PF_TRIATTN_MIN_TOKENS", "0") or 0)
STATS = {"calls": 0, "kernel_calls": 0, "stock_calls": 0}


def fn(module, x, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False):
    from ._engine_adapter import fn as _f

    return _f(
        module, x, mask=mask, chunk_size=chunk_size, triangle_attention=triangle_attention, inplace_safe=inplace_safe
    )


def fn_k2(module, x, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False):
    from ._engine_adapter import fn_k2 as _f

    return _f(
        module, x, mask=mask, chunk_size=chunk_size, triangle_attention=triangle_attention, inplace_safe=inplace_safe
    )


attn_k2b = K2B.flash_triangle_attention  # Raw kernel with cuEquivariance's `triangle_attention` signature.
attn_k2 = K2.flash_triangle_attention

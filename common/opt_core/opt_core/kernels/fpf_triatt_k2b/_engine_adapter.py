"""Protenix TriangleAttention.forward with only its cuEquivariance call swapped for a flash kernel."""

import sys

_P = sys.modules[__package__]


def _make(kernel):
    def fn(module, x, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False):
        import protenix.model.triangular.layers as L

        STATS = _P.STATS
        MIN_TOKENS = _P.MIN_TOKENS
        STATS["calls"] += 1
        orig = L.cuequivariance_triangular_attn

        def attn(q, k, v, bias, mask_b, scale):
            if q.shape[-2] < MIN_TOKENS or q.shape[-1] not in (16, 32, 64, 128):
                STATS["stock_calls"] += 1
                return orig(q, k, v, bias, mask_b, scale)
            STATS["kernel_calls"] += 1
            # Match cuEquivariance's shapes exactly for B == 1. Inputs of rank < 5 get leading
            # singleton dims, and the output is [B,N,H,S,D]. Upstream then applies `[0]`.
            if q.dim() == 5 and q.shape[0] > 1:
                # Run examples separately and add a leading dim, so the caller's `[0]` keeps the whole batch.
                import torch

                outs = [
                    kernel(
                        q[b : b + 1],
                        k[b : b + 1],
                        v[b : b + 1],
                        bias[b : b + 1] if bias.shape[0] > 1 else bias,
                        mask=None if mask_b is None else (mask_b[b : b + 1] if mask_b.shape[0] > 1 else mask_b),
                        scale=scale,
                    )
                    for b in range(q.shape[0])
                ]
                return torch.cat(outs, 0).unsqueeze(0)
            return kernel(q, k, v, bias, mask=mask_b, scale=scale)  # Return a 5-D tensor, exactly like cuEquivariance.

        L.cuequivariance_triangular_attn = attn
        try:
            f = getattr(type(module).forward, "_fpf_orig", type(module).forward)
            return f(
                module,
                x,
                mask=mask,
                chunk_size=chunk_size,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
            )
        finally:
            L.cuequivariance_triangular_attn = orig

    return fn


fn = _make(_P.K2B.flash_triangle_attention)
fn_k2 = _make(_P.K2.flash_triangle_attention)

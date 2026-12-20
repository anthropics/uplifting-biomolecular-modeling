"""Run upstream Protenix triangle attention with a fused epilogue kernel.

Epilogue functions are looked up through `_E` at call time so that rebinding them in `epilogue`
takes effect.
"""

from __future__ import annotations

import math
import torch

from . import epilogue as _E


def _stock_prologue_attention(module, x, mask, triangle_attention):
    """Reproduce layers.Attention.forward up to, but not including, _wrap_up.

    Returns (o [..., I, H, J, D], g_lin [..., I, J, H*D], x_ln, biases).
    """
    from protenix.model.utils import permute_final_dims
    import protenix.model.triangular.layers as TL

    mha = module.mha
    if mask is None:
        mask = x.new_ones(x.shape[:-1])
    x = module.layer_norm(x)
    mask_bias = (module.inf * (mask - 1))[..., :, None, None, :]
    triangle_bias = permute_final_dims(module.linear(x), (2, 0, 1)).unsqueeze(-4)
    biases = [mask_bias, triangle_bias]
    q, k, v = mha._prep_qkv(x, x, apply_scale=False)
    if q.shape[-2] <= 16 or triangle_attention != "cuequivariance":
        return None, None, x, biases
    scale = 1.0 / math.sqrt(mha.c_hidden)
    o = TL.cuequivariance_triangular_attn(q, k, v, biases[1].float(), (biases[0] == 0).bool(), scale)[0]
    g_pre = getattr(mha, "_t2g_gate", None)
    if (
        g_pre is not None
        and g_pre.shape[-1] == mha.no_heads * mha.c_hidden
        and tuple(g_pre.shape[:-1]) == tuple(x.shape[:-1])
        and g_pre.dtype == o.dtype
    ):
        g_lin = g_pre
        mha._t2g_gate = None
    else:
        g_lin = mha.linear_g(x)
    return o, g_lin, x, biases


def fn(module, x, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False):
    """Return the TriangleAttention.forward update without adding it to x."""
    stock_fwd = getattr(type(module).forward, "_fpf_orig", None)

    def _fallback():
        if stock_fwd is not None:
            return stock_fwd(
                module,
                x,
                mask=mask,
                chunk_size=chunk_size,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
            )
        import protenix.model.triangular.triangular as TT

        return TT.TriangleAttention.forward(
            module,
            x,
            mask=mask,
            chunk_size=chunk_size,
            triangle_attention=triangle_attention,
            inplace_safe=inplace_safe,
        )

    mha = module.mha
    if (
        chunk_size is not None
        or triangle_attention != "cuequivariance"
        or x.dtype != torch.bfloat16
        or not x.is_cuda
        or mha.linear_g is None
        or not _E._HAS_TRITON
        or x.shape[-2] <= 16
    ):
        _E._STATS["fallback"] = _E._STATS.get("fallback", 0) + 1
        _E._STATS.setdefault("fallback_by", {})["precondition"] = (
            _E._STATS.get("fallback_by", {}).get("precondition", 0) + 1
        )
        return _fallback()
    word = _E.stock_word(mha.linear_o.weight.shape[0], mha.no_heads, mha.c_hidden, x.device)
    if word:
        _E._STATS["fallback"] = _E._STATS.get("fallback", 0) + 1
        _E._STATS.setdefault("fallback_by", {})[word] = _E._STATS.get("fallback_by", {}).get(word, 0) + 1
        return _fallback()
    _E._STATS["kernel"] = _E._STATS.get("kernel", 0) + 1
    if x.dim() > 3:  # Process leading batch dimensions one example at a time, so each matches the unbatched result.
        lead = x.shape[:-3]
        xs = x.reshape((-1,) + tuple(x.shape[-3:]))
        ms_ = None if mask is None else mask.reshape((-1,) + tuple(mask.shape[-2:]))
        outs = [
            _E.fn(
                module,
                xs[b],
                mask=None if ms_ is None else ms_[b],
                chunk_size=chunk_size,
                triangle_attention=triangle_attention,
                inplace_safe=inplace_safe,
            )
            for b in range(xs.shape[0])
        ]
        u = torch.stack(outs, 0)
        return u.reshape(tuple(lead) + tuple(u.shape[1:]))
    xx = x.transpose(-2, -3) if not module.starting else x
    mm = mask.transpose(-1, -2) if (mask is not None and not module.starting) else mask
    o, g_lin, x_ln, biases = _stock_prologue_attention(module, xx, mm, triangle_attention)
    if o is None:
        return _fallback()
    c = _E._cache(module, x)
    u = _E.triatt_epilogue(o, g_lin, c["wo16"], ending=False, residual=False, woT16=c["woT16"])
    if u.dim() != x.dim():
        u = u.reshape(xx.shape[:-1] + (u.shape[-1],))
    if not module.starting:
        u = u.transpose(-2, -3)
    return u


def fn_block_residual(module, z, ending: bool, mask=None, triangle_attention="cuequivariance"):
    """Add the triangle attention update to z [N, N, c] in place and return z.

    `ending=False` follows statement 3 of the inplace PairformerBlock path (tri_att_start), and
    `ending=True` follows statements 4-6 (tri_att_end).
    """
    mha = module.mha
    word = _E.stock_word(mha.linear_o.weight.shape[0], mha.no_heads, mha.c_hidden, z.device)
    if word:
        raise NotImplementedError(
            f"fn_block_residual: shape (c={mha.linear_o.weight.shape[0]}, H={mha.no_heads}, D={mha.c_hidden}) is not "
            f"supported by the kernel ({word}). Use the original block code instead."
        )
    x = z.transpose(-2, -3) if ending else z
    mm = mask if mask is None or not ending else mask.transpose(-1, -2)
    o, g_lin, _, _ = _stock_prologue_attention(module, x, mm, triangle_attention)
    if o is None:
        raise RuntimeError(
            "fn_block_residual: the original attention fell back to the torch path (N <= 16 or another backend). Use "
            "the original block code instead."
        )
    cc = _E._cache(module, z)
    _E.triatt_epilogue(o, g_lin, cc["wo16"], z, ending=bool(ending), residual=True, woT16=cc["woT16"])
    return z

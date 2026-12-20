# Parts are from Protenix's triangular/layers.py, pairformer.py and primitives.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): rewrites three layers as plain
# functions.
"""Pure-torch MSA ops that replicate the upstream Protenix v2.0.0 forward op-for-op.

The `*_math` variants use plain fp32 math instead and are not bit-identical. `ln` arguments are
LayerNorm callables.
"""

import torch
import torch.nn.functional as F


def opm_stockpath(m, ln, w_a, w_b, w_out, b_out, *, eps_opm=1e-3, inplace_safe=True):
    """Compute the outer product mean update [N,N,c_z] from m [S,N,c_m].

    Follows OuterProductMean._forward with no mask or chunking.
    """
    mask = m.new_ones(m.shape[:-1])
    x = ln(m)
    mask = mask.unsqueeze(-1)
    a = F.linear(x, w_a)
    a = a * mask
    b = F.linear(x, w_b)
    b = b * mask
    del x
    a = a.transpose(-2, -3)
    b = b.transpose(-2, -3)
    outer = torch.einsum("...bac,...dae->...bdce", a, b)
    outer = outer.reshape(outer.shape[:-2] + (-1,))
    outer = F.linear(outer, w_out, b_out)
    norm = torch.einsum("...abc,...adc->...bdc", mask, mask)
    norm = norm + eps_opm
    if inplace_safe:
        outer /= norm
    else:
        outer = outer / norm
    return outer


def opm_math(m, w_ln, b_ln, w_a, w_b, w_out, b_out, *, eps_ln=1e-5, eps_opm=1e-3):
    S = m.shape[-3]
    x = F.layer_norm(m.float(), (m.shape[-1],), w_ln.float(), b_ln.float(), eps_ln)
    a = x @ w_a.float().t()
    b = x @ w_b.float().t()
    N, c = a.shape[-2], a.shape[-1]
    A = a.permute(1, 2, 0).reshape(N * c, S)
    B = b.permute(0, 1, 2).reshape(S, N * c)
    O = (A @ B).reshape(N, c, N, c).permute(0, 2, 1, 3).reshape(N, N, c * c)
    z = O @ w_out.float().t() + b_out.float()
    z = z / (S + eps_opm)
    return z.to(m.dtype)


def pwa_stockpath(m, z, ln_m, w_v, ln_z, w_z, w_g, w_o, *, n_heads, c):
    """Compute the pair-weighted averaging update, as in MSAPairWeightedAveraging.forward."""
    m = ln_m(m)
    v = F.linear(m, w_v)
    v = v.reshape(*v.shape[:-1], n_heads, c)
    b = F.linear(ln_z(z), w_z)
    g = torch.sigmoid(F.linear(m, w_g))
    g = g.reshape(*g.shape[:-1], n_heads, c)
    w = torch.nn.functional.softmax(b, dim=-2)
    wv = torch.einsum("...ijh,...mjhc->...mihc", w, v)
    o = g * wv
    o = o.reshape(*o.shape[:-2], n_heads * c)
    return F.linear(o, w_o)


def pwa_math(m, z, w_ln_m, b_ln_m, w_v, w_ln_z, b_ln_z, w_z, w_g, w_o, *, n_heads, c, eps=1e-5):
    S, N, cm = m.shape
    x = F.layer_norm(m.float(), (cm,), w_ln_m.float(), b_ln_m.float(), eps)
    v = (x @ w_v.float().t()).reshape(S, N, n_heads, c)
    zb = F.layer_norm(z.float(), (z.shape[-1],), w_ln_z.float(), b_ln_z.float(), eps) @ w_z.float().t()
    w = torch.softmax(zb, dim=-2)
    g = torch.sigmoid(x @ w_g.float().t()).reshape(S, N, n_heads, c)
    wv = torch.einsum("ijh,sjhc->sihc", w, v)
    o = (g * wv).reshape(S, N, n_heads * c)
    return (o @ w_o.float().t()).to(m.dtype)


def transition_stockpath(x, ln, w_a, w_b, w_out, *, c_in):
    """Compute the transition block as in the eval branch of primitives.Transition.forward."""
    other_dims = x.shape[:-1]
    dim_size = x.shape[-1]
    size = x.shape[-2]
    x = x.reshape(-1, dim_size)
    chunk_num = 1 if size < 3200 else 8
    chunks = torch.chunk(x, chunk_num, dim=-2)
    outputs = torch.empty((x.shape[0], c_in), dtype=x.dtype, device=x.device)
    start = 0
    for chunk in chunks:
        y = ln(chunk)
        a = F.linear(y, w_a)
        a = F.silu(a, True)
        b = F.linear(y, w_b)
        del y
        b *= a
        del a
        b = F.linear(b, w_out)
        outputs[start : start + b.shape[0]] = b
        start += b.shape[0]
    return outputs.reshape(*other_dims, c_in)


def transition_math(x, w_ln, b_ln, w_a, w_b, w_out, *, eps=1e-5):
    y = F.layer_norm(x.float(), (x.shape[-1],), w_ln.float(), b_ln.float(), eps)
    return ((F.silu(y @ w_a.float().t()) * (y @ w_b.float().t())) @ w_out.float().t()).to(x.dtype)

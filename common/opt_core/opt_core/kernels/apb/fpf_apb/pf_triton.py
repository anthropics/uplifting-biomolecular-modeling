"""Triton kernel for the Pairformer pair bias `linear_nobias_z(layernorm_z(z))` in one pass.

Output is close to upstream's but not bit-identical, since the matmul accumulates in a different order.
"""

from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["NN", "szr", "eps"])
def _pf_bias_kernel(
    Z, LNW, LNB, W, OUT, NN, szr, eps,
    C: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    HAS_LNB: tl.constexpr,
    OUT_PITCH_NN: tl.constexpr,
    OUT_F32: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * R + tl.arange(0, R)
    rmask = rows < NN
    offs_c = tl.arange(0, C)
    z = tl.load(Z + rows.to(tl.int64)[:, None] * szr + offs_c[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(z, 1) / C
    zc = z - mean[:, None]
    var = tl.sum(zc * zc, 1) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(LNW + offs_c).to(tl.float32)
    xh = zc * rstd[:, None] * w[None, :]
    if HAS_LNB:
        xh = xh + tl.load(LNB + offs_c).to(tl.float32)[None, :]
    xb = xh.to(tl.bfloat16)  # Match autocast, which casts the LayerNorm output to bf16.
    wt = tl.load(W + tl.arange(0, H)[None, :] * C + offs_c[:, None]).to(tl.bfloat16)
    acc = tl.dot(xb, wt)
    if OUT_F32:
        # Round to bf16 first to match upstream's bf16 Linear output, then widen to fp32.
        o = acc.to(tl.bfloat16).to(tl.float32)
    else:
        o = acc.to(tl.bfloat16)
    tl.store(
        OUT + tl.arange(0, H)[None, :].to(tl.int64) * OUT_PITCH_NN + rows.to(tl.int64)[:, None], o, mask=rmask[:, None]
    )


def pf_bias(
    z,
    ln_weight,
    ln_bias,
    lin_weight,
    eps: float = 1e-5,
    *,
    R: int | None = None,
    num_warps: int = 4,
    out=None,
    out_dtype=torch.bfloat16,
):
    """Compute bias [H, N, N] from z [N, N, C].

    Returns a view of a buffer whose last dim is padded to a multiple of 8.
    """
    N, N2, C = z.shape
    R = R or max(16, 16384 // C)
    assert N == N2 and z.stride(2) == 1 and z.stride(0) == N * z.stride(1), (
        f"pf_bias: unsupported z layout: shape {tuple(z.shape)}, strides {z.stride()}"
    )
    H = lin_weight.shape[0]
    assert lin_weight.shape == (H, C) and lin_weight.stride() == (C, 1)
    NN = N * N
    P8 = (N + 7) // 8 * 8
    if out is None:
        out = torch.empty((H, N, P8), device=z.device, dtype=out_dtype)
    grid = (triton.cdiv(NN, R),)
    if P8 == N:
        _pf_bias_kernel[grid](
            z, ln_weight, ln_bias if ln_bias is not None else ln_weight, lin_weight, out, NN, z.stride(1), eps,
            C=C,
            H=H,
            R=R,
            HAS_LNB=ln_bias is not None,
            OUT_PITCH_NN=NN,
            OUT_F32=out_dtype == torch.float32,
            num_warps=num_warps,
        )
        return out
    tmp = torch.empty((H, N, N), device=z.device, dtype=out_dtype)
    _pf_bias_kernel[grid](
        z, ln_weight, ln_bias if ln_bias is not None else ln_weight, lin_weight, tmp, NN, z.stride(1), eps,
        C=C,
        H=H,
        R=R,
        HAS_LNB=ln_bias is not None,
        OUT_PITCH_NN=NN,
        OUT_F32=out_dtype == torch.float32,
        num_warps=num_warps,
    )
    out[:, :, :N].copy_(tmp)
    return out[:, :, :N]

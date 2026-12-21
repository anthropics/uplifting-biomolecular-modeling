"""Triton inference kernels for the outer product mean.

Follows OuterProductMean (xfold @22bdeed nn/primitives.py, PyTorch AlphaFold3). Outputs are close to
upstream's, not bit-identical.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _ln_proj2_kernel(X, LNW, LNB, WT, MASK, LT, R, S, N, eps, C: tl.constexpr, CO: tl.constexpr, BA: tl.constexpr):
    pid = tl.program_id(0)
    nA = tl.cdiv(S, BA)
    b = pid // nA
    ab = pid % nA
    a = ab * BA + tl.arange(0, BA)
    am = a < S
    cols = tl.arange(0, C)
    co = tl.arange(0, CO)
    row = a.to(tl.int64) * N + b  # int64 since S*N*C can exceed 2^31.
    x = tl.load(X + row[:, None] * C + cols[None, :], mask=am[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(x, axis=1) / C
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / C
    rstd = 1.0 / tl.sqrt_rn(var + eps)
    w = tl.load(LNW + cols).to(tl.float32)
    bb = tl.load(LNB + cols).to(tl.float32)
    y16 = (xc * rstd[:, None] * w[None, :] + bb[None, :]).to(tl.bfloat16)
    m = tl.load(MASK + row, mask=am, other=0.0).to(tl.float32)
    wl = tl.load(WT + cols[:, None] * (2 * CO) + co[None, :])
    wr = tl.load(WT + cols[:, None] * (2 * CO) + CO + co[None, :])
    l = tl.dot(y16, wl)
    r = tl.dot(y16, wr)
    # Round the GEMM output to bf16 before masking, matching upstream's rounding.
    l16 = (l.to(tl.bfloat16).to(tl.float32) * m[:, None]).to(tl.bfloat16)
    r16 = (r.to(tl.bfloat16).to(tl.float32) * m[:, None]).to(tl.bfloat16)
    tl.store(LT + (b * CO + co[None, :]).to(tl.int64) * S + a[:, None], l16, mask=am[:, None])
    tl.store(R + row[:, None] * CO + co[None, :], r16, mask=am[:, None])


@triton.jit
def _opm_out_kernel(
    T, W, BIAS, NORM, DST, N, b0, ld_t, eps, CO: tl.constexpr, F: tl.constexpr, BD: tl.constexpr, RESIDUAL: tl.constexpr
):
    bl = tl.program_id(0)
    dt = tl.program_id(1)
    d = dt * BD + tl.arange(0, BD)
    dm = d < N
    e = tl.arange(0, CO)
    f = tl.arange(0, F)
    acc = tl.zeros((BD, F), dtype=tl.float32)
    t_row = T + (bl * CO).to(tl.int64) * ld_t + (d[:, None] * CO + e[None, :])
    for c in range(0, CO):
        t = tl.load(t_row + c * ld_t, mask=dm[:, None], other=0.0)
        w = tl.load(W + (c * CO + e)[:, None] * F + f[None, :])
        acc = tl.dot(t, w, acc)
    b = b0 + bl
    # Round the GEMM output to bf16 as upstream does, then add the bias in fp32.
    v = acc.to(tl.bfloat16).to(tl.float32) + tl.load(BIAS + f).to(tl.float32)[None, :]
    nrm = tl.load(NORM + b.to(tl.int64) * N + d, mask=dm, other=1.0).to(tl.float32)
    den = (nrm + eps).to(tl.bfloat16).to(tl.float32)  # Upstream adds eps to the norm in bf16.
    v = tl.math.div_rn(v, den[:, None] + tl.zeros((BD, F), dtype=tl.float32))
    dst = DST + (b.to(tl.int64) * N + d[:, None]) * F + f[None, :]
    if RESIDUAL:
        p = tl.load(dst, mask=dm[:, None], other=0.0).to(tl.float32)
        tl.store(dst, (p + v).to(tl.bfloat16), mask=dm[:, None])
    else:
        tl.store(dst, v, mask=dm[:, None])


def ln_proj2(msa, ln_w, ln_b, WT, mask, eps, LT=None, R=None, BA=64, num_warps=4):
    """Return masked projections LT [N, CO, S] and R [S, N, CO] of the normalized MSA.

    `msa` and `mask` must be contiguous. WT must be the left and right projection weights,
    transposed and concatenated as [C, 2*CO].
    """
    S, N, C = msa.shape
    CO = WT.shape[1] // 2
    if LT is None:
        LT = torch.empty((N, CO, S), device=msa.device, dtype=torch.bfloat16)
    if R is None:
        R = torch.empty((S, N, CO), device=msa.device, dtype=torch.bfloat16)
    grid = (N * triton.cdiv(S, BA),)
    _ln_proj2_kernel[grid](msa, ln_w, ln_b, WT, mask, LT, R, S, N, eps, C=C, CO=CO, BA=BA, num_warps=num_warps)
    return LT, R


def opm_out(T, W16, bias, norm16, eps, b0, nb, N, dst, residual, BD=64, num_warps=4):
    """Project and normalize the outer product T into rows [b0, b0+nb) of `dst`.

    T's last dimension must be contiguous. With `residual`, the result is added to `dst`, which must
    be bf16. Otherwise `dst` must be fp32.
    """
    CO = W16.shape[0]
    F = W16.shape[1]
    CO = int(round(CO**0.5))
    grid = (nb, triton.cdiv(N, BD))
    _opm_out_kernel[grid](
        T, W16, bias, norm16, dst, N, b0, T.stride(0), eps,
        CO=CO,
        F=F,
        BD=BD,
        RESIDUAL=bool(residual),
        num_warps=num_warps,
    )
    return dst

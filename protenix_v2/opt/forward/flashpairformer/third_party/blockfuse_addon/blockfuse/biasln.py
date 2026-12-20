# SPDX-License-Identifier: Apache-2.0

"""Fused LayerNorm and triangle-attention bias projection in one pass over z.

Computes the full [H, N, N] bias without writing the normalized z. Follows
fpf_mkpf.kernels._f1_prologue_ln_kernel, without the q/k/v/g projections. With LN_ARITH=2, the
LayerNorm emulates the Welford arithmetic of upstream's fast_layernorm and is exact on compute
capability 9.0 with Triton 3.7.

Credits: kernel mathematics = MK-PF package (F1) / the shared core (prologue v3, welford emulation).
"""

from __future__ import annotations
import torch
import triton
import triton.language as tl

from fpf_mkpf.kernels import _ln_rows, HAS_WELFORD, _LN_ARITH


@triton.jit
def _bias_ln_kernel(
    Z, LNW, LNB, WB, BIAS,
    NI, NJ, s_zi, s_zj, eps,
    C: tl.constexpr,
    H: tl.constexpr,
    HB: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    LN_ARITH: tl.constexpr,
):
    BM: tl.constexpr = BI * BJ
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    r = tl.arange(0, BM)
    ii = pid_i * BI + r // BJ
    jj = pid_j * BJ + r % BJ
    rmask = (ii < NI) & (jj < NJ)
    rc = tl.arange(0, C)
    ii64 = ii.to(tl.int64)
    jj64 = jj.to(tl.int64)
    zoff = ii64 * s_zi + jj64 * s_zj
    zt = tl.load(Z + zoff[:, None] + rc[None, :], mask=rmask[:, None], other=0.0)
    wln = tl.load(LNW + rc).to(tl.float32)
    bln = tl.load(LNB + rc).to(tl.float32)
    x = _ln_rows(zt, wln, bln, rmask, eps, C, LN_ARITH)  # bf16 [BM, C]
    rb = tl.arange(0, HB)
    wbT = tl.load(WB + rb[None, :].to(tl.int64) * C + rc[:, None])  # [C, HB]
    accb = tl.dot(x, wbT)  # one full-K fp32 chain (== F1 / prologue v3 / cuBLAS bits)
    b32 = accb.to(tl.bfloat16).to(tl.float32)  # upstream: bf16 GEMM output, then .float()
    NJ64 = NJ.to(tl.int64)
    boff = (rb[None, :].to(tl.int64) * NI + ii64[:, None]) * NJ64 + jj64[:, None]
    tl.store(BIAS + boff, b32, mask=rmask[:, None] & (rb[None, :] < H))


def bias_ln(module, z, cch, ending: bool, ln_arith="welford", cfg=None, out=None):
    """Return the fp32 triangle-attention bias [H, N0, N1] for bf16 z [N0, N1, C].

    With `ending`, z is read transposed and the bias is [H, N1, N0].
    """
    assert z.dim() == 3 and z.dtype == torch.bfloat16 and z.stride(-1) == 1
    C, H, HB = cch["C"], cch["H"], cch["HB"]
    if ending:
        NI, NJ, s_zi, s_zj = int(z.shape[1]), int(z.shape[0]), z.stride(1), z.stride(0)
    else:
        NI, NJ, s_zi, s_zj = int(z.shape[0]), int(z.shape[1]), z.stride(0), z.stride(1)
    la = _LN_ARITH[ln_arith]
    if la == 2:
        assert HAS_WELFORD and C == 256
    cfg = cfg or dict(BI=8, BJ=16, num_warps=8, num_stages=2)
    BI, BJ = int(cfg["BI"]), int(cfg["BJ"])
    bias = torch.empty((H, NI, NJ), dtype=torch.float32, device=z.device) if out is None else out
    assert tuple(bias.shape) == (H, NI, NJ) and bias.is_contiguous() and bias.dtype == torch.float32
    grid = (triton.cdiv(NI, BI), triton.cdiv(NJ, BJ))
    _bias_ln_kernel[grid](
        z, cch["lnw"], cch["lnb"], cch["wb"], bias, NI, NJ, s_zi, s_zj, float(cch["eps"]),
        C=C,
        H=H,
        HB=HB,
        BI=BI,
        BJ=BJ,
        LN_ARITH=la,
        num_warps=int(cfg["num_warps"]),
        num_stages=int(cfg.get("num_stages", 2)),
    )
    return bias

"""Triton kernel that fuses LayerNorm with a linear layer."""

import torch, triton, triton.language as tl
from opt_core.kernels.lnl_fused import gate_transpose  # noqa: E402,F401


_LCFG = [
    triton.Config({"BM": 64}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128}, num_warps=4, num_stages=2),
    triton.Config({"BM": 128}, num_warps=8, num_stages=2),
]


@triton.jit
def _ln_linear_kernel(
    X, Y, OUT, LNW, LNB, W, M, MB, I, J, eps,
    C: tl.constexpr,
    NOUT: tl.constexpr,
    WRITE_Y: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    BM: tl.constexpr,
    PLANES: tl.constexpr = False,
):
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    rmask = rows < M
    cols = tl.arange(0, C)
    r64 = rows.to(tl.int64)
    x = tl.load(X + r64[:, None] * C + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(x, 1) / C
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, 1) / C
    rstd = 1.0 / tl.sqrt(var + eps)
    w = tl.load(LNW + cols).to(tl.float32)
    b = tl.load(LNB + cols).to(tl.float32)
    y16 = (xc * rstd[:, None] * w[None, :] + b[None, :]).to(tl.bfloat16)
    if WRITE_Y:
        if TRANSPOSE:
            bidx = r64 // (I * J)
            rem = r64 - bidx * (I * J)
            ii = rem // J
            jj = rem - ii * J
            dst = bidx * (I * J) + jj * I + ii
        else:
            dst = r64
        tl.store(Y + dst[:, None] * C + cols[None, :], y16, mask=rmask[:, None])
    ncols = tl.arange(0, NOUT)
    wt = tl.load(W + ncols[None, :] * C + cols[:, None])
    o = tl.dot(y16, wt)
    if PLANES:
        tl.store(OUT + ncols[None, :].to(tl.int64) * M + r64[:, None], o.to(tl.bfloat16), mask=rmask[:, None])
    else:
        tl.store(OUT + r64[:, None] * NOUT + ncols[None, :], o.to(tl.bfloat16), mask=rmask[:, None])


_LN_LINEAR_TILE = {"BM": 64, "num_warps": 4, "num_stages": 2}


def ln_linear(x, ln_w, ln_b, W, eps=1e-5, write_y=False, transpose=False, planes=False):
    """Return `y = LayerNorm(x)` and `out = y @ W.T` in bf16.

    `y` is None unless `write_y` is set. `transpose` affects only `y`.

    W is [NOUT, C]. C must be 64 or 128 and NOUT a power of two >= 16. `planes` makes NOUT the first
    dimension of `out`.
    """
    squeeze = x.dim() == 3
    x4 = x.unsqueeze(0) if squeeze else x
    B, I, J, C = x4.shape
    NOUT = W.shape[0]
    xs = x4.contiguous().view(-1, C)
    M = xs.shape[0]
    out = torch.empty((NOUT, B, I, J) if planes else (B, I, J, NOUT), device=x.device, dtype=torch.bfloat16)
    y = (
        torch.empty((B, J, I, C) if transpose else (B, I, J, C), device=x.device, dtype=torch.bfloat16)
        if write_y
        else out
    )
    MB = 0 if M < 65536 else (1 if M < 400000 else 2)
    grid = (triton.cdiv(M, _LN_LINEAR_TILE["BM"]),)
    _ln_linear_kernel[grid](
        xs, y, out, ln_w, ln_b, W, M, MB, I, J, eps,
        C=C,
        NOUT=NOUT,
        WRITE_Y=bool(write_y),
        TRANSPOSE=bool(transpose),
        PLANES=bool(planes),
        **_LN_LINEAR_TILE,
    )
    if squeeze:
        out = out[:, 0] if planes else out[0]
        y = y[0] if write_y else None
    return (y if write_y else None), out


def census():
    return {"ln_linear": dict(_LN_LINEAR_TILE)}

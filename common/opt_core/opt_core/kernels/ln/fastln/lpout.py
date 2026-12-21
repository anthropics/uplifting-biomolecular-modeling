"""Row-wise LayerNorm with fp32 arithmetic and output in a caller-chosen dtype.

The kernel follows fastln.fast_layer_norm_triton, and the tiling rule is the fastln module's. Its
reduction order differs from ATen's, so results are close to ATen's but not bit-identical.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _ln_rows_lp_kernel(
    X,
    W,
    B,
    Y,
    M,
    eps,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_W: tl.constexpr,
    HAS_B: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_N)
    rmask = rows < M
    cmask = cols < N
    mask = rmask[:, None] & cmask[None, :]
    offs = rows.to(tl.int64)[:, None] * N + cols[None, :]
    x = tl.load(X + offs, mask=mask, other=0.0).to(tl.float32)
    mean = tl.sum(x, 1) / N
    d = tl.where(mask, x - mean[:, None], 0.0)
    var = tl.sum(d * d, 1) / N
    rstd = tl.div_rn(1.0, tl.sqrt_rn(var + eps))
    y = d * rstd[:, None]
    if HAS_W:
        w = tl.load(W + cols, mask=cmask, other=0.0).to(tl.float32)
        y = y * w[None, :]
    if HAS_B:
        b = tl.load(B + cols, mask=cmask, other=0.0).to(tl.float32)
        y = y + b[None, :]
    tl.store(Y + offs, y.to(Y.dtype.element_ty), mask=mask)


def _cfg(N):
    BLOCK_N = max(16, triton.next_power_of_2(N))
    if BLOCK_N <= 64:
        BLOCK_M = 4096 // BLOCK_N; nw = 8
    elif BLOCK_N <= 1024:
        BLOCK_M = max(1, 4096 // BLOCK_N); nw = 4
    elif BLOCK_N <= 4096:
        BLOCK_M = 1; nw = 8
    else:
        BLOCK_M = 1; nw = 16
    return BLOCK_N, BLOCK_M, nw


OUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def layer_norm_lp(x, normalized_shape, weight=None, bias=None, eps=1e-5, out_dtype=None):
    """Apply LayerNorm in fp32 and return the result in `out_dtype` (default: x's dtype)."""
    N = 1
    for s in normalized_shape:
        N *= int(s)
    out_dtype = x.dtype if out_dtype is None else out_dtype
    if out_dtype not in OUT_DTYPES:
        raise ValueError("layer_norm_lp: out_dtype %s not supported, expected bf16, fp16 or fp32" % out_dtype)
    xc = x.contiguous()
    M = xc.numel() // N
    y = torch.empty(xc.shape, dtype=out_dtype, device=xc.device)
    w = weight.contiguous() if weight is not None else xc
    b = bias.contiguous() if bias is not None else xc
    BLOCK_N, BLOCK_M, nw = _cfg(N)
    grid = (triton.cdiv(M, BLOCK_M),)
    _ln_rows_lp_kernel[grid](
        xc,
        w,
        b,
        y,
        M,
        float(eps),
        N=N,
        BLOCK_N=BLOCK_N,
        BLOCK_M=BLOCK_M,
        HAS_W=weight is not None,
        HAS_B=bias is not None,
        num_warps=nw,
    )
    return y.view(x.shape)

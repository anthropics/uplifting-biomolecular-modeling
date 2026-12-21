# Parts are from PyTorch's aten/src/ATen/native/cuda/layer_norm_kernel.cu (BSD-3-Clause).
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-12): normalizes blocks of rows in Triton.
"""LayerNorm forward for fp32 rows in Triton, with the same bits as PyTorch gives on a GPU."""

from __future__ import annotations

import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _add(a, b):
    """Return a + b, rounded as a step of its own."""
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], tl.float32, is_pure=True, pack=1)


@triton.jit
def _sub(a, b):
    """Return a - b, rounded as a step of its own."""
    return tl.inline_asm_elementwise("sub.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], tl.float32, is_pure=True, pack=1)


@triton.jit
def _mul(a, b):
    """Return a * b, rounded as a step of its own."""
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], tl.float32, is_pure=True, pack=1)


@triton.jit
def _rsqrt(a):
    """Return the GPU's approximation of 1 / sqrt(a), without treating a subnormal `a` as zero."""
    return tl.inline_asm_elementwise("rsqrt.approx.f32 $0, $1;", "=f,f", [a], tl.float32, is_pure=True, pack=1)


@triton.jit
def _halves(a):
    """Return the left and right halves of a 2D block."""
    return a.reshape(a.shape[0], 2, a.shape[1] // 2).permute(0, 2, 1).split()


@triton.jit
def _online_sum(val, mean, sigma2, new_count: tl.constexpr):
    """Update a group's mean and sum of squared deviations with one more value. Follows cuWelfordOnlineSum."""
    delta = _sub(val, mean)
    new_mean = tl.fma(delta, 1.0 / new_count, mean)
    return new_mean, tl.fma(delta, _sub(val, new_mean), sigma2)


@triton.jit
def _combine(mean_b, sigma2_b, count_b: tl.constexpr, mean_a, sigma2_a, count_a: tl.constexpr):
    """Merge two groups' means and sums of squared deviations. Follows cuWelfordCombine."""
    delta = _sub(mean_b, mean_a)
    n_a = count_a / (count_a + count_b)
    n_b = count_b / (count_a + count_b)
    mean = tl.fma(n_a, mean_a, _mul(n_b, mean_b))
    sigma2 = tl.fma(_mul(_mul(delta, delta), count_a), n_b, _add(sigma2_a, sigma2_b))
    return mean, sigma2


@triton.jit
def _row_stats(x):
    """Return the mean and variance of each row, as [BM, 1] blocks. Follows compute_stats."""
    C: tl.constexpr = x.shape[1]

    # Each of PyTorch's threads takes four consecutive values, in order.
    even, odd = x.reshape(x.shape[0], C // 4, 2, 2).split()
    x0, x2 = even.split()
    x1, x3 = odd.split()
    mean, sigma2 = _online_sum(x0, 0.0, 0.0, 1)
    mean, sigma2 = _online_sum(x1, mean, sigma2, 2)
    mean, sigma2 = _online_sum(x2, mean, sigma2, 3)
    mean, sigma2 = _online_sum(x3, mean, sigma2, 4)

    # Merge the first warp's 32 threads, half into half, until one is left. With C = 64, the last 16 are empty.
    if C == 64:
        mean, sigma2 = _combine(mean, sigma2, 4.0, 0.0, 0.0, 0.0)
    for level in tl.static_range(4 if C == 64 else 5):
        mean_b, mean_a = _halves(mean)
        sigma2_b, sigma2_a = _halves(sigma2)
        mean, sigma2 = _combine(mean_b, sigma2_b, 4.0 * 2**level, mean_a, sigma2_a, 4.0 * 2**level)

    # The other warps are empty, and one merge stands for them all. It matters when the mean is huge or -0.
    mean, sigma2 = _combine(mean, sigma2, C, 0.0, 0.0, 0.0)
    return mean, _mul(sigma2, 1.0 / C)


@triton.jit
def ln_rows(x, g, b, eps, AFFINE: tl.constexpr):
    """Return the LayerNorm of each row of `x`, a [BM, C] fp32 block with C = 64 or 128.

    `g` and `b` are the [C] fp32 weight and bias. AFFINE is 0 if the layer has neither, 1 if it has
    only the weight, and 3 if it has both.

    Follows vectorized_layer_norm_kernel_impl in PyTorch's aten/src/ATen/native/cuda/layer_norm_kernel.cu.
    """
    mean, variance = _row_stats(x)
    rstd = _rsqrt(_add(variance, tl.cast(eps, tl.float32)))
    y = _mul(rstd, _sub(x, mean))
    if AFFINE == 3:
        y = tl.fma(g[None, :], y, b[None, :])
    elif AFFINE == 1:
        y = _mul(g[None, :], y)
    return y


@triton.jit
def _ln_kernel(
    X,
    G,
    Bt,
    Y,
    rows,
    stride_row,
    eps,
    C: tl.constexpr,
    BM: tl.constexpr,
    AFFINE: tl.constexpr,
    OUT_BF16: tl.constexpr,
):
    pid = tl.program_id(0)
    r = pid * BM + tl.arange(0, BM)
    c = tl.arange(0, C)
    msk = r < rows
    x = tl.load(X + r[:, None].to(tl.int64) * stride_row + c[None, :], mask=msk[:, None], other=0.0).to(tl.float32)
    if AFFINE & 1:
        g = tl.load(G + c).to(tl.float32)
    else:
        g = tl.zeros((C,), dtype=tl.float32) + 1.0
    if AFFINE & 2:
        b = tl.load(Bt + c).to(tl.float32)
    else:
        b = tl.zeros((C,), dtype=tl.float32)
    y = ln_rows(x, g, b, eps, AFFINE)
    if OUT_BF16:
        y = y.to(tl.bfloat16)
    tl.store(Y + r[:, None].to(tl.int64) * C + c[None, :], y, mask=msk[:, None])


def layer_norm_triton(
    x2d: torch.Tensor, weight, bias, eps: float = 1e-5, out_dtype=torch.float32, BM: int = 16, num_warps: int = 4
) -> torch.Tensor:
    """Apply LayerNorm to a [rows, C] tensor with unit column stride, matching torch."""
    rows, C = int(x2d.shape[0]), int(x2d.shape[1])
    assert C in (64, 128) and x2d.stride(1) == 1
    aff = (1 if weight is not None else 0) | (2 if bias is not None else 0)
    assert aff in (0, 1, 3)
    y = torch.empty((rows, C), dtype=out_dtype, device=x2d.device)
    g = weight if weight is not None else x2d
    b = bias if bias is not None else x2d
    grid = (triton.cdiv(rows, BM),)
    _ln_kernel[grid](
        x2d,
        g,
        b,
        y,
        rows,
        x2d.stride(0),
        float(np.float32(eps)),
        C=C,
        BM=BM,
        AFFINE=aff,
        OUT_BF16=(out_dtype == torch.bfloat16),
        num_warps=num_warps,
    )
    return y

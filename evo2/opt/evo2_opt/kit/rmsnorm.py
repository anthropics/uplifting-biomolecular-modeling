# Restates code from vortex's layers.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-11): computes RMSNorm in Triton kernels.
"""Bit-identical Triton RMSNorm for vortex, with residual-add and FP8 e4m3 variants.

Follows vortex/model/layers.py RMSNorm.forward, rounding to bf16 after each op as upstream's bf16
tensor ops do. For contiguous bf16 rows, the norm is computed as in
aten/src/ATen/native/cuda/Reduce.cuh + ReduceNormKernel.cu: gpu_reduce_kernel<BFloat16, BFloat16
out>, NormTwoOps<BFloat16, float, BFloat16>. Each thread follows
input_vectorized_thread_reduce_impl: four accumulators per thread, acc_j <- acc_j + x*x over that
thread's vectors in order (fp32; nvcc contracts it to one FFMA; x*x is exact for bf16 x, so fused
and unfused agree on every normal value and only the fused form keeps subnormal squares — the kernel
uses fma.rn.f32); then value = ((acc_0 + acc_1) + acc_2) + acc_3.

Also provides rmsnorm_forward_e4m3(x, scale, eps, q_out, q_scale, amax[, bf16_out]): the same output cast
to e4m3 the way Transformer Engine's quantizer casts it, written into the following FP8 projection's
input buffer (fp8emit.proj_norm), optionally the bf16 output as well.

The reduction reproduces torch 2.7.1's CUDA reduce for the sizes and layouts that `served()`
accepts: the kernel follows ATen's partial-sum ownership (setReduceConfig) and tree (block_y_reduce,
block_x_reduce) exactly.

The e4m3 variant then applies Transformer Engine's cast to `out`: e4m3(fp32(out) * scale_fwd) with
saturation (cvt.rn.satfinite.e4m3x2.f32), scale_fwd = the projection's
fp8_meta["scaling_fwd"].scale[0] (static while grad is disabled).

Every fp32 operation is inline PTX with round-to-nearest and WITHOUT flush-to-zero (fma.rn.f32,
add.rn.f32, mul.rn.f32, div.rn.f32, sqrt.rn.f32), as in ATen's build; Triton's own lowering of *, /,
tl.math.* flushes subnormals.

With subnormal squares only the fused multiply-add matches ATen (a `sum` of separately rounded
products is a different computation there) — hence fma.rn.f32 and the .rn PTX without flush-to-zero
in place of Triton's default lowering.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from evo2_opt.kit import sums
from evo2_opt.kit.rmsnorm_rule import CHUNK, aten_partials, row_rule


@triton.jit
def _fma_rn(a, b, c):
    return tl.inline_asm_elementwise(
        "fma.rn.f32 $0, $1, $2, $3;", "=f,f,f,f", [a, b, c], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _add_rn(a, b):
    return tl.inline_asm_elementwise("add.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise("mul.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _div_rn(a, b):
    return tl.inline_asm_elementwise("div.rn.f32 $0, $1, $2;", "=f,f,f", [a, b], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _sqrt_rn(a):
    return tl.inline_asm_elementwise("sqrt.rn.f32 $0, $1;", "=f,f", [a], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _pair_sum(p, N: tl.constexpr):
    a, b = tl.split(tl.reshape(p, (N, 2)))
    return _add_rn(a, b)


@triton.jit
def _halve(p, N: tl.constexpr):
    a, b = tl.split(tl.permute(tl.reshape(p, (2, N)), (1, 0)))
    return _add_rn(a, b)


@triton.jit
def _row_sumsq(base, H: tl.constexpr, T: tl.constexpr):
    t = tl.arange(0, T)
    slot = tl.arange(0, 4)
    tile = t[:, None] * 4 + slot[None, :]
    acc = tl.zeros((T, 4), dtype=tl.float32)
    for i in tl.static_range(H // (4 * T)):
        x = tl.load(base + tile + 4 * T * i).to(tl.float32)
        acc = _fma_rn(x, x, acc)
    lo, hi = tl.split(tl.permute(tl.reshape(acc, (T, 2, 2)), (0, 2, 1)))
    a0, a1 = tl.split(lo)
    a2, a3 = tl.split(hi)
    p = _add_rn(_add_rn(_add_rn(a0, a1), a2), a3)
    if T >= 512:
        p = _halve(p, 256)
    if T >= 256:
        p = _halve(p, 128)
    if T >= 128:
        p = _halve(p, 64)
    if T >= 64:
        p = _halve(p, 32)
    p = _pair_sum(p, 16)
    p = _pair_sum(p, 8)
    p = _pair_sum(p, 4)
    p = _pair_sum(p, 2)
    return _pair_sum(p, 1)


@triton.jit
def _rmsnorm_kernel(
    x_ptr,
    w_ptr,
    o_ptr,
    q_ptr,
    qscale_ptr,
    amax_ptr,
    inv_sqrt_h,
    eps,
    H: tl.constexpr,
    T: tl.constexpr,
    CH: tl.constexpr,
    EMIT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    base = x_ptr + row * H
    ss = _row_sumsq(base, H, T)
    nb = _sqrt_rn(ss).to(tl.bfloat16)
    d = _mul_rn(nb.to(tl.float32), inv_sqrt_h).to(tl.bfloat16).to(tl.float32)
    d = _add_rn(d, eps).to(tl.bfloat16).to(tl.float32)
    dd = tl.broadcast_to(d, (CH,))
    if EMIT != 0:
        qs = tl.load(qscale_ptr)
        largest = tl.zeros((CH,), tl.float32)
    offs = tl.arange(0, CH)
    for c in tl.static_range(H // CH):
        x = tl.load(base + c * CH + offs).to(tl.float32)
        y = _div_rn(x, dd).to(tl.bfloat16).to(tl.float32)
        w = tl.load(w_ptr + c * CH + offs).to(tl.float32)
        o = _mul_rn(w, y).to(tl.bfloat16)
        if EMIT != 1:
            tl.store(o_ptr + row * H + c * CH + offs, o)
        if EMIT != 0:
            tl.store(q_ptr + row * H + c * CH + offs, _mul_rn(o.to(tl.float32), qs).to(tl.float8e4nv))
            largest = tl.maximum(largest, tl.abs(o.to(tl.float32)))
    if EMIT != 0:
        tl.atomic_max(amax_ptr, tl.max(largest), sem="relaxed")


NUM_WARPS = 4


def served(x: torch.Tensor, scale: torch.Tensor) -> bool:
    """Return whether this module reproduces upstream bit for bit on these inputs."""
    H = x.shape[-1]
    return (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and scale.dtype == torch.bfloat16
        and scale.numel() == H
        and scale.is_contiguous()
        and x.is_contiguous()
        and x.data_ptr() % 8 == 0
        and H > 0
        and row_rule(x.numel() // H, H) is not None
        and sums.as_expected()
    )


def rmsnorm_forward(x: torch.Tensor, scale: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute vortex RMSNorm.forward(x) bit for bit, bf16 in and out.

    Callers must first check that these inputs are supported, as they are not validated.
    """
    H = x.shape[-1]
    rows = x.numel() // H
    out = torch.empty_like(x)
    _rmsnorm_kernel[(rows,)](
        x,
        scale,
        out,
        out,
        scale,
        None,
        float(H ** (-1.0 / 2)),
        float(eps),
        H=H,
        T=aten_partials(rows, H),
        CH=CHUNK,
        EMIT=0,
        num_warps=NUM_WARPS,
    )
    return out


def rmsnorm_forward_e4m3(
    x: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    q_out: torch.Tensor,
    q_scale: torch.Tensor,
    amax: torch.Tensor,
    bf16_out: torch.Tensor | None = None,
):
    """Writes e4m3(fp32(RMSNorm.forward(x)) * q_scale) with saturation into q_out ((rows, H) float8_e4m3fn or uint8 storage of it) — the bytes
    Transformer Engine's quantizer produces from the bf16 RMSNorm output with scale = q_scale (a 1-element fp32 tensor).  With bf16_out given,
    the bf16 output is written as well.  Requires served(x, scale)."""
    H = x.shape[-1]
    rows = x.numel() // H
    q = q_out.view(torch.float8_e4m3fn) if q_out.dtype == torch.uint8 else q_out
    o = bf16_out if bf16_out is not None else x
    _rmsnorm_kernel[(rows,)](
        x,
        scale,
        o,
        q,
        q_scale,
        amax,
        float(H ** (-1.0 / 2)),
        float(eps),
        H=H,
        T=aten_partials(rows, H),
        CH=CHUNK,
        EMIT=2 if bf16_out is not None else 1,
        num_warps=NUM_WARPS,
    )
    return q_out


@triton.jit
def _add_rmsnorm_kernel(
    a_ptr, bias_ptr, u_ptr, s_ptr, w_ptr, y_ptr, q_ptr, qscale_ptr, amax_ptr, inv_sqrt_h, eps,
    H: tl.constexpr,
    T: tl.constexpr,
    CH: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    EMIT: tl.constexpr,
):
    """Compute s = (a + bias) + u and y = RMSNorm(s), one program per row.

    The barrier makes the stores to s visible before s is re-read.
    """
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, CH)
    for c in tl.static_range(H // CH):
        a = tl.load(a_ptr + row * H + c * CH + offs).to(tl.float32)
        r = tl.load(u_ptr + row * H + c * CH + offs).to(tl.float32)
        if HAS_BIAS:
            a = _add_rn(a, tl.load(bias_ptr + c * CH + offs).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        tl.store(s_ptr + row * H + c * CH + offs, _add_rn(a, r).to(tl.bfloat16))
    tl.debug_barrier()
    ss = _row_sumsq(s_ptr + row * H, H, T)
    nb = _sqrt_rn(ss).to(tl.bfloat16)
    d = _mul_rn(nb.to(tl.float32), inv_sqrt_h).to(tl.bfloat16).to(tl.float32)
    d = _add_rn(d, eps).to(tl.bfloat16).to(tl.float32)
    dd = tl.broadcast_to(d, (CH,))
    if EMIT != 0:
        qs = tl.load(qscale_ptr)
        largest = tl.zeros((CH,), tl.float32)
    for c in tl.static_range(H // CH):
        sf = tl.load(s_ptr + row * H + c * CH + offs).to(tl.float32)
        yv = _div_rn(sf, dd).to(tl.bfloat16).to(tl.float32)
        w = tl.load(w_ptr + c * CH + offs).to(tl.float32)
        o = _mul_rn(w, yv).to(tl.bfloat16)
        if EMIT != 1:
            tl.store(y_ptr + row * H + c * CH + offs, o)
        if EMIT != 0:
            tl.store(q_ptr + row * H + c * CH + offs, _mul_rn(o.to(tl.float32), qs).to(tl.float8e4nv))
            largest = tl.maximum(largest, tl.abs(o.to(tl.float32)))
    if EMIT != 0:
        tl.atomic_max(amax_ptr, tl.max(largest), sem="relaxed")


def served_add(a: torch.Tensor, u: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None = None) -> bool:
    return (
        a.shape == u.shape
        and a.dtype == torch.bfloat16
        and a.is_contiguous()
        and a.data_ptr() % 8 == 0
        and served(u, scale)
        and (bias is None or (bias.dtype == torch.bfloat16 and bias.is_contiguous() and bias.numel() == u.shape[-1]))
    )


def add_rmsnorm(a: torch.Tensor, bias: torch.Tensor | None, u: torch.Tensor, scale: torch.Tensor, eps: float):
    """Return (s, y) with s = (a + bias) + u and y = RMSNorm(s).

    Callers must check served_add(a, u, scale, bias) first, as inputs are not validated.
    """
    H = u.shape[-1]
    rows = u.numel() // H
    s = torch.empty_like(u)
    y = torch.empty_like(u)
    _add_rmsnorm_kernel[(rows,)](
        a, bias if bias is not None else scale, u, s, scale, y, y, scale, None, float(H ** (-1.0 / 2)), float(eps),
        H=H,
        T=aten_partials(rows, H),
        CH=CHUNK,
        HAS_BIAS=bias is not None,
        EMIT=0,
        num_warps=NUM_WARPS,
    )
    return s, y


def add_rmsnorm_e4m3(
    a: torch.Tensor, u: torch.Tensor, scale: torch.Tensor, eps: float, q_out: torch.Tensor, q_scale: torch.Tensor, amax
) -> torch.Tensor:
    """Return s = a + u and write e4m3(RMSNorm(s) * q_scale) into `q_out`.

    Callers must check served_add(a, u, scale) first, as inputs are not validated.
    """
    H = u.shape[-1]
    rows = u.numel() // H
    s = torch.empty_like(u)
    q = q_out.view(torch.float8_e4m3fn) if q_out.dtype == torch.uint8 else q_out
    _add_rmsnorm_kernel[(rows,)](
        a, scale, u, s, scale, s, q, q_scale, amax, float(H ** (-1.0 / 2)), float(eps),
        H=H,
        T=aten_partials(rows, H),
        CH=CHUNK,
        HAS_BIAS=False,
        EMIT=1,
        num_warps=NUM_WARPS,
    )
    return s

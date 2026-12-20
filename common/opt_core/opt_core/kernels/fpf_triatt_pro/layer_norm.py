# From Protenix's protenix/model/layer_norm/kernel/layer_norm_cuda_kernel.cu (Apache-2.0).
# Copyright 2024 ByteDance and/or its affiliates.
# Copyright 2020 The OneFlow Authors.
# Copyright 2021- HPC-AI Technology Inc.
# Modified by Anthropic PBC (last changed 2026-12-12): ports the forward pass to Triton, for rows of 256 values.
"""Protenix's fast LayerNorm (protenix/model/layer_norm, Apache-2.0) as a Triton function."""

import triton
import triton.language as tl


# These five fp32 operations treat subnormal inputs and results as zero.
@triton.jit
def _add(a, b):
    return tl.inline_asm_elementwise("add.rn.ftz.f32 $0, $1, $2;", "=f,f,f", [a, b], tl.float32, True, 1)


@triton.jit
def _sub(a, b):
    return tl.inline_asm_elementwise("sub.rn.ftz.f32 $0, $1, $2;", "=f,f,f", [a, b], tl.float32, True, 1)


@triton.jit
def _mul(a, b):
    return tl.inline_asm_elementwise("mul.rn.ftz.f32 $0, $1, $2;", "=f,f,f", [a, b], tl.float32, True, 1)


@triton.jit
def _fma(a, b, c):
    return tl.inline_asm_elementwise("fma.rn.ftz.f32 $0, $1, $2, $3;", "=f,f,f,f", [a, b, c], tl.float32, True, 1)


@triton.jit
def _rsqrt(a):
    return tl.inline_asm_elementwise("rsqrt.approx.ftz.f32 $0, $1;", "=f,f", [a], tl.float32, True, 1)


@triton.jit
def _element(groups, i: tl.constexpr):
    """Return groups[:, :, i]."""
    bits = tl.where(tl.arange(0, 8)[None, None, :] == i, groups.to(tl.int32, bitcast=True), 0)
    return tl.sum(bits, 2).to(tl.float32, bitcast=True)


@triton.jit
def _partner(values, mask: tl.constexpr):
    """Return values [rows, 32] with each column j swapped with column j ^ mask. The mask has one bit set."""
    pairs = tl.reshape(values, (values.shape[0], 16 // mask, 2, mask)).to(tl.int32, bitcast=True)
    swapped = pairs ^ tl.xor_sum(pairs, 2, keep_dims=True)
    return tl.reshape(swapped, values.shape).to(tl.float32, bitcast=True)


@triton.jit
def layer_norm_256(x, weight, bias, eps):
    """Return the LayerNorm of each row of x [rows, 256], with weight and bias [256], all in fp32.

    For inputs that came from bf16, the result, once rounded to bf16, has FusedLayerNorm's bits.
    """
    # This follows LayerNormForwardV2, which splits each row into 32 groups of 8 consecutive values.
    groups = tl.reshape(x, (x.shape[0], 32, 8))

    # As in WelfordOnline, find each group's mean and its sum of squared deviations, m2.
    mean = tl.zeros((x.shape[0], 32), tl.float32)
    m2 = tl.zeros_like(mean)
    for i in tl.static_range(8):
        value = _element(groups, i)
        delta = _sub(value, mean)
        mean = _fma(delta, 1.0 / (i + 1), mean)
        m2 = _fma(delta, _sub(value, mean), m2)

    # As in WelfordWarpAllReduce, combine the groups that are 16, 8, 4, 2 and then 1 apart.
    count = 8.0
    for step in tl.static_range(5):
        delta = _sub(_partner(mean, 16 >> step), mean)
        mean = _fma(delta, 0.5, mean)
        m2 = _add(m2, _fma(_mul(_mul(delta, delta), count), 0.5, _partner(m2, 16 >> step)))
        count *= 2

    # Normalize each group with its own copy of the row's mean and m2. The copies can differ by rounding.
    variance = tl.maximum(_mul(m2, 1.0 / 256), 0.0)
    inv_std = _rsqrt(_add(variance, eps))
    normalized = _mul(_sub(groups, mean[:, :, None]), inv_std[:, :, None])
    return _fma(tl.reshape(normalized, x.shape), weight[None, :], bias[None, :])

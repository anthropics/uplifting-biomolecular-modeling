# Restates code from vortex's model.py and engine.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): rewrites the filter's decode step as
# one Triton kernel.
"""Triton kernel for one decode step of a Hyena block's filter.

Follows vtx 1.1.0 `HyenaCascade.sequential_forward`.

Launch with enable_fp_fusion=False to match upstream's rounding. Input and output state buffers must
not alias, since the state shift would race.

bf16 products are computed in fp32 and rounded once to bf16 (== torch's bf16 mul). `torch.sum` over
the filter taps (N contiguous fp32 values, N <= 128) is reproduced in ATen Reduce.cuh order: L =
min(lastpow2(N), 32) threads, thread t owns elements t, t+L, t+2L, t+3L in four accumulators that
start at +0.0f, folded ((acc0+acc1)+acc2)+acc3, then the shfl-down pairwise tree over lanes
(adjacent pairs first).
"""

import triton
import triton.language as tl


@triton.jit
def _bf16r(x):
    """Round fp32 to bf16 and back, as torch's `.to(torch.bfloat16)` does."""
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _lane_tree(v, BLOCK_C: tl.constexpr, L: tl.constexpr):
    """Sum each row of `v` by repeatedly adding adjacent pairs."""
    if L >= 2:
        a, b = tl.split(tl.reshape(v, [BLOCK_C, L // 2, 2]))
        v = a + b
    if L >= 4:
        a, b = tl.split(tl.reshape(v, [BLOCK_C, L // 4, 2]))
        v = a + b
    if L >= 8:
        a, b = tl.split(tl.reshape(v, [BLOCK_C, L // 8, 2]))
        v = a + b
    if L >= 16:
        a, b = tl.split(tl.reshape(v, [BLOCK_C, L // 16, 2]))
        v = a + b
    if L >= 32:
        a, b = tl.split(tl.reshape(v, [BLOCK_C, L // 32, 2]))
        v = a + b
    return tl.reshape(v, [BLOCK_C])


@triton.jit
def _outer_fir(Z, z_sb, z_sc, WS, SS, SSO, ss_sb, ss_sc, ss_sk, b, j, cm):
    """Apply a 3-tap FIR to channels `j`, as in engine.step_fir."""
    u = tl.load(Z + b * z_sb + j * z_sc, mask=cm, other=0.0).to(tl.float32)
    w0 = tl.load(WS + j * 3 + 0, mask=cm, other=0.0)
    w1 = tl.load(WS + j * 3 + 1, mask=cm, other=0.0)
    h0 = tl.load(WS + j * 3 + 2, mask=cm, other=0.0)
    off = b * ss_sb + j * ss_sc
    s0 = tl.load(SS + off, mask=cm, other=0.0)
    s1 = tl.load(SS + off + ss_sk, mask=cm, other=0.0)
    a0 = (s0 * w0) + 0.0
    a1 = (s1 * w1) + 0.0
    y = (h0 * u) + (a0 + a1)
    tl.store(SSO + off, s1, mask=cm)
    tl.store(SSO + off + ss_sk, u, mask=cm)
    return _bf16r(y)


@triton.jit
def _hyena_decode_step(
    Z, z_sb, z_sc,
    MAP,
    WS,
    SS, SSO, ss_sb, ss_sc, ss_sk,
    WI, BI,
    SI, SIO, si_sb, si_sc, si_sk,
    PO, RE, DD,
    SR, SRO, sr_sb, sr_sc, sr_sk,
    Y, y_sb, y_sc,
    H, CPG,
    MODE: tl.constexpr,
    NI: tl.constexpr,
    L: tl.constexpr,  # Reduction lanes: the largest power of two <= min(NI, 32), to match torch's sum order.
    GATED_BIAS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    c = pid * BLOCK_C + tl.arange(0, BLOCK_C)
    cm = c < H

    j2 = tl.load(MAP + c, mask=cm, other=0)
    j1 = tl.load(MAP + H + c, mask=cm, other=0)
    jv = tl.load(MAP + 2 * H + c, mask=cm, other=0)
    x2 = _outer_fir(Z, z_sb, z_sc, WS, SS, SSO, ss_sb, ss_sc, ss_sk, b, j2, cm)
    x1 = _outer_fir(Z, z_sb, z_sc, WS, SS, SSO, ss_sb, ss_sc, ss_sk, b, j1, cm)
    v = _outer_fir(Z, z_sb, z_sc, WS, SS, SSO, ss_sb, ss_sc, ss_sk, b, jv, cm)

    x1v = _bf16r(x1 * v)

    if MODE == 0:
        g = c // CPG
        t = tl.arange(0, L)
        row = SI + b * si_sb + c[:, None] * si_sc
        wrow = WI + g[:, None] * (NI + 1)
        # Adding 0.0 turns -0.0 into +0.0, matching torch's accumulators.
        # Requires NI <= 4 * L, since each lane sums only four elements.
        n0 = t[None, :]
        m0 = cm[:, None] & (n0 < NI)
        vs = (tl.load(row + n0 * si_sk, mask=m0, other=0.0) * tl.load(wrow + n0, mask=m0, other=0.0)) + 0.0
        n1 = L + t[None, :]
        m1 = cm[:, None] & (n1 < NI)
        vs = vs + ((tl.load(row + n1 * si_sk, mask=m1, other=0.0) * tl.load(wrow + n1, mask=m1, other=0.0)) + 0.0)
        n2 = 2 * L + t[None, :]
        m2 = cm[:, None] & (n2 < NI)
        vs = vs + ((tl.load(row + n2 * si_sk, mask=m2, other=0.0) * tl.load(wrow + n2, mask=m2, other=0.0)) + 0.0)
        n3 = 3 * L + t[None, :]
        m3 = cm[:, None] & (n3 < NI)
        vs = vs + ((tl.load(row + n3 * si_sk, mask=m3, other=0.0) * tl.load(wrow + n3, mask=m3, other=0.0)) + 0.0)
        s = _lane_tree(vs, BLOCK_C, L)
        h0 = tl.load(WI + g * (NI + 1) + NI, mask=cm, other=0.0)
        y = (h0 * x1v) + s
        if GATED_BIAS:
            bi = tl.load(BI + c, mask=cm, other=0.0)
            y = y + (bi * x1v)
        out = _bf16r(_bf16r(y) * x2)
        k = tl.arange(0, 4 * L)[None, :]
        nxt = tl.load(row + (k + 1) * si_sk, mask=cm[:, None] & ((k + 1) < NI), other=0.0)
        newst = tl.where(k == (NI - 1), x1v[:, None], nxt)
        tl.store(SIO + b * si_sb + c[:, None] * si_sc + k * si_sk, newst, mask=cm[:, None] & (k < NI))
    else:
        t = tl.arange(0, L)[None, :]  # The IIR path requires L == NI, the state size.
        m = cm[:, None] & (t < NI)
        soff = b * sr_sb + c[:, None] * sr_sc + t * sr_sk
        st = tl.load(SR + soff, mask=m, other=0.0)
        po = tl.load(PO + c[:, None] * NI + t, mask=m, other=0.0)
        re = tl.load(RE + c[:, None] * NI + t, mask=m, other=0.0)
        st = (po * st) + x1v[:, None]
        tl.store(SRO + soff, st, mask=m)
        res = _lane_tree((re * st) + 0.0, BLOCK_C, L)
        d = tl.load(DD + c, mask=cm, other=0.0).to(tl.float32)
        out = x2 * (res + _bf16r(d * x1v))
    tl.store(Y + b * y_sb + c * y_sc, out.to(tl.bfloat16), mask=cm)

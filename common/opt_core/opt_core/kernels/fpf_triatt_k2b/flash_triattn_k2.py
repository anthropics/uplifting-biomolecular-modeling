"""Flash triangle attention with pair bias in Triton, forward only.

Replaces triangle_attention from cuequivariance_torch (cuEq) for calls with return_aux=False:

    out = softmax(scale * q @ k^T + bias - 1e9 * ~mask) @ v

For fp32 inputs, both matmuls use `input_precision`, tf32 by default.

Uses the same kernels as opt_core/kernels/flash_triattn.py, with per-GPU config tables loadable from
PF_TRIATTN_TABLE. Credit: the authors of that flash triangle-attention kernel.

Shapes:  q [B, N, H, SQ, D], k/v [B, N, H, SK, D] (bf16/fp16, arbitrary strides with stride(-1)==1),
bias [B, 1, H, SQ, SK] (cast to fp32; shared across the row dimension N), mask [B, N, 1, 1, SK] bool
(True = keep), out [B, N, H, SQ, D] contiguous, dtype = q.dtype  (exactly what cuEq returns for a
5-D input with return_aux=False; for <5-D inputs cuEq prepends singleton dims and returns the 5-D
result -- mimicked here).

Numerics: bf16 tensor-core products with fp32 accumulation, fp32 online softmax, P cast to v.dtype
for the PV product (the cuEq / FlashAttention scheme); logits s = scale*q.k + bias formed in fp32
exactly as the reference orders them.

Bias: one prep pass per call writes an fp32 copy with unit key stride (cuEq makes the same
contiguous copy of the model's permuted view) and, for S_kv >= 256, a 16-bit copy plus per-block
flags qualifying the fp32->16-bit cast was lossless; the attention kernel then reads the 16-bit
tiles (half the L2 traffic) and reconstructs the identical fp32 values, else the fp32 tiles.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice as _libdevice

    _HAS_LIBDEVICE = True
except Exception:  # pragma: no cover
    try:
        from triton.language.extra.cuda import libdevice as _libdevice

        _HAS_LIBDEVICE = True
    except Exception:
        _libdevice = None
        _HAS_LIBDEVICE = False

__all__ = [
    "flash_triangle_attention",
    "flash_supported",
    "reference_triangle_attention",
    "pick_config",
    "fast_launch_stats",
]

_LOG2E = 1.4426950408889634
_MASK_NEG = 1.0e9  # cuEq / stock additive mask value


@triton.jit
def _bias_prep(
    Bias, Out32, Out16, Flags,
    sbb, sbh, sbq, sbk,
    H, SQ, SK, SKp, NQB,
    PB: tl.constexpr,
    PK: tl.constexpr,
    MAKE16: tl.constexpr,
):
    """Copy a block of bias rows to a padded fp32 buffer with unit key stride.

    If MAKE16 is set, also write a 16-bit copy and record in Flags whether the cast was lossless.
    """
    pid_q = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = (pid_bh // H).to(tl.int64)
    h = (pid_bh % H).to(tl.int64)
    rows = pid_q * PB + tl.arange(0, PB)
    rmask = rows < SQ
    src = Bias + b * sbb + h * sbh
    dst = pid_bh.to(tl.int64) * SQ * SKp
    nbad = tl.zeros([PB], dtype=tl.int32)
    for k0 in range(0, SK, PK):
        cols = k0 + tl.arange(0, PK)
        m2 = rmask[:, None] & (cols < SK)[None, :]
        w2 = rmask[:, None] & (cols < SKp)[None, :]  # Zero-fill the padding columns so the buffer is deterministic.
        x = tl.load(src + rows[:, None] * sbq + cols[None, :] * sbk, mask=m2, other=0.0).to(tl.float32)
        o = dst + rows[:, None] * SKp + cols[None, :]
        tl.store(Out32 + o, x, mask=w2)
        if MAKE16:
            x16 = x.to(Out16.dtype.element_ty)
            tl.store(Out16 + o, x16, mask=w2)
            nbad += tl.sum((x16.to(tl.float32) != x).to(tl.int32), 1)
    if MAKE16:
        ok = (tl.sum(nbad, 0) == 0).to(tl.int32)
        tl.store(Flags + pid_bh * NQB + pid_q, ok)


@triton.jit
def _row_step(
    acc,
    m_i,
    l_i,
    q,
    k_base,
    v_base,
    m_base,
    k_lo,
    v_lo,
    m_lo,
    k_off,
    v_off,
    m_off,
    s_bias,  # [BM, BN] fp32 bias tile, scaled by log2e when EXP_MODE == 1.
    kvm,
    qk_scale,
    MASK_N: tl.constexpr,
    APPLY_MASK: tl.constexpr,
    EXP_MODE: tl.constexpr,
    IP: tl.constexpr,
):
    if MASK_N:
        k = tl.load(k_base + k_lo + k_off, mask=kvm[:, None], other=0.0)
        v = tl.load(v_base + v_lo + v_off, mask=kvm[:, None], other=0.0)
    else:
        k = tl.load(k_base + k_lo + k_off)
        v = tl.load(v_base + v_lo + v_off)
    s = tl.dot(q, tl.trans(k), input_precision=IP)
    s = s * qk_scale + s_bias
    if APPLY_MASK:
        if MASK_N:
            mk = tl.load(m_base + m_lo + m_off, mask=kvm, other=1)
        else:
            mk = tl.load(m_base + m_lo + m_off)
        # cuEq/stock semantics: logit += -1e9 for masked keys (|logit| << ulp(1e9) so the fp32 sum IS -1e9); a select is
        # used so that a fully-masked row cannot overflow and yields the uniform average like the additive form does in fp32.
        if EXP_MODE == 1:
            s = tl.where(mk[None, :] != 0, s, -1.4426950408889634e9)
        else:
            s = tl.where(mk[None, :] != 0, s, -1.0e9)
    if MASK_N:
        s = tl.where(kvm[None, :], s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, 1))
    # NOTE: the difference (s - m) is formed BEFORE any scaling so that an unchanged running max
    # gives alpha == 1 exactly and a fully-masked row (all logits == -1e9 == m) gives p == 1 exactly
    # (uniform average, cuEq semantics).
    if EXP_MODE == 0:
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
    elif EXP_MODE == 1:
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s - m_new[:, None])
    else:
        alpha = _libdevice.exp(m_i - m_new)
        p = _libdevice.exp(s - m_new[:, None])
    l_new = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None]
    acc = tl.dot(p.to(v.dtype), v, acc, input_precision=IP)
    return acc, m_new, l_new


@triton.jit
def _attend(
    q0, q1, q2, q3,
    kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, mb0, mb1, mb2, mb3,
    bias_bh, b_off, k_off, v_off, m_off, offs_n,
    skk, svk, smk, sbq,
    SEQ_K, qk_scale2, bias_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
    APPLY_MASK: tl.constexpr,
    EXP_MODE: tl.constexpr,
    IP: tl.constexpr,
):
    acc0 = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    m0 = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    l0 = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc1 = acc0
    m1 = m0
    l1 = l0
    acc2 = acc0
    m2 = m0
    l2 = l0
    acc3 = acc0
    m3 = m0
    l3 = l0
    kv_all = offs_n < BLOCK_N
    hi = (SEQ_K // BLOCK_N) * BLOCK_N
    for start_n in range(0, hi, BLOCK_N):
        s_bias = tl.load(bias_bh + start_n + b_off).to(tl.float32) * bias_scale
        k_lo = start_n * skk
        v_lo = start_n * svk
        m_lo = start_n * smk
        acc0, m0, l0 = _row_step(
            acc0, m0, l0, q0, kb0, vb0, mb0, k_lo, v_lo, m_lo, k_off, v_off, m_off, s_bias, kv_all, qk_scale2,
            MASK_N=False,
            APPLY_MASK=APPLY_MASK,
            EXP_MODE=EXP_MODE,
            IP=IP,
        )
        if ROWS >= 2:
            acc1, m1, l1 = _row_step(
                acc1, m1, l1, q1, kb1, vb1, mb1, k_lo, v_lo, m_lo, k_off, v_off, m_off, s_bias, kv_all, qk_scale2,
                MASK_N=False,
                APPLY_MASK=APPLY_MASK,
                EXP_MODE=EXP_MODE,
                IP=IP,
            )
        if ROWS >= 4:
            acc2, m2, l2 = _row_step(
                acc2, m2, l2, q2, kb2, vb2, mb2, k_lo, v_lo, m_lo, k_off, v_off, m_off, s_bias, kv_all, qk_scale2,
                MASK_N=False,
                APPLY_MASK=APPLY_MASK,
                EXP_MODE=EXP_MODE,
                IP=IP,
            )
            acc3, m3, l3 = _row_step(
                acc3, m3, l3, q3, kb3, vb3, mb3, k_lo, v_lo, m_lo, k_off, v_off, m_off, s_bias, kv_all, qk_scale2,
                MASK_N=False,
                APPLY_MASK=APPLY_MASK,
                EXP_MODE=EXP_MODE,
                IP=IP,
            )
    if hi < SEQ_K:
        kvm = (hi + offs_n) < SEQ_K
        s_bias = tl.load(bias_bh + hi + b_off, mask=kvm[None, :], other=0.0).to(tl.float32) * bias_scale
        k_lo = hi * skk
        v_lo = hi * svk
        m_lo = hi * smk
        acc0, m0, l0 = _row_step(
            acc0, m0, l0, q0, kb0, vb0, mb0, k_lo, v_lo, m_lo, k_off, v_off, m_off, s_bias, kvm, qk_scale2,
            MASK_N=True,
            APPLY_MASK=APPLY_MASK,
            EXP_MODE=EXP_MODE,
            IP=IP,
        )
        if ROWS >= 2:
            acc1, m1, l1 = _row_step(
                acc1, m1, l1, q1, kb1, vb1, mb1, k_lo, v_lo, m_lo, k_off, v_off, m_off, s_bias, kvm, qk_scale2,
                MASK_N=True,
                APPLY_MASK=APPLY_MASK,
                EXP_MODE=EXP_MODE,
                IP=IP,
            )
        if ROWS >= 4:
            acc2, m2, l2 = _row_step(
                acc2, m2, l2, q2, kb2, vb2, mb2, k_lo, v_lo, m_lo, k_off, v_off, m_off, s_bias, kvm, qk_scale2,
                MASK_N=True,
                APPLY_MASK=APPLY_MASK,
                EXP_MODE=EXP_MODE,
                IP=IP,
            )
            acc3, m3, l3 = _row_step(
                acc3, m3, l3, q3, kb3, vb3, mb3, k_lo, v_lo, m_lo, k_off, v_off, m_off, s_bias, kvm, qk_scale2,
                MASK_N=True,
                APPLY_MASK=APPLY_MASK,
                EXP_MODE=EXP_MODE,
                IP=IP,
            )
    return acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3


@triton.jit
def _flash_triattn_fwd(
    Q, K, V, Bias32, Bias16, Flags, Mask, Out,
    sqb, sqi, sqh, sqq,
    skb, ski, skh, skk,
    svb, svi, svh, svk,
    sbb, sbh, sbq,
    smb, smi, smk,
    sob, soi, soh, soq,
    N_ROWS, SEQ_Q, SEQ_K, H, n_flags,
    qk_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    EXP_MODE: tl.constexpr,  # 0: exp, 1: log2e folded into scale and bias, 2: libdevice expf.
    BIAS16: tl.constexpr,
    ORDER: tl.constexpr,
    MSCAN: tl.constexpr,
    NFLAG: tl.constexpr,
    IP: tl.constexpr,
):
    if ORDER == 0:
        pid_q = tl.program_id(0)
        pid_r = tl.program_id(1)
    else:
        pid_r = tl.program_id(0)
        pid_q = tl.program_id(1)
    pid_bh = tl.program_id(2)
    b = (pid_bh // H).to(tl.int64)
    h = (pid_bh % H).to(tl.int64)

    offs_m = pid_q * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_mc = tl.minimum(offs_m, SEQ_Q - 1)  # Clamp query indices for loads. Stores are masked.
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)

    if EXP_MODE == 1:
        bias_scale = 1.4426950408889634
        qk_scale2 = qk_scale * 1.4426950408889634
    else:
        bias_scale = 1.0
        qk_scale2 = qk_scale

    k_off = offs_n[:, None] * skk + offs_d[None, :]
    v_off = offs_n[:, None] * svk + offs_d[None, :]
    m_off = offs_n * smk
    b_off = offs_mc[:, None] * sbq + offs_n[None, :]
    q_off = offs_mc[:, None] * sqq + offs_d[None, :]
    bias32_bh = Bias32 + b * sbb + h * sbh
    bias16_bh = Bias16 + b * sbb + h * sbh

    r0 = pid_r * ROWS
    i0 = tl.minimum(r0 + 0, N_ROWS - 1).to(tl.int64)
    q0 = tl.load(Q + b * sqb + i0 * sqi + h * sqh + q_off)
    kb0 = K + b * skb + i0 * ski + h * skh
    vb0 = V + b * svb + i0 * svi + h * svh
    mb0 = Mask + b * smb + i0 * smi
    q1 = q0
    kb1 = kb0
    vb1 = vb0
    mb1 = mb0
    q2 = q0
    kb2 = kb0
    vb2 = vb0
    mb2 = mb0
    q3 = q0
    kb3 = kb0
    vb3 = vb0
    mb3 = mb0
    if ROWS >= 2:
        i1 = tl.minimum(r0 + 1, N_ROWS - 1).to(tl.int64)
        q1 = tl.load(Q + b * sqb + i1 * sqi + h * sqh + q_off)
        kb1 = K + b * skb + i1 * ski + h * skh
        vb1 = V + b * svb + i1 * svi + h * svh
        mb1 = Mask + b * smb + i1 * smi
    if ROWS >= 4:
        i2 = tl.minimum(r0 + 2, N_ROWS - 1).to(tl.int64)
        q2 = tl.load(Q + b * sqb + i2 * sqi + h * sqh + q_off)
        kb2 = K + b * skb + i2 * ski + h * skh
        vb2 = V + b * svb + i2 * svi + h * svh
        mb2 = Mask + b * smb + i2 * smi
        i3 = tl.minimum(r0 + 3, N_ROWS - 1).to(tl.int64)
        q3 = tl.load(Q + b * sqb + i3 * sqi + h * sqh + q_off)
        kb3 = K + b * skb + i3 * ski + h * skh
        vb3 = V + b * svb + i3 * svi + h * svh
        mb3 = Mask + b * smb + i3 * smi

    # Use the 16-bit copy of the bias only if the cast was lossless.
    use16 = False
    if BIAS16:
        foffs = tl.arange(0, NFLAG)
        fmin = tl.min(tl.load(Flags + foffs, mask=foffs < n_flags, other=1), 0)
        use16 = fmin != 0
    # Skip masking if this program's rows have no masked keys.
    all_unmasked = True
    if HAS_MASK:
        soff = tl.arange(0, MSCAN)
        mmin = tl.min(tl.load(mb0 + soff * smk, mask=soff < SEQ_K, other=1).to(tl.int32), 0)
        for ms in range(MSCAN, SEQ_K, MSCAN):
            mmin = tl.minimum(
                mmin, tl.min(tl.load(mb0 + (ms + soff) * smk, mask=(ms + soff) < SEQ_K, other=1).to(tl.int32), 0)
            )
        if ROWS >= 2:
            for ms in range(0, SEQ_K, MSCAN):
                mmin = tl.minimum(
                    mmin, tl.min(tl.load(mb1 + (ms + soff) * smk, mask=(ms + soff) < SEQ_K, other=1).to(tl.int32), 0)
                )
        if ROWS >= 4:
            for ms in range(0, SEQ_K, MSCAN):
                mmin = tl.minimum(
                    mmin, tl.min(tl.load(mb2 + (ms + soff) * smk, mask=(ms + soff) < SEQ_K, other=1).to(tl.int32), 0)
                )
                mmin = tl.minimum(
                    mmin, tl.min(tl.load(mb3 + (ms + soff) * smk, mask=(ms + soff) < SEQ_K, other=1).to(tl.int32), 0)
                )
        all_unmasked = mmin != 0

    if all_unmasked:
        if use16:
            acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                q0, q1, q2, q3, kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, mb0, mb1, mb2, mb3,
                bias16_bh, b_off, k_off, v_off, m_off, offs_n, skk, svk, smk, sbq, SEQ_K, qk_scale2, bias_scale,
                HEAD_DIM=HEAD_DIM,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                ROWS=ROWS,
                APPLY_MASK=False,
                EXP_MODE=EXP_MODE,
                IP=IP,
            )
        else:
            acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                q0, q1, q2, q3, kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, mb0, mb1, mb2, mb3,
                bias32_bh, b_off, k_off, v_off, m_off, offs_n, skk, svk, smk, sbq, SEQ_K, qk_scale2, bias_scale,
                HEAD_DIM=HEAD_DIM,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                ROWS=ROWS,
                APPLY_MASK=False,
                EXP_MODE=EXP_MODE,
                IP=IP,
            )
    else:
        if use16:
            acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                q0, q1, q2, q3, kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, mb0, mb1, mb2, mb3,
                bias16_bh, b_off, k_off, v_off, m_off, offs_n, skk, svk, smk, sbq, SEQ_K, qk_scale2, bias_scale,
                HEAD_DIM=HEAD_DIM,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                ROWS=ROWS,
                APPLY_MASK=True,
                EXP_MODE=EXP_MODE,
                IP=IP,
            )
        else:
            acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                q0, q1, q2, q3, kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, mb0, mb1, mb2, mb3,
                bias32_bh, b_off, k_off, v_off, m_off, offs_n, skk, svk, smk, sbq, SEQ_K, qk_scale2, bias_scale,
                HEAD_DIM=HEAD_DIM,
                BLOCK_M=BLOCK_M,
                BLOCK_N=BLOCK_N,
                ROWS=ROWS,
                APPLY_MASK=True,
                EXP_MODE=EXP_MODE,
                IP=IP,
            )

    row_ok = (offs_m < SEQ_Q)[:, None]
    o_off = offs_mc[:, None] * soq + offs_d[None, :]
    o_bh = Out + b * sob + h * soh
    tl.store(o_bh + i0 * soi + o_off, (acc0 / l0[:, None]).to(Out.dtype.element_ty), mask=row_ok)
    if ROWS >= 2:
        tl.store(
            o_bh + i1 * soi + o_off, (acc1 / l1[:, None]).to(Out.dtype.element_ty), mask=row_ok & ((r0 + 1) < N_ROWS)
        )
    if ROWS >= 4:
        tl.store(
            o_bh + i2 * soi + o_off, (acc2 / l2[:, None]).to(Out.dtype.element_ty), mask=row_ok & ((r0 + 2) < N_ROWS)
        )
        tl.store(
            o_bh + i3 * soi + o_off, (acc3 / l3[:, None]).to(Out.dtype.element_ty), mask=row_ok & ((r0 + 3) < N_ROWS)
        )


_SUPPORTED_D = (16, 32, 64, 128)
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

# Maps D to [(max_seq, cfg)]. The first entry with SK <= max_seq is used. Override with PTX_TRIATTN_CONFIG or `config=`.
_CONFIG_TABLE: Dict[int, list] = {
    # Configs are fixed, not autotuned, so results are bit-identical from run to run.
    16: [(1 << 30, dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0))],
    32: [(1 << 30, dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=3, ORDER=0))],
    64: [(1 << 30, dict(BLOCK_M=64, BLOCK_N=64, ROWS=2, num_warps=4, num_stages=2, ORDER=0))],
    128: [(1 << 30, dict(BLOCK_M=64, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=2, ORDER=0))],
}
_CONFIG_TABLE_F32: Dict[int, list] = {
    32: [(1 << 30, dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=2, ORDER=0))],
    16: [(1 << 30, dict(BLOCK_M=64, BLOCK_N=32, ROWS=2, num_warps=4, num_stages=2, ORDER=0))],
    64: [(1 << 30, dict(BLOCK_M=64, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=2, ORDER=0))],
    128: [(1 << 30, dict(BLOCK_M=32, BLOCK_N=32, ROWS=1, num_warps=4, num_stages=2, ORDER=0))],
}
# tl.dot input precision for fp32 inputs.
_IP_DEFAULT: str = os.environ.get("PF_FLASH_IP", os.environ.get("OF3T_FLASH_IP", "tf32"))
assert _IP_DEFAULT in ("tf32", "tf32x3", "ieee"), _IP_DEFAULT
# The 16-bit bias copy does not pay off on shorter inputs.
_BIAS16_MIN_SK = int(os.environ.get("PTX_TRIATTN_BIAS16_MIN_SK", "256"))
_BIAS16_ENABLED = os.environ.get("PTX_TRIATTN_BIAS16", "1") != "0"


def _pf_load_device_table():
    path = os.environ.get("PF_TRIATTN_TABLE")
    if not path or not os.path.exists(path):
        return None
    import json as _json

    try:
        tab = _json.loads(Path(path).read_text())
        dev = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
        for key, val in tab.items():
            if key in dev:
                for dt_name, target in (("bf16", _CONFIG_TABLE), ("fp32", _CONFIG_TABLE_F32)):
                    for d_str, entries in val.get(dt_name, {}).items():
                        target[int(d_str)] = [(int(ms), dict(cfg)) for ms, cfg in entries]
                return key
    except Exception as _e:  # An unreadable table file is not fatal.
        print(f"[flash_triattn] PF_TRIATTN_TABLE ignored: {_e!r}")
    return None


_PF_TABLE_KEY = _pf_load_device_table()


def _env_config() -> Optional[Dict[str, int]]:
    s = os.environ.get("PTX_TRIATTN_CONFIG")
    if not s:
        return None
    vals = [int(x) for x in s.split(",")]
    bm, bn, rows, nw, ns = vals[:5]
    order = vals[5] if len(vals) > 5 else 0
    return dict(BLOCK_M=bm, BLOCK_N=bn, ROWS=rows, num_warps=nw, num_stages=ns, ORDER=order)


# Environment settings are read once at import. Pass kwargs to override them per call.
_ENV_CONFIG: Optional[Dict[str, int]] = _env_config()
_EXACT_DEFAULT: bool = os.environ.get("PTX_TRIATTN_EXACT", "1") != "0"  # False folds log2(e) into the scale and bias.
_LIBDEVICE_DEFAULT: bool = os.environ.get("PTX_TRIATTN_LIBDEVICE", "0") == "1"


def _exp_mode(exact_exp: bool, use_libdevice: bool) -> int:
    if exact_exp and use_libdevice:
        return 2
    return 0 if exact_exp else 1


def pick_config(D: int, SQ: int, SK: int, H: int, dtype: torch.dtype = torch.bfloat16) -> Dict[str, int]:
    if _ENV_CONFIG is not None:
        return dict(_ENV_CONFIG)
    if dtype == torch.float32:
        for max_seq, c in _CONFIG_TABLE_F32.get(D, _CONFIG_TABLE[D]):
            if SK <= max_seq:
                return dict(c)
    for max_seq, c in _CONFIG_TABLE[D]:
        if SK <= max_seq:
            return dict(c)
    return dict(_CONFIG_TABLE[D][-1][1])


def set_default_config(D: int, cfg: Dict[str, int], max_seq: int = 1 << 30) -> None:
    _CONFIG_TABLE[D] = [(max_seq, dict(cfg))]


def _five_axes(t):
    if t.dim() >= 5:
        return t
    return _five_axes(t[None])  # Put back a leading axis of size 1 that the caller left out.


def _misfit_text(q, k, v, bias, mask):
    """Say which tensor to change, going by the size that most of the tensors have on each axis."""
    table = (
        ("q", q, "batch, row, head, query, channel"),
        ("k", k, "batch, row, head, key, channel"),
        ("v", v, "batch, row, head, key, channel"),
        ("bias", bias, "batch, 1, head, query, key"),
        ("mask", mask, "batch, row, 1, 1, key"),
    )
    given = [(name, t.shape, axes) for name, t, axes in table if t is not None]
    seen = {}
    for _, shape, axes in given:
        batch = shape[:-4].numel()  # Extra leading axes belong in the batch.
        for axis, size in zip(axes.split(", "), (batch, *shape[-4:])):
            seen.setdefault(axis, []).append(1 if axis == "1" else size)
    for name, shape, axes in given:
        wanted = tuple(max(seen[axis], key=seen[axis].count) for axis in axes.split(", "))
        if shape != wanted:
            return f"change the shape of {name} from {tuple(shape)} to {wanted}: its axes are ({axes})"


def _axis_sizes(q, k, v, bias, mask):
    """Return the batch, row, head, query, key and channel sizes, or raise if the tensors disagree on them."""
    q_shape, k_shape = q.shape, k.shape
    if len(q_shape) > 5:
        raise ValueError(f"too many axes; {_misfit_text(q, k, v, bias, mask)}")
    B, N, H, SQ, D = q_shape
    SK = k_shape[3]
    if (
        k_shape == v.shape == (B, N, H, SK, D)
        and (bias is None or bias.shape == (B, 1, H, SQ, SK))
        and (mask is None or mask.shape == (B, N, 1, 1, SK))
    ):
        return B, N, H, SQ, SK, D
    raise ValueError(_misfit_text(q, k, v, bias, mask))


def _kernel_dtypes(q, k, v, mask):
    """Return q, k and v in the CUDA autocast dtype, or in q's dtype if autocast is off, and the mask as bool."""
    dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled() else q.dtype
    if not (q.dtype == k.dtype == v.dtype == dtype):
        q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)
    if mask is not None and mask.dtype != torch.bool:
        mask = mask.to(torch.bool)
    return q, k, v, mask


_CC_CACHE: Dict[Any, Tuple[int, int]] = {}


def _device_cc(device) -> Tuple[int, int]:
    key = (device.type, device.index)
    cc = _CC_CACHE.get(key)
    if cc is None:
        cc = tuple(torch.cuda.get_device_capability(device))
        _CC_CACHE[key] = cc
    return cc


# Launch cached compiled kernels directly to cut per-call Python overhead.
_FAST_LAUNCH_ENABLED: bool = os.environ.get("PTX_TRIATTN_FASTLAUNCH", "1") != "0"
_FAST_RUNNERS: Dict[Any, Any] = {}
_KERNEL_INFO: list = []  # Kernel metadata such as register and spill counts, one entry per JIT launch.
_FAST_STATE: Dict[str, Any] = {
    "disabled": False,
    "verified_keys": 0,
    "fast_launches": 0,
    "jit_launches": 0,
    "why_disabled": None,
}


def fast_launch_stats() -> Dict[str, Any]:
    return dict(_FAST_STATE, cached_keys=len(_FAST_RUNNERS), kernel_info=list(_KERNEL_INFO))


def _spec_key(ptr_args, int_args):
    return (tuple((p.data_ptr() % 16 == 0) for p in ptr_args), tuple(((a % 16 == 0), (a == 1)) for a in int_args))


_ONES: Dict[Any, torch.Tensor] = {}


def _launch_generic(
    jit_fn, tag, grid, ptr_args, int_args, float_args, const_kwargs, num_warps, num_stages, verify_out_idx
):
    """Launch `jit_fn`, reusing a verified compiled kernel when one is cached.

    The cache key mirrors triton's own specialisation. A kernel is cached only if a second launch
    matches the JIT output bit for bit.
    """
    grid = tuple(grid) + (1,) * (3 - len(grid))  # CompiledKernel launches need a 3-tuple grid.
    use_fast = (
        _FAST_LAUNCH_ENABLED
        and not _FAST_STATE["disabled"]
        and ptr_args[0].is_cuda
        and isinstance(jit_fn, triton.runtime.JITFunction)
    )
    key = None
    if use_fast:
        key = (
            tag,
            ptr_args[0].device.index,
            tuple(p.dtype for p in ptr_args),
            tuple(sorted(const_kwargs.items())),
            num_warps,
            num_stages,
            _spec_key(ptr_args, int_args),
        )
        ck = _FAST_RUNNERS.get(key)
        if ck is not None:
            try:
                ck[grid](*ptr_args, *int_args, *float_args, *const_kwargs.values())
                _FAST_STATE["fast_launches"] += 1
                return
            except Exception as e:
                from opt_core.oom import is_oom

                if is_oom(e):
                    raise
                _FAST_STATE["disabled"] = True
                _FAST_STATE["why_disabled"] = f"launch: {e!r}"[:300]
    ck = jit_fn[grid](*ptr_args, *int_args, *float_args, **const_kwargs, num_warps=num_warps, num_stages=num_stages)
    _FAST_STATE["jit_launches"] += 1
    try:
        info = {
            "kernel": tag,
            "n_regs": getattr(ck, "n_regs", None),
            "n_spills": getattr(ck, "n_spills", None),
            "shared": getattr(getattr(ck, "metadata", None), "shared", None),
            "const": {k: (int(v) if isinstance(v, bool) else v) for k, v in const_kwargs.items()},
            "num_warps": num_warps,
            "num_stages": num_stages,
        }
        _FAST_STATE["last_kernel_info"] = info
        _KERNEL_INFO.append(info)
    except Exception:
        pass
    if use_fast and not _FAST_STATE["disabled"] and ck is not None and key is not None:
        try:
            out = ptr_args[verify_out_idx]
            out2 = torch.empty_like(out)
            pa = list(ptr_args)
            pa[verify_out_idx] = out2
            ck[grid](*pa, *int_args, *float_args, *const_kwargs.values())
            if torch.equal(out2, out):
                _FAST_RUNNERS[key] = ck
                _FAST_STATE["verified_keys"] += 1
            else:
                _FAST_STATE["disabled"] = True
                _FAST_STATE["why_disabled"] = f"verification mismatch ({tag})"
        except Exception as e:
            from opt_core.oom import is_oom

            if is_oom(e):
                raise
            _FAST_STATE["disabled"] = True
            _FAST_STATE["why_disabled"] = f"verify: {e!r}"[:300]


def _launch(grid, ptr_args, int_args, scale, const_kwargs, num_warps, num_stages):
    _launch_generic(
        _flash_triattn_fwd, "attn", grid, ptr_args, int_args, (scale,), const_kwargs, num_warps,
        num_stages, len(ptr_args) - 1,
    )


def _launch_prep(grid, ptr_args, int_args, const_kwargs):
    _launch_generic(_bias_prep, "prep", grid, ptr_args, int_args, (), const_kwargs, 4, 2, 1)


def flash_supported(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, mask: Optional[torch.Tensor] = None
) -> Tuple[bool, str]:
    """Return (ok, reason) for whether the kernel supports these inputs, without a GPU sync."""
    if not (q.is_cuda and k.is_cuda and v.is_cuda and bias.is_cuda):
        return False, "not_cuda"
    dt = q.dtype
    if torch.is_autocast_enabled():
        dt = torch.get_autocast_dtype("cuda")
    if dt not in _SUPPORTED_DTYPES:
        return False, f"dtype_{dt}".replace("torch.", "")
    D = q.shape[-1]
    if D not in _SUPPORTED_D:
        return False, f"head_dim_{D}"
    if q.dim() > 5 or k.dim() != q.dim() or v.dim() != q.dim():
        return False, "rank"
    if k.shape[-2] < 1 or q.shape[-2] < 1:
        return False, "empty"
    if _device_cc(q.device)[0] < 8:
        return False, "cc<8"
    return True, "ok"


def reference_triangle_attention(q, k, v, bias, mask=None, scale=None, dtype=torch.float32, row_chunk: int = 16):
    """Compute a reference with materialized logits, chunked over rows."""
    q, k, v, bias = _five_axes(q), _five_axes(k), _five_axes(v), _five_axes(bias)
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1])
    B, N, H, SQ, D = q.shape
    out = torch.empty((B, N, H, SQ, D), dtype=dtype, device=q.device)
    bias_d = bias.to(dtype)
    if mask is not None:
        mask = _five_axes(mask).to(torch.bool)
        mterm = (-_MASK_NEG) * (~mask).to(dtype)
    for i0 in range(0, N, row_chunk):
        i1 = min(N, i0 + row_chunk)
        qq = q[:, i0:i1].to(dtype) * scale
        kk = k[:, i0:i1].to(dtype)
        vv = v[:, i0:i1].to(dtype)
        a = torch.matmul(qq, kk.transpose(-1, -2))
        if mask is not None:
            a = a + mterm[:, i0:i1]
        a = a + bias_d
        a = torch.softmax(a, dim=-1)
        out[:, i0:i1] = torch.matmul(a, vv)
    return out


def flash_triangle_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    return_aux: bool = False,
    *,
    exact_exp: Optional[bool] = None,
    use_libdevice: Optional[bool] = None,
    bias16: Optional[bool] = None,
    config: Optional[Dict[str, int]] = None,
    out_dtype: Optional[torch.dtype] = None,
    input_precision: Optional[str] = None,
) -> torch.Tensor:
    """Same signature/semantics as cuequivariance_torch.primitives.triangle.triangle_attention (return_aux=False).

    Returns a tensor of shape (B, N, H, SQ, D) (inputs of rank < 5 are treated as having leading singleton dims and the
    5-D result is returned, exactly like cuEq), dtype = q.dtype (after autocast), contiguous.
    """
    if return_aux:
        raise NotImplementedError("flash_triangle_attention: return_aux=True is not supported (inference forward only)")
    if exact_exp is None:
        exact_exp = _EXACT_DEFAULT
    if use_libdevice is None:
        use_libdevice = _LIBDEVICE_DEFAULT
    if exact_exp and use_libdevice and not _HAS_LIBDEVICE:
        raise RuntimeError("libdevice expf requested but triton libdevice is unavailable")

    q, k, v, bias = _five_axes(q), _five_axes(k), _five_axes(v), _five_axes(bias)
    mask = None if mask is None else _five_axes(mask)
    B, N, H, SQ, SK, D = _axis_sizes(q, k, v, bias, mask)
    q, k, v, mask = _kernel_dtypes(q, k, v, mask)
    if q.dtype not in _SUPPORTED_DTYPES or D not in _SUPPORTED_D:
        raise ValueError(f"flash_triangle_attention: unsupported dtype/head_dim {q.dtype}/{D}")
    if scale is None:
        scale = 1.0 / math.sqrt(D)

    odt = q.dtype if out_dtype is None else out_dtype
    out = torch.empty((B, N, H, SQ, D), dtype=odt, device=q.device)
    if out.numel() == 0:
        return out
    if SK == 0:
        return out.fill_(float("nan"))

    # The kernel requires a contiguous last dim for q, k and v.
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    if bias.dtype != torch.float32:
        bias = bias.float()
    if mask is not None:
        mask_u8 = mask.view(torch.uint8)
        smb, smi, smk = mask_u8.stride(0), mask_u8.stride(1), mask_u8.stride(4)
        has_mask = True
    else:
        mask_u8 = out  # Dummy pointer, never dereferenced.
        smb = smi = smk = 0
        has_mask = False

    cfg = dict(config) if config is not None else pick_config(D, SQ, SK, H, q.dtype)
    BM, BN, ROWS, ORDER = cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["ROWS"], int(cfg.get("ORDER", 0))
    assert ROWS in (1, 2, 4), ROWS
    want16 = bool(cfg.get("BIAS16", _BIAS16_ENABLED and SK >= _BIAS16_MIN_SK)) if bias16 is None else bool(bias16)
    if q.dtype == torch.float32:
        want16 = False  # 16-bit bias tiles only help 16-bit inputs.

    # Make a contiguous fp32 copy of the bias in one pass (cuEq makes the same contiguous copy),
    # with rows padded to a multiple of 16 elements for aligned tile loads. With `want16`, also
    # write a 16-bit copy and per-program flags that mark whether the cast to 16 bits was lossless.
    # The kernel uses the fp32 tiles if it was not, so results are bit-identical either way.
    SKp = -(-SK // 16) * 16
    PB, PK = 32, 128
    nqb = triton.cdiv(SQ, PB)
    n_flags = B * H * nqb
    bias32 = torch.empty((B, 1, H, SQ, SKp), dtype=torch.float32, device=q.device)
    if want16:
        bias16_t = torch.empty((B, 1, H, SQ, SKp), dtype=q.dtype, device=q.device)
        flags = torch.empty((max(n_flags, 1),), dtype=torch.int32, device=q.device)
    else:
        bias16_t = bias32
        flags = torch.ones((1,), dtype=torch.int32, device=q.device) if _ONES.get(q.device) is None else _ONES[q.device]
        _ONES[q.device] = flags
        n_flags = 1
    _launch_prep(
        (nqb, B * H),
        (bias, bias32, bias16_t, flags),
        (bias.stride(0), bias.stride(2), bias.stride(3), bias.stride(4), H, SQ, SK, SKp, nqb),
        dict(PB=PB, PK=PK, MAKE16=want16),
    )

    n_q, n_r = triton.cdiv(SQ, BM), triton.cdiv(N, ROWS)
    grid = (n_q, n_r, B * H) if ORDER == 0 else (n_r, n_q, B * H)
    if int(BN) * max(int(k.stride(3)), int(v.stride(3))) + D >= 2**31 or SQ * SKp >= 2**31:
        raise ValueError("flash_triangle_attention: tensor too large for int32 tile offsets")
    int_args = (
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        bias32.stride(0), bias32.stride(2), bias32.stride(3),
        smb, smi, smk,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        N, SQ, SK, H, n_flags,
    )
    const_kwargs = dict(
        HEAD_DIM=D,
        BLOCK_M=BM,
        BLOCK_N=BN,
        ROWS=ROWS,
        HAS_MASK=has_mask,
        EXP_MODE=_exp_mode(bool(exact_exp), bool(use_libdevice)),
        BIAS16=1 if want16 else 0,
        ORDER=ORDER,
        MSCAN=1024,
        NFLAG=max(1024, triton.next_power_of_2(n_flags)),
        IP=(input_precision or _IP_DEFAULT),
    )
    _launch(
        grid,
        (q, k, v, bias32, bias16_t, flags, mask_u8, out),
        int_args,
        float(scale),
        const_kwargs,
        cfg["num_warps"],
        cfg["num_stages"],
    )
    return out

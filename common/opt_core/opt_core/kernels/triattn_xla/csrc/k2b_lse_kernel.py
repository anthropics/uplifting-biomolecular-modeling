"""Triangle-attention flash forward that also stores each query row's log-sum-exp.

Follows kernels/fpf_triatt_k2b/triatt_k2b.py::_flash_triattn_fwd. `Out` matches the
forward-only kernel bit for bit. Compiled ahead of time by csrc/build.py. Do not import this at prediction time,
because it requires Triton. Licence / provenance: as for that kernel (NOTICE file).

The body below is _flash_triattn_fwd verbatim, plus the `Lse` parameter and its epilogue.
"""

import os
import sys

import triton
import triton.language as tl

_K2B_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "fpf_triatt_k2b")
if _K2B_DIR not in sys.path:
    sys.path.insert(0, _K2B_DIR)
import triatt_k2b as _K  # noqa: E402

_attend = _K._attend


@triton.jit
def _flash_triattn_fwd_lse(
    Q, K, V, Bias32, Bias16, Flags, Mask, Out, Lse,     # Lse: fp32 [B, N_ROWS, H, SEQ_Q], each query row's log-sum-exp in log2 units. Lse must be contiguous because the kernel takes no strides for it.
    sqb, sqi, sqh, sqq,
    skb, ski, skh, skk,
    svb, svi, svh, svk,
    sbb, sbh, sbq,  # Strides of the prepared bias buffers [B, 1, H, SQ, SKp].
    smb, smi, smk,
    sob, soi, soh, soq,
    N_ROWS, SEQ_Q, SEQ_K, H, n_flags,
    qk_scale,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    EXP_MODE: tl.constexpr,  # 0: exp, 1: exp2 with log2(e) folded into scale and bias, 2: libdevice expf.
    BIAS16: tl.constexpr,  # 1: read the 16-bit bias copy when its cast was lossless.
    ORDER: tl.constexpr,
    MSCAN: tl.constexpr,
    NFLAG: tl.constexpr,
    IP: tl.constexpr,  # tl.dot input precision for fp32 inputs: 'tf32', 'tf32x3' or 'ieee'.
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
    q1 = q0; kb1 = kb0; vb1 = vb0; mb1 = mb0
    q2 = q0; kb2 = kb0; vb2 = vb0; mb2 = mb0
    q3 = q0; kb3 = kb0; vb3 = vb0; mb3 = mb0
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

    # Use 16-bit bias tiles only if every prep program found the cast lossless.
    use16 = False
    if BIAS16:
        foffs = tl.arange(0, NFLAG)
        fmin = tl.min(tl.load(Flags + foffs, mask=foffs < n_flags, other=1), 0)
        use16 = fmin != 0
    # Take the mask-free loop if none of this program's keys are masked.
    all_unmasked = True
    if HAS_MASK:
        soff = tl.arange(0, MSCAN)
        mmin = tl.min(tl.load(mb0 + soff * smk, mask=soff < SEQ_K, other=1).to(tl.int32), 0)
        for ms in range(MSCAN, SEQ_K, MSCAN):
            mmin = tl.minimum(mmin, tl.min(tl.load(mb0 + (ms + soff) * smk, mask=(ms + soff) < SEQ_K, other=1).to(tl.int32), 0))
        if ROWS >= 2:
            for ms in range(0, SEQ_K, MSCAN):
                mmin = tl.minimum(mmin, tl.min(tl.load(mb1 + (ms + soff) * smk, mask=(ms + soff) < SEQ_K, other=1).to(tl.int32), 0))
        if ROWS >= 4:
            for ms in range(0, SEQ_K, MSCAN):
                mmin = tl.minimum(mmin, tl.min(tl.load(mb2 + (ms + soff) * smk, mask=(ms + soff) < SEQ_K, other=1).to(tl.int32), 0))
                mmin = tl.minimum(mmin, tl.min(tl.load(mb3 + (ms + soff) * smk, mask=(ms + soff) < SEQ_K, other=1).to(tl.int32), 0))
        all_unmasked = mmin != 0

    if all_unmasked:
        if use16:
            acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                q0, q1, q2, q3, kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, mb0, mb1, mb2, mb3,
                bias16_bh, b_off, k_off, v_off, m_off, offs_n, skk, svk, smk, sbq, SEQ_K, qk_scale2, bias_scale,
                HEAD_DIM=HEAD_DIM, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, ROWS=ROWS, APPLY_MASK=False, EXP_MODE=EXP_MODE, IP=IP)
        else:
            acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                q0, q1, q2, q3, kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, mb0, mb1, mb2, mb3,
                bias32_bh, b_off, k_off, v_off, m_off, offs_n, skk, svk, smk, sbq, SEQ_K, qk_scale2, bias_scale,
                HEAD_DIM=HEAD_DIM, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, ROWS=ROWS, APPLY_MASK=False, EXP_MODE=EXP_MODE, IP=IP)
    else:
        if use16:
            acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                q0, q1, q2, q3, kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, mb0, mb1, mb2, mb3,
                bias16_bh, b_off, k_off, v_off, m_off, offs_n, skk, svk, smk, sbq, SEQ_K, qk_scale2, bias_scale,
                HEAD_DIM=HEAD_DIM, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, ROWS=ROWS, APPLY_MASK=True, EXP_MODE=EXP_MODE, IP=IP)
        else:
            acc0, m0, l0, acc1, m1, l1, acc2, m2, l2, acc3, m3, l3 = _attend(
                q0, q1, q2, q3, kb0, kb1, kb2, kb3, vb0, vb1, vb2, vb3, mb0, mb1, mb2, mb3,
                bias32_bh, b_off, k_off, v_off, m_off, offs_n, skk, svk, smk, sbq, SEQ_K, qk_scale2, bias_scale,
                HEAD_DIM=HEAD_DIM, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, ROWS=ROWS, APPLY_MASK=True, EXP_MODE=EXP_MODE, IP=IP)

    row_ok = (offs_m < SEQ_Q)[:, None]
    o_off = offs_mc[:, None] * soq + offs_d[None, :]
    o_bh = Out + b * sob + h * soh
    tl.store(o_bh + i0 * soi + o_off, (acc0 / l0[:, None]).to(Out.dtype.element_ty), mask=row_ok)
    if ROWS >= 2:
        tl.store(o_bh + i1 * soi + o_off, (acc1 / l1[:, None]).to(Out.dtype.element_ty), mask=row_ok & ((r0 + 1) < N_ROWS))
    if ROWS >= 4:
        tl.store(o_bh + i2 * soi + o_off, (acc2 / l2[:, None]).to(Out.dtype.element_ty), mask=row_ok & ((r0 + 2) < N_ROWS))
        tl.store(o_bh + i3 * soi + o_off, (acc3 / l3[:, None]).to(Out.dtype.element_ty), mask=row_ok & ((r0 + 3) < N_ROWS))
    # ---- added epilogue: Save one fp32 softmax statistic per query row for the backward pass.
    # The log-sum-exp is stored in base 2 for every `EXP_MODE`.
    rowv = offs_m < SEQ_Q
    l_bh = Lse + (b * N_ROWS * H + h) * SEQ_Q
    if EXP_MODE == 1:
        e0 = m0 + tl.math.log2(l0)
        e1 = m1 + tl.math.log2(l1)
        e2 = m2 + tl.math.log2(l2)
        e3 = m3 + tl.math.log2(l3)
    else:
        e0 = (m0 + tl.log(l0)) * 1.4426950408889634
        e1 = (m1 + tl.log(l1)) * 1.4426950408889634
        e2 = (m2 + tl.log(l2)) * 1.4426950408889634
        e3 = (m3 + tl.log(l3)) * 1.4426950408889634
    tl.store(l_bh + i0 * H * SEQ_Q + offs_mc, e0, mask=rowv)
    if ROWS >= 2:
        tl.store(l_bh + i1 * H * SEQ_Q + offs_mc, e1, mask=rowv & ((r0 + 1) < N_ROWS))
    if ROWS >= 4:
        tl.store(l_bh + i2 * H * SEQ_Q + offs_mc, e2, mask=rowv & ((r0 + 2) < N_ROWS))
        tl.store(l_bh + i3 * H * SEQ_Q + offs_mc, e3, mask=rowv & ((r0 + 3) < N_ROWS))

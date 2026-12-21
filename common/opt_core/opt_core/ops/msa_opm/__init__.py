"""Fused MSA outer-product mean and output projection in Triton.

With in-kernel projection, the [N, N, c_hidden^2] outer product never reaches HBM. Reproduces two
upstream forms of the op, `scalar_norm` and `mask_norm`.

The kernel accumulates bf16 operands over S in fp32. Its tile order differs from cuBLAS. It rounds
outer-product tiles to bf16 exactly where upstream does: after the GEMM and, in `mask_norm`, again
after the `num_mask` division. The projection accumulates in fp32. Its bias is rounded to bf16 to
match autocast (except in chunked `mask_norm`) and added in fp32. Normalization uses IEEE division.
Outputs are not guaranteed to be bit-identical to upstream's.
"""

import os
import torch, triton, triton.language as tl


@triton.jit
def _opm_epilogue(
    acc, WOUT, BIAS, NORM, OUT, WS, N, i0, j0, norm_scalar,
    CH: tl.constexpr,
    CZ: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    BZ: tl.constexpr,
    EPI: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PROJ_IN_KERNEL: tl.constexpr,
    PROJ_MODE: tl.constexpr,
):
    # acc: [BM, BN] fp32, with rows (channel c, token bi) and columns (token bj, channel e).
    BM: tl.constexpr = BI * CH
    BN: tl.constexpr = BJ * CH
    NP: tl.constexpr = BI * BJ
    i0 = i0.to(tl.int64)
    j0 = j0.to(tl.int64)
    r = tl.arange(0, BM)
    r_i = i0 + (r % BI)
    rmask = r_i < N
    acc = acc.to(tl.bfloat16).to(tl.float32)  # Round to bf16 where upstream's autocast einsum does.
    c_j = j0 + tl.arange(0, BN) // CH
    if EPI != 0:
        nm = tl.load(NORM + r_i[:, None] * N + c_j[None, :], mask=rmask[:, None] & (c_j < N)[None, :], other=1.0).to(tl.float32)
        acc = tl.div_rn(acc, nm)
        acc = acc.to(tl.bfloat16).to(tl.float32)
    if PROJ_IN_KERNEL:
        P3 = tl.reshape(acc, (CH, NP, CH)).to(tl.bfloat16)  # [c, pair=(bi,bj), e]
        pr = tl.arange(0, NP)
        p_i = i0 + pr // BJ
        p_j = j0 + pr % BJ
        pmask = (p_i < N) & (p_j < N)
        ce = tl.arange(0, CH)
        cc = tl.arange(0, CH)
        if PROJ_MODE == 1:
            P2 = tl.reshape(tl.permute(P3, (1, 0, 2)), (NP, CH * CH))  # [pair, k=(c, e)]
            kk = tl.arange(0, CH * CH)
        for z0 in range(0, CZ, BZ):
            zz = z0 + tl.arange(0, BZ)
            if PROJ_MODE == 1:
                w2 = tl.load(WOUT + kk[:, None] * CZ + zz[None, :])
                o = tl.dot(P2, w2)
            else:
                w3 = tl.load(WOUT + (cc[:, None, None] * CH + ce[None, :, None]) * CZ + zz[None, None, :])
                o3 = tl.dot(P3, w3)
                o = tl.sum(o3, axis=0)
            if EPI == 2:
                # Upstream's chunked path rounds the projection to bf16, then adds the unrounded fp32 bias.
                o = o.to(tl.bfloat16).to(tl.float32)
                if HAS_BIAS:
                    o = o + tl.load(BIAS + CZ + zz).to(tl.float32)[None, :]
            else:
                if HAS_BIAS:
                    # cuBLASLt epilogue: fp32 acc + bf16-cast bias, one rounding
                    o += tl.load(BIAS + zz).to(tl.float32)[None, :]
                if EPI == 0:
                    o16 = o.to(tl.bfloat16).to(tl.float32)
                    # Upstream divides by norm in bf16, so round the projection to bf16 before dividing.
                    o = tl.div_rn(o16, norm_scalar)
            tl.store(OUT + (p_i * N + p_j)[:, None] * CZ + zz[None, :], o.to(OUT.dtype.element_ty), mask=pmask[:, None])
    else:
        # Write the outer-product tile to a workspace in upstream's [i, j, c, e] layout.
        acc4 = tl.reshape(acc, (CH, BI, BJ, CH)).to(tl.bfloat16)
        c4 = tl.arange(0, CH)
        bi4 = i0 + tl.arange(0, BI)
        bj4 = j0 + tl.arange(0, BJ)
        e4 = tl.arange(0, CH)
        ptr = (
            WS
            + (bi4[None, :, None, None] * N + bj4[None, None, :, None]) * (CH * CH)
            + c4[:, None, None, None] * CH
            + e4[None, None, None, :]
        )
        tl.store(ptr, acc4, mask=(bi4 < N)[None, :, None, None] & (bj4 < N)[None, None, :, None])


@triton.jit
def _grouped_pid(pid, N, num_pid_n, BI: tl.constexpr, GROUP_M: tl.constexpr):
    num_pid_in_group = GROUP_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    num_pid_m = tl.cdiv(N, BI)
    group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m, pid_n


# Don't specialize on MSA depth, to avoid recompiling when divisibility of S by 16 changes.
@triton.jit(do_not_specialize=['S'])
def _opm_kernel(
    A, B, WOUT, BIAS, NORM, OUT, WS,
    S, SK, N, NB, num_pid_n, norm_scalar,
    CH: tl.constexpr,
    CZ: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    BK: tl.constexpr,
    BZ: tl.constexpr,
    GROUP_M: tl.constexpr,
    EPI: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PROJ_IN_KERNEL: tl.constexpr,
    A_T: tl.constexpr,
    PROJ_MODE: tl.constexpr,
):
    # EPI: 0 = `scalar_norm`, 1 = `mask_norm` unchunked, 2 = `mask_norm` chunked with fp32 output.
    # A_T: A and B are pre-packed and zero-padded, so loads need no mask.
    BM: tl.constexpr = BI * CH
    BN: tl.constexpr = BJ * CH
    pid = tl.program_id(0)
    pid_m, pid_n = _grouped_pid(pid, N, num_pid_n, BI, GROUP_M)
    pid_m = pid_m.to(tl.int64)
    pid_n = pid_n.to(tl.int64)
    i0 = pid_m * BI
    j0 = pid_n * BJ
    r = tl.arange(0, BM)  # tile row r = c*BI + bi
    r_c = r // BI
    r_i = i0 + (r % BI)
    rmask = r_i < N
    cols = j0 * CH + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if A_T:
        a_ptrs = A + (pid_m * BM + r)[:, None] * SK + ks[None, :]
        b_ptrs = B + ks[:, None] * NB + cols[None, :]
        for s0 in range(0, SK, BK):
            a_t = tl.load(a_ptrs)
            b_t = tl.load(b_ptrs)
            acc = tl.dot(a_t, b_t, acc)
            a_ptrs += BK
            b_ptrs += BK * NB
    else:
        a_cols = r_i * CH + r_c
        cmask = cols < N * CH
        for s0 in range(0, S, BK):
            srow = s0 + ks
            smask = srow < S
            srow64 = srow.to(tl.int64)
            a_t = tl.load(
                A + srow64[:, None] * (N * CH) + a_cols[None, :], mask=smask[:, None] & rmask[None, :], other=0.0
            )
            b_t = tl.load(
                B + srow64[:, None] * (N * CH) + cols[None, :], mask=smask[:, None] & cmask[None, :], other=0.0
            )
            acc += tl.dot(tl.trans(a_t), b_t)
    _opm_epilogue(
        acc, WOUT, BIAS, NORM, OUT, WS, N, i0, j0, norm_scalar, CH, CZ, BI, BJ, BZ, EPI, HAS_BIAS,
        PROJ_IN_KERNEL, PROJ_MODE,
    )


@triton.jit
def _opm_kernel_tma(
    a_desc, b_desc, WOUT, BIAS, NORM, OUT, WS,
    SK, N, num_pid_n, norm_scalar,
    CH: tl.constexpr,
    CZ: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    BK: tl.constexpr,
    BZ: tl.constexpr,
    GROUP_M: tl.constexpr,
    EPI: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    PROJ_IN_KERNEL: tl.constexpr,
    PROJ_MODE: tl.constexpr,
):
    # Same math as `_opm_kernel` with `A_T`, using TMA descriptor loads.
    BM: tl.constexpr = BI * CH
    BN: tl.constexpr = BJ * CH
    pid = tl.program_id(0)
    pid_m, pid_n = _grouped_pid(pid, N, num_pid_n, BI, GROUP_M)
    i0 = pid_m.to(tl.int64) * BI
    j0 = pid_n.to(tl.int64) * BJ
    row0 = pid_m * BM
    col0 = pid_n * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for s0 in range(0, SK, BK):
        a_t = a_desc.load([row0, s0])
        b_t = b_desc.load([col0, s0])
        acc = tl.dot(a_t, b_t.T, acc)
    _opm_epilogue(
        acc, WOUT, BIAS, NORM, OUT, WS, N, i0, j0, norm_scalar, CH, CZ, BI, BJ, BZ, EPI, HAS_BIAS,
        PROJ_IN_KERNEL, PROJ_MODE,
    )


# Don't specialize on MSA depth, to avoid recompiling when divisibility of S by 16 changes.
@triton.jit(do_not_specialize=['S'])
def _opm_prologue_kernel(
    M, MASK, LNW, LNB, WA, WB, BA, BB, A2, BT,
    S, N, SK, NA, NBj, stride_ms, stride_mi, eps,
    CM: tl.constexpr,
    CH: tl.constexpr,
    BI: tl.constexpr,
    BS: tl.constexpr,
    BIP: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    LN_AFFINE: tl.constexpr,
    MASK_I64: tl.constexpr,
):
    # Write A2 and BT directly in the GEMM layouts, zero-padded.
    #
    # Fused stock prologue: y = LN(m[s, i, :]) in fp32 (torch.nn.LayerNorm math: biased var,
    # rsqrt(var + eps), affine), y -> bf16 (autocast), a = y16 @ Wa^T, b = y16 @ Wb^T with fp32
    # accumulation (+ bf16-rounded bias in fp32, one rounding: the cuBLASLt epilogue), -> bf16, *
    # mask (0/1: exact).
    pid_s = tl.program_id(0).to(tl.int64)
    pid_i = tl.program_id(1).to(tl.int64)
    s0 = pid_s * BS
    i0 = pid_i * BIP
    R: tl.constexpr = BIP * BS
    rr = tl.arange(0, R)
    r_i = i0 + rr // BS
    r_s = s0 + rr % BS
    valid = (r_s < S) & (r_i < N)
    cols = tl.arange(0, CM)
    x = tl.load(
        M + r_s[:, None] * stride_ms + r_i[:, None] * stride_mi + cols[None, :], mask=valid[:, None], other=0.0
    ).to(tl.float32)
    mean = tl.sum(x, axis=1) / CM
    xc = x - mean[:, None]
    var = tl.sum(xc * xc, axis=1) / CM
    rstd = 1.0 / tl.sqrt(var + eps)
    y = xc * rstd[:, None]
    if LN_AFFINE:
        y = y * tl.load(LNW + cols).to(tl.float32)[None, :] + tl.load(LNB + cols).to(tl.float32)[None, :]
    y16 = y.to(tl.bfloat16)
    ch = tl.arange(0, CH)
    wa = tl.load(WA + cols[:, None] * CH + ch[None, :])
    wb = tl.load(WB + cols[:, None] * CH + ch[None, :])
    a = tl.dot(y16, wa)
    b = tl.dot(y16, wb)
    if HAS_BIAS:
        a += tl.load(BA + ch).to(tl.float32)[None, :]
        b += tl.load(BB + ch).to(tl.float32)[None, :]
    a16 = a.to(tl.bfloat16)
    b16 = b.to(tl.bfloat16)
    if HAS_MASK:
        if MASK_I64:
            mk = tl.load(MASK + r_s * N + r_i, mask=valid, other=0).to(tl.float32)
        else:
            mk = tl.load(MASK + r_s * N + r_i, mask=valid, other=0.0).to(tl.float32)
        a16 = (a16.to(tl.float32) * mk[:, None]).to(tl.bfloat16)
        b16 = (b16.to(tl.float32) * mk[:, None]).to(tl.bfloat16)
    a16 = tl.where(valid[:, None], a16, a16 * 0.0)  # Zero the padding rows.
    b16 = tl.where(valid[:, None], b16, b16 * 0.0)
    a_rows = ((r_i // BI) * CH)[:, None] + ch[None, :]
    a_ptr = A2 + (a_rows * BI + (r_i % BI)[:, None]) * SK + r_s[:, None]
    tl.store(a_ptr, a16, mask=((r_i < NA) & (r_s < SK))[:, None])
    b_ptr = BT + (r_i[:, None] * CH + ch[None, :]) * SK + r_s[:, None]
    tl.store(b_ptr, b16, mask=((r_i < NBj) & (r_s < SK))[:, None])


@triton.jit
def _num_mask_kernel(MT, NM, N, SK, CHUNKED: tl.constexpr, BT_: tl.constexpr):
    # Compute num_mask = max(MT @ MT.T, 1) in bf16 from the 0/1 mask MT [N, S].
    # MT must be zero-padded to multiples of BT_.
    # CHUNKED replicates upstream's running bf16 sum over chunks of BT_ = 64 rows in S order, adding
    # in fp32 and rounding to match torch's bf16 add.
    pid_i = tl.program_id(0).to(tl.int64)
    pid_j = tl.program_id(1).to(tl.int64)
    ri = pid_i * BT_ + tl.arange(0, BT_)
    rj = pid_j * BT_ + tl.arange(0, BT_)
    ks = tl.arange(0, BT_)
    run = tl.zeros((BT_, BT_), dtype=tl.float32)
    for s0 in range(0, SK, BT_):
        mi = tl.load(MT + ri[:, None] * SK + (s0 + ks)[None, :])
        mj = tl.load(MT + rj[:, None] * SK + (s0 + ks)[None, :])
        cnt = tl.dot(mi, tl.trans(mj))
        if CHUNKED:
            run = (run + cnt.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        else:
            run += cnt
    if not CHUNKED:
        run = run.to(tl.bfloat16).to(tl.float32)
    run = tl.maximum(run, 1.0)
    tl.store(NM + ri[:, None] * N + rj[None, :], run.to(tl.bfloat16), mask=(ri < N)[:, None] & (rj < N)[None, :])


def fused_prologue(m, mask, ln, wa_t, wb_t, ba, bb, BI, BJ, BK, CH, num_warps=8, BS=32, BIP=8):
    """Apply LayerNorm, both projections and the mask in one kernel.

    m: [S, N, CM], mask: [S, N] or None. Returns the two bf16 GEMM operands and their padded sizes.
    """
    S, N, CM = m.shape
    NA = triton.cdiv(N, BI) * BI
    NBj = triton.cdiv(N, BJ) * BJ
    SK = triton.cdiv(S, BK) * BK
    A2 = torch.empty(NA * CH, SK, device=m.device, dtype=torch.bfloat16)
    BT = torch.empty(NBj * CH, SK, device=m.device, dtype=torch.bfloat16)
    assert SK % BS == 0 and m.stride(2) == 1, (SK, BS, m.stride())
    grid = (SK // BS, triton.cdiv(max(NA, NBj), BIP))
    affine = ln.weight is not None
    mask_c = None if mask is None else mask.contiguous()
    _opm_prologue_kernel[grid](
        m, mask_c if mask_c is not None else m, ln.weight if affine else wa_t, ln.bias if affine else wa_t,
        wa_t, wb_t, ba if ba is not None else wa_t, bb if bb is not None else wa_t, A2, BT,
        S, N, SK, NA, NBj, m.stride(0), m.stride(1), float(ln.eps),
        CM=CM,
        CH=CH,
        BI=BI,
        BS=BS,
        BIP=BIP,
        HAS_MASK=mask_c is not None,
        HAS_BIAS=ba is not None,
        LN_AFFINE=affine,
        MASK_I64=(mask_c is not None and not mask_c.is_floating_point()),
        num_warps=num_warps,
        num_stages=1,
    )
    return A2, BT, NA, NBj, SK


def num_mask_triton(mask, N, S, chunked):
    """Compute the same result as `num_mask_replica` with a Triton kernel."""
    NA64 = triton.cdiv(N, 64) * 64
    SK64 = triton.cdiv(S, 64) * 64
    MT = torch.zeros(NA64, SK64, device=mask.device, dtype=torch.bfloat16)
    MT[:N, :S].copy_(mask.t() if mask.dtype == torch.bfloat16 else mask.to(torch.bfloat16).t())
    NM = torch.empty(N, N, device=mask.device, dtype=torch.bfloat16)
    _num_mask_kernel[(NA64 // 64, NA64 // 64)](MT, NM, N, SK64, CHUNKED=chunked, BT_=64, num_warps=4, num_stages=2)
    return NM


def _pack(module, form):
    """Return packed bf16 weights for `form`, cached on the module."""
    cache = getattr(module, "_fpf_cache", None)
    if cache is not None and cache.get("form") == form and cache.get("kind") == "opm":
        return cache
    if form == "scalar_norm":
        w1, wo, bo = module.linear_1.weight, module.linear_out.weight, module.linear_out.bias
    else:
        w1, wo, bo = module.proj_a.weight, module.proj_o.weight, module.proj_o.bias
    CH = w1.shape[0]
    CZ = wo.shape[0]
    if form == "scalar_norm":
        w2 = module.linear_2.weight
        b1 = getattr(module.linear_1, "bias", None)
        b2 = getattr(module.linear_2, "bias", None)
        ln = module.layer_norm
    else:
        w2 = module.proj_b.weight
        b1 = getattr(module.proj_a, "bias", None)
        b2 = getattr(module.proj_b, "bias", None)
        ln = module.norm
    # `bias32` concatenates the bf16-rounded and fp32 biases.
    cache = {
        "form": form,
        "kind": "opm",
        "CH": CH,
        "CZ": CZ,
        "ln": ln,
        "wa_t": w1.detach().to(torch.bfloat16).t().contiguous(),
        "wb_t": w2.detach().to(torch.bfloat16).t().contiguous(),
        "ba16": None if b1 is None else b1.detach().to(torch.bfloat16).contiguous(),
        "bb16": None if b2 is None else b2.detach().to(torch.bfloat16).contiguous(),
        "wout_t": wo.detach().t().contiguous().to(torch.bfloat16),
        "wout": wo.detach().to(torch.bfloat16).contiguous(),
        "bias16": None if bo is None else bo.detach().to(torch.bfloat16),  # Autocast rounds the bias to bf16.
        "bias32": None
        if bo is None
        else torch.cat([bo.detach().to(torch.bfloat16).to(torch.float32), bo.detach().to(torch.float32)]).contiguous(),
    }
    module._fpf_cache = cache
    return cache


# Tile configs keyed by (form, CZ).
_CFG = {("scalar_norm", 256): dict(BI=4, BJ=8, BK=32, BZ=16, GROUP_M=8, num_warps=8, num_stages=4, AT=True),
        ("mask_norm", 128): dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=8, num_warps=8, num_stages=3, TMA=True, PM=1, FP=True)}
_CFG_NO_TMA = {("mask_norm", 128): dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=8, num_warps=8, num_stages=3, AT=True, PM=1)}
# The `mask_norm` configs above need too much shared memory for sm_80, and TMA requires sm_90.
_CFG_BY_CC = {(8, 0): {("mask_norm", 128): dict(BI=4, BJ=8, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=3, AT=True)}}                 # Overrides by compute capability.
_CFG_BY_CC.update(
    dict.fromkeys(
        ((8, 6), (8, 9), (12, 0), (12, 1)),
        {("mask_norm", 128): dict(BI=4, BJ=4, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=2, AT=True)},
    )
)
CFG_VARIANTS = {
    "v1": dict(BI=4, BJ=4, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=2),
    "v2": dict(BI=4, BJ=4, BK=32, BZ=16, GROUP_M=8, num_warps=4, num_stages=3),
    "v3": dict(BI=4, BJ=4, BK=64, BZ=32, GROUP_M=8, num_warps=8, num_stages=2),
    "v4": dict(BI=8, BJ=4, BK=32, BZ=16, GROUP_M=8, num_warps=8, num_stages=2),
    "a1": dict(BI=4, BJ=4, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=3, AT=True),
    "a1s": dict(BI=4, BJ=4, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=2, AT=True),
    "a2": dict(BI=4, BJ=8, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=3, AT=True),
    "a3": dict(BI=8, BJ=4, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=3, AT=True),
    "a4": dict(BI=4, BJ=8, BK=32, BZ=16, GROUP_M=8, num_warps=8, num_stages=4, AT=True),
    "a5": dict(BI=4, BJ=4, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=4, AT=True),
    "a6": dict(BI=4, BJ=8, BK=64, BZ=16, GROUP_M=16, num_warps=8, num_stages=2, AT=True),
    "m1": dict(BI=4, BJ=4, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=3, TMA=True),
    "m2": dict(BI=4, BJ=8, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=3, TMA=True),
    "m3": dict(BI=4, BJ=8, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=4, TMA=True),
    "m4": dict(BI=8, BJ=4, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=3, TMA=True),
    "m5": dict(BI=4, BJ=8, BK=128, BZ=16, GROUP_M=8, num_warps=8, num_stages=2, TMA=True),
    "m6": dict(BI=4, BJ=8, BK=64, BZ=16, GROUP_M=16, num_warps=8, num_stages=3, TMA=True),
    "m7": dict(BI=4, BJ=4, BK=128, BZ=16, GROUP_M=8, num_warps=8, num_stages=3, TMA=True),
    "m8": dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=8, num_warps=8, num_stages=3, TMA=True),
    "p1": dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=8, num_warps=8, num_stages=3, TMA=True, PM=1),
    "p2": dict(BI=4, BJ=8, BK=64, BZ=64, GROUP_M=8, num_warps=8, num_stages=3, TMA=True, PM=1),
    "p3": dict(BI=4, BJ=8, BK=64, BZ=128, GROUP_M=8, num_warps=8, num_stages=2, TMA=True, PM=1),
    "p4": dict(BI=4, BJ=4, BK=64, BZ=64, GROUP_M=8, num_warps=8, num_stages=3, TMA=True, PM=1),
    "p5": dict(BI=4, BJ=4, BK=64, BZ=128, GROUP_M=8, num_warps=8, num_stages=3, TMA=True, PM=1),
    "p6": dict(BI=8, BJ=4, BK=64, BZ=64, GROUP_M=8, num_warps=8, num_stages=3, TMA=True, PM=1),
    "p7": dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=16, num_warps=8, num_stages=3, TMA=True, PM=1),
    "p8": dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=8, num_warps=8, num_stages=3, AT=True, PM=1),
    "p9": dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=8, num_warps=16, num_stages=3, TMA=True, PM=1),
    "f1": dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=8, num_warps=8, num_stages=3, TMA=True, PM=1, FP=True),
    "f2": dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=16, num_warps=8, num_stages=3, TMA=True, PM=1, FP=True),
    "f3": dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=8, num_warps=16, num_stages=3, TMA=True, PM=1, FP=True),
    "f4": dict(
        BI=4, BJ=8, BK=64, BZ=32, GROUP_M=8, num_warps=8, num_stages=3, TMA=True, PM=1, FP=True, PRO_BS=64, PRO_BIP=4
    ),
    "f5": dict(
        BI=4, BJ=8, BK=64, BZ=32, GROUP_M=8, num_warps=8, num_stages=3, TMA=True, PM=1, FP=True, PRO_BS=16, PRO_BIP=16
    ),
    "f6": dict(BI=8, BJ=4, BK=64, BZ=32, GROUP_M=8, num_warps=8, num_stages=3, TMA=True, PM=1, FP=True),
    "f7": dict(BI=4, BJ=8, BK=64, BZ=16, GROUP_M=8, num_warps=8, num_stages=4, TMA=True, PM=1, FP=True),
    "f8": dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=4, num_warps=8, num_stages=3, TMA=True, PM=1, FP=True),
    "f9": dict(BI=4, BJ=8, BK=128, BZ=32, GROUP_M=8, num_warps=8, num_stages=2, TMA=True, PM=1, FP=True),
    "f10": dict(BI=4, BJ=8, BK=64, BZ=32, GROUP_M=32, num_warps=8, num_stages=3, TMA=True, PM=1, FP=True),
    "f11": dict(
        BI=4,
        BJ=8,
        BK=64,
        BZ=32,
        GROUP_M=8,
        num_warps=8,
        num_stages=3,
        TMA=True,
        PM=1,
        FP=True,
        PRO_BS=32,
        PRO_BIP=4,
        PRO_WARPS=4,
    ),
}


def _tma_available():
    try:
        from opt_core.kernels.safe_settings import has_safe_tma

        return has_safe_tma()
    except Exception:
        return False


_CC = {}


def device_cc(device=None):
    """Return the cached (major, minor) compute capability, or None without CUDA."""
    key = str(device)
    if key not in _CC:
        try:
            _CC[key] = tuple(torch.cuda.get_device_capability(device)) if torch.cuda.is_available() else None
        except Exception:
            _CC[key] = None
    return _CC[key]


def cfg_for(form, CZ, device=None):
    """Return (cfg, source), trying FPF_OPM_CFG, then the per-GPU overrides, then the defaults."""
    over = _cfg_override()
    if over is not None:
        return over, "override:" + _os.environ.get("FPF_OPM_CFG", "").strip()
    row = (_CFG_BY_CC.get(device_cc(device)) or {}).get((form, CZ))
    if row is not None:
        return dict(row), "cc%d%d" % device_cc(device)
    cfg = _CFG[(form, CZ)]
    if cfg.get("TMA", False) and not _tma_available():
        return dict(_CFG_NO_TMA[(form, CZ)]), "no_tma"
    return dict(cfg), "default"


def cfg_name(cfg):
    for name, row in CFG_VARIANTS.items():
        if dict(row) == dict(cfg):
            return name
    return None


import os as _os

_KSTATS = {}


def _cfg_override():
    name = _os.environ.get("FPF_OPM_CFG", "").strip()
    return CFG_VARIANTS.get(name) if name else None


def opm_core(
    a, b, cache, form, norm_tensor=None, norm_scalar=1.0, proj_in_kernel=True, cfg=None, chunked=False, prebuilt=None
):
    """Compute the outer-product mean and output projection.

    a, b: [S, N, CH] bf16, already masked.
    """
    if prebuilt is not None:
        A2, BTp, NA, NBj, SK, S, N = prebuilt
        CH = cache["CH"]
        dev = A2.device
    else:
        S, N, CH = a.shape
        dev = a.device
        assert a.dtype == torch.bfloat16 and b.dtype == torch.bfloat16, (a.dtype, b.dtype)
    CZ = cache["CZ"]
    is_mask_norm = form == "mask_norm"
    epi = 0 if not is_mask_norm else (2 if chunked else 1)
    out = torch.empty(N, N, CZ, device=dev, dtype=(torch.float32 if epi == 2 else torch.bfloat16))
    cfg = cfg or cfg_for(form, CZ, dev)[0]
    BI, BJ, BK = cfg["BI"], cfg["BJ"], cfg["BK"]
    BM, BN = BI * CH, BJ * CH
    use_tma = bool(cfg.get("TMA", False))
    a_t = bool(cfg.get("AT", False)) or use_tma
    num_pid_m = triton.cdiv(N, BI)
    num_pid_n = triton.cdiv(N, BJ)
    grid = (num_pid_m * num_pid_n,)
    ws = torch.empty(N, N, CH * CH, device=dev, dtype=torch.bfloat16) if not proj_in_kernel else out
    wout, bias = cache["wout_t"], (cache["bias32"] if cache["bias32"] is not None else cache["wout_t"])
    norm_t = norm_tensor if norm_tensor is not None else wout
    common = dict(
        CH=CH,
        CZ=CZ,
        BI=BI,
        BJ=BJ,
        BK=BK,
        BZ=cfg["BZ"],
        GROUP_M=cfg["GROUP_M"],
        EPI=epi,
        HAS_BIAS=cache["bias32"] is not None,
        PROJ_IN_KERNEL=proj_in_kernel,
        PROJ_MODE=int(cfg.get("PM", 0)),
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    if prebuilt is not None:
        assert use_tma and NA == num_pid_m * BI and NBj == num_pid_n * BJ and SK % BK == 0, (NA, NBj, SK, cfg)
        NB = NBj * CH
        A = A2
        B = None
    elif a_t:
        NA = num_pid_m * BI
        NBj = num_pid_n * BJ
        SK = triton.cdiv(S, BK) * BK
        NB = NBj * CH
        ap = a if NA == N else torch.cat([a, a.new_zeros(S, NA - N, CH)], 1)
        A = torch.zeros(num_pid_m, CH, BI, SK, device=a.device, dtype=a.dtype)
        A[..., :S].copy_(ap.view(S, num_pid_m, BI, CH).permute(1, 3, 2, 0))
        A = A.view(NA * CH, SK)
        if use_tma:
            B = b
        else:
            B = torch.zeros(SK, NBj, CH, device=b.device, dtype=b.dtype)
            B[:S, :N].copy_(b)
            B = B.view(SK, NB)
    else:
        NA = N
        SK = S
        NB = N * CH
        A = a.reshape(S, N * CH).contiguous()
        B = b.reshape(S, N * CH).contiguous()
    if use_tma:
        from triton.tools.tensor_descriptor import TensorDescriptor

        if prebuilt is not None:
            BT = BTp
        else:
            BT = torch.zeros(NBj, CH, SK, device=b.device, dtype=b.dtype)
            BT[:N, :, :S].copy_(b.permute(1, 2, 0))
            BT = BT.view(NB, SK)
        a_desc = TensorDescriptor.from_tensor(A, [BM, BK])
        b_desc = TensorDescriptor.from_tensor(BT, [BN, BK])
        h = _opm_kernel_tma[grid](
            a_desc, b_desc, wout, bias, norm_t, out, ws, SK, N, num_pid_n, float(norm_scalar), **common
        )
    else:
        h = _opm_kernel[grid](
            A, B, wout, bias, norm_t, out, ws, S, SK, N, NB, num_pid_n, float(norm_scalar), A_T=a_t, **common
        )
    key = (form, epi, proj_in_kernel, tuple(sorted(cfg.items())))
    if key not in _KSTATS:
        md = getattr(h, "metadata", None)
        _KSTATS[key] = dict(
            n_regs=getattr(h, "n_regs", None),
            n_spills=getattr(h, "n_spills", None),
            shared=getattr(md, "shared", None) if md is not None else None,
            grid=grid[0],
            NA=NA,
            SK=SK,
            NB=NB,
            fused_prologue=prebuilt is not None,
        )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"[opt_core.ops.msa_opm] cfg={_os.environ.get('FPF_OPM_CFG', 'default')} {dict(cfg)} "
                f"epi={epi} -> {_KSTATS[key]}",
                flush=True,
            )
    if proj_in_kernel:
        return out
    with torch.autocast("cuda", dtype=torch.bfloat16):
        if epi == 0:
            o = torch.nn.functional.linear(ws.view(N * N, CH * CH), cache["wout"], cache["bias16"]).view(N, N, CZ)
            o = o / torch.tensor(norm_scalar, device=o.device, dtype=torch.bfloat16)
        elif epi == 1:
            z = ws.view(N, N, CH * CH)  # The kernel already divided by num_mask before storing, so do not divide again.
            o = torch.nn.functional.linear(z, cache["wout"], cache["bias16"])
        else:
            z = ws.view(N, N, CH * CH)
            o = torch.nn.functional.linear(z, cache["wout"]) + cache["bias32"][CZ:]
    return o


from .._fallback import FPFFallback

pack = _pack


def _fallback_cls():
    return FPFFallback


def scalar_norm_replica(module, m):
    """Repeat upstream's `norm` einsum for an all-ones mask under bf16 autocast.

    Every element is the sum of S ones plus `eps`, in bf16. The sum is exact up to 256. Larger sums
    are rounded, since cuBLAS accumulates in fp32 and outputs bf16.
    """
    S = m.shape[-3]
    ones = m.new_ones(S, 1, 1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        norm = torch.einsum("...abc,...adc->...bdc", ones, ones)
    return (norm + module.eps).flatten()[0]


def forward_scalar_norm(module, m, mask=None, chunk_size=None, inplace_safe=False, proj_in_kernel=True):
    """Run a fused OuterProductMean.forward for modules with `layer_norm` and `linear_*` layers.

    m: [S, N, c_m]. Returns [N, N, c_z].
    """
    F = _fallback_cls()
    if m.dim() != 3:
        raise F("batched_m_not_supported")
    if mask is not None and not bool(torch.all(mask != 0)):
        raise F("msa_mask_not_all_ones")
    cache = _pack(module, "scalar_norm")
    ln = module.layer_norm(m)
    a = module.linear_1(ln)
    b = module.linear_2(ln)
    norm = scalar_norm_replica(module, m)
    return opm_core(
        a.contiguous().to(torch.bfloat16),
        b.contiguous().to(torch.bfloat16),
        cache,
        "scalar_norm",
        norm_scalar=float(norm),
        proj_in_kernel=proj_in_kernel,
    )


def forward_scalar_norm_ws(module, m, mask=None, chunk_size=None, inplace_safe=False):
    return forward_scalar_norm(module, m, mask, chunk_size, inplace_safe, proj_in_kernel=False)


def num_mask_replica(mask_b, chunked):
    """Compute num_mask [N, N] in bf16 from a 0/1 mask [S, N]."""
    S = mask_b.shape[0]
    mf = mask_b.to(torch.float32)
    with torch.autocast("cuda", enabled=False):
        if not chunked:
            return (mf.t() @ mf).to(torch.bfloat16).clamp(min=1)
        acc = None
        for s0 in range(0, S, 64):
            c = (mf[s0 : s0 + 64].t() @ mf[s0 : s0 + 64]).to(torch.bfloat16)
            acc = c if acc is None else (acc + c)
    return acc.clamp(min=1)


def forward_mask_norm(module, m, mask, chunk_size=None, proj_in_kernel=True):
    """Run a fused OuterProductMean.forward for modules with `norm` and `proj_*` layers.

    m: [B, S, N, c_in]. Returns [B, N, N, c_out].
    """
    F = _fallback_cls()
    if m.dim() != 4:
        raise F("rank")
    cache = _pack(module, "mask_norm")
    Bn, S, N, _ = m.shape
    chunked = chunk_size is not None
    cfg = cfg_for("mask_norm", cache["CZ"], m.device)[0]
    if cfg.get("FP", False) and proj_in_kernel:
        outs = []
        for bi in range(Bn):
            pre = fused_prologue(
                m[bi], mask[bi], cache["ln"], cache["wa_t"], cache["wb_t"], cache["ba16"], cache["bb16"], cfg["BI"],
                cfg["BJ"], cfg["BK"], cache["CH"],
                num_warps=cfg.get("PRO_WARPS", 8),
                BS=cfg.get("PRO_BS", 32),
                BIP=cfg.get("PRO_BIP", 8),
            )
            nm = num_mask_triton(mask[bi], N, S, chunked)
            outs.append(
                opm_core(
                    None,
                    None,
                    cache,
                    "mask_norm",
                    norm_tensor=nm,
                    proj_in_kernel=True,
                    chunked=chunked,
                    cfg=cfg,
                    prebuilt=pre + (S, N),
                )
            )
        return outs[0].unsqueeze(0) if Bn == 1 else torch.stack(outs, 0)
    mask_b = mask.unsqueeze(-1).to(m)
    ln = module.norm(m)
    # Multiplying bf16 values by a 0/1 mask is exact.
    mask16 = mask_b.to(torch.bfloat16)
    a = module.proj_a(ln).mul_(mask16)
    b = module.proj_b(ln).mul_(mask16)
    if a.dtype != torch.bfloat16:
        a = a.to(torch.bfloat16)
        b = b.to(torch.bfloat16)
    outs = []
    for bi in range(Bn):
        nm = num_mask_replica(mask_b[bi, :, :, 0], chunked).contiguous()
        outs.append(
            opm_core(
                a[bi].contiguous(),
                b[bi].contiguous(),
                cache,
                "mask_norm",
                norm_tensor=nm,
                proj_in_kernel=proj_in_kernel,
                chunked=chunked,
                cfg=cfg,
            )
        )
    return torch.stack(outs, 0)


def forward_mask_norm_ws(module, m, mask, chunk_size=None):
    return forward_mask_norm(module, m, mask, chunk_size, proj_in_kernel=False)


FPF_META = {
    "outer_product_mean": {
        "ln_mode": "in-kernel",
        "ln_note": (
            "The fused prologue computes LayerNorm statistics in fp32 in a different order than PyTorch, so results "
            "are close to, but not bitwise identical with, the original."
        ),
        "stages": (
            "LN+proj_a+proj_b+mask:K_opm_prologue|num_mask:K_num_mask(bitwise match of the original)|outer GEMM over "
            "S:K_opm(TMA, bf16 operands, fp32 accumulation, bf16 output as in the original "
            "einsum)|/num_mask:K_opm|proj_out(K=1024)+bias:K_opm"
        ),
        "z_passes_removed": {
            "mask_norm_chunked": (
                "Replaces the original 8-chunk loop and the fp32 LayerNorm round trips with a single kernel "
                "that writes the output once."
            )
        },
        "tensor": "z_update[N,N,c_z]",
        "default": (
            "Uses tile configuration f1 (TMA, Triton >= 3.4), falling back to p8 on older Triton, and allocates "
            "no [N,N,1024] workspace."
        ),
        "stock_class": {
            "mask_norm": "OuterProductMean(64,32,128) norm/proj_a/proj_b/proj_o, chunked(N>384)/unchunked",
            "scalar_norm": "OuterProductMean(128,256,32) layer_norm/linear_1/linear_2/linear_out",
        },
        "mma_operands": (
            "bf16 operands, rounded from fp32 at the same points as the original autocast code, with fp32 "
            "accumulation and no TF32"
        ),
    },
}

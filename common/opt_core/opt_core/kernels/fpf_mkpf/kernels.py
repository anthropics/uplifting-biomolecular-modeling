"""Fused-LayerNorm kernels for the Pairformer triangle-attention prologue and transition.

The prologue applies LayerNorm in registers, then computes the q, k, v and g projections. Given the
same LayerNorm output bits, their arithmetic and rounding are identical to those of the prologue it
replaces. For the ending node it reads z transposed by strides instead of copying it.

The transition applies LayerNorm in registers and adds the residual.

LN_ARITH=1 (two-pass fp32, IEEE sqrt) differs slightly from upstream. LN_ARITH=2 selects
fpf_triatt_pro's 'welford' emulation of fast_layernorm, if available. Results are exact only if that
emulation is bit-exact.

Credits: the projection, epilogue and transition kernel mathematics come from fpf_triatt_pro and
fpf_transition, the welford emulation from fpf_triatt_pro (ln_mode='welford'), and the restructured
loops from fpf_glue_v2. This file adds the in-register LayerNorm and the fusions.
"""

import torch, triton, triton.language as tl

try:
    from triton.language.extra import libdevice as _ld  # Prefer libdevice's exp to match fpf_transition.
except Exception:
    try:
        from triton.language.extra.cuda import libdevice as _ld
    except Exception:
        _ld = None
_HAS_LD = tl.constexpr(_ld is not None)


def _range_supports(kw):
    try:
        import inspect

        return kw in inspect.signature(tl.range.__init__).parameters
    except Exception:
        return False


RANGE_HAS_WS = _range_supports("warp_specialize")

# Optional fast_layernorm Welford emulation, used only when LN_ARITH == 2.
try:
    from fpf_triatt_pro.layer_norm import layer_norm_256

    HAS_WELFORD = True
except Exception:
    HAS_WELFORD = False

    # A stub so the kernels parse. The wrappers reject LN_ARITH == 2 without the real function.
    @triton.jit
    def layer_norm_256(x, weight, bias, eps):
        return x


@triton.jit
def _ln_rows(
    zt,
    wln,
    bln,
    rmask,
    eps,
    C: tl.constexpr,
    LN_ARITH: tl.constexpr,
):
    """Apply LayerNorm to a bf16 [BM, C] tile, zeroing rows outside rmask.

    LN_ARITH 1 is two-pass fp32. LN_ARITH 2 emulates fast_layernorm and needs C == 256.
    """
    xf = zt.to(tl.float32)
    if LN_ARITH == 1:
        mean = tl.sum(xf, axis=1) / C
        xc = xf - mean[:, None]
        var = tl.sum(xc * xc, axis=1) / C
        inv = 1.0 / tl.sqrt_rn(var + eps)
        y = xc * inv[:, None] * wln[None, :] + bln[None, :]
    else:
        y = layer_norm_256(xf, wln, bln, eps)
    return tl.where(rmask[:, None], y, 0.0).to(tl.bfloat16)


@triton.jit
def _f1_qkv_chunk(
    x, WQKVG, Q, K, V, cidx, rn, rc, dd64, rowpart, rmask, NJP,
    C: tl.constexpr,
    D: tl.constexpr,
    HD: tl.constexpr,
    BN: tl.constexpr,
):
    n0 = cidx * BN
    wT = tl.load(WQKVG + (n0 + rn)[None, :].to(tl.int64) * C + rc[:, None])  # [C, BN] = W[n0:n0+BN, :]^T
    acc = tl.dot(x, wT)  # One dot over all of C with fp32 accumulation, matching fpf_triatt_pro.
    o16 = acc.to(tl.bfloat16)
    which = n0 // HD
    col0 = n0 - which * HD
    hh64 = ((col0 + rn) // D).to(tl.int64)
    off = rowpart + hh64[None, :] * NJP * D + dd64[None, :]
    if which == 0:
        tl.store(Q + off, o16, mask=rmask[:, None])
    elif which == 1:
        tl.store(K + off, o16, mask=rmask[:, None])
    else:
        tl.store(V + off, o16, mask=rmask[:, None])


@triton.jit
def _f1_prologue_ln_kernel(
    Z,
    LNW,
    LNB,
    WQKVG,
    WB,
    Q,
    K,
    V,
    G,
    BIAS,
    XOUT,
    NI,
    NJ,
    s_zi,
    s_zj,
    eps,
    # Output pitches, equal to NJ and NI unless the outputs are padded.
    NJP,
    NIP,
    C: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    HB: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    BN: tl.constexpr,
    LN_ARITH: tl.constexpr,
    WRITE_X: tl.constexpr,
    GROUP_I: tl.constexpr,
    NUM_STAGES_W: tl.constexpr,
    WS: tl.constexpr,
):
    HD: tl.constexpr = H * D
    BM: tl.constexpr = BI * BJ
    NQKV: tl.constexpr = (3 * HD) // BN
    NG: tl.constexpr = HD // BN
    # Grouped tile order keeps z rows in L2 for the transposed read.
    if GROUP_I > 0:
        pid = tl.program_id(0)
        n_i = tl.cdiv(NI, BI)
        n_j = tl.cdiv(NJ, BJ)
        width = GROUP_I * n_j
        gid = pid // width
        first_i = gid * GROUP_I
        gsz = tl.minimum(n_i - first_i, GROUP_I)
        pid_i = first_i + (pid % width) % gsz
        pid_j = (pid % width) // gsz
    else:
        pid_i = tl.program_id(0)
        pid_j = tl.program_id(1)
    r = tl.arange(0, BM)
    ii = pid_i * BI + r // BJ
    jj = pid_j * BJ + r % BJ
    rmask = (ii < NI) & (jj < NJ)
    rc = tl.arange(0, C)
    ii64 = ii.to(tl.int64)
    jj64 = jj.to(tl.int64)
    # Row (i, j) is z[i, j] for the start node, z[j, i] for the ending node.
    zoff = ii64 * s_zi + jj64 * s_zj
    zt = tl.load(Z + zoff[:, None] + rc[None, :], mask=rmask[:, None], other=0.0)
    wln = tl.load(LNW + rc).to(tl.float32)
    bln = tl.load(LNB + rc).to(tl.float32)
    x = _ln_rows(zt, wln, bln, rmask, eps, C, LN_ARITH)
    if WRITE_X:
        tl.store(XOUT + ((ii64 * NJ + jj64) * C)[:, None] + rc[None, :], x, mask=rmask[:, None])
    rn = tl.arange(0, BN)
    dd64 = (rn % D).to(tl.int64)
    NJP64 = NJP.to(tl.int64)
    rowpart = (ii64[:, None] * H) * NJP64 * D + jj64[:, None] * D
    if WS:
        for cidx in tl.range(0, NQKV, 1, num_stages=NUM_STAGES_W, warp_specialize=True):
            _f1_qkv_chunk(x, WQKVG, Q, K, V, cidx, rn, rc, dd64, rowpart, rmask, NJP64, C, D, HD, BN)
    else:
        for cidx in tl.range(0, NQKV, 1, num_stages=NUM_STAGES_W):
            _f1_qkv_chunk(x, WQKVG, Q, K, V, cidx, rn, rc, dd64, rowpart, rmask, NJP64, C, D, HD, BN)
    goff = (ii64 * NJP64 + jj64) * HD
    for cg in tl.range(0, NG, 1, num_stages=NUM_STAGES_W):
        n0g = 3 * HD + cg * BN
        wTg = tl.load(WQKVG + (n0g + rn)[None, :].to(tl.int64) * C + rc[:, None])
        accg = tl.dot(x, wTg)
        tl.store(G + goff[:, None] + (cg * BN + rn)[None, :], accg.to(tl.bfloat16), mask=rmask[:, None])
    rb = tl.arange(0, HB)
    wbT = tl.load(WB + rb[None, :].to(tl.int64) * C + rc[:, None])
    accb = tl.dot(x, wbT)
    b32 = accb.to(tl.bfloat16).to(tl.float32)
    boff = (rb[None, :].to(tl.int64) * NIP + ii64[:, None]) * NJP64 + jj64[:, None]
    tl.store(BIAS + boff, b32, mask=rmask[:, None] & (rb[None, :] < H))


_LN_ARITH = {"fused": 1, "twopass": 1, "welford": 2}


def prologue_ln(module, z, cch, cfg, ending: bool, ln_arith="fused", out: dict = None, write_x=False):
    """Run the fused LayerNorm and triangle-attention projections on z.

    With ending=True, z is read as z^T through strides. Returns (q, k, v, g, bias), plus the
    LayerNorm output if write_x.
    """
    assert z.dim() == 3 and z.dtype == torch.bfloat16 and z.stride(-1) == 1, (tuple(z.shape), z.dtype, z.stride())
    C, H, D, HB = cch["C"], cch["H"], cch["D"], cch["HB"]
    assert z.shape[-1] == C
    if ending:
        NI, NJ, s_zi, s_zj = int(z.shape[1]), int(z.shape[0]), z.stride(1), z.stride(0)
    else:
        NI, NJ, s_zi, s_zj = int(z.shape[0]), int(z.shape[1]), z.stride(0), z.stride(1)
    HD = H * D
    BN = int(cfg.get("BN", 64))
    assert HD % BN == 0 and (3 * HD) % BN == 0 and BN % D == 0, (HD, BN, D)
    la = _LN_ARITH[ln_arith]
    if la == 2:
        assert HAS_WELFORD, "ln_arith='welford' requires fpf_triatt_pro.layer_norm, which failed to import"
        assert C == 256
    dev = z.device
    if out is None:
        qkv = torch.empty((3, NI, H, NJ, D), dtype=torch.bfloat16, device=dev)
        q, k, v = qkv[0], qkv[1], qkv[2]
        g = torch.empty((NI, NJ, HD), dtype=torch.bfloat16, device=dev)
        bias = torch.empty((H, NI, NJ), dtype=torch.float32, device=dev)
        NJP, NIP, gret, bret = NJ, NI, g, bias
    else:
        q, k, v, bias = out["q"], out["k"], out["v"], out["bias"]
        P = int(q.shape[0])
        assert (
            tuple(q.shape) == (P, H, P, D)
            and k.shape == q.shape
            and v.shape == q.shape
            and q.is_contiguous()
            and k.is_contiguous()
            and v.is_contiguous()
        )
        b4 = bias if bias.dim() == 4 else bias.unsqueeze(0)
        assert tuple(b4.shape) == (1, H, P, P) and b4.is_contiguous() and b4.dtype == torch.float32
        assert NI <= P and NJ <= P
        g = out.get("g")
        if g is None or tuple(g.shape) != (P, P, HD) or g.dtype != torch.bfloat16 or g.device != dev:
            g = torch.zeros((P, P, HD), dtype=torch.bfloat16, device=dev)
            out["g"] = g
        assert g.is_contiguous()
        NJP, NIP, gret, bret = P, P, g[:NI, :NJ], bias
        bias = b4
    xout = torch.empty((NI, NJ, C), dtype=torch.bfloat16, device=dev) if write_x else g
    BI, BJ = int(cfg["BI"]), int(cfg["BJ"])
    GROUP_I = int(cfg.get("GROUP_I", 0) or 0)
    n_i, n_j = triton.cdiv(NI, BI), triton.cdiv(NJ, BJ)
    grid = (n_i * n_j,) if GROUP_I > 0 else (n_i, n_j)
    kw = dict(num_warps=int(cfg["num_warps"]), num_stages=int(cfg.get("num_stages", 2)))
    if cfg.get("maxnreg"):
        kw["maxnreg"] = int(cfg["maxnreg"])
    _f1_prologue_ln_kernel[grid](
        z, cch["lnw"], cch["lnb"], cch["wqkvg"], cch["wb"], q, k, v, g, bias, xout,
        NI, NJ, s_zi, s_zj, float(cch["eps"]), NJP, NIP,
        C=C,
        H=H,
        D=D,
        HB=HB,
        BI=BI,
        BJ=BJ,
        BN=BN,
        LN_ARITH=la,
        WRITE_X=bool(write_x),
        GROUP_I=GROUP_I,
        NUM_STAGES_W=int(cfg.get("NUM_STAGES_W", 2)),
        WS=bool(cfg.get("WS", 0)) and RANGE_HAS_WS,
        **kw,
    )
    outs = (q, k, v, gret, bret)
    return outs + (xout,) if write_x else outs


@triton.jit
def _silu_mul_bf16(a16, b16):
    af = a16.to(tl.float32)
    if _HAS_LD:
        sg = 1.0 / (1.0 + _ld.exp(-af))
    else:
        sg = 1.0 / (1.0 + tl.exp(-af))
    s16 = (af * sg).to(tl.bfloat16)  # Round silu(a) to bf16 here, as upstream's silu output is a bf16 tensor.
    return (s16.to(tl.float32) * b16.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _f3_chunk(
    y, WAB, WO, acc, j, s_wab, s_wo, rc,
    C: tl.constexpr,
    NH: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    IL: tl.constexpr,
):
    rh = j + tl.arange(0, BH)
    if IL == 1:
        r2 = 2 * j + tl.arange(0, 2 * BH)
        wT = tl.load(WAB + r2[None, :] * s_wab + rc[:, None])  # [C, 2 * BH], a and b columns interleaved
        ab = tl.dot(y, wT)
        a32, b32 = tl.split(tl.reshape(ab, (BM, BH, 2)))
        a16 = a32.to(tl.bfloat16)
        b16 = b32.to(tl.bfloat16)
    else:
        waT = tl.load(WAB + rh[None, :] * s_wab + rc[:, None])
        wbT = tl.load(WAB + (rh + NH)[None, :] * s_wab + rc[:, None])
        a16 = tl.dot(y, waT).to(tl.bfloat16)
        b16 = tl.dot(y, wbT).to(tl.bfloat16)
    h = _silu_mul_bf16(a16, b16)
    woT = tl.load(WO + rc[None, :] * s_wo + rh[:, None])  # [BH, C]
    # Accumulate hidden chunks in ascending order in fp32 so rounding matches fpf_transition.
    return tl.dot(h, woT, acc)


@triton.jit
def _f3_transition_ln_kernel(
    Z, LNW, LNB, WAB, WO, OUT, M, s_zm, s_wab, s_wo, s_om, eps,
    C: tl.constexpr,
    NH: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    IL: tl.constexpr,
    LN_ARITH: tl.constexpr,
    NUM_STAGES_H: tl.constexpr,
    WS: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    rc = tl.arange(0, C)
    mmask = rm < M
    rm64 = rm.to(tl.int64)
    # The only read of z, for both LayerNorm and the residual.
    zt = tl.load(Z + rm64[:, None] * s_zm + rc[None, :], mask=mmask[:, None], other=0.0)
    wln = tl.load(LNW + rc).to(tl.float32)
    bln = tl.load(LNB + rc).to(tl.float32)
    y = _ln_rows(zt, wln, bln, mmask, eps, C, LN_ARITH)
    acc = tl.zeros((BM, C), dtype=tl.float32)
    if WS:
        for j in tl.range(0, NH, BH, num_stages=NUM_STAGES_H, warp_specialize=True):
            acc = _f3_chunk(y, WAB, WO, acc, j, s_wab, s_wo, rc, C, NH, BM, BH, IL)
    else:
        for j in tl.range(0, NH, BH, num_stages=NUM_STAGES_H):
            acc = _f3_chunk(y, WAB, WO, acc, j, s_wab, s_wo, rc, C, NH, BM, BH, IL)
    o16 = acc.to(tl.bfloat16)  # Round the update to bf16 before the residual add, as upstream's module output is bf16.
    outv = (zt.to(tl.float32) + o16.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + rm64[:, None] * s_om + rc[None, :], outv, mask=mmask[:, None])


def transition_ln(z2d, cache, out2d, cfg, ln_arith="fused"):
    """Write out2d = z2d + transition(LayerNorm(z2d)) for bf16 [M, 256] rows.

    out2d may alias z2d, since each program loads its rows before storing them.
    """
    M, C = z2d.shape
    assert C == 256 and z2d.stride(1) == 1 and out2d.stride(1) == 1
    wo16 = cache["wo16"]
    NH = wo16.shape[1]
    BM, BH, IL = int(cfg["BM"]), int(cfg["BH"]), int(cfg.get("IL", 1))
    assert NH % BH == 0
    wab = cache["wabI16"] if IL == 1 else cache["wab16"]
    la = _LN_ARITH[ln_arith]
    if la == 2:
        assert HAS_WELFORD and C == 256
    if M == 0:
        return out2d
    grid = (triton.cdiv(M, BM),)
    kw = dict(num_warps=int(cfg["num_warps"]), num_stages=int(cfg.get("num_stages", 2)))
    if cfg.get("maxnreg"):
        kw["maxnreg"] = int(cfg["maxnreg"])
    _f3_transition_ln_kernel[grid](
        z2d, cache["lnw16"], cache["lnb16"], wab, wo16, out2d, M, z2d.stride(0), wab.stride(0), wo16.stride(0),
        out2d.stride(0), float(cache["eps"]),
        C=C,
        NH=NH,
        BM=BM,
        BH=BH,
        IL=IL,
        LN_ARITH=la,
        NUM_STAGES_H=int(cfg.get("num_stages", 2)),
        WS=bool(cfg.get("WS", 0)) and RANGE_HAS_WS,
        **kw,
    )
    return out2d


@triton.jit
def _f3v2_transition_ln_kernel(
    Z, LNW, LNB, WAB, WO, OUT, M, s_zm, s_wab, s_wo, s_om, eps,
    C: tl.constexpr,
    NH: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    IL: tl.constexpr,
    LN_ARITH: tl.constexpr,
    RES_MODE: tl.constexpr,  # If 1, reload z for the residual to free registers.
    NUM_STAGES_H: tl.constexpr,
    WS: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    rc = tl.arange(0, C)
    mmask = rm < M
    rm64 = rm.to(tl.int64)
    zptr = Z + rm64[:, None] * s_zm + rc[None, :]
    zt = tl.load(zptr, mask=mmask[:, None], other=0.0)
    wln = tl.load(LNW + rc).to(tl.float32)
    bln = tl.load(LNB + rc).to(tl.float32)
    y = _ln_rows(zt, wln, bln, mmask, eps, C, LN_ARITH)
    acc = tl.zeros((BM, C), dtype=tl.float32)
    if WS:
        for j in tl.range(0, NH, BH, num_stages=NUM_STAGES_H, warp_specialize=True):
            acc = _f3_chunk(y, WAB, WO, acc, j, s_wab, s_wo, rc, C, NH, BM, BH, IL)
    else:
        for j in tl.range(0, NH, BH, num_stages=NUM_STAGES_H):
            acc = _f3_chunk(y, WAB, WO, acc, j, s_wab, s_wo, rc, C, NH, BM, BH, IL)
    o16 = acc.to(tl.bfloat16)
    if RES_MODE == 1:
        zr = tl.load(zptr, mask=mmask[:, None], other=0.0)
    else:
        zr = zt
    outv = (zr.to(tl.float32) + o16.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + rm64[:, None] * s_om + rc[None, :], outv, mask=mmask[:, None])


def transition_ln_v2(z2d, cache, out2d, cfg, ln_arith="fused"):
    """Variant of transition_ln that can reload z for the residual to save registers.

    out2d may still alias z2d, since each program rereads only its own rows before storing them.
    """
    M, C = z2d.shape
    assert C == 256 and z2d.stride(1) == 1 and out2d.stride(1) == 1
    wo16 = cache["wo16"]
    NH = wo16.shape[1]
    BM, BH, IL = int(cfg["BM"]), int(cfg["BH"]), int(cfg.get("IL", 1))
    assert NH % BH == 0
    wab = cache["wabI16"] if IL == 1 else cache["wab16"]
    la = _LN_ARITH[ln_arith]
    if la == 2:
        assert HAS_WELFORD and C == 256
    if M == 0:
        return out2d
    grid = (triton.cdiv(M, BM),)
    kw = dict(num_warps=int(cfg["num_warps"]), num_stages=int(cfg.get("num_stages", 2)))
    if cfg.get("maxnreg"):
        kw["maxnreg"] = int(cfg["maxnreg"])
    _f3v2_transition_ln_kernel[grid](
        z2d, cache["lnw16"], cache["lnb16"], wab, wo16, out2d, M, z2d.stride(0), wab.stride(0), wo16.stride(0),
        out2d.stride(0), float(cache["eps"]),
        C=C,
        NH=NH,
        BM=BM,
        BH=BH,
        IL=IL,
        LN_ARITH=la,
        RES_MODE=int(cfg.get("RES_MODE", 1)),
        NUM_STAGES_H=int(cfg.get("NUM_STAGES_H", cfg.get("num_stages", 2))),
        WS=bool(cfg.get("WS", 0)) and RANGE_HAS_WS,
        **kw,
    )
    return out2d


# Transition variant that stages the LayerNorm output through a global scratch buffer to avoid register spills on sm_90.
@triton.jit
def _f3v3_transition_ln_kernel(
    Z, LNW, LNB, WAB, WO, OUT, YS, M, s_zm, s_wab, s_wo, s_om, eps,
    C: tl.constexpr,
    NH: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    IL: tl.constexpr,
    LN_ARITH: tl.constexpr,
    NUM_STAGES_H: tl.constexpr,
    WS: tl.constexpr,
):
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    rc = tl.arange(0, C)
    mmask = rm < M
    rm64 = rm.to(tl.int64)
    zptr = Z + rm64[:, None] * s_zm + rc[None, :]
    zt = tl.load(zptr, mask=mmask[:, None], other=0.0)
    wln = tl.load(LNW + rc).to(tl.float32)
    bln = tl.load(LNB + rc).to(tl.float32)
    y0 = _ln_rows(zt, wln, bln, mmask, eps, C, LN_ARITH)
    yptr = YS + rm64[:, None] * C + rc[None, :]
    tl.store(yptr, y0, mask=mmask[:, None])
    tl.debug_barrier()  # Make this tile's y rows visible to all warps before reloading them.
    y = tl.load(yptr, mask=mmask[:, None], other=0.0)
    acc = tl.zeros((BM, C), dtype=tl.float32)
    if WS:
        for j in tl.range(0, NH, BH, num_stages=NUM_STAGES_H, warp_specialize=True):
            acc = _f3_chunk(y, WAB, WO, acc, j, s_wab, s_wo, rc, C, NH, BM, BH, IL)
    else:
        for j in tl.range(0, NH, BH, num_stages=NUM_STAGES_H):
            acc = _f3_chunk(y, WAB, WO, acc, j, s_wab, s_wo, rc, C, NH, BM, BH, IL)
    o16 = acc.to(tl.bfloat16)
    zr = tl.load(zptr, mask=mmask[:, None], other=0.0)
    outv = (zr.to(tl.float32) + o16.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + rm64[:, None] * s_om + rc[None, :], outv, mask=mmask[:, None])


_SCRATCH = {}


def _scratch(M, C, device):
    """Return a grow-only per-device bf16 [M, C] scratch buffer.

    Once the buffer is large enough, nothing is allocated, so CUDA graph capture is safe after warm-up.
    """
    key = (device.type, device.index)
    t = _SCRATCH.get(key)
    if t is None or t.numel() < M * C:
        t = torch.empty(M * C, dtype=torch.bfloat16, device=device)
        _SCRATCH[key] = t
    return t[: M * C].view(M, C)


def transition_ln_v3(z2d, cache, out2d, cfg, ln_arith="fused"):
    """Variant of transition_ln that stages the LayerNorm output through a scratch buffer."""
    M, C = z2d.shape
    assert C == 256 and z2d.stride(1) == 1 and out2d.stride(1) == 1
    wo16 = cache["wo16"]
    NH = wo16.shape[1]
    BM, BH, IL = int(cfg["BM"]), int(cfg["BH"]), int(cfg.get("IL", 1))
    assert NH % BH == 0
    wab = cache["wabI16"] if IL == 1 else cache["wab16"]
    la = _LN_ARITH[ln_arith]
    if la == 2:
        assert HAS_WELFORD and C == 256
    if M == 0:
        return out2d
    ys = _scratch(M, C, z2d.device)
    grid = (triton.cdiv(M, BM),)
    kw = dict(num_warps=int(cfg["num_warps"]), num_stages=int(cfg.get("num_stages", 2)))
    if cfg.get("maxnreg"):
        kw["maxnreg"] = int(cfg["maxnreg"])
    _f3v3_transition_ln_kernel[grid](
        z2d, cache["lnw16"], cache["lnb16"], wab, wo16, out2d, ys, M, z2d.stride(0), wab.stride(0), wo16.stride(0),
        out2d.stride(0), float(cache["eps"]),
        C=C,
        NH=NH,
        BM=BM,
        BH=BH,
        IL=IL,
        LN_ARITH=la,
        NUM_STAGES_H=int(cfg.get("NUM_STAGES_H", cfg.get("num_stages", 2))),
        WS=bool(cfg.get("WS", 0)) and RANGE_HAS_WS,
        **kw,
    )
    return out2d

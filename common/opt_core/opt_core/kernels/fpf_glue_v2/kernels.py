"""Triton kernels for the triangle attention projections and the SwiGLU transition.

They restructure the loops of fpf_triatt_pro, fpf_triatt_epi and fpf_transition but keep the same
math, rounding points and accumulation order, so outputs are expected to be bit-identical.
"""

from __future__ import annotations
import os, math
import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice as _ld
except Exception:  # pragma: no cover
    try:
        from triton.language.extra.cuda import libdevice as _ld
    except Exception:
        _ld = None
_HAS_LD = tl.constexpr(_ld is not None)


# Probe once which tl.range keywords this Triton version accepts.
def _range_supports(kw):
    try:
        import inspect

        return kw in inspect.signature(tl.range.__init__).parameters
    except Exception:
        return False


RANGE_HAS_WS = _range_supports("warp_specialize")
RANGE_HAS_FLATTEN = _range_supports("flatten")


@triton.jit
def _pro_qkv_chunk(
    x, WQKVG, QKV, cidx, rn, rc, dd64, plane, rowpart, rmask, NJP,
    C: tl.constexpr,
    D: tl.constexpr,
    HD: tl.constexpr,
    BN: tl.constexpr,
):
    n0 = cidx * BN
    wT = tl.load(WQKVG + (n0 + rn)[None, :].to(tl.int64) * C + rc[:, None])
    acc = tl.dot(x, wT)  # Accumulate in fp32 over all of C in one dot, matching fpf_triatt_pro.
    o16 = acc.to(tl.bfloat16)
    which = n0 // HD
    col0 = n0 - which * HD
    hh64 = ((col0 + rn) // D).to(tl.int64)
    off = which * plane + rowpart + hh64[None, :] * NJP * D + dd64[None, :]
    tl.store(QKV + off, o16, mask=rmask[:, None])


@triton.jit
def _pro_v4_kernel(
    XLN,
    WQKVG,
    WB,
    QKV,
    G,
    BIAS,
    NI,
    NJ,
    # plane: element offset between the q, k and v outputs.
    NJP,
    NIP,
    plane,
    C: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    HB: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    BN: tl.constexpr,
    NUM_STAGES_W: tl.constexpr,
    WS: tl.constexpr,
    GLOOP: tl.constexpr,
):
    HD: tl.constexpr = H * D
    BM: tl.constexpr = BI * BJ
    NQKV: tl.constexpr = (3 * HD) // BN
    NG: tl.constexpr = HD // BN
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    r = tl.arange(0, BM)
    ii = pid_i * BI + r // BJ
    jj = pid_j * BJ + r % BJ
    rmask = (ii < NI) & (jj < NJ)
    rc = tl.arange(0, C)
    ii64 = ii.to(tl.int64)
    jj64 = jj.to(tl.int64)
    xrow = (ii64 * NJ + jj64) * C
    x = tl.load(XLN + xrow[:, None] + rc[None, :], mask=rmask[:, None], other=0.0)  # [BM, C] bf16 LayerNorm output
    rn = tl.arange(0, BN)
    dd64 = (rn % D).to(tl.int64)
    plane = plane.to(tl.int64)
    NJP64 = NJP.to(tl.int64)
    rowpart = (ii64[:, None] * H) * NJP64 * D + jj64[:, None] * D
    if WS:
        for cidx in tl.range(0, NQKV, 1, num_stages=NUM_STAGES_W, warp_specialize=True):
            _pro_qkv_chunk(x, WQKVG, QKV, cidx, rn, rc, dd64, plane, rowpart, rmask, NJP64, C, D, HD, BN)
    else:
        for cidx in tl.range(0, NQKV, 1, num_stages=NUM_STAGES_W):
            _pro_qkv_chunk(x, WQKVG, QKV, cidx, rn, rc, dd64, plane, rowpart, rmask, NJP64, C, D, HD, BN)
    # Gate projection g [I, J, H*D] before the sigmoid, with row pitch NJP.
    goff = (ii64 * NJP64 + jj64) * HD
    if GLOOP:
        for cg in tl.range(0, NG, 1, num_stages=NUM_STAGES_W):
            n0g = 3 * HD + cg * BN
            wTg = tl.load(WQKVG + (n0g + rn)[None, :].to(tl.int64) * C + rc[:, None])
            accg = tl.dot(x, wTg)
            tl.store(G + goff[:, None] + (cg * BN + rn)[None, :], accg.to(tl.bfloat16), mask=rmask[:, None])
    else:
        for cg in tl.static_range(0, NG):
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


@triton.jit
def _pro_qkv_chunk3(
    x, WQKVG, Q, K, V, cidx, rn, rc, dd64, rowpart, rmask, NJP,
    C: tl.constexpr,
    D: tl.constexpr,
    HD: tl.constexpr,
    BN: tl.constexpr,
):
    n0 = cidx * BN
    wT = tl.load(WQKVG + (n0 + rn)[None, :].to(tl.int64) * C + rc[:, None])
    acc = tl.dot(x, wT)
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
def _pro_v4_kernel_1(
    XLN, WQKVG, WB, Q, K, V, G, BIAS,
    NI, NJ, NJP, NIP,
    C: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    HB: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    BN: tl.constexpr,
    NUM_STAGES_W: tl.constexpr,
    WS: tl.constexpr,
    GLOOP: tl.constexpr,
):
    """Variant of `_pro_v4_kernel` with separate q, k and v pointers."""
    HD: tl.constexpr = H * D
    BM: tl.constexpr = BI * BJ
    NQKV: tl.constexpr = (3 * HD) // BN
    NG: tl.constexpr = HD // BN
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    r = tl.arange(0, BM)
    ii = pid_i * BI + r // BJ
    jj = pid_j * BJ + r % BJ
    rmask = (ii < NI) & (jj < NJ)
    rc = tl.arange(0, C)
    ii64 = ii.to(tl.int64)
    jj64 = jj.to(tl.int64)
    xrow = (ii64 * NJ + jj64) * C
    x = tl.load(XLN + xrow[:, None] + rc[None, :], mask=rmask[:, None], other=0.0)
    rn = tl.arange(0, BN)
    dd64 = (rn % D).to(tl.int64)
    NJP64 = NJP.to(tl.int64)
    rowpart = (ii64[:, None] * H) * NJP64 * D + jj64[:, None] * D
    for cidx in tl.range(0, NQKV, 1, num_stages=NUM_STAGES_W):
        _pro_qkv_chunk3(x, WQKVG, Q, K, V, cidx, rn, rc, dd64, rowpart, rmask, NJP64, C, D, HD, BN)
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


def prologue_v4(module, x_ln, cch, cfg):
    """Project LayerNorm output to q, k, v, gate and triangle bias.

    x_ln is [NI, NJ, C] bf16 contiguous.
    """
    C, H, D, HB = cch["C"], cch["H"], cch["D"], cch["HB"]
    NI, NJ = x_ln.shape[0], x_ln.shape[1]
    assert x_ln.is_contiguous() and x_ln.dtype == torch.bfloat16 and x_ln.shape[2] == C
    HD = H * D
    BN = int(cfg.get("BN", 128))
    assert HD % BN == 0 and (3 * HD) % BN == 0 and BN % D == 0, (HD, BN, D)
    dev = x_ln.device
    qkv = torch.empty((3, NI, H, NJ, D), dtype=torch.bfloat16, device=dev)
    g = torch.empty((NI, NJ, HD), dtype=torch.bfloat16, device=dev)
    bias = torch.empty((H, NI, NJ), dtype=torch.float32, device=dev)
    BI, BJ = int(cfg["BI"]), int(cfg["BJ"])
    grid = (triton.cdiv(NI, BI), triton.cdiv(NJ, BJ))
    kw = dict(num_warps=int(cfg["num_warps"]), num_stages=int(cfg.get("num_stages", 2)))
    if cfg.get("maxnreg"):
        kw["maxnreg"] = int(cfg["maxnreg"])
    _pro_v4_kernel[grid](
        x_ln, cch["wqkvg"], cch["wb"], qkv, g, bias, NI, NJ, NJ, NI, NI * H * NJ * D,
        C=C,
        H=H,
        D=D,
        HB=HB,
        BI=BI,
        BJ=BJ,
        BN=BN,
        NUM_STAGES_W=int(cfg.get("NUM_STAGES_W", 2)),
        WS=bool(cfg.get("WS", 0)) and RANGE_HAS_WS,
        GLOOP=bool(cfg.get("GLOOP", 1)),
        **kw,
    )
    return qkv[0], qkv[1], qkv[2], g, bias


def prologue_v4_padded(module, x_ln, cch, cfg, out: dict):
    """Like `prologue_v4`, but write into the padded buffers in `out`.

    q, k, v are [P, H, P, D] and bias is [1, H, P, P]. The caller must initialize the padding, which
    is not written.
    """
    C, H, D, HB = cch["C"], cch["H"], cch["D"], cch["HB"]
    NI, NJ = int(x_ln.shape[0]), int(x_ln.shape[1])
    assert x_ln.dim() == 3 and x_ln.is_contiguous() and x_ln.dtype == torch.bfloat16 and x_ln.shape[2] == C
    HD = H * D
    BN = int(cfg.get("BN", 128))
    assert HD % BN == 0 and (3 * HD) % BN == 0 and BN % D == 0, (HD, BN, D)
    q, k, v, bias = out["q"], out["k"], out["v"], out["bias"]
    P = int(q.shape[0])
    assert (
        tuple(q.shape) == (P, H, P, D)
        and k.shape == q.shape
        and v.shape == q.shape
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    ), (tuple(q.shape), H, P, D)
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16 and q.device == x_ln.device
    b4 = bias if bias.dim() == 4 else bias.unsqueeze(0)
    assert tuple(b4.shape) == (1, H, P, P) and b4.is_contiguous() and b4.dtype == torch.float32, (
        tuple(bias.shape),
        (1, H, P, P),
        bias.dtype,
    )
    assert NI <= P and NJ <= P, (NI, NJ, P)
    g = out.get("g")
    if g is None or tuple(g.shape) != (P, P, HD) or g.dtype != torch.bfloat16 or not g.is_contiguous():
        g = torch.empty((P, P, HD), dtype=torch.bfloat16, device=x_ln.device)
        out["g"] = g
    esz = q.element_size()
    dk, dv = k.data_ptr() - q.data_ptr(), v.data_ptr() - q.data_ptr()
    if dk % esz == 0 and dv == 2 * dk and dk > 0:
        launches = [(q, 3, dk // esz)]  # q, k and v are evenly spaced, so one base pointer addresses all three.
    else:
        launches = None
    BI, BJ = int(cfg["BI"]), int(cfg["BJ"])
    grid = (triton.cdiv(NI, BI), triton.cdiv(NJ, BJ))
    kw = dict(num_warps=int(cfg["num_warps"]), num_stages=int(cfg.get("num_stages", 2)))
    if cfg.get("maxnreg"):
        kw["maxnreg"] = int(cfg["maxnreg"])
    common = dict(
        C=C,
        H=H,
        D=D,
        HB=HB,
        BI=BI,
        BJ=BJ,
        BN=BN,
        NUM_STAGES_W=int(cfg.get("NUM_STAGES_W", 2)),
        WS=bool(cfg.get("WS", 0)) and RANGE_HAS_WS,
        GLOOP=bool(cfg.get("GLOOP", 1)),
    )
    if launches is not None:
        _pro_v4_kernel[grid](x_ln, cch["wqkvg"], cch["wb"], q, g, b4, NI, NJ, P, P, launches[0][2], **common, **kw)
    else:
        # q, k and v are not evenly spaced, so pass them as separate pointers.
        _pro_v4_kernel_1[grid](x_ln, cch["wqkvg"], cch["wb"], q, k, v, g, b4, NI, NJ, P, P, **common, **kw)
    return q, k, v, g[:NI, :NJ], bias


@triton.jit
def _epi_k_chunk(
    acc, o_row, g_row, WT, kc, kk, n, rmask, so_h, swt_k, D: tl.constexpr, KC: tl.constexpr, USE_LD: tl.constexpr
):
    k = kc * KC + kk
    hh = k // D
    dd = k - hh * D
    o_t = tl.load(o_row + (hh * so_h + dd)[None, :], mask=rmask[:, None], other=0.0)
    g_t = tl.load(g_row + k[None, :], mask=rmask[:, None], other=0.0)
    gf = g_t.to(tl.float32)
    if USE_LD:
        e = _ld.exp(-gf)
    else:
        e = tl.exp(-gf)
    sg = (1.0 / (1.0 + e)).to(tl.bfloat16).to(tl.float32)  # Match ATen's bf16 sigmoid: fp32 math, bf16 rounding.
    gated = (o_t.to(tl.float32) * sg).to(tl.bfloat16)
    w = tl.load(WT + k[:, None].to(tl.int64) * swt_k + n[None, :])  # [KC, C] rows of Wo^T
    return tl.dot(gated, w, acc)  # Accumulate in fp32 over ascending K, matching fpf_triatt_epi.


@triton.jit
def _epi_v3_kernel(
    O, G, WT, Z, OUT,
    I, J,
    so_b, so_i, so_h, so_j,
    sg_b, sg_i, sg_j,
    swt_k,
    sz_b, sz_r, sz_c,
    su_b, su_i, su_j,
    H: tl.constexpr,
    D: tl.constexpr,
    C: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    KC: tl.constexpr,
    NUM_STAGES_K: tl.constexpr,
    WS: tl.constexpr,
    ENDING: tl.constexpr,
    RESIDUAL: tl.constexpr,
    USE_LD: tl.constexpr,
):
    BM: tl.constexpr = BI * BJ
    K: tl.constexpr = H * D
    NKC: tl.constexpr = K // KC
    pid_i = tl.program_id(0)
    pid_j = tl.program_id(1)
    pid_b = tl.program_id(2).to(tl.int64)
    r = tl.arange(0, BM)
    ii = pid_i * BI + r // BJ
    jj = pid_j * BJ + r % BJ
    rmask = (ii < I) & (jj < J)
    ii64 = ii.to(tl.int64)
    jj64 = jj.to(tl.int64)
    kk = tl.arange(0, KC)
    n = tl.arange(0, C)
    o_row = O + pid_b * so_b + ii64[:, None] * so_i + jj64[:, None] * so_j
    g_row = G + pid_b * sg_b + ii64[:, None] * sg_i + jj64[:, None] * sg_j
    acc = tl.zeros((BM, C), dtype=tl.float32)
    if WS:
        for kc in tl.range(0, NKC, 1, num_stages=NUM_STAGES_K, warp_specialize=True):
            acc = _epi_k_chunk(acc, o_row, g_row, WT, kc, kk, n, rmask, so_h, swt_k, D, KC, USE_LD)
    else:
        for kc in tl.range(0, NKC, 1, num_stages=NUM_STAGES_K):
            acc = _epi_k_chunk(acc, o_row, g_row, WT, kc, kk, n, rmask, so_h, swt_k, D, KC, USE_LD)
    u16 = acc.to(tl.bfloat16)
    if RESIDUAL:
        if ENDING:
            z_ptr = Z + pid_b * sz_b + jj64[:, None] * sz_r + ii64[:, None] * sz_c + n[None, :]
        else:
            z_ptr = Z + pid_b * sz_b + ii64[:, None] * sz_r + jj64[:, None] * sz_c + n[None, :]
        zt = tl.load(z_ptr, mask=rmask[:, None], other=0.0)
        znew = (zt.to(tl.float32) + u16.to(tl.float32)).to(tl.bfloat16)
        tl.store(z_ptr, znew, mask=rmask[:, None])
    else:
        u_ptr = OUT + pid_b * su_b + ii64[:, None] * su_i + jj64[:, None] * su_j + n[None, :]
        tl.store(u_ptr, u16, mask=rmask[:, None])


def epilogue_v3(o, g, wo16, z=None, *, ending=False, residual=False, out=None, cfg=None, woT16=None):
    """Apply the sigmoid gate and output projection to triangle attention output.

    o is [..., I, H, J, D], and `cfg` is required.
    """
    from fpf_triatt_epi.epilogue import _as5, _woT

    o5 = _as5(o, "ihjd")
    Bo, I, H, J, D = o5.shape
    assert o5.stride(-1) == 1
    HD = H * D
    g4 = g.reshape((-1,) + tuple(g.shape[-3:])) if g.dim() != 4 else g
    if g4.dim() == 3:
        g4 = g4.unsqueeze(0)
    B = g4.shape[0]
    assert Bo in (B, 1) and g4.shape == (B, I, J, HD) and g4.stride(-1) == 1
    so_b = o5.stride(0) if Bo == B else 0
    c_out, K = wo16.shape
    assert K == HD and wo16.stride(1) == 1 and wo16.dtype == torch.bfloat16
    KC = int(cfg.get("KC", 64))
    assert K % KC == 0 and KC % 16 == 0
    BI, BJ = int(cfg["BI"]), int(cfg["BJ"])
    use_ld = _ld is not None
    wt = _woT(wo16, woT16)
    grid = (triton.cdiv(I, BI), triton.cdiv(J, BJ), B)
    kw = dict(num_warps=int(cfg["num_warps"]), num_stages=int(cfg.get("num_stages", 1)))
    if cfg.get("maxnreg"):
        kw["maxnreg"] = int(cfg["maxnreg"])
    common = dict(
        H=H,
        D=D,
        C=c_out,
        BI=BI,
        BJ=BJ,
        KC=KC,
        NUM_STAGES_K=int(cfg.get("NUM_STAGES_K", 2)),
        WS=bool(cfg.get("WS", 0)) and RANGE_HAS_WS,
        USE_LD=use_ld,
    )
    if residual:
        assert z is not None and z.dtype == torch.bfloat16 and z.stride(-1) == 1
        z4 = z if z.dim() == 4 else (z.unsqueeze(0) if z.dim() == 3 else z.reshape((-1,) + tuple(z.shape[-3:])))
        assert z4.shape == ((B, J, I, c_out) if ending else (B, I, J, c_out)) and z4.data_ptr() == z.data_ptr()
        _epi_v3_kernel[grid](
            o5, g4, wt, z4, z4, I, J, so_b, o5.stride(1), o5.stride(2), o5.stride(3), g4.stride(0), g4.stride(1),
            g4.stride(2), wt.stride(0), z4.stride(0), z4.stride(1), z4.stride(2), 0, 0, 0,
            ENDING=bool(ending),
            RESIDUAL=True,
            **common,
            **kw,
        )
        return None
    if out is None:
        out = torch.empty((B, I, J, c_out), dtype=torch.bfloat16, device=o5.device)
    out4 = out if out.dim() == 4 else out.view((B, I, J, c_out))
    _epi_v3_kernel[grid](
        o5, g4, wt, out4, out4, I, J, so_b, o5.stride(1), o5.stride(2), o5.stride(3), g4.stride(0), g4.stride(1),
        g4.stride(2), wt.stride(0), 0, 0, 0, out4.stride(0), out4.stride(1), out4.stride(2),
        ENDING=False,
        RESIDUAL=False,
        **common,
        **kw,
    )
    return out4.reshape(tuple(g.shape[:-1]) + (c_out,))


@triton.jit
def _silu_mul_bf16(a16, b16):
    af = a16.to(tl.float32)
    if _HAS_LD:
        e = _ld.exp(-af)
    else:
        e = tl.exp(-af)
    sv = (af / (1.0 + e)).to(tl.bfloat16).to(tl.float32)
    return (b16.to(tl.float32) * sv).to(tl.bfloat16)


@triton.jit
def _transition_chunk(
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
        wT = tl.load(WAB + r2[None, :] * s_wab + rc[:, None])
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
    woT = tl.load(WO + rc[None, :] * s_wo + rh[:, None])
    return tl.dot(h, woT, acc)


@triton.jit
def _transition_v3_kernel(
    Y, WAB, WO, OUT, RES, M, s_ym, s_wab, s_wo, s_om, s_rm,
    C: tl.constexpr,
    NH: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    IL: tl.constexpr,
    HAS_RES: tl.constexpr,
    NUM_STAGES_H: tl.constexpr,
    WS: tl.constexpr,
    FLAT: tl.constexpr,
):
    """Fused SwiGLU transition for C == 256.

    Y [M, C] bf16, WAB [2*NH, C], WO [C, NH]. WAB stacks the two input projection weights, with
    their rows interleaved if IL == 1.
    """
    pid = tl.program_id(0)
    rm = pid * BM + tl.arange(0, BM)
    mrow = rm < M
    rc = tl.arange(0, C)
    rm64 = rm.to(tl.int64)
    y = tl.load(Y + rm64[:, None] * s_ym + rc[None, :], mask=mrow[:, None], other=0.0)
    acc = tl.zeros((BM, C), dtype=tl.float32)
    if WS:
        for j in tl.range(0, NH, BH, num_stages=NUM_STAGES_H, warp_specialize=True):
            acc = _transition_chunk(y, WAB, WO, acc, j, s_wab, s_wo, rc, C, NH, BM, BH, IL)
    elif FLAT:
        for j in tl.range(0, NH, BH, num_stages=NUM_STAGES_H, flatten=True):
            acc = _transition_chunk(y, WAB, WO, acc, j, s_wab, s_wo, rc, C, NH, BM, BH, IL)
    else:
        for j in tl.range(0, NH, BH, num_stages=NUM_STAGES_H):
            acc = _transition_chunk(y, WAB, WO, acc, j, s_wab, s_wo, rc, C, NH, BM, BH, IL)
    o16 = acc.to(tl.bfloat16)
    if HAS_RES:
        rr = tl.load(RES + rm64[:, None] * s_rm + rc[None, :], mask=mrow[:, None], other=0.0)
        o16 = (rr.to(tl.float32) + o16.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + rm64[:, None] * s_om + rc[None, :], o16, mask=mrow[:, None])


def transition_v3(y2d, cache, out2d, res2d=None, cfg=None):
    """Apply the transition to LayerNorm output y2d, add res2d if given, and write to out2d."""
    M, C = y2d.shape
    assert C == 256 and y2d.stride(1) == 1 and out2d.stride(1) == 1
    wo16 = cache["wo16"]
    NH = wo16.shape[1]
    BM, BH, IL = int(cfg["BM"]), int(cfg["BH"]), int(cfg.get("IL", 0))
    wab = cache["wabI16"] if IL == 1 else cache["wab16"]
    res = res2d if res2d is not None else out2d
    kw = dict(num_warps=int(cfg["num_warps"]), num_stages=int(cfg["num_stages"]))
    if cfg.get("maxnreg"):
        kw["maxnreg"] = int(cfg["maxnreg"])
    _transition_v3_kernel[(triton.cdiv(M, BM),)](
        y2d, wab, wo16, out2d, res, M, y2d.stride(0), wab.stride(0), wo16.stride(0), out2d.stride(0), res.stride(0),
        C=C,
        NH=NH,
        BM=BM,
        BH=BH,
        IL=IL,
        HAS_RES=(res2d is not None),
        NUM_STAGES_H=int(cfg["num_stages"]),
        WS=bool(cfg.get("WS", 0)) and RANGE_HAS_WS,
        FLAT=bool(cfg.get("FLAT", 0)) and RANGE_HAS_FLATTEN,
        **kw,
    )
    return out2d

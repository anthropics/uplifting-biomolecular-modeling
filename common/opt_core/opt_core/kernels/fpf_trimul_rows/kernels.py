"""Triton kernels for the row-block triangle multiplicative update.

K1 applies LayerNorm and a gated projection to a row block of z, writing channel-major bf16 planes.
K3 computes the gated output projection for a column window of z, optionally in place. Both process
channels in chunks (following the chunk walk of `opt_core.kernels.trimul_esm_shapes.kernels`, see
NOTICE). Offsets are int64 because they can exceed 2**31.

Rounding points = fpf_trimul_v4's (cuEq order: gate on the fp32 accumulators, then round).
"""

import torch
import triton
import triton.language as tl

from . import MAX_CHUNKS, WIDTHS, RowsUnsupported, chunking  # noqa: F401

LAYOUT_A, LAYOUT_B = "a", "b"  # K1 output layouts: [D, rows, N] storage or transposed [D, N, rows] storage.


@triton.jit
def _ln_rows(z0, z1, z2, z3, w_ptr, b_ptr, ck, eps, C: tl.constexpr, CK: tl.constexpr, NCK: tl.constexpr):
    """[BM, CK] fp32 chunks (tokens x channels) -> LayerNorm over the channels -> bf16 chunks (the stock rounding point: LN output in the autocast dtype)."""
    s1 = tl.sum(z0, axis=1)
    if NCK > 1:
        s1 += tl.sum(z1, axis=1)
    if NCK > 2:
        s1 += tl.sum(z2, axis=1)
    if NCK > 3:
        s1 += tl.sum(z3, axis=1)
    mean = s1 / C
    zc_0 = z0 - mean[:, None]
    s2 = tl.sum(zc_0 * zc_0, axis=1)
    if NCK > 1:
        zc_1 = z1 - mean[:, None]
        s2 += tl.sum(zc_1 * zc_1, axis=1)
    if NCK > 2:
        zc_2 = z2 - mean[:, None]
        s2 += tl.sum(zc_2 * zc_2, axis=1)
    if NCK > 3:
        zc_3 = z3 - mean[:, None]
        s2 += tl.sum(zc_3 * zc_3, axis=1)
    var = s2 / C
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + ck)
    b = tl.load(b_ptr + ck)
    x0 = (zc_0 * rstd[:, None] * w[None, :] + b[None, :]).to(tl.bfloat16)
    x1 = x0
    x2 = x0
    x3 = x0
    if NCK > 1:
        w = tl.load(w_ptr + CK + ck)
        b = tl.load(b_ptr + CK + ck)
        x1 = (zc_1 * rstd[:, None] * w[None, :] + b[None, :]).to(tl.bfloat16)
    if NCK > 2:
        w = tl.load(w_ptr + 2 * CK + ck)
        b = tl.load(b_ptr + 2 * CK + ck)
        x2 = (zc_2 * rstd[:, None] * w[None, :] + b[None, :]).to(tl.bfloat16)
    if NCK > 3:
        w = tl.load(w_ptr + 3 * CK + ck)
        b = tl.load(b_ptr + 3 * CK + ck)
        x3 = (zc_3 * rstd[:, None] * w[None, :] + b[None, :]).to(tl.bfloat16)
    return x0, x1, x2, x3


@triton.jit
def _ln_cols(z0, z1, z2, z3, w_ptr, b_ptr, ck, eps, C: tl.constexpr, CK: tl.constexpr, NCK: tl.constexpr):
    """Apply LayerNorm over channels to [CK, BM] fp32 chunks and return bf16 chunks."""
    s1 = tl.sum(z0, axis=0)
    if NCK > 1:
        s1 += tl.sum(z1, axis=0)
    if NCK > 2:
        s1 += tl.sum(z2, axis=0)
    if NCK > 3:
        s1 += tl.sum(z3, axis=0)
    mean = s1 / C
    zc_0 = z0 - mean[None, :]
    s2 = tl.sum(zc_0 * zc_0, axis=0)
    if NCK > 1:
        zc_1 = z1 - mean[None, :]
        s2 += tl.sum(zc_1 * zc_1, axis=0)
    if NCK > 2:
        zc_2 = z2 - mean[None, :]
        s2 += tl.sum(zc_2 * zc_2, axis=0)
    if NCK > 3:
        zc_3 = z3 - mean[None, :]
        s2 += tl.sum(zc_3 * zc_3, axis=0)
    var = s2 / C
    rstd = tl.rsqrt(var + eps)
    w = tl.load(w_ptr + ck)
    b = tl.load(b_ptr + ck)
    x0 = (zc_0 * rstd[None, :] * w[:, None] + b[:, None]).to(tl.bfloat16)
    x1 = x0
    x2 = x0
    x3 = x0
    if NCK > 1:
        w = tl.load(w_ptr + CK + ck)
        b = tl.load(b_ptr + CK + ck)
        x1 = (zc_1 * rstd[None, :] * w[:, None] + b[:, None]).to(tl.bfloat16)
    if NCK > 2:
        w = tl.load(w_ptr + 2 * CK + ck)
        b = tl.load(b_ptr + 2 * CK + ck)
        x2 = (zc_2 * rstd[None, :] * w[:, None] + b[:, None]).to(tl.bfloat16)
    if NCK > 3:
        w = tl.load(w_ptr + 3 * CK + ck)
        b = tl.load(b_ptr + 3 * CK + ck)
        x3 = (zc_3 * rstd[None, :] * w[:, None] + b[:, None]).to(tl.bfloat16)
    return x0, x1, x2, x3


@triton.jit
def _k1r(
    z_ptr, lnw_ptr, lnb_ptr, wgT_ptr, wpT_ptr, bg_ptr, bp_ptr, mask_ptr, out_ptr,
    L, z_ts, z_is, m_ts, m_is, o_is, plane_stride, eps,
    C: tl.constexpr,
    CK: tl.constexpr,
    NCK: tl.constexpr,
    D: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_t = tl.program_id(0)
    i = tl.program_id(1).to(tl.int64)
    ts = pid_t * BM + tl.arange(0, BM)
    ts64 = ts.to(tl.int64)
    lmask = ts < L
    ck = tl.arange(0, CK)
    ck64 = ck.to(tl.int64)
    zrow = z_ptr + (ts64 * z_ts + i * z_is)[:, None]
    z0 = tl.load(zrow + ck64[None, :], mask=lmask[:, None], other=0.0).to(tl.float32)
    z1 = z0
    z2 = z0
    z3 = z0
    if NCK > 1:
        z1 = tl.load(zrow + (CK + ck64)[None, :], mask=lmask[:, None], other=0.0).to(tl.float32)
    if NCK > 2:
        z2 = tl.load(zrow + (2 * CK + ck64)[None, :], mask=lmask[:, None], other=0.0).to(tl.float32)
    if NCK > 3:
        z3 = tl.load(zrow + (3 * CK + ck64)[None, :], mask=lmask[:, None], other=0.0).to(tl.float32)
    # bf16 [BM, CK] chunks: the stock rounding point
    x0, x1, x2, x3 = _ln_rows(z0, z1, z2, z3, lnw_ptr, lnb_ptr, ck, eps, C, CK, NCK)
    if HAS_MASK:
        mv = tl.load(mask_ptr + ts64 * m_ts + i * m_is, mask=lmask, other=0.0).to(tl.float32)
    obase = i * o_is + ts64
    ncols = tl.arange(0, BN)
    for nb in range(0, D // BN):
        n0 = nb * BN
        woff = (ck64 * D)[:, None] + (n0 + ncols).to(tl.int64)[None, :]
        wg = tl.load(wgT_ptr + woff)
        acc_g = tl.dot(x0, wg)  # [BM, BN] fp32
        wp = tl.load(wpT_ptr + woff)
        acc_p = tl.dot(x0, wp)
        if NCK > 1:
            wg = tl.load(wgT_ptr + woff + CK * D)
            acc_g = tl.dot(x1, wg, acc_g)
            wp = tl.load(wpT_ptr + woff + CK * D)
            acc_p = tl.dot(x1, wp, acc_p)
        if NCK > 2:
            wg = tl.load(wgT_ptr + woff + 2 * CK * D)
            acc_g = tl.dot(x2, wg, acc_g)
            wp = tl.load(wpT_ptr + woff + 2 * CK * D)
            acc_p = tl.dot(x2, wp, acc_p)
        if NCK > 3:
            wg = tl.load(wgT_ptr + woff + 3 * CK * D)
            acc_g = tl.dot(x3, wg, acc_g)
            wp = tl.load(wpT_ptr + woff + 3 * CK * D)
            acc_p = tl.dot(x3, wp, acc_p)
        if HAS_BIAS:
            acc_g = acc_g + tl.load(bg_ptr + n0 + ncols)[None, :]
            acc_p = acc_p + tl.load(bp_ptr + n0 + ncols)[None, :]
        val = tl.sigmoid(acc_g) * acc_p  # gate on the fp32 accumulators, THEN round (cuEq order)
        if HAS_MASK:
            val = val * mv[:, None]
        val = tl.where(lmask[:, None], val, 0.0)
        planes = (n0 + ncols).to(tl.int64) * plane_stride
        tl.store(out_ptr + obase[:, None] + planes[None, :], val.to(tl.bfloat16), mask=lmask[:, None])


# In-place use (out == z) is safe because each program reads its whole z tile before storing, and
# programs do not overlap.
@triton.jit
def _k3r(
    x_ptr, z_ptr, lnow_ptr, lnob_ptr, lniw_ptr, lnib_ptr, wz_ptr, wg_ptr, bo_ptr, bg_ptr, out_ptr,
    W, x_cs, x_rs, z_rs, o_rs, eps,
    C: tl.constexpr,
    CK: tl.constexpr,
    NCK: tl.constexpr,
    CH: tl.constexpr,
    CHK: tl.constexpr,
    NCH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    RESIDUAL: tl.constexpr,
    STOCK_ROUND: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    pid_j = tl.program_id(0)
    i = tl.program_id(1).to(tl.int64)
    cols = pid_j * BM + tl.arange(0, BM)
    cmask = cols < W
    cols64 = cols.to(tl.int64)
    ch = tl.arange(0, CHK)
    ch64 = ch.to(tl.int64)
    cz = tl.arange(0, CK)
    cz64 = cz.to(tl.int64)
    xcol = (i * x_rs + cols64)[None, :]
    xt0 = tl.load(x_ptr + (ch64 * x_cs)[:, None] + xcol, mask=cmask[None, :], other=0.0).to(tl.float32)
    xt1 = xt0
    xt2 = xt0
    xt3 = xt0
    if NCH > 1:
        xt1 = tl.load(x_ptr + ((CHK + ch64) * x_cs)[:, None] + xcol, mask=cmask[None, :], other=0.0).to(tl.float32)
    if NCH > 2:
        xt2 = tl.load(x_ptr + ((2 * CHK + ch64) * x_cs)[:, None] + xcol, mask=cmask[None, :], other=0.0).to(tl.float32)
    if NCH > 3:
        xt3 = tl.load(x_ptr + ((3 * CHK + ch64) * x_cs)[:, None] + xcol, mask=cmask[None, :], other=0.0).to(tl.float32)
    # [CHK, BM] bf16: LN_out (stock rounding point)
    xln0, xln1, xln2, xln3 = _ln_cols(xt0, xt1, xt2, xt3, lnow_ptr, lnob_ptr, ch, eps, CH, CHK, NCH)
    ztok = i * z_rs + cols64 * C
    zt0 = tl.load(z_ptr + cz64[:, None] + ztok[None, :], mask=cmask[None, :], other=0.0).to(tl.float32)
    zt1 = zt0
    zt2 = zt0
    zt3 = zt0
    if NCK > 1:
        zt1 = tl.load(z_ptr + (CK + cz64)[:, None] + ztok[None, :], mask=cmask[None, :], other=0.0).to(tl.float32)
    if NCK > 2:
        zt2 = tl.load(z_ptr + (2 * CK + cz64)[:, None] + ztok[None, :], mask=cmask[None, :], other=0.0).to(tl.float32)
    if NCK > 3:
        zt3 = tl.load(z_ptr + (3 * CK + cz64)[:, None] + ztok[None, :], mask=cmask[None, :], other=0.0).to(tl.float32)
    zln0, zln1, zln2, zln3 = _ln_cols(zt0, zt1, zt2, zt3, lniw_ptr, lnib_ptr, cz, eps, C, CK, NCK)
    otok = i * o_rs + cols64 * C
    nr = tl.arange(0, BN)
    for nb in range(0, C // BN):
        n0 = nb * BN
        n64 = (n0 + nr).to(tl.int64)
        # [BN, CHK] slice of the output projection weight [C, CH]
        wz = tl.load(wz_ptr + n64[:, None] * CH + ch64[None, :])
        acc_p = tl.dot(wz, xln0)
        if NCH > 1:
            wz = tl.load(wz_ptr + n64[:, None] * CH + (CHK + ch64)[None, :])
            acc_p = tl.dot(wz, xln1, acc_p)
        if NCH > 2:
            wz = tl.load(wz_ptr + n64[:, None] * CH + (2 * CHK + ch64)[None, :])
            acc_p = tl.dot(wz, xln2, acc_p)
        if NCH > 3:
            wz = tl.load(wz_ptr + n64[:, None] * CH + (3 * CHK + ch64)[None, :])
            acc_p = tl.dot(wz, xln3, acc_p)
        wg = tl.load(wg_ptr + n64[:, None] * C + cz64[None, :])  # [BN, CK] slice of the output gate weight [C, C]
        acc_g = tl.dot(wg, zln0)
        if NCK > 1:
            wg = tl.load(wg_ptr + n64[:, None] * C + (CK + cz64)[None, :])
            acc_g = tl.dot(wg, zln1, acc_g)
        if NCK > 2:
            wg = tl.load(wg_ptr + n64[:, None] * C + (2 * CK + cz64)[None, :])
            acc_g = tl.dot(wg, zln2, acc_g)
        if NCK > 3:
            wg = tl.load(wg_ptr + n64[:, None] * C + (3 * CK + cz64)[None, :])
            acc_g = tl.dot(wg, zln3, acc_g)
        if HAS_BIAS:
            acc_p = acc_p + tl.load(bo_ptr + n0 + nr)[:, None]
            acc_g = acc_g + tl.load(bg_ptr + n0 + nr)[:, None]
        o = tl.sigmoid(acc_g) * acc_p
        if STOCK_ROUND:
            # stock: the kernel returns bf16; torch then adds the residual (fp32 opmath -> z's dtype)
            o = o.to(tl.bfloat16).to(tl.float32)
        if RESIDUAL:
            o = o + tl.load(z_ptr + n64[:, None] + ztok[None, :], mask=cmask[None, :], other=0.0).to(tl.float32)
        tl.store(out_ptr + n64[:, None] + otok[None, :], o.to(out_ptr.dtype.element_ty), mask=cmask[None, :])


IO_DTYPES = (torch.bfloat16, torch.float32)
MASK_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def k1_layout(dst, rows: int, N: int, D: int):
    """Return the K1 destination layout of dst, or raise RowsUnsupported.

    Layout 'b' is a transposed view of a [D, N, rows] buffer.
    """
    if tuple(dst.shape) != (D, rows, N) or dst.dtype != torch.bfloat16:
        raise RowsUnsupported(
            "k1_dst:shape=%s,dtype=%s(want [%d, %d, %d] bf16)" % (tuple(dst.shape), dst.dtype, D, rows, N)
        )
    sp, sr, sn = (int(s) for s in dst.stride())
    if sn == 1 and sr >= N and sp >= rows * sr:
        return LAYOUT_A
    if sr == 1 and sn >= rows and sp >= N * sn:
        return LAYOUT_B
    raise RowsUnsupported("k1_dst:strides=%s" % (tuple(dst.stride()),))


def launch_k1(z_block, mask_block, dst, *, ln_w, ln_b, wgT, wpT, bg, bp, has_bias: bool, cell, eps: float):
    """Run K1 for one projection into dst and return its layout.

    wgT and wpT must be contiguous bf16 [C, D] tensors.
    """
    rows, N, C = (int(s) for s in z_block.shape)
    D = int(wgT.shape[1])
    if z_block.dtype not in IO_DTYPES or z_block.stride(2) != 1:
        raise RowsUnsupported("k1_z:dtype=%s,strides=%s" % (z_block.dtype, tuple(z_block.stride())))
    layout = k1_layout(dst, rows, N, D)
    CK, NCK = chunking(C)
    BM, BN = int(cell["BM"]), min(int(cell["BN"]), D)
    if D % BN:
        raise RowsUnsupported("k1_cell:BN=%d does not divide D=%d" % (BN, D))
    hm = mask_block is not None
    if hm:
        if tuple(mask_block.shape) != (rows, N) or mask_block.dtype not in MASK_DTYPES:
            raise RowsUnsupported("k1_mask:shape=%s,dtype=%s" % (tuple(mask_block.shape), mask_block.dtype))
        m, m_rs, m_ns = mask_block, int(mask_block.stride(0)), int(mask_block.stride(1))
    else:
        m, m_rs, m_ns = z_block, 0, 0
    z_rs, z_ns = int(z_block.stride(0)), int(z_block.stride(1))
    sp, sr, sn = (int(s) for s in dst.stride())
    if layout == LAYOUT_A:
        L, G1, z_ts, z_is, m_ts, m_is, o_is = N, rows, z_ns, z_rs, m_ns, m_rs, sr
    else:
        L, G1, z_ts, z_is, m_ts, m_is, o_is = rows, N, z_rs, z_ns, m_rs, m_ns, sn
    if rows == 0 or N == 0:
        return layout
    grid = (triton.cdiv(L, BM), G1, 1)
    _k1r[grid](
        z_block, ln_w, ln_b, wgT, wpT, bg if has_bias else ln_w, bp if has_bias else ln_w, m, dst,
        L, z_ts, z_is, m_ts, m_is, o_is, sp, float(eps),
        C=C,
        CK=CK,
        NCK=NCK,
        D=D,
        BM=BM,
        BN=BN,
        HAS_MASK=hm,
        HAS_BIAS=bool(has_bias),
        num_warps=int(cell["num_warps"]),
        num_stages=int(cell["num_stages"]),
    )
    return layout


def launch_k3(
    T,
    z_win,
    out_win,
    *,
    ln_out_w,
    ln_out_b,
    ln_in_w,
    ln_in_b,
    wz,
    wg_out,
    bo,
    bg,
    has_bias: bool,
    cell,
    residual: bool,
    stock_round: bool,
    eps: float,
):
    """Run K3 on a column window of z, in place if out_win is z_win."""
    rows, w, C = (int(s) for s in z_win.shape)
    CH = int(T.shape[0])
    if tuple(T.shape) != (CH, rows, w) or T.dtype != torch.bfloat16 or (w > 1 and T.stride(2) != 1):
        raise RowsUnsupported(
            "k3_T:shape=%s,dtype=%s,strides=%s(expected [%d, %d, %d] bf16, unit column stride)"
            % (tuple(T.shape), T.dtype, tuple(T.stride()), CH, rows, w)
        )
    for name, t in (("z", z_win), ("out", out_win)):
        if (
            tuple(t.shape) != (rows, w, C)
            or t.dtype not in IO_DTYPES
            or t.stride(2) != 1
            or (w > 1 and t.stride(1) != C)
        ):
            raise RowsUnsupported(
                "k3_%s:shape=%s,dtype=%s,strides=%s" % (name, tuple(t.shape), t.dtype, tuple(t.stride()))
            )
    if out_win.dtype != z_win.dtype:
        raise RowsUnsupported("k3_out:dtype=%s!=z %s" % (out_win.dtype, z_win.dtype))
    CK, NCK = chunking(C)
    CHK, NCH = chunking(CH)
    BM, BN = int(cell["BM"]), min(int(cell["BN"]), C)
    if C % BN:
        raise RowsUnsupported("k3_cell:BN=%d does not divide C=%d" % (BN, C))
    if rows == 0 or w == 0:
        return
    grid = (triton.cdiv(w, BM), rows, 1)
    _k3r[grid](
        T, z_win, ln_out_w, ln_out_b, ln_in_w, ln_in_b, wz, wg_out, bo if has_bias else ln_in_w,
        bg if has_bias else ln_in_w, out_win, w, int(T.stride(0)), int(T.stride(1)), int(z_win.stride(0)),
        int(out_win.stride(0)), float(eps),
        C=C,
        CK=CK,
        NCK=NCK,
        CH=CH,
        CHK=CHK,
        NCH=NCH,
        BM=BM,
        BN=BN,
        RESIDUAL=bool(residual),
        STOCK_ROUND=bool(stock_round),
        HAS_BIAS=bool(has_bias),
        num_warps=int(cell["num_warps"]),
        num_stages=int(cell["num_stages"]),
    )


def ref_k1(z_block, mask_block, *, ln_w, ln_b, w_g, w_p, b_g=None, b_p=None, eps=1e-5):
    """Return the K1 reference as [rows, N, D] fp32."""
    C = int(z_block.shape[-1])
    x = (
        torch.nn.functional.layer_norm(z_block.float(), (C,), ln_w.float(), ln_b.float(), eps)
        .to(torch.bfloat16)
        .float()
    )
    g = x @ w_g.to(torch.bfloat16).float().t()
    p = x @ w_p.to(torch.bfloat16).float().t()
    if b_g is not None:
        g = g + b_g.float()
    if b_p is not None:
        p = p + b_p.float()
    v = torch.sigmoid(g) * p
    if mask_block is not None:
        v = v * mask_block.float().unsqueeze(-1)
    return v


def ref_k3(
    T,
    z_win,
    *,
    ln_out_w,
    ln_out_b,
    ln_in_w,
    ln_in_b,
    w_o,
    w_og,
    b_o=None,
    b_og=None,
    residual=True,
    stock_round=True,
    eps=1e-5,
):
    """Return the K3 reference as [rows, w, C] in z's dtype."""
    CH, C = int(T.shape[0]), int(z_win.shape[-1])
    x = (
        torch.nn.functional.layer_norm(T.permute(1, 2, 0).float(), (CH,), ln_out_w.float(), ln_out_b.float(), eps)
        .to(torch.bfloat16)
        .float()
    )
    zl = (
        torch.nn.functional.layer_norm(z_win.float(), (C,), ln_in_w.float(), ln_in_b.float(), eps)
        .to(torch.bfloat16)
        .float()
    )
    p = x @ w_o.to(torch.bfloat16).float().t()
    g = zl @ w_og.to(torch.bfloat16).float().t()
    if b_o is not None:
        p = p + b_o.float()
    if b_og is not None:
        g = g + b_og.float()
    o = torch.sigmoid(g) * p
    if stock_round:
        o = o.to(torch.bfloat16).float()
    if residual:
        o = o + z_win.float()
    return o.to(z_win.dtype)

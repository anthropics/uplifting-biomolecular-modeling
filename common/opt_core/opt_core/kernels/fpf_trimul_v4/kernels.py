"""Triton kernels for the triangle multiplicative update.

Tiles are fixed per GPU, with no atomics or split-K, so outputs are deterministic and
batch-invariant. K1 writes gated projections as planes, one batched cuBLAS matmul contracts them,
and K3 applies the output gate and residual.

Precision: LayerNorm statistics fp32 (two-pass, tile resident in registers); every MMA bf16 x bf16
-> fp32 accumulate; rounding points = stock cuEq TriMul under bf16 autocast (LN_in out -> bf16 |
gated projection -> bf16 AFTER gating (+bias) on the fp32 accumulators | contraction: bf16 operands,
fp32 accumulate, bf16 out (cuBLAS) | LN_out out -> bf16 | gated output -> bf16 | residual add in
fp32 -> input dtype).

Supports pair width C and hidden width D of 128 or 256, optional biases (HAS_BIAS), and fp32 input z
in the pointer-based K1 (IN_F32).
"""

import torch
from . import table as _table
from . import kdesc as _kdesc
import triton
import triton.language as tl


@triton.jit
def _k1c(
    z_ptr, lnw_ptr, lnb_ptr, wgT_ptr, wpT_ptr, bg_ptr, bp_ptr, mask_ptr, ab_ptr,
    N, Np, plane_stride, eps, NN, mask_bstride, bplane_hi,
    C: tl.constexpr,
    D2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IN_F32: tl.constexpr,
):
    pid_j = tl.program_id(0)
    i = tl.program_id(1).to(tl.int64)
    bidx = tl.program_id(2).to(tl.int64)
    z_ptr += bidx * NN * C
    mask_ptr += bidx * mask_bstride
    pbase = bidx * (D2 // 2)  # Index of this batch element's first plane in `ab`.
    rows = pid_j * BM + tl.arange(0, BM)
    rows64 = rows.to(tl.int64)
    lmask = (rows < N) & (i < N)
    cols = tl.arange(0, C)
    cols64 = cols.to(tl.int64)
    zt = tl.load(z_ptr + ((i * N + rows64) * C)[:, None] + cols64[None, :], mask=lmask[:, None], other=0.0)
    zf = zt.to(tl.float32)
    mean = tl.sum(zf, axis=1) / C
    zc = zf - mean[:, None]
    var = tl.sum(zc * zc, axis=1) / C
    rstd = tl.rsqrt(var + eps)
    lnw = tl.load(lnw_ptr + cols)
    lnb = tl.load(lnb_ptr + cols)
    # stock rounding point: LN output in the autocast dtype
    x = (zc * rstd[:, None] * lnw[None, :] + lnb[None, :]).to(tl.bfloat16)
    if HAS_MASK:
        mv = tl.load(mask_ptr + i * N + rows64, mask=lmask, other=0.0).to(tl.float32)
    obase = i * Np + rows64
    smask = rows < Np
    ncols = tl.arange(0, BN)
    for nb in range(0, D2 // BN):
        n0 = nb * BN
        woff = cols64[:, None] * D2 + (n0 + ncols)[None, :]
        wg = tl.load(wgT_ptr + woff)
        acc_g = tl.dot(x, wg)
        wp = tl.load(wpT_ptr + woff)
        acc_p = tl.dot(x, wp)
        if HAS_BIAS:
            acc_g = acc_g + tl.load(bg_ptr + n0 + ncols)[None, :]
            acc_p = acc_p + tl.load(bp_ptr + n0 + ncols)[None, :]
        val = tl.sigmoid(acc_g) * acc_p  # gate on fp32 accumulators, THEN round (cuEq order)
        if HAS_MASK:
            val = val * mv[:, None]
        val = tl.where(lmask[:, None], val, 0.0)  # Exact zeros in the padding.
        nch = n0 + ncols
        planes = nch.to(tl.int64) + pbase + (nch >= (D2 // 2)).to(tl.int64) * bplane_hi
        optr = ab_ptr + obase[:, None] + (planes * plane_stride)[None, :]
        tl.store(optr, val.to(tl.bfloat16), mask=smask[:, None])


@triton.jit
def _k3c(
    x_ptr, z_ptr, lnow_ptr, lnob_ptr, lniw_ptr, lnib_ptr, wz_ptr, wg_ptr, bo_ptr, bg_ptr, out_ptr,
    N, Npx, x_plane_stride, eps, NN,
    C: tl.constexpr,
    CH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    RESIDUAL: tl.constexpr,
    STOCK_ROUND: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    IN_F32: tl.constexpr,
):
    pid_j = tl.program_id(0)
    i = tl.program_id(1).to(tl.int64)
    bidx = tl.program_id(2).to(tl.int64)
    x_ptr += bidx * CH * x_plane_stride
    z_ptr += bidx * NN * C
    out_ptr += bidx * NN * C
    rows = pid_j * BM + tl.arange(0, BM)
    rmask = rows < N
    rows64 = rows.to(tl.int64)
    ch = tl.arange(0, CH)
    cz = tl.arange(0, C)
    xt = tl.load(
        x_ptr + (ch.to(tl.int64) * x_plane_stride)[:, None] + (i * Npx + rows64)[None, :],
        mask=rmask[None, :],
        other=0.0,
    )
    xf = xt.to(tl.float32)
    mean = tl.sum(xf, axis=0) / CH
    xc = xf - mean[None, :]
    var = tl.sum(xc * xc, axis=0) / CH
    rstd = tl.rsqrt(var + eps)
    low = tl.load(lnow_ptr + ch)
    lob = tl.load(lnob_ptr + ch)
    xln = (xc * rstd[None, :] * low[:, None] + lob[:, None]).to(tl.bfloat16)  # [CH, BM]  LN_out (stock rounding point)
    ztok = (i * N + rows64) * C
    zt = tl.load(z_ptr + cz.to(tl.int64)[:, None] + ztok[None, :], mask=rmask[None, :], other=0.0)
    zf = zt.to(tl.float32)
    mean2 = tl.sum(zf, axis=0) / C
    zc2 = zf - mean2[None, :]
    var2 = tl.sum(zc2 * zc2, axis=0) / C
    rstd2 = tl.rsqrt(var2 + eps)
    liw = tl.load(lniw_ptr + cz)
    lib = tl.load(lnib_ptr + cz)
    zln = (zc2 * rstd2[None, :] * liw[:, None] + lib[:, None]).to(tl.bfloat16)
    nr = tl.arange(0, BN)
    for nb in range(0, C // BN):
        n0 = nb * BN
        n64 = (n0 + nr).to(tl.int64)
        wz = tl.load(wz_ptr + n64[:, None] * CH + ch[None, :])
        acc_p = tl.dot(wz, xln)
        wg = tl.load(wg_ptr + n64[:, None] * C + cz[None, :])
        acc_g = tl.dot(wg, zln)
        if HAS_BIAS:
            acc_p = acc_p + tl.load(bo_ptr + n0 + nr)[:, None]
            acc_g = acc_g + tl.load(bg_ptr + n0 + nr)[:, None]
        o = tl.sigmoid(acc_g) * acc_p
        if STOCK_ROUND:
            # stock: cuEq kernel returns bf16; torch then adds the residual (fp32 opmath -> bf16)
            o = o.to(tl.bfloat16).to(tl.float32)
        optrs = n64[:, None] + ztok[None, :]
        if RESIDUAL:
            o = o + tl.load(z_ptr + optrs, mask=rmask[None, :], other=0.0).to(tl.float32)
        if IN_F32:
            tl.store(out_ptr + optrs, o, mask=rmask[None, :])
        else:
            tl.store(out_ptr + optrs, o.to(out_ptr.dtype.element_ty), mask=rmask[None, :])


HAS_DESC = hasattr(tl, "make_tensor_descriptor") and _kdesc.HAS_TD  # Whether this Triton supports tensor descriptors.
DESC_IMPLS = _table.DESC_IMPLS


def ensure_allocator():
    """Set the scratch allocator that tensor-descriptor kernels need.

    Triton keeps one allocator per thread, so call this before every launch.
    """
    if hasattr(triton, "set_allocator"):
        triton.set_allocator(lambda size, align, stream: torch.empty(int(size), dtype=torch.int8, device="cuda"))


@triton.jit
def _k1t(
    z_ptr, lnw_ptr, lnb_ptr, wgT_ptr, wpT_ptr, bg_ptr, bp_ptr, mask_ptr, ab_ptr,
    N, Np, NN, plane_stride, eps, BNN, mask_bstride, bplane_hi,
    C: tl.constexpr,
    D2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    """K1 with TMA descriptor loads and a pipelined weight loop, same arithmetic as `_k1c`.

    Tail rows read neighboring tokens and are zeroed before the store.
    """
    pid_j = tl.program_id(0)
    i = tl.program_id(1)
    b = tl.program_id(2)
    j0 = pid_j * BM
    i64 = i.to(tl.int64)
    b64 = b.to(tl.int64)
    mask_ptr += b64 * mask_bstride
    pbase = b64 * (D2 // 2)
    rows = j0 + tl.arange(0, BM)
    rows64 = rows.to(tl.int64)
    lmask = (rows < N) & (i < N)
    cols = tl.arange(0, C)
    z_desc = tl.make_tensor_descriptor(z_ptr, shape=[BNN, C], strides=[C, 1], block_shape=[BM, C])
    wg_desc = tl.make_tensor_descriptor(wgT_ptr, shape=[C, D2], strides=[D2, 1], block_shape=[C, BN])
    wp_desc = tl.make_tensor_descriptor(wpT_ptr, shape=[C, D2], strides=[D2, 1], block_shape=[C, BN])
    r0 = b * NN + tl.minimum(i, N - 1) * N + j0
    zt = z_desc.load([r0, 0])
    zf = zt.to(tl.float32)
    mean = tl.sum(zf, axis=1) / C
    zc = zf - mean[:, None]
    var = tl.sum(zc * zc, axis=1) / C
    rstd = tl.rsqrt(var + eps)
    lnw = tl.load(lnw_ptr + cols)
    lnb = tl.load(lnb_ptr + cols)
    x = (zc * rstd[:, None] * lnw[None, :] + lnb[None, :]).to(tl.bfloat16)
    if HAS_MASK:
        mv = tl.load(mask_ptr + i64 * N + rows64, mask=lmask, other=0.0).to(tl.float32)
    obase = i64 * Np + rows64
    smask = rows < Np
    ncols = tl.arange(0, BN)
    for nb in tl.range(0, D2 // BN, num_stages=STAGES):
        n0 = nb * BN
        wg = wg_desc.load([0, n0])
        wp = wp_desc.load([0, n0])
        acc_g = tl.dot(x, wg)
        acc_p = tl.dot(x, wp)
        if HAS_BIAS:
            acc_g = acc_g + tl.load(bg_ptr + n0 + ncols)[None, :]
            acc_p = acc_p + tl.load(bp_ptr + n0 + ncols)[None, :]
        val = tl.sigmoid(acc_g) * acc_p
        if HAS_MASK:
            val = val * mv[:, None]
        val = tl.where(lmask[:, None], val, 0.0)
        nch = n0 + ncols
        planes = nch.to(tl.int64) + pbase + (nch >= (D2 // 2)).to(tl.int64) * bplane_hi
        optr = ab_ptr + obase[:, None] + (planes * plane_stride)[None, :]
        tl.store(optr, val.to(tl.bfloat16), mask=smask[:, None])


def ceil_to(n, m):
    return ((n + m - 1) // m) * m


PAD = 16
SUPPORTED_C = (128, 256)
SUPPORTED_D = (128, 256)


def pack_generic(
    *,
    ln_in_w,
    ln_in_b,
    w_ag,
    w_ap,
    w_bg,
    w_bp,
    ln_out_w,
    ln_out_b,
    w_o,
    w_og,
    b_ag=None,
    b_ap=None,
    b_bg=None,
    b_bp=None,
    b_o=None,
    b_og=None,
    cdt=torch.bfloat16,
):
    """Pack TriMul weights for the kernels.

    Shapes: ln_in_* [C], w_a* and w_b* [D, C], ln_out_* [D], w_o [C, D], w_og [C, C], biases [D] or
    [C] or None.

    GEMM weights are cast to bf16 exactly as autocast does (fp32 -> bf16 RN); LN affine parameters
    and biases stay fp32.
    """

    def f32(t):
        return t.detach().float().contiguous()

    def c(t):
        return t.detach().to(cdt)

    D, C = int(w_ap.shape[0]), int(w_ap.shape[1])
    assert tuple(w_ag.shape) == (D, C) and tuple(w_bg.shape) == (D, C) and tuple(w_bp.shape) == (D, C), (
        "projection/gate weights must all be [D, C]"
    )
    assert tuple(w_o.shape) == (C, D) and tuple(w_og.shape) == (C, C), "w_o must be [C, D], w_og [C, C]"
    assert ln_in_w.numel() == C and ln_in_b.numel() == C and ln_out_w.numel() == D and ln_out_b.numel() == D
    w = {"C": C, "D": D, "CH": D}
    w["ln_in_w"], w["ln_in_b"] = f32(ln_in_w), f32(ln_in_b)
    w["ln_out_w"], w["ln_out_b"] = f32(ln_out_w), f32(ln_out_b)
    g_in = torch.cat([w_ag.detach(), w_bg.detach()], 0)
    p_in = torch.cat([w_ap.detach(), w_bp.detach()], 0)
    w["wgT_in"] = c(g_in).t().contiguous()
    w["wpT_in"] = c(p_in).t().contiguous()
    w["wz"] = c(w_o).contiguous()
    w["wg_out"] = c(w_og).contiguous()
    biases = [b_ag, b_ap, b_bg, b_bp, b_o, b_og]
    w["has_bias"] = any(b is not None for b in biases)
    if w["has_bias"]:
        dev = w_ap.device
        zD = lambda b: f32(b) if b is not None else torch.zeros(D, dtype=torch.float32, device=dev)
        zC = lambda b: f32(b) if b is not None else torch.zeros(C, dtype=torch.float32, device=dev)
        w["bg_in"] = torch.cat([zD(b_ag), zD(b_bg)], 0).contiguous()
        w["bp_in"] = torch.cat([zD(b_ap), zD(b_bp)], 0).contiguous()
        w["b_o"], w["b_og"] = zC(b_o), zC(b_og)
    return w


def pack_weights(module, cdt=torch.bfloat16):
    """Pack the weights of an upstream TriangleMultiplicativeUpdate module."""

    def bias(lin):
        return getattr(lin, "bias", None)

    return pack_generic(
        ln_in_w=module.layer_norm_in.weight,
        ln_in_b=module.layer_norm_in.bias,
        w_ag=module.linear_a_g.weight,
        w_ap=module.linear_a_p.weight,
        w_bg=module.linear_b_g.weight,
        w_bp=module.linear_b_p.weight,
        b_ag=bias(module.linear_a_g),
        b_ap=bias(module.linear_a_p),
        b_bg=bias(module.linear_b_g),
        b_bp=bias(module.linear_b_p),
        ln_out_w=module.layer_norm_out.weight,
        ln_out_b=module.layer_norm_out.bias,
        w_o=module.linear_z.weight,
        w_og=module.linear_g.weight,
        b_o=bias(module.linear_z),
        b_og=bias(module.linear_g),
        cdt=cdt,
    )


MASK_SHARED, MASK_PER_B = 0, 1  # Mask layouts: one shared [N, N] mask, or a [B, N, N] mask.
INT32_MAX = _table.INT32_MAX  # TMA kernels index the [B*N*N, C] token rows with an int32 coordinate.
CUDA_GRID_Z_MAX = 65535
BATCH_LIMITS = ("tma_rows>int32", "grid_batch>65535")


class TrimulUnsupported(ValueError):
    """Raised before any launch when the inputs are unsupported. `.reason` is a short tag."""

    def __init__(self, reason, detail=""):
        super().__init__("fpf_trimul_v4.generic: unsupported (%s) %s" % (reason, detail))
        self.reason = reason

    @property
    def cannot_run(self):
        """Return True if the kernel failed to build or failed its accuracy check."""
        return str(self.reason).startswith("none") or self.reason == "probe-failed"


class BatchLimit(TrimulUnsupported):
    """Raised when z [B, N, N, C] exceeds a kernel launch limit."""

    def __init__(self, reason, detail=""):
        TrimulUnsupported.__init__(
            self, reason, "batch too large for a single launch" + ((": " + detail) if detail else "")
        )
        self.detail = detail


def batch_launch_limit(B, N, k1, in_f32, k3=None):
    """Return the name of the launch limit that z [B, N, N, C] exceeds, or None."""
    B, N = int(B), int(N)
    desc = k1.get("impl", "ptr") in DESC_IMPLS or (k3 or {}).get("impl", "ptr") in DESC_IMPLS
    if desc and not in_f32 and B * N * N > INT32_MAX:
        return "tma_rows>int32"
    if B > CUDA_GRID_Z_MAX:
        return "grid_batch>65535"
    return None


LAUNCHES = {"k1d": 0, "k1t": 0, "k1c": 0, "k3d": 0, "k3c": 0}


def launch_k1(z, w, mask, ab, N, Np, k1, eps=1e-5, mask_layout=MASK_PER_B, outgoing=True, k3=None):
    """Launch K1, writing gated projections into ab [2, B, D, Np, Np].

    z and `mask` must be contiguous, and `mask` must be float. Return True if the planes were
    written transposed.
    """
    B, C = z.shape[0], z.shape[-1]
    D = ab.shape[2]
    D2 = 2 * D
    grid = (triton.cdiv(Np, k1["BM"]), Np, B)
    hb = bool(w.get("has_bias"))
    bg = w["bg_in"] if hb else w["ln_in_w"]
    bp = w["bp_in"] if hb else w["ln_in_w"]
    in_f32 = z.dtype == torch.float32
    mask_bstride = 0 if (mask is None or mask_layout == MASK_SHARED) else N * N
    bplane_hi = (B - 1) * D
    impl = k1.get("impl", "ptr")
    # Reject rather than overflow the int32 descriptor coordinate.
    if impl in DESC_IMPLS and not in_f32 and B * N * N > INT32_MAX:
        raise BatchLimit("tma_rows>int32", "B*N*N = %d" % (B * N * N))
    if _kdesc.serves(z, Np, k1, k3 or {})[0]:
        LAUNCHES["k1d"] += 1
        return _kdesc.launch_k1d(z, w, mask, ab, N, Np, k1, eps, mask_bstride, bool(outgoing))
    if impl in DESC_IMPLS and not in_f32:
        ensure_allocator()
        LAUNCHES["k1t"] += 1
        _k1t[grid](
            z, w["ln_in_w"], w["ln_in_b"], w["wgT_in"], w["wpT_in"], bg, bp, mask if mask is not None else z, ab, N, Np,
            N * N, Np * Np, eps, B * N * N, mask_bstride, bplane_hi,
            C=C,
            D2=D2,
            BM=k1["BM"],
            BN=k1["BN"],
            STAGES=k1["num_stages"],
            HAS_MASK=mask is not None,
            HAS_BIAS=hb,
            num_warps=k1["num_warps"],
        )
        return False
    LAUNCHES["k1c"] += 1
    _k1c[grid](
        z, w["ln_in_w"], w["ln_in_b"], w["wgT_in"], w["wpT_in"], bg, bp, mask if mask is not None else z, ab, N, Np,
        Np * Np, eps, N * N, mask_bstride, bplane_hi,
        C=C,
        D2=D2,
        BM=k1["BM"],
        BN=k1["BN"],
        HAS_MASK=mask is not None,
        HAS_BIAS=hb,
        IN_F32=in_f32,
        num_warps=k1["num_warps"],
        num_stages=k1["num_stages"],
    )
    return False


def launch_bmm(ab, x, outgoing, planes_t=False):
    """Contract the a and b planes with one strided-batched GEMM into x [B, D, Np, Np]."""
    BD = x.shape[0] * x.shape[1]
    Np = x.shape[-1]
    a = ab[0].view(BD, Np, Np)
    b = ab[1].view(BD, Np, Np)
    xv = x.view(BD, Np, Np)
    if outgoing or planes_t:
        torch.bmm(a, b.transpose(1, 2), out=xv)  # x[p,i,j] = sum_k a[p,i,k] b[p,j,k]
    else:
        torch.bmm(a.transpose(1, 2), b, out=xv)  # x[p,i,j] = sum_k a[p,k,i] b[p,k,j]


def launch_k3(x, z, w, out, N, Np, k3, residual=True, stock_round=True, eps=1e-5, k1=None):
    """Launch K3, writing the gated output for x [B, D, Np, Np] into `out`.

    z and `out` must be contiguous [B, N, N, C] tensors, which is not checked here.
    """
    B, C = z.shape[0], z.shape[-1]
    CH = x.shape[1]
    if _kdesc.serves(z, Np, k1 or {}, k3)[1]:
        LAUNCHES["k3d"] += 1
        _kdesc.launch_k3d(x, z, w, out, N, Np, k3, residual, stock_round, eps)
        return
    LAUNCHES["k3c"] += 1
    grid = (triton.cdiv(N, k3["BM"]), N, B)
    hb = bool(w.get("has_bias"))
    bo = w["b_o"] if hb else w["ln_in_w"]
    bg = w["b_og"] if hb else w["ln_in_w"]
    _k3c[grid](
        x, z, w["ln_out_w"], w["ln_out_b"], w["ln_in_w"], w["ln_in_b"], w["wz"], w["wg_out"], bo, bg, out, N,
        Np, Np * Np, eps, N * N,
        C=C,
        CH=CH,
        BM=k3["BM"],
        BN=k3["BN"],
        RESIDUAL=residual,
        STOCK_ROUND=stock_round,
        HAS_BIAS=hb,
        IN_F32=(z.dtype == torch.float32),
        num_warps=k3["num_warps"],
        num_stages=k3["num_stages"],
    )


def resolve_cfg(cfg, C, D, has_bias):
    """Return the (k1, k3) launch configs for C, D and `has_bias`."""
    return _table.resolve_cfg(cfg, C, D, has_bias)


def trimul_v4_forward(z, outgoing, mask, w, cfg, eps=1e-5, residual=True, stock_round=True, out=None, pad=PAD):
    """Apply the triangle multiplicative update to z [N, N, C] or [B, N, N, C].

    `pad` must be a multiple of 8 for cuBLAS row alignment.
    """
    assert z.dim() in (3, 4) and z.shape[-3] == z.shape[-2] and z.is_contiguous(), (
        "z must be a contiguous [N, N, C] or [B, N, N, C] tensor"
    )
    assert z.dtype in (torch.bfloat16, torch.float16, torch.float32), "z must be bf16, fp16 or fp32"
    z4 = z if z.dim() == 4 else z.unsqueeze(0)
    B, N, _, C = z4.shape
    D = int(w.get("D", w["wz"].shape[1]))  # The `D`, `C` and `has_bias` keys of `w` are optional.
    assert C == int(w.get("C", w["wz"].shape[0])), "z channel width %d != packed weights C %d" % (C, w.get("C"))
    assert C in SUPPORTED_C and D in SUPPORTED_D, "unsupported (c_z, D) = (%d, %d)" % (C, D)
    assert pad % 8 == 0 and pad >= 8, "pad must be a positive multiple of 8"
    k1, k3 = resolve_cfg(cfg, C, D, bool(w.get("has_bias")))
    lim = batch_launch_limit(B, N, k1, z.dtype == torch.float32, k3)
    if lim is not None:
        raise BatchLimit(lim, "B = %d, N = %d, k1 = %s" % (B, N, k1.get("impl", "ptr")))
    dev = z.device
    Np = ceil_to(N, pad)
    ab = torch.empty((2, B, D, Np, Np), dtype=torch.bfloat16, device=dev)
    x = torch.empty((B, D, Np, Np), dtype=torch.bfloat16, device=dev)
    m, layout = None, MASK_PER_B
    if mask is not None:
        m = mask
        if m.dtype == torch.bool:
            m = m.to(torch.float32)
        assert tuple(m.shape[-2:]) == (N, N) and m.numel() in (N * N, B * N * N), (
            "mask must be [N, N], [1, N, N] or [B, N, N]"
        )
        if m.numel() == N * N:
            m = m.reshape(N, N).contiguous()
            layout = MASK_SHARED
        else:
            m = m.reshape(B, N, N).contiguous()
    planes_t = launch_k1(z4, w, m, ab, N, Np, k1, eps, layout, outgoing, k3)
    launch_bmm(ab, x, outgoing, planes_t)
    if out is None:
        out = torch.empty_like(z4)
    else:
        assert out.shape == z4.shape or (z.dim() == 3 and out.shape == z.shape), "out must have z's shape"
        out = out if out.dim() == 4 else out.unsqueeze(0)
    launch_k3(x, z4, w, out, N, Np, k3, residual, stock_round, eps, k1)
    return out if z.dim() == 4 else out[0]

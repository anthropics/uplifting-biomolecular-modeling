"""TriangleMultiplication kernels for ESMFold2 on sm_90.

K1 applies LayerNorm, the gated projections and the mask, writing zero-padded bf16 planes ab
[2 * D, Np, Np]. A cuBLAS batched matmul contracts them into x [D, Np, Np]. K3 applies the output
LayerNorm, projection, gate and residual.

The kernel structure follows FlashPairformer fpf_trimul_v4 (credited — K1/K3 below are derived from
its `_k1t` / `_k3c`).
"""

import os

import torch
import triton
import triton.language as tl

__all__ = ["trimul_v5_forward", "trimul_v4_forward", "describe", "LEVERS", "DEFAULT_LEVERS"]

DEFAULT_LEVERS = dict(incnt=True, formtab=True, sigmoid=True, stagger=False, k3cute=False, lnfold=True)
# `lnfold` takes effect only with `k3cute`.
LEVERS = dict(DEFAULT_LEVERS)

# Padded extents Np where cuBLAS runs TN `a^T b` faster than NT `a b^T` on sm_90.
FORM_TN_SM90 = frozenset({432, 624, 656, 880, 1472})

_STATE = dict(installed=False, alloc=False)
STATS = dict(calls=0, trans_calls=0, tn_calls=0)


@triton.jit
def _sigmoid_tanh(x):
    # sigmoid(x) = 0.5 * tanh(x / 2) + 0.5, using approximate tanh.
    t = tl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x * 0.5], dtype=tl.float32, is_pure=True, pack=1)
    return 0.5 * t + 0.5


@triton.jit
def _gate(x, FASTSIG: tl.constexpr):
    if FASTSIG:
        return _sigmoid_tanh(x)
    else:
        return tl.sigmoid(x)


# K1: each program handles BM pair entries. With TRANS, the output planes are transposed.
@triton.jit
def _k1x(
    z_ptr, lnw_ptr, lnb_ptr, wgT_ptr, wpT_ptr, mask_ptr, ab_ptr,
    N, Np, NN, NC, plane_stride, eps,
    C: tl.constexpr,
    D2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    STAGES: tl.constexpr,
    HAS_MASK: tl.constexpr,
    TRANS: tl.constexpr,
    FASTSIG: tl.constexpr,
    STAGGER: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    cols = tl.arange(0, C)
    r = tl.arange(0, BM)
    wg_desc = tl.make_tensor_descriptor(wgT_ptr, shape=[C, D2], strides=[D2, 1], block_shape=[C, BN])
    wp_desc = tl.make_tensor_descriptor(wpT_ptr, shape=[C, D2], strides=[D2, 1], block_shape=[C, BN])
    if TRANS:
        j = pid1
        i0 = pid0 * BM
        ri = i0 + r
        lmask = (ri < N) & (j < N)
        zT_desc = tl.make_tensor_descriptor(z_ptr, shape=[N, NC], strides=[NC, 1], block_shape=[BM, C])
        zt = zT_desc.load([i0, tl.minimum(j, N - 1) * C])
        j64 = j.to(tl.int64)
        if HAS_MASK:
            mv = tl.load(mask_ptr + ri.to(tl.int64) * N + j64, mask=lmask, other=0.0).to(tl.float32)
        obase = j64 * Np + ri.to(tl.int64)
        smask = ri < Np
    else:
        i0 = pid1
        j0 = pid0 * BM
        rj = j0 + r
        lmask = (rj < N) & (i0 < N)
        z_desc = tl.make_tensor_descriptor(z_ptr, shape=[NN, C], strides=[C, 1], block_shape=[BM, C])
        zt = z_desc.load([tl.minimum(i0, N - 1) * N + j0, 0])
        i64 = i0.to(tl.int64)
        if HAS_MASK:
            mv = tl.load(mask_ptr + i64 * N + rj.to(tl.int64), mask=lmask, other=0.0).to(tl.float32)
        obase = i64 * Np + rj.to(tl.int64)
        smask = rj < Np
    zf = zt.to(tl.float32)
    mean = tl.sum(zf, axis=1) / C
    zc = zf - mean[:, None]
    var = tl.sum(zc * zc, axis=1) / C
    rstd = tl.rsqrt(var + eps)
    lnw = tl.load(lnw_ptr + cols)
    lnb = tl.load(lnb_ptr + cols)
    x = (zc * rstd[:, None] * lnw[None, :] + lnb[None, :]).to(tl.bfloat16)
    ncols = tl.arange(0, BN)
    NB: tl.constexpr = D2 // BN
    for nb in tl.range(0, NB, num_stages=STAGES):
        if STAGGER:
            n0 = ((nb + pid0 + pid1) % NB) * BN
        else:
            n0 = nb * BN
        wg = wg_desc.load([0, n0])
        wp = wp_desc.load([0, n0])
        acc_g = tl.dot(x, wg)
        acc_p = tl.dot(x, wp)
        val = _gate(acc_g, FASTSIG) * acc_p
        if HAS_MASK:
            val = val * mv[:, None]
        val = tl.where(lmask[:, None], val, 0.0)
        nch = (n0 + ncols).to(tl.int64) * plane_stride
        tl.store(ab_ptr + obase[:, None] + nch[None, :], val.to(tl.bfloat16), mask=smask[:, None])


# K3: each program handles BM pair entries from one row.
@triton.jit
def _k3x(
    x_ptr, z_ptr, lnow_ptr, lnob_ptr, lniw_ptr, lnib_ptr, wz_ptr, wg_ptr, out_ptr,
    N, Npx, x_plane_stride, eps,
    C: tl.constexpr,
    CH: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    RESIDUAL: tl.constexpr,
    STOCK_ROUND: tl.constexpr,
    FASTSIG: tl.constexpr,
    STAGGER: tl.constexpr,
):
    pid_j = tl.program_id(0)
    i = tl.program_id(1).to(tl.int64)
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
    xln = (xc * rstd[None, :] * low[:, None] + lob[:, None]).to(tl.bfloat16)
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
    NB: tl.constexpr = C // BN
    for nb in range(0, NB):
        if STAGGER:
            n0 = ((nb + pid_j + i) % NB).to(tl.int32) * BN
        else:
            n0 = nb * BN
        n64 = (n0 + nr).to(tl.int64)
        wz = tl.load(wz_ptr + n64[:, None] * CH + ch[None, :])  # [BN, CH]
        acc_p = tl.dot(wz, xln)
        wg = tl.load(wg_ptr + n64[:, None] * C + cz[None, :])
        acc_g = tl.dot(wg, zln)
        if STOCK_ROUND:
            o = (acc_p.to(tl.bfloat16).to(tl.float32) * _gate(acc_g, FASTSIG)).to(tl.bfloat16).to(tl.float32)
        else:
            o = _gate(acc_g, FASTSIG) * acc_p
        optrs = n64[:, None] + ztok[None, :]
        if RESIDUAL:
            o = o + tl.load(z_ptr + optrs, mask=rmask[None, :], other=0.0).to(tl.float32)
        tl.store(out_ptr + optrs, o.to(tl.bfloat16), mask=rmask[None, :])


def _ceil_to(n, m):
    return ((n + m - 1) // m) * m


def _ensure_allocator():
    if not _STATE["alloc"]:
        triton.set_allocator(lambda size, align, stream: torch.empty(int(size), dtype=torch.int8, device="cuda"))
        _STATE["alloc"] = True


def _resolve_cfg(cfg):
    k1 = dict(cfg["k1"])
    k3 = dict(cfg["k3"])
    if k1.get("impl", "tma") != "tma":
        raise RuntimeError(
            f"ef2_trimul_v5: K1 cell impl {k1.get('impl')!r} has no v5 kernel (v5 serves the sm_90 'tma' cells)"
        )
    return k1, k3


def launch_k1(z3, w, mask2, ab, N, Np, k1, eps, trans, levers):
    _ensure_allocator()
    C = z3.shape[-1]
    D2 = ab.shape[0]
    BM, BN, ST, WARPS = k1["BM"], k1["BN"], k1["num_stages"], k1["num_warps"]
    # The grid covers the padding too, because K1 must zero the pad of the uninitialized planes.
    grid = (triton.cdiv(Np, BM), Np)
    _k1x[grid](
        z3, w["ln_in_w"], w["ln_in_b"], w["wgT_in"], w["wpT_in"], mask2 if mask2 is not None else z3, ab,
        N, Np, N * N, N * C, Np * Np, eps,
        C=C,
        D2=D2,
        BM=BM,
        BN=BN,
        STAGES=ST,
        HAS_MASK=mask2 is not None,
        TRANS=bool(trans),
        FASTSIG=bool(levers["sigmoid"]),
        STAGGER=bool(levers["stagger"]),
        num_warps=WARPS,
    )


def _form(Np, outgoing, lv, device):
    """Choose the bmm form, "NT" or "TN", for this call."""
    if outgoing:
        return "TN" if (lv.get("formtab") and Np in _form_table(device)) else "NT"
    if not lv.get("incnt"):
        return "TN"
    return "TN" if (lv.get("formtab") and Np in _form_table(device)) else "NT"


def _form_table(device):
    cc = torch.cuda.get_device_capability(device)
    return FORM_TN_SM90 if cc == (9, 0) else frozenset()


def launch_bmm(ab, x, form):
    D = x.shape[0]
    a, b = ab[:D], ab[D:]
    if form == "NT":
        torch.bmm(a, b.transpose(1, 2), out=x)
    else:
        torch.bmm(a.transpose(1, 2), b, out=x)


def launch_k3(x, z3, w, out, N, Np, k3, residual, stock_round, eps, levers):
    if levers.get("k3cute"):
        import ef2_trimul_v6

        return ef2_trimul_v6.launch_k3(
            x,
            z3,
            w,
            out,
            N,
            Np,
            eps,
            fastsig=bool(levers["sigmoid"]),
            lnfold=bool(levers.get("lnfold", True)),
            residual=residual,
            stock_round=stock_round,
        )
    C = z3.shape[-1]
    CH = x.shape[0]
    BM, BN, WARPS, ST = k3["BM"], k3["BN"], k3["num_warps"], k3["num_stages"]
    grid = (triton.cdiv(N, BM), N)
    _k3x[grid](
        x, z3, w["ln_out_w"], w["ln_out_b"], w["ln_in_w"], w["ln_in_b"], w["wz"], w["wg_out"], out,
        N, Np, Np * Np, eps,
        C=C,
        CH=CH,
        BM=BM,
        BN=BN,
        RESIDUAL=bool(residual),
        STOCK_ROUND=bool(stock_round),
        FASTSIG=bool(levers["sigmoid"]),
        STAGGER=bool(levers["stagger"]),
        num_warps=WARPS,
        num_stages=ST,
    )


def trimul_v5_forward(
    z, outgoing, mask, w, cfg, eps=1e-5, residual=True, stock_round=False, out=None, levers=None, pad=16
):
    """Compute TriMul(z), plus z if `residual`, for a bf16 pair tensor [N, N, C]."""
    lv = LEVERS if levers is None else levers
    if z.dim() != 3 or z.dtype != torch.bfloat16 or not z.is_cuda:
        raise RuntimeError(
            f"ef2_trimul_v5: expects a CUDA bf16 [N, N, C] pair, got {tuple(z.shape)} {z.dtype} {z.device}"
        )
    k1, k3 = _resolve_cfg(cfg)
    z3 = z.contiguous()
    N, N2, C = z3.shape
    assert N == N2, "pair must be square"
    D = int(w["wz"].shape[1])
    Np = _ceil_to(N, pad)
    m2 = None
    if mask is not None:
        m2 = mask
        if m2.dtype == torch.bool:
            m2 = m2.to(torch.float32)
        m2 = m2.reshape(N, N).contiguous()
    form = _form(Np, outgoing, lv, z3.device)
    trans = (form == "NT") != bool(outgoing)  # Transposed planes for (outgoing, TN) or (incoming, NT).
    ab = torch.empty((2 * D, Np, Np), dtype=torch.bfloat16, device=z3.device)
    x = torch.empty((D, Np, Np), dtype=torch.bfloat16, device=z3.device)
    launch_k1(z3, w, m2, ab, N, Np, k1, eps, trans, lv)
    launch_bmm(ab, x, form)
    if out is None:
        out = torch.empty_like(z3)
    launch_k3(x, z3, w, out, N, Np, k3, residual, stock_round, eps, lv)
    STATS["calls"] += 1
    STATS["trans_calls"] += int(trans)
    STATS["tn_calls"] += int(form == "TN")
    return out


# Alias for callers that use the v4 function name.
trimul_v4_forward = trimul_v5_forward


def parse_levers(spec):
    """Parse 'all', 'none' or a comma list of optimization names."""
    spec = (spec or "").strip()
    if spec in ("all", "default", "1"):
        return dict(DEFAULT_LEVERS)
    lv = {k: False for k in DEFAULT_LEVERS}
    if spec in ("none", "off", "0", ""):
        return lv
    for tok in spec.replace("+", ",").split(","):
        tok = tok.strip()
        if not tok:
            continue
        name, _, val = tok.partition("=")
        if name not in lv:
            raise ValueError(f"ef2_trimul_v5.parse_levers: unknown lever {name!r} (known: {sorted(lv)})")
        lv[name] = (val.strip() not in ("0", "false", "off")) if val else True
    return lv


def describe():
    dev = torch.cuda.current_device() if torch.cuda.is_available() else None
    tab = (
        ("sm90:%d TN extents" % len(FORM_TN_SM90))
        if (dev is not None and torch.cuda.get_device_capability(dev) == (9, 0))
        else "none for this device (NT)"
    )
    return dict(installed=_STATE["installed"], levers=dict(LEVERS), form_table=tab, stats=dict(STATS))

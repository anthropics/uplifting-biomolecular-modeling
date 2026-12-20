"""Triton kernel for the triangle-attention prologue: LayerNorm and input projections.

Outputs: q, k, v [I, H, J, D], g [I, J, H*D] pre-sigmoid, bias [H, I, J] fp32. The ending node swaps
the z strides instead of transposing z.

LayerNorm mode 'fused' computes two-pass fp32 statistics with a different reduction order from
fast_layernorm, so results can differ slightly.

Mode 'welford' emulates upstream's fast_layernorm for C == 256. See layer_norm.py.

Mode 'stock' takes a precomputed x_ln and runs only the projections. This mode is the EXACT
candidate: tl.dot over the full K=C in ONE MMA chain, fp32 acc, one rounding to bf16 (== cuBLAS bf16
GEMM bits on H100 for K<=256, measured).
"""

from __future__ import annotations
import os, json, hashlib
import torch
import triton
import triton.language as tl

from .layer_norm import layer_norm_256

# Tile configs keyed by (C, H*D, gpu_class). Each CTA handles BI x BJ pairs.
PINNED_CONFIG = {
    (256, 256, "H100"): dict(BI=8, BJ=16, num_warps=8, num_stages=2),
    (64, 64, "H100"): dict(BI=8, BJ=16, num_warps=4, num_stages=2),
    (128, 128, "H100"): dict(BI=8, BJ=16, num_warps=8, num_stages=2),
    (256, 256, "A100"): dict(BI=8, BJ=8, num_warps=4, num_stages=2),
}
# Keys whose pinned config has been checked against upstream's output.
VERIFIED = {(256, 256, "H100")}
if os.environ.get("FPF_TRIATTPRO_VERIFIED_EXTRA"):
    for item in os.environ["FPF_TRIATTPRO_VERIFIED_EXTRA"].split(";"):
        c_, hd_, g_ = item.split(",")
        VERIFIED.add((int(c_), int(hd_), g_))
SAFE_LEVER = "pair_fused:prologue"
from opt_core.kernels import safe_settings as _safe, cell_words as _cw  # noqa: E402

_NET = _safe.SafeNet("fpf_triatt_pro")


def _cc(device) -> str:
    return "%d.%d" % tuple(torch.cuda.get_device_capability(torch.device(device).index or 0))


def cell_word(C: int, HD: int, gpu: str) -> str:
    return "cell:c%d_hd%d_%s" % (C, HD, gpu)


def cell_verdict(C: int, HD: int, device=None, *, admit: str = "pinned", gpu: str = None, cc: str = None):
    """Look up the tile config for this shape and GPU, returning (kind, cfg, label)."""
    gpu = gpu if gpu is not None else gpu_class(device)
    cc = cc if cc is not None else _cc(device)
    key = (int(C), int(HD), gpu)
    pinned = PINNED_CONFIG.get(key) if (admit == "pinned" or key in VERIFIED) else None
    return _cw.decide(
        pinned=pinned,
        measured_off=key in PINNED_CONFIG,
        miss_word=cell_word(*key),
        safe_lever=SAFE_LEVER,
        cc=cc,
        dims={"c_z": int(C)},
        shape_word="c%d_hd%d_%s" % key,
    )


def eligible(C: int, HD: int, device, **kw) -> bool:
    """Return True if the Triton kernel should be used for this shape."""
    return cell_verdict(C, HD, device, admit="verified", **kw)[0] in ("pinned", "safe")


def stock_word(C: int, HD: int, device, **kw) -> str:
    kind, _cfg, word = cell_verdict(C, HD, device, admit="verified", **kw)
    return "" if kind in ("pinned", "safe") else word


def settings_word():
    return _NET.word()


def config_table_sha256() -> str:
    return hashlib.sha256(
        json.dumps({str(k): v for k, v in PINNED_CONFIG.items()}, sort_keys=True).encode()
    ).hexdigest()


_GPU_CLASS = {}


def gpu_class(device) -> str:
    idx = torch.device(device).index or 0
    if idx not in _GPU_CLASS:
        name = torch.cuda.get_device_name(idx)
        mj, mn = torch.cuda.get_device_capability(idx)
        if any(s in name for s in ("H100", "H200", "H800")):
            _GPU_CLASS[idx] = "H100"
        elif "A100" in name:
            _GPU_CLASS[idx] = "A100"
        else:
            _GPU_CLASS[idx] = f"sm{mj}{mn}"
    return _GPU_CLASS[idx]


def pick_config(C: int, HD: int, device, **kw) -> dict:
    env = os.environ.get("FPF_TRIATTPRO_CFG", "").strip()  # Offline tuning only.
    if env:
        BI, BJ, W, S = (int(v) for v in env.split(","))
        return dict(BI=BI, BJ=BJ, num_warps=W, num_stages=S)
    kind, cfg, word = cell_verdict(C, HD, device, **kw)
    if kind == "safe":
        _NET.engage(word, _safe.where_word(kw.get("cc") or _cc(device), _safe.triton_mm()))
    if cfg is None:
        raise KeyError(
            "fpf_triatt_pro: no launch config for (C, H*D, gpu_class) = "
            f"{(C, HD, kw.get('gpu') or gpu_class(device))} ({word}). The registry op uses the original "
            "module for these shapes."
        )
    return cfg


@triton.jit
def _triatt_prologue_kernel(
    Z,
    XLN,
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
    # Element strides of z, swapped for the ending node.
    s_zi,
    s_zj,
    eps,
    C: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    HB: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    BN: tl.constexpr,
    LN_MODE: tl.constexpr,  # 0: x_ln given, 1: two-pass fp32 LayerNorm, 2: fast_layernorm Welford emulation (C == 256).
    WRITE_X: tl.constexpr,
    DOT_F32: tl.constexpr,  # Upcast dot operands to fp32, for the CPU interpreter only.
):
    HD: tl.constexpr = H * D
    BM: tl.constexpr = BI * BJ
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

    if LN_MODE == 0:
        x = tl.load(XLN + xrow[:, None] + rc[None, :], mask=rmask[:, None], other=0.0)
    else:
        zoff = ii64 * s_zi + jj64 * s_zj
        zt = tl.load(Z + zoff[:, None] + rc[None, :], mask=rmask[:, None], other=0.0)
        xf = zt.to(tl.float32)
        wln = tl.load(LNW + rc).to(tl.float32)
        bln = tl.load(LNB + rc).to(tl.float32)
        if LN_MODE == 1:
            mean = tl.sum(xf, axis=1) / C
            xc = xf - mean[:, None]
            var = tl.sum(xc * xc, axis=1) / C
            inv = 1.0 / tl.sqrt_rn(var + eps)
            y = xc * inv[:, None] * wln[None, :] + bln[None, :]
        else:
            y = layer_norm_256(xf, wln, bln, eps)
        x = tl.where(rmask[:, None], y, 0.0).to(tl.bfloat16)
        if WRITE_X:
            tl.store(XOUT + xrow[:, None] + rc[None, :], x, mask=rmask[:, None])

    # Compute the projections q | k | v | g : WQKVG = cat([Wq, Wk, Wv, Wg]) [4*HD, C] bf16
    # row-major; BN-wide output-column chunks; full K=C per tl.dot (one MMA chain).
    rn = tl.arange(0, BN)
    dd64 = (rn % D).to(tl.int64)
    for n0 in tl.static_range(0, 4 * HD, BN):
        wT = tl.load(WQKVG + (n0 + rn)[None, :].to(tl.int64) * C + rc[:, None])
        if DOT_F32:
            acc = tl.dot(x.to(tl.float32), wT.to(tl.float32))
        else:
            acc = tl.dot(x, wT)  # bf16 x bf16, fp32 acc over the FULL K=C in one chain
        o16 = acc.to(tl.bfloat16)
        if n0 // HD == 3:
            goff = (ii64 * NJ + jj64) * HD + (n0 % HD)
            tl.store(G + goff[:, None] + rn[None, :], o16, mask=rmask[:, None])
        else:
            hh64 = ((n0 % HD + rn) // D).to(tl.int64)
            off = ((ii64[:, None] * H + hh64[None, :]) * NJ + jj64[:, None]) * D + dd64[None, :]
            if n0 // HD == 0:
                tl.store(Q + off, o16, mask=rmask[:, None])
            elif n0 // HD == 1:
                tl.store(K + off, o16, mask=rmask[:, None])
            else:
                tl.store(V + off, o16, mask=rmask[:, None])
    rb = tl.arange(0, HB)
    wbT = tl.load(WB + rb[None, :].to(tl.int64) * C + rc[:, None])
    if DOT_F32:
        accb = tl.dot(x.to(tl.float32), wbT.to(tl.float32))
    else:
        accb = tl.dot(x, wbT)
    b32 = accb.to(tl.bfloat16).to(tl.float32)  # Repeat upstream's rounding of the GEMM output to bf16.
    boff = (rb[None, :].to(tl.int64) * NI + ii64[:, None]) * NJ + jj64[:, None]
    tl.store(BIAS + boff, b32, mask=rmask[:, None] & (rb[None, :] < H))


@triton.jit
def _triatt_prologue_kernel_padded(
    Z, XLN, LNW, LNB, WQKVG, WB,
    Q, K, V, G, BIAS, XOUT,
    NI, NJ,
    NJP, NIP,
    s_zi, s_zj,
    eps,
    C: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    HB: tl.constexpr,
    BI: tl.constexpr,
    BJ: tl.constexpr,
    BN: tl.constexpr,
    LN_MODE: tl.constexpr,  # 0 = x_ln given (XLN [NI*NJ, C] contiguous, x-frame) ; 1 = two-pass fp32 LN ; 2 = fast_layernorm Welford emulation (C==256)
    WRITE_X: tl.constexpr,
    DOT_F32: tl.constexpr,
):
    HD: tl.constexpr = H * D
    BM: tl.constexpr = BI * BJ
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

    if LN_MODE == 0:
        x = tl.load(XLN + xrow[:, None] + rc[None, :], mask=rmask[:, None], other=0.0)
    else:
        zoff = ii64 * s_zi + jj64 * s_zj
        zt = tl.load(Z + zoff[:, None] + rc[None, :], mask=rmask[:, None], other=0.0)
        xf = zt.to(tl.float32)
        wln = tl.load(LNW + rc).to(tl.float32)
        bln = tl.load(LNB + rc).to(tl.float32)
        if LN_MODE == 1:
            mean = tl.sum(xf, axis=1) / C
            xc = xf - mean[:, None]
            var = tl.sum(xc * xc, axis=1) / C
            inv = 1.0 / tl.sqrt_rn(var + eps)
            y = xc * inv[:, None] * wln[None, :] + bln[None, :]
        else:
            y = layer_norm_256(xf, wln, bln, eps)
        x = tl.where(rmask[:, None], y, 0.0).to(tl.bfloat16)
        if WRITE_X:
            tl.store(XOUT + xrow[:, None] + rc[None, :], x, mask=rmask[:, None])

    # Compute the projections q | k | v | g : WQKVG = cat([Wq, Wk, Wv, Wg]) [4*HD, C] bf16
    # row-major; BN-wide output-column chunks; full K=C per tl.dot (one MMA chain).
    rn = tl.arange(0, BN)
    dd64 = (rn % D).to(tl.int64)
    for n0 in tl.static_range(0, 4 * HD, BN):
        wT = tl.load(WQKVG + (n0 + rn)[None, :].to(tl.int64) * C + rc[:, None])
        if DOT_F32:
            acc = tl.dot(x.to(tl.float32), wT.to(tl.float32))
        else:
            acc = tl.dot(x, wT)  # bf16 x bf16, fp32 acc over the FULL K=C in one chain
        o16 = acc.to(tl.bfloat16)
        if n0 // HD == 3:
            goff = (ii64 * NJP + jj64) * HD + (n0 % HD)
            tl.store(G + goff[:, None] + rn[None, :], o16, mask=rmask[:, None])
        else:
            hh64 = ((n0 % HD + rn) // D).to(tl.int64)
            off = ((ii64[:, None] * H + hh64[None, :]) * NJP + jj64[:, None]) * D + dd64[None, :]
            if n0 // HD == 0:
                tl.store(Q + off, o16, mask=rmask[:, None])
            elif n0 // HD == 1:
                tl.store(K + off, o16, mask=rmask[:, None])
            else:
                tl.store(V + off, o16, mask=rmask[:, None])
    rb = tl.arange(0, HB)
    wbT = tl.load(WB + rb[None, :].to(tl.int64) * C + rc[:, None])
    if DOT_F32:
        accb = tl.dot(x.to(tl.float32), wbT.to(tl.float32))
    else:
        accb = tl.dot(x, wbT)
    b32 = accb.to(tl.bfloat16).to(tl.float32)  # Repeat upstream's rounding of the GEMM output to bf16.
    boff = (rb[None, :].to(tl.int64) * NIP + ii64[:, None]) * NJP + jj64[:, None]
    tl.store(BIAS + boff, b32, mask=rmask[:, None] & (rb[None, :] < H))


def get_cache(module, device):
    """Return packed bf16 weights, cached in module._fpf_cache['triatt_pro']."""
    root = getattr(module, "_fpf_cache", None)
    if not isinstance(root, dict):
        root = {}
        module._fpf_cache = root
    c = root.get("triatt_pro")
    if c is not None and c.get("dev") == device:
        return c
    mha = module.mha
    H, D, C = mha.no_heads, mha.c_hidden, module.c_in
    bf = torch.bfloat16
    with torch.no_grad():
        wqkvg = (
            torch.cat([mha.linear_q.weight, mha.linear_k.weight, mha.linear_v.weight, mha.linear_g.weight], 0)
            .detach()
            .to(bf)
            .contiguous()
        )
        HB = max(16, triton.next_power_of_2(H))
        wb = torch.zeros((HB, C), dtype=bf, device=device)
        wb[:H] = module.linear.weight.detach().to(bf)
        ln = module.layer_norm
        lnw = (
            ln.weight.detach().to(bf)
            if getattr(ln, "weight", None) is not None
            else torch.ones(C, dtype=bf, device=device)
        ).contiguous()
        lnb = (
            ln.bias.detach().to(bf)
            if getattr(ln, "bias", None) is not None
            else torch.zeros(C, dtype=bf, device=device)
        ).contiguous()
        wo = mha.linear_o.weight.detach().to(bf).contiguous()
    c = dict(
        kind="triatt_pro",
        dev=device,
        C=C,
        H=H,
        D=D,
        HB=HB,
        wqkvg=wqkvg,
        wb=wb,
        lnw=lnw,
        lnb=lnb,
        wo=wo,
        eps=float(getattr(ln, "eps", 1e-5)),
    )
    root["triatt_pro"] = c
    return c


_LN_MODES = {"stock": 0, "fused": 1, "welford": 2}
_INTERP_DOT_F32 = os.environ.get("TRITON_INTERPRET", "0") == "1"


def triatt_prologue(
    module,
    z,
    ending: bool = False,
    ln_mode: str = "fused",
    x_ln=None,
    write_x: bool = False,
    cfg=None,
):
    """Compute q, k, v, gate and bias for triangle attention from the pair tensor z.

    Args:
        z: [N0, N1, C] bf16 or fp16 with stride(-1) == 1. Other strides may be arbitrary.
        ending: If set, x = z^T, done by swapping strides. Otherwise x = z.
        ln_mode: 'fused', 'welford' or 'stock'. For 'stock', pass x_ln = module.layer_norm(x) as a
            contiguous [I, J, C] bf16 tensor.
        write_x: Also return x_ln ('fused' and 'welford' modes only).

    Returns:
        (q, k, v, g, bias), plus x_ln if `write_x`. q, k, v are [I, H, J, D] bf16, g is [I, J, H*D] bf16 before the sigmoid, and bias is [H, I, J] fp32.
    """
    assert z.dim() == 3 and z.dtype in (torch.bfloat16, torch.float16) and z.stride(-1) == 1, (
        tuple(z.shape),
        z.dtype,
        z.stride(),
    )
    cch = get_cache(module, z.device)
    C, H, D, HB = cch["C"], cch["H"], cch["D"], cch["HB"]
    assert z.shape[-1] == C, (z.shape, C)
    if ending:
        NI, NJ, s_zi, s_zj = z.shape[1], z.shape[0], z.stride(1), z.stride(0)
    else:
        NI, NJ, s_zi, s_zj = z.shape[0], z.shape[1], z.stride(0), z.stride(1)
    HD = H * D
    cfg = cfg or pick_config(C, HD, z.device)
    BI, BJ, W, S = cfg["BI"], cfg["BJ"], cfg["num_warps"], cfg["num_stages"]
    BN = min(128, HD)
    assert HD % BN == 0, (HD, BN)
    mode = _LN_MODES[ln_mode]
    if mode == 0:
        assert (
            x_ln is not None
            and tuple(x_ln.shape) == (NI, NJ, C)
            and x_ln.is_contiguous()
            and x_ln.dtype == torch.bfloat16
        )
    if mode == 2:
        assert C == 256, "welford emulation is written for C == 256"
    dev = z.device
    q = torch.empty((NI, H, NJ, D), dtype=torch.bfloat16, device=dev)
    k = torch.empty((NI, H, NJ, D), dtype=torch.bfloat16, device=dev)
    v = torch.empty((NI, H, NJ, D), dtype=torch.bfloat16, device=dev)
    g = torch.empty((NI, NJ, HD), dtype=torch.bfloat16, device=dev)
    bias = torch.empty((H, NI, NJ), dtype=torch.float32, device=dev)
    xout = torch.empty((NI, NJ, C), dtype=torch.bfloat16, device=dev) if write_x else g
    grid = (triton.cdiv(NI, BI), triton.cdiv(NJ, BJ))
    _triatt_prologue_kernel[grid](
        z, (x_ln if mode == 0 else z), cch["lnw"], cch["lnb"], cch["wqkvg"], cch["wb"],
        q, k, v, g, bias, xout,
        NI, NJ, s_zi, s_zj, cch["eps"],
        C=C,
        H=H,
        D=D,
        HB=HB,
        BI=BI,
        BJ=BJ,
        BN=BN,
        LN_MODE=mode,
        WRITE_X=bool(write_x),
        DOT_F32=_INTERP_DOT_F32,
        num_warps=W,
        num_stages=S,
    )
    return (q, k, v, g, bias, xout) if write_x else (q, k, v, g, bias)


def triatt_prologue_padded(
    module,
    z,
    out: dict,
    ending: bool = False,
    ln_mode: str = "stock",
    x_ln=None,
    cfg=None,
):
    """Like `triatt_prologue`, but write into the padded buffers in `out`.

    The caller must zero-initialize q, k, v and pre-fill the bias padding.
    """
    assert z.dim() == 3 and z.dtype == torch.bfloat16 and z.stride(-1) == 1, (tuple(z.shape), z.dtype, z.stride())
    cch = get_cache(module, z.device)
    C, H, D, HB = cch["C"], cch["H"], cch["D"], cch["HB"]
    assert z.shape[-1] == C, (z.shape, C)
    if ending:
        NI, NJ, s_zi, s_zj = z.shape[1], z.shape[0], z.stride(1), z.stride(0)
    else:
        NI, NJ, s_zi, s_zj = z.shape[0], z.shape[1], z.stride(0), z.stride(1)
    HD = H * D
    cfg = cfg or pick_config(C, HD, z.device)
    BI, BJ, W, S = cfg["BI"], cfg["BJ"], cfg["num_warps"], cfg["num_stages"]
    BN = min(128, HD)
    assert HD % BN == 0, (HD, BN)
    mode = _LN_MODES[ln_mode]
    if mode == 0:
        assert (
            x_ln is not None
            and tuple(x_ln.shape) == (NI, NJ, C)
            and x_ln.is_contiguous()
            and x_ln.dtype == torch.bfloat16
        )
    if mode == 2:
        assert C == 256
    q, k, v, bias = out["q"], out["k"], out["v"], out["bias"]
    P = q.shape[0]
    assert (
        q.shape == (P, H, P, D)
        and k.shape == q.shape
        and v.shape == q.shape
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
    ), (tuple(q.shape), H, P, D)
    assert q.dtype == k.dtype == v.dtype == torch.bfloat16
    b4 = bias if bias.dim() == 4 else bias.unsqueeze(0)
    assert tuple(b4.shape) == (1, H, P, P) and b4.is_contiguous() and b4.dtype == torch.float32, (
        tuple(bias.shape),
        (1, H, P, P),
        bias.dtype,
    )
    assert NI <= P and NJ <= P, (NI, NJ, P)
    g = out.get("g")
    if g is None or tuple(g.shape) != (P, P, HD):
        g = torch.empty((P, P, HD), dtype=torch.bfloat16, device=z.device)
        out["g"] = g
    grid = (triton.cdiv(NI, BI), triton.cdiv(NJ, BJ))
    _triatt_prologue_kernel_padded[grid](
        z, (x_ln if mode == 0 else z), cch["lnw"], cch["lnb"], cch["wqkvg"], cch["wb"],
        q, k, v, g, b4, g,
        NI, NJ, P, P, s_zi, s_zj, cch["eps"],
        C=C,
        H=H,
        D=D,
        HB=HB,
        BI=BI,
        BJ=BJ,
        BN=BN,
        LN_MODE=mode,
        WRITE_X=False,
        DOT_F32=_INTERP_DOT_F32,
        num_warps=W,
        num_stages=S,
    )
    return q, k, v, g[:NI, :NJ], bias

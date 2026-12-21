"""Fused Triton epilogue for triangle attention: gate, output projection and residual add.

This repeats layers.Attention._wrap_up from upstream's pinned release (eval mode, bf16 autocast,
triangle_attention='cuequivariance'). The gate repeats upstream's sigmoid, which ATen computes in
fp32 and rounds to bf16. The output projection follows upstream's OpenfoldLinear(H*D -> c,
bias=False): F.linear(bf16, W.to(bf16)) -> cuBLAS bf16 GEMM, fp32 acc -> bf16. The residual add
repeats `z += u` from upstream's PairformerBlock, which ATen computes in fp32 and rounds to bf16.
torch_reference_epilogue emulates upstream's math in torch.

For each tile of (i, j) pairs and each head h in ascending order, the kernel computes:
    gated_h = bf16( fp32(o_h) * fp32( bf16( 1/(1+exp(-fp32(g_h))) ) ) ) (upstream's rounding points)
    acc += gated_h @ WoT[h*D:(h+1)*D, :]

After the last head, the update is u = bf16(acc). The projection uses bf16 MMA, fp32 accumulate; K
visited ascending 0..c-1 in ONE accumulator chain == a single tl.dot over K=c == cuBLAS bf16 GEMM
k-order on H100 for K<=256 (measured; confirmed at op level).

Without `residual` the kernel writes u to the output tensor. With `residual` it adds u to z in
place, at z[i, j] for the starting node and at z[j, i] for the ending node, so z is never
transposed. fn_block_residual uses this to reproduce upstream's in-place sequence of adds
and transposes.

The kernel uses no atomics, run-time autotuning or split-K.
"""

from __future__ import annotations
import os, math, json, hashlib
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    try:
        from triton.language.extra import libdevice as _ld
    except Exception:  # pragma: no cover
        try:
            from triton.language.extra.cuda import libdevice as _ld
        except Exception:
            _ld = None
    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _ld = None
    _HAS_TRITON = False

from opt_core.kernels import safe_settings as _safe, cell_words as _cw

_STATS = {}
ENGINE_STOCK_CLASS = (
    "the original TriangleAttention output path (layers.Attention._wrap_up: sigmoid gate, linear_o OpenfoldLinear "
    "bf16, plus PairformerBlock residual add / transpose)"
)

# Launch configs keyed by (c, H, D, gpu_class).
#
# EXP: 'libdevice' -> libdevice expf (== CUDA expf used by ATen sigmoid) ; 'tl' -> tl.exp. Only
# 'libdevice' is the config used below.
PINNED_CONFIG = {
    # Configs verified bit-exact against upstream.
    (256, 8, 32, "sm90"): dict(KVER=2, BI=16, BJ=8, num_warps=8, num_stages=1, EXP="libdevice"),
}
# Unverified configs, used only when FPF_TRIATT_EPI_ALLOW_UNVERIFIED is set.
CANDIDATE_CONFIG_UNVERIFIED = {
    (256, 8, 32, "sm80"): dict(KVER=2, BI=16, BJ=8, num_warps=8, num_stages=1, EXP="libdevice"),
    (128, 4, 32, "sm90"): dict(KVER=2, BI=16, BJ=8, num_warps=4, num_stages=1, EXP="libdevice"),
    (64, 2, 32, "sm90"): dict(KVER=2, BI=16, BJ=8, num_warps=4, num_stages=1, EXP="libdevice"),
    (64, 4, 16, "sm90"): dict(KVER=2, BI=16, BJ=8, num_warps=4, num_stages=1, EXP="libdevice"),
}

# VERIFIED is fixed at import, so `kernel_eligible` rejects configs added to PINNED_CONFIG later.
VERIFIED = set(PINNED_CONFIG.keys())
MEASURED_OFF = set(CANDIDATE_CONFIG_UNVERIFIED)
SAFE_LEVER = "pair_fused:epilogue"
_NET = _safe.SafeNet("fpf_triatt_epi")


def _cc(dev) -> str:
    return "%d.%d" % tuple(torch.cuda.get_device_capability(dev))


def cell_word(c: int, H: int, D: int, gpu: str) -> str:
    return "cell:c%d_h%d_d%d_%s" % (c, H, D, gpu)


def cell_verdict(c: int, H: int, D: int, dev=None, *, admit: str = "pinned", gpu: str = None, cc: str = None):
    """Return (kind, cfg, reason) for this shape and GPU."""
    gpu = gpu if gpu is not None else _gpu_class(dev)
    cc = cc if cc is not None else _cc(dev)
    key = (int(c), int(H), int(D), gpu)
    pinned = PINNED_CONFIG.get(key) if (admit == "pinned" or key in VERIFIED) else None
    return _cw.decide(
        pinned=pinned,
        candidate=CANDIDATE_CONFIG_UNVERIFIED.get(key),
        allow_candidate=bool(os.environ.get("FPF_TRIATT_EPI_ALLOW_UNVERIFIED", "")),
        measured_off=key in MEASURED_OFF or key in PINNED_CONFIG,
        miss_word=cell_word(*key),
        safe_lever=SAFE_LEVER,
        cc=cc,
        dims={"c_z": int(c), "H": int(H), "D": int(D)},
        shape_word="c%d_h%d_d%d_%s" % key,
    )


def kernel_eligible(c: int, H: int, D: int, dev, **kw) -> bool:
    return cell_verdict(c, H, D, dev, admit="verified", **kw)[0] in ("pinned", "candidate", "safe")


def stock_word(c: int, H: int, D: int, dev, **kw) -> str:
    kind, _cfg, word = cell_verdict(c, H, D, dev, admit="verified", **kw)
    return "" if kind in ("pinned", "candidate", "safe") else word


def config_sha256() -> str:
    return hashlib.sha256(
        json.dumps(
            {
                "pinned": {repr(k): v for k, v in sorted(PINNED_CONFIG.items(), key=repr)},
                "verified": sorted(repr(k) for k in VERIFIED),
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()


def settings_word():
    return _NET.word()


def _gpu_class(dev) -> str:
    cap = torch.cuda.get_device_capability(dev)
    if cap == (9, 0):
        return "sm90"
    if cap[0] == 8:
        return "sm80"
    return f"sm{cap[0]}{cap[1]}"


def pick_config(c: int, H: int, D: int, dev, **kw) -> dict:
    env = os.environ.get("FPF_TRIATT_EPI_CFG", "").strip()
    if env:
        vals = [int(v) for v in env.split(",")]
        BI, BJ, W, S = vals[:4]
        KV = vals[4] if len(vals) > 4 else 2
        return dict(
            KVER=KV,
            BI=BI,
            BJ=BJ,
            num_warps=W,
            num_stages=S,
            EXP=os.environ.get("FPF_TRIATT_EPI_EXP", "libdevice"),
            _env=True,
        )
    kind, cfg, word = cell_verdict(c, H, D, dev, **kw)
    if kind == "safe":
        _NET.engage(word, _safe.where_word(kw.get("cc") or _cc(dev), _safe.triton_mm()))
    if cfg is None:
        raise NotImplementedError(
            f"triatt_epilogue: no launch configuration for shape {(c, H, D, kw.get('gpu') or _gpu_class(dev))} "
            f"({word}). Use the original implementation instead."
        )
    return cfg


if _HAS_TRITON:
    _HAS_LD = tl.constexpr(_ld is not None)

    @triton.jit
    def _triatt_epilogue_kernel(
        O,
        G,
        W,
        Z,
        OUT,
        I,
        J,
        so_b,
        so_i,
        so_h,
        so_j,
        sg_b,
        sg_i,
        sg_j,
        sw_n,
        # Strides of z [B, rows, cols, c]. The ending node writes z[j, i].
        sz_b,
        sz_r,
        sz_c,
        su_b,
        su_i,
        su_j,
        H: tl.constexpr,
        D: tl.constexpr,
        C: tl.constexpr,
        BI: tl.constexpr,
        BJ: tl.constexpr,
        ENDING: tl.constexpr,
        RESIDUAL: tl.constexpr,
        USE_LD: tl.constexpr,
    ):
        BM: tl.constexpr = BI * BJ
        pid_i = tl.program_id(0)
        pid_j = tl.program_id(1)
        pid_b = tl.program_id(2).to(tl.int64)
        r = tl.arange(0, BM)
        ii = pid_i * BI + r // BJ
        jj = pid_j * BJ + r % BJ
        rmask = (ii < I) & (jj < J)
        ii64 = ii.to(tl.int64)
        jj64 = jj.to(tl.int64)
        d = tl.arange(0, D)
        n = tl.arange(0, C)
        o_row = O + pid_b * so_b + ii64 * so_i + jj64 * so_j
        g_row = G + pid_b * sg_b + ii64 * sg_i + jj64 * sg_j
        acc = tl.zeros((BM, C), dtype=tl.float32)
        for h in tl.static_range(H):
            o_h = tl.load(o_row[:, None] + h * so_h + d[None, :], mask=rmask[:, None], other=0.0)
            g_h = tl.load(g_row[:, None] + h * D + d[None, :], mask=rmask[:, None], other=0.0)
            gf = g_h.to(tl.float32)
            if USE_LD:
                e = _ld.exp(-gf)
            else:
                e = tl.exp(-gf)
            sg = (1.0 / (1.0 + e)).to(tl.bfloat16).to(tl.float32)  # Round the sigmoid to bf16, as ATen does.
            gated = (o_h.to(tl.float32) * sg).to(tl.bfloat16)
            w_h = tl.load(W + n[None, :] * sw_n + (h * D + d)[:, None])
            acc = tl.dot(gated, w_h, acc)  # fp32 accumulate, K ascending across heads (one chain)
        u16 = acc.to(tl.bfloat16)
        if RESIDUAL:
            if ENDING:
                z_ptr = Z + pid_b * sz_b + jj64[:, None] * sz_r + ii64[:, None] * sz_c + n[None, :]
            else:
                z_ptr = Z + pid_b * sz_b + ii64[:, None] * sz_r + jj64[:, None] * sz_c + n[None, :]
            zt = tl.load(z_ptr, mask=rmask[:, None], other=0.0)
            znew = (zt.to(tl.float32) + u16.to(tl.float32)).to(zt.dtype)  # Residual add in fp32, rounded to z's dtype.
            tl.store(z_ptr, znew, mask=rmask[:, None])
        else:
            u_ptr = OUT + pid_b * su_b + ii64[:, None] * su_i + jj64[:, None] * su_j + n[None, :]
            tl.store(u_ptr, u16, mask=rmask[:, None])

    @triton.jit
    def _triatt_epilogue_kernel_v2(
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
        ENDING: tl.constexpr,
        RESIDUAL: tl.constexpr,
        USE_LD: tl.constexpr,
    ):
        # Gather the full [BM, H*D] gated tile and multiply it by the WoT tile in a single tl.dot
        # over K = H*D. Same arithmetic as v1 (single fp32 accumulator chain over ascending k) ->
        # same bits; fewer, larger, coalesced loads.
        BM: tl.constexpr = BI * BJ
        K: tl.constexpr = H * D
        pid_i = tl.program_id(0)
        pid_j = tl.program_id(1)
        pid_b = tl.program_id(2).to(tl.int64)
        r = tl.arange(0, BM)
        ii = pid_i * BI + r // BJ
        jj = pid_j * BJ + r % BJ
        rmask = (ii < I) & (jj < J)
        ii64 = ii.to(tl.int64)
        jj64 = jj.to(tl.int64)
        k = tl.arange(0, K)
        hh = k // D
        dd = k - hh * D
        n = tl.arange(0, C)
        o_ptr = O + pid_b * so_b + ii64[:, None] * so_i + jj64[:, None] * so_j + (hh * so_h + dd)[None, :]
        g_ptr = G + pid_b * sg_b + ii64[:, None] * sg_i + jj64[:, None] * sg_j + k[None, :]
        o_t = tl.load(o_ptr, mask=rmask[:, None], other=0.0)
        g_t = tl.load(g_ptr, mask=rmask[:, None], other=0.0)
        gf = g_t.to(tl.float32)
        if USE_LD:
            e = _ld.exp(-gf)
        else:
            e = tl.exp(-gf)
        sg = (1.0 / (1.0 + e)).to(tl.bfloat16).to(tl.float32)
        gated = (o_t.to(tl.float32) * sg).to(tl.bfloat16)
        w = tl.load(WT + k[:, None].to(tl.int64) * swt_k + n[None, :])
        acc = tl.dot(gated, w)  # fp32 acc, single chain over K
        u16 = acc.to(tl.bfloat16)
        if RESIDUAL:
            if ENDING:
                z_ptr = Z + pid_b * sz_b + jj64[:, None] * sz_r + ii64[:, None] * sz_c + n[None, :]
            else:
                z_ptr = Z + pid_b * sz_b + ii64[:, None] * sz_r + jj64[:, None] * sz_c + n[None, :]
            zt = tl.load(z_ptr, mask=rmask[:, None], other=0.0)
            znew = (zt.to(tl.float32) + u16.to(tl.float32)).to(zt.dtype)
            tl.store(z_ptr, znew, mask=rmask[:, None])
        else:
            u_ptr = OUT + pid_b * su_b + ii64[:, None] * su_i + jj64[:, None] * su_j + n[None, :]
            tl.store(u_ptr, u16, mask=rmask[:, None])


def _as5(o, o_layout="ihjd"):
    if o.dim() == 4:
        o = o.unsqueeze(0)
    elif o.dim() != 5:
        o = o.reshape((-1,) + tuple(o.shape[-4:]))
    if o_layout == "ijhd":
        o = o.permute(0, 1, 3, 2, 4)
    elif o_layout != "ihjd":
        raise ValueError(o_layout)
    return o


_WT_CACHE = {}
_WT_SRC = {}


def _woT(wo16, woT16=None):
    """Return the cached [K, c] contiguous transpose of the bf16 output weight."""
    if woT16 is not None:
        return woT16
    key = (wo16.data_ptr(), tuple(wo16.shape), wo16.device, wo16._version)
    t = _WT_CACHE.get(key)
    if t is not None:
        # Reject a transpose built from another tensor at a reused address.
        src = _WT_SRC.get(key)
        if src is None or src is not wo16:
            t = None
    if t is None:
        if len(_WT_CACHE) > 64:
            _WT_CACHE.clear()
            _WT_SRC.clear()
        t = wo16.t().contiguous()
        _WT_CACHE[key] = t
        _WT_SRC[key] = wo16
    return t


def triatt_epilogue(
    o,
    g,
    wo16,
    z=None,
    *,
    ending: bool = False,
    residual: bool = False,
    out=None,
    cfg=None,
    woT16=None,
    o_layout: str = "ihjd",
):
    """Apply the sigmoid gate, output projection and optional residual add.

    o is bf16 [.., I, H, J, D] (`ihjd`) or [.., I, J, H, D] (`ijhd`), and g is the pre-sigmoid gate
    [.., I, J, H*D]. Return the update [.., I, J, c_out], or with `residual` add it to z in place
    and return None. With `residual` and `ending`, add u[i, j] to z[j, i].

    Exactness: stock rounding points everywhere; K accumulated ascending in one fp32 chain (see
    module doc).
    """
    assert _HAS_TRITON, "triton unavailable"
    o5 = _as5(o, o_layout)
    Bo, I, H, J, D = o5.shape
    assert o5.stride(-1) == 1, "o last dim must be contiguous"
    HD = H * D
    g4 = g.reshape((-1,) + tuple(g.shape[-3:])) if g.dim() != 4 else g
    if g4.dim() == 3:
        g4 = g4.unsqueeze(0)
    B = g4.shape[0]
    # Like layers.Attention.forward, broadcast a batch-1 `o` over the batch of `g`.
    assert Bo in (B, 1), f"o batch size must be 1 or equal to g batch size {B}, got {Bo}"
    assert g4.shape == (B, I, J, HD), f"g shape {tuple(g4.shape)} does not match o shape {tuple(o5.shape)}"
    assert g4.stride(-1) == 1
    so_b = o5.stride(0) if Bo == B else 0
    assert wo16.dtype == o5.dtype == g4.dtype == torch.bfloat16, (wo16.dtype, o5.dtype, g4.dtype)
    c_out, K = wo16.shape
    assert K == HD and wo16.stride(1) == 1
    assert (c_out & (c_out - 1)) == 0 and (D & (D - 1)) == 0 and (HD & (HD - 1)) == 0, (
        "c_out, D, H*D must be powers of two"
    )
    cfg = cfg or pick_config(c_out, H, D, o5.device)
    BI, BJ, KV = cfg["BI"], cfg["BJ"], cfg.get("KVER", 2)
    use_ld = (cfg.get("EXP", "libdevice") == "libdevice") and (_ld is not None)
    grid = (triton.cdiv(I, BI), triton.cdiv(J, BJ), B)
    if KV == 2:
        wt = _woT(wo16, woT16)
        kern = _triatt_epilogue_kernel_v2
        w_arg, w_stride = wt, wt.stride(0)
    else:
        kern = _triatt_epilogue_kernel
        w_arg, w_stride = wo16, wo16.stride(0)
    if residual:
        assert z is not None and z.dtype in (torch.bfloat16, torch.float16) and z.stride(-1) == 1
        z4 = z if z.dim() == 4 else (z.unsqueeze(0) if z.dim() == 3 else z.reshape((-1,) + tuple(z.shape[-3:])))
        if ending:
            assert z4.shape == (B, J, I, c_out), (tuple(z4.shape), (B, J, I, c_out))
        else:
            assert z4.shape == (B, I, J, c_out), (tuple(z4.shape), (B, I, J, c_out))
        assert z4.data_ptr() == z.data_ptr()
        kern[grid](
            o5, g4, w_arg, z4, z4, I, J,
            so_b, o5.stride(1), o5.stride(2), o5.stride(3),
            g4.stride(0), g4.stride(1), g4.stride(2),
            w_stride,
            z4.stride(0), z4.stride(1), z4.stride(2),
            0, 0, 0,
            H=H,
            D=D,
            C=c_out,
            BI=BI,
            BJ=BJ,
            ENDING=bool(ending),
            RESIDUAL=True,
            USE_LD=use_ld,
            num_warps=cfg["num_warps"],
            num_stages=cfg["num_stages"],
        )
        return None
    if out is None:
        out = torch.empty((B, I, J, c_out), dtype=torch.bfloat16, device=o5.device)
    out4 = out if out.dim() == 4 else out.view((B, I, J, c_out))
    assert tuple(out4.shape) == (B, I, J, c_out), (tuple(out4.shape), (B, I, J, c_out))
    kern[grid](
        o5, g4, w_arg, out4, out4, I, J,
        so_b, o5.stride(1), o5.stride(2), o5.stride(3),
        g4.stride(0), g4.stride(1), g4.stride(2),
        w_stride,
        0, 0, 0,
        out4.stride(0), out4.stride(1), out4.stride(2),
        H=H,
        D=D,
        C=c_out,
        BI=BI,
        BJ=BJ,
        ENDING=False,
        RESIDUAL=False,
        USE_LD=use_ld,
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    return out4.reshape(tuple(g.shape[:-1]) + (c_out,))


def torch_reference_epilogue(o, g, wo16, z=None, ending=False, residual=False):
    o_t = o.transpose(-2, -3)
    gs = torch.sigmoid(g.float()).to(torch.bfloat16)
    gated = (o_t.float() * gs.view(gs.shape[:-1] + (o_t.shape[-2], o_t.shape[-1])).float()).to(torch.bfloat16)
    gated = gated.reshape(gated.shape[:-2] + (-1,))
    with torch.autocast("cuda", enabled=False):
        u = F.linear(gated, wo16)
    if not residual:
        return u
    if ending:
        zt = z.transpose(-2, -3)
        zt += u
    else:
        z += u
    return None


CACHE_NS = "triatt_epi"


def _cache(module, x):
    """Return bf16 output weights cached in module._fpf_cache['triatt_epi'].

    Other packages share module._fpf_cache, so never replace it.
    """
    ns = module.__dict__.setdefault("_fpf_cache", {}).setdefault(CACHE_NS, {})
    if ns.get("dev") != x.device or "wo16" not in ns or "woT16" not in ns:
        mha = module.mha
        wo16 = mha.linear_o.weight.detach().to(torch.bfloat16).contiguous()
        ns.update({"dev": x.device, "wo16": wo16, "woT16": wo16.t().contiguous()})
    return ns


def _stock_prologue_attention(module, x, mask, triangle_attention):
    """Reproduce layers.Attention.forward up to, but excluding, _wrap_up."""
    from ._engine_adapter import _stock_prologue_attention as _f

    return _f(module, x, mask, triangle_attention)


def fn(module, x, mask=None, chunk_size=None, triangle_attention="torch", inplace_safe=False):
    """Run TriangleAttention.forward, using the fused epilogue where supported."""
    from ._engine_adapter import fn as _f

    return _f(
        module, x, mask=mask, chunk_size=chunk_size, triangle_attention=triangle_attention, inplace_safe=inplace_safe
    )


def fn_block_residual(module, z, ending: bool, mask=None, triangle_attention="cuequivariance"):
    """Add triangle attention to z in place.

    This reproduces statement 3 of the inplace PairformerBlock path (tri_att_start) or, with
    `ending`, statements 4-6 (tri_att_end).
    """
    from ._engine_adapter import fn_block_residual as _f

    return _f(module, z, ending, mask=mask, triangle_attention=triangle_attention)

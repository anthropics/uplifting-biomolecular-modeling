"""Fused Triton kernel for the AF3 SwiGLU transition with row mask and residual add.

    out = [z +] [mask[:, None] *] (W_o @ (silu(W_a @ LN(z)) * (W_b @ LN(z))))

The kernel uses the rounding points of upstream's bf16 trunk (numerics="fast" skips one). The
activation (a * sigmoid(a)) * b repeats the Liger silu*mul kernel's expression.

The result is not bit-identical to upstream's, because LayerNorm's reduction tree and the output
GEMM's summation order differ from ATen / cuBLAS. It differs by one bf16 ulp in at most 2e-3 of the
elements, and is as close to a float64 evaluation as upstream's. That bound does not hold for
numerics="fast" (see NUMERICS).
"""

from __future__ import annotations

import dataclasses

import torch
import triton
import triton.language as tl

__version__ = "2.2.0"


class Unsupported(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


CONFIGS = {
    (128, 512): {"BM": 64, "BH": 64, "num_warps": 4, "num_stages": 2, "IL": 1},
    (64, 128): {"BM": 64, "BH": 32, "num_warps": 4, "num_stages": 3, "IL": 0},
    (64, 256): {"BM": 64, "BH": 64, "num_warps": 4, "num_stages": 2, "IL": 0},
    (256, 1024): {"BM": 128, "BH": 32, "num_warps": 8, "num_stages": 3, "IL": 0},
    (384, 1536): {"BM": 16, "BH": 64, "num_warps": 4, "num_stages": 2, "IL": 0},
}
SERVED_CC = {(9, 0)}
MASK_DTYPES = {
    torch.bool, torch.uint8, torch.int8, torch.int32, torch.int64, torch.float16, torch.bfloat16,
    torch.float32, torch.float64,
}
BINARY_MASK_DTYPES = {torch.bool}
ROUND16_MASK_DTYPES = {torch.float16, torch.bfloat16}
LAST_LAUNCH = {"handle": None}
# numerics modes (fused_transition(numerics=...)):
#
# exact — upstream's rounding points: a, b (the input GEMMs' fp32 accumulators) rounded to bf16
# (round-to-nearest-even via the Veltkamp split _round_bf16, FMA pipes), sigmoid(a) = 1/(1+exp(-a))
# in fp32 via _sigmoid (ex2.approx.ftz + rcp.approx.ftz: the MUFU ops tl.sigmoid uses, flush-to-zero
# forms). Compared against upstream's instruction forms over all 2^32 fp32 inputs the two are
# identical except (i) sigmoid inputs in (-88.72, -87.33), where tl.sigmoid returns a subnormal (<
# 1.18e-38) and _sigmoid returns 0, and (ii) subnormal |a|, |b| < 1.18e-38, which _round_bf16 leaves
# unrounded, or |a|, |b| above ~2^112, where it returns NaN; max relative error of the sigmoid vs
# float64 is 3.2e-6 for both forms (tanh.approx-class shortcuts, 4.9e-4, are NOT used in any mode).
#
# strict — cvt.rn.bf16x2 rounding and tl.sigmoid itself (ex2.approx.f32 + div.full.f32, the
# Liger kernel's lowering): removes (i) and (ii); slower (the conversion unit and the non-ftz fix-up
# instructions share the activation stage's bottleneck pipe).
#
# fast — a, b are NOT rounded to bf16 before the activation (one rounding fewer than upstream:
# slightly more accurate vs float64, differs from upstream in ~20 % of output elements by an ulp);
# sigmoid via _sigmoid.
NUMERICS = {"exact": 0, "strict": 1, "fast": 2}


@triton.jit
def _round_bf16(x):
    """Round fp32 to the nearest-even bf16 value, kept in fp32, with a Veltkamp split.

    Valid for |x| < 2^100. Explicit .rn stops ptxas from fusing the mul and sub into an FMA.
    """
    return tl.inline_asm_elementwise(
        "{ .reg .f32 t, u; mul.rn.f32 t, $1, 0f47800080; sub.rn.f32 u, t, $1; sub.rn.f32 $0, t, u; }",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _sigmoid(x):
    """Compute the sigmoid as 1 / (1 + 2^(-x*log2e)).

    This repeats upstream's expression with flush-to-zero instructions. The non-flushing forms in
    tl.sigmoid cost extra ALU ops and give the same values, except for subnormal results
    (see NUMERICS).
    """
    return tl.inline_asm_elementwise(
        "{ .reg .f32 t; mul.ftz.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; add.ftz.f32 t, t, 0f3F800000; "
        "rcp.approx.ftz.f32 $0, t; }",
        "=f,f",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _silu_mul(a32, b32, NUM: tl.constexpr):
    """Return bf16((a * sigmoid(a)) * b) under numerics mode NUM."""
    if NUM == 2:
        af = a32
        bf = b32
    elif NUM == 1:
        af = a32.to(tl.bfloat16).to(tl.float32)
        bf = b32.to(tl.bfloat16).to(tl.float32)
    else:
        af = _round_bf16(a32)
        bf = _round_bf16(b32)
    if NUM == 1:
        sg = tl.sigmoid(af)
    else:
        sg = _sigmoid(af)
    return ((af * sg) * bf).to(tl.bfloat16)


@triton.jit
def _pair_transition_kernel(
    X, OUT, MASK, LNW, LNB, WA, WB, WO, M, s_x, s_o, s_m, eps,
    C: tl.constexpr,
    CP: tl.constexpr,
    NH: tl.constexpr,
    BM: tl.constexpr,
    BH: tl.constexpr,
    IL: tl.constexpr,
    MASK_MODE: tl.constexpr,
    MASK_ROUND: tl.constexpr,
    HAS_RES: tl.constexpr,
    NUM: tl.constexpr,
    NUM_STAGES: tl.constexpr,
    DBG: tl.constexpr,
):
    # MASK_MODE: 0 no mask, 1 multiply in epilogue, 2 binary mask folded into the GEMM input.
    # DBG flags are for diagnostics and give invalid results.
    PADK: tl.constexpr = CP != C
    blk = tl.program_id(0)
    rm = blk * BM + tl.arange(0, BM)
    mrow = rm < M
    rm64 = rm.to(tl.int64)
    rc = tl.arange(0, CP)
    mcol = rc < C
    if PADK:
        xmask = mrow[:, None] & mcol[None, :]
    else:
        xmask = mrow[:, None]
    if DBG & 8:
        x = (rm64[:, None] + rc[None, :]).to(tl.bfloat16)
    else:
        # Row offsets are int64 because M * row_stride may exceed 2^31.
        x = tl.load(X + rm64[:, None] * s_x + rc[None, :], mask=xmask, other=0.0)
    if MASK_MODE != 0:
        mv = tl.load(MASK + rm64 * s_m, mask=mrow, other=0).to(tl.float32)
    if DBG & 4:
        y16 = x
    else:
        xf = x.to(tl.float32)
        mean = tl.sum(xf, axis=1) / C
        d = xf - mean[:, None]
        if PADK:
            d = tl.where(mcol[None, :], d, 0.0)
        var = tl.sum(d * d, axis=1) / C
        rstd = tl.rsqrt(var + eps)
        w = tl.load(LNW + rc).to(tl.float32)
        bb = tl.load(LNB + rc).to(tl.float32)
        y16 = ((d * rstd[:, None]) * w[None, :] + bb[None, :]).to(tl.bfloat16)
    if MASK_MODE == 2:
        # Exact only for masks whose values are 0 or 1.
        y16 = tl.where(mv[:, None] != 0.0, y16, 0.0).to(tl.bfloat16)
    acc = tl.zeros((BM, CP), dtype=tl.float32)
    rh = tl.arange(0, BH)
    for jj in tl.range(0, NH, BH, num_stages=NUM_STAGES):
        if DBG & 1:
            j = jj * 0
        else:
            j = jj
        if IL == 1:
            r2 = 2 * j + tl.arange(0, 2 * BH)
            w2 = tl.load(WA + r2[None, :] * CP + rc[:, None])
            ab = tl.dot(y16, w2)
            a32, b32 = tl.split(tl.reshape(ab, (BM, BH, 2)))
        else:
            wa = tl.load(WA + (j + rh)[None, :] * CP + rc[:, None])
            wb = tl.load(WB + (j + rh)[None, :] * CP + rc[:, None])
            a32 = tl.dot(y16, wa)
            b32 = tl.dot(y16, wb)
        if DBG & 2:
            h16 = (a32 + b32).to(tl.bfloat16)
        else:
            h16 = _silu_mul(a32, b32, NUM)
        wo = tl.load(WO + rc[None, :] * NH + (j + rh)[:, None])
        acc = tl.dot(h16, wo, acc)
    o = acc.to(tl.bfloat16).to(tl.float32)
    if MASK_MODE == 1:
        o = o * mv[:, None]
        if MASK_ROUND:
            o = o.to(tl.bfloat16).to(tl.float32)
    if PADK:
        omask = mrow[:, None] & mcol[None, :]
    else:
        omask = mrow[:, None]
    if HAS_RES:
        # Re-read residual rows instead of holding them in registers. `.cg` prevents merging with the first load.
        xr = tl.load(X + rm64[:, None] * s_x + rc[None, :], mask=xmask, other=0.0, cache_modifier=".cg")
        tl.debug_barrier()  # OUT may alias X, so wait until all warps have read X before storing.
        o = xr.to(tl.float32) + o
    if DBG & 16:
        omask = omask & (blk < 0)
    tl.store(OUT + rm64[:, None] * s_o + rc[None, :], o.to(OUT.dtype.element_ty), mask=omask)


@dataclasses.dataclass(frozen=True)
class Packed:
    """bf16 copies of one transition module's parameters, zero-padded to CP = next_power_of_2(c)."""

    c: int
    cp: int
    hidden: int
    eps: float
    lnw: torch.Tensor
    lnb: torch.Tensor
    wa: torch.Tensor
    wb: torch.Tensor
    wab: torch.Tensor
    wo: torch.Tensor


def pack_weights(ln_weight, ln_bias, w_a, w_b, w_o, eps: float, device) -> Packed:
    hidden, c = w_a.shape
    if tuple(w_b.shape) != (hidden, c) or tuple(w_o.shape) != (c, hidden):
        raise Unsupported(f"weight-shapes-{tuple(w_a.shape)}-{tuple(w_b.shape)}-{tuple(w_o.shape)}")
    for name, t in (("ln_weight", ln_weight), ("ln_bias", ln_bias)):
        if t is not None and tuple(t.shape) != (c,):
            raise Unsupported(f"{name}-shape-{tuple(t.shape)}-c{c}")
    cp = triton.next_power_of_2(c)
    dev = torch.device(device)
    with torch.no_grad():
        bf = lambda t: t.detach().to(device=dev, dtype=torch.bfloat16)
        lnw = torch.zeros(cp, dtype=torch.bfloat16, device=dev)
        lnb = torch.zeros(cp, dtype=torch.bfloat16, device=dev)
        lnw[:c] = bf(ln_weight) if ln_weight is not None else 1.0
        lnb[:c] = bf(ln_bias) if ln_bias is not None else 0.0
        wa = torch.zeros((hidden, cp), dtype=torch.bfloat16, device=dev)
        wa[:, :c] = bf(w_a)
        wb = torch.zeros((hidden, cp), dtype=torch.bfloat16, device=dev)
        wb[:, :c] = bf(w_b)
        wab = torch.stack([wa, wb], dim=1).reshape(2 * hidden, cp).contiguous()
        wo = torch.zeros((cp, hidden), dtype=torch.bfloat16, device=dev)
        wo[:c] = bf(w_o)
    return Packed(
        c=int(c), cp=int(cp), hidden=int(hidden), eps=float(eps), lnw=lnw, lnb=lnb, wa=wa, wb=wb, wab=wab, wo=wo
    )


def served(c: int, hidden: int, device) -> tuple:
    """Return (True, '') if (c, hidden, device) is supported, else (False, reason)."""
    if (int(c), int(hidden)) not in CONFIGS:
        return False, f"cell-{int(c)}x{int(hidden)}-not-configured"
    dev = torch.device(device)
    if dev.type != "cuda":
        return False, f"device-{dev.type}"
    cc = tuple(torch.cuda.get_device_capability(dev))
    if cc not in SERVED_CC:
        return False, f"arch-sm{cc[0]}{cc[1]}-not-measured"
    return True, ""


def _span(t: torch.Tensor):
    if t.numel() == 0:
        return (0, 0)
    lo = t.data_ptr()
    hi = lo
    for size, stride in zip(t.shape, t.stride()):
        if stride >= 0:
            hi += (size - 1) * stride * t.element_size()
        else:
            lo += (size - 1) * stride * t.element_size()
    return (lo, hi + t.element_size())


def _check(x2d, packed: Packed, mask1d, out2d, dtype=torch.bfloat16):
    if not (torch.is_tensor(x2d) and x2d.is_cuda):
        raise Unsupported("x-not-cuda")
    if x2d.dtype != dtype:
        raise Unsupported(f"x-dtype-{x2d.dtype}")
    if x2d.dim() != 2 or x2d.shape[1] != packed.c:
        raise Unsupported(f"x-shape-{tuple(x2d.shape)}-c{packed.c}")
    M = x2d.shape[0]
    if M >= 2**31 - 2**12:
        raise Unsupported("rows")  # Row indices are int32 in the kernel.
    if x2d.stride(1) != 1 and packed.c > 1:
        raise Unsupported(f"x-col-stride-{x2d.stride(1)}")
    if M > 1 and x2d.stride(0) < packed.c:
        raise Unsupported(f"x-row-stride-{x2d.stride(0)}-overlapping-rows")
    ok, why = served(packed.c, packed.hidden, x2d.device)
    if not ok:
        raise Unsupported(why)
    if packed.wa.device != x2d.device:
        raise Unsupported(f"packed-on-{packed.wa.device}-x-on-{x2d.device}")
    if out2d is not None:
        if not (torch.is_tensor(out2d) and out2d.is_cuda and out2d.device == x2d.device):
            raise Unsupported("out-not-on-x-device")
        if out2d.dtype != dtype or tuple(out2d.shape) != tuple(x2d.shape):
            raise Unsupported(f"out-{out2d.dtype}-{tuple(out2d.shape)}")
        if out2d.stride(1) != 1 and packed.c > 1:
            raise Unsupported(f"out-col-stride-{out2d.stride(1)}")
        if M > 1 and out2d.stride(0) < packed.c:
            raise Unsupported(f"out-row-stride-{out2d.stride(0)}-overlapping-rows")
        xs, os_ = _span(x2d), _span(out2d)
        if M > 0 and xs[0] < os_[1] and os_[0] < xs[1]:
            if not (out2d.data_ptr() == x2d.data_ptr() and (M <= 1 or out2d.stride(0) == x2d.stride(0))):
                raise Unsupported("out-partially-overlaps-x")
    if mask1d is not None:
        if not (torch.is_tensor(mask1d) and mask1d.device == x2d.device):
            raise Unsupported("mask-not-on-x-device")
        if mask1d.dim() != 1 or mask1d.shape[0] != M:
            raise Unsupported(f"mask-shape-{tuple(mask1d.shape)}-M{M}")
        if mask1d.dtype not in MASK_DTYPES:
            raise Unsupported(f"mask-dtype-{mask1d.dtype}")
        if out2d is not None and M > 0:
            ms, os_ = _span(mask1d), _span(out2d)
            if ms[0] < os_[1] and os_[0] < ms[1]:
                raise Unsupported("mask-overlaps-out")


def launch(
    x2d,
    packed: Packed,
    mask1d,
    residual: bool,
    out2d,
    cfg: dict,
    *,
    binary_mask=None,
    numerics: str = "exact",
    dbg: int = 0,
):
    """Launch the kernel with an explicit config."""
    M, C = x2d.shape
    if out2d is None:
        out2d = torch.empty((M, C), dtype=torch.bfloat16, device=x2d.device)
    if M == 0:
        return out2d
    BM, BH, NH, CP = int(cfg["BM"]), int(cfg["BH"]), packed.hidden, packed.cp
    if NH % BH != 0:
        raise Unsupported(f"hidden-{NH}-not-multiple-of-BH-{BH}")
    if numerics not in NUMERICS:
        raise Unsupported(f"numerics-{numerics}")
    if mask1d is None:
        mask_mode = 0
    elif binary_mask if binary_mask is not None else (mask1d.dtype in BINARY_MASK_DTYPES):
        mask_mode = 2
    else:
        mask_mode = 1
    if mask1d is not None and "MASK_MODE" in cfg:
        mask_mode = int(cfg["MASK_MODE"])
    mask_round = mask1d is not None and mask1d.dtype in ROUND16_MASK_DTYPES
    if mask1d is not None and mask1d.dtype == torch.bool:
        mask1d = mask1d.view(torch.uint8)
    mask_arg = mask1d if mask1d is not None else packed.lnw
    s_m = mask1d.stride(0) if mask1d is not None else 0
    il = int(cfg.get("IL", 0))
    LAST_LAUNCH["handle"] = _pair_transition_kernel[(triton.cdiv(M, BM),)](
        x2d, out2d, mask_arg, packed.lnw, packed.lnb, packed.wab if il else packed.wa, packed.wb, packed.wo,
        M, x2d.stride(0), out2d.stride(0), s_m, packed.eps,
        C=C,
        CP=CP,
        NH=NH,
        BM=BM,
        BH=BH,
        IL=il,
        MASK_MODE=mask_mode,
        MASK_ROUND=bool(mask_round),
        HAS_RES=bool(residual),
        NUM=NUMERICS[numerics],
        NUM_STAGES=int(cfg["num_stages"]),
        DBG=int(dbg),
        num_warps=int(cfg["num_warps"]),
        num_stages=int(cfg["num_stages"]),
        **({"maxnreg": int(cfg["MAXNREG"])} if cfg.get("MAXNREG") else {}),
    )
    return out2d


def fused_transition(
    x2d, packed: Packed, *, mask1d=None, residual: bool = False, out2d=None, binary_mask=None, numerics: str = "exact"
):
    """Return [x2d +] [mask1d[:, None] *] transition(x2d) for x2d [M, c] bf16.

    out2d may be x2d itself but must not partially overlap it. Set binary_mask=True only if every
    mask value is 0 or 1.

    binary_mask: None = True for bool masks, False for other dtypes.

    numerics: "exact" (default; upstream's rounding points), "strict" (also upstream's instruction
    forms for the bf16 rounding and the sigmoid — same values for all normal-range numbers of
    magnitude below ~2^112 except sigmoid inputs in (-88.72, -87.33), slower) or "fast" (a, b enter
    the activation unrounded: one rounding fewer than upstream, faster); see NUMERICS.
    """
    _check(x2d, packed, mask1d, out2d)
    return launch(
        x2d,
        packed,
        mask1d,
        residual,
        out2d,
        CONFIGS[(packed.c, packed.hidden)],
        binary_mask=binary_mask,
        numerics=numerics,
    )


def describe() -> dict:
    return {
        "name": "fpf_transition_v2",
        "version": __version__,
        "triton": triton.__version__,
        "torch": torch.__version__,
        "cells": {f"{c}x{h}": dict(cfg) for (c, h), cfg in sorted(CONFIGS.items())},
        "served_cc": sorted(SERVED_CC),
        "numerics": {
            "exact": "LayerNorm, gated SiLU and output GEMM with the same bf16 rounding points as the original code",
            "strict": "as exact, but with the same bf16 rounding and sigmoid instructions as the original Liger kernel",
            "fast": "as exact, but a and b are not rounded to bf16 before the activation",
        },
        "mask_paths": {
            "binary": "folded into GEMM input rows (bool masks, or binary_mask=True)",
            "general": "epilogue multiply",
        },
    }

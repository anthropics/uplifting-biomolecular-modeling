"""Fused LayerNorm and linear projection Triton kernels for bf16 inference.

LayerNorm runs in fp32. Unless dot_fp32 is set, the normalized row is rounded to bf16 before the
matmul. Unsupported inputs raise `Unsupported`.

Index products that can exceed 2^31 are computed in int64.
"""

from __future__ import annotations

import contextlib

import torch
import triton
import triton.language as tl

__all__ = [
    "Unsupported", "pack_pair_bias_weights", "pair_bias", "served_pair_bias", "pack_ln_linear_weights", "ln_linear",
    "served_ln_linear", "layernorm_rows", "served_layernorm_rows", "describe", "ld_of",
]

SERVED_C_PAIR = (64, 128)                  # pair_bias channel widths
ROWS_SERVED_C_PAIR = SERVED_C_PAIR + (256,)
SERVED_C = (64, 128, 256, 384)  # ln_linear / layernorm_rows channel widths
MAX_H = 64
MAX_NOUT = 1024
MAX_SKINNY_NOUT = 64  # Largest nout handled by `_ln_proj_kernel`.
ACTS = {"none": 0, "sigmoid": 1, "silu": 2}
IN_DTYPES = (torch.bfloat16, torch.float32)
OUT_DTYPES = (torch.bfloat16, torch.float32)
LAYOUTS = ("bhij", "bijh")
LD_ALIGN = 8  # Row alignment, in elements, of the "bhij" buffers that pair_bias allocates.


def ld_of(J):
    """Return the padded row length for the "bhij" layout."""
    return -(-int(J) // LD_ALIGN) * LD_ALIGN


class Unsupported(ValueError):
    """Raised for unsupported inputs. `reason` is a short code such as "width"."""

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        super().__init__("ln_proj: unsupported input (%s)%s" % (reason, (": " + detail) if detail else ""))


@triton.jit
def _ln_normalise(x, cmask, C: tl.constexpr, EVEN_C: tl.constexpr, eps):
    """Normalize x [R, BC] with two-pass fp32 statistics. Columns >= C stay zero."""
    mean = tl.sum(x, 1) / C
    if EVEN_C:
        xc = x - mean[:, None]
    else:
        xc = tl.where(cmask[None, :], x - mean[:, None], 0.0)
    var = tl.sum(xc * xc, 1) / C
    rstd = 1.0 / tl.sqrt_rn(var + eps)
    return xc * rstd[:, None]


@triton.jit
def _epilogue(acc, PB, RM, hs, r64, rmask, HAS_PB: tl.constexpr, ACT: tl.constexpr, HAS_RM: tl.constexpr):
    if HAS_PB:
        acc = acc + tl.load(PB + hs)[None, :]
    if ACT == 1:
        acc = 1.0 / (1.0 + tl.exp(-acc))
    elif ACT == 2:
        acc = acc / (1.0 + tl.exp(-acc))
    if HAS_RM:
        rm = tl.load(RM + r64, mask=rmask, other=0.0).to(tl.float32)
        acc = acc * rm[:, None]
    return acc


@triton.jit
def _ln_proj_tile(
    t, X, OUT, RM, wt, lnw, lnb, pbv, I, J, JS, NJB, sxb, sxi, sxj, sob, soi, soj, soh, eps,
    C: tl.constexpr,
    BC: tl.constexpr,
    EVEN_C: tl.constexpr,
    H: tl.constexpr,
    HP: tl.constexpr,
    BJ: tl.constexpr,
    HAS_LNW: tl.constexpr,
    HAS_LNB: tl.constexpr,
    HAS_PB: tl.constexpr,
    ACT: tl.constexpr,
    HAS_RM: tl.constexpr,
    DOT_FP32: tl.constexpr,
    PADDED: tl.constexpr,
):
    """Normalize and project BJ consecutive positions of row (b, i).

    When PADDED, columns J <= j < JS are written as zeros.
    """
    cols = tl.arange(0, BC)
    cmask = cols < C
    hs = tl.arange(0, HP)
    jb = t % NJB
    bi = t // NJB
    i64 = (bi % I).to(tl.int64)
    b64 = (bi // I).to(tl.int64)
    js = jb * BJ + tl.arange(0, BJ)
    jmask = js < J
    j64 = js.to(tl.int64)
    xptr = X + b64 * sxb + i64 * sxi + j64[:, None] * sxj + cols[None, :]
    if EVEN_C:
        xmask = jmask[:, None]
    else:
        xmask = jmask[:, None] & cmask[None, :]
    x = tl.load(xptr, mask=xmask, other=0.0).to(tl.float32)
    y = _ln_normalise(x, cmask, C, EVEN_C, eps)
    if HAS_LNW:
        y = y * lnw[None, :]
    if HAS_LNB:
        y = y + lnb[None, :]
    if DOT_FP32:
        acc = tl.dot(y, wt, input_precision="ieee")
    else:
        acc = tl.dot(y.to(tl.bfloat16), wt)
    if HAS_PB:
        acc = acc + pbv[None, :]
    if ACT == 1:
        acc = 1.0 / (1.0 + tl.exp(-acc))
    elif ACT == 2:
        acc = acc / (1.0 + tl.exp(-acc))
    if HAS_RM:
        rm = tl.load(RM + (b64 * I + i64) * J + j64, mask=jmask, other=0.0).to(tl.float32)
        acc = acc * rm[:, None]
    if PADDED:
        acc = tl.where(jmask[:, None], acc, 0.0)
        smask = js < JS
    else:
        smask = jmask
    optr = OUT + b64 * sob + i64 * soi + j64[:, None] * soj + hs.to(tl.int64)[None, :] * soh
    if HP == H:
        tl.store(optr, acc.to(OUT.dtype.element_ty), mask=smask[:, None])
    else:
        tl.store(optr, acc.to(OUT.dtype.element_ty), mask=smask[:, None] & (hs[None, :] < H))


@triton.jit
def _ln_proj_kernel(
    X, OUT, LNW, LNB, WT, PB, RM, I, J, JS, NJB, NT, sxb, sxi, sxj, sob, soi, soj, soh, eps,
    C: tl.constexpr,
    BC: tl.constexpr,
    EVEN_C: tl.constexpr,
    H: tl.constexpr,
    HP: tl.constexpr,
    BJ: tl.constexpr,
    HAS_LNW: tl.constexpr,
    HAS_LNB: tl.constexpr,
    HAS_PB: tl.constexpr,
    ACT: tl.constexpr,
    HAS_RM: tl.constexpr,
    DOT_FP32: tl.constexpr,
    PADDED: tl.constexpr,
    PERSISTENT: tl.constexpr,
    STAGES: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BC)
    cmask = cols < C
    hs = tl.arange(0, HP)
    wt = tl.load(WT + cols[:, None] * HP + hs[None, :])
    if HAS_LNW:
        lnw = tl.load(LNW + cols, mask=cmask, other=0.0).to(tl.float32)
    else:
        lnw = tl.zeros([BC], dtype=tl.float32)
    if HAS_LNB:
        lnb = tl.load(LNB + cols, mask=cmask, other=0.0).to(tl.float32)
    else:
        lnb = tl.zeros([BC], dtype=tl.float32)
    if HAS_PB:
        pbv = tl.load(PB + hs).to(tl.float32)
    else:
        pbv = tl.zeros([HP], dtype=tl.float32)
    if PERSISTENT:
        for t in tl.range(pid, NT, tl.num_programs(0), num_stages=STAGES):
            _ln_proj_tile(
                t, X, OUT, RM, wt, lnw, lnb, pbv, I, J, JS, NJB, sxb, sxi, sxj, sob, soi, soj, soh, eps,
                C, BC, EVEN_C, H, HP, BJ, HAS_LNW, HAS_LNB, HAS_PB, ACT, HAS_RM, DOT_FP32, PADDED,
            )
    else:
        _ln_proj_tile(
            pid, X, OUT, RM, wt, lnw, lnb, pbv, I, J, JS, NJB, sxb, sxi, sxj, sob, soi, soj, soh, eps,
            C, BC, EVEN_C, H, HP, BJ, HAS_LNW, HAS_LNB, HAS_PB, ACT, HAS_RM, DOT_FP32, PADDED,
        )


@triton.jit
def _ln_linear_wide_kernel(
    X, OUT, LNW, LNB, WT, PB, RM, M, sx, so, eps,
    C: tl.constexpr,
    NOUT: tl.constexpr,
    NP: tl.constexpr,
    EVEN_N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    HAS_LNW: tl.constexpr,
    HAS_LNB: tl.constexpr,
    HAS_PB: tl.constexpr,
    ACT: tl.constexpr,
    HAS_RM: tl.constexpr,
    DOT_FP32: tl.constexpr,
):
    """Compute LayerNorm and projection for wide outputs, tiled over rows and outputs.

    Row statistics are merged across K chunks with Chan's parallel update.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    rmask = rows < M
    r64 = rows.to(tl.int64)
    ks = tl.arange(0, BK)
    NKC: tl.constexpr = C // BK
    mean = tl.zeros([BM], dtype=tl.float32)
    m2 = tl.zeros([BM], dtype=tl.float32)
    for kc in tl.static_range(0, NKC):
        xk = tl.load(X + r64[:, None] * sx + (kc * BK + ks)[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        mk = tl.sum(xk, 1) / BK
        dk = xk - mk[:, None]
        m2k = tl.sum(dk * dk, 1)
        delta = mk - mean
        mean = mean + delta / (kc + 1)
        m2 = m2 + m2k + delta * delta * (BK * kc / (kc + 1))
    rstd = 1.0 / tl.sqrt_rn(m2 / C + eps)
    ns = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    for kc in tl.static_range(0, NKC):
        kk = kc * BK + ks
        xk = tl.load(X + r64[:, None] * sx + kk[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
        yk = (xk - mean[:, None]) * rstd[:, None]
        if HAS_LNW:
            yk = yk * tl.load(LNW + kk).to(tl.float32)[None, :]
        if HAS_LNB:
            yk = yk + tl.load(LNB + kk).to(tl.float32)[None, :]
        wk = tl.load(WT + kk[:, None] * NP + ns[None, :])
        if DOT_FP32:
            acc = tl.dot(yk, wk, acc, input_precision="ieee")
        else:
            acc = tl.dot(yk.to(tl.bfloat16), wk, acc)
    acc = _epilogue(acc, PB, RM, ns, r64, rmask, HAS_PB, ACT, HAS_RM)
    optr = OUT + r64[:, None] * so + ns[None, :]
    if EVEN_N:
        tl.store(optr, acc.to(OUT.dtype.element_ty), mask=rmask[:, None])
    else:
        tl.store(optr, acc.to(OUT.dtype.element_ty), mask=rmask[:, None] & (ns[None, :] < NOUT))


@triton.jit
def _ln_rows_kernel(
    X, Y, LNW, LNB, M, sx, sy, eps,
    C: tl.constexpr,
    BC: tl.constexpr,
    EVEN_C: tl.constexpr,
    BR: tl.constexpr,
    HAS_LNW: tl.constexpr,
    HAS_LNB: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BR + tl.arange(0, BR)
    rmask = rows < M
    r64 = rows.to(tl.int64)
    cols = tl.arange(0, BC)
    cmask = cols < C
    if EVEN_C:
        x = tl.load(X + r64[:, None] * sx + cols[None, :], mask=rmask[:, None], other=0.0).to(tl.float32)
    else:
        x = tl.load(X + r64[:, None] * sx + cols[None, :], mask=rmask[:, None] & cmask[None, :], other=0.0).to(tl.float32)
    y = _ln_normalise(x, cmask, C, EVEN_C, eps)
    if HAS_LNW:
        y = y * tl.load(LNW + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
    if HAS_LNB:
        y = y + tl.load(LNB + cols, mask=cmask, other=0.0).to(tl.float32)[None, :]
    if EVEN_C:
        tl.store(Y + r64[:, None] * sy + cols[None, :], y.to(Y.dtype.element_ty), mask=rmask[:, None])
    else:
        tl.store(Y + r64[:, None] * sy + cols[None, :], y.to(Y.dtype.element_ty), mask=rmask[:, None] & cmask[None, :])


# Launch settings tuned for H100 (sm_90).
_SKINNY_BJ = {64: 128, 128: 64, 256: 32, 512: 16}
_SKINNY_PER_SM, _SKINNY_STAGES = 4, 3


def _skinny_tile(BC, HP):
    """Return (BJ, num_warps, programs per SM, stages) for `_ln_proj_kernel`."""
    return (_SKINNY_BJ[BC], 2 if (HP <= 32 and BC <= 128) else 4, _SKINNY_PER_SM, _SKINNY_STAGES)


# Wide kernel tiles by C: (BM, BN, BK, warps, stages).
_WIDE_TILE = {64: (64, 256, 64, 4, 2), 128: (64, 256, 128, 8, 3), 256: (64, 128, 128, 4, 1), 384: (64, 128, 128, 4, 1)}
WIDE_NPAD = 256  # The wide kernel's W^T columns are padded to a multiple of this, so weight loads need no mask.
_ROWS_TILE = {64: (32, 2), 128: (16, 4), 256: (8, 2), 512: (4, 2)}


def _pad_hp(n):
    """Round nout up to a power of two, at least 16 (tl.dot's minimum N)."""
    return max(16, _next_pow2(n))


def _next_pow2(n):
    return 1 << (int(n) - 1).bit_length()


def _pack_common(ln_weight, ln_bias, w, b, eps, device, dot_fp32, nout_pad):
    w = w.detach().to(device=device, dtype=torch.float32)
    nout, C = w.shape
    BC = _next_pow2(C)
    wt32 = torch.zeros((BC, nout_pad), device=device, dtype=torch.float32)
    wt32[:C, :nout] = w.t()
    packed = {
        "C": int(C),
        "BC": int(BC),
        "nout": int(nout),
        "NP": int(nout_pad),
        "eps": float(eps),
        "dot_fp32": bool(dot_fp32),
        "device": wt32.device,  # Device with its index resolved, so it compares equal to input tensors' devices.
        # Transposed, zero-padded weight, bf16 unless dot_fp32.
        "wt": wt32 if dot_fp32 else wt32.to(torch.bfloat16),
        "has_lnw": ln_weight is not None,
        "has_lnb": ln_bias is not None,
        "has_pb": b is not None,
    }
    # Keep fp32 parameters. Unless dot_fp32, also keep bf16-rounded copies for bf16 inputs.
    for key, p, n in (("lnw", ln_weight, C), ("lnb", ln_bias, C), ("pb", b, nout_pad)):
        if p is None:
            packed[key + "_raw"] = packed[key + "_bf16r"] = None
            continue
        p32 = torch.zeros(n, device=device, dtype=torch.float32)
        p32[: p.numel()] = p.detach().to(device=device, dtype=torch.float32).reshape(-1)
        packed[key + "_raw"] = p32
        packed[key + "_bf16r"] = p32 if dot_fp32 else p32.to(torch.bfloat16).to(torch.float32)
    return packed


def pack_pair_bias_weights(ln_weight, ln_bias, w, eps, device, dot_fp32=False):
    """Pack LayerNorm(c) and Linear(c, H) weights for pair_bias.

    dot_fp32=True runs the projection in fp32 instead of bf16.
    """
    if w.dim() != 2:
        raise Unsupported("weight_rank", "w must be [H, c], got %s" % (tuple(w.shape),))
    H, C = w.shape
    if C not in SERVED_C_PAIR:
        raise Unsupported("width", "c=%d not in %s" % (C, SERVED_C_PAIR))
    if not (1 <= H <= MAX_H):
        raise Unsupported("heads", "H=%d outside [1, %d]" % (H, MAX_H))
    for name, p in (("ln_weight", ln_weight), ("ln_bias", ln_bias)):
        if p is not None and p.numel() != C:
            raise Unsupported("affine_shape", "%s has %d elements, expected c=%d" % (name, p.numel(), C))
    packed = _pack_common(ln_weight, ln_bias, w, None, eps, device, dot_fp32, _pad_hp(H))
    packed["kind"] = "pair_bias"
    return packed


def pack_pair_bias_weights_rows(ln_weight, ln_bias, w, eps, device, dot_fp32=False):
    """Pack like pack_pair_bias_weights, but also accept c = 256."""
    if w.dim() != 2:
        raise Unsupported("weight_rank", "w must be [H, c], got %s" % (tuple(w.shape),))
    H, C = w.shape
    if C not in ROWS_SERVED_C_PAIR:
        raise Unsupported("width", "c=%d not in %s" % (C, ROWS_SERVED_C_PAIR))
    if not (1 <= H <= MAX_H):
        raise Unsupported("heads", "H=%d outside [1, %d]" % (H, MAX_H))
    for name, p in (("ln_weight", ln_weight), ("ln_bias", ln_bias)):
        if p is not None and p.numel() != C:
            raise Unsupported("affine_shape", "%s has %d elements, expected c=%d" % (name, p.numel(), C))
    packed = _pack_common(ln_weight, ln_bias, w, None, eps, device, dot_fp32, _pad_hp(H))
    packed["kind"] = "pair_bias"
    return packed


def pack_ln_linear_weights(ln_weight, ln_bias, w, b, eps, device, dot_fp32=False):
    """Pack LayerNorm(c) and Linear(c, nout) weights for ln_linear."""
    if w.dim() != 2:
        raise Unsupported("weight_rank", "w must be [nout, c], got %s" % (tuple(w.shape),))
    nout, C = w.shape
    if C not in SERVED_C:
        raise Unsupported("width", "c=%d not in %s" % (C, SERVED_C))
    if not (1 <= nout <= MAX_NOUT):
        raise Unsupported("nout", "nout=%d outside [1, %d]" % (nout, MAX_NOUT))
    for name, p, n in (("ln_weight", ln_weight, C), ("ln_bias", ln_bias, C), ("bias", b, nout)):
        if p is not None and p.numel() != n:
            raise Unsupported("affine_shape", "%s has %d elements, expected %d" % (name, p.numel(), n))
    skinny = nout <= MAX_SKINNY_NOUT
    NP = _pad_hp(nout) if skinny else -(-nout // WIDE_NPAD) * WIDE_NPAD
    packed = _pack_common(ln_weight, ln_bias, w, b, eps, device, dot_fp32, NP)
    packed["kind"] = "ln_linear"
    packed["skinny"] = skinny
    return packed


def _params_for(packed, dtype):
    sfx = "_raw" if dtype is torch.float32 else "_bf16r"
    return packed["lnw" + sfx], packed["lnb" + sfx], packed["pb" + sfx]


def _out_shape(layout, B, H, I, J):
    return (B, H, I, J) if layout == "bhij" else (B, I, J, H)


def served_pair_bias(z, packed, out_layout="bhij", out_dtype=torch.bfloat16, out=None, float16=False):
    """Return (True, "") if pair_bias supports these arguments, else (False, reason)."""
    if packed.get("kind") != "pair_bias":
        return False, "packed_kind"
    if out_layout not in LAYOUTS:
        return False, "layout"
    if out_dtype not in OUT_DTYPES:
        return False, "out_dtype"
    if not isinstance(z, torch.Tensor) or not z.is_cuda:
        return False, "not_cuda"
    if z.device != packed["device"]:
        return False, "device"
    if z.dtype not in ((torch.float16,) if float16 else IN_DTYPES):
        return False, "dtype"
    if z.dim() not in (3, 4):
        return False, "rank"
    if z.shape[-1] != packed["C"]:
        return False, "width"
    if z.numel() > 0 and z.stride(-1) != 1:
        return False, "channel_stride"
    if torch.is_grad_enabled() and z.requires_grad:
        return False, "grad"
    z4 = z if z.dim() == 4 else z.unsqueeze(0)
    B, I, J, _ = z4.shape
    if B * I * (-(-J // 16)) >= 2**31:
        return False, "grid"
    if out is not None:
        want = _out_shape(out_layout, B, packed["nout"], I, J)
        if not isinstance(out, torch.Tensor) or out.device != z.device:
            return False, "out_device"
        if out.dtype != out_dtype:
            return False, "out_dtype"
        if tuple(out.shape) != (want if z.dim() == 4 else want[1:]):
            return False, "out_shape"
        if _self_overlapping(out):
            return False, "out_overlap"
    return True, ""


def _self_overlapping(t):
    """Return True if t has a zero stride that would make writes race."""
    return t.numel() > 1 and any(st == 0 and n > 1 for st, n in zip(t.stride(), t.shape))


def pair_bias(z, packed, *, out_layout="bhij", out_dtype=torch.bfloat16, out=None, float16=False):
    """Compute the attention pair bias Linear(LayerNorm(z)) for z [B, I, J, c] or [I, J, c].

    Without `out`, "bhij" returns a view of a buffer whose rows are zero-padded to ld_of(J). `out`
    must not overlap z.
    """
    ok, reason = served_pair_bias(z, packed, out_layout, out_dtype, out, float16)
    if not ok:
        raise Unsupported(reason)
    z4 = z if z.dim() == 4 else z.unsqueeze(0)
    B, I, J, C = z4.shape
    H = packed["nout"]
    JS = J
    if out is not None:
        out4 = out if out.dim() == 4 else out.unsqueeze(0)
    elif out_layout == "bhij":
        JS = ld_of(J)
        out4 = torch.empty((B, H, I, JS), device=z.device, dtype=out_dtype)[..., :J]
    else:
        out4 = torch.empty((B, I, J, H), device=z.device, dtype=out_dtype)
    if out4.numel() > 0:
        if out_layout == "bhij":
            sob, soh, soi, soj = out4.stride()
        else:
            sob, soi, soj, soh = out4.stride()
        lnw, lnb, _ = _params_for(packed, z.dtype)
        _launch_skinny(
            z4, z4.stride(0), z4.stride(1), z4.stride(2), B, I, J, JS, out4, sob, soi, soj, soh, packed,
            lnw, lnb, None, 0, None,
        )
    if out is not None:
        return out
    return out4 if z.dim() == 4 else out4[0]


def _launch_skinny(
    x, sxb, sxi, sxj, B, I, J, JS, out, sob, soi, soj, soh, packed, lnw, lnb, pb, act, rowmask, _tile=None
):
    BC = packed["BC"]
    BJ, warps, per_sm, stages = _tile or _skinny_tile(BC, packed["NP"])
    BJ = max(16, min(BJ, _next_pow2(J)))
    NJB = triton.cdiv(J, BJ)
    NT = B * I * NJB
    nprog = NT if per_sm <= 0 else min(NT, per_sm * _sm_count(x.device))
    dummy = packed["wt"]
    with _device_guard(x.device):
        _ln_proj_kernel[(nprog,)](
            x, out, lnw if lnw is not None else dummy, lnb if lnb is not None else dummy, packed["wt"],
            pb if pb is not None else dummy, rowmask if rowmask is not None else dummy,
            I, J, JS, NJB, NT, sxb, sxi, sxj, sob, soi, soj, soh, packed["eps"],
            C=packed["C"],
            BC=BC,
            EVEN_C=(BC == packed["C"]),
            H=packed["nout"],
            HP=packed["NP"],
            BJ=BJ,
            HAS_LNW=lnw is not None,
            HAS_LNB=lnb is not None,
            HAS_PB=pb is not None,
            ACT=act,
            HAS_RM=rowmask is not None,
            DOT_FP32=packed["dot_fp32"],
            PADDED=JS != J,
            PERSISTENT=per_sm > 0,
            STAGES=max(1, stages),
            num_warps=warps,
        )


_SM_COUNT = {}
_NULLCTX = contextlib.nullcontext()


def _device_guard(device):
    """Switch CUDA device only when the input is on a different one."""
    if device.index is None or device.index == torch.cuda.current_device():
        return _NULLCTX
    return torch.cuda.device(device.index)


def _sm_count(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SM_COUNT:
        _SM_COUNT[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SM_COUNT[idx]


def served_ln_linear(x2d, packed, act="none", rowmask=None, out=None):
    """Return (True, "") if ln_linear supports these arguments, else (False, reason)."""
    if packed.get("kind") != "ln_linear":
        return False, "packed_kind"
    if act not in ACTS:
        return False, "act"
    if not isinstance(x2d, torch.Tensor) or not x2d.is_cuda:
        return False, "not_cuda"
    if x2d.device != packed["device"]:
        return False, "device"
    if x2d.dtype not in IN_DTYPES:
        return False, "dtype"
    if x2d.dim() != 2:
        return False, "rank"
    M, C = x2d.shape
    if C != packed["C"]:
        return False, "width"
    if x2d.numel() > 0 and x2d.stride(1) != 1:
        return False, "channel_stride"
    if torch.is_grad_enabled() and x2d.requires_grad:
        return False, "grad"
    if M >= 2**31 - 2**12:
        return False, "rows"
    if rowmask is not None:
        if not isinstance(rowmask, torch.Tensor) or rowmask.device != x2d.device:
            return False, "rowmask_device"
        if rowmask.dtype not in (torch.bfloat16, torch.float32, torch.float16):
            return False, "rowmask_dtype"
        if rowmask.numel() != M or (rowmask.numel() > 1 and rowmask.reshape(-1).stride(0) != 1):
            return False, "rowmask_shape"
    if out is not None:
        if not isinstance(out, torch.Tensor) or out.device != x2d.device:
            return False, "out_device"
        if out.dtype not in OUT_DTYPES:
            return False, "out_dtype"
        if tuple(out.shape) != (M, packed["nout"]):
            return False, "out_shape"
        if out.numel() > 0 and out.stride(1) != 1 and packed["nout"] > 1 and not packed["skinny"]:
            return False, "out_stride"
        if _self_overlapping(out):
            return False, "out_overlap"
    return True, ""


def ln_linear(x2d, packed, *, act="none", rowmask=None, out=None):
    """Compute act(LayerNorm(x2d) @ W^T + b) * rowmask[:, None] for x2d [M, c].

    Returns [M, nout] in bf16, or writes into `out`.
    """
    ok, reason = served_ln_linear(x2d, packed, act, rowmask, out)
    if not ok:
        raise Unsupported(reason)
    M, C = x2d.shape
    nout = packed["nout"]
    if out is None:
        out = torch.empty((M, nout), device=x2d.device, dtype=torch.bfloat16)
    if M == 0:
        return out
    lnw, lnb, pb = _params_for(packed, x2d.dtype)
    rm = rowmask.reshape(-1) if rowmask is not None else None
    if packed["skinny"]:
        _launch_skinny(
            x2d, 0, 0, x2d.stride(0), 1, 1, M, M, out, 0, 0, out.stride(0), out.stride(1), packed, lnw,
            lnb, pb, ACTS[act], rm,
        )
    else:
        _launch_wide(x2d, out, packed, lnw, lnb, pb, ACTS[act], rm)
    return out


def _launch_wide(x2d, out, packed, lnw, lnb, pb, act, rm, _tile=None):
    M, C = x2d.shape
    BM, BN, BK, warps, stages = _tile or _WIDE_TILE[C]
    NP = packed["NP"]
    nout = packed["nout"]
    assert WIDE_NPAD % BN == 0 and C % BK == 0, (BN, C, BK)
    dummy = packed["wt"]
    grid = (triton.cdiv(M, BM), triton.cdiv(nout, BN))
    with _device_guard(x2d.device):
        _ln_linear_wide_kernel[grid](
            x2d, out, lnw if lnw is not None else dummy, lnb if lnb is not None else dummy, packed["wt"],
            pb if pb is not None else dummy, rm if rm is not None else dummy, M, x2d.stride(0),
            out.stride(0), packed["eps"],
            C=C,
            NOUT=nout,
            NP=NP,
            EVEN_N=(nout % BN == 0),
            BM=BM,
            BN=BN,
            BK=BK,
            HAS_LNW=lnw is not None,
            HAS_LNB=lnb is not None,
            HAS_PB=pb is not None,
            ACT=act,
            HAS_RM=rm is not None,
            DOT_FP32=packed["dot_fp32"],
            num_warps=warps,
            num_stages=stages,
        )


def served_layernorm_rows(x2d, weight=None, bias=None, out=None):
    if not isinstance(x2d, torch.Tensor) or not x2d.is_cuda:
        return False, "not_cuda"
    if x2d.dtype not in IN_DTYPES:
        return False, "dtype"
    if x2d.dim() != 2:
        return False, "rank"
    M, C = x2d.shape
    if C not in SERVED_C:
        return False, "width"
    if x2d.numel() > 0 and x2d.stride(1) != 1:
        return False, "channel_stride"
    if torch.is_grad_enabled() and x2d.requires_grad:
        return False, "grad"
    if M >= 2**31 - 2**12:
        return False, "rows"
    for name, p in (("weight", weight), ("bias", bias)):
        if p is not None and (not isinstance(p, torch.Tensor) or p.device != x2d.device or p.numel() != C):
            return False, name
    if out is not None:
        if not isinstance(out, torch.Tensor) or out.device != x2d.device:
            return False, "out_device"
        if out.dtype not in OUT_DTYPES:
            return False, "out_dtype"
        if tuple(out.shape) != (M, C) or (out.numel() > 0 and out.stride(1) != 1):
            return False, "out_shape"
        if _self_overlapping(out):
            return False, "out_overlap"
    return True, ""


def layernorm_rows(x2d, weight, bias, eps, out=None):
    """Apply LayerNorm along the last dim of x2d [M, c].

    Parameters are used as given, without rounding to bf16. `out` may be x2d itself.
    """
    ok, reason = served_layernorm_rows(x2d, weight, bias, out)
    if not ok:
        raise Unsupported(reason)
    M, C = x2d.shape
    if out is None:
        out = torch.empty((M, C), device=x2d.device, dtype=x2d.dtype)
    if M == 0:
        return out
    _launch_rows(x2d, out, weight, bias, eps)
    return out


def _launch_rows(x2d, out, weight, bias, eps, _tile=None):
    M, C = x2d.shape
    BC = _next_pow2(C)
    BR, warps = _tile or _ROWS_TILE[BC]
    grid = (triton.cdiv(M, BR),)
    with _device_guard(x2d.device):
        _ln_rows_kernel[grid](
            x2d, out, weight if weight is not None else out, bias if bias is not None else out, M, x2d.stride(0),
            out.stride(0), float(eps),
            C=C,
            BC=BC,
            EVEN_C=(BC == C),
            BR=BR,
            HAS_LNW=weight is not None,
            HAS_LNB=bias is not None,
            num_warps=warps,
        )


def describe():
    return {
        "pair_bias": {
            "c": SERVED_C_PAIR,
            "H": [1, MAX_H],
            "in_dtypes": [str(d) for d in IN_DTYPES],
            "out_dtypes": [str(d) for d in OUT_DTYPES],
            "layouts": {
                "bhij": "[B,H,I,J] view of a [B,H,I,ld] buffer, ld = J rounded up to %d, pad columns zero" % LD_ALIGN,
                "bijh": "[B,I,J,H] contiguous",
            },
            "z": "3-d or 4-d CUDA tensor, any strides with unit channel stride (never copied)",
            "refusals": [
                "packed_kind", "layout", "out_dtype", "not_cuda", "device", "dtype", "rank", "width", "channel_stride",
                "grad", "grid", "out_device", "out_shape", "out_overlap",
            ],
        },
        "ln_linear": {
            "c": SERVED_C,
            "nout": [1, MAX_NOUT],
            "skinny_nout_max": MAX_SKINNY_NOUT,
            "acts": list(ACTS),
            "refusals": [
                "packed_kind", "act", "not_cuda", "device", "dtype", "rank", "width", "channel_stride", "grad", "rows",
                "rowmask_device", "rowmask_dtype", "rowmask_shape", "out_device", "out_dtype", "out_shape",
                "out_stride", "out_overlap",
            ],
        },
        "layernorm_rows": {
            "c": SERVED_C,
            "refusals": [
                "not_cuda", "dtype", "rank", "width", "channel_stride", "grad", "rows", "weight", "bias",
                "out_device", "out_dtype", "out_shape", "out_overlap",
            ],
        },
        "tiles": {
            "skinny": {
                "BJ_by_BC": _SKINNY_BJ,
                "programs_per_sm": _SKINNY_PER_SM,
                "stages": _SKINNY_STAGES,
                "num_warps": "2 if HP<=32 and BC<=128 else 4",
            },
            "wide": _WIDE_TILE,
            "rows": _ROWS_TILE,
        },
        "numerics": (
            "LayerNorm statistics in fp32 (two-pass, chunked and Chan-merged in the wide kernel), eps inside the "
            "sqrt, fp32 affine, normalized row rounded to bf16 before the bf16 MMA (fp32 IEEE dot when packed with "
            "dot_fp32), fp32 accumulation and epilogue, one output rounding, no atomics"
        ),
        "triton": triton.__version__,
        "torch": torch.__version__,
    }

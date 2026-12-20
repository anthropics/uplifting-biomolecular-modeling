"""Fused Triton elementwise kernels for the Protenix v2 diffusion transformer blocks.

Kernels disable FMA contraction so intermediates round as in upstream's separate kernels, aiming for
bitwise-identical outputs.
"""

from __future__ import annotations
import os, sys
import torch
import triton
import triton.language as tl

try:
    from triton.language.extra import libdevice as _ld
except Exception:  # pragma: no cover
    try:
        from triton.language.extra.cuda import libdevice as _ld
    except Exception:
        from triton.language import math as _ld

STATS = {"calls": {"ada": 0, "gate": 0, "res": 0, "swiglu": 0}, "fallback": 0, "cfg": {}}
_SIG = os.environ.get("DIT_FUSE_SIGMOID", "rcp")
# Non-default values use the approximate `tl.exp`, so outputs may not be bitwise identical.
_EXP = os.environ.get("DIT_FUSE_EXP", "libdevice")
STATS["cfg"] = {"sigmoid": _SIG, "exp": _EXP}
_USE_LD = 1 if _EXP == "libdevice" else 0


@triton.jit
def _expf(x, USE_LD: tl.constexpr):
    if USE_LD:
        return _ld.exp(x)
    else:
        return tl.exp(x)


@triton.jit
def _sigmoidf(x, USE_LD: tl.constexpr):
    # Follows ATen (UnaryOpsKernel.cu, float path), using IEEE division.
    e = _expf(-x, USE_LD)
    return _ld.div_rn(1.0, 1.0 + e)


@triton.jit
def _ada_tail_kernel(AN, X1, X2, OUT, n_elem, BLOCK: tl.constexpr, USE_LD: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)  # Use int64 offsets so indexing stays correct past 2**31 elements.
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    an = tl.load(AN + offs, mask=m, other=0.0)
    x1 = tl.load(X1 + offs, mask=m, other=0.0)
    x2 = tl.load(X2 + offs, mask=m, other=0.0)
    sg = _sigmoidf(x1, USE_LD)
    t = sg * an  # Rounded before the add because FMA is disabled at launch.
    out = t + x2
    tl.store(OUT + offs, out, mask=m)


@triton.jit
def _res_gate_kernel(GL, X, RES, OUT, n_elem, BLOCK: tl.constexpr, USE_LD: tl.constexpr, HAS_RES: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    gl = tl.load(GL + offs, mask=m, other=0.0)
    x = tl.load(X + offs, mask=m, other=0.0)
    sg = _sigmoidf(gl, USE_LD)
    t = sg * x
    if HAS_RES:
        r = tl.load(RES + offs, mask=m, other=0.0)
        t = t + r
    tl.store(OUT + offs, t, mask=m)


@triton.jit
def _swiglu_kernel(X, Y, OUT, n_elem, BLOCK: tl.constexpr, USE_LD: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    x = tl.load(X + offs, mask=m, other=0.0)
    y = tl.load(Y + offs, mask=m, other=0.0)
    # Follows ATen silu (ActivationSiluKernel.cu, float), computing x / (1 + exp(-x)).
    e = _expf(-x, USE_LD)
    s = _ld.div_rn(x, 1.0 + e)
    out = s * y
    tl.store(OUT + offs, out, mask=m)


@triton.jit
def _attn_gate_kernel(O, G, OUT, N, HC, C, s_oh, s_on, BLOCK: tl.constexpr, USE_LD: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N * HC
    n = offs // HC
    j = offs % HC
    h = j // C
    c = j % C
    g = tl.load(G + offs, mask=m, other=0.0)
    o = tl.load(O + h * s_oh + n * s_on + c, mask=m, other=0.0)
    sg = _sigmoidf(g, USE_LD)
    out = o * sg
    tl.store(OUT + offs, out, mask=m)


_BLOCK = 1024


def _flat(*ts):
    for t in ts:
        assert t.dtype == torch.float32 and t.is_contiguous(), (t.dtype, t.shape, t.stride())


def ada_tail(a_n: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
    """Return sigmoid(x1) * a_n + x2, the AdaptiveLayerNorm tail."""
    _flat(a_n, x1, x2)
    assert a_n.shape == x1.shape == x2.shape
    out = torch.empty_like(a_n)
    n = a_n.numel()
    _ada_tail_kernel[(triton.cdiv(n, _BLOCK),)](
        a_n, x1, x2, out, n, BLOCK=_BLOCK, USE_LD=_USE_LD, num_warps=4, enable_fp_fusion=False
    )
    STATS["calls"]["ada"] += 1
    return out


def res_gate(gl: torch.Tensor, x: torch.Tensor, res: torch.Tensor | None, _kind: str = "res") -> torch.Tensor:
    """Return sigmoid(gl) * x, plus res if given."""
    _flat(gl, x)
    assert gl.shape == x.shape
    if res is not None:
        _flat(res)
        assert res.shape == x.shape
    out = torch.empty_like(x)
    n = x.numel()
    _res_gate_kernel[(triton.cdiv(n, _BLOCK),)](
        gl,
        x,
        res if res is not None else x,
        out,
        n,
        BLOCK=_BLOCK,
        USE_LD=_USE_LD,
        HAS_RES=res is not None,
        num_warps=4,
        enable_fp_fusion=False,
    )
    STATS["calls"][_kind] += 1
    return out


def swiglu(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _flat(x, y)
    assert x.shape == y.shape
    out = torch.empty_like(x)
    n = x.numel()
    _swiglu_kernel[(triton.cdiv(n, _BLOCK),)](
        x, y, out, n, BLOCK=_BLOCK, USE_LD=_USE_LD, num_warps=4, enable_fp_fusion=False
    )
    STATS["calls"]["swiglu"] += 1
    return out


def attn_gate(o: torch.Tensor, g_logits: torch.Tensor) -> torch.Tensor:
    """Gate `o` [..., H, N, C] by sigmoid(g_logits) and merge heads into [..., N, H*C]."""
    H, N, C = o.shape[-3], o.shape[-2], o.shape[-1]
    lead = o.shape[:-3]
    assert (
        g_logits.shape[-1] == H * C
        and g_logits.shape[-2] == N
        and g_logits.dtype == torch.float32
        and o.dtype == torch.float32
    )
    o3 = o.reshape(-1, H, N, C)
    g2 = g_logits.reshape(-1, N, H * C)
    assert o3.shape[0] == g2.shape[0]
    if not g2.is_contiguous():
        g2 = g2.contiguous()
    out = torch.empty_like(g2)
    n = N * H * C
    for b in range(o3.shape[0]):
        ob = o3[b]
        assert ob.stride(-1) == 1
        _attn_gate_kernel[(triton.cdiv(n, _BLOCK),)](
            ob, g2[b], out[b], N, H * C, C, ob.stride(0), ob.stride(1),
            BLOCK=_BLOCK,
            USE_LD=_USE_LD,
            num_warps=4,
            enable_fp_fusion=False,
        )
    STATS["calls"]["gate"] += 1
    return out.reshape(*lead, N, H * C) if lead else out.reshape(N, H * C) if o.dim() == 3 else out

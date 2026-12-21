"""Fused in-place mask and sigmoid gating for the pair stack.

Intermediates are rounded to the input dtype, as upstream does. The `full` form computes ATen's
sigmoid in the kernel, using libdevice exp as ATen does. The `muls` form fuses only the
multiplications.
"""

from __future__ import annotations

COUNTS = {"calls": 0, "fused": 0, "generic": 0}
FORM = "full"
BLOCK = 2048
_STATE = {"full": None, "muls": None, "on": False}
_BOUND = {"torch": None}


def take() -> dict:
    out = dict(COUNTS)
    for k in COUNTS:
        COUNTS[k] = 0
    return out


def _kernels():
    if _STATE["full"] is not None:
        return _STATE
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _gate_full(X, G, M, n, C, HAS_MASK: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        ok = offs < n
        x = tl.load(X + offs, mask=ok, other=0.0).to(tl.float32)
        if HAS_MASK:
            m = tl.load(M + offs // C, mask=ok, other=0.0).to(tl.float32)
            x = (x * m).to(X.dtype.element_ty).to(tl.float32)
        g = tl.load(G + offs, mask=ok, other=0.0).to(tl.float32)
        one = 1.0
        s = one / (one + libdevice.exp(-g))
        s = s.to(G.dtype.element_ty).to(tl.float32)
        y = (x * s).to(X.dtype.element_ty)
        tl.store(X + offs, y, mask=ok)

    @triton.jit
    def _gate_muls(X, S, M, n, C, HAS_MASK: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
        ok = offs < n
        x = tl.load(X + offs, mask=ok, other=0.0).to(tl.float32)
        if HAS_MASK:
            m = tl.load(M + offs // C, mask=ok, other=0.0).to(tl.float32)
            x = (x * m).to(X.dtype.element_ty).to(tl.float32)
        s = tl.load(S + offs, mask=ok, other=0.0).to(tl.float32)
        y = (x * s).to(X.dtype.element_ty)
        tl.store(X + offs, y, mask=ok)

    _STATE["full"], _STATE["muls"] = _gate_full, _gate_muls
    return _STATE


def eligible(x, gate, mask) -> bool:
    torch = _BOUND["torch"]
    if not (
        _STATE["on"]
        and x.is_cuda
        and x.is_contiguous()
        and gate.is_contiguous()
        and x.shape == gate.shape
        and x.dtype in (torch.bfloat16, torch.float16)
        and gate.dtype == x.dtype
    ):
        return False
    if mask is not None and (
        tuple(mask.shape) != tuple(x.shape[:-1])
        or not mask.is_contiguous()
        or not mask.is_cuda
        or mask.dtype not in (torch.float32, x.dtype)
    ):
        return False
    return True


def gated_(x, gate, mask=None, form=None):
    """Fuse `x *= mask[..., None]` and `x *= torch.sigmoid(gate)` in place.

    The caller must check `eligible` first.
    """
    import triton

    torch = _BOUND["torch"]
    k = _kernels()
    n = x.numel()
    C = x.shape[-1]
    grid = (triton.cdiv(n, BLOCK),)
    form = form or FORM
    if form == "full":
        k["full"][grid](
            x, gate, mask if mask is not None else x, n, C, HAS_MASK=mask is not None, BLOCK=BLOCK, num_warps=4
        )
    else:
        s = torch.sigmoid(gate)
        k["muls"][grid](
            x, s, mask if mask is not None else x, n, C, HAS_MASK=mask is not None, BLOCK=BLOCK, num_warps=4
        )
    return x


def mask_gate_(x, gate, mask=None):
    """Apply the mask and sigmoid gate in place, fused when eligible."""
    torch = _BOUND["torch"] or _bind()["torch"]
    COUNTS["calls"] += 1
    if _STATE["on"] and eligible(x, gate, mask):
        try:
            gated_(x, gate, mask)
            COUNTS["fused"] += 1
            return x
        except Exception as e:  # noqa: BLE001 - The kernel didn't launch, so x is unchanged.
            _STATE.update(on=False, dead=repr(e)[:300])
    COUNTS["generic"] += 1
    if mask is not None:
        x *= mask[..., None]
    x *= torch.sigmoid(gate)
    return x


def _bind():
    if _BOUND["torch"] is None:
        import torch

        _BOUND["torch"] = torch
    return _BOUND


def install(model) -> dict:
    """Enable fusion if the `tri_layout` or `attn_layout` forward is installed."""
    _bind()
    import importlib

    hosts = []
    try:
        tm = importlib.import_module("xfold.nn.triangle_multiplication").TriangleMultiplication
        if getattr(tm, "_tri_layout", None):
            hosts.append("tri_layout")
    except Exception:  # noqa: BLE001
        pass
    try:
        ga = importlib.import_module("xfold.nn.attention").GridSelfAttention
        if getattr(ga, "_attn_layout", None) is True:
            hosts.append("attn_layout")
    except Exception:  # noqa: BLE001
        pass
    already = _STATE["on"]
    _STATE["on"] = bool(hosts)
    return {
        "installed": bool(hosts),
        "already": already,
        "form": FORM,
        "hosts": hosts,
        "reason": None if hosts else "no_host_forward(tri_layout_and_attn_layout_absent)",
    }

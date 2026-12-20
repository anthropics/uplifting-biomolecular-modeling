"""Patch OpenFold3's SwiGLU transition to use opt_core's transition kernel in `exact` mode.

The transition follows AF3 Algorithm 11. With Triton and GPU inputs, OpenFold3 0.4.1 uses
`LigerSiLUMulFunction` from `openfold3/core/kernels/triton/swiglu.py`, which computes
`c = silu(a.to(fp32)) * b` stored bf16 with a single rounding. The kernel's `v1:liger` variant
carries that device function. The plain `v1` variant matches OpenFold3 0.5.0's `swish(a) * b`
instead, which rounds twice.

A kernel row — `v1:liger` = kernels/fpf_transition fed the module's own LayerNorm output: a|b one
bf16 MMA chain over K = c with fp32 accumulation rounded to bf16 (the cuBLAS bf16 GEMM's bits), h in
the form above, out accumulated over ascending hidden chunks (cuBLAS's K order); listed bitwise
against the statement on the stacks and from the token counts the table lists — is launched through
`transition(x, W, word='exact', x_ln=…, form=FORM)`.
"""

from __future__ import annotations

import math
import os
import sys
import threading
from typing import Any, Dict

PREFIX = "[openfold3-opt/transition_exact]"
WORD = "exact"
FORM = "liger"
STATE: Dict[str, Any] = {
    "installed": False, "state": "off", "reason": None, "served": 0, "fallback": 0, "reasons": {}, "widths": {},
    "rows": {}, "cells": {}, "first": None, "word": WORD, "form": FORM, "core": None, "vouch": None,
}
_LOCK = threading.Lock()
_PACKS: Dict[int, Any] = {}  # id(module) -> (packed weights, device, weight versions)
release = _PACKS.clear
# Cached fallback reason, or None to use the kernel. Strings, not exceptions, so tracebacks don't keep tensors alive.
_WINNERS: Dict[Any, Any] = {}
_MISS = object()


def _log(msg: str) -> None:
    print(f"{PREFIX} {msg}", file=sys.stderr, flush=True)


class Fallback(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _count(reason: str) -> None:
    with _LOCK:
        STATE["fallback"] += 1
        STATE["reasons"][reason] = STATE["reasons"].get(reason, 0) + 1


def _autocast_bf16(torch) -> bool:
    if hasattr(torch, "get_autocast_dtype"):  # torch >= 2.4
        return torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") is torch.bfloat16
    return torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() is torch.bfloat16


def _eligible(module, x):
    """Return (C, hidden) if the kernel may handle this call, else raise Fallback."""
    import torch

    if module.training:
        raise Fallback("training")
    if not (torch.is_tensor(x) and x.is_cuda):
        raise Fallback("cpu")
    if x.dtype is torch.bfloat16:
        pass
    elif x.dtype is torch.float32 and _autocast_bf16(torch):
        pass  # Under bf16 autocast, the module's Linear would also cast the LayerNorm output to bf16.
    else:
        raise Fallback(f"dtype:{str(x.dtype).replace('torch.', '')}")
    sw = getattr(module, "swiglu", None)
    lins = (getattr(sw, "linear_a", None), getattr(sw, "linear_b", None), getattr(module, "linear_out", None))
    if any(l is None or getattr(l, "weight", None) is None for l in lins):
        raise Fallback("module-variant")
    if any(getattr(l, "bias", None) is not None for l in lins):
        raise Fallback("bias")
    if any(getattr(l, "precision", None) is not None for l in lins):
        raise Fallback("precision")
    C = int(x.shape[-1])
    NH = int(lins[0].weight.shape[0])
    if lins[1].weight.shape[0] != NH or tuple(lins[2].weight.shape) != (C, NH) or lins[0].weight.shape[1] != C:
        raise Fallback("module-variant")
    return C, NH


def _packed(module, device):
    import torch
    from opt_core.kernels import transition as TP

    wa, wb, wo = module.swiglu.linear_a.weight, module.swiglu.linear_b.weight, module.linear_out.weight
    ver = (wa.data_ptr(), wb.data_ptr(), wo.data_ptr(), wa._version, wb._version, wo._version)
    hit = _PACKS.get(id(module))
    if hit is not None and hit[1] == str(device) and hit[2] == ver:
        return hit[0]
    ln = module.layer_norm
    with torch.no_grad():
        W = TP.pack(
            w_a=wa.detach(),
            w_b=wb.detach(),
            w_o=wo.detach(),
            ln_w=(ln.weight.detach() if getattr(ln, "weight", None) is not None else None),
            ln_b=(ln.bias.detach() if getattr(ln, "bias", None) is not None else None),
            eps=float(getattr(ln, "eps", 1e-5)),
            device=device,
        )
    _PACKS[id(module)] = (W, str(device), ver)
    return W


def _winner(TP, C: int, NH: int, n: int, device, timing: str, capture: bool) -> None:
    """Raise Fallback unless `exact` mode selects a custom kernel for this shape."""
    key = (C, NH, n, str(device), timing, capture)
    v = _WINNERS.get(key, _MISS)
    if v is _MISS:
        try:
            sel = TP.select(
                WORD,
                c=C,
                hidden=NH,
                n_tokens=n,
                dtype="bf16",
                family="pair",
                device=device,
                ln_given=True,
                form=FORM,
                timing=timing,
                capture=capture,
            )
        except TP.Refusal as r:
            v = "exact:" + str(getattr(r, "kind", None) or r).split(" ")[0]
        else:
            row = getattr(sel, "row", None)
            if row in getattr(TP, "STOCK_ROWS", ("torch_swiglu", "engine_module", "compile")):
                v = f"exact_winner:{row}:c{C}"
            else:
                v = None
                STATE["vouch"] = str(getattr(sel, "stack", None) or "none")
        _WINNERS[key] = v
    if v is not None:
        raise Fallback(v)


def fused_update(module, x):
    """Compute the unmasked transition update, or raise Fallback."""
    import torch
    from opt_core.kernels import transition as TP

    if "failed" in STATE:
        raise Fallback(STATE["failed"])
    C, NH = _eligible(module, x)
    M = x.numel() // C
    if M < 1:
        raise Fallback("rows:0")
    n = max(1, math.isqrt(M))  # Token count N of an N x N pair layout.
    capture = bool(torch.cuda.is_current_stream_capturing())
    timing = "graph" if capture else "eager"
    _winner(TP, C, NH, n, x.device, timing, capture)
    xl = module.layer_norm(x)
    y_ln = xl if xl.dtype is torch.bfloat16 else xl.to(torch.bfloat16)
    if not y_ln.is_contiguous():
        y_ln = y_ln.contiguous()
    W = _packed(module, x.device)
    try:
        u, sel = TP.transition(
            y_ln, W, word=WORD, x_ln=y_ln, n_tokens=n, family="pair", timing=timing, capture=capture, form=FORM
        )
    except TP.Refusal as r:
        raise Fallback("exact:" + str(getattr(r, "kind", None) or r).split(" ")[0]) from None
    except Exception as e:  # noqa: BLE001
        from opt_core.oom import is_oom

        if is_oom(e):
            raise
        # Don't re-raise the error: OpenFold3's chunk tuner would treat it as OOM and change results.
        _log(f"WARNING: the kernel failed ({e!r}). Falling back to the original transition code.")
        STATE["failed"] = f"error:{type(e).__name__}"
        raise Fallback(STATE["failed"]) from None
    if STATE["first"] is None:
        STATE["first"] = f"{tuple(x.shape)}:{str(x.dtype).replace('torch.', '')}"
    with _LOCK:
        STATE["served"] += 1
        STATE["widths"][f"c{C}"] = STATE["widths"].get(f"c{C}", 0) + 1
        arm = (getattr(sel, "row", None) or "?") + ((":" + sel.variant) if getattr(sel, "variant", None) else "")
        STATE["rows"][arm] = STATE["rows"].get(arm, 0) + 1
        ck = getattr(sel, "cell_key", None)
        if ck:
            STATE["cells"][str(ck)] = STATE["cells"].get(str(ck), 0) + 1
    want = tuple(x.shape[:-1]) + (C,)
    return u if tuple(u.shape) == want else u.view(want)


def install(transition_module) -> Dict[str, Any]:
    """Patch `SwiGLUTransition._transition` class-wide to use the transition kernel.

    Unsupported calls fall back to the original method. Idempotent.
    """
    cls = getattr(transition_module, "SwiGLUTransition", None)
    if cls is None or not hasattr(cls, "_transition"):
        STATE.update(state="refused", reason="no-SwiGLUTransition._transition")
        _log(
            f"{transition_module.__name__} has no SwiGLUTransition._transition. Falling back to the "
            "original transition code."
        )
        return STATE
    if getattr(cls._transition, "_of3_transition_exact", False):
        return STATE
    try:
        from opt_core.kernels import transition as TP  # noqa: F401
        import opt_core

        STATE["core"] = getattr(opt_core, "__version__", "?")
        if FORM not in getattr(TP, "FORMS", ()):
            raise ImportError(f"form {FORM} not in kernels.transition.FORMS")
    except Exception as e:
        STATE.update(state="refused", reason=f"no-provider:{type(e).__name__}")
        _log(
            f"opt_core.kernels.transition is unavailable ({type(e).__name__}: {e}). Falling back to the "
            "original transition code."
        )
        return STATE
    stock = cls._transition

    def _transition(self, x, mask):
        if STATE["state"] != "on":
            return stock(self, x, mask)
        try:
            u = fused_update(self, x)
        except Fallback as f:
            _count(f.reason)
            return stock(self, x, mask)
        return u * mask

    _transition._of3_transition_exact = True
    _transition.__wrapped__ = stock
    cls._transition = _transition
    STATE.update(installed=True, state="on", reason=None)
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            f"installed: SwiGLUTransition._transition uses the opt_core {STATE['core']} transition kernels in {WORD} "
            f"mode (form {FORM}). Unsupported shapes and fp32 calls use the original code."
        )
    return STATE


def census() -> str:
    rs = "".join(f" fallback:{k}={v}" for k, v in sorted(STATE["reasons"].items()))
    rows = ",".join(f"{k}:{v}" for k, v in sorted(STATE["rows"].items())) or "none"
    cells = ",".join(f"{k}:{v}" for k, v in sorted(STATE["cells"].items())) or "none"
    widths = ",".join(f"{k}:{v}" for k, v in sorted(STATE["widths"].items())) or "none"
    return (
        f" word={WORD} form={FORM} core={STATE['core']} vouch={STATE.get('vouch') or 'none'} served={STATE['served']} "
        f"fallback={STATE['fallback']}{rs} rows={rows} cells={cells} widths={widths} first={STATE['first'] or 'none'}"
    )

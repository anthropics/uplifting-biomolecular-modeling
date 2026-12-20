"""Fused inference path for ESMFold2's d=256, hidden=1024 Transition modules.

Unsupported calls fall back to Transition.forward and are counted in `STATS`.
"""

import collections
import sys
import time
import types

import torch
import transformers.models.esmfold2.modeling_esmfold2_common as C

import ef2_pair_v2 as P

VERSION = "xte.2.0"
LEVERS = ("xte",)
XTE_C, XTE_HIDDEN = 256, 1024
FUSED_EPS = 1e-5  # Must match the LayerNorm eps in upstream's fused kernel.
UPSTREAM_SOURCES = (("transformers.models.esmfold2.modeling_esmfold2_common", "Transition.forward"),)
STATS = collections.Counter()
_STATE = {"on": False, "refusal": None, "modules": 0, "patched": [], "install_s": None}
_BF16 = torch.bfloat16


class XteUnavailable(RuntimeError):
    """Raised by install(strict=True) when no module is eligible."""


def _slug(s):
    return str(s).replace(" ", "_").replace("=", ":")[:96]


def _autocast_bf16():
    return torch.is_autocast_enabled() and torch.get_autocast_gpu_dtype() == _BF16


def eligible_modules(model):
    """Return [(name, module)] for Transition modules the fused kernel supports."""
    out = []
    for name, m in model.named_modules():
        if not isinstance(m, C.Transition):
            continue
        norm, ffn = getattr(m, "norm", None), getattr(m, "ffn", None)
        if (
            norm is None
            or ffn is None
            or tuple(norm.normalized_shape) != (XTE_C,)
            or norm.weight is None
            or norm.bias is None
        ):
            continue
        if (
            abs(float(norm.eps) - FUSED_EPS) > 0.0
            or int(getattr(ffn, "hidden_features", 0)) != XTE_HIDDEN
            or getattr(m, "_fused_swiglu", None) is None
        ):
            continue
        if (
            tuple(ffn.w12.weight.shape) != (2 * XTE_HIDDEN, XTE_C)
            or tuple(ffn.w3.weight.shape) != (XTE_C, XTE_HIDDEN)
            or ffn.w12.bias is not None
            or ffn.w3.bias is not None
        ):
            continue
        out.append((name, m))
    return out


def _xte_forward(self, x):
    """Run the fused kernel when possible, else the class's current forward."""
    if not (
        _STATE["on"]
        and x.is_cuda
        and x.dtype == _BF16
        and x.dim() >= 2
        and x.shape[-1] == XTE_C
        and x.numel() > 0
        and not torch.is_grad_enabled()
        and self._can_use_fused_path(x)
        and (self._chunk_size is None or x.shape[1] <= self._chunk_size)
        and _autocast_bf16()
    ):
        STATS["xte_fallthrough"] += 1
        return C.Transition.forward(self, x)
    y = P.serve(self, x, residual=True, kind="xte")
    if y is None:
        STATS["xte_fallthrough"] += 1
        return C.Transition.forward(self, x)
    STATS["xte_calls"] += 1
    return y


def install(model, xte=True, strict=False):
    """Patch eligible Transition modules to use the fused kernel.

    Idempotent.
    """
    import ef2_srcguard

    ef2_srcguard.check("xte", keys=UPSTREAM_SOURCES)
    t0 = time.time()
    if not xte:
        return describe()
    mods = [(n, m) for n, m in eligible_modules(model) if m.ffn.w12.weight.is_cuda and m not in _STATE["patched"]]
    if _STATE["on"] and not mods:
        return describe()
    P._face()
    P.bound_word()
    if not mods:
        _STATE["on"] = False
        _STATE["refusal"] = "no_eligible_module"
        print(
            f"[ef2_xte] xte optimization unavailable: {_STATE['refusal']}. Falling back to the "
            "original trunk Transition.",
            file=sys.stderr,
            flush=True,
        )
        if strict:
            raise XteUnavailable(_STATE["refusal"])
        return describe()
    with torch.no_grad():
        for _name, m in mods:  # Pack weights eagerly, before any graph capture.
            P._pack(m)
            m.forward = types.MethodType(_xte_forward, m)
            _STATE["patched"].append(m)
    _STATE["modules"] = len(mods)
    _STATE["on"] = True
    _STATE["refusal"] = None
    _STATE["install_s"] = round(time.time() - t0, 2)
    return describe()


def uninstall(model=None):
    for m in _STATE["patched"]:
        try:
            del m.forward
        except AttributeError:
            pass
    _STATE["patched"] = []
    _STATE["on"] = False
    _STATE["modules"] = 0
    return describe()


def levers_on():
    return {"xte": bool(_STATE["on"])}


def refusal():
    return _STATE["refusal"]


def stats():
    out = {k: int(STATS.get(k, 0)) for k in ("xte_calls", "xte_fallthrough")}
    out["xte_modules"] = int(_STATE.get("modules") or 0)
    return out


def evidence():
    ev = dict(P.bind_words())
    ev["modules"] = int(_STATE.get("modules") or 0)
    return ev


def describe():
    return {
        "version": VERSION,
        "levers": levers_on(),
        "refusal": _STATE["refusal"],
        "word": P.bound_word() if P._STATE.get("word") else None,
        "core": P._STATE.get("core"),
        "modules": int(_STATE.get("modules") or 0),
        "install_s": _STATE["install_s"],
        "stats": stats(),
    }

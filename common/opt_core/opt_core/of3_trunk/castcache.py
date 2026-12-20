"""Cache bf16 copies of fp32 weights for upstream's `Linear` and `LayerNorm`.

Upstream's bf16 branch casts weight and bias on every call, as in
core/model/primitives/{linear,normalization}.py. Reusing the cached copies, with autocast disabled
as upstream does, gives bit-identical outputs. Copies are recast when the weights are moved.
"""

from __future__ import annotations

import atexit
import inspect
import os
import sys
from typing import Any, Dict, Optional

from ..of3_scripts import CALL

PREFIX = "[opt_core/of3_trunk.castcache]"
ENV: Optional[str] = None
VALUES = ("1",)
M_LINEAR: Optional[str] = None
M_NORM: Optional[str] = None
CONFIGURABLE = ("PREFIX", "ENV", "M_LINEAR", "M_NORM")
ATTR = "_of3opt_cast16"  # Per-module cache: (key, weight16, bias16, nbytes).

# The lines of upstream's source that this optimization restates.
LINEAR_SOURCE = (
    "if d is torch.bfloat16 and not deepspeed_is_initialized:",
    "bias = self.bias.to(dtype=d) if self.bias is not None else None",
    "return nn.functional.linear(input, self.weight.to(dtype=d), bias)",
    "if self.precision is not None:",
)
NORM_SOURCE = (
    "if d is torch.bfloat16 and not deepspeed_is_initialized:",
    "weight = self.weight.to(dtype=d) if self.weight is not None else None",
    "bias = self.bias.to(dtype=d) if self.bias is not None else None",
    "normalized_shape=self.c_in,",
    "eps=self.eps,",
)


def configure(**kw) -> None:
    """Override module settings before install. Unknown names raise KeyError."""
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


STATE: Dict[str, Any] = {
    "installed": False,
    "state": "off",
    "reason": "",
    "modules": 0,
    "bytes": 0,
    "refresh": 0,
    "served": 0,
    "patched": [],
    "skipped": [],
}


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def serving() -> bool:
    return STATE["state"] == "on"


def _tkey(t) -> tuple:
    """Return a cache key for a tensor.

    Inference tensors have no version counter, so in-place edits don't change their key.
    """
    try:
        v = None if t.is_inference() else t._version
    except Exception as e:  # noqa: BLE001
        from ..oom import is_oom

        if is_oom(e):
            raise
        v = None
    return (t.data_ptr(), v, tuple(t.shape), t.dtype, str(t.device))


def cached16(m, dtype):
    """Return (weight16, bias16) for module `m` in `dtype`, recast when the weights change."""
    w, b = getattr(m, "weight", None), getattr(m, "bias", None)
    key = (dtype, None if w is None else _tkey(w), None if b is None else _tkey(b))
    ent = m.__dict__.get(ATTR)
    if ent is not None and ent[0] == key and CALL.fused:
        return ent[1], ent[2]
    w16 = None if w is None else w.to(dtype=dtype)
    b16 = None if b is None else b.to(dtype=dtype)
    if not CALL.fused or w16 is not None and w16.is_cuda and sys.modules["torch"].cuda.is_current_stream_capturing():
        return w16, b16
    nb = sum(t.numel() * t.element_size() for t in (w16, b16) if t is not None)
    if ent is not None:
        STATE["bytes"] -= ent[3]
        STATE["refresh"] += 1
    else:
        STATE["modules"] += 1
    STATE["bytes"] += nb
    m.__dict__[ATTR] = (key, w16, b16, nb)
    return w16, b16


def _verify(fn, want, what) -> Optional[str]:
    try:
        src = inspect.getsource(fn)
    except Exception as e:  # noqa: BLE001
        from ..oom import is_oom

        if is_oom(e):
            raise
        return f"{what}: source unreadable ({type(e).__name__})"
    missing = [w for w in want if w not in src]
    return f"{what} does not match the expected source (missing {missing})" if missing else None


def _make_linear(orig, L):
    import torch
    import torch.nn.functional as F

    def forward(self, input):
        if (
            self.precision is None
            and input.dtype is torch.bfloat16
            and not (L.deepspeed_is_installed and L.deepspeed.comm.comm.is_initialized())
        ):
            w16, b16 = cached16(self, torch.bfloat16)
            STATE["served"] += 1
            with torch.amp.autocast("cuda", enabled=False):
                return F.linear(input, w16, b16)
        return orig(self, input)

    forward.__wrapped__ = orig
    forward._of3opt_castcache = True
    return forward


def _make_layernorm(orig, N):
    import torch
    import torch.nn.functional as F

    def forward(self, x):
        if x.dtype is torch.bfloat16 and not (N.deepspeed_is_installed and N.deepspeed.comm.comm.is_initialized()):
            w16, b16 = cached16(self, torch.bfloat16)
            STATE["served"] += 1
            with torch.amp.autocast("cuda", enabled=False):
                return F.layer_norm(input=x, normalized_shape=self.c_in, weight=w16, bias=b16, eps=self.eps)
        return orig(self, x)

    forward.__wrapped__ = orig
    forward._of3opt_castcache = True
    return forward


def census_line() -> str:
    skipped = ",".join(STATE["skipped"]) or "none"
    return (
        f"{PREFIX} LEVER name=castcache state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" primitives={','.join(p.split('.')[0].lower() for p in STATE['patched']) or 'none'} skipped={skipped} "
        f"modules={STATE['modules']} mib={STATE['bytes'] / 2**20:.1f} refresh={STATE['refresh']} "
        f"served={STATE['served']}"
    )


def install(environ=None) -> dict:
    """Patch whichever of `Linear.forward` and `LayerNorm.forward` has the expected source.

    Idempotent.
    """
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not (M_LINEAR and M_NORM):
        raise RuntimeError(
            f"{PREFIX} is not configured: the kit adapter must call configure(M_LINEAR=, M_NORM=) before install"
        )
    import importlib

    L = importlib.import_module(M_LINEAR)
    N = importlib.import_module(M_NORM)
    lin, ln = L.Linear.forward, N.LayerNorm.forward
    why_lin, why_ln = _verify(lin, LINEAR_SOURCE, "Linear.forward"), _verify(ln, NORM_SOURCE, "LayerNorm.forward")
    if why_lin and why_ln:
        STATE.update(installed=True, state="refused", reason="statements_differ")
        _log(f"{why_lin}. {why_ln}. Falling back to the original Linear and LayerNorm.")
        atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
        return STATE
    if why_lin:
        STATE["skipped"].append("linear:statement_differs")
        _log(f"Skipping the Linear optimization: {why_lin}. Using the original Linear.")
    elif not getattr(lin, "_of3opt_castcache", False):
        L.Linear.forward = _make_linear(lin, L)
        STATE["patched"].append("Linear.forward")
    if why_ln:
        STATE["skipped"].append("layernorm:statement_differs")
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _log(f"Skipping the LayerNorm optimization: {why_ln}. Using the original LayerNorm.")
    elif not getattr(ln, "_of3opt_castcache", False):
        N.LayerNorm.forward = _make_layernorm(ln, N)
        STATE["patched"].append("LayerNorm.forward")
    STATE.update(installed=True, state="on")
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log("installed: cached bf16 weight copies enabled for %s" % " / ".join(STATE["patched"]))
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE

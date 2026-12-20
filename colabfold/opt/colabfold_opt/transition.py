"""Fuse AlphaFold's `Transition` module (`alphafold/model/modules.py`) into a Pallas kernel.

Used in modes `fast` and `big` on a single GPU. The kernel's results differ slightly from
upstream's. Calls where no kernel applies or XLA is faster fall back to upstream's chunked code,
byte for byte.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, Dict, Optional, Tuple

NAME = "TRANSITION"
STRATEGY = "LOCAL.fused_transition"
MODULES = "alphafold.model.modules"
CLASS = "Transition"
MARKER = "_transition_served"
PROVIDER = "opt_core.kernels.pallas"
SERVE = PROVIDER + ".serve"
IMPL = SERVE + ":transition"
OP, FORM, ACTIVATION, DIRECTION = "transition", "af2", "relu", "fwd"
STOCK_ROW = "xla"  # opt_core's name for the unmodified XLA implementation.
WORDS = {"fast": "fast", "big": "big"}
CELL_STOCK = "cell_stock"
NO_CELL = "no_cell"
SHAPE = "shape"
DTYPE = "dtype"
N_GPU_REASON = "n_gpu>1"
PARAM_SCOPES = ("input_layer_norm", "transition1", "transition2")

_STATE: Dict[str, Any] = {
    "enabled": False, "calls": 0, "fallbacks": 0, "fallback_by": "none", "word": None, "rows": "none", "served": 0,
    "cells": "none", "shapes": "none", "precision": "none", "cc": None, "core": None, "jax": None,
}
_RESOLVED: Dict[Tuple, Tuple[Any, Optional[str]]] = {}  # (cc, dtype, C, factor, N) -> (selection, fallback reason).
_COUNTS: Dict[str, Any] = {"fallback_by": {}, "rows": {}, "cells": {}, "shapes": {}, "precision": set()}
_ORIG: Dict[str, Any] = {"cls": None, "modules": None}


class Refusal(RuntimeError):
    """Raised when this optimization cannot run here."""

    def __init__(self, kind: str, detail: str = ""):
        self.kind, self.detail = kind, detail
        super().__init__(f"{NAME}: {kind}" + (f" — {detail}" if detail else ""))


def _render(d: Dict) -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))) or "none"


def compute_capability() -> Optional[str]:
    """Return the first GPU's compute capability, or None if there is none."""
    try:
        import jax

        for d in jax.devices():
            cc = getattr(d, "compute_capability", None)
            if cc:
                return str(cc)
    except Exception:  # noqa: BLE001
        return None
    return None


def word_for(mode: Optional[str]) -> str:
    """Return the mode name to pass to opt_core."""
    w = WORDS.get(str(mode or "").strip().lower())
    if w is None:
        raise Refusal("no_word", f"this optimization requires mode fast or big, not {mode!r}")
    return w


def require() -> Dict[str, Any]:
    """Raise unless opt_core's kernel dispatcher is available and JAX uses the GPU."""
    try:
        import jax
    except Exception as e:  # noqa: BLE001
        raise Refusal("no_jax", f"could not import JAX ({type(e).__name__}: {e})") from None
    if jax.default_backend() != "gpu":
        raise Refusal("not_gpu_backend", f"these kernels need a GPU, but JAX is using the {jax.default_backend()!r} backend")
    try:
        S = importlib.import_module(SERVE)
        importlib.import_module(PROVIDER)
    except Exception as e:  # noqa: BLE001
        raise Refusal("core_face_missing", f"could not import {SERVE} ({type(e).__name__}: {e})") from None
    if not (callable(getattr(S, "transition", None)) and callable(getattr(S, "resolve", None))):
        raise Refusal("core_face_missing", f"the installed opt_core is too old ({SERVE} is missing transition() or resolve())")
    core = getattr(importlib.import_module("opt_core"), "__version__", None)
    return {"jax": jax.__version__, "backend": "gpu", "cc": compute_capability(), "core": core}


def _dtype_name(dt) -> str:
    return str(getattr(dt, "name", dt))


def _dtype_word(dt) -> str:
    return {"bfloat16": "bf16", "float32": "f32"}.get(_dtype_name(dt), _dtype_name(dt))


def _family(P, c: int, factor: int) -> str:
    try:
        return P.family(OP, form=FORM, c=int(c), factor=int(factor), activation=ACTIVATION)
    except Exception:  # noqa: BLE001
        return f"{FORM}_{ACTIVATION}_c{int(c)}_x{int(factor)}"


def site_word(shape: Tuple[int, ...], factor: int) -> str:
    """Return `pair_c{C}x{factor}` for square [N, N, C] inputs, else `msa_c{C}x{factor}`."""
    unit = "pair" if len(shape) == 3 and shape[0] == shape[1] else "msa"
    return f"{unit}_c{int(shape[-1])}x{int(factor)}"


def _eligible(act) -> Optional[str]:
    shape = tuple(int(x) for x in act.shape)
    if len(shape) != 3:
        return SHAPE
    if _dtype_name(act.dtype) not in ("bfloat16", "float32"):
        return DTYPE
    return None


def _resolve(S, P, cc: Optional[str], dt_word: str, c: int, factor: int, n: int):
    """Resolve and cache the kernel selection and fallback reason per shape and dtype."""
    key = (cc, dt_word, int(c), int(factor), int(n))
    if key in _RESOLVED:
        return _RESOLVED[key]
    sel, why = None, None
    try:
        sel = S.resolve(
            OP,
            _family(P, c, factor),
            dt_word,
            int(n),
            word=_STATE["word"],
            direction=DIRECTION,
            jax_line=_STATE.get("jax"),
            cc=cc,
        )
    except getattr(P, "Refusal", Exception) as e:
        why = str(getattr(e, "kind", None) or "refused")
    if sel is not None and str(getattr(sel, "row", STOCK_ROW)) == STOCK_ROW:
        why = CELL_STOCK if getattr(sel, "cell", None) else NO_CELL
    _RESOLVED[key] = (sel, why)
    return sel, why


def _count_fallback(reason: str) -> None:
    _STATE["fallbacks"] += 1
    fb = _COUNTS["fallback_by"]
    fb[reason] = fb.get(reason, 0) + 1
    _STATE["fallback_by"] = _render(fb)


def _count_class(site: str, sel) -> None:
    _COUNTS["rows"][site] = str(getattr(sel, "row", STOCK_ROW)) if sel is not None else STOCK_ROW
    _COUNTS["cells"][site] = str(getattr(sel, "cell_key", None) or "none") if sel is not None else "none"
    _STATE["rows"], _STATE["cells"] = _render(_COUNTS["rows"]), _render(_COUNTS["cells"])


def _count_served(site: str, n: int, dtype_name: str) -> None:
    _STATE["calls"] += 1
    _STATE["served"] += 1
    key = f"{site}@N{int(n)}"
    sh = _COUNTS["shapes"]
    sh[key] = sh.get(key, 0) + 1
    _STATE["shapes"] = _render(sh)
    _COUNTS["precision"].add("bf16" if dtype_name == "bfloat16" else ("f32" if dtype_name == "float32" else dtype_name))
    _STATE["precision"] = "+".join(sorted(_COUNTS["precision"]))


def _build(stock_cls, S, P):
    import haiku as hk

    def zeros(shape, dtype):
        import jax.numpy as jnp

        return jnp.zeros(shape, dtype)

    def ones(shape, dtype):
        import jax.numpy as jnp

        return jnp.ones(shape, dtype)

    class _Params(hk.Module):
        """Read a parameter under one of upstream's sub-module scopes."""

        def __call__(self, pname, shape, dtype, init):
            return hk.get_parameter(pname, shape, dtype, init=init)

    class Transition(stock_cls):
        def __call__(self, act, mask, is_training=True):
            reason = _eligible(act)
            sel = None
            if reason is None:
                C = int(act.shape[-1])
                factor = int(self.config.num_intermediate_factor)
                N = int(act.shape[-2])
                site = site_word(tuple(int(x) for x in act.shape), factor)
                sel, reason = _resolve(S, P, _STATE["cc"], _dtype_word(act.dtype), C, factor, N)
                _count_class(site, sel)
            if reason is not None:
                _count_fallback(reason)
                return super().__call__(act, mask, is_training=is_training)
            import jax.numpy as jnp

            f32, dt = jnp.float32, act.dtype
            F = int(C * factor)
            ln, t1, t2 = (_Params(name=s) for s in PARAM_SCOPES)
            params = {
                "ln_scale": ln("scale", (C,), f32, ones),
                "ln_offset": ln("offset", (C,), f32, zeros),
                "w1": t1("weights", (C, F), dt, zeros),
                "b1": t1("bias", (F,), dt, zeros),
                "w2": t2("weights", (F, C), dt, zeros),
                "b2": t2("bias", (C,), dt, zeros),
            }
            try:
                out = S.transition(
                    act,
                    params,
                    activation=ACTIVATION,
                    form=FORM,
                    word=_STATE["word"],
                    direction=DIRECTION,
                    n_tokens=N,
                    jax_line=_STATE.get("jax"),
                    cc=_STATE["cc"],
                    strict=True,
                    selection=sel,
                )
            except getattr(P, "Refusal", ()) as e:  # Fall back to upstream if the kernel rejects this call.
                _count_fallback(str(getattr(e, "kind", None) or "refused"))
                return super().__call__(act, mask, is_training=is_training)
            _count_served(site, N, _dtype_name(dt))
            return out.astype(dt)

    setattr(Transition, MARKER, True)
    Transition.__qualname__ = Transition.__name__ = CLASS
    return Transition


def enable(mode: Optional[str] = None, modules=None) -> Dict[str, Any]:
    """Check requirements and replace `modules.Transition` with the fused version."""
    word = word_for(mode)
    facts = require()
    P = importlib.import_module(PROVIDER)
    S = importlib.import_module(SERVE)
    m = modules if modules is not None else importlib.import_module(MODULES)
    cur = getattr(m, CLASS)
    _STATE["word"] = word
    _STATE["cc"] = facts.get("cc") if isinstance(facts, dict) else None
    _STATE["core"] = facts.get("core") if isinstance(facts, dict) else None
    _STATE["jax"] = facts.get("jax") if isinstance(facts, dict) else None
    if getattr(cur, MARKER, False):
        _STATE["enabled"] = True
        return dict(_STATE)
    setattr(m, CLASS, _build(cur, S, P))
    _ORIG.update(cls=cur, modules=m)
    _STATE["enabled"] = True
    return dict(_STATE)


def disable() -> None:
    m, cls = _ORIG["modules"], _ORIG["cls"]
    if m is not None and cls is not None:
        setattr(m, CLASS, cls)
    _STATE["enabled"] = False


def marker_present(modules=None) -> Optional[bool]:
    m = modules if modules is not None else sys.modules.get(MODULES)
    if m is None:
        return None
    return bool(getattr(getattr(m, CLASS, None), MARKER, False))


def reset_for_tests() -> None:
    disable()
    _STATE.update(
        enabled=False,
        calls=0,
        fallbacks=0,
        fallback_by="none",
        word=None,
        rows="none",
        served=0,
        cells="none",
        shapes="none",
        precision="none",
        cc=None,
        core=None,
        jax=None,
    )
    _COUNTS.update(fallback_by={}, rows={}, cells={}, shapes={}, precision=set())
    _ORIG.update(cls=None, modules=None)
    _RESOLVED.clear()

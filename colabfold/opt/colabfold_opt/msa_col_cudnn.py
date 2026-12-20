"""Send AlphaFold MSA column attention to the shared attention dispatcher.

Other attention calls, and calls that the dispatcher rejects, use the previously bound `Attention` class.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, Dict, Optional

from . import msa_attn as _msa

NAME = "MSA_COL_CUDNN"
MODULES = "alphafold.model.modules"
CLASS = "Attention"
MARKER = "_msa_col_cudnn"
MIN_CC = (8, 0)  # Minimum compute capability for cuDNN fused attention. Not used in this module.
N_GPU_REASON = "n_gpu>1"
_STATE: Dict[str, Any] = {
    "enabled": False,
    "word": "none",
    "served": "none",
    "cells": "none",
    "calls": 0,
    "fallbacks": 0,
    "fallback_by": "none",
    "shapes": "none",
    "precision": "none",
    "cc": None,
}
_COUNTS: Dict[str, Any] = {"served": {}, "cells": {}, "fallback_by": {}, "shapes": {}, "precision": set()}
_ORIG: Dict[str, Any] = {"cls": None, "modules": None}


class Refusal(RuntimeError):
    """Raised when this optimization can't be enabled, with `kind` naming the reason."""

    def __init__(self, kind: str, detail: str = ""):
        super().__init__(f"{NAME}: {kind} — {detail}" if detail else f"{NAME}: {kind}")
        self.kind = kind
        self.detail = detail


def _cc_tuple(cc) -> Optional[tuple]:
    try:
        major, _, minor = str(cc).partition(".")
        return (int(major), int(minor or 0))
    except (TypeError, ValueError):
        return None


def compute_capability() -> Optional[str]:
    return _msa.compute_capability()


def _dtype_word(dt) -> str:
    s = str(getattr(dt, "name", dt))
    return {"bfloat16": "bf16", "float16": "f16", "float32": "f32"}.get(s, s)


def require() -> Dict[str, Any]:
    """Check that JAX uses the GPU backend and the dispatcher is importable."""
    try:
        import jax  # noqa: WPS433
    except Exception as e:  # noqa: BLE001
        raise Refusal("no_jax", repr(e)) from None
    if jax.default_backend() != "gpu":
        raise Refusal("not_gpu_backend", f"these kernels need a GPU, but JAX is using the {jax.default_backend()!r} backend")
    try:
        _msa.face()
        _msa.provider()
    except Exception as e:  # noqa: BLE001
        raise Refusal("no_provider_face", f"could not import {_msa.FACE} ({type(e).__name__}: {e})") from None
    return {"jax": jax.__version__, "backend": "gpu", "cc": compute_capability()}


def _build(wrapped_cls):
    class Attention(wrapped_cls):  # noqa: D401  # Keep upstream's class name so Haiku parameter scopes are unchanged.
        def __call__(self, q_data, m_data, *args, **kwargs):
            nonbatched_bias = kwargs.get("nonbatched_bias", args[1] if len(args) > 1 else None)
            bias = args[0] if args else kwargs.get("bias", kwargs.get("mask"))
            num_head = self.config.num_head
            key_dim = self.config.get("key_dim", int(q_data.shape[-1])) // num_head
            value_dim = self.config.get("value_dim", int(m_data.shape[-1])) // num_head
            if (
                _STATE["enabled"]
                and _msa.classify(int(key_dim), int(value_dim), nonbatched_bias is not None) == _msa.KIND_COLUMN
            ):
                out = _msa.serve_call(
                    self,
                    q_data,
                    m_data,
                    bias,
                    nonbatched_bias,
                    kind=_msa.KIND_COLUMN,
                    prefer=None,
                    state=_STATE,
                    counts=_COUNTS,
                )
                if out is not None:
                    _COUNTS["precision"].add(_dtype_word(q_data.dtype))
                    _STATE["precision"] = ",".join(sorted(_COUNTS["precision"]))
                    return out
            return wrapped_cls.__call__(self, q_data, m_data, *args, **kwargs)

    setattr(Attention, MARKER, True)
    Attention.__qualname__ = Attention.__name__ = CLASS
    return Attention


def enable(modules=None) -> Dict[str, Any]:
    """Replace `alphafold.model.modules.Attention` with a subclass that uses the dispatcher."""
    facts = require()
    m = modules if modules is not None else importlib.import_module(MODULES)
    A = getattr(m, CLASS)
    if getattr(A, MARKER, False):
        _STATE["enabled"] = True
        return facts
    _ORIG.update(cls=A, modules=m)
    setattr(m, CLASS, _build(A))
    _STATE.update(enabled=True, word=_msa.tier_word(), cc=facts.get("cc"))
    return facts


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
        word="none",
        served="none",
        cells="none",
        calls=0,
        fallbacks=0,
        fallback_by="none",
        shapes="none",
        precision="none",
        cc=None,
    )
    for k, d in _COUNTS.items():
        d.clear()
    _ORIG.update(cls=None, modules=None)

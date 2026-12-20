"""Replace AlphaFold's TriangleMultiplication with fused Pallas kernels from opt_core.

The math follows modules.TriangleMultiplication._fused_triangle_multiplication in
alphafold/model/modules.py:1471-1512. Parameters keep upstream's names, so checkpoints load
unchanged. Unsupported calls run the upstream code. Results may not be bit-identical to upstream's.
"""

from __future__ import annotations

import importlib
import sys
from typing import Any, Dict, Optional, Tuple

NAME = "TRIMUL_PALLAS"
STRATEGY = "F2.trimul"
MODULES = "alphafold.model.modules"
CLASS = "TriangleMultiplication"
MARKER = "_trimul_pallas"
PROVIDER = "opt_core.kernels.pallas"
SERVE = PROVIDER + ".serve"
OP = "trimul"
FORM = "af2"
FACE = "triangle_multiplication"
DIRECTION = "fwd"  # Forward only, since the module is not differentiated here.
IMPL = SERVE + ":" + FACE
WORD_BY_MODE = {"fast": "fast", "big": "big", "exact": "exact"}
DEFAULT_WORD = "fast"
EQ_OUT, EQ_IN = "ikc,jkc->ijc", "kjc,kic->ijc"  # Outgoing and incoming equations from serve.EQUATIONS.
UNFUSED_LAYOUT = "unfused_layout"
SHAPE = "shape"
CHANNELS = "channels"
DTYPE = "dtype"
EQUATION = "equation"
MASK_SHAPE = "mask_shape"
STOCK_BY_NAME = "stock_by_name"
STOCK_ARM = "stock"
N_GPU_REASON = "n_gpu>1"
MIN_CC = (8, 0)  # bf16 tensor-core MMA needs sm_80 or newer.
MAIN_CELL = ("bf16", 128, 128, EQ_OUT, 512)
PARAM_SCOPES = ("left_norm_input", "projection", "gate", "center_norm", "output_projection", "gating_linear")

_STATE: Dict[str, Any] = {
    "enabled": False, "calls": 0, "fallbacks": 0, "fallback_by": "none", "word": DEFAULT_WORD, "rows": "none",
    "cells": "none", "shapes": "none", "precision": "none", "cc": None, "core": None, "jax": None,
}
# (cc, dtype, C_z, C, equation, N) -> (selection, fallback reason).
_SELECT: Dict[Tuple, Tuple[Any, Optional[str]]] = {}
_COUNTS: Dict[str, Any] = {"fallback_by": {}, "shapes": {}, "rows": {}, "cells": {}, "precision": set()}
_ORIG: Dict[str, Any] = {"cls": None, "modules": None}


class Refusal(RuntimeError):
    """Raised when the Pallas kernels can't be enabled."""

    def __init__(self, kind: str, detail: str = ""):
        self.kind, self.detail = kind, detail
        super().__init__(f"{NAME}: {kind}" + (f" — {detail}" if detail else ""))


def _render(d: Dict) -> str:
    return ",".join(f"{k}:{v}" for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))) or "none"


def _cc_tuple(cc) -> Optional[tuple]:
    try:
        major, _, minor = str(cc).partition(".")
        return int(major), int(minor or 0)
    except (TypeError, ValueError):
        return None


def compute_capability() -> Optional[str]:
    """Return the first GPU device's compute capability, or None."""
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
    return WORD_BY_MODE.get(str(mode), DEFAULT_WORD)


def class_word(cz: int, equation: str) -> str:
    """Return a label such as `C128E0` (128 channels, outgoing equation)."""
    return f"C{int(cz)}E{0 if equation == EQ_OUT else 1}"


def _unit(cz: int) -> str:
    """Return `tmpl` for template-stack widths (cz <= 64), else `pair`."""
    return "tmpl" if int(cz) <= 64 else "pair"


def _bucket(sel) -> str:
    key = getattr(sel, "cell_key", None)
    if not key:
        return "none"
    try:
        return str(key).split("|")[5]
    except IndexError:
        return "cell"


def require(word: str = DEFAULT_WORD) -> Dict[str, Any]:
    """Check for Pallas Triton, a GPU with compute capability 8.0+, and opt_core's Pallas kernels."""
    try:
        import jax
        from jax.experimental import pallas as pl  # noqa: F401
        from jax.experimental.pallas import triton as plgpu
    except Exception as e:  # noqa: BLE001
        raise Refusal("no_pallas_triton", f"could not import JAX's Pallas Triton backend ({type(e).__name__}: {e})") from None
    if not (hasattr(plgpu, "TritonCompilerParams") or hasattr(plgpu, "CompilerParams")):
        raise Refusal("no_compiler_params", "this version of JAX has no Pallas Triton compiler parameters (JAX 0.5 or newer is required)")
    if jax.default_backend() != "gpu":
        raise Refusal("not_gpu_backend", f"these kernels need a GPU, but JAX is using the {jax.default_backend()!r} backend")
    cc = compute_capability()
    t = _cc_tuple(cc)
    if t is not None and t < MIN_CC:
        raise Refusal("cc_below_8_0", f"these kernels need compute capability 8.0 or newer, but this GPU has {cc}")
    try:
        P = importlib.import_module(PROVIDER)
        S = importlib.import_module(SERVE)
        getattr(S, FACE), getattr(S, "resolve")
    except Exception as e:  # noqa: BLE001
        raise Refusal("no_provider_face", f"could not import {SERVE} ({type(e).__name__}: {e})") from None
    if word not in tuple(getattr(P, "TIER_WORDS", (word,))):
        raise Refusal("unknown_word", f"unknown kernel mode {word!r} (choose from {', '.join(getattr(P, 'TIER_WORDS', ()))})")
    _, cz, c, eq, _n = MAIN_CELL
    _family(P, cz, c, eq)
    core = getattr(importlib.import_module("opt_core"), "__version__", None)
    return {"jax": jax.__version__, "backend": "gpu", "cc": cc, "core": core}


def _family(P, cz: int, c: int, equation: str) -> str:
    try:
        return P.family(OP, form=FORM, unit=_unit(cz), c=int(cz), c_hidden=int(c), equation=equation)
    except Exception:  # noqa: BLE001  # Build the name by hand if opt_core doesn't accept these keywords.
        return f"{FORM}_{_unit(cz)}_c{int(cz)}_ch{int(c)}_{'outgoing' if equation == EQ_OUT else 'incoming'}"


def _selection(S, P, cc: Optional[str], dtype, cz: int, c: int, equation: str, n: int) -> Tuple[Any, Optional[str]]:
    """Resolve and cache the kernel choice, or a fallback reason."""
    key = (cc, _dtype_word(dtype), int(cz), int(c), equation, int(n))
    if key in _SELECT:
        return _SELECT[key]
    sel, why = None, None
    try:
        sel = S.resolve(
            OP, _family(P, cz, c, equation), _dtype_word(dtype), int(n), word=_STATE["word"], direction=DIRECTION, cc=cc
        )
        if getattr(sel, "row", None) in tuple(getattr(P, "STOCK_ROWS", ("xla",))) + ("xla",):
            why = STOCK_BY_NAME
    except getattr(P, "Refusal", ()) as e:
        why = str(getattr(e, "kind", None) or "refused")
    _SELECT[key] = (sel, why)
    cls = class_word(cz, equation)
    _COUNTS["cells"][cls] = _bucket(sel)
    _STATE["cells"] = _render(_COUNTS["cells"])
    return sel, why


def _count_fallback(reason: str, cz: Optional[int] = None, equation: Optional[str] = None) -> None:
    _STATE["fallbacks"] += 1
    fb = _COUNTS["fallback_by"]
    fb[reason] = fb.get(reason, 0) + 1
    _STATE["fallback_by"] = _render(fb)
    if reason == STOCK_BY_NAME and cz is not None and equation is not None:
        _count_row(class_word(cz, equation), STOCK_ARM)


def _count_row(cls: str, arm: str) -> None:
    rows = _COUNTS["rows"]
    k = f"{cls}:{arm}"
    rows[k] = rows.get(k, 0) + 1
    _STATE["rows"] = _render(rows)


def _count_served(n: int, cz: int, equation: str, dtype_name: str, arm: str) -> None:
    _STATE["calls"] += 1
    key = f"N{int(n)}xC{int(cz)}xE{0 if equation == EQ_OUT else 1}"
    sh = _COUNTS["shapes"]
    sh[key] = sh.get(key, 0) + 1
    _STATE["shapes"] = _render(sh)
    _COUNTS["precision"].add(
        "bf16" if dtype_name == "bfloat16" else ("tf32" if dtype_name == "float32" else dtype_name)
    )
    _STATE["precision"] = "+".join(sorted(_COUNTS["precision"]))
    _count_row(class_word(cz, equation), arm)


def _dtype_name(dt) -> str:
    return str(getattr(dt, "name", dt))


def _dtype_word(dt) -> str:
    return {"bfloat16": "bf16", "float32": "f32"}.get(_dtype_name(dt), _dtype_name(dt))


def _eligible(config, left_act, left_mask) -> Optional[str]:
    """Return None if the kernels support this call, else the fallback reason."""
    if not getattr(config, "fuse_projection_weights", False):
        return UNFUSED_LAYOUT
    shape = tuple(int(x) for x in left_act.shape)
    if len(shape) != 3 or shape[0] != shape[1]:
        return SHAPE
    cz, ci = shape[-1], int(config.num_intermediate_channel)
    pow2 = lambda v: v >= 16 and (v & (v - 1)) == 0  # noqa: E731
    if not (pow2(cz) and pow2(ci)):
        return CHANNELS
    if _dtype_name(left_act.dtype) not in ("bfloat16", "float32"):
        return DTYPE
    if str(config.equation) not in (EQ_OUT, EQ_IN):
        return EQUATION
    if tuple(int(x) for x in left_mask.shape) != shape[:2]:
        return MASK_SHAPE
    return None


def _served_arm(S, before: Dict[str, int], sel) -> str:
    counts = getattr(S, "COUNTS", None) or {}
    pre = f"served:{FACE}:"
    moved = [k[len(pre) :] for k, v in counts.items() if k.startswith(pre) and v > before.get(k, 0)]
    return moved[0] if moved else str(getattr(sel, "arm", None) or getattr(sel, "row", None) or "served")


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

    class TriangleMultiplication(stock_cls):
        def __call__(self, left_act, left_mask, is_training=True):
            c = self.config
            reason = _eligible(c, left_act, left_mask)
            sel = None
            if reason is None:
                sel, reason = _selection(
                    S, P, _STATE["cc"], left_act.dtype, int(left_act.shape[-1]), int(c.num_intermediate_channel),
                    str(c.equation), int(left_act.shape[0]),
                )
            if reason is not None:
                _count_fallback(reason, int(left_act.shape[-1]), str(c.equation))
                return super().__call__(left_act, left_mask, is_training=is_training)
            import jax.numpy as jnp

            f32, dt = jnp.float32, left_act.dtype
            CZ, C = int(left_act.shape[-1]), int(c.num_intermediate_channel)
            ln, pj, gt, cn, op, gl = (_Params(name=s) for s in PARAM_SCOPES)
            w_proj, b_proj = pj("weights", (CZ, 2 * C), dt, zeros), pj("bias", (2 * C,), dt, zeros)
            w_gate, b_gate = gt("weights", (CZ, 2 * C), dt, zeros), gt("bias", (2 * C,), dt, ones)
            params = {  # Left half is columns [:C], right half [C:], as upstream splits them.
                "ln_in_scale": ln("scale", (CZ,), f32, ones),
                "ln_in_offset": ln("offset", (CZ,), f32, zeros),
                "left_w": w_proj[:, :C],
                "right_w": w_proj[:, C:],
                "left_gate_w": w_gate[:, :C],
                "right_gate_w": w_gate[:, C:],
                "ln_c_scale": cn("scale", (C,), f32, ones),
                "ln_c_offset": cn("offset", (C,), f32, zeros),
                "out_w": op("weights", (C, CZ), dt, zeros),
                "gate_w": gl("weights", (CZ, CZ), dt, zeros),
                "left_b": b_proj[:C],
                "right_b": b_proj[C:],
                "left_gate_b": b_gate[:C],
                "right_gate_b": b_gate[C:],
                "out_b": op("bias", (CZ,), dt, zeros),
                "gate_b": gl("bias", (CZ,), dt, ones),
            }
            before = {k: v for k, v in (getattr(S, "COUNTS", None) or {}).items() if k.startswith(f"served:{FACE}:")}
            try:
                out = S.triangle_multiplication(
                    left_act,
                    left_mask,
                    params,
                    equation=str(c.equation),
                    form=FORM,
                    unit=_unit(CZ),
                    word=_STATE["word"],
                    direction=DIRECTION,
                    cc=_STATE["cc"],
                    selection=sel,
                )
            except getattr(P, "Refusal", ()) as e:
                _count_fallback(str(getattr(e, "kind", None) or "refused"))
                return super().__call__(left_act, left_mask, is_training=is_training)
            _count_served(int(left_act.shape[0]), CZ, str(c.equation), _dtype_name(dt), _served_arm(S, before, sel))
            return out.astype(dt)

    setattr(TriangleMultiplication, MARKER, True)
    TriangleMultiplication.__qualname__ = TriangleMultiplication.__name__ = CLASS
    return TriangleMultiplication


def enable(modules=None, mode: Optional[str] = None, word: Optional[str] = None) -> Dict[str, Any]:
    """Replace modules.TriangleMultiplication with the Pallas-backed subclass (idempotent)."""
    _STATE["word"] = str(word) if word else word_for(mode)
    facts = require(_STATE["word"])
    P = importlib.import_module(PROVIDER)
    S = importlib.import_module(SERVE)
    m = modules if modules is not None else importlib.import_module(MODULES)
    cur = getattr(m, CLASS)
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
        word=DEFAULT_WORD,
        rows="none",
        cells="none",
        shapes="none",
        precision="none",
        cc=None,
        core=None,
        jax=None,
    )
    _COUNTS.update(fallback_by={}, shapes={}, rows={}, cells={}, precision=set())
    _ORIG.update(cls=None, modules=None)
    _SELECT.clear()

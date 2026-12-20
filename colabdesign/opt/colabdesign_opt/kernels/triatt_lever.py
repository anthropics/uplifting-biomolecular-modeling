"""Run ColabDesign's haiku `Attention` through opt_core's Pallas flash attention kernel."""

from __future__ import annotations

from typing import Optional

from opt_core import report as _core_report
from opt_core.counters import Ledger
from opt_core.kernels import pallas_attn_serve as F1

from ..names import TAG
from . import provider

LEVER = "triatt"
NUMERICS = "precision"
SUPERSEDES = ("pallas",)
ATTENTION_FWD_KERNELS = ("triatt_fwd",)
MIN_KEYS = 16  # Calls with fewer keys skip the kernel.
# Fallback reasons not listed here fail `LEDGER.gate()`.
EXPECTED_FALLBACKS = (
    F1.BELOW_KEYS_RULE,
    F1.NO_PAIR_BIAS,
    F1.KEY_DIM_NE_VALUE_DIM,
    F1.BIAS_FORM,
    F1.BELOW_SIZE_RULE,
    F1.HEAD_DIM_LT_16,
)
SCOPE = "all_calls"
MARKER = "_opt_core_pallas_attn"
ORIGIN = "core"


class Refusal(RuntimeError):
    """Raised when the attention kernel cannot be selected or imported."""


REFUSALS = (F1.Refusal, Refusal)
LEDGER: Optional[Ledger] = None
_K = None


def kernel_impl() -> str:
    return provider.kernel_word(LEVER)


def kernel_sha8() -> str:
    return kernel_impl().rsplit("@", 1)[-1]


def kernel_module():
    return _K


def _binding_words() -> dict:
    b = provider.BINDINGS[LEVER]
    if LEDGER is not None:
        try:
            provider.note_cells(LEVER, dict(LEDGER.shapes))
        except Exception as e:  # noqa: BLE001
            b.notes["census_error"] = f"{type(e).__name__}: {e}"
    f = provider.facts(LEVER)
    served_row = b.admitted.row if b.admitted is not None else provider.bound_row(LEVER)
    out = {
        "provider": f["provider"],
        "word": f["word"],
        "row": f"{served_row}:{LEDGER.served if LEDGER is not None else 0}",
        "cells": f["row"],
        "tier": f["tier"],
    }
    for k in ("uncovered", "census_error"):
        if k in f:
            out[k] = f[k]
    return out


def _words() -> dict:
    d = _K.describe_op(_K.attention) if _K is not None else {}
    return {
        "numerics": NUMERICS,
        "precision": "bf16",
        "f32_precision": d.get("f32_precision", "tf32"),
        "bwd": "deterministic",
        "kernel": kernel_sha8(),
        "scope": SCOPE,
        **_binding_words(),
        "source": "exit",
    }


def off_line(reason: str) -> str:
    return _core_report.lever_line(TAG, LEVER, "off", reason=reason, impl=kernel_impl(), origin=ORIGIN)


def exit_line() -> str:
    """Return this optimization's status line with its counters."""
    if LEDGER is None:
        return off_line("not_installed")
    return LEDGER.line(TAG, **_words())


def install() -> dict:
    """Replace ColabDesign's `Attention` with the Pallas kernel and register the exit line.

    Idempotent. Call before any model function is traced.
    """
    global LEDGER, _K
    facts = F1.require()
    try:
        K = _K = provider.admit(LEVER)
    except provider.ProviderRefusal as e:
        raise Refusal(f"triatt: {e}") from None
    from colabdesign.af.alphafold.model import modules as CDM
    from . import register_exit_line

    if LEDGER is None:
        LEDGER = Ledger(LEVER, impl=kernel_impl(), origin=ORIGIN, min_tokens=0, expected=EXPECTED_FALLBACKS)
    F1.enable([CDM], ledger=LEDGER, all_calls=True, op=K.attention, pad_head_dim_below_min=True, min_keys=MIN_KEYS)
    register_exit_line(LEVER, exit_line)
    return {
        "impl": LEDGER.impl,
        "origin": ORIGIN,
        "scope": SCOPE,
        "expected_fallbacks": list(EXPECTED_FALLBACKS),
        "min_keys": MIN_KEYS,
        "knobs": K.describe_op(K.attention),
        "row": provider.BINDINGS[LEVER].admitted.row,
        "word": provider.BINDINGS[LEVER].word,
        "provider": provider.provider_word(),
        "jax": facts.get("jax") if isinstance(facts, dict) else None,
    }


def uninstall() -> None:
    """Restore upstream's `Attention` class."""
    import sys

    mods = sys.modules.get("colabdesign.af.alphafold.model.modules")
    if mods is not None:
        F1.disable([mods])


def installed() -> bool:
    import sys

    mods = sys.modules.get("colabdesign.af.alphafold.model.modules")
    A = getattr(mods, "Attention", None) if mods else None
    return bool(
        A is not None and getattr(A, MARKER, False) and LEDGER is not None and getattr(A, "_ledger", LEDGER) is LEDGER
    )


def evidence() -> dict:
    if LEDGER is None:
        return {}
    g = LEDGER.gate()
    return {
        **LEDGER.fields(),
        **_words(),
        "gate_ok": bool(g.ok),
        "gate_reason": g.reason,
        "binding": provider.report(LEVER),
    }

"""Dispatch triangle multiplications that skip cuEquivariance to opt_core's exact kernel.

These calls run TriangleMultiplicativeUpdate._inference_forward: the template pair stack on every
input, and every pair block when the runner configuration disables the cuEquivariance kernels. They
use opt_core's `of3_form` kernel where `TRIMUL_CELLS.json` records a bitwise match with that method,
and fall back to upstream elsewhere.

The kernel repeats upstream's method on the whole tensor. It uses opt_core's exactln for the
LayerNorms, upstream's cuBLAS GEMMs for the projections and the gate, and upstream's 256-column
blocks for the contraction. Exact mode selects it only when its `form` is given
(`MODULE_EXACT_ROWS`).

Enabled by OPENFOLD3_OPT_TRIMUL_EXACT_FORM=1.

The kernel is used only after the first call for each configuration and token count matches upstream
on the same inputs (`torch.equal`). cuBLAS chooses its kernels per problem shape, so the check is
per shape, not per token bucket. A mismatch is logged, and that configuration falls back to upstream
for the rest of the process.
"""

import atexit
import os
import sys
import threading

ENV = "OPENFOLD3_OPT_TRIMUL_EXACT_FORM"
PREFIX = "[openfold3-opt/trimul_form]"
VALUES = ("1",)
FORM = "of3_module"
WORD = "exact+" + FORM
ROW = "of3_form"
MODULE_TAG = "module"
CORE_FLOOR = "0.5.67.0"  # Minimum opt_core version.
STATE = {
    "installed": False,
    "state": "off",
    "reason": None,
    "served": 0,
    "proven": [],
    "shapes": [],
    "refused": {},
    "line": {},
    "cells": {},
}
_LOCK = threading.Lock()


def requested(environ=None) -> bool:
    v = ((os.environ if environ is None else environ).get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def serving() -> bool:
    return bool(STATE.get("installed")) and STATE.get("state") == "on"


def bump(key, word, n=1):
    with _LOCK:
        if key == "served":
            STATE["served"] = int(STATE["served"]) + n
        else:
            d = STATE[key]
            d[word] = d.get(word, 0) + n


def note_proven(class_key, unit):
    """Record that the kernel matched upstream for this configuration and token count."""
    with _LOCK:
        if class_key not in STATE["proven"]:
            STATE["proven"].append(class_key)
        if unit not in STATE["shapes"]:
            STATE["shapes"].append(unit)


def statement_word(use_cueq_triangle_kernels: bool) -> str:
    """Return `library` if the call uses cuEquivariance kernels, else `module`."""
    return "library" if use_cueq_triangle_kernels else MODULE_TAG


def provider_word(statement: str) -> str:
    return WORD if statement == MODULE_TAG else "exact"


def class_key(cell_key: str, statement: str) -> str:
    return f"{cell_key}|{MODULE_TAG}" if statement == MODULE_TAG else str(cell_key)


def proof_unit(key: str, statement: str, n_tokens: int) -> str:
    """What one first-call proof covers: the class for a library-statement class (kernel rows,
    shape-generic -- trimul_exact's rule), the (class, token count) pair for a module-statement
    class (cuBLAS heuristics choose per problem shape).
    """
    return f"{key}@{int(n_tokens)}" if statement == MODULE_TAG else key


def fields() -> str:
    j = lambda d: ",".join(f"{k}:{v}" for k, v in sorted(d.items())) or "none"
    return (
        f"word={WORD} row={ROW} served={STATE['served']} proven={','.join(STATE['proven']) or 'none'} "
        f"shapes={len(STATE['shapes'])} refused={j(STATE['refused'])} line={j(STATE['line'])} "
        f"cells={'|'.join(sorted(STATE['cells'])) or 'none'}"
    )


def census_line() -> str:
    st = STATE.get("state", "off")
    body = fields() if st == "on" else f"reason={STATE.get('reason') or 'not_requested'}"
    return f"{PREFIX} LEVER name=trimul_form state={st} {body}"


def arm(KT, environ=None) -> bool:
    """Enable this optimization if requested and opt_core provides the `of3_form` kernel.

    Return True if enabled. Repeated calls return the first result.
    """
    if STATE.get("installed"):
        return STATE.get("state") == "on"
    if not requested(environ):
        STATE.update(installed=True, state="off", reason="not_requested")
        return False
    rows, forms = tuple(getattr(KT, "MODULE_EXACT_ROWS", ()) or ()), dict(getattr(KT, "FORMS", {}) or {})
    if forms.get(FORM) != ROW or ROW not in rows or ROW not in tuple(getattr(KT, "ROW_NAMES", ()) or ()):
        STATE.update(installed=True, state="refused", reason=f"core_form_absent:{FORM}(opt_core>={CORE_FLOOR})")
        sys.stderr.write(
            f"{PREFIX} not enabled: opt_core does not provide the exact kernel {ROW} for {FORM} "
            f"(FORMS={sorted(forms)}, MODULE_EXACT_ROWS={rows}). Falling back to the original implementation for "
            "calls that do not use cuEquivariance.\n"
        )
        atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
        return False
    STATE.update(installed=True, state="on", reason=None)
    sys.stderr.write(
        f"{PREFIX} enabled: calls to the module's own triangle multiplication code (template pair stack, or all pair "
        f"blocks when cuEquivariance is disabled) use opt_core.kernels.trimul {WORD} (kernel {ROW} where supported). "
        "Each shape is verified against the original module with torch.equal before use.\n"
    )
    atexit.register(lambda: sys.stderr.write(census_line() + "\n"))
    return True

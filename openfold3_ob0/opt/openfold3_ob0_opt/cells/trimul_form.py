"""Exact-mode support for triangle multiplication calls that upstream runs in plain PyTorch.

These calls have `use_cueq_triangle_kernels` False, as the template pair stack's always do. The
replacement is the module's own inference path, `TriangleMultiplicativeUpdate._inference_forward`,
issued whole-tensor: LayerNorms on opt_core's exactln kernel, the projections and the gate as the
module's cuBLAS GEMMs, the contraction in upstream's 256-column blocks.

It is used only where TRIMUL_CELLS.json proves it bitwise to this module, and only after the first
call of each (call class, token count) proved `torch.equal` against the module on that call's
operands. cuBLAS chooses its kernels per problem shape, so the proof is held per shape, not per
bucket. If a shape's bits differ, its class falls back to the module for the rest of the process.
Out-of-place calls and those with `use_triton_triangle_kernels` always use the module.

Enabled by OPENFOLD3_OB0_OPT_TRIMUL_EXACT_FORM=1 and installed by `trimul_exact`.
"""

import atexit
import os
import sys
import threading

ENV = "OPENFOLD3_OB0_OPT_TRIMUL_EXACT_FORM"
PREFIX = "[openfold3_ob0-opt/trimul_form]"
VALUES = ("1",)
FORM = "of3_module"
WORD = "exact+" + FORM
ROW = "of3_form"
MODULE_TAG = "module"
CORE_FLOOR = "0.5.67.0"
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
    with _LOCK:
        if class_key not in STATE["proven"]:
            STATE["proven"].append(class_key)
        if unit not in STATE["shapes"]:
            STATE["shapes"].append(unit)


def statement_word(use_cueq_triangle_kernels: bool) -> str:
    return "library" if use_cueq_triangle_kernels else MODULE_TAG


def provider_word(statement: str) -> str:
    return WORD if statement == MODULE_TAG else "exact"


def class_key(cell_key: str, statement: str) -> str:
    """Return `cell_key`, with `|module` appended for calls that do not use cuEquivariance."""
    return f"{cell_key}|{MODULE_TAG}" if statement == MODULE_TAG else str(cell_key)


def proof_unit(key: str, statement: str, n_tokens: int) -> str:
    """Return the key under which a call's first-call check is recorded.

    What one first-call proof covers: the class for a library-statement class (kernel rows,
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
    """Enable this optimization if it is requested and opt_core provides the kernel."""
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

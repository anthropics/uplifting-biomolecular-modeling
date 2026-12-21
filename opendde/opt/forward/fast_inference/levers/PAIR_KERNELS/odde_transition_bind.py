"""Dispatch OpenDDE's pair-transition layers to opt_core's transition kernels.

ODDE_TRANSITION names a mode (`exact`, `fast`, `big`) or a single kernel. If it is unset or `off`,
upstream runs. Calls without a fused kernel fall back to `sep16`, the bf16 implementation in
fpf_transition_odde.
"""

from __future__ import annotations

import os
import sys

from opt_core.lost import raise_if_from_a_signal

__version__ = "0.1"

_RAW = os.environ.get("ODDE_TRANSITION", "").strip()
WORD = None if _RAW.lower() in ("", "0", "off", "none", "stock") else _RAW
TIER_WORDS = ("fast", "exact", "big")
SINGLETON = "sep16"
CELL = (384, 1536)  # Input and hidden sizes of the pair transition.
FAMILY = "pair"

COUNTS: dict = {
    "version": __version__, "word": WORD, "active": WORD is not None, "calls": 0, "prov_calls": 0,
    "rows": {}, "singleton": {}, "cells": {}, "asides": {}, "refusals": {}, "excluded": [], "errors": {},
    "stack": None, "decisions": 0,
}
_EXCLUDED: set = set()  # Kernels that raised in this process, never used again.
_MEMO: dict = {}
_STACK: dict = {}


class Aside(Exception):
    """Raised to send the rest of the call to the `sep16` fallback."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class Decision(object):
    __slots__ = ("kind", "reason", "sel", "row", "cell", "n_tokens")

    def __init__(self, kind, reason=None, sel=None, row=None, cell=None, n_tokens=None):
        self.kind, self.reason, self.sel, self.row, self.cell, self.n_tokens = kind, reason, sel, row, cell, n_tokens

    def aside(self, reason):
        return Decision("singleton", reason=reason, sel=self.sel, row=self.row, cell=self.cell, n_tokens=self.n_tokens)


def active() -> bool:
    return WORD is not None


def _bump(key, sub=None, n=1):
    if sub is None:
        COUNTS[key] = int(COUNTS.get(key) or 0) + n
    else:
        d = COUNTS.setdefault(key, {})
        d[sub] = int(d.get(sub) or 0) + n


def _cc(device):
    import torch

    return "%d.%d" % torch.cuda.get_device_capability(device)


def decide(module, x) -> Decision:
    """Choose a kernel or the `sep16` fallback for this call."""
    from opt_core.kernels import transition as T

    N = int(x.shape[-2]) if x.dim() >= 2 else int(x.shape[0])
    key = (str(x.device), N, str(x.dtype))
    d = _MEMO.get(key)
    if d is not None and (d.kind != "provider" or d.row not in _EXCLUDED):
        return d
    _bump("decisions")
    c, hidden = int(module.c_in), int(module.linear_no_bias.weight.shape[1])
    try:
        if "word" not in _STACK:
            _STACK["word"] = T.stack_word(x.device)
            COUNTS["stack"] = _STACK["word"]
        sel = T.select(
            WORD,
            c=c,
            hidden=hidden,
            n_tokens=N,
            dtype="bf16",
            family=FAMILY,
            device=x.device,
            stack=_STACK["word"],
            rows_count=int(x.numel() // c),
            ln_given=True,
        )
    except T.Refusal as r:
        _bump("refusals", f"{r.row}:{r.kind}"[:120])
        d = Decision("singleton", reason=f"refused:{str(r.kind).split(':')[0]}"[:80], n_tokens=N)
    else:
        cell = sel.cell_key or f"c{c}_h{hidden}|N={N}|no-cell"
        _bump("cells", f"{cell}->{sel.row}" + ((":" + sel.variant) if sel.variant else ""))
        if sel.row in T.STOCK_ROWS:
            d = Decision("singleton", reason=f"cell_stock:{sel.row}", sel=sel, row=sel.row, cell=cell, n_tokens=N)
        elif sel.row in _EXCLUDED:
            d = Decision("singleton", reason=f"excluded:{sel.row}", sel=sel, row=sel.row, cell=cell, n_tokens=N)
        else:
            d = Decision("provider", sel=sel, row=sel.row, cell=cell, n_tokens=N)
    _MEMO[key] = d
    return d


def weights(module, device):
    """Return packed weights, rebuilt when the module's linear weights change."""
    from opt_core.kernels import transition as T

    wa, wb, wo = module.linear_no_bias_a.weight, module.linear_no_bias_b.weight, module.linear_no_bias.weight
    key = (
        wa.data_ptr(),
        wb.data_ptr(),
        wo.data_ptr(),
        *(w.is_inference() or w._version for w in (wa, wb, wo)),
        str(device),
    )
    c = getattr(module, "_odde_transition_W", None)
    if c is None or c[0] != key:
        ln = module.layernorm1
        W = T.pack(
            w_a=wa,
            w_b=wb,
            w_o=wo,
            ln_w=getattr(ln, "weight", None),
            ln_b=getattr(ln, "bias", None),
            eps=float(getattr(ln, "eps", 1e-5)),
            device=device,
        )
        module._odde_transition_W = c = (key, W)
    return c[1]


def serve_chunk(module, chunk, y16, dec: Decision):
    """Run one [rows, c] chunk through the chosen kernel.

    `chunk` must be the pre-LayerNorm input, and `y16` the module's LayerNorm output in bf16.
    """
    import torch
    from opt_core.kernels import transition as T
    from opt_core.oom import is_oom

    W = weights(module, chunk.device)
    x16 = chunk if chunk.dtype == torch.bfloat16 else chunk.to(torch.bfloat16)
    try:
        out, sel = T.transition(
            x16, W, word=WORD, x_ln=y16, n_tokens=dec.n_tokens, family=FAMILY, stack=_STACK.get("word")
        )
    except T.Refusal as r:
        _bump("refusals", f"{r.row}:{r.kind}"[:120])
        raise Aside(f"refused:{str(r.kind).split(':')[0]}"[:80])
    except Exception as e:  # noqa: BLE001  # Exclude a failing kernel, but let OOM propagate.
        if is_oom(e):
            raise
        raise_if_from_a_signal(e)
        row = dec.row or "?"
        print(
            f"[opendde-opt] WARNING: the {row} kernel cannot run here ({e!r}), so a slower one is used.",
            file=sys.stderr,
            flush=True,
        )
        _EXCLUDED.add(row)
        COUNTS["excluded"] = sorted(_EXCLUDED)
        COUNTS["errors"][row] = repr(e)[:300]
        _bump("refusals", f"{row}:error:{type(e).__name__}")
        raise Aside(f"error:{row}:{type(e).__name__}")
    if sel.row in T.STOCK_ROWS:
        raise Aside(f"cell_stock:{sel.row}")
    _bump("prov_chunks")
    _bump("rows_chunks", sel.row)
    return out


def note_call(dec: Decision, served_by: str):
    _bump("calls")
    if served_by == SINGLETON:
        _bump("singleton", SINGLETON)
        _bump("asides", dec.reason or "unknown")
    else:
        _bump("prov_calls")
        _bump("rows", served_by)


def describe() -> dict:
    return {
        "word": WORD,
        "calls": int(COUNTS.get("calls") or 0),
        "prov_calls": int(COUNTS.get("prov_calls") or 0),
        "rows": dict(COUNTS.get("rows") or {}),
        "singleton": dict(COUNTS.get("singleton") or {}),
        "cells": dict(COUNTS.get("cells") or {}),
        "asides": dict(COUNTS.get("asides") or {}),
        "refusals": dict(COUNTS.get("refusals") or {}),
        "excluded": list(COUNTS.get("excluded") or []),
        "errors": dict(COUNTS.get("errors") or {}),
        "stack": COUNTS.get("stack"),
        "decisions": int(COUNTS.get("decisions") or 0),
    }


def reset_counts():
    for k in ("calls", "prov_calls", "decisions"):
        COUNTS[k] = 0
    for k in ("rows", "singleton", "cells", "asides", "refusals"):
        COUNTS[k] = {}
    _MEMO.clear()

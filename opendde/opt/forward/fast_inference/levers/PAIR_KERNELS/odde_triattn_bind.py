"""Use the opt_core triangle-attention dispatcher for OpenDDE's triangle attention.

ODDE_TRIATTN selects a mode (`fast`, `exact`, `big`) or names a kernel. Unset or `off` uses
upstream's op. In `exact` mode, a kernel runs only on library versions where it is recorded as
bit-identical.
"""

from __future__ import annotations

import os
import sys
import re

from opt_core.lost import raise_if_from_a_signal

__version__ = "0.2"

_RAW = os.environ.get("ODDE_TRIATTN", "").strip()
WORD = None if _RAW.lower() in ("", "0", "off", "none", "stock") else _RAW
CONF = "stock" if os.environ.get("ODDE_TRIATTN_CONF", "").strip().lower() == "stock" else None
MAX_HOPS = 4  # Maximum fallback hops per call before using upstream's op.

COUNTS: dict = {
    "version": __version__,
    "word": WORD,
    "active": WORD is not None,
    "word_served": None,
    "exact_stack": None,
    "calls": 0,
    "rows": {},
    "cells": {},
    "stock_calls": 0,
    "asides": {},
    "refusals": {},
    "excluded": [],
    "unavailable": {},
    "errors": {},
    "cuda_prebuilt": None,
    "shapes": {},
    "bias_forms": {},
    "stack_key": None,
    "passed": {},
    "forms": {},
}
_REDIRECT: dict = {}  # Maps kernels that failed at call time to their fallback kernels.
_SEL: dict = {}
_FACTS: dict = {}


class Aside(Exception):
    """Raised to hand a call to upstream's op. `reason` says why."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def active() -> bool:
    return WORD is not None


def _bump(key, sub=None, n=1):
    if sub is None:
        COUNTS[key] = int(COUNTS.get(key) or 0) + n
    else:
        d = COUNTS.setdefault(key, {})
        d[sub] = int(d.get(sub) or 0) + n


def _facts(T=None):
    if _FACTS:
        return _FACTS
    import torch

    cc = tuple(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else (0, 0)
    _FACTS["cc"] = cc
    _FACTS["cc_word"] = f"{cc[0]}.{cc[1]}"
    stack = None
    if cc == (9, 0):
        try:
            from opt_core.kernels.triattn import cuda_sm90a as C

            stack = C.stack_key()
            from opt_core.kernels import triattn as T_

            COUNTS["cuda_prebuilt"] = stack in T_.stacks_built()
        except Exception as e:  # noqa: BLE001
            COUNTS["errors"]["stack_key"] = repr(e)[:200]
    _FACTS["stack"] = stack
    COUNTS["stack_key"] = stack
    xst = None
    if T is not None and hasattr(T, "exact_stack_key"):
        try:
            xst = T.exact_stack_key(cc)
        except Exception as e:  # noqa: BLE001
            COUNTS["errors"]["exact_stack"] = repr(e)[:200]
    _FACTS["exact_stack"] = xst
    COUNTS["exact_stack"] = xst
    word = WORD
    if T is not None and word == "big" and "big" not in tuple(getattr(T, "TIER_WORDS", ())):
        word = "fast"
    _FACTS["word"] = word
    COUNTS["word_served"] = word
    return _FACTS


def _dtype_word(dt) -> str:
    import torch

    return {torch.bfloat16: "bf16", torch.float16: "fp16", torch.float32: "fp32"}.get(dt, str(dt).replace("torch.", ""))


def _form_kw(T, m5) -> dict:
    if "form_kw" not in _FACTS:
        import inspect

        try:
            ok = "form" in inspect.signature(T.triangle_attention).parameters
        except (TypeError, ValueError):
            ok = False
        _FACTS["form_kw"] = ok
    if not _FACTS["form_kw"]:
        return {}
    form = "bias_only" if m5 is None else "mask_bias"
    _bump("forms", form)
    return {"form": form}


def _why_not(T, f, row, dtype, D, H, S) -> str:
    try:
        r = T.admits(row, f["cc"], dtype, int(D), int(H), int(S), stack=f.get("stack"))
        ok, why = (r[0], r[1]) if isinstance(r, tuple) else (bool(r), "")
        return "admitted" if ok else ("_".join(str(why).split(":")[0].split()))[:40]
    except Exception as e:  # noqa: BLE001
        return type(e).__name__


def _row_fallback(T, row):
    try:
        fb = (T.rows().get(str(row).split("@")[0]) or {}).get("fallback")
    except Exception:  # noqa: BLE001
        fb = None
    return fb or "cueq"


def _select(T, f, dtype, D, H, S, form=None):
    """Return (selection, None), or (None, reason) when upstream's op should run."""
    key = (dtype, D, H, S, form, len(_REDIRECT))
    if key in _SEL:
        return _SEL[key]
    word = f["word"]
    fkw = {"form": form} if (form and _FACTS.get("form_kw")) else {}
    if f.get("exact_stack"):
        fkw["exact_stack"] = f["exact_stack"]
    hops, sel, why = 0, None, None
    while True:
        try:
            sel = T.select(f["cc_word"], dtype, D, H, S, word=word, stack=f["stack"], **fkw)
            for row_, key_ in re.findall(
                r"([a-z0-9_]+):exact_vouch_not_recorded:([^'\]\s,]+)", str(getattr(sel, "reason", "") or "")
            ):
                _bump("refusals", f"{row_}:exact_vouch_not_recorded")
                COUNTS["unavailable"][row_] = f"exact_vouch_not_recorded:{key_}"
        except T.Refusal as r:
            _bump(
                "refusals",
                f"{r.row}:"
                f"{str(r.kind).split(':')[0] if str(r.kind).startswith('exact_vouch_not_recorded') else r.kind}",
            )
            if str(r.kind).startswith("exact_vouch_not_recorded"):
                COUNTS["unavailable"][str(r.row).split("@")[0]] = str(r.kind)[:120]
            fb = getattr(r, "fallback", None)
            if fb and fb in T.ROW_NAMES and fb not in T.STOCK_ROWS and hops < MAX_HOPS:
                word = fb
                hops += 1
                continue
            sel, why = None, ("cell_stock" if not _REDIRECT else "cell_stock_after_exclusions")
            break
        if sel.row in T.STOCK_ROWS:
            sel, why = None, ("cell_stock" if not (_REDIRECT or hops) else "cell_stock_after_exclusions")
            break
        if sel.row in _REDIRECT:
            fb = _REDIRECT[sel.row]
            if fb in T.ROW_NAMES and fb not in T.STOCK_ROWS and hops < MAX_HOPS:
                word = fb
                hops += 1
                continue
            sel, why = None, "cell_stock_after_exclusions"
            break
        break
    if f["word"] in getattr(T, "TIER_WORDS", ("fast", "exact")):
        try:
            _k, cell, _m, _n = T.cell_for(f["cc_word"], dtype, D, H, S)
            col = "fast" if f["word"] == "big" and "big" not in (cell or {}) else f["word"]
            win = str((cell or {}).get(col) or "").split("@")[0]
            if win and win not in T.STOCK_ROWS and (sel is None or win != str(sel.row).split("@")[0]):
                whyn = "excluded" if win in _REDIRECT else _why_not(T, f, win, dtype, D, H, S)
                _bump("passed", f"{win}@{str(_k).split('|')[4] if _k and str(_k).count('|') >= 4 else S}:{whyn}")
        except Exception:  # noqa: BLE001
            pass
    _SEL[key] = (sel, why)
    return _SEL[key]


def _exclude(T, row, kind, fallback=None):
    row = str(row).split("@")[0]
    if row not in _REDIRECT:
        print(
            f"[opendde-opt] WARNING: the {row} kernel cannot run here ({kind}), so a slower one is used.",
            file=sys.stderr,
            flush=True,
        )
    _REDIRECT[row] = fallback or _row_fallback(T, row)
    COUNTS["excluded"] = sorted(_REDIRECT)
    _bump("refusals", f"{row}:{kind}")


def serve(q5, k5, v5, b5, m5, scale, *, stock5):
    """Run triangle attention on the selected kernel, or raise `Aside` to use upstream's op.

    q5, k5, v5: [B, N, H, S, D]. b5: [B, 1, H, S, S]. m5: [B, N, 1, 1, S] or None.
    """
    from opt_core.kernels import triattn as T
    from opt_core.oom import is_oom

    if q5.requires_grad or k5.requires_grad or v5.requires_grad or b5.requires_grad:
        raise Aside("grad")  # The kernels have no backward pass.
    f = _facts(T)
    B, N, H, S_q, D = (int(x) for x in q5.shape)
    S = int(k5.shape[-2])
    if b5.dim() == 5 and b5.shape[1] != 1:
        if b5.stride(1) == 0:  # A zero-stride row axis repeats one bias, so take row 0 without copying.
            b5 = b5[:, :1]
            _bump("bias_forms", "rows_expanded_view")
        else:
            _bump("bias_forms", "per_row")
            raise Aside("bias_per_row")
    if S_q != S:
        raise Aside("sq_ne_sk")
    dtype = _dtype_word(q5.dtype)
    _bump("shapes", f"{dtype}|H{H}|D{D}")
    fk = _form_kw(T, m5)
    form = fk.get("form")
    for _hop in range(MAX_HOPS):
        sel, why = _select(T, f, dtype, D, H, S, form)
        if sel is None:
            raise Aside(why or "cell_stock")
        try:
            out = T.triangle_attention(q5, k5, v5, b5, m5, scale=scale, word=sel.row, stock=stock5, selection=sel, **fk)
        except T.Refusal as r:
            _exclude(T, sel.row, r.kind, getattr(r, "fallback", None))
            COUNTS["unavailable"][str(sel.row).split("@")[0]] = str(r.kind)[:120]
            continue
        except Exception as e:  # noqa: BLE001
            # OOM and a script's time limit go to the caller. Other errors exclude the kernel for this process.
            if is_oom(e):
                raise
            raise_if_from_a_signal(e)
            _exclude(T, sel.row, type(e).__name__)
            if isinstance(e, (ImportError, OSError)):
                COUNTS["unavailable"][str(sel.row).split("@")[0]] = f"{type(e).__name__}:{str(e)[:100]}"
            else:
                COUNTS["errors"][str(sel.row).split("@")[0]] = repr(e)[:300]
            continue
        _bump("calls")
        _bump("rows", sel.row)
        _bump("cells", T.describe(sel))
        return out
    raise Aside("exhausted")


def describe() -> dict:
    return {
        "word": WORD,
        "word_served": COUNTS.get("word_served"),
        "conf": CONF,
        "calls": int(COUNTS.get("calls") or 0),
        "rows": dict(COUNTS.get("rows") or {}),
        "stock_calls": int(COUNTS.get("stock_calls") or 0),
        "asides": dict(COUNTS.get("asides") or {}),
        "refusals": dict(COUNTS.get("refusals") or {}),
        "excluded": list(COUNTS.get("excluded") or []),
        "unavailable": dict(COUNTS.get("unavailable") or {}),
        "errors": {k: str(v)[:160] for k, v in (COUNTS.get("errors") or {}).items()},
        "cells": dict(COUNTS.get("cells") or {}),
        "cuda_prebuilt": COUNTS.get("cuda_prebuilt"),
        "stack_key": COUNTS.get("stack_key"),
        "exact_stack": COUNTS.get("exact_stack"),
        "shapes": dict(COUNTS.get("shapes") or {}),
        "bias_forms": dict(COUNTS.get("bias_forms") or {}),
        "passed": dict(COUNTS.get("passed") or {}),
        "forms": dict(COUNTS.get("forms") or {}),
    }


def note_aside(reason: str):
    _bump("stock_calls")
    _bump("asides", reason)


def reset_counts():
    for k in ("calls", "stock_calls"):
        COUNTS[k] = 0
    for k in ("rows", "cells", "asides", "refusals", "shapes", "bias_forms", "passed", "forms"):
        COUNTS[k] = {}

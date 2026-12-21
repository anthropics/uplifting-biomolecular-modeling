"""Dispatch OpenDDE's triangle multiplicative updates to opt_core's TriMul kernels.

ODDE_TRIMUL names a mode or a kernel. Unset or `off` runs upstream. So does `exact`, unless
opt_core's table records a kernel as bit-identical to upstream's cuEquivariance TriMul for the GPU
and library versions in use.
"""

from __future__ import annotations

import os
import sys

from opt_core.lost import raise_if_from_a_signal

__version__ = "0.2"

_RAW = os.environ.get("ODDE_TRIMUL", "").strip()
WORD = None if _RAW.lower() in ("", "0", "off", "none", "stock") else _RAW
TIER_WORDS = ("fast", "exact", "big")
N_MIN = 101  # At 100 tokens or fewer, upstream uses cuEquivariance's small-N torch path. The `exact` kernels match the library kernel, not that path, so these calls run upstream.
BUCKETS = (256, 400, 512, 800, 1024, 1200, 1556, 2048)

COUNTS: dict = {
    "version": __version__, "word": WORD, "active": WORD is not None, "calls": 0, "rows": {}, "cells": {},
    "precisions": {}, "stock_calls": 0, "asides": {}, "refusals": {}, "excluded": [], "errors": {}, "channels": {},
    "sites": {}, "buckets": {}, "resolved_from": None, "memo_pops": 0, "memo_api": None,
}
_EXCLUDED: set = set()
_PROV: dict = {}
_STACK: dict = {}


class Aside(Exception):
    """Raised when the caller should run upstream's TriMul instead."""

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


def bucket_word(N: int) -> str:
    for b in BUCKETS:
        if N <= b:
            return f"le{b}"
    return f"gt{BUCKETS[-1]}"


def weights_of(m) -> dict:
    """Map a TriangleMultiplicativeUpdate's parameters to the kernel's weight names."""
    return {
        "ln_in_w": m.layer_norm_in.weight,
        "ln_in_b": m.layer_norm_in.bias,
        "w_ag": m.linear_a_g.weight,
        "w_ap": m.linear_a_p.weight,
        "w_bg": m.linear_b_g.weight,
        "w_bp": m.linear_b_p.weight,
        "ln_out_w": m.layer_norm_out.weight,
        "ln_out_b": m.layer_norm_out.bias,
        "w_o": m.linear_z.weight,
        "w_og": m.linear_g.weight,
    }


def _provider(word: str):
    p = _PROV.get(word)
    if p is None:
        from opt_core import trimul as T

        p = _PROV[word] = T.by_word(weights_of, word, name=f"odde_trimul:{word}", cache_key=f"odde.{word}")
    return p


CAST_MEMO_KEY = "_z_cast"  # opt_core's cached cast of z, cleared after every call because OpenDDE updates z in place.


def release_cast_memo(T, module) -> int:
    for name in ("release_cast_memo", "forget_cast", "clear_cast_memo"):
        fn = getattr(T, name, None)
        if callable(fn):
            COUNTS["memo_api"] = f"opt_core.trimul.{name}"
            try:
                r = fn(module)
                return int(r) if isinstance(r, (bool, int)) else 0
            except Exception:  # noqa: BLE001
                return 0
    attr = getattr(T, "_CACHE_ATTR", None)
    cache = getattr(module, attr, None) if isinstance(attr, str) else None
    if not isinstance(cache, dict):
        return 0
    COUNTS["memo_api"] = f"module.{attr}[*].{CAST_MEMO_KEY}"
    n = 0
    if cache.pop(CAST_MEMO_KEY, None) is not None:
        n += 1
    for sub in list(cache.values()):
        if isinstance(sub, dict) and sub.pop(CAST_MEMO_KEY, None) is not None:
            n += 1
    return n


def _facts(KT, module, z):
    zs = z if z.dim() == 4 else z[None]
    prec, _cdt = KT.call_precision(zs)
    res = "fp32" if prec.startswith("f32z_") else None
    dt = prec.split("_")[-1] if prec.startswith("f32z_") else ("fp32" if prec == "tf32" else prec)
    return zs, KT._device_cc(zs), prec, dt, res, int(module.linear_a_p.weight.shape[0])


def serve(module, z, mask, *, residual: bool, site: str = "arm"):
    """Run one TriMul call through opt_core, or raise `Aside` to fall back to upstream.

    z is [N, N, C] or [B, N, N, C]. Set `residual` only when upstream would return z + update.
    """
    import torch
    from opt_core import trimul as T
    from opt_core.kernels import trimul as KT
    from opt_core.oom import is_oom

    if WORD is None:
        raise Aside("no_word")
    if not getattr(z, "is_cuda", False) or z.dim() not in (3, 4):
        raise Aside("not_cuda_or_rank")
    N, C = int(z.shape[-2]), int(z.shape[-1])
    if N < N_MIN:
        raise Aside("n_le_100_stock_small_n_path")
    if torch.is_grad_enabled() and any(t.requires_grad for t in (z, *module.parameters())):
        raise Aside("grad")  # The kernels have no backward pass.
    direction = "outgoing" if getattr(module, "_outgoing", True) else "incoming"
    zs, cc, prec, dt, res, D = _facts(KT, module, z)
    _bump("sites", site)
    _bump("channels", f"C{C}")
    try:
        if "word" not in _STACK:
            _STACK["word"] = KT.stack_word(zs)
            COUNTS["stack"] = _STACK["word"]
        sel = KT.select(
            cc,
            dt,
            C,
            D,
            N,
            direction,
            word=WORD,
            residency=res,
            tf32=(prec == "tf32"),
            has_cueq=True,
            stack=_STACK["word"],
        )
    except KT.Refusal as r:
        _bump("refusals", f"{r.row}:{r.kind}")
        raise Aside(f"refused:{r.row}:{r.kind}"[:120])
    if sel.row in KT.STOCK_ROWS:
        raise Aside("cell_stock")
    if sel.row in _EXCLUDED:
        raise Aside(f"excluded:{sel.row}")
    prov = _provider(WORD)
    call = T.Call(module, z, mask, direction, residual, orig=None)
    try:
        prov.eligible(call)
    except T.Refused as r:
        _bump("refusals", str(r.reason)[:80])
        raise Aside(f"refused:{r.reason}"[:120])
    row = getattr(call.extra.get("trimul_selection"), "row", sel.row)
    if row in KT.STOCK_ROWS:
        raise Aside("cell_stock")
    if row in _EXCLUDED:
        raise Aside(f"excluded:{row}")
    try:
        out = prov.fn(call)
    except T.Refused as r:
        _bump("refusals", str(r.reason)[:80])
        raise Aside(f"refused:{r.reason}"[:120])
    except Exception as e:  # noqa: BLE001  # Skip a failing kernel for the rest of the process.
        if is_oom(e):
            raise
        raise_if_from_a_signal(e)
        print(
            f"[opendde-opt] WARNING: the {row} kernel cannot run here ({e!r}), so a slower one is used.",
            file=sys.stderr,
            flush=True,
        )
        _EXCLUDED.add(row)
        COUNTS["excluded"] = sorted(_EXCLUDED)
        COUNTS["errors"][row] = repr(e)[:300]
        kind = "unavailable" if isinstance(e, (T.CannotRun, ImportError, OSError)) or T.cannot_run(e) else "error"
        _bump("refusals", f"{row}:{kind}:{type(e).__name__}")
        raise Aside(f"{kind}:{row}:{type(e).__name__}")
    finally:
        n_memo = release_cast_memo(T, module)
        if n_memo:
            _bump("memo_pops", n=n_memo)
    _bump("calls")
    _bump("rows", row)
    _bump("precisions", prec)
    _bump("buckets", f"{bucket_word(N)}:{row}")
    s2 = call.extra.get("trimul_selection")
    _bump("cells", KT.describe(s2) if s2 is not None else f"{row}|{prec}|C{C}|no-cell")
    if COUNTS["resolved_from"] is None:
        COUNTS["resolved_from"] = getattr(prov, "resolved_from", None) or "core"
    return out


def note_aside(reason: str):
    _bump("stock_calls")
    _bump("asides", reason)


def _adapter(module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative, direction):
    """Run TriMul for fpf_engines, or raise FPFFallback so upstream's forward runs."""
    from fpf_engines import FPFFallback

    if triangle_multiplicative != "cuequivariance" or module.c_z != module.c_hidden:
        raise FPFFallback("torch_path_class")
    if module.training:
        raise FPFFallback("training")
    add = bool(inplace_safe is True and _add_with_inplace)
    try:
        out = serve(module, z, mask, residual=add, site="fpf_exact")
    except Aside as a:
        note_aside(a.reason)
        raise FPFFallback(f"provider:{a.reason}"[:120])
    return out if add else out.to(z.dtype)


def trimul_out(
    module,
    z,
    mask=None,
    inplace_safe=False,
    _add_with_inplace=False,
    _inplace_chunk_size=256,
    triangle_multiplicative="torch",
):
    return _adapter(
        module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative, "outgoing"
    )


def trimul_in(
    module,
    z,
    mask=None,
    inplace_safe=False,
    _add_with_inplace=False,
    _inplace_chunk_size=256,
    triangle_multiplicative="torch",
):
    return _adapter(
        module, z, mask, inplace_safe, _add_with_inplace, _inplace_chunk_size, triangle_multiplicative, "incoming"
    )


def describe() -> dict:
    """Return the counters."""
    return {
        "word": WORD,
        "calls": int(COUNTS.get("calls") or 0),
        "rows": dict(COUNTS.get("rows") or {}),
        "stock_calls": int(COUNTS.get("stock_calls") or 0),
        "asides": dict(COUNTS.get("asides") or {}),
        "refusals": dict(COUNTS.get("refusals") or {}),
        "excluded": list(COUNTS.get("excluded") or []),
        "cells": dict(COUNTS.get("cells") or {}),
        "precisions": dict(COUNTS.get("precisions") or {}),
        "buckets": dict(COUNTS.get("buckets") or {}),
        "channels": dict(COUNTS.get("channels") or {}),
        "sites": dict(COUNTS.get("sites") or {}),
        "resolved_from": COUNTS.get("resolved_from"),
        "errors": dict(COUNTS.get("errors") or {}),
        "memo_pops": int(COUNTS.get("memo_pops") or 0),
        "memo_api": COUNTS.get("memo_api"),
    }


def reset_counts():
    for k in ("calls", "stock_calls", "memo_pops"):
        COUNTS[k] = 0
    for k in ("rows", "cells", "asides", "refusals", "precisions", "buckets", "channels", "sites"):
        COUNTS[k] = {}

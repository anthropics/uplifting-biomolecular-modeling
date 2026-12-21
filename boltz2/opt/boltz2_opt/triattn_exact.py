"""Run Boltz-2's exact-mode triangle attention with opt_core's exact kernel.

Enabled by `BOLTZ_TRIATTN_EXACT=1`. Calls that the kernel rejects fall back to cuEquivariance's
`triangle_attention`.
"""

import os
import sys
from typing import Any, Callable, Dict, List, Optional

from . import rowfloor as RF

TAG = "boltz2-opt"
NAME = "triattn_exact"
SWITCH = "BOLTZ_TRIATTN_EXACT"
WORD = "exact"
IMPL = "opt_core.kernels.triattn"
LEVERS = (NAME,)
LINE_SHAPE = ("bf16", 32, 4)  # Pair-track shape under autocast: bf16, head_dim 32, 4 heads.
LINE_TOKENS = 512  # Token count at which the startup log reports kernel selection.

_STATE: Dict[str, Any] = {
    "active": False,
    "applied": [],
    "facts": None,
    "stack": {},
    "row_at": {},
    "routed": {},
    "calls": 0,
    "served": 0,
    "refused": {},
    "errors": {},
    "rows": {},
}


def enabled(env: Optional[Dict[str, str]] = None) -> bool:
    return str((os.environ if env is None else env).get(SWITCH, "")).strip() == "1"


def variant(env: Optional[Dict[str, str]] = None) -> Optional[str]:
    return "1" if enabled(env) else None


def _tok(v) -> str:
    return str(v if v is not None else "-").replace(" ", "_") or "-"


def _kv(d: Dict[str, int]) -> str:
    return ",".join(f"{_tok(k)}:{n}" for k, n in sorted(d.items())) or "-"


def _stack(cc: Optional[str]) -> str:
    if cc not in _STATE["stack"]:
        try:
            from opt_core.kernels import triattn as T

            _STATE["stack"][cc] = str(T.exact_stack_key(cc))
        except Exception as e:  # noqa: BLE001
            _STATE["stack"][cc] = f"?:{type(e).__name__}"
    return _STATE["stack"][cc]


def _select_facts(cc: Optional[str], n_tokens: int) -> Dict[str, Any]:
    """Return opt_core's kernel choice for exact mode at `n_tokens`."""
    f: Dict[str, Any] = {"row": "-", "words": "", "refused": None, "fallback": None}
    if cc is None:
        f["refused"] = "no_card"
        return f
    try:
        from opt_core.kernels import triattn as T
    except Exception as e:  # noqa: BLE001
        f["refused"] = f"core:{type(e).__name__}"
        return f
    dt, D, H = LINE_SHAPE
    try:
        sel = T.select(cc, dt, D, H, int(n_tokens), "fwd", word=WORD, exact_stack=_stack(cc))
        f["row"] = str(sel.row)
        f["words"] = " ".join(w for w in str(T.describe(sel)).split() if not w.startswith(("row=", "word=")))
    except T.Refusal as e:
        f.update(row=str(e.fallback or "-"), refused=str(e.kind), fallback=e.fallback)
    except Exception as e:  # noqa: BLE001
        f["refused"] = f"select:{type(e).__name__}"
    return f


def _kernel_counts() -> Dict[str, Any]:
    try:
        from opt_core.kernels.triattn import exact_member as EM

        return dict(EM.counts())
    except Exception:  # noqa: BLE001
        return {}


def evidence() -> Optional[str]:
    try:
        from opt_core.kernels.triattn import exact_member as EM

        return str(EM.evidence_line())
    except Exception:  # noqa: BLE001
        return None


def _activate() -> None:
    if _STATE["active"]:
        return
    cc = RF.card_cc()
    f = {
        "word": WORD,
        "cc": cc,
        "stack": _stack(cc),
        "at": "%sxD%dxH%dxN%d" % (LINE_SHAPE[0], LINE_SHAPE[1], LINE_SHAPE[2], LINE_TOKENS),
    }
    f.update(_select_facts(cc, LINE_TOKENS))
    _STATE.update(active=True, applied=[NAME], facts=f)
    try:
        from opt_core import report as _report

        _report.register_exit_tally(TAG + "/" + NAME, line)
    except Exception:  # noqa: BLE001
        pass
    sys.stderr.write((line() or "") + "\n")


def _note_row(k) -> None:
    try:
        n = int(k.shape[-2])
    except Exception:  # noqa: BLE001
        n = 0
    row = _STATE["row_at"].get(n)
    if row is None:
        cc = (_STATE["facts"] or {}).get("cc")
        row = _STATE["row_at"][n] = _select_facts(cc, n)["row"] if (cc is not None and n > 0) else "-"
    _STATE["rows"][row] = _STATE["rows"].get(row, 0) + 1


def core_for(lib: Callable) -> Callable:
    """Return the attention function to use in place of `lib`, the cuEquivariance call."""
    if not enabled():
        return lib
    fn = _STATE["routed"].get(lib)
    if fn is not None:
        return fn
    _activate()
    from opt_core.kernels import triattn as T
    from opt_core.oom import is_oom

    def stock(q, k, v, bias, mask=None, scale=None):
        return lib(q, k, v, bias, mask, scale)

    def routed(q, k, v, bias, mask5, scale):
        _STATE["calls"] += 1
        try:
            out = T.triangle_attention(q, k, v, bias, mask5, scale, word=WORD, stock=stock)
        except T.Refusal as e:  # Run this call with the cuEquivariance kernel instead.
            kind = _tok(str(getattr(e, "kind", "") or type(e).__name__).split(":")[0])
            _STATE["refused"][kind] = _STATE["refused"].get(kind, 0) + 1
            return stock(q, k, v, bias, mask=mask5, scale=scale)
        except Exception as e:  # noqa: BLE001
            if not is_oom(e):
                name = type(e).__name__
                _STATE["errors"][name] = _STATE["errors"].get(name, 0) + 1
            raise
        _STATE["served"] += 1
        try:
            _note_row(k)
        except Exception:  # noqa: BLE001  # Statistics tracking must not fail a call that already succeeded.
            pass
        return out

    stock.__wrapped__ = lib
    routed.__wrapped__ = lib
    routed.stock = stock
    _STATE["routed"][lib] = routed
    return routed


def apply(spec: Optional[str] = None) -> List[str]:
    """Activate the optimization if enabled and return the names installed."""
    if not _STATE["applied"] and (enabled() if spec is None else str(spec).strip() == "1"):
        _activate()
    return list(_STATE["applied"])


def facts() -> Dict[str, Any]:
    return dict(_STATE["facts"] or {})


def census() -> Dict[str, Any]:
    return {
        "calls": _STATE["calls"],
        "served": _STATE["served"],
        "fallback": dict(_STATE["refused"]),
        "errors": dict(_STATE["errors"]),
        "rows": dict(_STATE["rows"]),
        "kernel": _kernel_counts(),
    }


def verdict() -> Dict[str, Any]:
    """Check that the optimization was applied and raised no errors."""
    if not _STATE["applied"]:
        return {"ok": False, "idle": False, "reason": "not applied"}
    if _STATE["errors"]:
        return {"ok": False, "idle": False, "reason": "errors=" + _kv(_STATE["errors"])}
    if _STATE["calls"] == 0:
        return {"ok": True, "idle": True, "reason": "no triangle attention call reached this optimization"}
    return {"ok": True, "idle": False, "reason": None}


def line() -> Optional[str]:
    if not _STATE["active"]:
        return None
    f = _STATE["facts"] or {}
    kc = _kernel_counts()
    parts = [f"[{TAG}] LEVER name={NAME} state=on word={WORD} row={_tok(f.get('row'))}"]
    if f.get("words"):
        parts.append(str(f["words"]))
    parts.append(f"cc={_tok(f.get('cc'))} stack={_tok(f.get('stack'))} at={f.get('at')}")
    if f.get("refused"):
        parts.append(f"refused={_tok(f['refused'])} fallback={_tok(f.get('fallback'))}")
    parts.append(
        f"calls={_STATE['calls']} served={_STATE['served']} refused={_kv(_STATE['refused'])} "
        f"errors={sum(_STATE['errors'].values())} rows={_kv(_STATE['rows'])} "
        f"kernel={kc.get('served', 0)}/{kc.get('calls', 0)} kernel_refused={_kv(dict(kc.get('refused') or {}))}"
    )
    parts.append(f"impl={IMPL} origin=core")
    return " ".join(parts)


def report() -> Dict[str, Any]:
    return {
        "applied": list(_STATE["applied"]),
        "disabled": {},
        "variant": "1" if _STATE["applied"] else None,
        "line": line(),
        "census": census() if _STATE["active"] else None,
        "gate": verdict() if _STATE["applied"] else None,
        "facts": facts(),
        "evidence": evidence(),
        "impl": IMPL,
        "patched": [],
    }

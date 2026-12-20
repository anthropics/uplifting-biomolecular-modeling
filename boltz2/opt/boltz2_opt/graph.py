"""Capture and replay Boltz-2 trunk modules as CUDA graphs.

Covers the Pairformer stacks, the template pair stack and the MSA module. The mode sets
`BOLTZ_GRAPH_TRUNK` to the modules to capture. Apply this before `boltz_trunk_levers` to keep that
module's per-call host sync outside the capture.
"""

import os
import sys
from typing import Any, Dict, List, Optional

TAG = "boltz2-opt"
NAME = "graph_trunk"
SWITCH = "BOLTZ_GRAPH_TRUNK"
LEVERS = ("graph_trunk",)
_STATE: Dict[str, Any] = {"mod": None, "applied": [], "units": ()}


def _impl():
    """Import the graph implementation module from opt/forward/graph."""
    if _STATE["mod"] is None:
        here = os.path.dirname(os.path.abspath(__file__))
        d = os.path.normpath(os.path.join(here, "..", "forward", "graph"))
        if "boltz_graph_trunk" in sys.modules:
            _STATE["mod"] = sys.modules["boltz_graph_trunk"]
        else:
            if d not in sys.path:
                sys.path.insert(0, d)
            import boltz_graph_trunk as M  # noqa: E402

            _STATE["mod"] = M
    return _STATE["mod"]


def requested(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(SWITCH, "").strip().lower() not in ("", "0", "off", "none")


def apply(spec: Optional[str] = None) -> List[str]:
    """Install the CUDA graph patches (idempotent). `spec` overrides `BOLTZ_GRAPH_TRUNK`."""
    if _STATE["applied"]:
        return list(_STATE["applied"])
    if spec is None and not requested():
        return []
    M = _impl()
    units = M.apply(spec)
    _STATE["units"] = tuple(units)
    _STATE["applied"] = list(LEVERS) if units else []
    sys.stderr.write((line() or f"[{TAG}] LEVER name={NAME} state=skipped reason=no_units") + "\n")
    try:
        from opt_core import report as _report

        _report.register_exit_tally(TAG + "/" + NAME, line)
    except Exception:  # noqa: BLE001
        pass
    return list(_STATE["applied"])


def line() -> Optional[str]:
    M = _STATE["mod"]
    if M is None:
        return None
    r = M.report()
    c = r.get("census") or {}
    tot = lambda w: sum(v for u in c.values() for k, v in u.items() if k == w or k.startswith(w + ":"))  # noqa: E731
    eager = {k: v for u in c.values() for k, v in u.items() if k.startswith("eager:")}
    words = ",".join(f"{k[6:]}:{v}" for k, v in sorted(eager.items())) or "none"
    g = r.get("gate") or {}
    state = "on" if r.get("applied") else "skipped"
    return (
        f"[{TAG}] LEVER name={NAME} state={state} units={','.join(r.get('applied') or []) or 'none'} "
        f"replayed={tot('replayed')} captured={tot('captured')} eager={sum(eager.values())} eager_by={words} "
        f"capture_s={r.get('capture_s_total')} pool_gib_max={r.get('pool_gib_max')} "
        f"evicted={r.get('generations_evicted')} min_tokens={r.get('min_tokens')} max_tokens={r.get('max_tokens')} "
        f"errors={','.join(f'{k}:{v}' for k, v in sorted((r.get('errors') or {}).items())) or 'none'} "
        f"gate={'ok' if g.get('ok') else 'refused'}"
        + (f" templ_served={(c.get('templ') or {}).get('served', 0)}" if "templ" in (r.get("applied") or []) else "")
        + (
            f" bodies={','.join(f'{u}:{b}' for u, b in sorted((r.get('bodies') or {}).items()))}"
            if r.get("bodies")
            else ""
        )
        + (
            f" mask_predicate={r.get('mask_predicate', 0)} primed_missing={r.get('primed_missing', 0)}"
            if any(str(b) != "stock" for b in (r.get("bodies") or {}).values())
            else ""
        )
        + (f" idle=1" if g.get("idle") else "")
    )


def verdict() -> Dict[str, Any]:
    M = _STATE["mod"]
    if M is None:
        return {"ok": False, "idle": False, "reason": "not applied"}
    return M.verdict()


def census() -> Optional[Dict[str, Any]]:
    M = _STATE["mod"]
    return None if M is None else M.census()


def report() -> Dict[str, Any]:
    M = _STATE["mod"]
    if M is None:
        return {"applied": [], "disabled": {}, "line": None, "census": None, "gate": None, "patched": []}
    r = M.report()
    patched = [f"{u}" for u in r.get("applied") or []]
    return {
        "applied": list(_STATE["applied"]),
        "units": list(r.get("applied") or []),
        "disabled": {},
        "line": line(),
        "census": r.get("census"),
        "gate": r.get("gate"),
        "patched": patched,
        "captures": r.get("captures"),
        "capture_s_total": r.get("capture_s_total"),
        "pool_gib_max": r.get("pool_gib_max"),
        "static_gib": r.get("static_gib"),
        "generations_evicted": r.get("generations_evicted"),
        "resident": r.get("resident"),
        "errors": r.get("errors"),
        "min_tokens": r.get("min_tokens"),
        "max_tokens": r.get("max_tokens"),
        "keep": r.get("keep"),
        "templ_patched": r.get("templ_patched"),
        "refused": r.get("refused"),
        "policy": r.get("policy"),
        "prime_rng_checks": r.get("prime_rng_checks"),
        "switch": SWITCH,
        "spec": r.get("spec"),
        "bodies": r.get("bodies") or {},
        "mask_predicate": r.get("mask_predicate", 0),
        "primed_missing": r.get("primed_missing", 0),
        "src_sha": r.get("src_sha") or {},
    }

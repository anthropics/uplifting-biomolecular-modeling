"""Apply exact optimizations to Boltz-2, mainly its chunked MSA-module inference paths.

Patches `Transition` (chunked branch only), `PairWeightedAveraging` (chunk_heads branch) and
`OuterProductMean` using verbatim boltz 2.2.1 bodies with the redundant repeats removed.
Optimizations are chosen by a comma-separated list in `BOLTZ_WASTE`.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Any, Dict, List, Optional

SWITCH = "BOLTZ_WASTE"
SRC = "forward/exact_speedups"
MODULE = "boltz_waste_levers"
UNITS: Dict[str, str] = {
    "chunkcast": "waste_chunkcast",
    "opmmask": "waste_opmmask",
    "opmdiv": "waste_opmdiv",
    "ctorskip": "waste_ctorskip",
}
LEVERS = tuple(UNITS.values())
_STATE: Dict[str, Any] = {"requested": [], "applied": [], "module": None, "error": None}


def _env(environ=None):
    return os.environ if environ is None else environ


def units(environ=None) -> List[str]:
    """Return the optimizations named in `BOLTZ_WASTE`, raising ValueError on unknown ones."""
    raw = [t.strip().lower() for t in (_env(environ).get(SWITCH) or "").split(",") if t.strip()]
    if raw in (["off"], ["0"]):
        return []
    bad = [t for t in raw if t not in UNITS]
    if bad:
        raise ValueError(
            f"{SWITCH}={_env(environ).get(SWITCH)!r}: unknown optimization(s) {bad}, expected any of {'|'.join(UNITS)}"
        )
    return [u for u in UNITS if u in raw]


def requested(environ=None) -> bool:
    return bool(units(environ))


def problems(environ=None) -> List[str]:
    out: List[str] = []
    try:
        units(environ)
    except ValueError as e:
        out.append(str(e))
    from .stack import kit_path

    for rel in (f"{SRC}/{MODULE}.py", f"{SRC}/aligncap.py"):
        if not os.path.isfile(kit_path(rel)):
            out.append(f"{rel}: file not found (required by the WASTE optimizations)")
    return out


def _load():
    """Import the bundled module from its own file, not from sys.path."""
    if _STATE["module"] is not None:
        return _STATE["module"]
    from .stack import kit_path

    mod = sys.modules.get(MODULE)
    if mod is None:
        path = kit_path(f"{SRC}/{MODULE}.py")
        spec = importlib.util.spec_from_file_location(MODULE, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[MODULE] = mod
        spec.loader.exec_module(mod)
    _STATE["module"] = mod
    return mod


def apply(environ=None) -> List[str]:
    """Install the requested optimizations and return their names, including skipped ones.

    Raises on unknown names or an unsupported boltz version or source.
    """
    req = units(environ)
    _STATE["requested"] = list(req)
    if not req:
        _STATE["applied"] = []
        return []
    mod = _load()
    env = dict(_env(environ))
    env["BOLTZ_WASTE_VERBOSE"] = "0"
    got = list(mod.apply(env))
    _STATE["applied"] = [UNITS[u] for u in got if u in UNITS]
    sys.stderr.write(
        f"[boltz2-opt] WASTE units={','.join(got) or '-'} levers={','.join(_STATE['applied']) or '-'} "
        f"patched={','.join(mod.report().get('patched') or []) or '-'}\n"
    )
    return list(_STATE["applied"])


def unit_state(unit: str, rep: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    rep = rep if rep is not None else report()
    st = dict(((rep.get("module") or {}).get("state") or {}).get(unit) or {"state": "off", "reason": "not applied"})
    return st


def verdict(rep: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Check that each requested optimization is enabled or was skipped with a reason.

    Also fails if the bundled module's own check fails.
    """
    mod = _STATE["module"]
    if mod is None:
        return {
            "ok": not _STATE["requested"],
            "idle": True,
            "reason": (None if not _STATE["requested"] else "not_applied"),
        }
    ok, word = mod.verdict()
    if not ok:
        return {"ok": False, "idle": False, "reason": word}
    m = mod.report()
    for u in _STATE["requested"]:
        st = (m.get("state") or {}).get(u) or {}
        if st.get("state") not in ("on", "skipped"):
            return {"ok": False, "idle": False, "reason": f"{u}:{st.get('state') or 'absent'}"}
        if st.get("state") == "skipped" and not (st.get("reason") or st.get("skipped")):
            return {"ok": False, "idle": False, "reason": f"{u}:skipped_without_reason"}
    stats = m.get("stats") or {}
    idle = not any(int(v or 0) for k, v in stats.items() if k.endswith("_calls"))
    return {"ok": True, "idle": idle, "reason": None}


def report() -> Dict[str, Any]:
    mod = _STATE["module"]
    m = mod.report() if mod is not None else None
    return {
        "applied": list(_STATE["applied"]),
        "requested": list(_STATE["requested"]),
        "switch": SWITCH,
        "units": {u: UNITS[u] for u in UNITS},
        "module": m,
        "lines": (mod.lever_lines() if mod is not None else []),
        "gate": verdict(),
        "patched": list((m or {}).get("patched") or []),
    }

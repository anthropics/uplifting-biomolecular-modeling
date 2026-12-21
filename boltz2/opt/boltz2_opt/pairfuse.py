"""Run Boltz-2's pair stacks through a fused driver that keeps one copy of the pair tensor.

BOLTZ_PAIRFUSE sets the pair tensor's dtype (for example bf16), and `off` disables the driver.

Call `apply()` after importing `boltz.model.modules.trunkv2` and before applying
`boltz_trunk_levers`, whose wrappers then wrap the patched forwards.
"""

import os
import sys
from typing import Any, Dict, List, Optional

TAG = "boltz2-opt"
NAME = "pairfuse"
SWITCH = "BOLTZ_PAIRFUSE"
VARIANTS = ("bf16", "f16", "fp32")
OFF_WORD = "off"
LEVERS = (NAME,)
KIT_DIR = "forward/pairfuse"
EXPECTED = ("kernels_off", "below_min_tokens", "c:64")  # Fallback reasons that don't fail `verdict()`.

_STATE: Dict[str, Any] = {"driver": None, "applied": [], "variant": None, "disposed": {}}
LINE_OFF = f"[{TAG}] LEVER name=LOCAL.boltz2.pairfuse state=off reason=ablation"


def variant(environ=None) -> Optional[str]:
    """Return the BOLTZ_PAIRFUSE value if it names a known dtype, else None."""
    env = os.environ if environ is None else environ
    v = env.get(SWITCH, "").strip().lower()
    return v if v.split(",")[0].strip() in VARIANTS else None


def requested(environ=None) -> bool:
    return variant(environ) is not None


def named_off(environ=None) -> bool:
    env = os.environ if environ is None else environ
    return env.get(SWITCH, "").strip().lower() == OFF_WORD


def dispositions() -> Dict[str, str]:
    """Return optimizations disabled by BOLTZ_PAIRFUSE=off, with their reasons."""
    return dict(_STATE["disposed"])


def _driver():
    d = _STATE["driver"]
    if d is None:
        from . import stack

        p = stack.kit_path(KIT_DIR)
        if not os.path.isdir(p):
            raise RuntimeError(f"{NAME}: driver directory {p} not found in this kit checkout")
        if p not in sys.path:
            sys.path.insert(0, p)
        import bz_pairfuse as d  # noqa: E402

        if os.path.realpath(os.path.dirname(d.__file__)) != os.path.realpath(p):
            raise RuntimeError(f"{NAME}: bz_pairfuse was imported from {d.__file__}, expected the kit directory {p}")
        _STATE["driver"] = d
    return d


def apply(spec: Optional[str] = None) -> List[str]:
    """Install the driver's class-level hooks once.

    `spec` overrides BOLTZ_PAIRFUSE if given.
    """
    if _STATE["applied"]:
        return list(_STATE["applied"])
    if spec is None and named_off():
        _STATE["disposed"] = {NAME: "off:ablation"}
        _STATE["variant"] = OFF_WORD
        print(LINE_OFF, file=sys.stderr, flush=True)
        return []
    v = (
        variant()
        if spec is None
        else (str(spec).strip().lower() if str(spec).strip().lower().split(",")[0] in VARIANTS else None)
    )
    if v is None:
        return []
    d = _driver()
    d.apply(v)
    _STATE["variant"] = v
    _STATE["applied"] = [NAME]
    return list(_STATE["applied"])


def remove() -> None:
    if _STATE["driver"] is not None:
        _STATE["driver"].remove()
    _STATE["applied"] = []


def verdict() -> Dict[str, Any]:
    d = _STATE["driver"]
    if d is None or not _STATE["applied"]:
        return {"ok": False, "idle": False, "reason": "not applied"}
    g = d.gate()
    unexpected = [
        k
        for k in d.STATS["fallback"]
        if k not in EXPECTED and not k.startswith("c:") and not (hasattr(d, "declared") and d.declared(k))
    ]
    if g["ok"] and unexpected:
        return {"ok": False, "idle": False, "reason": "unexpected fallback: " + ",".join(sorted(unexpected))}
    return g


def line() -> Optional[str]:
    d = _STATE["driver"]
    return None if d is None else d.line()


def census() -> Optional[Dict[str, Any]]:
    d = _STATE["driver"]
    if d is None:
        return None
    st = d.STATS
    return {
        "served": dict(st["served_by"]),
        "served_total": st["stack_served"],
        "calls": st["stack_calls"],
        "layers": st["layers"],
        "noseq_layers": st["noseq_layers"],
        "fallback": dict(st["fallback"]),
        "sites": dict(st["sites"]),
        "errors": dict(st["errors"]),
        "shapes": dict(st["shapes"]),
        "mask_trivial": st["mask_trivial"],
        "mask_real": st["mask_real"],
        "first_served": st["first_served"],
        "alloc": dict(st["alloc"]),
        "core_cells": dict(st.get("core_cells") or {}),
        "handed": dict(st.get("handed") or {}),
        "core_routes": (d._core_routes() if hasattr(d, "_core_routes") else {}),
        "picks": dict(d._STATE.get("picks") or {}),
    }


def report() -> Dict[str, Any]:
    d = _STATE["driver"]
    if _STATE["disposed"]:
        return {
            "applied": [],
            "disabled": dict(_STATE["disposed"]),
            "line": LINE_OFF,
            "census": None,
            "gate": {"ok": True, "idle": True, "reason": "off:ablation"},
            "patched": [],
            "variant": OFF_WORD,
            "expected": list(EXPECTED),
        }
    if d is None or not _STATE["applied"]:
        return {"applied": [], "disabled": {}, "line": None, "census": None, "gate": None, "patched": []}
    r = d.report()
    return {
        "applied": list(_STATE["applied"]),
        "disabled": {},
        "line": d.line(),
        "census": census(),
        "gate": verdict(),
        "patched": r.get("patched", []),
        "variant": _STATE["variant"],
        "residency": r.get("residency"),
        "providers": r.get("providers"),
        "picks": r.get("picks"),
        "core_gate": r.get("core_gate"),
        "expected": list(EXPECTED),
        "fp32_rows_admitted": r.get("fp32_rows_admitted"),
        "torch": r.get("torch"),
    }

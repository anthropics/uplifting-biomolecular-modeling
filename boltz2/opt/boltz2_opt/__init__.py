"""Python interface to the Boltz-2 inference optimizations.

Optimized modes run only through the `boltz2-opt` CLI. `enable()` checks a mode but does not activate it.
"""

from __future__ import annotations

from typing import Optional

__version__ = "0.3.36"
__all__ = ["enable", "status", "MODES", "ActivationError", "registry", "modes", "stack", "manifest"]


class ActivationError(RuntimeError):
    """Raised when a mode cannot be activated in this process."""


_LAST: dict = {}


def enable(mode: str, *, strict: bool = False, trigger: Optional[str] = None) -> dict:
    """Check `mode` on this machine and return an activation report.

    Only one mode may be requested per process. With `strict=True`, raise `ActivationError` unless
    the call repeats the earlier request or is a first request for `off`.
    """
    from ._core_gate import gate
    from ._autoload import TAG, require_core

    gate(__file__, TAG)
    require_core()
    from . import modes, report as rep, stack

    global _LAST
    try:
        row = modes.resolve(mode)
    except ValueError as e:
        r = _inactive(str(mode), str(e), trigger)
        return _finish(r, strict)
    m = row["mode"]
    if _LAST and _LAST.get("requested"):
        if _LAST["requested"] == m:
            return dict(_LAST)
        r = _inactive(
            m,
            f"mode {_LAST['requested']!r} was already requested in this process (only one mode is allowed per process)",
            trigger,
        )
        return _finish(r, strict)
    if m == "off":
        r = _inactive(
            m,
            "mode off: no optimizations applied (`boltz2-opt pred --mode off` runs the original Boltz-2 CLI)",
            trigger,
        )
        r["requested"] = m
        _LAST = r
        return _finish(r, strict=False)
    stack.arm_instance_counter()
    plan = stack.gate(m, need_gpu=True)
    late = stack.late_activation_block()
    if late:
        r = _inactive(m, f"late activation not supported: {late}", trigger, plan)
    elif plan["reasons"]:
        r = _inactive(m, "; ".join(plan["reasons"]), trigger, plan)
    else:
        r = _inactive(m, f"mode {m} cannot be enabled in-process: {row['cli_route']}", trigger, plan)
        r["gated"] = True
    r["requested"] = m
    _LAST = r
    return _finish(r, strict)


def _inactive(mode: str, reason: str, trigger: Optional[str], plan: Optional[dict] = None) -> dict:
    from . import modes, stack

    r = {
        "active": False,
        "mode": mode,
        "reason": reason,
        "pinned_route": modes.PINNED_ROUTE,
        "gated": False,
        "trigger": trigger,
        "package_version": __version__,
        "levers_applied": [],
        "levers_fallback": [],
        "partial": False,
        "gpu": (plan or {}).get("gpu", {}) and (plan or {}).get("gpu", {}).get("name"),
        "boltz_version": ((plan or {}).get("pins") or {}).get("version"),
    }
    if plan is not None:
        r["plan"] = {
            k: plan[k] for k in ("mode", "tier", "route", "levers", "env", "worker_base", "stage", "reasons", "cache")
        }
    return r


def _finish(r: dict, strict: bool) -> dict:
    from . import report as rep

    rep.say(rep.not_active_line(r["reason"]))
    if strict:
        raise ActivationError(r["reason"])
    return dict(r)


def status() -> dict:
    """Return the last activation report."""
    return dict(_LAST) if _LAST else {"active": False, "reason": "no activation requested", "mode": None}


def _reset_for_tests() -> None:
    global _LAST
    _LAST = {}


def __getattr__(name):
    if name in ("registry", "modes", "stack", "manifest"):
        import importlib

        return importlib.import_module(f".{name}", __name__)
    if name == "MODES":
        from .modes import MODES

        return MODES
    raise AttributeError(name)

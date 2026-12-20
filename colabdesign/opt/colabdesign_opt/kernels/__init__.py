"""Kernel optimizations, and helpers that print or check their statistics at exit."""

from __future__ import annotations

import atexit
from typing import Callable, Dict, List

from opt_core import report as _core_report

from .. import registry
from ..names import TAG

_PRINTERS: Dict[str, Callable[[], str]] = {}


def _warn_of_fallbacks() -> None:
    """Warn about each kernel that fell back to slower code for an unexpected reason."""
    from .. import evidence, report

    record = evidence.classify(exit_lines().splitlines(), evidence.CENSUS_LEVERS)
    for lever, (_, expected) in evidence.CENSUS_LEVERS.items():
        if why := [r for r in record.get(f"{lever}_fallback_by") or () if not evidence._declared(r, expected)]:
            report.log(f"WARNING: the speed-up {lever} left some or all of its work to slower code ({', '.join(why)})")


def register_exit_line(lever: str, line_of: Callable[[], str]) -> bool:
    """Register a function returning an optimization's statistics line for use at exit."""
    if lever not in registry.LEVERS:
        raise ValueError(f"lever {lever!r} is not registered (registry.LEVERS)")
    new = lever not in _PRINTERS
    _PRINTERS[lever] = line_of
    from ..report import verbose

    if verbose():
        _core_report.register_exit_tally(TAG, exit_lines)
    else:
        atexit.unregister(_warn_of_fallbacks)
        atexit.register(_warn_of_fallbacks)
    return new


def exit_lines() -> str:
    return "\n".join(_PRINTERS[l]() for l in registry.ORDER if l in _PRINTERS)


def registered() -> List[str]:
    return [l for l in registry.ORDER if l in _PRINTERS]


def reset_for_tests() -> None:
    _PRINTERS.clear()

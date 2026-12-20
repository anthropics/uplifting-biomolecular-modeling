"""Check a sampling loop's fallback counters against per-key maximums."""

from __future__ import annotations

from typing import Mapping


def census_gate(observed: Mapping, expected: Mapping, name: str = "loop_census"):
    """Return a failed Gate if any expected counter is missing or above its maximum."""
    from opt_core.gates import Gate

    missing = sorted(k for k in expected if k not in observed)
    over = {k: (observed[k], v) for k, v in expected.items() if k in observed and _num(observed[k]) > _num(v)}
    if missing or over:
        parts = [f"{k}: observed {o} > expected {e}" for k, (o, e) in sorted(over.items())]
        parts += [f"{k}: not observed" for k in missing]
        return Gate(
            name=name,
            ok=False,
            reason="loop counter check failed: " + ", ".join(parts),
            details={"over": over, "missing": missing},
        )
    return Gate(name=name, ok=True, details={"checked": sorted(expected)})


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        raise TypeError(f"expected a numeric count, got {v!r}") from None

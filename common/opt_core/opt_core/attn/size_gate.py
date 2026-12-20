"""Decide per call, by input size, whether an optimized kernel runs.

Calls outside the inclusive range are gated and run upstream code. A fallback is a call inside the
range whose kernel could not run.
"""

from __future__ import annotations

import os
import threading
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

SERVED = "served"
GATED_LT_MIN = "gated:lt_min"
GATED_GT_MAX = "gated:gt_max"
FALLBACK_PREFIX = "fallback:"


@dataclass(frozen=True)
class Decision:
    served: bool
    event: str
    n: int
    bound: Optional[int] = None
    measured: bool = True

    @property
    def word(self) -> str:
        if self.event == SERVED or self.bound is None:
            return self.event
        if self.measured:
            return f"{self.event}(measured_{self.bound})"
        return f"{self.event}(unmeasured_{'above' if self.event == GATED_GT_MAX else 'below'}_{self.bound})"


@dataclass
class SizeGate:
    """Named inclusive size range that counts every decision."""

    name: str
    min_tokens: Optional[int] = None
    max_tokens: Optional[int] = None
    source: str = "default"
    min_measured: bool = True
    max_measured: bool = False
    _counts: Counter = field(default_factory=Counter, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def __post_init__(self) -> None:
        for k, v in (("min_tokens", self.min_tokens), ("max_tokens", self.max_tokens)):
            if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 0):
                raise ValueError(f"SizeGate {self.name!r}: {k} must be a non-negative int or None, got {v!r}")
        if self.min_tokens is not None and self.max_tokens is not None and self.min_tokens > self.max_tokens:
            raise ValueError(f"SizeGate {self.name!r}: min_tokens {self.min_tokens} > max_tokens {self.max_tokens}")
        if not self.name or any(c in self.name for c in " ,="):
            raise ValueError(f"SizeGate name must be non-empty without spaces, commas or '=': {self.name!r}")

    def admits(self, n: int) -> bool:
        if self.min_tokens is not None and n < self.min_tokens:
            return False
        if self.max_tokens is not None and n > self.max_tokens:
            return False
        return True

    def decide(self, n: int) -> Decision:
        """Check whether size `n` is in range and count the result."""
        bound, measured = None, True
        if self.min_tokens is not None and n < self.min_tokens:
            ev, bound, measured = GATED_LT_MIN, self.min_tokens, self.min_measured
        elif self.max_tokens is not None and n > self.max_tokens:
            ev, bound, measured = GATED_GT_MAX, self.max_tokens, self.max_measured
        else:
            ev = SERVED
        with self._lock:
            self._counts[ev] += 1
        return Decision(served=(ev == SERVED), event=ev, n=int(n), bound=bound, measured=measured)

    def fallback(self, reason: str, rebook: bool = True) -> str:
        """Count a call inside the range as a fallback under `reason`.

        Pass `rebook=False` if `decide` was not called first.
        """
        reason = str(reason or "unnamed").replace(" ", "_").replace(",", ";").replace("=", ":")
        ev = FALLBACK_PREFIX + reason
        with self._lock:
            if rebook:
                if self._counts[SERVED] <= 0:
                    raise RuntimeError(
                        f"SizeGate {self.name!r}: fallback({reason!r}) was called but no served call was counted"
                    )
                self._counts[SERVED] -= 1
            self._counts[ev] += 1
        return ev

    def reset(self) -> Dict[str, int]:
        with self._lock:
            old = dict(self._counts)
            self._counts.clear()
        return old

    def census(self) -> dict:
        """Return the decision counts, with gated and fallback calls split by reason."""
        with self._lock:
            c = dict(self._counts)
        gated_by = {k[len("gated:") :]: v for k, v in c.items() if k.startswith("gated:") and v}
        fallback_by = {k[len(FALLBACK_PREFIX) :]: v for k, v in c.items() if k.startswith(FALLBACK_PREFIX) and v}
        served = c.get(SERVED, 0)
        gated = sum(gated_by.values())
        fallback = sum(fallback_by.values())
        return {
            "name": self.name,
            "min": self.min_tokens,
            "max": self.max_tokens,
            "source": self.source,
            "calls": served + gated + fallback,
            "served": served,
            "gated": gated,
            "gated_by": gated_by,
            "fallback": fallback,
            "fallback_by": fallback_by,
        }

    def bounds_word(self) -> str:
        parts = []
        if self.min_tokens is not None:
            parts.append(f"min{self.min_tokens}")
        if self.max_tokens is not None:
            parts.append(f"max{self.max_tokens}")
        return ":".join(parts) or "any"

    def evidence(self, key_prefix: str = "gate.") -> List[tuple]:
        c = self.census()
        pairs = [
            (key_prefix + self.name, self.bounds_word()),
            ("calls", c["calls"]),
            ("served", c["served"]),
            ("gated", c["gated"]),
            ("fallback", c["fallback"]),
        ]
        if c["fallback_by"]:
            pairs.append(("fallback_by", dict(sorted(c["fallback_by"].items()))))
        return pairs

    def lever_evidence(self) -> List[tuple]:
        c = self.census()
        pairs = [("served", c["served"]), ("fallback", c["fallback"])]
        if c["fallback_by"]:
            pairs.append(("fallback_by", dict(sorted(c["fallback_by"].items()))))
        if self.min_tokens is not None:
            pairs.append(("min_tokens", self.min_tokens))
            if not self.min_measured:
                pairs.append(("min_kind", "unmeasured"))
        if self.max_tokens is not None:
            pairs.append(("max_tokens", self.max_tokens))
            if not self.max_measured:
                pairs.append(("max_kind", "unmeasured"))
        pairs += [("gated", c["gated"]), ("calls", c["calls"])]
        return pairs

    def fields(self, key_prefix: str = "gate.") -> str:
        from opt_core import report

        return report.kv(*self.evidence(key_prefix))

    def problems(
        self, expect_served_min: Optional[int] = None, allow_fallback: bool = False, expect_calls: Optional[int] = None
    ) -> List[str]:
        """Return error messages for unexpected fallbacks or call counts."""
        c = self.census()
        out = []
        if c["fallback"] and not allow_fallback:
            out.append(
                f"size check {self.name}: {c['fallback']} call(s) within the verified size range used the fallback: "
                f"{sorted(c['fallback_by'].items())}"
            )
        if expect_served_min is not None and c["served"] < expect_served_min:
            out.append(
                f"size check {self.name}: the optimization handled {c['served']} call(s), but the mode expects at "
                f"least {expect_served_min}"
            )
        if expect_calls is not None and c["calls"] != expect_calls:
            out.append(f"size check {self.name}: {c['calls']} call(s) reached the check, expected {expect_calls}")
        return out


def parse_bound(text: Optional[str], var: str) -> Optional[int]:
    """Parse a bound, where empty, `none`, `off` or `unbounded` mean no bound."""
    if text is None:
        return None
    s = str(text).strip().lower()
    if s in ("", "none", "off", "unbounded"):
        return None
    try:
        v = int(s, 10)
    except ValueError:
        raise ValueError(f"{var}={text!r}: expected a non-negative integer or none/off") from None
    if v < 0:
        raise ValueError(f"{var}={text!r}: expected a non-negative integer")
    return v


def from_env(
    name: str,
    min_var: Optional[str] = None,
    default_min: Optional[int] = None,
    max_var: Optional[str] = None,
    default_max: Optional[int] = None,
    environ: Optional[Mapping[str, str]] = None,
) -> SizeGate:
    """Build a gate from default bounds that environment variables may override."""
    env = os.environ if environ is None else environ
    lo, hi, src = default_min, default_max, []
    if min_var and env.get(min_var) is not None:
        lo = parse_bound(env.get(min_var), min_var)
        src.append(min_var)
    if max_var and env.get(max_var) is not None:
        hi = parse_bound(env.get(max_var), max_var)
        src.append(max_var)
    return SizeGate(name=name, min_tokens=lo, max_tokens=hi, source=("env:" + "+".join(src)) if src else "default")


def fields_of(gates, key_prefix: str = "gate.") -> str:
    return " ".join(g.fields(key_prefix) for g in gates)

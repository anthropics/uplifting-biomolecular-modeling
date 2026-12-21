"""Check at runtime whether a faster implementation is bit-identical to the reference.

Bit equality depends on the GPU, library version and shapes, so check each shape the job will use.
"""

from __future__ import annotations

import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import report
from ..oom import is_oom

__all__ = ["IdentityProbe", "ProbeClosed"]

IMPL = "identity_probe"


class ProbeClosed(RuntimeError):
    """Raised when a shape is checked after `decide()` has been called."""


class IdentityProbe:
    """Compare a candidate implementation with the reference and decide which to use."""

    def __init__(self, name: str, *, log: Optional[Callable[[str], None]] = None):
        self.name = str(name)
        self._log = log
        self._lock = threading.RLock()
        self.cells: List[Dict[str, Any]] = []
        self.policy: Optional[str] = None
        self.verdict: Optional[bool] = None
        self.ok_keys: set = set()
        self.stats_ = {"served": 0, "reference": 0, "unprobed": 0, "undecided": 0}

    def _say(self, line: str) -> None:
        if self._log is not None:
            self._log(f"[probe:{self.name}] {line}")

    @staticmethod
    def _key(key) -> str:
        if isinstance(key, (tuple, list)):
            return "x".join(str(k) for k in key)
        return str(key)

    def cell(self, key, candidate: Callable[[], Any], reference: Callable[[], Any]) -> bool:
        """Run both implementations and return whether their outputs are bit-identical."""
        from ..capture.graphs import bitwise_equal, max_abs_diff  # noqa: PLC0415

        k = self._key(key)
        with self._lock:
            if self.policy is not None:
                raise ProbeClosed(f"{self.name}: cannot probe shape {k} after decide() has been called")
            ref = reference()
            rec: Dict[str, Any] = {"key": k, "ok": False, "max_abs_diff": None, "error": None}
            try:
                cand = candidate()
            except Exception as e:  # noqa: BLE001  # Record a failure as a mismatch, but let OOM errors propagate.
                if is_oom(e):
                    raise
                rec["error"] = type(e).__name__
                self.cells.append(rec)
                self._say(
                    f"shape {k}: the optimized implementation raised {rec['error']}, counting it as not identical"
                )
                return False
            rec["ok"] = bool(bitwise_equal(cand, ref))
            if not rec["ok"]:
                rec["max_abs_diff"] = max_abs_diff(cand, ref)
            self.cells.append(rec)
            return rec["ok"]

    def decide(self, policy: str = "all") -> bool:
        """Decide once whether to use the candidate, overall (`all`) or per shape (`per_cell`)."""
        if policy not in ("all", "per_cell"):
            raise ValueError("policy must be 'all' or 'per_cell'")
        with self._lock:
            if self.policy is not None:
                return bool(self.verdict)
            self.policy = policy
            good = {c["key"] for c in self.cells if c["ok"]}
            bad = [c for c in self.cells if not c["ok"]]
            if policy == "all":
                self.verdict = bool(self.cells) and not bad
                self.ok_keys = {c["key"] for c in self.cells} if self.verdict else set()
            else:
                self.ok_keys = good
                self.verdict = bool(good)
            worst = max((c["max_abs_diff"] or 0.0 for c in bad), default=0.0)
            if self.verdict and not bad:
                self._say(
                    f"PROBE PASS (all {len(self.cells)} shapes bit-identical): using the optimized implementation"
                )
            elif self.verdict:
                self._say(
                    f"PROBE PARTIAL ({len(bad)}/{len(self.cells)} shapes not bit-identical, max "
                    f"difference {worst:.3g}): optimizing {len(good)} shape(s) and using the reference "
                    "implementation for the rest"
                )
            else:
                self._say(
                    f"PROBE FAIL ({len(bad)}/{len(self.cells)} shapes not bit-identical, max difference {worst:.3g}): "
                    "using the reference implementation for the whole job. Outputs are still exact."
                )
            return bool(self.verdict)

    def serve(self, key=None) -> bool:
        """Return whether to use the candidate for `key`."""
        with self._lock:
            if self.policy is None:
                self.stats_["undecided"] += 1
                self.stats_["reference"] += 1
                return False
            k = self._key(key) if key is not None else None
            if k is not None and k not in {c["key"] for c in self.cells}:
                self.stats_["unprobed"] += 1
                self.stats_["reference"] += 1
                return False
            use = bool(self.verdict) and (k is None or k in self.ok_keys)
            self.stats_["served" if use else "reference"] += 1
            return use

    def word(self) -> str:
        if self.policy is None:
            return "undecided"
        bad = sum(1 for c in self.cells if not c["ok"])
        if not self.cells:
            return "no_cells"
        if not bad:
            return "pass"
        return "partial" if self.verdict else "fail"

    def stats(self) -> dict:
        with self._lock:
            bad = [c for c in self.cells if not c["ok"]]
            d = dict(self.stats_)
            d.update(
                name=self.name,
                probe=self.word(),
                policy=self.policy,
                cells=len(self.cells),
                bad=len(bad),
                maxabs=max((c["max_abs_diff"] or 0.0 for c in bad), default=0.0),
                bad_keys=[c["key"] for c in bad],
                errors=sorted({c["error"] for c in self.cells if c["error"]}),
            )
            return d

    def fields(self) -> List[Tuple[str, Any]]:
        s = self.stats()
        return [
            ("probe", s["probe"]),
            ("cells", s["cells"]),
            ("bad", s["bad"]),
            ("maxabs", f"{s['maxabs']:.3g}"),
            ("policy", s["policy"] or "none"),
            ("served", s["served"]),
            ("reference", s["reference"]),
            ("unprobed", s["unprobed"]),
            ("undecided", s["undecided"]),
        ]

    def line(self, tag: str, name: Optional[str] = None, strategy: Optional[str] = None) -> str:
        w = self.word()
        state = "on" if w in ("pass", "partial") else "skipped"
        reason = None if state == "on" else {"fail": "probe_fail", "undecided": "undecided", "no_cells": "no_cells"}[w]
        return report.lever_line(
            tag, name or self.name, state, *self.fields(), reason=reason, impl=IMPL, origin="core", strategy=strategy
        )

    def gate(
        self, *, require_pass: bool = False, max_unprobed: Optional[int] = None, allow_partial: bool = True
    ) -> List[str]:
        """Return failure messages, or an empty list if the given requirements are met."""
        s, out = self.stats(), []
        if require_pass and s["probe"] not in ("pass",) and not (allow_partial and s["probe"] == "partial"):
            out.append(
                f"{self.name}: probe {s['probe']} ({s['bad']}/{s['cells']} shapes not "
                f"bit-identical{', keys ' + ','.join(s['bad_keys']) if s['bad_keys'] else ''}, max "
                f"difference {s['maxabs']:.3g})"
            )
        if not allow_partial and s["probe"] == "partial":
            out.append(
                f"{self.name}: partial probe result not allowed ({s['bad']}/{s['cells']} shapes use the "
                "reference implementation)"
            )
        if max_unprobed is not None and s["unprobed"] > int(max_unprobed):
            out.append(
                f"{self.name}: unprobed={s['unprobed']} calls exceed the limit of {int(max_unprobed)} (unprobed "
                "shapes use the reference implementation)"
            )
        return out

    def record(self) -> dict:
        s = self.stats()
        return {
            "name": self.name,
            "probe": s["probe"],
            "policy": self.policy,
            "cells": [dict(c) for c in self.cells],
            "served": s["served"],
            "reference": s["reference"],
            "unprobed": s["unprobed"],
            "undecided": s["undecided"],
        }

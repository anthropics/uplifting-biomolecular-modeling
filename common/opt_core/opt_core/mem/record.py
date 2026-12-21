"""Record of what the `big` memory mode applied, rejected and checked in one process.

A unit is one item or pass delimited by `unit_begin` and `unit_end`. For each unit, the expected
optimizations are compared with those that ran. A run is partial if an optimization was rejected,
fell back, failed to run or ran while disabled.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Iterable, Mapping, Optional, Sequence

from .. import report
from .registry import BIG, EXACT_LABELS, OPT_OUT, SCOPES, Applied, Pending, Refusal, Selection

PROCESS_UNIT = "process"  # Name of the implicit unit covering the whole process.
NO_UNIT = "<no unit observed>"
PARTIAL_REFUSED = (
    "{prefix} NOT ACTIVE: big mode only partly applied: {detail}; exit "
    + str(report.EXIT_NOT_ACTIVE)
    + " (use {opt_out} to accept a partial run and continue)"
)
PARTIAL_ALLOWED = "{prefix} PARTIAL allowed: {detail} ({opt_out}, recorded)"


STRATEGY_OF = {  # Maps each built-in optimization to its strategy ID in STRATEGIES.json.
    "expandable_segments": "F7.expandable_segments",
    "cache_release": "F7.cache_release",
    "host_park": "F7.pair_offload",
    "chunk_pair_transition": "F7.chunked_eval",
    "chunk_pair_transition_band": "F7.chunked_eval",
    "chunk_triangle_attention": "F7.chunked_eval",
    "chunk_triangle_multiplication": "F7.chunked_eval",
    "chunk_triangle_multiplication_band": "F7.chunked_eval",
    "chunk_confidence_head": "F7.chunked_eval",
    "chunk_msa_rows": "F7.chunked_eval",
    "samples_per_pass": "F7.ckpt_resume_samples",
    "sample_loop": "F7.sample_loop",
    "recycle_carry": "F7.recycle_carry",
    "seed_batch": "F7.seed_batch",
    "graph_capture": "F7.graph_pool_budget",
    "hoist_off": "F7.hoist_off",
    "subbatch": "F7.jax_subbatch",
    "bucket_policy": "F3.shape_buckets",
    "xla_env": "F7.jax_memory_flags",
    "mem_fraction": "F7.jax_memory_flags",
}


def strategy_of(lever: str) -> Optional[str]:
    """Return the strategy ID of an optimization, or None."""
    from .registry import LEVERS

    lv = LEVERS.get(str(lever))
    if lv is not None and lv.strategy:
        return lv.strategy
    return STRATEGY_OF.get(str(lever))


def _token(v) -> str:
    """Format a value as one token with no spaces."""
    text = report.kv(("v", v)).split("=", 1)[1]
    return text.replace(" ", "_")


def compose_exact(labels: Iterable[str]) -> str:
    """Return the weakest of the given exactness labels."""
    labels = [str(x) for x in labels]
    for lb in labels:
        if lb not in EXACT_LABELS:
            raise ValueError(f"invalid exactness label {lb!r}, expected one of {EXACT_LABELS}")
    if "measured" in labels:
        return "measured"
    if "band" in labels:
        return "band"
    return "bitwise"


@dataclass
class UnitRecord:
    """Events recorded for one unit. `expected` is None unless the kit sets it."""

    unit: str
    ran: list = field(default_factory=list)
    fallback: dict = field(default_factory=dict)
    skipped: dict = field(default_factory=dict)
    events: list = field(default_factory=list)
    expected: Optional[tuple] = None
    closed: bool = False

    def as_dict(self) -> dict:
        return {
            "unit": self.unit,
            "ran": list(self.ran),
            "fallback": dict(self.fallback),
            "skipped": dict(self.skipped),
            "events": list(self.events),
            "expected": list(self.expected) if self.expected is not None else None,
            "closed": self.closed,
        }


@dataclass
class AppliedRecord:
    """Track applied and rejected optimizations, checks, settings and per-unit events."""

    prefix: str
    base: str
    line: tuple = ()
    mode: str = BIG
    drop: tuple = ()
    base_rule: Optional[str] = None
    line_policy: dict = field(default_factory=dict)
    expected: tuple = ()
    off_by_flag: tuple = ()
    on_by_flag: tuple = ()
    applied: list = field(default_factory=list)
    refused: list = field(default_factory=list)
    preconditions: list = field(default_factory=list)
    settings: list = field(default_factory=list)
    flags: dict = field(default_factory=dict)
    allocator: dict = field(default_factory=dict)
    discovery: dict = field(default_factory=dict)
    units: dict = field(default_factory=dict)
    allow_partial: bool = False
    opt_out: str = OPT_OUT
    notes: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    exit: Optional[dict] = None
    _open_unit: Optional[str] = None
    # Exactness label of each optimization, fixed at add(). Read these, not `Applied.exact`, which
    # can be edited in place.
    _labels: dict = field(default_factory=dict)

    @classmethod
    def from_selection(
        cls,
        sel: Selection,
        *,
        prefix: str,
        base: str,
        discovery: Optional[Mapping] = None,
        drop: Iterable[str] = (),
        base_rule: Optional[str] = None,
        opt_out: str = OPT_OUT,
    ) -> "AppliedRecord":
        rec = cls(
            prefix=prefix,
            base=base,
            line=tuple(sel.line),
            expected=tuple(sel.levers),
            off_by_flag=tuple(sel.off_by_flag),
            on_by_flag=tuple(sel.on_by_flag),
            flags=dict(sel.flags),
            allow_partial=bool(sel.allow_partial),
            opt_out=str(opt_out),
            discovery=dict(discovery or {}),
            drop=tuple(drop),
            base_rule=base_rule,
        )
        for r in sel.refusals:
            rec.refuse(r)
        return rec

    @property
    def levers(self) -> tuple:
        return tuple(a.lever for a in self.applied)

    @property
    def refused_names(self) -> tuple:
        return tuple(r.lever for r in self.refused)

    def add(self, applied: Applied, lever_exact: str, lever_reason: str, scope: str = "unit") -> Applied:
        """Record an applied optimization and validate its exactness label.

        Raise if the label is weaker than the declared one. A stricter label requires `narrowed_by`.
        """
        if applied.lever in self.levers:
            raise ValueError(f"optimization {applied.lever} is applied twice")
        if applied.lever in self.refused_names:
            raise ValueError(f"optimization {applied.lever} is unavailable and cannot be applied")
        if scope not in SCOPES:
            raise ValueError(f"optimization {applied.lever}: scope {scope!r} is not one of {SCOPES}")
        applied.declared_exact = lever_exact
        applied.scope = scope
        if applied.exact is None:
            applied.exact = lever_exact
        if applied.exact not in EXACT_LABELS:
            raise ValueError(
                f"optimization {applied.lever}: invalid exactness label "
                f"{applied.exact!r}, expected one of {EXACT_LABELS}"
            )
        if EXACT_LABELS.index(applied.exact) > EXACT_LABELS.index(lever_exact):
            raise ValueError(
                f"optimization {applied.lever}: exactness label {applied.exact!r} is wider than the declared "
                f"{lever_exact!r}. Declare the weaker label at registration."
            )
        if applied.exact != lever_exact:
            if not applied.narrowed_by:
                raise ValueError(
                    f"optimization {applied.lever}: exactness label {applied.exact!r} is narrower than the declared "
                    f"{lever_exact!r}, but Applied.narrowed_by is not set"
                )
            if applied.exact_reason is None:
                applied.exact_reason = f"narrowed from {lever_exact} by {applied.narrowed_by}"
            self.note(
                f"{applied.lever}: label_narrowed from {lever_exact} to {applied.exact} by check {applied.narrowed_by}"
            )
            applied.notes.append(f"label_narrowed: {lever_exact} -> {applied.exact} ({applied.narrowed_by})")
        elif applied.exact_reason is None:
            applied.exact_reason = lever_reason
        self._labels[applied.lever] = applied.exact
        self.applied.append(applied)
        if scope == "process" and applied.verify is None:
            self._unit(PROCESS_UNIT).ran.append(applied.lever)
            self._unit(PROCESS_UNIT).events.append(
                {"lever": applied.lever, "kind": "ran", "detail": "applied (process scope)"}
            )
        return applied

    def verify(self, final: bool = False) -> dict:
        """Run deferred checks to confirm that optimizations took effect.

        Pending checks are retried at each unit boundary. `final=True` records them as fallbacks.
        """
        out = {}
        for a in self.applied:
            if a.verify is None or (a.verified is not None and a.verified.get("state") != "pending"):
                continue
            got = a.verify()
            if isinstance(got, Pending) and not final:
                a.verified = {"ok": None, "state": "pending", "reason": got.reason}
            elif isinstance(got, Pending):
                a.verified = {"ok": False, "state": "final", "reason": f"could not be verified: {got.reason}"}
                self.fallback(a.lever, f"not in force: {a.verified['reason']}", unit=PROCESS_UNIT)
            elif got is None:
                a.verified = {"ok": True, "state": "final", "reason": None}
                self.mark(a.lever, unit=PROCESS_UNIT, detail="verified")
            else:
                a.verified = {"ok": False, "state": "final", "reason": str(got)}
                self.fallback(a.lever, f"not in force: {got}", unit=PROCESS_UNIT)
            out[a.lever] = a.verified
        return out

    @property
    def scopes(self) -> dict:
        return {a.lever: a.scope for a in self.applied}

    def get(self, lever: str) -> Applied:
        for a in self.applied:
            if a.lever == lever:
                return a
        raise KeyError(f"optimization {lever!r} is not applied (applied: {', '.join(self.levers) or 'none'})")

    def detail(self, lever: str, detail: Mapping) -> dict:
        """Merge JSON-serializable details into an applied optimization's entry."""
        a = self.get(lever)
        a.detail.update(dict(detail))
        return a.detail

    def call(
        self,
        lever: str,
        site: str,
        exact: Optional[str] = None,
        reason: Optional[str] = None,
        *,
        decision: Optional[str] = None,
        unit: Optional[str] = None,
        **fields,
    ) -> dict:
        """Record one call of an applied optimization with its exactness label.

        Raise if the label is weaker than the one recorded by add().
        """
        a = self.get(lever)
        fixed = self._labels[lever]
        if a.exact != fixed:
            raise ValueError(
                f"optimization {lever}: the exactness label was changed in place to {a.exact!r} after add() set it to "
                f"{fixed!r}. Labels cannot be changed after add()."
            )
        if exact is not None and exact not in EXACT_LABELS:
            raise ValueError(
                f"optimization {lever}: invalid exactness label {exact!r} for a call, expected one of {EXACT_LABELS}"
            )
        if exact is not None and EXACT_LABELS.index(exact) > EXACT_LABELS.index(fixed):
            raise ValueError(
                f"optimization {lever}: a call at {site} labeled {exact!r} is wider than the optimization's label "
                f"{fixed!r}. Record it as a fallback with decision= instead."
            )
        if unit is None and self.scopes.get(lever) == "process":
            unit = PROCESS_UNIT
        if decision in ("passthrough", "fallback"):
            self.fallback(lever, f"{decision}: {reason or site}", unit=unit)
        else:
            self.mark(lever, unit=unit, detail=site)
        e = {
            "lever": lever,
            "kind": "call",
            "site": site,
            "exact": exact,
            "reason": reason,
            "decision": decision,
            "detail": dict(fields),
        }
        self._unit(unit, lever).events.append(e)
        if exact is not None and decision not in ("passthrough", "fallback"):
            calls = a.detail.setdefault("calls", {}).setdefault(site, {})
            calls[exact] = calls.get(exact, 0) + 1
        return e

    def sink(self, lever: str):
        """Return a callback that forwards event dicts to call()."""
        self.get(lever)

        def _sink(entry: Mapping) -> None:
            e = dict(entry)
            e.pop("lever", None)
            self.call(
                lever,
                str(e.pop("op", None) or e.pop("site", None) or "?"),
                e.pop("exact", None),
                e.pop("reason", None),
                decision=e.pop("decision", None),
                **e,
            )

        return _sink

    def refuse(self, refusal: Refusal) -> Refusal:
        self.refused.append(refusal)
        return refusal

    def check(
        self, lever: str, preconditions: Sequence[str], failed: Optional[str] = None, reason: Optional[str] = None
    ) -> dict:
        entry = {
            "lever": lever,
            "checked": list(preconditions),
            "ok": failed is None,
            "failed": failed,
            "reason": reason,
        }
        self.preconditions.append(entry)
        return entry

    def note_setting(self, lever: str, key: str, value, source: str) -> None:
        self.settings.append({"lever": lever, "key": key, "value": value, "source": source})

    def note(self, text: str) -> None:
        self.notes.append(str(text))

    @property
    def allocator_settings(self) -> dict:
        return dict((self.allocator or {}).get("settings") or {})

    @property
    def exact(self) -> str:
        return compose_exact(self._labels[a.lever] for a in self.applied)

    @property
    def exact_per_lever(self) -> dict:
        return {a.lever: self._labels[a.lever] for a in self.applied}

    def mode_line(self) -> str:
        """Return `<mode>:<names>` listing the applied optimizations in order."""
        return f"{self.mode}:" + ",".join(self.levers)

    def active_line(self, tag: str, **extra) -> str:
        """Return the ACTIVE log line summarizing the mode."""
        base = self.base if self.base_rule in (None, "fast-else-exact") else f"{self.base}({self.base_rule})"
        p = self.line_policy
        line = None
        if p and (len(p.get("declared") or {}) > 1 or p.get("selector") == "auto"):
            line = p.get("chosen") or "none"
            if p.get("selector") == "auto":
                line += f"(auto: {p.get('reason')})"
        pairs = (
            [("mode", self.mode_line())]
            + ([("line", line)] if line is not None else [])
            + [
                ("base", base),
                ("drop", list(self.drop)),
                ("exact", self.exact),
                ("refused", list(self.refused_names)),
                ("off", list(self.off_by_flag)),
                ("on", list(self.on_by_flag)),
                ("allocator", self.allocator_settings or None),
            ]
        )
        return f"{report.prefix(tag)} ACTIVE " + report.kv(*pairs, **extra)

    def lever_lines(self, tag: str) -> List[str]:
        """Return one log line per applied, rejected or disabled optimization."""
        from .registry import LEVERS

        out: List[str] = []

        def impl_origin(name: str):
            lv = LEVERS.get(name)
            mod = (lv.module if lv is not None else "") or "unregistered"
            return mod, ("core" if mod.startswith("opt_core.") else "kit")

        for a in self.applied:
            impl, origin = impl_origin(a.lever)
            ev = [("exact", self._labels.get(a.lever, a.exact)), ("scope", a.scope)]
            ev += [(str(k), _token(v)) for k, v in sorted(a.settings.items())]
            if a.sites:
                ev.append(("sites", _token(list(a.sites))))
            if a.narrowed_by:
                ev.append(("narrowed_by", _token(a.narrowed_by)))
            if a.verified is not None:
                ev.append(
                    ("verified", "ok" if a.verified.get("ok") else _token(a.verified.get("reason") or "not_in_force"))
                )
            out.append(
                report.lever_line(tag, a.lever, "on", *ev, impl=impl, origin=origin, strategy=strategy_of(a.lever))
            )
        for r in self.refused:
            impl, origin = impl_origin(r.lever)
            out.append(
                report.lever_line(
                    tag,
                    r.lever,
                    "skipped",
                    reason=_token(r.precondition),
                    impl=impl,
                    origin=origin,
                    strategy=strategy_of(r.lever),
                )
            )
        named = {a.lever for a in self.applied} | {r.lever for r in self.refused}
        for name, why in [(n, "flag") for n in self.off_by_flag] + [(n, "drop") for n in self.drop]:
            if name in named:
                continue
            named.add(name)
            impl, origin = impl_origin(name)
            out.append(
                report.lever_line(tag, name, "off", reason=why, impl=impl, origin=origin, strategy=strategy_of(name))
            )
        return out

    def not_active_line(self, tag: str) -> str:
        detail = "; ".join(str(r) for r in self.refused) or "no lever applied"
        return report.not_active_line(
            tag, f"{self.mode} mode unavailable: {detail}", f"mode={self.mode} base={self.base}"
        )

    def unit_begin(self, unit: str, expected: Optional[Iterable[str]] = None) -> UnitRecord:
        """Open a unit, optionally setting its expected optimizations."""
        unit = str(unit)
        if unit == PROCESS_UNIT:
            raise ValueError(f"unit name {PROCESS_UNIT!r} is reserved for the implicit process unit")
        if unit in self.units:
            raise ValueError(f"unit {unit!r} opened twice")
        if self._open_unit is not None:
            raise ValueError(f"unit {self._open_unit!r} is still open")
        self.verify()
        u = UnitRecord(unit=unit, expected=tuple(expected) if expected is not None else None)
        self.units[unit] = u
        self._open_unit = unit
        return u

    def unit_end(self, unit: Optional[str] = None) -> UnitRecord:
        unit = self._open_unit if unit is None else str(unit)
        if unit is None or unit not in self.units:
            raise ValueError(f"unit {unit!r} is not open")
        u = self.units[unit]
        u.closed = True
        if self._open_unit == unit:
            self._open_unit = None
        self.verify()
        return u

    def _unit(self, unit: Optional[str], lever: Optional[str] = None) -> UnitRecord:
        """Return the unit for an event: the named one, the open one, or `process`."""
        name = self._open_unit if unit is None else str(unit)
        if name is None:
            if (
                lever is not None
                and self.scopes.get(lever, "unit") == "unit"
                and any(k != PROCESS_UNIT for k in self.units)
            ):
                raise ValueError(
                    f"optimization {lever}: no unit is open (the last one was closed). Call unit_begin "
                    "before a unit-scope event."
                )
            name = PROCESS_UNIT
        if name not in self.units:
            self.units[name] = UnitRecord(unit=name)
        return self.units[name]

    def mark(self, lever: str, unit: Optional[str] = None, detail: Optional[str] = None) -> None:
        """Record that an optimization ran on a unit."""
        if unit is None and self.scopes.get(lever) == "process":
            unit = PROCESS_UNIT
        u = self._unit(unit, lever)
        if lever not in u.ran:
            u.ran.append(lever)
        u.events.append({"lever": lever, "kind": "ran", "detail": detail})

    def fallback(self, lever: str, reason: str, unit: Optional[str] = None) -> None:
        """Record a fallback for an optimization on a unit."""
        if unit is None and self.scopes.get(lever) == "process":
            unit = PROCESS_UNIT
        u = self._unit(unit, lever)
        u.fallback[lever] = str(reason)
        u.events.append({"lever": lever, "kind": "fallback", "detail": str(reason)})

    def skip(self, lever: str, reason: str, unit: Optional[str] = None) -> None:
        """Record that an optimization had nothing to do on a unit."""
        if unit is None and self.scopes.get(lever) == "process":
            unit = PROCESS_UNIT
        u = self._unit(unit, lever)
        u.skipped[lever] = str(reason)
        u.events.append({"lever": lever, "kind": "skip", "detail": str(reason)})

    def census(self) -> dict:
        """Compare expected and observed optimizations per unit."""
        scopes = self.scopes
        applied = [a.lever for a in self.applied]
        units_out: dict = {}
        partial_units: list = []
        union: list = []
        per_lever: dict = {lv: {"ran": 0, "skipped": 0, "fallback": 0, "absent": 0, "unexpected": 0} for lv in applied}
        leaked = set(self.off_by_flag) | set(self.refused_names)
        for name, u in self.units.items():
            if u.expected is not None:
                expected = tuple(u.expected)
            elif name == PROCESS_UNIT and any(k != PROCESS_UNIT for k in self.units):
                expected = tuple(lv for lv in applied if scopes.get(lv) == "process")
            elif name == PROCESS_UNIT:
                expected = tuple(applied)
            else:
                expected = tuple(lv for lv in applied if scopes.get(lv, "unit") == "unit")
            absent = [lv for lv in expected if lv not in u.ran and lv not in u.skipped and lv not in u.fallback]
            unexpected = [lv for lv in u.ran if lv not in expected]
            partial = [lv for lv in expected if lv in u.fallback or lv in absent] + [
                lv for lv in unexpected if lv in leaked
            ]
            for lv in expected:
                c = per_lever.setdefault(lv, {"ran": 0, "skipped": 0, "fallback": 0, "absent": 0, "unexpected": 0})
                c[
                    "fallback"
                    if lv in u.fallback
                    else "ran"
                    if lv in u.ran
                    else "skipped"
                    if lv in u.skipped
                    else "absent"
                ] += 1
            for lv in unexpected:
                per_lever.setdefault(lv, {"ran": 0, "skipped": 0, "fallback": 0, "absent": 0, "unexpected": 0})[
                    "unexpected"
                ] += 1
            units_out[name] = {
                "expected": list(expected),
                "ran": list(u.ran),
                "skipped": dict(u.skipped),
                "fallback": dict(u.fallback),
                "absent": absent,
                "unexpected": unexpected,
                "partial": partial,
                "closed": u.closed,
            }
            if partial:
                partial_units.append(name)
                union += [lv for lv in partial if lv not in union]
        n = len(units_out)
        return {
            "units": units_out,
            "partial_units": partial_units,
            "partial": union,
            "per_lever": per_lever,
            "n_units": n,
            "n_ok": n - len(partial_units),
            "n_partial": len(partial_units),
            "ok": not partial_units,
        }

    def declared_tier(self) -> Optional[str]:
        """Return the exactness label declared for the chosen configuration, or None."""
        p = self.line_policy
        d = (p.get("declared") or {}).get(p.get("chosen") or "") if p else None
        return d.get("tier") if isinstance(d, Mapping) else None

    def tier_check(self) -> Optional[dict]:
        """Check the combined exactness label against the declared one, if any."""
        declared = self.declared_tier()
        if declared is None:
            return None
        composed = self.exact
        ok = EXACT_LABELS.index(composed) <= EXACT_LABELS.index(declared)
        return {"declared": declared, "composed": composed, "ok": ok}

    def exit_gate(
        self,
        rc: int,
        *,
        expect_units: bool = True,
        incomplete: Optional[str] = None,
        allow_partial: Optional[bool] = None,
    ) -> dict:
        """Compute an exit code and return it in a summary dict.

        The code is nonzero for a partial run unless `allow_partial` is set.
        """
        self.verify(final=True)
        c = self.census()
        partial = list(dict.fromkeys(self.refused_names))
        reasons = {}
        for r in self.refused:
            reasons.setdefault(r.lever, f"unavailable ({r.precondition}): {r.reason}")
        unit_levers = [a.lever for a in self.applied if a.scope == "unit"]
        observed = {
            lv for u in self.units.values() for lv in unit_levers if lv in u.ran or lv in u.fallback or lv in u.skipped
        }
        if expect_units and unit_levers and not any(k != PROCESS_UNIT for k in self.units) and not observed:
            partial += [lv for lv in unit_levers if lv not in partial]
            for lv in unit_levers:
                reasons.setdefault(lv, NO_UNIT)
        for lv in c["partial"]:
            if lv not in partial:
                partial.append(lv)
            units = [u for u, d in c["units"].items() if lv in d["partial"]]
            why = [
                f"{u}: "
                f"{c['units'][u]['fallback'].get(lv) or ('ran while disabled or unavailable' if lv in c['units'][u]['unexpected'] else 'never marked as run')}"
                for u in units
            ]
            reasons.setdefault(lv, "; ".join(why))
        if allow_partial is not None:
            self.allow_partial = bool(allow_partial)
        allow = self.allow_partial
        v = report.verdict(rc, {"partial": partial, "gated": []}, allow, incomplete)
        v.update(
            {
                "census": c,
                "refused": [r.as_dict() for r in self.refused],
                "opt_out": self.opt_out,
                "allow_partial_source": "kit" if allow else None,
                "reasons": reasons,
            }
        )
        self.exit = v
        return v

    def exit_line(self, tag: str, verdict: Optional[Mapping] = None) -> Optional[str]:
        """Return the log line for a partial run, or None."""
        v = self.exit if verdict is None else verdict
        if v is None:
            raise ValueError("exit_gate has not run")
        if not v["partial"]:
            return None
        detail = report.partial_detail(v, v.get("reasons"))
        if v["allow_partial"]:
            return PARTIAL_ALLOWED.format(prefix=report.prefix(tag), detail=detail, opt_out=self.opt_out)
        if v["exit_code"] == report.EXIT_NOT_ACTIVE:
            return PARTIAL_REFUSED.format(prefix=report.prefix(tag), detail=detail, opt_out=self.opt_out)
        return None

    def manifest_block(self) -> dict:
        """Return the record as a JSON-serializable dict."""
        return {
            "mode": self.mode,
            "mode_line": self.mode_line(),
            "base": self.base,
            "base_rule": self.base_rule,
            "drop": list(self.drop),
            "line_policy": dict(self.line_policy),
            "tier_check": self.tier_check(),
            "line": list(self.line),
            "expected": list(self.expected),
            "levers": [dict(a.as_dict(), exact=self._labels[a.lever]) for a in self.applied],
            "exact": self.exact,
            "exact_per_lever": self.exact_per_lever,
            "refused": [r.as_dict() for r in self.refused],
            "preconditions": list(self.preconditions),
            "settings": list(self.settings),
            "flags": dict(self.flags),
            "off_by_flag": list(self.off_by_flag),
            "on_by_flag": list(self.on_by_flag),
            "allow_partial": {"opt_out": self.opt_out, "value": self.allow_partial},
            "allocator": dict(self.allocator),
            "discovery": dict(self.discovery),
            "census": self.census(),
            "exit": dict(self.exit) if self.exit is not None else None,
            "notes": list(self.notes),
            "extra": dict(self.extra),
        }

    def attach(self, kit: dict, key: str = BIG) -> dict:
        kit[key] = self.manifest_block()
        return kit

    def as_dict(self) -> dict:
        return self.manifest_block()

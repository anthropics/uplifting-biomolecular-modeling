"""Add the memory-saving `big` mode to a kit's mode table, on top of a base mode.

The base is `fast` if the table has it, else `exact`, unless the kit names another.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional, Sequence

from .. import modes
from .registry import BIG, EXACT_LABELS, NAME_RE, Ctx, Refusal, refuse

_NAME = NAME_RE
BASE_RULE = "fast-else-exact"
DEFAULT_LINE = "default"
AUTO = "auto"


@dataclass(frozen=True)
class BigLine:
    """Configuration of the `big` mode: its base mode, optimizations and named variants."""

    base: str
    levers: tuple
    drop: tuple = ()
    base_rule: str = BASE_RULE
    name: str = BIG
    lines: dict = field(default_factory=dict)  # Variant settings, keyed by variant name.
    auto: Optional[Callable] = None
    auto_default: bool = False  # Use the auto policy when no variant is selected.

    def as_dict(self) -> dict:
        return {
            "name": self.name,
            "base": self.base,
            "levers": list(self.levers),
            "drop": list(self.drop),
            "base_rule": self.base_rule,
            "lines": {
                k: {"levers": list(v["levers"]), "tier": v["tier"], "cost_note": v["cost_note"]}
                for k, v in self.lines.items()
            },
            "auto": self.auto is not None,
            "auto_default": self.auto_default,
        }

    def line_levers(self, name: str) -> tuple:
        return tuple(self.lines[name]["levers"])

    def describe(self) -> str:
        """Return a summary such as `big = fast + [a,b] - [x]`."""
        s = f"{self.name} = {self.base} + [{','.join(self.levers)}]"
        if self.drop:
            s += f" - [{','.join(self.drop)}]"
        if self.base_rule != BASE_RULE:
            s += f" (base {self.base_rule})"
        return s


def base_for(table: modes.ModeTable) -> str:
    """Return the default base mode for `big`."""
    if modes.FAST in table.modes:
        return modes.FAST
    if modes.EXACT in table.modes:
        return modes.EXACT
    raise modes.ModeError(
        f"mode table {table.modes} has neither {modes.FAST!r} nor {modes.EXACT!r}, so {BIG} mode cannot be added"
    )


def compose_big(
    table: modes.ModeTable,
    base: Optional[str] = None,
    levers: Sequence[str] = (),
    *,
    name: str = BIG,
    drop: Sequence[str] = (),
    lines: Optional[Mapping[str, object]] = None,
    auto: Optional[Callable] = None,
    auto_default: bool = False,
    tier: Optional[str] = None,
    cost_note: Optional[str] = None,
) -> tuple:
    """Return the mode table with `big` added, and its BigLine."""
    if not isinstance(table, modes.ModeTable):
        raise TypeError(f"compose_big expected an opt_core.modes.ModeTable, got {type(table).__name__}")
    if not _NAME.match(name):
        raise ValueError(f"mode name {name!r} must match [a-z][a-z0-9_]*")
    if name in table.modes:
        raise modes.ModeError(f"mode table {table.modes} already contains {name!r}")
    try:
        rule = base_for(table)
    except modes.ModeError:
        if base is None:
            raise
        rule = None
    if base is None:
        base = rule
    base = str(base).strip().lower()
    if base not in table.kit_modes:
        raise modes.ModeError(
            f"base {base!r} is not an optimization mode of the table (expected one of {'|'.join(table.kit_modes)})"
        )
    levers = tuple(str(x) for x in levers)
    for lv in levers:
        if not _NAME.match(lv):
            raise ValueError(f"optimization name {lv!r} must match [a-z][a-z0-9_]*")
    if len(levers) != len(set(levers)):
        raise ValueError(f"big mode lists an optimization more than once: {levers}")
    drop = tuple(str(x) for x in drop)
    declared = {DEFAULT_LINE: _declare_line(DEFAULT_LINE, {"levers": levers, "tier": tier, "cost_note": cost_note})}
    for ln, spec in (lines or {}).items():
        if not _NAME.match(str(ln)) or ln == AUTO:
            raise ValueError(f"configuration name {ln!r} must match [a-z][a-z0-9_]* and must not be {AUTO!r}")
        d = _declare_line(str(ln), spec)
        if ln == DEFAULT_LINE and d["levers"] != levers:
            raise ValueError(
                f"configuration {DEFAULT_LINE!r} must match the levers argument ({levers}), got "
                f"lines[{DEFAULT_LINE!r}] = {d['levers']}"
            )
        declared[str(ln)] = d
    if auto is not None and not callable(auto):
        raise TypeError("auto must be a callable policy(ctx) -> (name, reason[, details])")
    if auto_default and auto is None:
        raise ValueError("auto_default=True requires an auto policy")
    new = modes.ModeTable(modes=table.modes + (name,), default=table.default, unknown_message=table.unknown_message)
    line = BigLine(
        base=base,
        levers=levers,
        drop=drop,
        base_rule=BASE_RULE if base == rule else "override",
        name=name,
        lines=declared,
        auto=auto,
        auto_default=auto_default,
    )
    return new, line


def _declare_line(name: str, spec) -> dict:
    """Normalize a variant spec, given as a mapping or a list of optimizations."""
    if isinstance(spec, Mapping):
        unknown = set(spec) - {"levers", "tier", "cost_note"}
        if unknown:
            raise ValueError(f"configuration {name}: unknown keys {sorted(unknown)}, expected levers, tier, cost_note")
        levers, tier, cost_note = spec.get("levers", ()), spec.get("tier"), spec.get("cost_note")
    else:
        levers, tier, cost_note = spec, None, None
    levers = tuple(str(x) for x in levers)
    for x in levers:
        if not _NAME.match(x):
            raise ValueError(f"configuration {name}: optimization name {x!r} must match [a-z][a-z0-9_]*")
    if len(levers) != len(set(levers)):
        raise ValueError(f"configuration {name} lists an optimization more than once: {levers}")
    if tier is not None and tier not in EXACT_LABELS:
        raise ValueError(f"configuration {name}: tier {tier!r} is not one of {EXACT_LABELS}")
    return {"levers": levers, "tier": tier, "cost_note": str(cost_note) if cost_note is not None else "unstated"}


def select_line(line: BigLine, ctx: Ctx, selector: Optional[str] = None) -> tuple:
    """Return `(levers, policy, error)` for the selected variant of `big`.

    `selector` is a variant name or "auto". None means "auto" if `auto_default` is set, else the
    default variant. If no variant can be selected, `levers` is empty.
    """
    raw = None if selector is None or str(selector).strip() == "" else str(selector).strip()
    selector = raw if raw is not None else (AUTO if line.auto_default else DEFAULT_LINE)
    policy = {
        "selector": selector,
        "chosen": None,
        "reason": None,
        "details": {},
        "declared": {
            k: {"levers": list(v["levers"]), "tier": v["tier"], "cost_note": v["cost_note"]}
            for k, v in line.lines.items()
        },
    }
    if selector == AUTO:
        if line.auto is None:
            return (
                (),
                policy,
                refuse(
                    BIG,
                    "line",
                    "auto configuration selected, but the kit defines no auto policy (available: "
                    f"{', '.join(sorted(line.lines))})",
                ),
            )
        out = line.auto(ctx)
        if not isinstance(out, (tuple, list)) or len(out) not in (2, 3) or not isinstance(out[0], str):
            raise TypeError(f"the auto policy returned {out!r}, expected (name, reason[, details])")
        chosen, reason = out[0], str(out[1])
        details = dict(out[2]) if len(out) == 3 and isinstance(out[2], Mapping) else {}
        policy.update({"chosen": chosen, "reason": reason, "details": details})
        if chosen not in line.lines:
            return (
                (),
                policy,
                refuse(
                    BIG,
                    "line",
                    f"auto policy chose configuration {chosen!r}, which the kit does not define (available: "
                    f"{', '.join(sorted(line.lines))}). Reason given: {reason}",
                ),
            )
        return line.line_levers(chosen), policy, None
    if selector not in line.lines:
        return (
            (),
            policy,
            refuse(
                BIG, "line", f"unknown configuration {selector!r} (available: {', '.join(sorted(line.lines))}, or auto)"
            ),
        )
    policy.update({"chosen": selector, "reason": "selected explicitly" if raw is not None else "default configuration"})
    return line.line_levers(selector), policy, None

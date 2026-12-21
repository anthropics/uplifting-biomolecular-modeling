"""Apply and undo the memory optimizations of the `big` mode."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence, Union

from . import registry as _registry
from .compose import BigLine, select_line
from .record import AppliedRecord
from .registry import LEVER_MODULES, LEVERS, Applied, Ctx, Refusal, RefusalError, refuse

__all__ = ["Refused", "apply", "census", "undo"]


class Refused(Exception):
    """Raised by `apply` when `strict` is true and an optimization is rejected.

    `record.refused` lists every rejection.
    """

    def __init__(self, record: AppliedRecord):
        super().__init__(
            "; ".join(str(r) for r in record.refused) or "no optimizations were enabled (no lever applied)"
        )
        self.record = record


def apply(
    levers: Union[BigLine, Sequence[str]],
    ctx: Ctx,
    *,
    base: Optional[str] = None,
    strict: bool = True,
    modules: Sequence[str] = LEVER_MODULES,
    line: Optional[str] = None,
    switches: Optional[Mapping[str, Any]] = None,
    allow_partial: bool = False,
) -> AppliedRecord:
    """Apply memory optimizations and return a record of what was applied or rejected.

    If `strict` is true, any rejection raises `Refused`.
    """
    drop, base_rule, policy, line_refusal = (), None, {}, None
    if isinstance(levers, BigLine):
        base = levers.base if base is None else base
        drop, base_rule = levers.drop, levers.base_rule
        line_levers, policy, line_refusal = select_line(levers, ctx, line)
    else:
        if line is not None:
            raise TypeError("line= is only supported with a BigLine, not with a plain sequence of optimization names")
        line_levers = tuple(str(x) for x in levers)
    disc = _registry.discover(modules)
    sel = _registry.selection(line_levers, switches=switches, allow_partial=allow_partial)
    rec = AppliedRecord.from_selection(
        sel, prefix=ctx.prefix, base=base or "none", discovery=disc, drop=drop, base_rule=base_rule, opt_out=ctx.opt_out
    )
    rec.line_policy = dict(policy)
    if line_refusal is not None:
        rec.refuse(line_refusal)
    rec.extra = dict(ctx.extra)
    ctx.record = rec
    from . import allocator as _allocator

    rec.allocator = {"found": _allocator.snapshot(ctx.environ, framework=ctx.framework), "writes": [], "settings": {}}
    refused_by_selection = {r.lever for r in sel.refusals}
    for name in sel.levers:
        lv = LEVERS.get(name)
        if lv is None:
            continue
        if name in refused_by_selection:
            continue
        if ctx.framework not in lv.frameworks:
            rec.refuse(
                refuse(
                    name,
                    "framework",
                    f"optimization {name} supports only {', '.join(lv.frameworks)}, but the kit's "
                    f"framework is {ctx.framework}",
                )
            )
            rec.check(name, lv.preconditions, failed="framework", reason=rec.refused[-1].reason)
            continue
        try:
            r = lv.applies(ctx)
        except RefusalError as e:
            r = e.refusal
        if r is not None:
            if not isinstance(r, Refusal):
                raise TypeError(
                    f"optimization {name}: applies() returned {type(r).__name__}, expected None or a Refusal"
                )
            rec.refuse(r)
            rec.check(name, lv.preconditions, failed=r.precondition, reason=r.reason)
            continue
        rec.check(name, lv.preconditions)
        try:
            a = lv.apply(ctx)
        except RefusalError as e:
            rec.refuse(e.refusal)
            rec.preconditions[-1].update({"ok": False, "failed": e.refusal.precondition, "reason": e.refusal.reason})
            continue
        if not isinstance(a, Applied):
            raise TypeError(f"optimization {name}: apply() returned {type(a).__name__}, expected an Applied")
        if a.lever != name:
            raise ValueError(f"optimization {name}: apply() returned an Applied named {a.lever!r}")
        rec.add(a, lv.exact, lv.exact_reason, scope=lv.scope)
        if lv.family == "allocator":
            rec.allocator["settings"].update(a.settings)
    tc = rec.tier_check()
    if tc is not None and not tc["ok"]:
        rec.note(
            f"configuration {rec.line_policy.get('chosen')} declares exactness tier {tc['declared']}, but the applied "
            f"optimizations give {tc['composed']}"
        )
    if strict and rec.refused:
        raise Refused(rec)
    return rec


def census(record: AppliedRecord) -> dict:
    """Return the record's expected and observed optimizations."""
    return record.census()


def undo(record: AppliedRecord) -> list:
    """Undo applied optimizations in reverse order and return the names of those undone."""
    done = []
    for a in reversed(record.applied):
        if a.undo is None:
            record.note(f"{a.lever}: cannot be undone in this process")
            continue
        a.undo()
        done.append(a.lever)
    return done

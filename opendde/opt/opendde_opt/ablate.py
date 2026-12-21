"""Disable individual optimizations named in the MODEL_OPT_LEVERS_OFF environment variable."""

from __future__ import annotations

import os
import re

ENV = "MODEL_OPT_LEVERS_OFF"
REASON = "ablated"
_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
_ST = {"names": (), "dropped": (), "line": None}


def _reset() -> None:
    _ST.update(names=(), dropped=(), line=None)


def requested(environ=None) -> tuple:
    """Return the optimization names in MODEL_OPT_LEVERS_OFF, in order, without duplicates."""
    from . import modes

    env = os.environ if environ is None else environ
    raw = (env.get(ENV) or "").strip()
    if not raw:
        return ()
    out = []
    for tok in raw.split(","):
        t = tok.strip()
        if not t:
            continue
        if not _NAME.match(t):
            raise modes.OpenModeError(
                f"{ENV}={raw!r}: invalid optimization name {t!r}, expected a comma-separated list of names"
            )
        if t not in out:
            out.append(t)
    return tuple(out)


def compose(line, environ=None):
    """Return mode config `line` without the optimizations named in MODEL_OPT_LEVERS_OFF."""
    from . import modes, registry

    names = requested(environ)
    _ST.update(names=names, dropped=(), line=(line.name if line is not None else None))
    if not names:
        return line
    if line is None:
        raise modes.OpenModeError(f"{ENV}={','.join(names)}: off mode has no optimizations to disable")
    unknown = [n for n in names if n not in registry.LEVERS]
    if unknown:
        raise modes.OpenModeError(
            f"{ENV}: unknown optimization {','.join(unknown)}, expected one of: {','.join(sorted(registry.LEVERS))}"
        )
    static = modes.LINES[line.name].levers if line.name in modes.LINES else ()
    carried = set(line.levers) | set(static)
    absent = [n for n in names if n not in carried]
    if absent:
        raise modes.OpenModeError(
            f"{ENV}: configuration {line.name} does not include {','.join(absent)} (its optimizations: "
            f"{','.join(line.levers)})"
        )
    fixed = [n for n in names if n in line.levers and (n in modes.LEVER_NOT_SHEDDABLE or n not in modes.LEVER_SWITCHES)]
    if fixed:
        raise modes.OpenModeError(
            f"{ENV}: "
            + "; ".join(
                f"{n} cannot be disabled on its own in configuration {line.name}: "
                f"{modes.LEVER_NOT_SHEDDABLE.get(n, 'not listed in modes.LEVER_SWITCHES')}"
                for n in fixed
            )
            + " (can be disabled in this mode: "
            f"{','.join(x for x in line.levers if x in modes.LEVER_SWITCHES and x not in modes.LEVER_NOT_SHEDDABLE) or 'none'})"
        )
    drop = tuple(n for n in names if n in line.levers)
    # Record every named optimization, even if it was already disabled.
    _ST["dropped"] = tuple(n for n in names if n in carried)
    if not drop:
        return line
    try:
        out = modes.line_without(line, drop)
    except ValueError as e:
        raise modes.OpenModeError(f"{ENV}: {e}") from None
    gone = [x for x in line.levers if x not in out.levers and x not in _ST["dropped"]]
    _ST["dropped"] = tuple(_ST["dropped"]) + tuple(gone)
    return out


def dropped() -> tuple:
    return tuple(_ST["dropped"])


def word():
    """Return the comma-separated ablated optimizations, or None."""
    return ",".join(_ST["dropped"]) or None


def gated_off(line) -> dict:
    if line is None or not _ST["dropped"] or _ST["line"] != line.name:
        return {}
    return {n: REASON for n in _ST["dropped"] if n not in line.levers}

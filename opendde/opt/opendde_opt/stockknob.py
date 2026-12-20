"""Skip conflicting optimizations when upstream's `--triatt_kernel` or `--trimul_kernel` flag is not `auto`."""

from __future__ import annotations

import os

ENV = "ODDE_STOCK_KNOBS"  # Set by the CLI from the given kernel flags, not by users.
REASON = "aside:stock_knob"
_ST = {"knobs": {}, "dropped": {}, "line": None}


def _reset() -> None:
    _ST.update(knobs={}, dropped={}, line=None)


def plan(knobs: dict | None) -> dict:
    """Record the kernel flags passed for this call and return them.

    Call this before the mode's configuration is resolved.
    """
    _ST.update(knobs=dict(knobs or {}), dropped={}, line=None)
    return dict(_ST["knobs"])


def knobs(environ=None) -> dict:
    """Return the kernel flags recorded by `plan()`, or else those in the environment."""
    return dict(_ST["knobs"]) if _ST["knobs"] else in_force(environ)


def in_force(environ=None) -> dict:
    env = os.environ if environ is None else environ
    out = {}
    for tok in (env.get(ENV) or "").split(","):
        if "=" in tok:
            k, v = tok.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


def word(kn: dict | None = None):
    from . import settings

    kn = knobs() if kn is None else kn
    return ",".join(f"{f}={kn[f]}" for f in settings.KERNEL_KNOBS if f in kn) or None


def levers_for(kn: dict, carried) -> dict:
    from . import registry

    out = {}
    for f, v in kn.items():
        # Torch triangle attention needs upstream's smaller chunks, so drop `chunk_lift`.
        unfused = ("chunk_lift",) if (f, v.lower()) == ("triatt_kernel", "torch") else ()
        for lv in registry.STOCK_KNOB_LEVERS.get(f, ()) + unfused:
            if lv in carried and lv not in out:
                out[lv] = f"{REASON}:{f}={v}"
    return out


def compose(line, environ=None):
    """Return mode configuration `line` without the optimizations that the kernel flags override."""
    from . import modes

    kn = knobs(environ)
    _ST.update(dropped={}, line=(line.name if line is not None else None))
    if not kn or line is None:
        return line
    named = levers_for(kn, line.levers)
    drop = tuple(lv for lv in named if lv in modes.LEVER_SWITCHES and lv not in modes.LEVER_NOT_SHEDDABLE)
    if not drop:
        return line
    out = modes.line_without(line, drop)
    gone = {
        x: named.get(x)
        or f"{REASON}:{word(kn)}(with:{','.join(d for d in drop if x in modes.LEVER_DEPENDENTS.get(d, ())) or 'line'})"
        for x in line.levers
        if x not in out.levers
    }
    _ST["dropped"] = gone
    return out


def dropped() -> dict:
    return dict(_ST["dropped"])


def gated_off(line) -> dict:
    if line is None or not _ST["dropped"] or _ST["line"] != line.name:
        return {}
    return {n: w for n, w in _ST["dropped"].items() if n not in line.levers}


def export(environ=None) -> str | None:
    """Write the kernel flags to `ODDE_STOCK_KNOBS`, or unset it if there are none.

    The attention and TriMul hooks read this variable when they are installed.
    """
    env = os.environ if environ is None else environ
    w = word()
    if w:
        env[ENV] = w
    else:
        env.pop(ENV, None)
    return w

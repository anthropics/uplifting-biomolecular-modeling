"""Select the memory optimizations for the `big` mode and verify them from launcher logs.

`big_launch.py` applies them in the model process.
"""

from __future__ import annotations

import hashlib
import re
from typing import List, Optional

from . import modes as _modes

MODE = _modes.BIG
LINE = _modes.BIG
PREFIX = "AF3_JAX"
# opt_core modules required by this mode.
CORE_MODULES = (
    "opt_core.mem.registry",
    "opt_core.mem.record",
    "opt_core.mem.compose",
    "opt_core.mem.ckpt",
    "opt_core.mem.jax_mem",
)
LAUNCHER = _modes.BIG_LAUNCHER
TAG_RX = r"\[af3-jax-opt\]"
ACTIVE_RX = re.compile(TAG_RX + r" ACTIVE mode=big:(?P<levers>[a-z0-9_,]*)(?P<fields>(?: [a-z_]+=\S*)*)\s*$")
CENSUS_RX = re.compile(
    TAG_RX
    + r" BIG census units=(?P<units>\S+) applied=(?P<applied>\S+) refused=(?P<refused>\S+) traced=(?P<traced>\S*) verdict=(?P<verdict>\w+)"
)
FAILED_RX = re.compile(TAG_RX + r" BIG FAILED\b.*")


def gate() -> Optional[str]:
    """Return why the mode cannot run here, or None."""
    import importlib

    for name in CORE_MODULES:
        try:
            importlib.import_module(name)
        except ImportError as e:
            return (
                f"big: core_missing:{name} ({type(e).__name__}: {e}). Mode big needs this module. Reinstall opt_core "
                "with: pip install -e common/opt_core"
            )
    _r = importlib.import_module("opt_core.mem.registry")
    try:
        line = levers()
    except Exception as e:  # noqa: BLE001
        from opt_core.oom import is_oom

        if is_oom(e):
            raise  # Re-raise out-of-memory errors instead of reporting a registration failure.
        return f"big: failed to load big_levers.py ({type(e).__name__}: {e})"
    missing = [lv for lv in line if lv not in _r.LEVERS]
    if missing:
        return f"big: these optimizations failed to load: {', '.join(missing)}"
    return None


def levers() -> tuple:
    """Return all of the kit's memory optimizations, in order."""
    from . import big_levers

    return tuple(big_levers.LINE_LEVERS[LINE])


def selection() -> dict:
    """Look up the kit's memory optimizations in opt_core's registry."""
    from opt_core.mem import registry as _r

    sel = _r.selection(levers())
    return {
        "line": LINE,
        "base": _modes.BIG_LINES[LINE],
        "levers": tuple(sel.levers),
        "off": tuple(sel.off_by_flag),
        "on": tuple(sel.on_by_flag),
        "flags": dict(sel.flags),
        "refusals": [str(r) for r in sel.refusals],
        "allow_partial": bool(sel.allow_partial),
    }


def cache_suffix() -> str:
    """Return a cache directory suffix derived from the optimization names and flags."""
    sel = selection()
    key = ",".join(sel["levers"]) + "|" + ",".join(f"{k}={v}" for k, v in sorted(sel["flags"].items()))
    return f"-{sel['line']}-{hashlib.sha256(key.encode()).hexdigest()[:8]}"


def parse_active(line: str) -> Optional[dict]:
    """Parse the launcher's ACTIVE log line, or return None."""
    m = ACTIVE_RX.search(line)
    if not m:
        return None
    fields = dict(kv.split("=", 1) for kv in m.group("fields").split() if "=" in kv)
    fields["levers"] = tuple(x for x in m.group("levers").split(",") if x)
    return fields


def parse_census(line: str) -> Optional[dict]:
    m = CENSUS_RX.search(line)
    if not m:
        return None
    tup = lambda s: tuple(x for x in s.split(",") if x and x != "none")  # noqa: E731
    traced = {}
    for kv in m.group("traced").split(","):
        if "=" in kv:
            k, v = kv.split("=", 1)
            traced[k] = int(v) if v.isdigit() else v
    return {
        "units": m.group("units"),
        "applied": tup(m.group("applied")),
        "refused": tup(m.group("refused")),
        "traced": traced,
        "verdict": m.group("verdict"),
    }


def lever_evidence(lines: List[str], expected: Optional[List[str]] = None) -> dict:
    """Check the launcher's log lines against the expected optimizations."""
    sel = selection()
    exp = expected if expected is not None else [lv for lv in _modes.KIT_MODES[_modes.BIG]["levers"]]
    sel = {**sel, "levers": tuple(x.lower() for x in exp)}
    seen = [d for ln in lines for d in [parse_active(ln)] if d]
    reported = [ln.strip() for ln in lines if ACTIVE_RX.search(ln) or CENSUS_RX.search(ln) or FAILED_RX.search(ln)]
    if not seen:
        return {
            "ok": False,
            "reported": reported,
            "reason": "no big ACTIVE line: the launcher did not run",
            "active": None,
            "census": None,
        }
    a = seen[-1]
    census = ([c for ln in lines for c in [parse_census(ln)] if c] or [None])[-1]
    ev = {"ok": False, "reported": reported, "reason": None, "active": a, "census": census}
    if a.get("line") != sel["line"]:
        return {**ev, "reason": f"line={a.get('line')}, but expected {sel['line']}"}
    if a.get("refused", "none") != "none":
        return {**ev, "reason": f"refused={a['refused']}"}
    if a["levers"] != tuple(sel["levers"]):
        return {
            **ev,
            "reason": (
                f"levers active={','.join(a['levers']) or 'none'}, but expected {','.join(sel['levers']) or 'none'}"
            ),
        }
    if census is None:
        return {**ev, "reason": "no BIG census line: the model process ended before its final check"}
    if census["verdict"] != "ok":
        partial = [lv for lv in sel["levers"] if lv not in census["applied"] or lv in census["refused"]]
        return {
            **ev,
            "reason": f"census verdict={census['verdict']} applied={','.join(census['applied']) or 'none'} "
            f"refused={','.join(census['refused']) or 'none'}" + (f" partial={','.join(partial)}" if partial else ""),
        }
    return {**ev, "ok": True}

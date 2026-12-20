"""Disable some of a mode's optimizations through MODEL_OPT_LEVERS_OFF."""

import os
from typing import Dict, List, Mapping, Optional, Tuple

ENV = "MODEL_OPT_LEVERS_OFF"
REASON = "levers_off"
TOKEN = "ablated"
NOT_REMOVABLE = ("lever_report",)


class AblationError(ValueError):
    """Raised for an invalid MODEL_OPT_LEVERS_OFF request."""


def requested(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    raw = (os.environ if environ is None else environ).get(ENV) or ""
    out: List[str] = []
    for w in raw.replace(" ", "").split(","):
        w = "diffusion_fp16" if w == "diffusion_bf16" else w  # Accept the name `diffusion_bf16`.
        if w and w not in out:
            out.append(w)
    return out


def validate(mode: str, names: List[str]) -> List[str]:
    """Check `names` against `mode`'s optimizations, raising AblationError on any problem."""
    from .modes import MODES
    from .registry import LEVERS

    if not names:
        return []
    if mode == "off":
        raise AblationError(f"{ENV}={','.join(names)} has no effect in mode off. Unset it to run the original code")
    members = list(MODES.get(mode) or [])
    unknown = [n for n in names if n not in LEVERS]
    outside = [n for n in names if n in LEVERS and n not in members]
    pinned = [n for n in names if n in members and n in NOT_REMOVABLE]
    problems = []
    if unknown:
        problems.append(f"{','.join(unknown)}: not an optimization in this kit (available: {','.join(LEVERS)})")
    if outside:
        problems.append(f"{','.join(outside)}: not part of mode {mode} (its optimizations: {'+'.join(members)})")
    if pinned:
        problems.append(f"{','.join(pinned)}: the optimization report cannot be disabled with {ENV}")
    if not problems and not [m for m in members if m not in names]:
        problems.append(f"this disables every optimization of mode {mode}, which is the same as --mode off")
    if problems:
        raise AblationError(f"invalid {ENV}: " + "; ".join(problems))
    return list(names)


def dropped(mode: str, names: List[str]) -> List[Tuple[str, str]]:
    """Return `(name, reason)` pairs for optimizations disabled because a prerequisite is off."""
    from .modes import levers_of
    from .registry import LEVERS

    off = set(validate(mode, names))
    out: List[Tuple[str, str]] = []
    for lever in levers_of(mode):
        if lever in off:
            continue
        missing = [r for r in (LEVERS.get(lever, {}).get("requires") or ()) if r in off]
        if missing:
            out.append((lever, f"requires:{missing[0]}({REASON})"))
            off.add(lever)
    return out


def reasons(mode: str, names: List[str]) -> Dict[str, str]:
    """Map each disabled optimization to the reason it is off."""
    if not names:
        return {}
    out = {n: REASON for n in validate(mode, names)}
    out.update(dropped(mode, names))
    return out


def row_without(mode: str, names: List[str]) -> List[str]:
    """Return `mode`'s optimizations without `names` and their dependents."""
    from .modes import levers_of

    off = set(reasons(mode, names))
    return [l for l in levers_of(mode) if l not in off]


def token(names: List[str]) -> str:
    return ",".join(names)


def lever_lines(tag: str, names: List[str], why: Optional[Mapping[str, str]] = None) -> List[str]:
    from opt_core import report as R
    from .registry import LEVERS

    out = []
    for n in names:
        d = LEVERS.get(n, {})
        impl = d.get("module") or d.get("provider") or f"atlasfold_opt:{n}"
        origin = (
            "core"
            if str(d.get("strategy", "")).startswith(("F1.", "F2.")) or "opt_core" in str(d.get("provider", ""))
            else "kit"
        )
        out.append(
            R.lever_line(
                tag,
                d.get("strategy", f"LOCAL.atlasfold.{n}"),
                "off",
                reason=(why or {}).get(n, REASON),
                impl=str(impl).replace(" ", "_"),
                origin=origin,
                lever=n,
            )
        )
    return out

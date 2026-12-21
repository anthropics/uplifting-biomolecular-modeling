"""Disable named optimizations of a mode for one run, via MODEL_OPT_LEVERS_OFF.

Unset or blank means no ablation.
"""

from typing import Dict, List, Mapping, Optional, Tuple
import os
import sys

from .registry import LEVERS

ENV = "MODEL_OPT_LEVERS_OFF"
REASON = "ablated"
TOKEN = "ablated"


class AblationError(ValueError):
    """Raised for an invalid MODEL_OPT_LEVERS_OFF request."""


def requested(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    raw = (os.environ if environ is None else environ).get(ENV) or ""
    out: List[str] = []
    for w in raw.replace(" ", "").split(","):
        if w and w not in out:
            out.append(w)
    return out


def switches(name: str) -> Tuple[str, ...]:
    """Return the environment variables that ablating `name` removes."""
    lv = LEVERS[name]
    return tuple(dict.fromkeys(lv.env_keys + lv.conditional))


def mode_levers(mode: str) -> List[str]:
    from .modes import MODES, big_levers

    return list(big_levers() if mode == "big" else (MODES.get(mode) or []))


def validate(mode: str, names: List[str], row=None, row_key: str = None) -> List[str]:
    """Raise AblationError unless every name can be removed from `mode`."""
    if not names:
        return []
    if mode == "off":
        raise AblationError(
            f"{ENV}={','.join(names)}: mode off has no optimizations to disable (unset {ENV} to "
            "run the original Protenix)"
        )
    members = mode_levers(mode)
    unknown = [n for n in names if n not in LEVERS]
    outside = [n for n in names if n in LEVERS and n not in members]
    switchless = [n for n in names if n in LEVERS and n in members and not switches(n)]
    problems = []
    if unknown:
        problems.append(f"{','.join(unknown)}: unknown optimization (known optimizations: {','.join(LEVERS)})")
    if outside:
        problems.append(
            f"{','.join(outside)}: not used in {mode} mode (optimizations in this mode: {','.join(members)})"
        )
    if switchless:
        problems.append(f"{','.join(switchless)}: built into big mode and cannot be disabled with {ENV}")
    from .registry import in_row

    if row is not None:
        for n in [x for x in names if x in members]:
            lv = LEVERS[n]
            repl = [
                r
                for r in lv.replaced_by
                if r in members and r not in names and (not LEVERS[r].row_dependent or in_row(LEVERS[r], row))
            ]
            if repl:
                problems.append(
                    f"{n}: not used for kernel key {row_key or '?'} (replaced by {','.join(repl)}, disable "
                    f"{','.join(repl)} instead)"
                )
            elif lv.row_dependent and not in_row(lv, row):
                problems.append(f"{n}: not used in the configuration for kernel key {row_key or '?'}")
    for m in members:
        if m not in names:
            if row is not None and LEVERS[m].row_dependent and not in_row(LEVERS[m], row):
                continue
            need = [r for r in LEVERS[m].requires if r in names]
            if need:
                problems.append(f"{','.join(need)}: required by {m}, which is still enabled (disable {m} as well)")
    if not problems and not [n for n in members if n not in names]:
        problems.append(f"cannot disable every optimization in {mode} mode (use --mode off instead)")
    if problems:
        raise AblationError(f"{ENV} is invalid: " + "; ".join(problems))
    return list(names)


def pre_switches(names: List[str], row) -> List[str]:
    """Return the ablated optimizations' variables that `row` sets before env.sh runs.

    Callers re-source env.sh without them.
    """
    pre = set((row or {}).get("pre", {}))
    out: List[str] = []
    for n in names:
        for k in LEVERS[n].env_keys:
            if k in pre and k not in out:
                out.append(k)
    return out


def restored_words(names: List[str], row) -> Dict[str, str]:
    """Return settings for env.sh that re-enable optimizations replaced by the ablated ones."""
    pre = set((row or {}).get("pre", {}))
    out: Dict[str, str] = {}
    for n in names:
        mine = {k: w for k, w in LEVERS[n].words if k in pre}
        if not mine:
            continue
        for other in LEVERS.values():
            if n in other.replaced_by and other.name not in names:
                for k, w in other.words:
                    if k in mine and k not in out:
                        out[k] = w
    return out


def apply(res, names: List[str], resourced=(), restored=None) -> Dict[str, List[str]]:
    """Drop ablated optimizations' variables from `res` and add them to `res.unsets`."""
    removed: Dict[str, List[str]] = {}
    resourced = set(resourced)
    restored = dict(restored or {})
    for n in names:
        keys = list(switches(n))
        if resourced & set(LEVERS[n].env_keys):
            keys = [k for k in keys if k in LEVERS[n].env_keys]
        for k in keys:
            if k in restored:
                continue
            res.exports.pop(k, None)
            res.extras.pop(k, None)
            res.pre_exports.pop(k, None)
            if k not in res.unsets:
                res.unsets.append(k)
        removed[n] = keys
    return removed


def leaks(names: List[str], applied: List[str], environ: Mapping[str, str]) -> Dict[str, str]:
    """Return ablated optimizations that took effect anyway, with the matching marker or variable."""
    from .stack import MARKERS, BAD, MODULE_PROOF

    out: Dict[str, str] = {}
    for n in names:
        lv = LEVERS[n]
        if lv.probe == "marker" and n in MARKERS:
            # Optimizations selected by the same variable can share a marker, so check the variable first.
            if lv.words and any(environ.get(k) != w for k, w in lv.words):
                continue
            family, good_marks = MARKERS[n]
            hits = [
                a
                for a in applied
                if a.startswith(family)
                and any(m.casefold() in a.casefold() for m in good_marks)
                and not any(b in a for b in BAD)
            ]
            proof = MODULE_PROOF.get(n)
            if hits and (proof is None or proof in sys.modules):
                out[n] = hits[0]
        elif lv.env_keys and all(environ.get(k) for k in lv.env_keys):
            if lv.words and any(environ.get(k) != w for k, w in lv.words):
                continue
            out[n] = "environment variable still set: " + ",".join(f"{k}={environ.get(k)}" for k in lv.env_keys)
    return out


def token(names: List[str]) -> str:
    return f" {TOKEN}={','.join(names)}" if names else ""

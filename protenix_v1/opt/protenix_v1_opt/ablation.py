"""Parse `MODEL_OPT_LEVERS_OFF` to run a mode without some of its optimizations."""

from __future__ import annotations

import os
from typing import List, Mapping, Optional, Sequence, Tuple

ENV = "MODEL_OPT_LEVERS_OFF"
REASON = "ablated"
TOKEN = "ablated"
TRIMUL_WORDS = ("exact", "fast")


class AblationError(ValueError):
    """Raised for an invalid ablation request."""


def requested(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    """Return the optimization names in `MODEL_OPT_LEVERS_OFF`, in order, without duplicates."""
    env = os.environ if environ is None else environ
    out: List[str] = []
    for tok in (env.get(ENV) or "").split(","):
        name = tok.strip()
        if name and name not in out:
            out.append(name)
    return out


def arm_words(arm: str) -> Tuple[str, ...]:
    parts = [p for p in str(arm).replace(",", "+").split("+") if p]
    if not parts:
        return ()
    head, rest = parts[0], parts[1:]
    if head in TRIMUL_WORDS:
        return (head, *rest)
    return tuple(rest if head == "stock" else parts)


def mode_set(arm: str, memory_levers: Sequence[str] = ()) -> Tuple[str, ...]:
    return (*arm_words(arm), *tuple(memory_levers))


def validate(
    mode: str, names: Sequence[str], arm: str, memory_levers: Sequence[str] = (), known: Sequence[str] = ()
) -> None:
    """Raise AblationError unless `names` is a strict subset of the mode's optimizations."""
    if not names:
        return
    if mode == "off":
        raise AblationError(off_refusal(names))
    allowed = mode_set(arm, memory_levers)
    universe = set(known) | set(allowed)
    unknown = [n for n in names if n not in universe]
    if unknown:
        raise AblationError(
            f"{ENV}={','.join(names)}: unknown optimization {unknown}, expected one of: {sorted(universe)}"
        )
    outside = [n for n in names if n not in allowed]
    if outside:
        raise AblationError(
            f"{ENV}={','.join(names)}: mode {mode} does not use {outside}, expected one of: {list(allowed)}"
        )
    left = [x for x in allowed if x not in names]
    if not left:
        raise AblationError(
            f"{ENV}={','.join(names)}: this disables every optimization of mode {mode}, which is the same as --mode off"
        )


def off_refusal(names: Sequence[str]) -> str:
    return f"{ENV}={','.join(names)} has no effect in mode off. Unset it to run the original code"


def reduce_arm(arm: str, names: Sequence[str]) -> str:
    """Remove `names` from the `+`-separated `arm`, setting an ablated trimul value to `stock`."""
    parts = [p for p in str(arm).replace(",", "+").split("+") if p]
    if not parts:
        return arm
    head, rest = parts[0], parts[1:]
    if head not in TRIMUL_WORDS and head != "stock":
        head, rest = "stock", parts
    if head in names:
        head = "stock"
    kept = [lv for lv in rest if lv not in names]
    return "+".join([head, *kept])


def split(names: Sequence[str], memory_levers: Sequence[str]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """Return (names not in `memory_levers`, names in `memory_levers`)."""
    mem = set(memory_levers)
    return tuple(n for n in names if n not in mem), tuple(n for n in names if n in mem)


def switches(names: Sequence[str], memory_levers: Sequence[str]) -> dict:
    mem = set(memory_levers)
    return {n: False for n in names if n in mem}


def token(names: Sequence[str]) -> str:
    return f" {TOKEN}={','.join(names)}" if names else ""

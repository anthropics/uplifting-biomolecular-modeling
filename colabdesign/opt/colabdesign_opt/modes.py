"""Defines each mode's optimizations, numerics class and guarantee versus upstream.

A mode name with one or more `-no-<opt>` suffixes runs that mode without those optimizations.
"""

from __future__ import annotations

import os
from typing import Dict, NamedTuple, Optional, Tuple

import re

from opt_core.modes import ModeError, ModeTable, levers_label

from . import registry
from .names import (
    ABLATION_CLASS,
    ABLATION_SEP,
    DEFAULT_MODE,
    KIT_ROUTE_MODES,
    MODE_FAST,
    MODE_NAMES,
    MODE_OFF,
    split_mode_word,
)

MODE_EXACT = "exact"
LEVER_ID = re.compile(r"[a-z][a-z0-9_]*$")

ENV = "COLABDESIGN_OPT"
SIZE_GATE_TOKENS = 384  # Above this many tokens, upstream uses subbatch_size=4 (follows colabdesign/af/prep.py:25-32).
STOCK_SUBBATCH = 4


class Mode(NamedTuple):
    name: str
    levers: Tuple[str, ...]
    tier: Optional[int]  # 1: bit-identical to upstream, 2: close to upstream, None: upstream.
    numerics_class: Optional[str]
    guarantee: str
    route: str


def candidates_of(mode: str) -> Tuple[str, ...]:
    """Return the candidate optimizations for a mode, in registry order."""
    if mode == MODE_FAST:
        return registry.ORDER
    if mode == MODE_EXACT:
        return registry.levers_of_numerics("exact")
    return ()


def mode_set(candidates: Tuple[str, ...]) -> Tuple[str, ...]:
    return registry.mode_set(candidates)


def levers_of(mode: str) -> Tuple[str, ...]:
    """Return a mode's optimizations, excluding superseded ones."""
    return mode_set(candidates_of(mode))


def class_of(levers: Tuple[str, ...]) -> Optional[str]:
    if not levers:
        return None
    return max((registry.LEVERS[l].numerics for l in levers), key=registry.NUMERICS.index)


MODES: Dict[str, Mode] = {
    MODE_OFF: Mode(MODE_OFF, (), None, None, "the original code, with no optimizations", "stock"),
    **(
        {
            MODE_EXACT: Mode(
                MODE_EXACT,
                levers_of(MODE_EXACT),
                1,
                class_of(levers_of(MODE_EXACT)),
                "same outputs as the original, bit for bit, for the same seed",
                "kit",
            )
        }
        if levers_of(MODE_EXACT)
        else {}
    ),
    MODE_FAST: Mode(
        MODE_FAST,
        levers_of(MODE_FAST),
        2,
        class_of(levers_of(MODE_FAST)),
        "the optimizations of mode exact plus custom GPU kernels; results are repeatable, but each step differs "
        "slightly from the original",
        "kit",
    ),
}


def _unknown(name) -> str:
    return (
        f"unknown mode {name!r} (expected {'|'.join(MODES)}, or "
        + ", ".join(
            f"{m}{ABLATION_SEP}<lever>[{ABLATION_SEP}<lever>...] without the named levers of {m}'s "
            f"{levers_label(MODES[m].levers)}"
            for m in KIT_ROUTE_MODES
        )
        + ")"
    )


TABLE = ModeTable(modes=MODE_NAMES, default=DEFAULT_MODE, unknown_message=_unknown)
# `MODE_NAMES` in names.py must match `MODES`.
assert (
    tuple(MODES) == MODE_NAMES
    and all(MODES[m].route == "kit" for m in KIT_ROUTE_MODES)
    and MODES[MODE_OFF].route == "stock"
)


class Resolved(NamedTuple):
    mode: str
    levers: Tuple[str, ...]
    tier: Optional[int]
    numerics_class: object
    route: str
    line: str
    base: Optional[str] = None
    ablated: Tuple[str, ...] = ()
    restored: Tuple[str, ...] = ()


def resolve(mode: Optional[str]) -> Resolved:
    """Resolve a mode name, or one with `-no-<opt>` suffixes, to a `Resolved`."""
    base, drops = split_mode_word(mode)
    if not drops:
        try:
            name = TABLE.check(mode)
        except ModeError as e:
            raise ValueError(str(e)) from None
        m = MODES[name]
        return Resolved(m.name, m.levers, m.tier, m.numerics_class, m.route, m.guarantee)
    m = MODES.get(base)
    universe = candidates_of(base) if m is not None else ()
    ok = (
        m is not None
        and base in KIT_ROUTE_MODES
        and all(LEVER_ID.match(d) for d in drops)
        and len(set(drops)) == len(drops)
        and set(drops) <= set(universe)
    )
    kept = mode_set(tuple(l for l in universe if l not in drops)) if ok else ()
    # Each `-no-` suffix must have an effect, and at least one optimization must remain.
    ok = (
        ok
        and bool(kept)
        and all(d in mode_set(tuple(l for l in universe if l not in (set(drops) - {d}))) for d in drops)
    )
    if not ok:
        raise ValueError(_unknown(str(mode).strip()))
    ablated = tuple(l for l in universe if l in drops)
    restored = tuple(l for l in kept if l not in m.levers)
    word = base + "".join(ABLATION_SEP + l for l in ablated)
    return Resolved(
        word,
        kept,
        None,
        ABLATION_CLASS,
        m.route,
        f"{ABLATION_CLASS}: {base} without "
        f"{','.join(ablated)}{(' (restored: ' + ','.join(restored) + ')') if restored else ''}; this is a custom "
        "mode, so results are not guaranteed to match the original",
        base,
        ablated,
        restored,
    )


def describe(res: Resolved) -> str:
    return (
        f"mode={res.mode} levers={levers_label(res.levers)} route={res.route}"
        + (f" base={res.base} ablated={','.join(res.ablated)}" if res.ablated else "")
        + (f" restored={','.join(res.restored)}" if res.restored else "")
    )


def mode_from_env(environ=None) -> Optional[str]:
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV) or "").strip().lower()
    return v or None


def table_rows() -> list:
    head = ["| mode | levers | numerics class | tier | guarantee vs stock (`off`) | arm |", "|---|---|---|---|---|---|"]
    return head + [
        f"| `{m.name}`{' (default)' if m.name == DEFAULT_MODE else ''} | {levers_label(m.levers)} | "
        f"{m.numerics_class if m.numerics_class is not None else 'stock'} | "
        f"{m.tier if m.tier is not None else chr(8212)} | {m.guarantee} | "
        f"{'kit_launch.py' if m.route == 'kit' else 'stock_launch.py'} |"
        for m in MODES.values()
    ]

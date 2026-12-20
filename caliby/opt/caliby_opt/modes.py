"""Map a (mode, variant) pair to the environment variables that enable its optimizations."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from . import stack

MODES: Tuple[str, ...] = ("off", "exact", "fast")
VARIANTS: Tuple[str, ...] = ("single", "ensemble32")
DEFAULT_VARIANT = "single"
KIT_MODE_OF: Dict[str, str] = {"single": "fast", "ensemble32": "exact"}
# On ensemble32, `fast` sets the same environment variables as `exact`.
MODES_OF: Dict[str, Tuple[str, ...]] = {"single": ("off", "fast"), "ensemble32": ("off", "exact", "fast")}
DEFAULT_MODE = "fast"
TIER_OF: Dict[str, int] = {"exact": 1, "fast": 2}
RUNS_AS_OFF = {
    (
        "exact",
        "single",
    ): (
        "exact mode only speeds up ensemble32, which you choose with --variant or CALIBY_VARIANT. Unlike fast mode, "
        "this run doesn't warn about constraints that may not apply as written"
    )
}
CLEAN_LEVER = "loader"
SWITCH_RE = re.compile(r"\b(CALIBY_(?:FAST|X)_[A-Z_]+)=(\S+)")


@dataclass(frozen=True)
class Row:
    key: str
    variant: str
    switches: str
    label: str
    clean_workers: Optional[int]
    ensemble: int = 0


# Template for the two `single` entries in ROWS.
SINGLE_SWITCHES = (
    "CALIBY_FAST_SAMPLER=2 CALIBY_FAST_POTTS_PARAMS=2 CALIBY_X_SPARSE_EXACT=2 CALIBY_X_LCP=1 CALIBY_X_CLEAN={clean} "
    "CALIBY_X_BG_CIF=fork CALIBY_X_MULTISEQ=1 CALIBY_X_CIF_WORKERS=8"
)
ENSEMBLE_SWITCHES = (
    "CALIBY_FAST_SAMPLER=2 CALIBY_FAST_POTTS_PARAMS=2 CALIBY_X_SPARSE_EXACT=2 CALIBY_X_LCP=1 CALIBY_X_TIED_DET=1 "
    "CALIBY_X_ENS_WORKERS=8 CALIBY_X_PP_CACHE=1 CALIBY_X_BG_CIF=fork CALIBY_X_PP_NOSYNC=1 CALIBY_X_PP_FASTPDB=1 "
    "CALIBY_X_MULTISEQ=1 CALIBY_X_CIF_WORKERS=8"
)

ROWS: Dict[str, Row] = {
    "single/serial": Row("single/serial", "single", SINGLE_SWITCHES.format(clean="0"), "single", 1),
    "single/loader": Row(
        "single/loader", "single", SINGLE_SWITCHES.format(clean="loader"), "single, parallel cleaning", 4
    ),
    "ensemble32": Row("ensemble32", "ensemble32", ENSEMBLE_SWITCHES, "ensemble", 1, ensemble=32),
}

ALTERNATIVES: Dict[str, str] = {
    "cleaning": "With --clean_workers above 1, the inputs are cleaned in parallel.",
    "ensemble workers": "Eight workers read the conformers.",
}


@dataclass(frozen=True)
class Resolution:
    mode: str
    variant: str
    row: Optional[Row]
    env: Dict[str, str]
    clean_workers: int
    source: Optional[str]
    label: Optional[str]
    alternatives: Tuple[str, ...]

    @property
    def line(self) -> str:
        return " ".join(f"{k}={v}" for k, v in self.env.items())


def line_switches(text: str) -> Dict[str, str]:
    """Parse CALIBY_FAST_* and CALIBY_X_* values in a line, using defaults for ${VAR:-default}."""
    text = re.split(r"\s#", text, maxsplit=1)[0]
    out: Dict[str, str] = {}
    for name, value in SWITCH_RE.findall(text):
        m = re.fullmatch(r"\$\{[A-Z_]+:-([^}]*)\}", value)
        if m:
            value = m.group(1)
        out[name] = re.sub(r"[`'\".,;)]+$", "", value).strip("`'\"")
    return out


def row_switches(row: Row) -> Dict[str, str]:
    out = line_switches(row.switches)
    if not out:
        raise RuntimeError(f"{row.key} sets no optimization: {row.switches!r}")
    return out


def is_kit_mode(mode: Optional[str]) -> bool:
    return mode in TIER_OF


def default_mode(variant: Optional[str] = None) -> str:
    """Return the mode the command line uses when neither --mode nor CALIBY_OPT is given."""
    variant = variant or DEFAULT_VARIANT
    if variant not in MODES_OF:
        raise ValueError(f"unknown variant {variant!r} (expected {'|'.join(VARIANTS)})")
    return DEFAULT_MODE


def mode_refusal(mode: str, variant: Optional[str] = None) -> Optional[str]:
    """Return an error message for an unknown mode or variant, else None."""
    variant = variant or DEFAULT_VARIANT
    if mode not in MODES:
        return f"unknown mode {mode!r} (expected {'|'.join(MODES)})"
    if variant not in VARIANTS:
        return f"unknown variant {variant!r} (expected {'|'.join(VARIANTS)})"
    return None


def row_for(mode: str, variant: str, clean_workers: Optional[int] = None) -> Optional[Row]:
    why = mode_refusal(mode, variant)
    if why:
        raise ValueError(why)
    if mode == "off" or (mode, variant) in RUNS_AS_OFF:
        return None
    if variant == "single":
        if (clean_workers or 1) > 1:
            return ROWS["single/loader"]
        return ROWS["single/serial"]
    if variant == "ensemble32":
        return ROWS["ensemble32"]
    raise ValueError(f"unknown variant {variant!r} (expected {'|'.join(VARIANTS)})")


def resolve(mode: str, variant: Optional[str] = None, clean_workers: Optional[int] = None) -> Resolution:
    """Resolve a mode and variant to their configuration and environment variables."""
    variant = variant or DEFAULT_VARIANT
    why = mode_refusal(mode, variant)
    if why:
        raise ValueError(why)
    cw = 1 if clean_workers is None else int(clean_workers)
    if cw < 1:
        raise ValueError("clean_workers must be >= 1")
    if mode == "off" or (mode, variant) in RUNS_AS_OFF:
        return Resolution(mode, variant, None, {}, cw, None, None, ())
    row = row_for(mode, variant, cw)
    alts = ("cleaning",) if variant == "single" else ("ensemble workers",)
    return Resolution(mode, variant, row, row_switches(row), cw, f"modes.py:{row.key}", row.label, alts)


def table() -> Dict[str, Dict[str, str]]:
    return {k: row_switches(r) for k, r in ROWS.items()}


def jit_cache_key() -> str:
    """Return the key used for the Triton cache directory."""
    return stack.stack_key()

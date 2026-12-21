"""Complexa kit modes and the optimizations that each one enables."""

from __future__ import annotations

from typing import Mapping, Optional, Tuple

from opt_core.modes import ModeError, ModeTable, mode_argument

OFF, EXACT, FAST, BIG = "off", "exact", "fast", "big"
MODES = (OFF, EXACT, FAST, BIG)
STOCK_MODES = (OFF,)
EXACT_SET: Tuple[str, ...] = ("onehot_f32", "target_hoist", "pair_assembly", "loop_desync")
KIT_MODES = {  # Optimizations enabled by each mode, the same on every GPU.
    EXACT: EXACT_SET,
    FAST: EXACT_SET + ("pair_bias_fused", "attn_sdpa"),
    BIG: EXACT_SET + ("pair_bias_rows",),
}
TIERS = {EXACT: "exact", FAST: "tolerance", BIG: "exact"}
DEFAULT_MODE = FAST
SERVED = MODES
ENV_MODE = "COMPLEXA_OPT"
ENV_RECORD = "COMPLEXA_OPT_RECORD"
ROUTES = {OFF: "stock", EXACT: "kit", FAST: "kit", BIG: "kit"}
ROUTE_WORDS = {
    "stock": "the original 'complexa generate' command, without optimizations",
    "kit": "the original 'complexa generate' command, with this mode's optimizations",
}
ESCAPE = "--mode off"

TABLE = ModeTable(MODES, DEFAULT_MODE, unknown_message=lambda v: f"unknown mode {v!r}. Choose from: {', '.join(MODES)}")


class ModeConflict(ModeError):
    """Raised when `--mode` and `COMPLEXA_OPT` name different modes."""


def requested(cli_value: Optional[str], environ: Optional[Mapping[str, str]] = None) -> str:
    """Return the requested mode name without validating it."""
    import os

    environ = os.environ if environ is None else environ
    for v in (cli_value, environ.get(ENV_MODE)):
        if v is not None and str(v).strip():
            return str(v).strip().lower()
    return DEFAULT_MODE


def resolve(cli_value: Optional[str], environ: Optional[Mapping[str, str]] = None) -> str:
    """Return the run's mode, rejecting unknown names and conflicts."""
    import os

    environ = os.environ if environ is None else environ
    env_value = environ.get(ENV_MODE)
    if cli_value and str(cli_value).strip() and env_value and str(env_value).strip():
        a, b = TABLE.check(cli_value), TABLE.check(env_value)
        if a != b:
            raise ModeConflict(f"--mode {a} conflicts with {ENV_MODE}={b}. Remove --mode or unset {ENV_MODE}")
    return mode_argument(cli_value, env_value, TABLE)


def route_of(mode: str) -> str:
    if mode not in ROUTES:
        raise ValueError(TABLE.unknown_message(mode))
    return ROUTES[mode]


def levers_of(mode: str) -> Tuple[str, ...]:
    return tuple(KIT_MODES.get(mode, ()))

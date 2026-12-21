"""Mode names for the ESM-IF1 kit and the optimizations each enables."""

from __future__ import annotations

from typing import Mapping, Optional

from opt_core.modes import ModeError, ModeTable, mode_argument  # noqa: F401

MODES = ("off", "fast")
OFF, FAST = MODES
STOCK = "stock"
KIT = "kit"
BATCHED = "batched_sampling"
KIT_MODES = {FAST: (BATCHED,)}
DEFAULT_MODE = FAST
ENV_MODE = "ESM_IF1_OPT"
ROUTES = {OFF: STOCK, FAST: KIT}
WORDS = {
    OFF: (
        "runs the original sample_sequences.py once per structure, one sequence at a time, with no "
        "seed and no optimizations"
    ),
    FAST: "loads the model and sets the seed once, then samples sequences in batches",
}

TABLE = ModeTable(MODES, DEFAULT_MODE)


class ModeConflict(ModeError):
    """``--mode`` and ``ESM_IF1_OPT`` name different modes."""


def resolve(cli_value: Optional[str], environ: Optional[Mapping[str, str]] = None) -> str:
    """Return the mode from `--mode` or `ESM_IF1_OPT`, else the default."""
    import os

    environ = os.environ if environ is None else environ
    env_value = environ.get(ENV_MODE)
    if cli_value and str(cli_value).strip() and env_value and str(env_value).strip():
        a, b = TABLE.check(cli_value), TABLE.check(env_value)
        if a != b:
            raise ModeConflict(f"--mode {a} conflicts with {ENV_MODE}={b}. Remove --mode or unset {ENV_MODE}.")
    return mode_argument(cli_value, env_value, TABLE)


def is_kit(mode: str) -> bool:
    return mode != OFF


def levers(mode: str) -> tuple:
    return tuple(KIT_MODES.get(mode, ()))


def route_of(mode: str) -> str:
    return ROUTES[mode]

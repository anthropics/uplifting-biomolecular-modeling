"""Environment flag, eligibility checks and counters for concurrent multi-sequence Potts sampling."""

from typing import Optional

from . import fast_sampler, report
from .env_words import int_word

SWITCH = "CALIBY_X_MULTISEQ"
FALLBACK_MARKER = f"[{SWITCH}]"
STATE = {"calls": 0, "sequences": 0, "serial_calls": 0, "serial_reasons": {}, "rng": None}


def level() -> int:
    """Return 0 for serial, 1 for concurrent."""
    value = int_word(SWITCH, default=0)
    if value > 1:
        from .env_words import UsageError

        raise UsageError(f"[{SWITCH}] malformed value {value!r}: expected 0 | 1")
    return value


def refusal(
    fast_sampler_level: int,
    proposal: str,
    rejection_step: bool,
    differentiable_penalty: bool,
    is_cuda: bool,
    return_trajectory: bool = False,
) -> Optional[str]:
    """Return a reason the call must run serially, or None."""
    if fast_sampler_level < 2:
        return 'it needs CALIBY_FAST_SAMPLER=2'
    return fast_sampler.refusal(proposal, rejection_step, differentiable_penalty, is_cuda, return_trajectory)


def note_serial(reason: str) -> None:
    if reason == fast_sampler.OTHER_SAMPLER:
        return
    report.lose(reason, SWITCH)
    STATE["serial_calls"] += 1
    STATE["serial_reasons"][reason] = STATE["serial_reasons"].get(reason, 0) + 1


def note_served(n_seqs: int, rng: Optional[dict] = None) -> None:
    STATE["calls"] += 1
    STATE["sequences"] += int(n_seqs)
    if rng is not None:
        STATE["rng"] = dict(rng)


def census_word() -> str:
    word = f"{STATE['calls']}calls/{STATE['sequences']}seqs"
    if STATE["serial_calls"]:
        word += f",serial:{STATE['serial_calls']}"
    return word


def may_bypass(*samplers) -> bool:
    """Return whether the concurrent path may replace these sampler functions."""
    from .script_patches import gated, is_shipped

    return not gated(SWITCH, None if all(map(is_shipped, samplers)) else "own_sampler")

"""Define the supported mode and compile_model combinations and their expected kernel statuses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

KERNEL_ACCELERATORS: Tuple[str, ...] = ("compile", "atom_attn", "cueq", "ds4sci", "rmsnorm")
# Upstream's cuEquivariance and DeepSpeed4Science paths are unused at the pinned version.
_NA_UPSTREAM = {"cueq": "n/a-upstream", "ds4sci": "n/a-upstream"}
_NA = {**_NA_UPSTREAM, "rmsnorm": "engaged"}


@dataclass(frozen=True)
class Route:
    name: str
    mode: str
    compile: bool
    expected: Dict[str, str]
    preflight_gate: bool = False  # Warn or fail early if atom attention would use upstream's sparse path.
    attn_pin: bool = False  # Choose between dense and sparse atom attention once per shape.
    enforce: bool = True  # If False, a mismatched kernel status never stops the run.
    doc: str = ""


ROUTES: Dict[str, Route] = {
    "stock": Route(
        "stock",
        "off",
        True,
        {"compile": "engaged", **_NA},
        enforce=False,
        doc="the original code with compile_model=true",
    ),
    "default": Route(
        "default",
        "off",
        False,
        {"compile": "off-by-route", **_NA_UPSTREAM},
        enforce=False,
        doc="the original code with its default settings",
    ),
    "exact": Route(
        "exact",
        "exact",
        False,
        {"compile": "off-by-route", "atom_attn": "engaged", **_NA},
        preflight_gate=True,
        attn_pin=True,
        doc="exact mode",
    ),
    "fast": Route(
        "fast",
        "fast",
        False,
        {"compile": "engaged", "atom_attn": "engaged", **_NA},
        preflight_gate=True,
        attn_pin=True,
        doc="fast mode",
    ),
}
COMPILE_UNDER_EXACT = "exact mode doesn't support compile_model=true, because compiling changes the results slightly."
COMPILE_UNDER_FAST = "fast mode doesn't support compile_model=true, because it compiles the model itself."
COMPILE_REFUSED = {"exact": COMPILE_UNDER_EXACT, "fast": COMPILE_UNDER_FAST}


def route_of(mode: str, tokens=None) -> Route:
    """Return the configuration that matches `mode` and the compile_model setting in `tokens`."""
    from .settings import compile_requested

    want = compile_requested(tokens or [])
    for r in ROUTES.values():
        if r.mode == mode and r.compile == want:
            return r
    if want and mode in COMPILE_REFUSED:
        raise ValueError(COMPILE_REFUSED[mode])
    raise ValueError(
        f"mode {mode!r} with compile_model={'true' if want else 'false'} is not a route ({'|'.join(ROUTES)})"
    )


def route_refusal(tokens, mode: str) -> Optional[str]:
    """Return why `mode` does not support the compile_model setting in `tokens`, or None."""
    try:
        route_of(mode, tokens)
    except ValueError as e:
        return str(e)
    return None

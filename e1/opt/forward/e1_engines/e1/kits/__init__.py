"""Registry of E1 kits and a loader that checks each kit's interface."""

from __future__ import annotations

import functools
import importlib
import re
import sys

KIT_SURFACE = (
    "KIT", "LEVERS", "TESTED_SHAPES", "kit_files", "apply", "counters_snapshot", "counters_delta",
    "expected_per_forward", "stamp", "KitRefused",
)

KITS = {
    "v0": "e1_engines.e1.kits.v0",
    "ew1": "e1_engines.e1.kits.ew1",
    "v1": "e1_engines.e1.kits.v1",
    "attn": "e1_engines.e1.kits.attn",
    "v1.2": "e1_engines.e1.kits.v1_2",
    "ew1_i64": "e1_engines.e1.kits.ew1_i64",
    "multiseq": "e1_engines.e1.kits.multiseq",
    "kvcache": "e1_engines.e1.kits.kvcache",
    "tokenmemo": "e1_engines.e1.kits.tokenmemo",
    "v2.0": "e1_engines.e1.kits.eager",
}  # Includes `v1.2`, ew1_i64, multiseq, kvcache and tokenmemo.


def assert_kit_surface(mod) -> None:
    missing = [a for a in KIT_SURFACE if not hasattr(mod, a)]
    if missing:
        raise RuntimeError(f"Module {getattr(mod, '__name__', mod)!r} is missing the attributes {missing}")


def load_kit(name: str):
    if name not in KITS:
        raise KeyError(f"Unknown optimization module {name!r} (expected one of {sorted(KITS)})")
    mod = importlib.import_module(KITS[name])
    assert_kit_surface(mod)
    if mod.KIT != name:
        raise RuntimeError(f"Module {KITS[name]} has KIT={mod.KIT!r}, expected {name!r}")
    return mod


@functools.cache
def stand_aside(levers: str, reason: str, effect: str = "The call runs the original code, which is slower.") -> None:
    """Warn once per distinct message that the optimizations in `levers` are off."""
    print(f"[e1-opt] WARNING: SPEED-UP OFF: {levers}: {reason}. {effect}", file=sys.stderr, flush=True)


def described(error: Exception) -> str:
    """Return the error as it was raised, with any access token masked."""
    return re.sub(
        r"(?<=://)[^/\s]+(?=@)|\bhf_[A-Za-z0-9]{20,}|(?<=Bearer )\S+", "***", f"{type(error).__name__}: {error}"
    )

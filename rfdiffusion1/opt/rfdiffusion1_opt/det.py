"""Seed override for `design --det 1`.

With it, `exact` aims to match `off` byte for byte. Outputs still depend on the CPU type and on
whether a design runs first in its process.
"""

from typing import List

SEED_OVERRIDE = "inference.deterministic=True"
SEED_KEY = SEED_OVERRIDE.split("=", 1)[0]
HOST_CLASS_RULE = "identical results need the same kind of CPU, and the same position of the design within its run"
LEVELS = (0, 1)
DEFAULT_LEVEL = 0
LEVEL_WHAT = {
    0: "not seeded, so two runs give different designs",
    1: f"{SEED_OVERRIDE}: each design is seeded with its index",
}


def stock_overrides(det: bool = False, typed=()) -> List[str]:
    """Return the seed override if `det` is set and `typed` does not already set its key."""
    typed_keys = {str(o).split("=", 1)[0].lstrip("+") for o in (typed or [])}
    return [SEED_OVERRIDE] if det and SEED_KEY not in typed_keys else []

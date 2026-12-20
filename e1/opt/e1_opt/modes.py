"""Mode table for the E1 kit.

`off` runs upstream E1, and `exact` runs the optimized code, aiming for bit-identical outputs when
both use `--det 1`. `fast` and `big` are not supported.
"""

from __future__ import annotations

import ast
import os
from typing import Dict, NamedTuple, Optional, Tuple

MODES = ("off", "exact")
DEFAULT_MODE = "exact"
KIT_MODE = "eager"  # Must match the kit's MODE constant.
KERNELS_ALL = ("flash_attn", "hub_layernorm", "flex_attention")  # Must match accel.ACCELERATORS.
NOT_SHIPPED = ("fast", "big")


class ModeEntry(NamedTuple):
    mode: str
    runner: str
    kit_mode: Optional[str]
    active: bool
    what: str
    kernels: Tuple[str, ...]


MODE_TABLE: Dict[str, ModeEntry] = {
    "off": ModeEntry("off", "e1_opt.stock_score", None, False, "the original E1, without optimizations", KERNELS_ALL),
    "exact": ModeEntry(
        "exact", "e1_opt.kit_score", KIT_MODE, True, "optimizations that keep the original's results", KERNELS_ALL
    ),
}
KIT_MODES = tuple(m for m, e in MODE_TABLE.items() if e.active)
assert tuple(MODE_TABLE) == MODES == ("off", "exact") and KIT_MODES == ("exact",)


def kernels_expected(mode: Optional[str]) -> Tuple[str, ...]:
    return tuple(entry(mode).kernels)


def check_mode(mode: Optional[str]) -> str:
    """Normalize a mode name, raising ValueError for unknown or unsupported modes."""
    m = (mode or DEFAULT_MODE).strip().lower()
    if m in NOT_SHIPPED:
        raise ValueError(f"mode {m} is not available for E1 (modes: {'|'.join(MODES)})")
    if m not in MODE_TABLE:
        raise ValueError(f"unknown mode {mode!r} (expected {'|'.join(MODES)})")
    return m


def entry(mode: Optional[str]) -> ModeEntry:
    return MODE_TABLE[check_mode(mode)]


def kit_constants(kit_dir: str) -> dict:
    """Read KIT and MODE from the kit's `__init__.py` without importing it."""
    path = os.path.join(kit_dir, "__init__.py")
    tree = ast.parse(open(path, "r", encoding="utf-8").read(), filename=path)
    out = {"file": path, "KIT": None, "MODE": None}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in ("KIT", "MODE")
        ):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def kit_version(kit_dir: str) -> Optional[str]:
    return kit_constants(kit_dir).get("KIT")


def lock_check(kit_dir: str) -> list:
    """Return a list of problems with the kit's KIT and MODE constants."""
    kc = kit_constants(kit_dir)
    bad = []
    if not kc.get("KIT"):
        bad.append(f"KIT not found in {kc['file']}")
    if kc.get("MODE") != KIT_MODE:
        bad.append(f"the kit's MODE is {kc.get('MODE')!r}, the package expects {KIT_MODE!r} ({kc['file']})")
    return bad

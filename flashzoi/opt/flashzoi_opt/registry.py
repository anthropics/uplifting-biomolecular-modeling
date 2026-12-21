"""Registry of the kit's optimizations, built from the tables in `modes.kit_table`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

from . import modes

KIT_KERNEL_FILE = "fz_exact.py"
KIT_WRAPPER_FILE = "_wrap.py"
APPLY_LINE = "kit.KitRunner(model, **modes.MODE_ARGS[mode])"  # Code that enables the optimizations in `exact` mode.
FIELD = "forward"


@dataclass(frozen=True)
class Component:
    name: str
    field: str
    kit_class: str  # The kit's LEVER_CLASS entry, copied verbatim.
    source: str
    switch: str
    tier: str = "T1"


MODE_KNOBS = {
    "exact": {
        "numerics": "tf32",
        "tier": "T1",
        "note": "the default: uses PyTorch's default TF32 settings and gives the same results as the original",
    }
}


def components(kit_root: Optional[str] = None, table: Optional[dict] = None) -> Dict[str, Component]:
    """Return the optimizations, keyed by name, from the kit's tables."""
    t = table if table is not None else modes.kit_table(kit_root)
    out = {}
    for name in t["LEVERS"]:
        cls = t["LEVER_CLASS"].get(name)
        if cls is None:
            raise KeyError(f"optimization {name!r} has no description")
        out[name] = Component(
            name=name,
            field=FIELD,
            kit_class=cls,
            source=f"{KIT_KERNEL_FILE} (wired by {KIT_WRAPPER_FILE} KitRunner)",
            switch=APPLY_LINE,
        )
    return out


def component_names(kit_root: Optional[str] = None, table: Optional[dict] = None) -> tuple:
    return tuple(components(kit_root, table))


def device_names(kit_root: Optional[str] = None, table: Optional[dict] = None) -> tuple:
    t = table if table is not None else modes.kit_table(kit_root)
    return tuple(t["PINS"].get("device_names") or ())

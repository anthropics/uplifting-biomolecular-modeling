"""Defines the optimizations and environment variables that each mode enables."""

import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from opt_core.modes import ModeError, ModeTable

from .registry import KIT_RELPATH, KIT_SWITCHES, LEVER_FILE, LEVERS, PACKAGE_LEVERS

ENV = "PXDESIGN_OPT"  # Environment variable that selects the mode.
MODES: Tuple[str, ...] = ("off", "exact", "fast", "big")
FAST_MODE: Optional[str] = "fast"
DEFAULT_MODE: str = FAST_MODE


def unknown_message(value) -> str:
    return f"unknown mode {value!r}; expected one of {'|'.join(MODES)}"


TABLE = ModeTable(modes=MODES, default=DEFAULT_MODE, unknown_message=unknown_message)
SWITCHES: Tuple[str, ...] = tuple(KIT_SWITCHES)
EXACT_SWITCHES: Tuple[str, ...] = ("PXD_HOIST", "PXD_HOIST_MODE", "PXD_HOIST_MASK")
HOIST_LEVERS: Tuple[str, ...] = tuple(LEVERS)
SIZE_LEVERS: Tuple[str, ...] = ("featdiet", "padmask", "rowpipe")
FAST_LEVERS: Tuple[str, ...] = ("featdiet", "padmask", "tf32", "sdedup")
BIG_LEVERS: Tuple[str, ...] = SIZE_LEVERS + ("tf32", "sdedup")
ROWS_VALUE = "rows"  # Alternate PXD_HOIST_MODE value, used by `fast` and `big`.


@dataclass(frozen=True)
class ModeSpec:
    name: str
    levers: Tuple[str, ...]
    env: Dict[str, str]
    promise: str
    package_levers: Tuple[str, ...] = ()
    # Numerics tier: "1" matches upstream in deterministic runs, "2" allows small differences,
    # "stock" is upstream itself.
    tier: str = "1"

    @property
    def all_levers(self) -> Tuple[str, ...]:
        return tuple(self.levers) + tuple(self.package_levers)


_EXACT_ENV = {k: KIT_SWITCHES[k][0] for k in EXACT_SWITCHES}  # Must match the switch defaults in `LEVER_FILE`.

KIT_MODES: Dict[str, ModeSpec] = {
    "exact": ModeSpec(
        "exact",
        HOIST_LEVERS,
        dict(_EXACT_ENV),
        "output identical to the original PXDesign when both run with --det 1",
        package_levers=(),
        tier="1",
    ),
    "big": ModeSpec(
        "big",
        HOIST_LEVERS,
        dict(_EXACT_ENV, PXD_HOIST_MODE=ROWS_VALUE),
        "lower memory use for larger inputs, with output that differs numerically from the original PXDesign",
        package_levers=BIG_LEVERS,
        tier="2",
    ),
    "fast": ModeSpec(
        "fast",
        HOIST_LEVERS,
        dict(_EXACT_ENV, PXD_HOIST_MODE=ROWS_VALUE),
        "faster inference (the default), with output that differs numerically from the original PXDesign",
        package_levers=FAST_LEVERS,
        tier="2",
    ),
    "off": ModeSpec("off", (), {}, "the original PXDesign code, without the kit's optimizations", tier="stock"),
}


@dataclass
class Resolution:
    mode: str
    levers: Tuple[str, ...]
    env: Dict[str, str]
    package_levers: Tuple[str, ...] = ()
    tier: str = "1"
    dropped: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def levers_planned(self) -> List[str]:
        return list(self.levers)

    @property
    def is_stock(self) -> bool:
        return self.mode == "off"


def check_mode(mode: Optional[str]) -> str:
    """Validate a mode name and return it, raising ValueError if missing or unknown."""
    if mode is None or not str(mode).strip():
        raise ValueError(unknown_message(mode))
    try:
        return TABLE.check(mode)
    except ModeError as e:
        raise ValueError(str(e)) from None


def resolve(mode: Optional[str], environ=None) -> Resolution:
    """Resolve a mode to its optimizations and environment variables without applying them."""
    m = check_mode(mode)
    spec = KIT_MODES[m]
    environ = os.environ if environ is None else environ
    present = [k for k in SWITCHES if k in environ]
    notes = []
    if present:
        notes.append(
            f"the environment sets {present}: these variables are ignored because the mode determines these settings"
        )
    return Resolution(
        m,
        spec.levers,
        dict(spec.env),
        package_levers=tuple(spec.package_levers),
        tier=spec.tier,
        dropped=present,
        notes=notes,
    )


_GET_RX = re.compile(r"""os\.environ\.get\(\s*"(?P<name>PXD_HOIST[A-Z_]*)"\s*,\s*"(?P<default>[^"]*)"\s*\)""")


def kit_switch_defaults(kit_home: str) -> Dict[str, str]:
    """Read PXD_HOIST* defaults from the os.environ.get calls in the kit's optimization file."""
    path = os.path.join(kit_home, LEVER_FILE)
    with open(path, "r", encoding="utf-8") as fh:
        src = fh.read()
    out: Dict[str, str] = {}
    for m in _GET_RX.finditer(src):
        out.setdefault(m.group("name"), m.group("default"))
    return out


def lever_table() -> List[dict]:
    rows = [
        {
            "lever": n,
            "what": lv.what,
            "class": lv.cls,
            "tier": lv.tier,
            "switch": lv.switch,
            "code": lv.code,
            "prepare": lv.prepare,
        }
        for n, lv in LEVERS.items()
    ]
    rows += [
        {
            "lever": n,
            "what": lv.what,
            "class": lv.cls,
            "tier": lv.tier,
            "switch": lv.switch,
            "code": lv.code,
            "prepare": lv.prepare,
            "modes": [m for m, s in KIT_MODES.items() if n in s.package_levers],
        }
        for n, lv in PACKAGE_LEVERS.items()
    ]
    return rows


def mode_table() -> List[dict]:
    """Return one row per mode."""
    return [
        {
            "mode": m,
            "tier": s.tier,
            "levers": list(s.all_levers),
            "env": dict(s.env),
            "default": m == DEFAULT_MODE,
            "promise": s.promise,
        }
        for m, s in KIT_MODES.items()
    ]


def kit_home(tree_home: str) -> str:
    return os.path.join(tree_home, KIT_RELPATH)


def jit_cache_key(
    version: Optional[str] = None, cuda: Optional[str] = None, cc: Optional[str] = None, *, strict: bool = True
) -> str:
    """Return the JIT cache key, such as `torch2.3.1-cu121-sm90`.

    With `strict=False`, undeterminable parts become `unknown`. Use such keys for display only,
    never as a cache directory.
    """
    from opt_core.jit_cache import key

    return key(version, cuda, cc, strict=strict)


__all__ = [
    "ENV", "MODES", "DEFAULT_MODE", "FAST_MODE", "TABLE", "EXACT_SWITCHES", "HOIST_LEVERS", "SIZE_LEVERS",
    "FAST_LEVERS", "BIG_LEVERS", "ROWS_VALUE", "KIT_MODES", "ModeSpec", "Resolution", "resolve", "check_mode",
    "unknown_message", "kit_switch_defaults", "lever_table", "mode_table", "kit_home", "jit_cache_key", "SWITCHES",
]

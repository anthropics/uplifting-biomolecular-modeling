"""Defines the optimizations and driver flags that each mode enables.

`exact` aims for PDB files byte-identical to upstream's eager, deterministic run at the same batch size.
"""

from dataclasses import dataclass, replace as _replace
from typing import Dict, List, Optional, Tuple

from . import registry
from .registry import G3BATCH, PACKAGE

MODE_NAMES: Tuple[str, ...] = ("off", "exact", "fast")
DEFAULT_MODE = "fast"

BATCH_FLAG = "--batch-size"
B_DEFAULT = "1"  # Upstream's default batch size.
BATCH_KEY = ("generation", "dataset", "batch_size")
BATCHED_CHAIN: Tuple[Tuple[str, str], ...] = ((PACKAGE, G3BATCH),)
EXACT_LEVERS: Tuple[str, ...] = ("L1", "L2", "L4", "L8", "L9", "L11", "L17", "L18", "L19")
EXACT_FLAGS: Tuple[str, ...] = tuple(registry.flags(("L11", "L4", "L8", "L9", "L17", "L18", "L19")))
FAST_LEVERS: Tuple[str, ...] = EXACT_LEVERS + ("L12", "L13", "L7", "L16")
FAST_FLAGS: Tuple[str, ...] = EXACT_FLAGS + tuple(registry.flags(("L12", "L13", "L7", "L16")))
TF32_FLAGS: Tuple[str, ...] = tuple(registry.flags(("L13",)))
TRIMUL_LEVER = "L7"
TRIMUL_FLAG, TRIMUL_ON = registry.LEVERS[TRIMUL_LEVER].switch[1], registry.LEVERS[TRIMUL_LEVER].switch[2]


@dataclass(frozen=True)
class Mode:
    name: str
    tier: Optional[int]  # 1 = exact, 2 = within tolerance, None = upstream.
    levers: Tuple[str, ...]
    attach: str
    driver: Tuple[Tuple[str, str], ...]
    flags: Tuple[str, ...] = ()
    note: str = ""


MODES: Dict[str, Mode] = {
    "off": Mode("off", None, (), "stock-cli", (), note="Runs the original 'genie3 generate' command."),
    "exact": Mode(
        "exact",
        1,
        EXACT_LEVERS,
        "driver",
        BATCHED_CHAIN,
        EXACT_FLAGS,
        note=(
            "Faster, with the same PDB files as the original Genie 3 at the same seed and batch size "
            "(without generation.compile)."
        ),
    ),
    "fast": Mode(
        "fast",
        2,
        FAST_LEVERS,
        "driver",
        BATCHED_CHAIN,
        FAST_FLAGS,
        note=(
            "Fastest, and the default. Uses lower precision and custom kernels, so the same seed can give different "
            "designs than the original Genie 3."
        ),
    ),
}


class ModeError(ValueError):
    """Raised for an unknown mode or an invalid batch size."""


@dataclass(frozen=True)
class Resolution:
    mode: str
    tier: Optional[int]
    levers: Tuple[str, ...]
    attach: str
    driver: Tuple[Tuple[str, str], ...]
    flags: Tuple[str, ...]
    note: str

    @property
    def line(self) -> str:
        if not self.driver:
            return "stock CLI"
        chain = " ".join(f"<{kit}>/{rel}" for kit, rel in self.driver)
        return " ".join((chain, "--config <experiment.yaml>") + self.flags)


def resolve(mode: Optional[str]) -> Resolution:
    """Return the configuration for `mode`, defaulting to `DEFAULT_MODE`."""
    if mode is None or not str(mode).strip():
        mode = DEFAULT_MODE
    m = str(mode).strip().lower()
    if m not in MODE_NAMES:
        raise ModeError(f"unknown mode {mode!r} (expected {'|'.join(MODE_NAMES)})")
    md = MODES[m]
    return Resolution(md.name, md.tier, md.levers, md.attach, md.driver, md.flags, md.note)


def batch_size(res: Resolution) -> Optional[int]:
    if BATCH_FLAG in res.flags:
        return int(res.flags[res.flags.index(BATCH_FLAG) + 1])
    return None


def request_batch(request: dict) -> Optional[int]:
    cur = request
    for k in BATCH_KEY:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return None if cur is None else int(cur)


def with_batch(res: Resolution, batch: Optional[int]) -> Resolution:
    """Return `res` with its batch size set to `batch`, except in mode `off`."""
    if batch is None or res.attach != "driver":
        return res
    if int(batch) < 1:
        raise ModeError(f"generation.dataset.batch_size must be at least 1. Got {batch}")
    flags = list(res.flags)
    flags[flags.index(BATCH_FLAG) + 1] = str(int(batch))
    return _replace(res, flags=tuple(flags))


def trimul_of(res: Resolution) -> str:
    """Return the TriangleMultiplication implementation that a configuration uses."""
    return (
        TRIMUL_ON if TRIMUL_FLAG in res.flags and res.flags[res.flags.index(TRIMUL_FLAG) + 1] == TRIMUL_ON else "stock"
    )


def effective(mode: Optional[str], batch: Optional[int] = None) -> Resolution:
    return with_batch(resolve(mode), batch)


def precision_of(res: Resolution) -> str:
    """Return the matmul precision, `tf32` or `fp32`."""
    return "tf32" if TF32_FLAGS and all(f in res.flags for f in TF32_FLAGS) else "fp32"


def table() -> List[dict]:
    rows = []
    for m in MODE_NAMES:
        md = MODES[m]
        rows.append(
            {
                "mode": m,
                "tier": md.tier,
                "levers": list(md.levers),
                "flags": list(md.flags),
                "attach": md.attach,
                "driver": [f"{k}/{r}" for k, r in md.driver],
                "note": md.note,
            }
        )
    return rows

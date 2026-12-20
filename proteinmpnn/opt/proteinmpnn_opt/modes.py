"""Resolve ProteinMPNN modes to command lines."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from opt_core import modes as core_modes

MODES: Tuple[str, ...] = ("exact", "off")
VARIANTS: Tuple[str, ...] = ("soluble", "vanilla")
DEFAULT_VARIANT = "vanilla"  # Upstream's default weight set.
DEFAULT_MODE: Optional[str] = None  # The mode must be given explicitly.
KIT_MODE = "exact"

WORKER_DIR = "mpnn_exact_worker"
PARSER_DIR = "mpnn_pdb_parser"
WORKER = os.path.join("addon", "mpnn_worker2.py")

EXACT_FLAGS = ("--mode", "stream", "--bb_batch", "16", "--sort_by_length", "--x_all")
# Flags enabled by the worker's --x_all.
X_ALL = (
    "--chunk_gemm",
    "--cache_enc_ctx",
    "--graph_rng",
    "--single_graph",
    "--fused_draw",
    "--analytic_offsets",
    "--stock_shape_enc",
)
NEED_A_GPU = ("graph_rng", "single_graph", "fused_draw")  # The worker turns these off on a CPU.

LOWMEM = "lowmem"

OPT_OUTS: Dict[str, str] = {"hybrid_gemm": "--hybrid_gemm"}
PROBE_GATED_FLAGS: Tuple[str, ...] = ("--hybrid_gemm",)  # Applied by the worker only if its on-device probe passes.
KIT_MODES: Dict[str, dict] = {
    "off": {"route": "stock"},
    "exact": {
        "route": "worker",
        "executable": "kit/mpnn_worker2.py",
        "flags": EXACT_FLAGS,
        "transform": LOWMEM,
        "probe_gated": PROBE_GATED_FLAGS,
    },
}


class ModeError(ValueError):
    """Raised for an invalid mode, variant or option."""


class UnsupportedMode(ModeError):
    """Raised for a standard mode, such as `fast`, that this kit does not provide."""


def unsupported_message(mode: str) -> str:
    return f"{mode} mode is not available for ProteinMPNN. Use --mode {KIT_MODE}"


def no_mode_message() -> str:
    return "--mode is required. Use --mode exact (faster, same results) or --mode off (the original ProteinMPNN)"


@dataclass
class Resolution:
    mode: str
    variant: str
    route: str
    executable: Optional[str] = None
    flags: List[str] = field(default_factory=list)
    levers: List[str] = field(default_factory=list)
    bb_batch: Optional[int] = None
    hybrid_gemm: bool = False
    probe_gated: List[str] = field(default_factory=list)
    transform: Optional[str] = None
    opted_out: List[str] = field(default_factory=list)


MODE_TABLE = core_modes.ModeTable(
    modes=MODES, default=KIT_MODE, unknown_message=lambda m: f"unknown mode {str(m)!r}: choose one of {'|'.join(MODES)}"
)


def check_mode(mode: Optional[str]) -> str:
    if mode is None or not str(mode).strip():
        raise ModeError(no_mode_message())
    try:
        return MODE_TABLE.check(mode)
    except core_modes.ModeError as e:
        name = str(mode).strip().lower()
        if name in core_modes.STANDARD_MODES:
            raise UnsupportedMode(unsupported_message(name)) from None
        raise ModeError(str(e)) from None


def check_variant(variant: Optional[str]) -> str:
    variant = DEFAULT_VARIANT if variant in (None, "") else str(variant)
    if variant not in VARIANTS:
        raise ModeError(f"unknown variant {variant!r}: choose one of {'|'.join(VARIANTS)}")
    return variant


def expanded_flags(flags: List[str]) -> List[str]:
    out: List[str] = []
    for f in flags:
        out += X_ALL if f == "--x_all" else [f]
    return out


def levers_of(flags: List[str]) -> List[str]:
    names: List[str] = []
    i = 0
    while i < len(flags):
        f = flags[i]
        val = flags[i + 1] if i + 1 < len(flags) and not flags[i + 1].startswith("--") else None
        if f == "--x_all":
            names += [x.lstrip("-") for x in X_ALL]
        elif f == "--bb_batch":
            pass
        elif f == "--mode":
            names.append(str(val))
        elif val is not None:
            names.append(f"{f.lstrip('-')}{val}")
        else:
            names.append(f.lstrip("-"))
        i += 2 if val is not None else 1
    return names


def resolve(
    mode: Optional[str], variant: Optional[str], opt_out: Optional[List[str]] = None, bb_batch: Optional[int] = None
) -> Resolution:
    """Resolve a mode and variant into the command to run.

    `bb_batch` overrides the worker's number of backbones per batch. It affects speed and memory,
    not outputs.
    """
    mode, variant = check_mode(mode), check_variant(variant)
    ent = KIT_MODES[mode]
    out = [str(n) for n in (opt_out or [])]
    bad = [n for n in out if n not in OPT_OUTS]
    if bad:
        raise ModeError(f"can't turn off {', '.join(bad)}. Only {', '.join(OPT_OUTS)} can be turned off")
    if bb_batch is not None and (isinstance(bb_batch, bool) or not isinstance(bb_batch, int) or bb_batch < 1):
        raise ModeError(f"--bb_batch must be a whole number, 1 or more (got {bb_batch!r})")
    if ent["route"] == "stock":
        if bb_batch is not None:
            raise ModeError(
                f"--bb_batch {bb_batch} can't be used with --mode {mode}, which runs one backbone at a time. "
                f"Remove it or use --mode {KIT_MODE}"
            )
        return Resolution(mode, variant, "stock")
    flags = list(ent["flags"])
    if bb_batch is not None:
        flags[flags.index("--bb_batch") + 1] = str(int(bb_batch))
    gated_all = [f for f in ent.get("probe_gated", ()) if f not in flags]
    gated = [f for f in gated_all if f.lstrip("-") not in out]
    flags = flags + gated
    res = Resolution(
        mode,
        variant,
        ent["route"],
        executable=ent["executable"],
        flags=flags,
        levers=levers_of(flags),
        transform=ent.get("transform"),
        probe_gated=list(gated),
        opted_out=[f.lstrip("-") for f in gated_all if f.lstrip("-") in out],
    )
    if res.transform:
        res.levers.append(res.transform)
    for i, f in enumerate(flags):
        if f == "--bb_batch":
            res.bb_batch = int(flags[i + 1])
        elif f == "--hybrid_gemm":
            res.hybrid_gemm = True
    return res


def describe_line(res: Resolution) -> str:
    if res.route == "stock":
        return "stock: protein_mpnn_run.py"
    line = f"{res.executable} <stock args> {' '.join(res.flags)}"
    if res.transform == LOWMEM:
        line += " (run as kit/mpnn_worker2_lowmem.py: + the low-memory featuriser and decoding-order mask, lowmem.py)"
    return line

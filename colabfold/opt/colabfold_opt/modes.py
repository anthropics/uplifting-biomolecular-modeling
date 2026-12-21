"""Define the optimizations and environment variables that each mode enables."""

from __future__ import annotations

import os
from typing import Dict, Tuple

ENV = "COLABFOLD_OPT"
MODES: Tuple[str, ...] = ("off", "exact", "fast", "big")
BIG = "big"
DEFAULT_MODE = "fast"
KIT_MODE_NAMES: Tuple[str, ...] = ("exact", "fast", "big")
TIER_WORDS: Dict[str, str] = {"exact": "exact", "fast": "fast", "big": "big"}
KIT_SWITCH = "AF_PALLAS_ATTN"
KIT_SWITCH_ON = "1"
KIT_MODULE = "af2_pallas_attn"
KIT_PACKAGE = "af2_pallas_flash"
LEVER = "AF_PALLAS_ATTN"
MSA_LEVER = "PALLAS_MSA"
MSA_LEVER_MODULE = "colabfold_opt.msa_attn"
TRIMUL_LEVER = "TRIMUL_PALLAS"
TRIMUL_LEVER_MODULE = "colabfold_opt.trimul_pallas"
COL_LEVER = "MSA_COL_CUDNN"
COL_LEVER_MODULE = "colabfold_opt.msa_col_cudnn"
TRIATTN_LEVER = "TRIATTN_XLA"
TRIATTN_LEVER_MODULE = "colabfold_opt.triattn_xla"
TEMPL_LEVER = "TEMPL_DEDUP"
TEMPL_LEVER_MODULE = "colabfold_opt.templ_dedup"
TRANSITION_LEVER = "TRANSITION"
TRANSITION_LEVER_MODULE = "colabfold_opt.transition"
PAIR_MUL_LEVERS: Tuple[str, ...] = (TRIMUL_LEVER,)
# Optimizations that are disabled on more than one GPU.
ONE_DEVICE_PAIR_LEVERS: Tuple[str, ...] = (TRIMUL_LEVER, TEMPL_LEVER, TRANSITION_LEVER)
ONE_DEVICE_LEVERS: Tuple[Tuple[str, str], ...] = (
    (TRIMUL_LEVER, TRIMUL_LEVER_MODULE),
    (TEMPL_LEVER, TEMPL_LEVER_MODULE),
    (TRANSITION_LEVER, TRANSITION_LEVER_MODULE),
)
# Maps each optimization to those it replaces for some calls.
SUPERSEDES: Dict[str, Tuple[str, ...]] = {TRIATTN_LEVER: (LEVER,), COL_LEVER: (MSA_LEVER,)}
SUBBATCH_LEVER = "SUBBATCH"
SUBBATCH_LEVER_MODULE = "colabfold_opt.subbatch"
HOST_LEVER = "DEVICE_RESIDENT"
HOST_LEVER_MODULE = "colabfold_opt.device_resident"
TP_LEVER = "ROWPAIR"
TP_LEVER_MODULE = "colabfold_opt.big"
ENV_N_GPU = ENV + "_N_GPU"
N_GPU_SUPPORTED: Tuple[int, ...] = (1, 2, 4, 8)
TP_MODES: Tuple[str, ...] = ("big",)
MEM_FRACTION_ENV = "XLA_PYTHON_CLIENT_MEM_FRACTION"
MEM_FRACTION_ENV_ALT = "XLA_CLIENT_MEM_FRACTION"
# At 8 GPUs, NCCL allocates outside JAX's memory pool and needs headroom.
N_GPU_MEM_FRACTION: Dict[int, str] = {8: "0.90"}
NO_DET_REASON = (
    "Results can vary between runs with the same seed, including how a complex's chains are arranged. This also "
    "happens in the original ColabFold.\n"
    "For reproducible results, and for mode exact to match the original bit for bit, set:\n"
    "  XLA_FLAGS=\"--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true\""
)

# Maps mode to (optimizations in order, environment variables, numerics level). Level 1 aims to
# match upstream exactly, and level 2 changes rounding.
TABLE: Dict[str, Tuple[Tuple[str, ...], Dict[str, str], object]] = {
    "off": ((), {}, "stock"),
    # Changes only device placement, so outputs should match upstream exactly under XLA's deterministic flags.
    "exact": ((HOST_LEVER,), {}, 1),
    "fast": (
        (
            HOST_LEVER, SUBBATCH_LEVER, TRIMUL_LEVER, LEVER, MSA_LEVER, TRIATTN_LEVER, COL_LEVER,
            TEMPL_LEVER, TRANSITION_LEVER,
        ),
        {KIT_SWITCH: KIT_SWITCH_ON},
        2,
    ),
    "big": (
        (
            HOST_LEVER, SUBBATCH_LEVER, TRIMUL_LEVER, LEVER, MSA_LEVER, TRIATTN_LEVER, COL_LEVER, TEMPL_LEVER,
            TRANSITION_LEVER, TP_LEVER,
        ),
        {KIT_SWITCH: KIT_SWITCH_ON},
        2,
    ),
}


class UnsupportedMode(ValueError):
    """Raised for a name that is not a known mode."""


def resolve(mode: str) -> Dict[str, object]:
    """Return a mode's optimizations, environment variables and `tier`."""
    if mode not in MODES:
        raise UnsupportedMode(f"unknown mode {mode!r} (choose from {', '.join(MODES)})")
    levers, kit_env, tier = TABLE[mode]
    return {"mode": mode, "levers": tuple(levers), "kit_env": dict(kit_env), "tier": tier}


def tier_word(mode: str) -> str:
    return TIER_WORDS[mode]


def from_env(environ=None) -> str:
    """Return the mode named by COLABFOLD_OPT, or `off` if unset."""
    import os

    environ = os.environ if environ is None else environ
    return (environ.get(ENV) or "off").strip().lower() or "off"


def n_gpu_from_env(environ=None) -> int:
    """Return the GPU count from COLABFOLD_OPT_N_GPU, defaulting to 1."""
    environ = os.environ if environ is None else environ
    raw = (environ.get(ENV_N_GPU) or "").strip()
    if not raw:
        return 1
    p = int(raw)
    if p < 1 or str(p) != raw:
        raise ValueError(f"{ENV_N_GPU}={raw!r} is not a positive integer")
    return p

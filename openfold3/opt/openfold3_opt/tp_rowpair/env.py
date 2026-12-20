"""Map tensor-parallel `OF3TP_*` variables onto the `ROWPAIR_*` names that opt_core reads."""

from __future__ import annotations

import os
from typing import Dict, List, Mapping, Optional


class UnknownSwitch(ValueError):
    pass


ENV_MAP: Dict[str, str] = {
    "OF3TP_TRIATT_JIT_QBLOCK": "ROWPAIR_TRIATT_JIT_QBLOCK",
    "OF3TP_TRIATT_JIT_GROUP": "ROWPAIR_TRIATT_JIT_GROUP",
    "OF3TP_TRIATT_JIT_PREFETCH": "ROWPAIR_TRIATT_JIT_PREFETCH",
    "OF3TP_WORLD": "ROWPAIR_WORLD",
    "OF3TP_RANK": "ROWPAIR_RANK",
    "OF3TP_ADDR": "ROWPAIR_ADDR",
    "OF3TP_PORT": "ROWPAIR_PORT",
    "OF3TP_CHUNK": "ROWPAIR_CHUNK_ALIGN",
    "OF3TP_ROWBLK_MB": "ROWPAIR_ROWBLK_MB",
    "OF3TP_RECYCLE_ROWS": "ROWPAIR_RECYCLE_ROWS",
    "OF3TP_LN_GUARD_ELEMS": "ROWPAIR_LN_GUARD_ELEMS",
    "OF3TP_TRANSPOSE_BUDGET_GB": "ROWPAIR_TRANSPOSE_BUDGET_GB",
    "OF3TP_TRANSPOSE_PEERS": "ROWPAIR_TRANSPOSE_PEERS",
    "OF3TP_OPM_ROWS": "ROWPAIR_OPM_ROWS",
    "OF3TP_MSA_PAIRAVG_QBLOCK": "ROWPAIR_PWA_QBLOCK",
    "OF3TP_MSA_PAIRAVG_MAX_GB": "ROWPAIR_PWA_MAX_GB",
    "OF3TP_MSA_TRANS_SHARD": "ROWPAIR_MSA_TRANS_SHARD",
    "OF3TP_BCAST_CHUNK_GB": "ROWPAIR_BCAST_CHUNK_GB",
    "OF3TP_TRIMUL_SUB": "ROWPAIR_TRIMUL_SUB",
    "OF3TP_TRIMUL_GRID": "ROWPAIR_TRIMUL_GRID",
    "OF3TP_TRIMUL_ROWS": "ROWPAIR_TRIMUL_ROWS",
    "OF3TP_TRIATT_QBLOCK": "ROWPAIR_TRIATT_QBLOCK",
    "OF3TP_TRIATT_ROWBLOCK": "ROWPAIR_TRIATT_ROWBLOCK",
    "OF3TP_TRIATT_END_FREE": "ROWPAIR_TRIATT_END_FREE",
    "OF3TP_APB_QBLOCK": "ROWPAIR_APB_QBLOCK",
    "OF3TP_APB_ROWBLOCK": "ROWPAIR_APB_ROWBLOCK",
    "OF3TP_TEMPL_NODEDUPE": "ROWPAIR_TEMPL_NODEDUPE",
    "OF3TP_CONF_ROWS": "ROWPAIR_CONF_ROWS",
    "OF3TP_FRAME_ROWS": "ROWPAIR_FRAME_ROWS",
    "OF3TP_FRAME_BUDGET_MB": "ROWPAIR_FRAME_BUDGET_MB",
    "OF3TP_CLASH_ROWS": "ROWPAIR_CLASH_ROWS",
    "OF3TP_CLASH_MAX_GB": "ROWPAIR_CLASH_MAX_GB",
    "OF3TP_PARK_STRICT": "ROWPAIR_PARK_STRICT",
    "OF3TP_PARK_PIN_MAX_GB": "ROWPAIR_PARK_PIN_MAX_GB",
    # Set to 0 to skip freeing idle pinned host memory before the confidence heads.
    "OF3TP_POOL_SHRINK": "ROWPAIR_POOL_SHRINK",
    "OF3TP_S_WORK_GB": "ROWPAIR_DIFF_WORK_GB",
    "OF3TP_COND_ROW_BLOCK": "ROWPAIR_DIFF_COND_ROWS",
    "OF3TP_DIT_Q_CHUNK": "ROWPAIR_DIFF_Q_ROWS",
    "OF3TP_DIT_BIAS_CACHE": "ROWPAIR_DIFF_BIAS_CACHE",
    "OF3TP_DIT_BIAS_CACHE_GB": "ROWPAIR_DIFF_BIAS_CACHE_GB",
    "OF3TP_ATOM_BAND_W": "ROWPAIR_DIFF_BAND_W",
    "OF3TP_ATOM_EXTRA_ROWS_MAX": "ROWPAIR_DIFF_BAND_EXTRA_MAX",
    "OF3TP_DIFF_NOISE_SYNC": "ROWPAIR_DIFF_NOISE_SYNC",  # Set by the CLI from the determinism level, not by users.
}

KERNEL_WORDS: Dict[str, str] = {"triatt": "flash_triattn", "trimul": "fpf_v4"}

TRIATT_DOOR_WORD = "tier:big"
TRIATT_DOOR_CCS = ((9, 0), (8, 0))
"""Compute capabilities (H100, A100) where triangle attention uses opt_core's `tier:big` kernel."""


def triatt_word(cc=None) -> str:
    """Return the triangle attention kernel name for compute capability `cc`."""
    try:
        key = (int(cc[0]), int(cc[1])) if cc is not None else None
    except (TypeError, ValueError, IndexError):
        key = None
    return TRIATT_DOOR_WORD if key in TRIATT_DOOR_CCS else KERNEL_WORDS["triatt"]


LINE_CONSTANTS: Dict[str, str] = {
    "ROWPAIR_TEMPL_ORDER": "zparked",
    "ROWPAIR_TRIATT_STAGE": "once",
    "ROWPAIR_DIFF_BIAS": "ln_proj",
    "ROWPAIR_VERBOSE": "1",  # Enables per-rank status lines.
    "ROWPAIR_PARK_ZINIT": "recompute",
    "ROWPAIR_HOST_SLAB": "lease",
    "ROWPAIR_TRANSPOSE_INPLACE": "1",
    "ROWPAIR_MSA_HOST": "rank0",
    "ROWPAIR_FREE_ZTRUNK": "1",
    "ROWPAIR_CONF_PARK_ZTRUNK": "1",
    "ROWPAIR_TEMPL_PARK_Z": "1",
    "ROWPAIR_TEMPL_FEAT_DEVICE": "cuda",  # Compute template pair features on the GPU.
}
"""Fixed `ROWPAIR_*` settings that override existing environment values."""

KIT_SWITCHES: Dict[str, str] = {
    "OF3TP_TRIATT_BIAS": (
        "Tri-attention bias schedule: auto (default, jit above N = 23,170 tokens and gather at "
        "or below), gather, or jit."
    ),
    "OF3TP_WRITER_NPZ": (
        "Format of the full-confidence npz file written by rank 0: stored (default, uncompressed np.savez) or "
        "deflated (np.savez_compressed, as in the original code)."
    ),
    "OF3TP_DIT_ROWS": (
        "Attention kernel for the DiT query rows in the sharded sampler: big (default), apb_attn, "
        "sba[:tf32|ieee|tf32x3], sdpa, naive, or off (the original attention code)."
    ),
    "OF3TP_STRUCTURE_FIRST": (
        "1 (default) writes each sample's structure file as soon as sampling finishes, with pLDDT 0.00 until the "
        "confidence heads overwrite it, and 0 writes structures only after the confidence heads. With 1, a structure "
        "whose confidence output was not written is not counted as a success, and the run exits with a non-zero code."
    ),
    "OF3TP_DATA_FORM": (
        "How input data reaches the ranks when P > 1: rank0_bcast (default, rank 0 featurizes and broadcasts the "
        "batch) or per_rank (every rank featurizes)."
    ),
}


def known(name: str) -> bool:
    return name in ENV_MAP or name in KIT_SWITCHES


def check_known(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    """Return names of `OF3TP_*` variables with non-empty values, raising on unknown ones."""
    environ = os.environ if environ is None else environ
    names = sorted(k for k in environ if k.startswith("OF3TP_") and (environ.get(k) or "").strip())
    unknown = [k for k in names if not known(k)]
    if unknown:
        raise UnknownSwitch(
            f"unknown tp variable(s) {', '.join(unknown)}. The supported names are listed in ENV_MAP and "
            "KIT_SWITCHES in tp_rowpair/env.py."
        )
    return names


def core_env(environ: Optional[Mapping[str, str]] = None) -> Dict[str, str]:
    """Translate `OF3TP_*` variables to `ROWPAIR_*` names, skipping targets already set."""
    environ = os.environ if environ is None else environ
    out: Dict[str, str] = {}
    for src, dst in ENV_MAP.items():
        v = (environ.get(src) or "").strip()
        if v and not (environ.get(dst) or "").strip():
            out[dst] = v
    return out


def export_core_env(environ=None) -> Dict[str, str]:
    """Write `core_env()` and `LINE_CONSTANTS` into the environment and return them."""
    target = os.environ if environ is None else environ
    check_known(target)
    written = {**core_env(target), **LINE_CONSTANTS}
    for k, v in written.items():
        target[k] = v
    return written


def mapping_lines() -> List[str]:
    return (
        [f"{k} -> {v}" for k, v in ENV_MAP.items()]
        + [f"{k} (kit option)" for k in KIT_SWITCHES]
        + [f"{k}={v} (fixed value)" for k, v in LINE_CONSTANTS.items()]
    )


def structure_first_enabled(environ=None) -> bool:
    """Return whether structures are written before the confidence heads run."""
    return (environ if environ is not None else os.environ).get("OF3TP_STRUCTURE_FIRST", "1").strip() != "0"

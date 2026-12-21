"""Row-sharded pair representation for multi-GPU runs in mode `big`.

The pair tensor z [*, N, N, C] is split by rows across the GPUs of one node. Results can differ
slightly from a single GPU, so `--n_gpu > 1` is rejected outside `big`.
"""

from __future__ import annotations

from typing import Optional

from ..ngpu import (
    MEMORY_MODE,
    REFUSE_MODE,
    REFUSE_VISIBLE,
    NGpuRefused,
    active_fields,
    active_pairs,
    check_n_gpu,
    refuse_unless_big,
    sharding_value,
    visible_refusal,
    TP_LEVER,
    CERTIFIED_SM,
    TP_ARCH_NOTE,
)
from ..ngpu import refuse_unless_visible as _refuse_unless_visible_count

__all__ = [
    "RowpairRefused", "NGpuRefused", "SHARDING", "LEVER", "SUB_LEVERS", "sub_strategy", "CERTIFIED_SM", "MEMORY_MODE",
    "REFUSE_MODE", "REFUSE_VISIBLE", "refuse_unless_big", "refuse_unless_visible", "visible_gpus", "check_n_gpu",
    "active_fields", "active_pairs", "sharding_value", "visible_refusal",
]

SHARDING = "rowpair"
LEVER = TP_LEVER
SUB_LEVERS = {
    "trimul_ring": "F7.tp_trimul_ring_contract",
    "triatt_bias_gather": "F7.tp_triatt_bias_gather",
    "a2a_transpose": "F7.tp_a2a_transpose_window",
    "conf_blockreduce": "F7.tp_conf_blockreduce",
    "rank0_featurize_bcast": "F7.tp_rank0_featurize_bcast",
    "shard_park_host": "F7.tp_shard_park_host",
    "trunk_rows": "F7.tp_trunk_rows",
    "msa_rows": "F7.tp_msa_rows",
    "msa_host": "F7.tp_msa_host",
    "template_rows": "F7.tp_template_rows",
    "heads_rows": "F7.tp_heads_rows",
    "frame_rows": "F7.tp_frame_rows",
    "diffusion_rows": "F7.tp_diffusion_rows",
}


def sub_strategy(key: str) -> str:
    return SUB_LEVERS[key]


def _declare_arch() -> None:
    """Register each row-sharding optimization with `opt_core.arch`."""
    from ... import arch

    for lever in SUB_LEVERS.values():
        arch.declare(lever, certified=CERTIFIED_SM, note=TP_ARCH_NOTE)


_declare_arch()


class RowpairRefused(NGpuRefused):
    """Raised when a row-sharding precondition fails."""

    def __init__(self, reason: str, lever: str = SHARDING):
        super().__init__(reason, lever)


def visible_gpus() -> int:
    """Return the number of visible CUDA devices, or 0 without CUDA."""
    from ._torch import torch

    try:
        if not torch.cuda.is_available():
            return 0
        return int(torch.cuda.device_count())
    except Exception:  # noqa: BLE001  # Any error counts as zero devices.
        return 0


def refuse_unless_visible(n_gpu, visible: Optional[int] = None) -> int:
    p = check_n_gpu(n_gpu)
    if p == 1:
        return p
    return _refuse_unless_visible_count(p, visible_gpus() if visible is None else int(visible))

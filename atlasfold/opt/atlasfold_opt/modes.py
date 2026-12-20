"""Optimizations that each mode enables, in the order they are applied."""

from typing import Dict, List, Tuple

MODE_NAMES: Tuple[str, ...] = ("off", "exact", "fast", "big")
OFF, EXACT, FAST, BIG = MODE_NAMES

_FAST_ROW = [
    "trimul_v4", "flash_triattn", "triattn_exact", "triatt_block_exact", "triatt_block", "triattn_core", "lm_sdpa",
    "sampler_hostsync", "diffusion_fp16", "sampler_hoist", "atom_sdpa", "atom_tf32", "atom_kdedup", "atom_rows",
    "atom_bf16", "denoiser_graph", "graph_reuse", "ln_bf16", "pae_stream", "pae_stream_m", "conf_transition_chunk",
    "transition_exact", "pair_transition_chunk", "pair_transition", "pair_block_residual", "distogram_offload",
    "relpos_lazy", "output_overlap", "alloc_expandable", "lever_report", "exactln", "dit_apb",
]
# Omit CUDA graphs, whose private pool reserves extra memory.
_BIG_ROW = [l for l in _FAST_ROW if l not in ("denoiser_graph", "graph_reuse")]
MODES: Dict[str, List[str]] = {
    EXACT: [
        "trimul_exact", "triattn_exact", "triatt_block_exact", "ln_bf16", "pae_stream", "pae_stream_m",
        "conf_transition_chunk", "transition_exact", "pair_transition_chunk", "distogram_offload",
        "relpos_lazy", "sampler_hostsync", "sampler_hoist", "atom_kdedup", "output_overlap", "alloc_expandable",
        "lever_report", "exactln", "dit_apb",
    ],
    FAST: list(_FAST_ROW),
    BIG: list(_BIG_ROW),
    OFF: [],
}
DEFAULT_MODE = OFF
PLANNED: Dict[str, List[str]] = {
    EXACT: [],
    FAST: [],
    BIG: [],
}


def levers_of(mode: str) -> List[str]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODE_NAMES}, not {mode!r}")
    return list(MODES[mode])

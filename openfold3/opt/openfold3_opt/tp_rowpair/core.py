"""Access opt_core.mem.rowpair submodules and attributes by name.

A missing submodule or attribute raises an error that names it and the installed opt_core version.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Dict, Iterable, Tuple

MIN_CORE = (0, 5, 220, 4)  # Minimum supported opt_core version.
PACKAGE = "opt_core.mem.rowpair"

SEAMS: Dict[str, Tuple[str, ...]] = {
    "dist": (
        "comm", "Layout", "ctx", "default_ctx", "chunk_align", "row_parts", "world", "env_int", "env_float",
        "agreed_free_bytes", "checksum", "allreduce_checksum", "require_sharded", "destroy",
        "rank_thread_env", "apply_rank_threads",
    ),
    "launch": (
        "run_rank_processes",
        "run_sharded",
        "rank_env",
        "free_port",
        "is_output_rank",
        "last_run",
        "RankFailed",
    ),
    "rankdata": (
        "digest_features",
        "ranks_agree",
        "differ_refusal",
        "broadcast_features",
        "status_word",
        "check_data_form",
        "data_form_word",
    ),
    "shard": (
        "shard_rows", "unshard_rows", "gather_rows_to", "choose_block_rows", "iter_row_blocks", "produce_rows_",
        "ln_rows_guarded", "bcast_small", "owns_whole_storage", "release_storage_", "regrow_storage_",
    ),
    "ring": ("transpose_shard", "transpose_shard_streamed", "transpose_shard_inplace_", "transpose_band", "ring_pass"),
    "trunk": (
        "same_rows", "reloffset_rows", "relpos_onehot_rows", "outer_sum_rows", "feature_rows", "pair_mask_rows",
        "init_pair_shard", "recycle_shard_", "ShardPark", "guard_replicated", "guard_rng_replicated",
        "run_trunk_sharded", "TrunkOut",
    ),
    "template": (
        "slice_template_inputs_to_rows", "slot_census", "note_all_dummy", "TemplatePairRows", "distogram_rows",
        "same_or_group_rows", "template_slot_groups", "templ_block_rows", "ParkedStorage", "template_embed_rows",
    ),
    "msa": (
        "default_opm_rows", "opm_rows_budgeted", "pwa_bias_rows", "default_pwa_qblock", "pwa_rows",
        "msa_transition_rows", "msa_block_sharded", "msa_module_sharded", "draw_replicated",
    ),
    "msa_host": (
        "host_mode", "to_host", "HostTensor", "host_placeholder", "park_features", "bcast_chunked_", "rows_to_device",
        "sync_host_features_", "residency_rows", "residency_text", "is_parked",
    ),
    "transition": ("transition_rows", "opm_rows", "apb_local_queries"),
    "trimul": ("TriMulFns", "trimul_update_", "default_sub", "describe_ablock"),
    "trimul_fused": ("fused_trimul_fns", "emit_line", "describe", "KERNEL_WORDS", "DEFAULT_MIN_TOKENS"),
    "triatt": (
        "TriAttFns", "triatt_update_", "triangle_bias_rows", "attend_query_blocks", "blocks4", "lever_rows",
        "attention_core", "emit_core_line", "describe_core", "CORE_KERNELS",
    ),
    "pairstack": (
        "PairBlockFns",
        "bind",
        "transition_update_",
        "mask_transposed",
        "pair_block_",
        "pair_stack_",
        "env_flag",
    ),
    "heads": ("conf_rows", "logit_rows", "sym_logit_rows", "embed_rows", "pinned_shrink"),
    "structure_first": ("capture", "write_early", "mark_final", "scan", "words", "utc"),
    "confidence": (
        "ChainIndex", "Context", "ContextReducer", "RowBlockReducer", "expected_value_rows", "gpde_from_full",
        "max_row_chunk", "per_row_outputs_to_rank0", "gather_single_rows", "AF3_SUMMARIES",
        "context_reducer_for_layout", "ptm_contexts_from_labels", "conf_reducer_word",
    ),
    "frames": ("frame_rows", "nearest_atoms_rows", "count_pairs_within"),
    "diffusion": (
        "DiffusionSchedule", "pair_cond_rows", "pair_bias_rows", "PairBiasCache", "DiTBlockFns",
        "dit_block_sharded", "diffusion_transformer_sharded", "band_plan", "gather_band_rows", "pair_band_rows",
        "band_lookup", "sync_replicated", "DitBias", "DitKV", "cast16", "dit_rows_core", "dit_attention_rows",
        "dit_rows_census", "dit_bias_census",
    ),
    "bcast": ("broadcast_tensordict", "tensordict_checksum", "assert_replicated", "sync_tensordict_from_rank0"),
    "census": ("mark", "STAGES", "enabled"),
    "evidence": (
        "fields", "peak_fields", "gather_peaks", "rows_census", "record_schedule", "schedule", "schedule_fields",
        "lever_line", "emit_rank0", "rank_failed_line",
    ),
}
"""opt_core.mem.rowpair submodules and the attributes expected in each."""


def register(name: str, attrs: Iterable[str]) -> None:
    cur = SEAMS.get(name, ())
    SEAMS[name] = tuple(cur) + tuple(a for a in attrs if a not in cur)


_MODULES: Dict[str, ModuleType] = {}


def core_version() -> str:
    try:
        import opt_core

        return str(getattr(opt_core, "__version__", "unknown"))
    except Exception as e:  # noqa: BLE001
        return f"unimportable ({type(e).__name__}: {e})"


def _refused(reason: str):
    try:
        from opt_core.mem.rowpair import RowpairRefused

        return RowpairRefused(reason, lever="n_gpu")
    except Exception:  # noqa: BLE001
        return RuntimeError(reason)


class CoreSeamMissing(RuntimeError):
    pass


def seam(name: str) -> ModuleType:
    """Import an opt_core.mem.rowpair submodule, raising an error if it is missing."""
    mod = _MODULES.get(name)
    if mod is not None:
        return mod
    if name not in SEAMS:
        raise KeyError(f"tp_rowpair.core: unknown core module {name!r} (known: {', '.join(SEAMS)})")
    modname = f"{PACKAGE}.{name}"
    try:
        mod = importlib.import_module(modname)
    except ImportError as e:
        raise _refused(
            f"tp mode requires {modname} (opt_core >= {'.'.join(map(str, MIN_CORE))}), but the installed opt_core "
            f"{core_version()} does not provide it ({type(e).__name__}: {e})"
        ) from e
    _MODULES[name] = mod
    return mod


def fn(name: str, attr: str):
    """Return an attribute of an opt_core.mem.rowpair submodule, raising an error if absent."""
    mod = seam(name)
    try:
        return getattr(mod, attr)
    except AttributeError as e:
        raise _refused(f"{mod.__name__}.{attr} not found in opt_core {core_version()}. tp mode requires it.") from e


def inject(name: str, module) -> None:
    """Use `module` as submodule `name`, for tests."""
    _MODULES[name] = module


def reset() -> None:
    _MODULES.clear()


def census() -> Dict[str, Dict[str, bool]]:
    """Report which attributes listed in `SEAMS` are available."""
    out: Dict[str, Dict[str, bool]] = {}
    for name, attrs in SEAMS.items():
        try:
            mod = seam(name)
        except Exception:  # noqa: BLE001
            out[name] = {a: False for a in attrs}
            continue
        out[name] = {a: hasattr(mod, a) for a in attrs}
    return out


from opt_core.mem.rowpair import census as _census


def mark(stage: str) -> None:
    """Record memory statistics for `stage`, if enabled."""
    _census.mark(stage)


def comm():
    return fn("dist", "comm")()


def layout_of(N: int):
    return fn("dist", "default_ctx")(int(N))


FALLBACK_TAG = "FALLBACK"  # tp.parse_rank_log counts lines with this tag, so keep the format in sync.


_FALLBACKS: dict = {}


def log_fallback(name: str, word: str, why: str) -> None:
    """Count a fallback and write it to the rank log."""
    key = f"{name}={word}"
    _FALLBACKS[key] = _FALLBACKS.get(key, 0) + 1
    comm().log(f"{FALLBACK_TAG} {key}: {why}")


def fallbacks() -> dict:
    return dict(_FALLBACKS)

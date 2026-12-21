"""Report fields for the row-sharded pair stack."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from . import LEVER, SHARDING, SUB_LEVERS, active_fields, active_pairs, check_n_gpu
from . import sharding_value as _sharding_value

__all__ = [
    "LEVER_NAME", "IMPL", "sharding_value", "fields", "fields_text", "peak_fields", "gather_peaks", "lever_line",
    "emit_rank0", "rank_failed_line", "rows_census", "arch_fields", "arch_state", "STRATEGY_IDS", "record_schedule",
    "reset_schedule", "schedule", "schedule_fields",
]

LEVER_NAME = LEVER
STRATEGY_IDS = dict(SUB_LEVERS, tensor_parallel=LEVER)


def _impl() -> str:
    try:
        from ... import __version__ as v
    except Exception:  # noqa: BLE001
        v = "unknown"
    return f"opt_core.mem.rowpair@{v}"


IMPL = None


def sharding_value(n_gpu) -> str:
    return _sharding_value(n_gpu, SHARDING)


def fields(n_gpu, **more) -> List[Tuple[str, object]]:
    """Return status-line (key, value) pairs: GPU count, sharding scheme, then `more`."""
    return active_pairs(n_gpu, SHARDING) + list(more.items())


def fields_text(n_gpu, **more) -> str:
    if not more:
        return active_fields(n_gpu, SHARDING)
    from ...report import kv

    return kv(*fields(n_gpu, **more))


def peak_fields(peaks_gib: Dict[int, float]) -> List[Tuple[str, object]]:
    if not peaks_gib:
        return [("peak_alloc_gib_max", None), ("peak_alloc_gib_ranks", None)]
    mx = max(float(v) for v in peaks_gib.values())
    ranks = ",".join(f"r{int(r)}:{float(v):.2f}" for r, v in sorted(peaks_gib.items()))
    return [("peak_alloc_gib_max", round(mx, 2)), ("peak_alloc_gib_ranks", ranks)]


def gather_peaks(device=None) -> Dict[int, float]:
    """All-gather each rank's peak allocated GPU memory, in GiB."""
    from ._torch import torch
    from .dist import comm, is_dist, world

    if not torch.cuda.is_available():
        return {}
    gib = float(torch.cuda.max_memory_allocated(device)) / 2**30
    if not is_dist():
        return {0: gib}
    P, r = world()
    allv = comm().allgather_obj((r, gib))
    return {int(rr): float(g) for rr, g in allv}


def lever_line(
    tag: str,
    state: str,
    n_gpu,
    *,
    name: Optional[str] = None,
    layout=None,
    reason: Optional[str] = None,
    strategy: Optional[str] = LEVER,
    peaks_gib: Optional[Dict[int, float]] = None,
    with_schedule: bool = True,
    **evidence,
) -> str:
    from ...report import lever_line as core_lever_line

    pairs = fields(n_gpu)
    if layout is not None:
        f = layout.facts()
        pairs += [
            ("N", f["N"]),
            ("P", f["P"]),
            ("B", f["B"]),
            ("rank", f["rank"]),
            ("rows", f"{f['r0']}:{f['r1']}"),
            ("R", f["R"]),
            ("Rmax", f["Rmax"]),
        ]
    if peaks_gib is not None:
        pairs += peak_fields(peaks_gib)
    if with_schedule:
        pairs += schedule_fields()
    return core_lever_line(
        tag,
        name or LEVER_NAME,
        state,
        *pairs,
        reason=reason,
        impl=_impl(),
        origin="core",
        strategy=strategy,
        **evidence,
    )


def rows_census(layout) -> List[Tuple[str, object]]:
    """All-gather the row ranges and report whether they cover each row exactly once."""
    from .dist import comm, is_dist

    mine = (int(layout.rank), int(layout.r0), int(layout.r1))
    if is_dist():
        allv = comm().allgather_obj(mine)
    else:
        allv = [mine]
    allv = sorted(allv)
    tiled = (
        allv[0][1] == 0 and allv[-1][2] == layout.N and all(allv[i][2] == allv[i + 1][1] for i in range(len(allv) - 1))
    )
    return [("ranks", len(allv)), ("rows_tiled", bool(tiled)), ("row_bounds", ",".join(f"{a}:{b}" for _, a, b in allv))]


def arch_state(index: int = 0, lever: str = LEVER, strict: bool = False) -> dict:
    from ... import arch

    sm, _probe = arch.current_sm(int(index))
    return arch.lever_state(lever, sm, strict=strict)


def arch_fields(index: int = 0, lever: str = LEVER) -> List[Tuple[str, object]]:
    st = arch_state(index, lever)
    ev = dict(st["evidence"])
    return [
        ("sm", ev.get("sm", st["verdict"].sm or "none")),
        ("card_support", ev.get("card_support", ev.get("card_reason", st["verdict"].word))),
    ]


_SCHEDULE: Dict[str, object] = {}


def record_schedule(**facts) -> None:
    """Record schedule settings, such as tile sizes, keeping the latest value of each."""
    for k, v in facts.items():
        _SCHEDULE[str(k)] = v


def schedule() -> Dict[str, object]:
    return dict(_SCHEDULE)


def reset_schedule() -> Dict[str, object]:
    old = dict(_SCHEDULE)
    _SCHEDULE.clear()
    return old


def schedule_fields() -> List[Tuple[str, object]]:
    order = (
        "layout_B", "layout_align", "trimul_RA", "trimul_RB", "tiles_source", "a2a_chunks", "transpose_block_rows",
        "transpose_form", "produce_block_rows", "triatt_qrows", "conf_finish", "conf_rows",
    )
    return [(k, _SCHEDULE[k]) for k in order if k in _SCHEDULE] + [
        # Some values quote an error, but a status line takes only single words.
        (k, "_".join(v.split()) if isinstance(v, str) else v)
        for k, v in sorted(_SCHEDULE.items())
        if k not in order
    ]


def schedule_line(tag: str, rank: int, world: int) -> str:
    from ...report import line, prefix

    return line(prefix(tag), "SCHEDULE", rank=int(rank), P=int(world), **{k: v for k, v in schedule_fields()})


def memstats_fields() -> List[Tuple[str, object]]:
    """Return CUDA allocator statistics and the staging buffer peak as (key, value) pairs."""
    from ._torch import torch

    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return []
    s = torch.cuda.memory_stats()
    mb = lambda key: int(s.get(key, 0)) >> 20  # noqa: E731
    from .dist import comm, is_dist

    staging_peak_mb = -(-comm().staging.peak_bytes // (1 << 20)) if is_dist() else 0
    return [
        ("allocated_peak_mb", mb("allocated_bytes.all.peak")),
        ("active_peak_mb", mb("active_bytes.all.peak")),
        ("reserved_peak_mb", mb("reserved_bytes.all.peak")),
        ("inactive_split_peak_mb", mb("inactive_split_bytes.all.peak")),
        ("alloc_retries", int(s.get("num_alloc_retries", 0))),
        ("ooms", int(s.get("num_ooms", 0))),
        ("staging_peak_mb", int(staging_peak_mb)),
    ]


def memstats_line(tag: str, rank: int, world: int) -> str:
    fields = memstats_fields()
    if not fields:
        return ""
    from ...report import line, prefix

    return line(prefix(tag), "MEMSTATS", rank=int(rank), P=int(world), **{k: v for k, v in fields})


def emit_rank0(text: str, stream=None) -> str:
    """Print `text` on the output rank only, and return it on every rank."""
    from ...report import emit
    from .launch import is_output_rank

    if is_output_rank():
        emit(text, stream)
    return text


def rank_failed_line(tag: str, exc) -> str:
    from ...report import line, prefix

    return line(
        prefix(tag),
        "ROWPAIR",
        event=getattr(exc, "event", "rank_failed"),
        rank=getattr(exc, "rank", None),
        exitcode=getattr(exc, "exitcode", None),
        log=getattr(exc, "log", None),
    )

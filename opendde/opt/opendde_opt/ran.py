"""Check that applied optimizations actually ran, using call counters.

A zero count is reported as a fallback unless the optimization does not apply to the run.
"""

from __future__ import annotations

import os

import sys


def _mod(name):
    return sys.modules.get(name)


def _dict_count(modname: str, attr: str, *keys: str):
    m = _mod(modname)
    if m is None:
        return None
    d = getattr(m, attr, None) or {}
    n = 0
    for k in keys:
        v = d.get(k, 0)
        n += len(v) if isinstance(v, (list, tuple, dict)) else int(v or 0)
    return n


def _fpf_calls():
    m = _mod("fpf_engines")
    if m is None:
        return None
    st = getattr(m, "STATS", {}) or {}
    return sum(int((v or {}).get("calls", 0) or 0) for v in st.values() if isinstance(v, dict))


def _truthy(v) -> int:
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (int, float)):
        return int(v)
    return 1 if v else 0


def _accel(section: str, *keys: str):
    m = _mod("odde_accel_v2")
    if m is None:
        return None
    d = (getattr(m, "STATS", {}) or {}).get(section) or {}
    return sum(_truthy(d.get(k)) for k in keys)


def _house_p():
    m = sys.modules.get("opendde_opt.prefetch")
    return None if m is None else int(m.PSTATS.get("engaged") or 0)


def _house_j():
    m = sys.modules.get("opendde_opt.writer_overlap")
    return None if m is None else int(m.JSTATS.get("files") or 0)


def _house(modname: str, *keys: str):
    return _dict_count("opendde_opt." + modname, "STATS", *keys)


def _house_sum(modname: str, *keys: str):
    vals = [_dict_count("opendde_opt." + modname, "STATS", k) for k in keys]
    if any(v is None for v in vals):
        return None
    return sum(int(v) for v in vals)


def _house_all(*pairs):
    """Return the smallest of several counters, or None if a module is not loaded."""
    vals = []
    for modname, key in pairs:
        v = _house(modname, key)
        if v is None:
            return None
        vals.append(int(v))
    return min(vals) if vals else None


COUNTERS = {
    "dit_hoist": lambda: _dict_count("odde_addon", "STATS", "records", "hits", "bypass", "sampler_calls"),
    "dit_attn_bf16": lambda: _accel("dit_attn", "bf16_calls", "fp32_calls"),
    "arm_z": lambda: _dict_count("odde_arm_t", "COUNTS", "zt_block_reached"),
    "arm_u": lambda: _dict_count(
        "odde_arm_t", "COUNTS", "bf16_stack_calls", "att_prov_calls", "att_stock_calls", "zt_block_reached"
    ),
    "arm_u23": lambda: _dict_count(
        "odde_arm_t", "COUNTS", "bf16_stack_calls", "att_prov_calls", "att_stock_calls", "zt_block_reached"
    ),
    "fpf_trimul_exact": _fpf_calls,
    "xl_tri_ln": lambda: _dict_count("odde_xl", "_STATS", "tri_ln_calls", "tri_ln_chunked_calls"),
    "drop_bond_mask": lambda: _house("bondmask", "dropped", "missing"),
    "chunk_lift": lambda: _house("chunklift", "calls"),
    "lnstream": lambda: _house("lnstream", "calls"),
    "tmpl_dedup": lambda: _house("tmpldedup", "calls", "bypass"),
    "keep_pool": lambda: _house("keeppool", "skipped_total", "passed_total"),
    "structok_sync": lambda: _house("structoksync", "calls"),
    "sched_host": lambda: _house_sum("schedhost", "host_cmp", "rot_copies"),
    "trimul_core": lambda: _dict_count("odde_trimul_bind", "COUNTS", "calls"),
    "trimul_exact": lambda: _dict_count("odde_trimul_bind", "COUNTS", "calls"),
    "ln_core": lambda: _house("lncore", "calls"),
    "transition_core": lambda: _dict_count("odde_transition_bind", "COUNTS", "calls"),
    "transition_exact": lambda: _dict_count("odde_transition_bind", "COUNTS", "calls"),
    "prefetch": lambda: _house_p(),
    "json_oneshot": lambda: _house_j(),
    "writer_overlap": lambda: _house("writer_overlap", "submitted"),
    "zprep_hoist": lambda: _house_sum("zprephoist", "calls"),
    "triattn_core": lambda: _dict_count("odde_triattn_bind", "COUNTS", "calls"),
    "triattn_exact": lambda: _dict_count("odde_triattn_bind", "COUNTS", "calls"),
    "triattn_conf": lambda: _dict_count("odde_arm_t", "COUNTS", "att_conf_prov_calls"),
    "sampler_amp": lambda: _house("precision", "calls"),
    "stepgraph": lambda: _house("stepgraph", "replays") or _house("stepgraph", "captures"),
    "struct_pair_bf16": lambda: _house("tp", "struct_bf16_calls"),
    "tp_triatt": lambda: _dict_count("opendde_opt.tp_kernels", "TRIATT", "calls"),
    "rowpair_tp": lambda: _house_all(
        ("tp", "presharded_calls"), ("tp_diffusion", "zcond_rows"), ("tp_diffusion", "diff_denoise_calls")
    ),
    "pair_offload_struct": lambda: _dict_count("odde_offload", "STATS", "calls_struct", "calls_diff_cache"),
    # Count calls, not `odde_offload` stage timers, which also time upstream stages.
    "pair_offload_trunk": lambda: _dict_count("odde_offload", "STATS", "calls_trunk"),
    "pair_offload_conf": lambda: _dict_count("odde_offload", "STATS", "calls_conf", "calls_disto"),
    "diffz": lambda: _dict_count("odde_offload", "STATS", "calls_diffz"),
    "free_templ": lambda: _dict_count("odde_offload", "STATS", "calls_free_templ"),
    "bigln_guard": lambda: _dict_count("odde_offload", "_BIGLN", "calls"),
    # Sampler counters published in `odde_accel_v2.STATS`.
    "dit_attn_apb": lambda: _accel("apb_launch", "n_apb"),
    "atom_attn_apb": lambda: _accel("apb_launch", "n_atom"),
    "cond_dedupe": lambda: _accel("cond_dedupe", "dedupe_calls", "stock_path_calls"),
    "dit_fused": lambda: _accel("dit_fused", "calls"),
    "dit_lowp": lambda: _accel("dit_fused", "lowp_calls"),
    "atom_fused": lambda: _accel("atom_fused", "calls"),
    "dit_attn_exact": lambda: _accel("dit_attn_exact", "calls"),
}

# Optimizations that have no call counter, and why each has none.
UNCOUNTED = {
    "served_levers_hook": "verified by its install record (an optimization without one is not applied)",
    "cueq_tuned_cache": (
        "sets the location of the cuEquivariance tuning cache (a cache miss uses the default "
        "tiles, with identical results)"
    ),
    "dit_align": "part of dit_hoist and counted with it (aligned_slots is zero when N never changes)",
    "alloc_auto": "an allocator setting of the kit process, verified by reading it back, not by counting calls",
    "sample_chunk": (
        "a config value (configs.infer_setting.sample_diffusion_chunk_size) set before the runner is created, "
        "recorded in activation.big"
    ),
    "no_dit_hoist": (
        "disables the DITFAST hoist at or above the size threshold, so there is nothing to count "
        "(recorded in activation.big)"
    ),
}


def count(lever: str):
    """Return the optimization's call count, or None if unknown."""
    f = COUNTERS.get(lever)
    if f is None:
        return None
    try:
        v = f()
    except Exception:  # noqa: BLE001  # Treat an unreadable counter as unknown.
        return None
    return None if v is None else int(v)


def census(levers) -> dict:
    return {lv: count(lv) for lv in levers}


def _rank0_featurises() -> bool:
    """Return whether rank 0 featurizes the inputs for every rank."""
    from . import tp

    return tp.DATA_FORM == "rank0_bcast"


def engagement(lever: str, facts: dict | None) -> tuple[bool, str | None]:
    """Return whether an optimization applies to a run, and the reason if it does not."""
    from . import registry

    e = registry.ENGAGEMENT.get(lever)
    facts = facts or {}
    if e is None:
        return True, None
    if e.multi_gpu and int(facts.get("n_gpu") or 1) <= 1:
        return False, "n_gpu=1: this optimization is not used on a single GPU"
    if e.single_gpu and int(facts.get("n_gpu") or 1) > 1:
        return False, e.single_gpu
    if (
        e.featurising_rank
        and int(facts.get("n_gpu") or 1) > 1
        and int(facts.get("rank") or 0) > 0
        and _rank0_featurises()
    ):
        return False, e.featurising_rank
    if e.torch_layernorm and (facts.get("layernorm") or os.environ.get("LAYERNORM_TYPE")) == "fast_layernorm":
        return False, e.torch_layernorm
    if e.fused_layernorm and (facts.get("layernorm") or os.environ.get("LAYERNORM_TYPE")) != "fast_layernorm":
        return False, e.fused_layernorm
    kn = facts.get("stock_knobs")
    if kn is None:
        from . import stockknob as _stockknob

        kn = _stockknob.in_force()
    if e.stock_knob and (kn or {}).get(e.stock_knob):
        return (
            False,
            (
                f"aside:stock_knob:{e.stock_knob}={kn[e.stock_knob]} (OpenDDE's --{e.stock_knob} "
                "option is used as specified)"
            ),
        )
    if e.stepped_aside:
        why = e.stepped_aside[0]()
        if why:
            return False, f"{why} ({e.stepped_aside[1]})"
    floors = [int(v) for v in (facts.get("token_floors") or {}).values()]
    if floors and e.min_tokens:
        thr = e.min_tokens[0]()
        if thr is not None and max(floors) < int(thr):
            return (
                False,
                f"all inputs are below the size threshold ({max(floors)} < {int(thr)} tokens: {e.min_tokens[1]})",
            )
    return True, None


def inert_by_design(levers, facts: dict | None) -> dict:
    out = {}
    for lv in levers:
        ok, why = engagement(lv, facts)
        if not ok:
            out[lv] = f"lever_inert_by_design:{lv}({why})"
    return out


def never_ran(levers, facts: dict | None = None) -> list[str]:
    """Return `lever_never_ran` events for optimizations that should have run but counted zero."""
    inert = inert_by_design(levers, facts)
    return [f"lever_never_ran:{lv}" for lv in levers if lv in COUNTERS and count(lv) == 0 and lv not in inert]


def uncounted(levers) -> dict:
    return {lv: UNCOUNTED[lv] for lv in levers if lv in UNCOUNTED}


BUCKETS = ("ran", "uncounted", "inert", "fallback", "declared_off")


def partition(rep: dict) -> dict:
    """Return the outcomes recorded in `rep` for each planned optimization.

    Each should have exactly one.
    """
    counts = rep.get("lever_counts") or {}
    unc = rep.get("levers_uncounted") or {}
    fb = rep.get("levers_fallback") or []
    out = {}
    for lv in rep.get("levers_planned") or []:
        b = []
        if lv in (rep.get("levers_applied") or []):
            if lv in unc:
                b.append("uncounted")
            elif (counts.get(lv) or 0) > 0:
                b.append("ran")
        if lv in (rep.get("levers_inert") or []):
            b.append("inert")
        if any(f == lv or f.startswith(lv + ":") or f == f"lever_never_ran:{lv}" for f in fb):
            b.append("fallback")
        if lv in (rep.get("levers_declared_off") or []):
            b.append("declared_off")
        out[lv] = b
    return out

"""Tests for ran.py, which flags optimizations whose counters stay zero after a prediction."""

import os
import sys
import types

import pytest

from opendde_opt import modes, ran, registry, stack

# Fixture with a stub upstream and no kit modules loaded.
from opendde_opt.tests.test_activation import fresh  # noqa: F401


def test_every_lever_is_counted_or_uncounted_with_a_reason_or_off_line():
    levers = set(registry.LEVERS)
    counted, uncounted, off = set(ran.COUNTERS), set(ran.UNCOUNTED), set(registry.OFF_LINE)
    assert not (counted & uncounted), counted & uncounted
    assert not ((counted | uncounted) - levers), (counted | uncounted) - levers
    assert levers - counted - uncounted <= off, levers - counted - uncounted - off
    assert all(isinstance(v, str) and len(v) > 20 for v in ran.UNCOUNTED.values())
    for lv in ("arm_z", "arm_u", "rowpair_tp", "xl_tri_ln", "fpf_trimul_exact", "tp_triatt"):
        assert lv in ran.COUNTERS, lv


def test_counts_read_the_kits_own_counters(monkeypatch):
    arm = types.ModuleType("odde_arm_t")
    arm.COUNTS = {"zt_block_reached": 0, "att_prov_calls": 0, "att_stock_calls": 0, "bf16_stack_calls": 0}
    monkeypatch.setitem(sys.modules, "odde_arm_t", arm)
    assert ran.count("arm_z") == 0 and ran.never_ran(["arm_z", "served_levers_hook"]) == ["lever_never_ran:arm_z"]
    arm.COUNTS["zt_block_reached"] = 96
    assert ran.count("arm_z") == 96 and ran.never_ran(["arm_z"]) == []
    assert ran.count("cueq_tuned_cache") is None and ran.uncounted(["cueq_tuned_cache", "arm_z"]) == {
        "cueq_tuned_cache": ran.UNCOUNTED["cueq_tuned_cache"]
    }
    monkeypatch.delitem(sys.modules, "odde_arm_t")
    # An optimization whose module isn't loaded is not reported as never run.
    assert ran.count("arm_z") is None and ran.never_ran(["arm_z"]) == []
    fe = types.ModuleType("fpf_engines")
    fe.STATS = {"trimul_out": {"calls": 3, "kernel": 3}, "trimul_in": {"calls": 2, "kernel": 2}}
    monkeypatch.setitem(sys.modules, "fpf_engines", fe)
    assert ran.count("fpf_trimul_exact") == 5


def test_refresh_names_a_lever_that_never_ran_after_a_prediction(fresh, monkeypatch):
    rep = stack.activate("exact", dry_run=False)
    if not rep.get("active"):
        pytest.skip(f"exact mode is not available on this machine: {rep.get('reason')}")
    arm = sys.modules.get("odde_arm_t") or types.ModuleType("odde_arm_t")
    monkeypatch.setitem(sys.modules, "odde_arm_t", arm)
    monkeypatch.setattr(arm, "COUNTS", {"zt_block_reached": 0, "installed": True, "arm": "Z"}, raising=False)
    monkeypatch.setitem(
        stack._REPORT, "levers_applied", sorted(set(stack._REPORT.get("levers_applied") or []) | {"arm_z"})
    )
    before = stack.refresh(predicted=False)
    assert "lever_never_ran:arm_z" not in (before.get("levers_fallback") or [])
    assert before["lever_counts"]["arm_z"] == 0 and "served_levers_hook" in before["levers_uncounted"]
    after = stack.refresh(predicted=True)
    assert (
        "lever_never_ran:arm_z" in after["levers_fallback"]
        and after["partial"]
        and "arm_z" not in after["levers_applied"]
    )


def _fake_units(monkeypatch, *, arm_calls=0, fpf_kernel=0, fpf_calls=4):
    arm = types.ModuleType("odde_arm_t")
    arm.CFG = {"MIN_TOKENS": 300}
    arm.COUNTS = {"installed": True, "arm": "Z", "zt_block_reached": arm_calls, "zt_block_calls": arm_calls}
    fe = types.ModuleType("fpf_engines")
    fe.__version__ = "0.1.2"
    fe._ORIG = {("opendde", "trimul_out"): None, ("opendde", "trimul_in"): None}
    fe.STATS = {
        op: {
            "calls": fpf_calls,
            "kernel": fpf_kernel,
            "stock": fpf_calls - fpf_kernel,
            "fallbacks": {} if fpf_kernel else {"N<=100_cueq_torch_fallback_regime": fpf_calls},
        }
        for op in ("trimul_out", "trimul_in")
    }
    acc = types.ModuleType("odde_accel_v2")
    acc.STATS = {"dit_attn": {}}
    for name, m in (("odde_arm_t", arm), ("fpf_engines", fe), ("odde_accel_v2", acc)):
        monkeypatch.setitem(sys.modules, name, m)


def _activate_s1(monkeypatch, extra=("arm_z",)):
    rep = stack.activate("exact", dry_run=False)
    if not rep.get("active"):
        pytest.skip(f"exact mode is not available on this machine: {rep.get('reason')}")
    monkeypatch.setitem(
        stack._REPORT, "levers_applied", sorted(set(stack._REPORT.get("levers_applied") or []) | set(extra))
    )
    return rep


def test_engagement_predicates_read_the_units_own_constants(monkeypatch):
    _fake_units(monkeypatch)
    assert (
        registry.ENGAGEMENT["arm_z"].min_tokens[0]() == 300
        and registry.ENGAGEMENT["fpf_trimul_exact"].min_tokens[0]() == registry.FPF_TRIMUL_MIN_N + 1
    )
    src = open(
        os.path.join(modes.kit_dir(stack.tree_root(), "fast_inference"), "levers", "PAIR_KERNELS", "odde_trimul_bind.py")
    ).read()
    assert f"N_MIN = {registry.FPF_TRIMUL_MIN_N + 1} " in src and 'raise Aside("n_le_100_stock_small_n_path")' in src
    assert ran.engagement("arm_z", {"det": False, "token_floors": {"x": 9}})[0] is False
    assert ran.engagement("arm_z", {"det": False, "token_floors": {"x": 9, "y": 600}}) == (True, None)
    assert ran.engagement("arm_z", {"det": False, "token_floors": None}) == (True, None)
    assert ran.engagement("rowpair_tp", {"n_gpu": 1})[0] is False and ran.engagement("rowpair_tp", {"n_gpu": 4}) == (
        True,
        None,
    )
    assert set(registry.ENGAGEMENT) <= set(ran.COUNTERS)


def test_a_tiny_query_makes_the_size_gated_levers_inert_by_design(fresh, monkeypatch):
    _activate_s1(monkeypatch, extra=("arm_z", "fpf_trimul_exact"))
    _fake_units(monkeypatch, arm_calls=0, fpf_kernel=0)
    rep = stack.refresh(predicted=True, facts={"det": False, "n_gpu": 1, "token_floors": {"nine": 9}})
    for lv in ("arm_z", "fpf_trimul_exact"):
        assert lv in rep["levers_inert"] and lv not in rep["levers_applied"], lv
        assert rep["levers_inert_reasons"][lv].startswith(
            f"lever_inert_by_design:{lv}(all inputs are below the size threshold (9 < "
        ), rep["levers_inert_reasons"][lv]
        assert not any(
            f == lv or f.startswith(lv + ":") or f == f"lever_never_ran:{lv}" for f in rep["levers_fallback"]
        ), rep["levers_fallback"]
    assert rep["fpf_fallbacks"]


def test_a_production_size_query_engages_every_lever_and_a_zero_counter_is_never_ran(fresh, monkeypatch):
    _activate_s1(monkeypatch, extra=("arm_z", "fpf_trimul_exact"))
    _fake_units(monkeypatch, arm_calls=0, fpf_kernel=0)
    rep = stack.refresh(predicted=True, facts={"det": False, "n_gpu": 1, "token_floors": {"7pzb": 600}})
    assert "lever_never_ran:arm_z" in rep["levers_fallback"] and rep["partial"] is True
    assert "fpf_trimul_exact" in rep["levers_fallback"] and "fpf_trimul_exact" not in (rep.get("levers_inert") or [])


@pytest.mark.parametrize(
    "asides, engaged",
    [
        ({"cell_stock": 4}, False),
        ({"cell_stock": 3, "n_le_100_stock_small_n_path": 1}, False),
        ({"cell_stock": 3, "refused:made_up": 1}, True),
    ],
)
def test_the_adapter_is_inert_where_the_table_gives_every_multiplication_to_the_stock_op(monkeypatch, asides, engaged):
    monkeypatch.setitem(
        sys.modules, "odde_trimul_bind", types.SimpleNamespace(COUNTS={"calls": 0, "stock_calls": 4, "asides": asides})
    )
    assert ran.engagement("fpf_trimul_exact", {"token_floors": {"large": 600}, "stock_knobs": {}})[0] is engaged


def _offload_unit(monkeypatch):
    """Install fake offload modules that report as already installed."""
    from .test_lever_mechanics import _offload

    off, offt = _offload(installed=True)
    off.install = lambda *a, **kw: True
    monkeypatch.setitem(sys.modules, "odde_offload", off)
    monkeypatch.setitem(sys.modules, "odde_offload_trunk", offt)
    return off, offt


ARM_LETTER = {
    **{lv: lv[len("arm_") :].upper() for lv in registry.LEVERS if lv.startswith("arm_")},
    **{v: k.upper() for k, v in stack.ARM_LEVERS.items()},
}


def _every_unit(monkeypatch, planned, n):  # noqa: C901
    """Fake optimization modules as if a prediction had run them `n` times."""
    from opendde_opt import alloc, bondmask, chunklift, lnstream, lncore, tmpldedup, keeppool, stepgraph, precision

    rec = {"kit.cueq_cache": "/x"} if "cueq_tuned_cache" in planned else {}
    if "dit_attn_bf16" in planned:
        rec["accel_v2.dit_attn(TIER-2)"] = {"installed": True}
    if "dit_hoist" in planned:
        rec["ditfast"] = {"dit_hoist": "installed", "dit_align": True}
    arm = next((x for x in planned if x in ARM_LETTER), None)
    if arm:
        rec["odde_arm_t"] = {"arm": ARM_LETTER[arm], "version": "0.3"}
    hook = types.ModuleType("odde_served_levers")
    hook.STATE = {"installs": [{"levers": rec}], "errors": {}}
    acc = types.ModuleType("odde_accel_v2")
    acc.STATS = {"dit_attn": {"bf16_calls": n}}
    acc.STATS.update(
        {
            "apb_launch": {"n_apb": n, "n_apb_lp": n, "n_atom": n},
            "cond_dedupe": {"dedupe_calls": n, "stock_path_calls": 0},
            "dit_fused": {"calls": n, "lowp_calls": n},
            "atom_fused": {"calls": n},
            "dit_attn_exact": {"calls": n},
        }
    )
    addon = types.ModuleType("odde_addon")
    addon.STATS = {"records": n, "hits": n, "bypass": 0, "sampler_calls": n}
    armm = types.ModuleType("odde_arm_t")
    armm.CFG = {"MIN_TOKENS": 300}
    armm.COUNTS = {
        "installed": True,
        "arm": ARM_LETTER.get(arm),
        "zt_block_reached": n,
        "zt_block_calls": n,
        "bf16_stack_calls": n,
        "att_prov_calls": n,
        "att_stock_calls": 0,
        "att_conf_calls": n,
        "att_conf_prov_calls": n,
    }
    fe = types.ModuleType("fpf_engines")
    fe.__version__ = "0.1.2"
    fe._ORIG = {("opendde", "trimul_out"): None}
    fe.STATS = {"trimul_out": {"calls": n, "kernel": n, "stock": 0, "fallbacks": {}}}
    xl = types.ModuleType("odde_xl")
    xl._INSTALLED = tuple(x[len("xl_") :] for x in planned if x.startswith("xl_"))
    xl._STATS = {"tri_ln_calls": n, "tri_ln_chunked_calls": 0}
    off = sys.modules.get("odde_offload")
    if off is None or not isinstance(getattr(off, "STATS", None), dict):
        off, _offt = _offload_unit(monkeypatch)
    for k in (
        "calls_struct",
        "calls_diff_cache",
        "calls_trunk",
        "calls_conf",
        "calls_disto",
        "calls_diffz",
        "calls_free_templ",
    ):
        off.STATS[k] = n
    off.STATS["diffz_images"] = n
    off._BIGLN["calls"] = n
    trib = types.ModuleType("odde_triattn_bind")
    trib.WORD = "exact" if "triattn_exact" in planned else "fast"
    trib.COUNTS = {"active": True, "word": trib.WORD, "calls": n, "stock_calls": 0, "asides": {}, "errors": {}}
    trmb = types.ModuleType("odde_trimul_bind")
    trmb.WORD = "exact" if "trimul_exact" in planned else "fast"
    trmb.COUNTS = {"active": True, "word": trmb.WORD, "calls": n, "stock_calls": 0, "asides": {}, "errors": {}}
    armm.COUNTS.update(att_mode=f"core_{trib.WORD}", trimul_bind=trmb.WORD)
    smp = types.ModuleType("odde_sampler")
    smp.REPORT = {"installed": [x for x in planned if x in modes.SAMPLER_LEVERS]}
    mods = {
        "odde_served_levers": hook,
        "odde_accel_v2": acc,
        "odde_addon": addon,
        "odde_arm_t": armm,
        "fpf_engines": fe,
        "odde_xl": xl,
        "odde_sampler": smp,
        "odde_triattn_bind": trib,
        "odde_trimul_bind": trmb,
    }
    for name, m in mods.items():
        monkeypatch.setitem(sys.modules, name, m)
    monkeypatch.setattr(
        bondmask, "STATS", {**bondmask.STATS, "installed": True, "armed": True, "dropped": n, "missing": 0}
    )
    monkeypatch.setattr(bondmask, "_sync", lambda: None, raising=False)
    monkeypatch.setattr(
        chunklift,
        "STATS",
        {**chunklift.STATS, "installed": True, "armed": False, "calls": 2 * n, "items": n, "admitted": 2 * n},
    )
    monkeypatch.setattr(chunklift, "_sync", lambda: None, raising=False)
    monkeypatch.setattr(
        lnstream,
        "STATS",
        {
            **lnstream.STATS,
            "installed": True,
            "armed": False,
            "state": "serving",
            "calls": n,
            "jit_s": 1.0,
            "sites_patched": 25,
        },
    )
    monkeypatch.setattr(
        lncore, "STATS", {**lncore.STATS, "installed": True, "armed": False, "word": "fast", "calls": n}
    )
    monkeypatch.setattr(
        lncore,
        "COUNTS",
        {
            **lncore.COUNTS,
            "active": True,
            "word": "fast",
            "calls": n,
            "stock_calls": n,
            "asides": ({"stock_cell:aten": n} if n else {}),
        },
    )
    monkeypatch.setattr(lnstream, "_sync", lambda: None, raising=False)
    from opendde_opt import schedhost

    monkeypatch.setattr(
        schedhost,
        "STATS",
        {**schedhost.STATS, "installed": True, "patches": 2, "sched_calls": 1, "host_cmp": n, "rot_copies": n},
    )
    monkeypatch.setattr(schedhost, "_sync", lambda: None, raising=False)
    from opendde_opt import structoksync

    monkeypatch.setattr(
        structoksync, "STATS", {**structoksync.STATS, "installed": True, "patches": 3, "calls": n, "host_reads": n}
    )
    monkeypatch.setattr(structoksync, "_sync", lambda: None, raising=False)
    from opendde_opt import writer_overlap

    monkeypatch.setattr(
        writer_overlap,
        "STATS",
        {
            **writer_overlap.STATS,
            "installed": True,
            "items": n,
            "submitted": n,
            "written": n,
            "failures": [],
            "missing": [],
            "aside": {},
            "sync": 0,
        },
    )
    monkeypatch.setattr(
        writer_overlap, "JSTATS", {**writer_overlap.JSTATS, "installed": True, "files": 10 * n, "missing": []}
    )
    from opendde_opt import prefetch as itemcensus

    monkeypatch.setattr(
        itemcensus,
        "PSTATS",
        {
            **itemcensus.PSTATS,
            "installed": True,
            "calls": 1 if n else 0,
            "engaged": 1 if n else 0,
            "aside": {},
            "missing": [],
        },
    )
    from opendde_opt import zprephoist

    monkeypatch.setattr(
        zprephoist,
        "STATS",
        {**zprephoist.STATS, "installed": True, "patches": 1, "calls": n, "hits": n - 1, "records": 1},
    )
    monkeypatch.setattr(zprephoist, "_sync", lambda: None, raising=False)
    monkeypatch.setattr(
        tmpldedup,
        "STATS",
        {
            **tmpldedup.STATS,
            "installed": True,
            "armed": False,
            "calls": 10 * n,
            "slots": 40 * n,
            "distinct": 10 * n,
            "saved": 30 * n,
            "decisions": n,
        },
    )
    monkeypatch.setattr(tmpldedup, "_sync", lambda: None, raising=False)
    monkeypatch.setattr(
        keeppool, "STATS", {**keeppool.STATS, "installed": True, "skipped_total": 4 * n, "passed_total": n}
    )
    # Skip the check that `torch.cuda.empty_cache` is patched.
    monkeypatch.setattr(keeppool, "fallbacks", lambda planned: [])
    monkeypatch.setattr(
        stepgraph,
        "STATS",
        {
            **stepgraph.STATS,
            "installed": True,
            "armed": False,
            "sampler_calls": n,
            "captures": n,
            "replays": 197 * n,
            "disabled": None,
            "refused": {},
        },
    )
    monkeypatch.setattr(stepgraph, "_sync", lambda: None, raising=False)
    monkeypatch.setattr(
        precision, "STATS", {**precision.STATS, "installed": True, "armed": False, "calls": n, "engaged": n}
    )
    monkeypatch.setattr(precision, "_sync", lambda: None, raising=False)
    monkeypatch.setattr(
        alloc,
        "STATE",
        {"decision": {"decision": "default", "reason": "test: no query item read", "policy": "expandable"}},
    )
    if "ODDE_ADDON_LEVERS" not in os.environ and "dit_hoist" in planned:
        monkeypatch.setenv("ODDE_ADDON_LEVERS", "dit_hoist,dit_align")
    from opendde_opt import big as _big

    monkeypatch.setattr(_big, "refresh", lambda rep: rep)


CLI_LINES = sorted(modes.LINES)


@pytest.mark.parametrize("scenario", ["ran@600", "idle@9", "idle@600"])
@pytest.mark.parametrize("line", CLI_LINES)
def test_every_planned_lever_of_every_line_lands_in_exactly_one_bucket(fresh, monkeypatch, line, scenario):
    _offload_unit(monkeypatch)
    rep = stack.activate(line, dry_run=False)
    if not rep.get("active"):
        pytest.skip(f"{line} mode is not available on this machine: {rep.get('reason')}")
    planned = list(rep["levers_planned"])
    n = 5 if scenario.startswith("ran") else 0
    tokens = int(scenario.split("@")[1])
    _every_unit(monkeypatch, planned, n)
    out = stack.refresh(predicted=True, facts={"det": False, "n_gpu": 1, "token_floors": {"item": tokens}})
    buckets = ran.partition(out)
    assert set(buckets) == set(planned)
    bad = {lv: b for lv, b in buckets.items() if len(b) != 1}
    assert bad == {}, (
        line,
        scenario,
        bad,
        {
            k: out.get(k)
            for k in (
                "levers_applied",
                "levers_inert",
                "levers_fallback",
                "levers_declared_off",
                "levers_uncounted",
                "lever_counts",
            )
        },
    )
    assert out["lever_buckets"] == buckets
    if n:
        assert not [f for f in out["levers_fallback"] if f.startswith("lever_never_ran:")], out["levers_fallback"]
        assert set(out.get("levers_inert_reasons") or {}) <= {"rowpair_tp", "struct_pair_bf16", "tp_triatt"}, out.get(
            "levers_inert_reasons"
        )


def test_rank_0_alone_featurises_so_the_data_path_lever_is_inert_by_design_on_the_other_ranks():
    assert ran.engagement("drop_bond_mask", {"n_gpu": 2, "rank": 1}) == (
        False,
        ran.engagement("drop_bond_mask", {"n_gpu": 4, "rank": 3})[1],
    )
    why = ran.engagement("drop_bond_mask", {"n_gpu": 2, "rank": 1})[1]
    assert why.startswith("served_on=rank0: ") and "rank0_bcast" in why
    assert ran.engagement("drop_bond_mask", {"n_gpu": 2, "rank": 0}) == (True, None) and ran.engagement(
        "drop_bond_mask", {"n_gpu": 1, "rank": 0}
    ) == (True, None)
    assert ran.engagement("drop_bond_mask", {"n_gpu": 2}) == (True, None)
    import opendde_opt.bondmask as _bm

    keep = dict(_bm.STATS)
    try:
        _bm.STATS.update(dropped=0, missing=0)
        assert ran.count("drop_bond_mask") == 0
        assert ran.never_ran(["drop_bond_mask"], {"n_gpu": 2, "rank": 1}) == []
        assert ran.never_ran(["drop_bond_mask"], {"n_gpu": 2, "rank": 0}) == ["lever_never_ran:drop_bond_mask"]
        assert ran.never_ran(["drop_bond_mask"], {"n_gpu": 1, "rank": 0}) == ["lever_never_ran:drop_bond_mask"]
    finally:
        _bm.STATS.clear()
        _bm.STATS.update(keep)
    assert list(ran.inert_by_design(["drop_bond_mask", "rowpair_tp"], {"n_gpu": 2, "rank": 1})) == ["drop_bond_mask"]


def test_the_featurising_rank_exemption_is_tied_to_the_rank0_bcast_data_form(monkeypatch):
    from opendde_opt import tp

    monkeypatch.setattr(tp, "DATA_FORM", "per_rank")
    assert ran.engagement("drop_bond_mask", {"n_gpu": 2, "rank": 1}) == (True, None)


def test_a_sampler_lever_that_stepped_aside_by_name_is_inert_not_a_fallback_and_the_run_is_complete(fresh, monkeypatch):
    _offload_unit(monkeypatch)
    rep = stack.activate("exact", dry_run=False)
    if not rep.get("active"):
        pytest.skip(f"exact mode is not available on this machine: {rep.get('reason')}")
    planned = list(rep["levers_planned"])
    assert "dit_attn_exact" in planned
    _every_unit(monkeypatch, planned, 5)
    smp = sys.modules["odde_sampler"]
    smp.REPORT = {
        "installed": [x for x in planned if x in modes.SAMPLER_LEVERS and x != "dit_attn_exact"],
        "aside": {"dit_attn_exact": "no_prebuilt:torch2.7.1-cu126-sm80"},
    }
    sys.modules["odde_accel_v2"].STATS["dit_attn_exact"] = {"calls": 0}
    out = stack.refresh(predicted=True, facts={"det": True, "n_gpu": 1, "token_floors": {"item": 600}})
    assert (
        "dit_attn_exact" in out["levers_inert"]
        and out["levers_inert_reasons"]["dit_attn_exact"] == "aside:no_prebuilt:torch2.7.1-cu126-sm80"
    )
    assert "dit_attn_exact" not in out["levers_applied"] and not [
        f for f in out["levers_fallback"] if "dit_attn_exact" in f
    ], out["levers_fallback"]
    assert ran.partition(out)["dit_attn_exact"] == ["inert"]
    from opendde_opt import report

    row = [l for l in report.lever_lines(out) if "LEVER name=dit_attn_exact " in l]
    assert len(row) == 1 and "state=off reason=aside:no_prebuilt:torch2.7.1-cu126-sm80" in row[0], row


def _big_with_units(monkeypatch, n=5):
    _offload_unit(monkeypatch)
    rep = stack.activate("big", dry_run=False)
    if not rep.get("active"):
        pytest.skip(f"big mode is not available on this machine: {rep.get('reason')}")
    planned = list(rep["levers_planned"])
    assert "triattn_conf" in planned and "pair_offload_conf" in planned, planned
    _every_unit(monkeypatch, planned, n)
    _offload_unit(monkeypatch)
    return planned


def test_above_the_offload_gate_the_confidence_sub_lever_is_inert_by_name_when_the_unit_serves_that_stack(
    fresh, monkeypatch
):
    from opendde_opt import report

    _big_with_units(monkeypatch, 5)
    sys.modules["odde_offload"].STATS.update(calls_conf=8, calls_disto=8)
    sys.modules["odde_arm_t"].COUNTS.update(att_conf_calls=0, att_conf_prov_calls=0)
    out = stack.refresh(predicted=True, facts={"det": False, "n_gpu": 1, "token_floors": {"n1400": 1400}})
    assert "triattn_conf" in out["levers_inert"], (out.get("levers_inert"), out.get("levers_fallback"))
    why = out["levers_inert_reasons"]["triattn_conf"]
    assert why.startswith(
        "lever_inert_by_design:triattn_conf(conf_path=offload_rows:8 (replaced_by=pair_offload_conf"
    ), why
    assert not [f for f in out["levers_fallback"] if "triattn_conf" in f], out["levers_fallback"]
    assert ran.partition(out)["triattn_conf"] == ["inert"]
    assert "pair_offload_conf" in out["levers_applied"]
    row = [l for l in report.lever_lines(out) if "LEVER name=triattn_conf " in l]
    assert len(row) == 1 and "state=off reason=lever_inert_by_design:triattn_conf(conf_path=offload_rows:8" in row[0], (
        row
    )
    ev = report.lever_evidence("triattn_conf", report.kit_stats())
    assert ev.get("conf_path") == "offload_rows:8" and ev.get("conf_calls") == 0, ev


def test_below_the_offload_gate_the_confidence_sub_lever_must_run_and_a_skipped_hook_still_fails_closed(
    fresh, monkeypatch
):
    _big_with_units(monkeypatch, 5)
    sys.modules["odde_offload"].STATS.update(calls_conf=0, calls_disto=0)
    out = stack.refresh(predicted=True, facts={"det": False, "n_gpu": 1, "token_floors": {"query": 800}})
    assert "triattn_conf" in out["levers_applied"] and "triattn_conf" not in (out.get("levers_inert") or []), out.get(
        "levers_inert_reasons"
    )
    sys.modules["odde_arm_t"].COUNTS.update(att_conf_calls=0, att_conf_prov_calls=0)
    out = stack.refresh(predicted=True, facts={"det": False, "n_gpu": 1, "token_floors": {"query": 800}})
    assert "lever_never_ran:triattn_conf" in out["levers_fallback"] and out["partial"] is True, (
        out.get("levers_fallback"),
        out.get("levers_inert_reasons"),
    )
    sys.modules["odde_arm_t"].COUNTS.update(att_conf_calls=280, att_conf_prov_calls=0)
    out = stack.refresh(predicted=True, facts={"det": False, "n_gpu": 1, "token_floors": {"query": 800}})
    assert out["levers_inert_reasons"]["triattn_conf"].startswith(
        "lever_inert_by_design:triattn_conf(conf_cells_stock:280"
    ), out["levers_inert_reasons"].get("triattn_conf")


def test_in_a_rank_process_the_confidence_sub_lever_is_inert_whatever_the_offload_census(fresh, monkeypatch):
    _big_with_units(monkeypatch, 5)
    sys.modules["odde_arm_t"].COUNTS.update(att_conf_calls=0, att_conf_prov_calls=0)
    for calls_conf in (0, 8):
        sys.modules["odde_offload"].STATS.update(calls_conf=calls_conf)
        for rank in (0, 1):
            assert (
                ran.never_ran(
                    ["triattn_conf"], {"det": False, "n_gpu": 2, "rank": rank, "token_floors": {"n1400": 1400}}
                )
                == []
            ), (calls_conf, rank)
            ok, why = ran.engagement("triattn_conf", {"det": False, "n_gpu": 2, "rank": rank})
            assert ok is False and why.startswith("replaced_by=tp_triatt"), why
    ok, why = ran.engagement("triattn_conf", {"det": False, "n_gpu": 1, "token_floors": {"n1400": 1400}})
    assert ok is False and why.startswith("conf_path=offload_rows:8"), why


def test_the_exit_tally_lever_rows_replay_the_prediction_buckets(fresh, monkeypatch):
    from opendde_opt import report

    _big_with_units(monkeypatch, 5)
    sys.modules["odde_offload"].STATS.update(calls_conf=8, calls_disto=8)
    sys.modules["odde_arm_t"].COUNTS.update(att_conf_calls=0, att_conf_prov_calls=0)
    pre = stack.refresh()
    assert "triattn_conf" in pre["levers_applied"] and "triattn_conf" not in (pre.get("levers_inert") or [])
    stack.refresh(predicted=True, facts={"det": False, "n_gpu": 1, "token_floors": {"n1400": 1400}})
    post = stack.refresh()
    assert "triattn_conf" in post["levers_inert"] and post["levers_inert_reasons"]["triattn_conf"].startswith(
        "lever_inert_by_design:triattn_conf(conf_path=offload_rows:8"
    ), post.get("levers_inert_reasons")
    row = [l for l in report.lever_lines(post) if "LEVER name=triattn_conf " in l]
    assert len(row) == 1 and "state=off reason=lever_inert_by_design:triattn_conf(conf_path=offload_rows:8" in row[0], (
        row
    )
    assert not [f for f in post["levers_fallback"] if "triattn_conf" in f], post["levers_fallback"]
    again = stack.refresh()
    assert (
        again["levers_inert_reasons"]["triattn_conf"] == post["levers_inert_reasons"]["triattn_conf"]
        and "triattn_conf" not in again["levers_applied"]
    )

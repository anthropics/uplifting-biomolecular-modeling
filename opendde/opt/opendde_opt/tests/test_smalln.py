"""Tests for the small-input threshold, below which some optimizations are disabled."""

import json
import os

import pytest

from opendde_opt import chunklift, big, modes, registry, report, smalln, stack

# Fixture that stubs upstream and resets activation state.
from opendde_opt.tests.test_activation import fresh  # noqa: F401


def _jobs(*sizes, ligand=False):
    """Return query items with one protein chain of each given length."""
    out = []
    for i, n in enumerate(sizes):
        seqs = [{"proteinChain": {"sequence": "A" * n, "count": 1}}]
        if ligand:
            seqs.append({"ligand": {"ligand": "CCD_ATP", "count": 1}})
        out.append({"name": f"item{i}", "sequences": seqs})
    return out


def _tokens(*sizes, **kw):
    return big.count_tokens(_jobs(*sizes, **kw))


@pytest.fixture
def clean(monkeypatch):
    monkeypatch.delenv(smalln.GATE, raising=False)
    smalln._reset()
    chunklift._reset()
    yield
    smalln._reset()
    chunklift._reset()


def test_default_floor_is_arms_size_gate_and_documented(clean):
    assert smalln.FLOOR_DEFAULT == "300" == registry.KNOBS[smalln.GATE][0] == registry.KNOBS["ODDE_ARM_T_MIN_TOKENS"][0]
    assert (
        smalln.gate_value({}) == 300
        and smalln.gate_value({smalln.GATE: "0"}) == 0
        and smalln.gate_value({smalln.GATE: " 250 "}) == 250
    )
    for lv in smalln.FLOOR_LEVERS:
        assert lv in registry.LEVERS and lv in modes.LEVER_SWITCHES
        assert any(lv in modes.LINES[n].levers for n in modes.SMALL_LINES), lv
    assert set(modes.SMALL_LINES) == {modes.MODE_LINES["exact"], modes.MODE_LINES["fast"], modes.MODE_LINES["big"]}


def test_policy_below_above_mixed_unknown_off(clean):
    below = smalln.policy(_tokens(200, 200))
    assert (
        below["below"] is True
        and below["case"] == "below"
        and below["max_tokens"] == 200
        and below["gate"] == 300
        and below["n_items"] == 2
    )
    at = smalln.policy(_tokens(300))  # Inputs at the threshold count as above it.
    assert at["below"] is False and at["case"] == "above"
    above = smalln.policy(_tokens(400, 1000))
    assert above["below"] is False and above["case"] == "above" and above["max_tokens"] == 1000
    mixed = smalln.policy(_tokens(200, 400))
    assert mixed["below"] is False and mixed["case"] == "mixed" and "1 of 2 inputs below" in mixed["reason"]
    unknown = smalln.policy(None)
    assert unknown["below"] is False and unknown["case"] == "unknown" and unknown["max_tokens"] is None
    off = smalln.policy(_tokens(9), {smalln.GATE: "0"})  # 0 disables the threshold.
    assert off["below"] is False and off["case"] == "off" and off["gate"] == 0
    card = smalln.policy(_tokens(200), {smalln.GATE: "150"})
    assert card["below"] is False and card["gate"] == 150
    lig = smalln.policy(_tokens(120, ligand=True))  # Ligands are reported but not counted as tokens.
    assert lig["below"] is True and "1 ligand/ion entity not counted" in lig["reason"]


def test_malformed_variable_refused_by_name(clean):
    for bad in ("2.5k", "-1", "three hundred", "300.0"):
        with pytest.raises(smalln.SmallFloorRefusal) as ei:
            smalln.policy(_tokens(200), {smalln.GATE: bad})
        assert smalln.GATE in str(ei.value) and "non-negative integer" in str(ei.value)
    assert issubclass(smalln.SmallFloorRefusal, modes.OpenModeError)


def test_line_without_composes_levers_out():
    s1 = modes.LINES["S1"]
    assert modes.line_without(s1, ()) is s1 and modes.line_without(s1, ("arm_u",)) is s1
    out = modes.line_without(s1, smalln.FLOOR_LEVERS)
    assert out.name == "S1" and out.tier == "exact" and out.hook == s1.hook and out.allocator is None
    assert out.levers == (
        "served_levers_hook", "cueq_tuned_cache", "dit_hoist", "dit_align", "drop_bond_mask", "lnstream", "tmpl_dedup",
        "keep_pool", "sched_host", "structok_sync", "json_oneshot", "prefetch", "zprep_hoist", "alloc_auto",
        "stepgraph", "dit_attn_exact",
    )
    for k in ("ODDE_ARM_Z", "FPF_ENGINE", "FPF_OPS", "FPF_IMPL", "ODDE_TRIMUL", "ODDE_XL", "ODDE_XL_STRICT"):
        assert k not in out.exports and k in out.unset, k
    assert out.exports == {
        "ODDE_SERVED_LEVERS": "1",
        "CUEQ_TRITON_CACHE_DIR": s1.exports["CUEQ_TRITON_CACHE_DIR"],
        "ODDE_ADDON_LEVERS": "dit_hoist,dit_align",
        "ODDE_SERVED_LEVERS_STRICT": "1",
        "ODDE_DIT_ATTN": "exact",
    }
    assert out.fpf is None and modes.XL not in out.path_order and out.path_order == modes.KIT_PATH_ORDER
    fast = modes.line_without(modes.LINES["LSTAR2A"], smalln.FLOOR_LEVERS)
    assert (
        fast.levers
        == (
            "served_levers_hook", "cueq_tuned_cache", "dit_hoist", "dit_align", "drop_bond_mask", "lnstream",
            "tmpl_dedup", "keep_pool", "sched_host", "structok_sync", "json_oneshot", "prefetch", "zprep_hoist",
            "alloc_auto", "chunk_lift", "stepgraph",
        )
        + modes._SP_FAST_LEVERS
        and fast.tier == "tier2"
    )
    assert (
        out.levers
        == tuple(x for x in fast.levers if x not in ("chunk_lift",) + modes._SP_FAST_LEVERS) + modes._SP_EXACT_LEVERS
    )
    for k in ("ODDE_ARM_U", "ODDE_ARM_U2_TRIMUL", "ODDE_ARM_T_SCOPE", "ODDE_ARM_Z"):
        assert k not in fast.exports and k in fast.unset, k
    sp = modes.SAMPLER_SWITCHES + ("ODDE_DIT_ATTN",)
    assert (
        {k: v for k, v in fast.exports.items() if k not in sp} == {k: v for k, v in out.exports.items() if k not in sp}
        and fast.path_order == out.path_order
        and fast.fpf is None
    )
    assert {k: fast.exports[k] for k in sp if k in fast.exports} == modes._SP_FAST_EXPORTS and out.exports[
        "ODDE_DIT_ATTN"
    ] == "exact"
    assert set(smalln.FLOOR_LEVERS) | {"chunk_lift", "lnstream", "stepgraph"} <= set(modes.LEVER_SWITCHES)
    from opendde_opt import registry

    norule = [
        n
        for n in registry.LEVERS
        if n not in modes.LEVER_SWITCHES
        and n not in modes.LEVER_NOT_SHEDDABLE
        and any(n in ln.levers for ln in modes.LINES.values())
    ]
    assert norule == [], norule
    with pytest.raises(ValueError, match="rowpair_tp cannot be disabled on its own"):
        modes.line_without(modes.LINES["BIG_TP"], ("rowpair_tp",))


def test_resolve_composes_at_the_plan(clean):
    tree = os.environ.get("MODEL_OPT") or os.getcwd()
    static = modes.resolve("exact", tree, {})
    assert static.line == modes.line_without(modes.LINES["S1"], ("chunk_lift",))
    res = modes.Resolution(mode="exact", line=modes.LINES["S1"], tree=tree)
    pol = smalln.plan(res, None)
    assert pol["case"] == "unknown" and modes.resolve("exact", tree, {}).line == modes.line_without(
        modes.LINES["S1"], ("chunk_lift",)
    )
    smalln._ST["plan"] = {**smalln.policy(_tokens(200, 180)), "tokens": None}
    below = modes.resolve("exact", tree, {})
    assert (
        "arm_z" not in below.levers
        and "fpf_trimul_exact" not in below.levers
        and "ODDE_ARM_Z" not in below.exports
        and below.line.fpf is None
    )
    assert smalln.word() == "below_gate:200/300" and smalln.gated_off(below.line) == {
        lv: "below_gate:200/300"
        for lv in ("arm_z", "fpf_trimul_exact", "triattn_exact", "triattn_conf", "trimul_exact", "transition_exact")
    }
    assert "dit_hoist" in below.levers and below.exports["ODDE_ADDON_LEVERS"] == "dit_hoist,dit_align"
    fbelow = modes.resolve("fast", tree, {})
    assert (
        set(smalln.gated_off(fbelow.line))
        == {"arm_u", "arm_u23", "triattn_core", "triattn_conf", "trimul_core", "ln_core", "transition_core"}
        and "ODDE_ARM_U" not in fbelow.exports
        and "ODDE_TRIATTN_CONF" not in fbelow.exports
        and fbelow.exports["ODDE_DIT_ATTN"] == modes.SAMPLER_FAST_WORD
        and "ODDE_TRIATTN" not in fbelow.exports
        and "ODDE_TRIMUL" not in fbelow.exports
    )
    smalln._ST["plan"] = {**smalln.policy(_tokens(200, 400)), "tokens": None}
    assert (
        modes.resolve("exact", tree, {}).line == modes.line_without(modes.LINES["S1"], ("chunk_lift",))
        and smalln.word() is None
    )
    with pytest.raises(smalln.SmallFloorRefusal):
        modes.resolve("exact", tree, {smalln.GATE: "abc"})


def test_big_lines_keep_their_own_gates(clean, monkeypatch):
    tree = os.environ.get("MODEL_OPT") or os.getcwd()
    for k in list(os.environ):
        if k.startswith(("OPENDDE_BIG_", "MODEL_OPT_BIG_")):
            monkeypatch.delenv(k)
    big._reset()
    res = modes.Resolution(mode="big", line=modes.LINES[modes.BIG_TP_LINE], tree=tree)
    assert smalln.plan(res, None) == {} and smalln.planned() is None
    smalln._ST["plan"] = {**smalln.policy(_tokens(200)), "tokens": None}
    assert (
        smalln.compose(modes.LINES[modes.BIG_TP_LINE]) is modes.LINES[modes.BIG_TP_LINE]
        and smalln.gated_off(modes.LINES[modes.BIG_TP_LINE]) == {}
    )
    below = smalln.compose(modes.LINES["BIG_F"])
    assert not set(below.levers) & set(smalln.FLOOR_LEVERS) and set(modes.LINES["BIG_F"].levers) & set(
        smalln.FLOOR_LEVERS
    )
    assert set(smalln.gated_off(below)) == set(modes.LINES["BIG_F"].levers) & set(smalln.FLOOR_LEVERS)
    res_static = modes.resolve("big", tree)
    assert set(res_static.line.levers) & set(modes._OFFLOAD_LEVERS)
    assert set(res_static.line.levers) & set(smalln.FLOOR_LEVERS)
    off = modes.Resolution(mode="off", line=None, tree=tree)
    assert smalln.plan(off, None) == {} and smalln.gated_off(None) == {}


def test_lever_and_active_words_below_the_floor(fresh, clean, tmp_path):
    q = tmp_path / "q.json"
    q.write_text(json.dumps(_jobs(200, 200)))
    res = modes.Resolution(mode="exact", line=modes.LINES["S1"], tree=os.environ["MODEL_OPT"])
    pol = smalln.plan(res, str(q))
    assert pol["below"] and pol["tokens"] == {
        "item0": {"residue_tokens": 200, "ligands_uncounted": 0},
        "item1": {"residue_tokens": 200, "ligands_uncounted": 0},
    }
    dry = stack.activate("exact", dry_run=True)
    assert dry["levers_planned"] == [
        "served_levers_hook", "cueq_tuned_cache", "dit_hoist", "dit_align", "drop_bond_mask", "lnstream", "tmpl_dedup",
        "keep_pool", "sched_host", "structok_sync", "json_oneshot", "prefetch", "zprep_hoist", "alloc_auto",
        "stepgraph", "dit_attn_exact",
    ]
    assert dry["levers_gated_off"] == {
        lv: "below_gate:200/300"
        for lv in ("arm_z", "fpf_trimul_exact", "triattn_exact", "triattn_conf", "trimul_exact", "transition_exact")
    }
    assert (
        dry["small_input_floor"]["case"] == "below"
        and "ODDE_ARM_Z" not in dry["exports"]
        and "ODDE_ARM_Z" in dry["unset"]
    )
    line = report.activation_line(dry)
    assert line.startswith(
        "[opendde-opt] DRY RUN mode=exact line=S1(hook=ACCEL; ODDE_SERVED_LEVERS=1 "
        "CUEQ_TRITON_CACHE_DIR=$MODEL_OPT/opt/forward/fast_inference/levers/KIT/cueq_cache_shipped "
        "ODDE_ADDON_LEVERS=dit_hoist,dit_align ODDE_SERVED_LEVERS_STRICT=1 ODDE_DIT_ATTN=exact) "
        "levers=served_levers_hook,cueq_tuned_cache,dit_hoist,dit_align,drop_bond_mask,lnstream,tmpl_dedup,keep_pool,sched_host,structok_sync,json_oneshot,prefetch,zprep_hoist,alloc_auto,stepgraph,dit_attn_exact "
        "floor=below_gate:200/300 n_gpu=1 sharding=none "
    ), line
    rows = {ln.split("name=")[1].split()[0]: ln for ln in report.lever_lines(dry, stats={})}
    for lv in ("arm_z", "fpf_trimul_exact"):
        assert rows[lv].startswith(f"[opendde-opt] LEVER name={lv} state=off reason=below_gate:200/300 impl="), rows[lv]
    assert " state=off " in rows["arm_u"] and "reason=" not in rows["arm_u"]
    stack._APPLIED.clear()
    stack._REPORT = None
    rep = stack.activate("exact")
    assert rep["active"], rep.get("reason")
    assert (
        os.environ.get("ODDE_ARM_Z") is None
        and os.environ.get("FPF_ENGINE") is None
        and os.environ["ODDE_SERVED_LEVERS"] == "1"
    )
    assert (
        " floor=below_gate:200/300 " in report.activation_line(rep) and report.floor_word(rep) == "below_gate:200/300"
    )


def test_no_query_and_above_print_the_static_words(fresh, clean, tmp_path):
    dry = stack.activate("exact", dry_run=True)
    assert "arm_z" in dry["levers_planned"] and dry["levers_gated_off"] == {} and dry["small_input_floor"] is None
    assert " floor=" not in report.activation_line(dry)
    q = tmp_path / "q.json"
    q.write_text(json.dumps(_jobs(200, 700)))
    smalln.plan(modes.Resolution(mode="fast", line=modes.LINES["LSTAR2A"], tree=os.environ["MODEL_OPT"]), str(q))
    stack._APPLIED.clear()
    stack._REPORT = None
    dry = stack.activate("fast", dry_run=True)
    assert (
        "arm_u" in dry["levers_planned"]
        and dry["levers_gated_off"] == {"chunk_lift": "above_gate:unknown/1024"}
        and dry["small_input_floor"]["case"] == "mixed"
    )
    assert " floor=" not in report.activation_line(dry) and all(
        "below_gate" not in ln for ln in report.lever_lines(dry, stats={})
    )


def test_malformed_variable_is_not_active_by_name(fresh, clean, monkeypatch):
    monkeypatch.setenv(smalln.GATE, "small")
    dry = stack.activate("exact", dry_run=True)
    assert (
        not dry.get("active")
        and dry["reason"].startswith(
            f"{smalln.GATE} must be a non-negative integer (residue tokens, or 0 to enable optimizations at "
            "every size), got: 'small'"
        )
        and "line" not in dry
        and dry["levers_planned"] == []
    )
    monkeypatch.setattr(stack, "_REPORT", None)
    rep = stack.activate("fast")
    assert not rep.get("active") and os.environ.get("ODDE_SERVED_LEVERS") is None
    assert report.activation_line(rep).startswith(
        "[opendde-opt] NOT ACTIVE mode=fast reason=MODEL_OPT_SMALL_INPUT_FLOOR_TOKENS must be a non-negative integer "
        "(residue tokens, or 0 to enable optimizations at every size), got: 'small'"
    )
    monkeypatch.setattr(stack, "_REPORT", None)
    with pytest.raises(stack.ActivationError):
        stack.activate("fast", strict=True)
    monkeypatch.setattr(stack, "_REPORT", None)
    off = stack.activate("off", dry_run=True)
    assert smalln.GATE not in (off.get("reason") or "")

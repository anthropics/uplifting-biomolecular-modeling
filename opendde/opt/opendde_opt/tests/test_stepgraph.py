"""CPU tests for `stepgraph`, which replays diffusion sampler steps as CUDA graphs.

An eager stub replaces the graph cache, so graph launch is not tested.
"""

import os
import sys

import pytest

from opendde_opt import modes, ran, registry, stepgraph

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope="module", autouse=True)
def _upstream_modules_leave_with_this_module():
    """Drop upstream modules imported here so later tests don't find them unwrapped."""
    import sys

    before = {k for k in sys.modules if k.split(".")[0] == "opendde"}
    yield
    for k in [k for k in sys.modules if k.split(".")[0] == "opendde" and k not in before]:
        del sys.modules[k]
    for k in [k for k in sys.modules if k.rsplit(".", 1)[-1] == "_tiny_sampler"]:
        del sys.modules[k]


@pytest.fixture
def clean(monkeypatch):
    for k in list(os.environ):
        if k.startswith("ODDE_STEPGRAPH_"):
            monkeypatch.delenv(k, raising=False)
    stepgraph._reset()
    yield
    stepgraph._reset()


def _toks(*counts):
    return {f"item{i}": {"residue_tokens": c, "ligands_uncounted": 0} for i, c in enumerate(counts)}


def test_the_lever_rides_exact_fast_and_resident_big_and_is_tabled(clean):
    assert "stepgraph" in modes.LINES["S1"].levers and "stepgraph" in modes.LINES["LSTAR2A"].levers
    assert "stepgraph" not in modes.LINES["BIG_TP"].levers
    assert "stepgraph" not in modes.LINES["BIG_F"].levers
    assert "stepgraph" in modes.BIG_KIT_ROWS_OFF["pair_offload"]
    lv = registry.LEVERS["stepgraph"]
    assert (
        lv.tier == "exact" and lv.switch == "-" and lv.file == "opendde_opt/stepgraph.py" and lv.kit == registry.HOUSE
    )
    assert (
        registry.PIN_STATUS["stepgraph"][0] == "tested"
        and "stepgraph" in ran.COUNTERS
        and modes.LEVER_SWITCHES["stepgraph"] == ()
    )
    for k in (
        "ODDE_STEPGRAPH_MAX_TOKENS",
        "ODDE_STEPGRAPH_MIN_TOKENS",
        "ODDE_STEPGRAPH_RTOL",
        "ODDE_STEPGRAPH_MEMFRAC",
    ):
        assert k in registry.KNOBS, k
    assert not [
        k
        for k in registry.KNOBS
        if k in ("ODDE_STEPGRAPH_BACKEND", "ODDE_STEPGRAPH_POISON", "ODDE_STEPGRAPH_CAPTURE_MODE")
    ]


def test_gate_policy_and_words(clean, monkeypatch):
    s1 = modes.LINES["S1"]
    assert stepgraph.policy(None)["within"] is True and stepgraph.compose(s1) is s1 and stepgraph.gated_off(s1) == {}
    monkeypatch.setenv("ODDE_STEPGRAPH_MAX_TOKENS", "800")
    monkeypatch.setenv("ODDE_STEPGRAPH_MIN_TOKENS", "100")
    assert stepgraph.gate() == (100, 800)
    stepgraph._PLAN["plan"] = stepgraph.policy(_toks(400, 640))
    assert stepgraph.word() is None and stepgraph.compose(s1) is s1
    stepgraph._PLAN["plan"] = stepgraph.policy(_toks(400, 1200))
    out = stepgraph.compose(s1)
    assert (
        "stepgraph" not in out.levers
        and stepgraph.word() == "above_gate:1200/800"
        and stepgraph.gated_off(out) == {"stepgraph": "above_gate:1200/800"}
    )
    stepgraph._PLAN["plan"] = stepgraph.policy(_toks(60))
    assert stepgraph.word() == "below_gate:60/100" and "stepgraph" not in stepgraph.compose(s1).levers
    monkeypatch.setenv("ODDE_STEPGRAPH_MAX_TOKENS", "junk")
    assert stepgraph.gate() == (100, stepgraph.GATE_MAX)


def test_an_offload_line_composes_the_lever_out_by_name(clean):
    resident = modes.big_line("BIG_F", ("sample_chunk",))
    assert "stepgraph" in resident.levers and "stepgraph" not in modes.BIG_DROP
    assert "stepgraph" not in modes.LINES["BIG_F"].levers and "stepgraph" not in modes.LINES["BIG_TP"].levers
    hacked = modes.Line(
        resident.name, resident.hook, resident.path_order, {**resident.exports, "ODDE_OFFLOAD": "all"}, resident.unset,
        resident.levers, resident.tier, resident.note,
        allocator=resident.allocator,
    )
    assert stepgraph.word(hacked) == "offload_line" and "stepgraph" not in stepgraph.compose(hacked).levers


def test_resolution_words(clean, monkeypatch):
    from opendde_opt import stack
    from opendde_opt.tests.test_activation import fresh  # noqa: F401

    monkeypatch.setenv("ODDE_STEPGRAPH_MAX_TOKENS", "500")
    stepgraph._PLAN["plan"] = stepgraph.policy(_toks(612))
    res = modes.resolve("exact", "/no/tree", {})
    assert "stepgraph" not in res.line.levers and "chunk_lift" not in res.line.levers


def test_fallback_words(clean):
    assert stepgraph.fallbacks(["chunk_lift"]) == []
    assert stepgraph.fallbacks(["stepgraph"]) == []
    stepgraph.STATS["refused"]["inplace_safe_false_mutates_cached_p_lm"] = 2
    assert stepgraph.fallbacks(["stepgraph"]) == [] and stepgraph.asides() == {
        "inplace_safe_false_mutates_cached_p_lm": 2
    }
    stepgraph.STATS["refused"]["layernorm_not_capture_safe"] = 1
    assert stepgraph.fallbacks(["stepgraph"]) == ["stepgraph:refused:layernorm_not_capture_safe(x1)"]
    stepgraph.STATS["disabled"] = "capture_failed:x"
    assert stepgraph.fallbacks(["stepgraph"])[0] == "stepgraph:disabled:capture_failed:x"


def _upstream():
    torch = pytest.importorskip("torch")
    pytest.importorskip("opendde.model.modules.diffusion")
    sys.path.insert(0, HERE)
    import _tiny_sampler

    torch.set_num_threads(4)
    return torch, _tiny_sampler


@pytest.fixture
def sg(clean, monkeypatch):
    torch, tiny = _upstream()
    from opendde_opt.tests import _eagercache as EC

    monkeypatch.setattr(stepgraph, "_make_cache", lambda det: EC.EagerTestCache(stepgraph.LEVER, warmup=1))
    monkeypatch.setattr(stepgraph, "_device_refusal", lambda x: None)
    import opendde.model.opendde as OM

    orig = OM.sample_diffusion
    inner = getattr(orig, "_orig", None)
    if inner is not None:
        orig = inner
    OM.sample_diffusion = stepgraph.make_wrapper(orig)
    yield torch, tiny
    OM.sample_diffusion = orig
    stepgraph.remove()


def test_bitwise_vs_stock_4steps_2samples(sg):
    torch, tiny = sg
    import opendde.model.opendde as OM

    b = tiny.build()
    wrapped = OM.sample_diffusion
    OM.sample_diffusion = wrapped._orig
    ref = tiny.run_sampler(b, n_step=4, n_sample=2)
    OM.sample_diffusion = wrapped
    out = tiny.run_sampler(b, n_step=4, n_sample=2)
    c = stepgraph.kit_stats()
    assert torch.equal(out, ref), float((out - ref).abs().max())
    assert (
        c["denoiser_calls"] == 4
        and c["eager_head"] == 1
        and c["captures"] == 1
        and c["replays"] == 2
        and c["recaptures"] == 0
    ), c
    assert c["tol_checks"] == 1 and c["tol_max_rel"] == 0.0 and not c["refused"] and c["poison_probe"] == "pass", c
    assert ran.count("stepgraph") == 2
    out2 = tiny.run_sampler(b, n_step=4, n_sample=2)
    c2 = stepgraph.kit_stats()
    assert torch.equal(out2, ref) and c2["captures"] == 2 and c2["recaptures"] == 1 and c2["replays"] == 4, c2


def test_sample_chunks_share_one_capture_and_ragged_tail_gets_its_own(sg):
    torch, tiny = sg
    import opendde.model.opendde as OM

    b = tiny.build(seed=5)
    wrapped = OM.sample_diffusion
    OM.sample_diffusion = wrapped._orig
    ref = tiny.run_sampler(b, n_step=5, n_sample=3, chunk=2)
    OM.sample_diffusion = wrapped
    out = tiny.run_sampler(b, n_step=5, n_sample=3, chunk=2)
    c = stepgraph.kit_stats()
    assert torch.equal(out, ref)
    assert c["denoiser_calls"] == 10 and c["eager_head"] == 1 and c["captures"] == 2, c
    assert c["replays"] == 10 - 1 - 2, c


def test_refuses_by_name_and_stays_stock(sg, monkeypatch):
    torch, tiny = sg
    import opendde.model.opendde as OM

    b = tiny.build()
    wrapped = OM.sample_diffusion
    OM.sample_diffusion = wrapped._orig
    ref = tiny.run_sampler(b)
    OM.sample_diffusion = wrapped
    for var, val, word in (
        ("ODDE_OFFLOAD", "all", "offload_unit_active"),
        ("DIT_HOIST_CROSSCHECK", "3", "dit_hoist_crosscheck_set"),
    ):
        stepgraph._reset()
        monkeypatch.setenv(var, val)
        out = tiny.run_sampler(b)
        c = stepgraph.kit_stats()
        assert torch.equal(out, ref) and c["replays"] == 0 and word in c["aside"] and not c["refused"], c
        assert stepgraph.fallbacks(["stepgraph"]) == [] and stepgraph.aside_reason() == f"aside:{word}"
        monkeypatch.delenv(var)
    stepgraph._reset()
    # With inplace_safe=False, upstream mutates the cached p_lm, so `b` can't be reused.
    tiny.run_sampler(b, inplace_safe=False)
    c = stepgraph.kit_stats()
    assert "inplace_safe_false_mutates_cached_p_lm" in c["aside"] and c["replays"] == 0, c


def test_grad_mode_stands_aside(sg):
    torch, tiny = sg
    b = tiny.build()
    import opendde.model.opendde as OM

    OM.sample_diffusion(**tiny.sampler_kwargs(b, inplace_safe=True))
    c = stepgraph.kit_stats()
    assert c["replays"] == 0 and "autograd_on" in c["aside"], c


def test_with_the_kits_dit_hoist_bitwise(sg, monkeypatch):
    torch, tiny = sg
    import opendde.model.opendde as OM

    p = tiny.kit_paths()
    monkeypatch.syspath_prepend(p["ditfast"])
    try:
        import odde_addon
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"kit DITFAST optimization not importable: {e!r}")
    b = tiny.build(seed=11)
    wrapped = OM.sample_diffusion
    OM.sample_diffusion = wrapped._orig
    ref = tiny.run_sampler(b, n_step=6, n_sample=2)
    OM.sample_diffusion = wrapped
    odde_addon.install(b["model"], ["dit_hoist", "dit_align"])
    try:
        stepgraph._reset()
        out = tiny.run_sampler(b, n_step=6, n_sample=2)
        c = stepgraph.kit_stats()
        assert torch.equal(out, ref), float((out - ref).abs().max())
        assert c["eager_head"] == 1 and c["captures"] == 1 and c["replays"] == 4 and c["poison_probe"] == "pass", c
        assert odde_addon.STATS["records"] > 0 and odde_addon.STATS["hits"] > 0
    finally:
        odde_addon.remove(b["model"])


def test_segment_sum_is_bitwise_the_deterministic_scatter_add(sg):
    torch, tiny = sg
    import itertools

    g = torch.Generator().manual_seed(0)
    for dtype, d, lead, n_token, shuffled in itertools.product(
        (torch.float32, torch.bfloat16), (8, 128), ((3,), (1, 2), ()), (12, 40), (False, True)
    ):
        counts = torch.randint(1, 9, (n_token,), generator=g)
        idx = torch.repeat_interleave(torch.arange(n_token), counts)
        if shuffled:
            idx = idx[torch.randperm(idx.numel(), generator=g)]
        seg = stepgraph.segment_table(idx, n_token)
        assert seg is not None
        src = (torch.randn(*lead, idx.numel(), d, generator=g) * 3).to(dtype)
        index = idx.view(*([1] * len(lead)), -1, 1).expand_as(src)
        ref = torch.zeros(*lead, n_token, d, dtype=dtype).scatter_add_(-2, index, src)
        out = stepgraph.segment_sum(src, seg[0], seg[1], seg[2])
        assert torch.equal(ref, out), (dtype, d, lead, n_token)
    assert stepgraph.segment_table(torch.tensor([0, 0, 3]), 3) is None


def test_deterministic_recipe_routes_the_atom_sum_and_stays_bitwise(sg):
    torch, tiny = sg
    import opendde.model.opendde as OM
    import opendde.utils.scatter_utils as SU

    b = tiny.build()
    wrapped = OM.sample_diffusion
    OM.sample_diffusion = wrapped._orig
    ref = tiny.run_sampler(b, n_step=4, n_sample=2)
    OM.sample_diffusion = wrapped
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        out = tiny.run_sampler(b, n_step=4, n_sample=2)
        st = stepgraph.kit_stats()
        assert (
            st["det"] is True
            and st["segsum_calls"] > 0
            and st["captures"] == 1
            and st["replays"] == 2
            and not st["refused"]
        ), st
        assert SU.scatter_sum is stepgraph._scatter_sum_routed
        assert torch.equal(out, ref)
    finally:
        torch.use_deterministic_algorithms(prev)
    stepgraph.remove()
    assert SU.scatter_sum is not stepgraph._scatter_sum_routed


def test_by_design_step_asides_are_inert_not_fallbacks(clean):
    from opendde_opt import report

    stepgraph._refuse("guidance_enabled")
    stepgraph._refuse("guidance_enabled")
    stepgraph._refuse("memory_est_1MiB_over_0.5_of_free_2MiB")
    assert stepgraph.fallbacks(("stepgraph",)) == []
    assert stepgraph.asides() == {"guidance_enabled": 2, "memory_est_1MiB_over_0.5_of_free_2MiB": 1}
    assert stepgraph.aside_reason() == "aside:guidance_enabled+1_more"
    rep = {
        "active": True,
        "levers_planned": ["stepgraph"],
        "levers": ["stepgraph"],
        "levers_applied": [],
        "levers_inert": ["stepgraph"],
        "levers_inert_reasons": {"stepgraph": stepgraph.aside_reason()},
    }
    assert report.lever_state("stepgraph", rep) == ("off", "aside:guidance_enabled+1_more")
    STATS = stepgraph.STATS
    STATS["replays"] = 5
    assert stepgraph.aside_reason() is None and stepgraph.kit_stats()["aside"]["guidance_enabled"] == 2
    STATS["replays"] = 0
    stepgraph._refuse("capture_failed_or_not_bit_exact")
    assert (
        stepgraph.fallbacks(("stepgraph",)) == ["stepgraph:refused:capture_failed_or_not_bit_exact(x1)"]
        and stepgraph.aside_reason() is None
    )
    assert stepgraph.kit_stats()["refused"] == {"capture_failed_or_not_bit_exact": 1}


def test_leaving_lnstream_out_sheds_stepgraph_by_name(clean):
    from opendde_opt import ablate

    s1 = modes.LINES["S1"]
    out = ablate.compose(s1, {ablate.ENV: "lnstream"})
    assert "lnstream" not in out.levers and "stepgraph" not in out.levers
    assert ablate.dropped() == ("lnstream", "stepgraph")
    ablate._reset()


def test_the_sm80_row_caps_the_step_graph_at_1024_tokens_by_name(clean, monkeypatch):
    """Check that sm_80 disables the step graph above 1,024 residue tokens."""
    from opendde_opt import report, stack

    fast = modes.LINES["LSTAR2A"]
    assert "stepgraph" in fast.levers
    monkeypatch.setattr(stepgraph, "_card_sm", lambda: "80")
    assert stepgraph.card_row() == (1024, "sm80_replay_not_bit_exact", "80")
    stepgraph._PLAN["plan"] = stepgraph.policy(_toks(800, 780))
    assert stepgraph._PLAN["plan"]["within"] is True and stepgraph.word() is None and stepgraph.compose(fast) is fast
    stepgraph._PLAN["plan"] = stepgraph.policy(_toks(1400))
    assert stepgraph._PLAN["plan"]["case"] == "card_above", stepgraph._PLAN["plan"]
    assert stepgraph.word() == "card_gate:sm80_replay_not_bit_exact_above:1024"
    out = stepgraph.compose(fast)
    assert "stepgraph" not in out.levers and stepgraph.gated_off(out) == {
        "stepgraph": "card_gate:sm80_replay_not_bit_exact_above:1024"
    }
    rep = {
        "active": True,
        "mode": "fast",
        "levers_planned": list(out.levers),
        "levers": list(out.levers),
        "levers_applied": [],
        "levers_gated_off": stepgraph.gated_off(out),
    }
    assert report.lever_state("stepgraph", rep) == ("off", "card_gate:sm80_replay_not_bit_exact_above:1024")
    stepgraph._PLAN["plan"] = stepgraph.policy(_toks(1024))
    assert stepgraph.word() is None
    res = modes.resolve("fast", "/no/tree", {})
    stepgraph._PLAN["plan"] = stepgraph.policy(_toks(1400))
    res = modes.resolve("fast", "/no/tree", {})
    assert "stepgraph" not in res.line.levers
    monkeypatch.setattr(stepgraph, "_card_sm", lambda: "90")
    assert stepgraph.card_row() is None
    stepgraph._PLAN["plan"] = stepgraph.policy(_toks(1400))
    assert (
        stepgraph.word() is None
        and stepgraph.compose(fast) is fast
        and "stepgraph" in modes.resolve("fast", "/no/tree", {}).line.levers
    )
    monkeypatch.setattr(stepgraph, "_card_sm", lambda: None)
    stepgraph._PLAN["plan"] = stepgraph.policy(_toks(1400))
    assert stepgraph.word() is None
    monkeypatch.undo()
    stepgraph._reset()
    gi = stack.gpu_info()
    assert stepgraph.card_row() is None or gi.get("sm") in stepgraph.CARD_ROWS


STAGE1_MSG = (
    f"refused ({stepgraph.CAPTURE_CHECK_KIND}): replay differs from the eager result on the capture inputs "
    "({'max_abs_diff': 0.0217, 'held_max_abs_diff': None, 'stage': 'verify1'}). A kernel in the callable is not "
    "capture-safe or reads memory produced outside the graph"
)


def test_a_capture_check_mismatch_is_a_named_step_aside_to_the_eager_sampler(clean):
    from opendde_opt import report

    word = stepgraph.note_cache_disabled(STAGE1_MSG)
    assert word == "verify_mismatch_verify1_maxabs_2.170e-02", word
    S = stepgraph.STATS
    assert S["verify_aside"] == word and S["refused"] == {word: 1} and S["failures"] == 0 and S["disabled"] is None
    assert stepgraph.fallbacks(("stepgraph",)) == [] and stepgraph.asides() == {word: 1}
    assert stepgraph.aside_reason() == f"aside:{word}"
    stepgraph._refuse("guidance_enabled")
    stepgraph._refuse("guidance_enabled")
    assert stepgraph.aside_reason() == f"aside:{word}"
    rep = {
        "active": True,
        "levers_planned": ["stepgraph"],
        "levers": ["stepgraph"],
        "levers_applied": [],
        "levers_inert": ["stepgraph"],
        "levers_inert_reasons": {"stepgraph": stepgraph.aside_reason()},
    }
    assert report.lever_state("stepgraph", rep) == ("off", f"aside:{word}")
    ev = report.lever_evidence("stepgraph", {"stepgraph": stepgraph.kit_stats()})
    assert ev.get("disabled") is None and word in (ev.get("aside") or ""), ev
    S["replays"] = 199
    assert stepgraph.aside_reason() is None and stepgraph.fallbacks(("stepgraph",)) == []
    stepgraph._reset()
    assert (
        stepgraph.note_cache_disabled(STAGE1_MSG.replace("verify1", "verify2"))
        == "verify_mismatch_verify2_maxabs_2.170e-02"
    )
    stepgraph._reset()
    assert (
        stepgraph.note_cache_disabled(f"refused ({stepgraph.CAPTURE_CHECK_KIND}): replay differs from the eager result")
        == "verify_mismatch_capture_maxabs_unknown"
    )
    assert stepgraph.fallbacks(("stepgraph",)) == []


def test_a_failure_after_a_replayed_graph_was_used_stays_partial(clean):
    word = stepgraph.note_cache_disabled(
        "capture failed: CUDA error: an illegal memory access was encountered; recovery={'healthy': True}"
    )
    assert word == "capture_failed_or_not_bit_exact"
    assert (
        stepgraph.STATS["disabled"].startswith("capture_failed:capture failed: CUDA error")
        and stepgraph.STATS["failures"] == 1
    )
    assert (
        stepgraph.fallbacks(("stepgraph",))[0].startswith("stepgraph:disabled:capture_failed:")
        and stepgraph.aside_reason() is None
    )
    stepgraph._reset()
    stepgraph.STATS["disabled"] = "poison_probe_failed"
    stepgraph._refuse("poison_probe_failed")
    stepgraph.STATS["replays"] = 3
    assert (
        stepgraph.fallbacks(("stepgraph",))
        == ["stepgraph:disabled:poison_probe_failed", "stepgraph:refused:poison_probe_failed(x1)"]
        and stepgraph.aside_reason() is None
    )
    stepgraph._reset()
    stepgraph.STATS["disabled"] = "nonfinite_coordinates_after_replay"
    assert stepgraph.fallbacks(("stepgraph",)) == ["stepgraph:disabled:nonfinite_coordinates_after_replay"]

"""CPU tests for the Transition kernel dispatch in `pf`."""

import pytest

opt_core = pytest.importorskip("opt_core")
from opt_core.kernels import transition as TR  # noqa: E402
from rosettafold3_opt import pf, report  # noqa: E402

H100 = "H100:torch2.13.0+cu130/3.7.1"
A100 = "A100:torch2.13.0+cu130/3.7.1"


def setup_function(_):
    pf._DECISIONS.clear()
    pf.CENSUS.clear()
    pf.STATE.update({"on": False, "serve": (), "routes": {}, "rows": {}, "reason": None})


def test_the_lever_asks_the_exact_tier_word_and_serves_the_vouched_row():
    """Check which Transition shapes use the kernel on H100 and A100."""
    assert pf.WORD == "exact" and pf.PROVIDER == "opt_core.kernels.transition"
    assert pf.decide(TR, 128, 512, 400, 400 * 400, "9.0", H100) == (True, "served:128x512", "v1")
    assert pf.decide(TR, 128, 512, 1200, 1200 * 1200, "9.0", H100) == (True, "served:128x512", "v1")
    assert pf.decide(TR, 128, 256, 400, 400 * 400, "9.0", H100) == (True, "served:128x256", "v1")
    serve, word, row = pf.decide(TR, 128, 512, 199, 199 * 199, "9.0", H100)
    assert (serve, row) == (False, "torch_swiglu") and word == "route:128x512:stock:torch_swiglu"
    assert pf.decide(TR, 128, 512, 199, 199 * 199, "8.0", A100) == (True, "served:128x512", "v1")
    serve, word, row = pf.decide(TR, 128, 512, 20, 400, "8.0", A100)
    assert not serve and word.startswith("route:128x512:exact_vouch_below_64_tokens")
    assert pf.decide(TR, 384, 1536, 400, 400, "9.0", H100, "single")[1].startswith("route:384x1536:stock:")
    assert (
        pf.family_of(TR, (400, 400, 128), 128, 512) == "pair"
        and pf.family_of(TR, (1, 400, 400, 128), 128, 256) == "pair"
    )
    assert (
        pf.family_of(TR, (1, 400, 384), 384, 1536) == "single"
        and pf.family_of(TR, (400, 384), 384, 768) == "single"
        and pf.family_of(TR, (5, 400, 384), 384, 768) == "single"
    )
    assert pf.family_of(TR, (16, 400, 64), 64, 256) == "pair" and pf.family_of(TR, (2, 400, 400, 64), 64, 256) == "pair"
    assert pf.family_of(TR, (3, 400, 128), 128, 512) == "pair"
    assert pf.decide(TR, 64, 256, 400, 400 * 400, "9.0", H100)[:2] == (False, "route:64x256:stock:torch_swiglu")
    serve, word, _ = pf.decide(TR, 384, 768, 400, 400, "9.0", H100, "single")
    assert not serve and word.startswith("route:384x768:stock:")
    serve, word, _ = pf.decide(TR, 384, 768, 400, 400 * 400, "9.0", H100, "pair")
    assert not serve and word.startswith("route:384x768:no_cell")


def test_no_exactness_table_in_the_kit():
    for name in (
        "CARD_ROWS",
        "row_floor",
        "stock_keys",
        "serve_set",
        "launch_decision",
        "LAUNCH_VARIANTS",
        "floor_route",
    ):
        assert not hasattr(pf, name), name


def test_census_problems_and_the_named_routed_state():
    pf.STATE.update({"on": True, "serve": ("128x512",), "routes": {}, "rows": {"128x512": "v1"}})
    pf.CENSUS.update(
        {"served:128x512": 300, "route:384x1536:stock:torch_swiglu": 232, "route:128x512:stock:torch_swiglu": 4}
    )
    c = pf.census()
    assert (
        (c["calls"], c["served"], c["routed"], c["fallback"]) == (536, 300, 236, 0)
        and pf.problems() == []
        and not pf.routed_by_name()
    )
    d = pf.describe()
    assert (
        d["ok"]
        and d["construction"] == "kernels.transition(word=exact,x_ln=given)"
        and d["rows"] == {"128x512": "v1"}
        and "below_floor" not in d
    )
    assert ("word", "exact") in pf.lever_evidence() and ("rows", "128x512:v1") in pf.lever_evidence()
    # Small input: every call runs upstream.
    pf.CENSUS.clear()
    pf.CENSUS.update({"route:128x512:stock:torch_swiglu": 40, "route:384x1536:stock:torch_swiglu": 20})
    assert pf.problems() == [] and pf.routed_by_name() and pf.describe()["below_floor"] is True and pf.describe()["ok"]
    pf.CENSUS.update({"fallback:128x512:v1:some_refusal": 1})
    assert pf.problems() and "fallback:128x512:v1:some_refusal=1" in pf.problems()[0] and not pf.describe()["ok"]
    pf.CENSUS.clear()
    assert pf.problems() == ["xtr was enabled but no Transition call reached it in this process"]


def test_a_cuda_less_helper_process_is_a_named_no_op(monkeypatch):
    import types, sys

    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    d = pf.enable()
    assert d["on"] is False and d["reason"] == pf.CPU_PROCESS and pf.problems() == []


def test_ttr_keys_leave_the_addons_widths_to_it_by_name(monkeypatch):
    import sys, types

    adp = types.ModuleType(pf.TTR_ADAPTER)
    adp.CFG2 = {"transition": "triton"}
    monkeypatch.setitem(sys.modules, pf.TTR_ADAPTER, adp)

    def prev(self, X):
        return X

    prev.__module__ = pf.TTR_ADAPTER
    assert pf.ttr_keys(prev) == ("128x512", "128x256", "64x256", "64x128")
    adp.CFG2["transition"] = "stock"
    assert pf.ttr_keys(prev) == ()

    def other(self, X):
        return X

    assert pf.ttr_keys(other) == ()


def test_the_exit_tallys_transition_size_words():
    assert report.ttr_size_decline("fallback:M<4096") and report.ttr_size_decline(
        "fallback:N<=20:exact_vouch_below_64_tokens_on_A100"
    )
    assert report.ttr_size_decline("fallback:C=384,HID=1536") and not report.ttr_size_decline(
        "fallback:cpu/no-autocast"
    )

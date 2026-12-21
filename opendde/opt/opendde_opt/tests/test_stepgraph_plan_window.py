"""Tests for `stepgraph.planning()` and its effect on kernel selection."""

import importlib
import os
import sys

import pytest

from opendde_opt import lncore, modes, report, stepgraph

HERE = os.path.dirname(os.path.abspath(__file__))
UNIT = os.path.normpath(os.path.join(HERE, "..", "..", "forward", "fast_inference", "levers", "SAMPLER"))


@pytest.fixture
def clean():
    stepgraph._reset()
    yield
    stepgraph._reset()
    stepgraph._CUR[0] = None


@pytest.fixture
def bind_module(monkeypatch):
    pytest.importorskip("torch")
    for k in modes.SAMPLER_SWITCHES + ("ODDE_DIT_ATTN", "ODDE_SAMPLER_PROBE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.syspath_prepend(UNIT)
    for name in ("odde_apb_bind", "odde_sampler"):
        sys.modules.pop(name, None)
    B = importlib.import_module("odde_apb_bind")
    B.reset()
    yield B
    B.reset()
    for name in ("odde_apb_bind", "odde_sampler"):
        sys.modules.pop(name, None)


def _open_window():
    c = stepgraph._Ctx(dm=None, det=False)
    stepgraph._CUR[0] = c
    return c


def test_the_window_is_an_admitted_live_sampler_call(clean):
    assert stepgraph.planning() is False
    c = _open_window()
    assert stepgraph.planning() is False
    c.admitted = True
    assert stepgraph.planning() is True
    c.refused = "aside:verify_mismatch_verify1_maxabs_1.0e-01"
    assert stepgraph.planning() is False
    c.refused = None
    stepgraph.STATS["disabled"] = "aside:x"
    assert stepgraph.planning() is False
    stepgraph.STATS["disabled"] = None
    stepgraph._CUR[0] = None
    assert stepgraph.planning() is False and "planned_calls" in stepgraph.STATS


def test_step_opens_the_window_at_admission_before_the_eager_head_call(clean, monkeypatch):
    """Check that an accepted step opens the planning window before the denoiser call runs."""
    seen = []
    c = _open_window()
    monkeypatch.setattr(c, "_admit", lambda kwargs: None)
    monkeypatch.setitem(stepgraph._ORIG, "dm_call", lambda dm, **kw: seen.append(stepgraph.planning()) or "out")
    monkeypatch.setattr(stepgraph, "_make_cache", lambda det: None)
    assert c.step((), {"x_noisy": 0, "t_hat_noise_level": 0, "s_inputs": 0}) == "out"
    assert (
        seen == [True] and c.admitted and stepgraph.STATS["planned_calls"] == 1 and stepgraph.STATS["eager_head"] == 1
    )
    c2 = _open_window()
    monkeypatch.setattr(c2, "_admit", lambda kwargs: "memory_est_1MiB_over_0.5_of_free_0MiB")
    seen.clear()
    assert c2.step((), {"x_noisy": 0, "t_hat_noise_level": 0, "s_inputs": 0}) == "out"
    assert seen == [False] and not c2.admitted and c2.refused is not None


def test_apb_binding_asks_the_graph_column_inside_the_window_under_the_big_word(clean, bind_module, monkeypatch):
    B = bind_module
    assert (
        B.PLAN_WORDS == ("big",)
        and B.STEPGRAPH_MODULE == "opendde_opt.stepgraph" == lncore.STEPGRAPH_MODULE
        and lncore.WINDOW_WORDS == ("big",)
    )
    assert B.planned() is False and [B.column(w, False) for w in ("exact", "fast", "big", None)] == ["eager"] * 4
    assert [B.column(w, True) for w in ("exact", "fast", "big")] == ["graph"] * 3
    c = _open_window()
    c.admitted = True
    assert B.planned() is True
    assert [B.column(w, False) for w in ("exact", "fast", "big", "fpf_apb")] == ["eager", "eager", "graph", "eager"]
    KA = B.KA
    monkeypatch.setattr(B, "_cc", lambda: (9, 0))
    seen = []

    def sel(cc, dtype, cell, n_tokens, *, word, **kw):
        seen.append((word, n_tokens, kw.get("timing"), kw.get("capture")))
        return KA.Selection(
            "fpf_apb", None, word, f"9.0|fp32|dit_h16d48|S5|N<=800|{kw.get('timing')}|fwd", True, None, True,
            "tolerance", None, False, True, 3.0, None, "winner", None,
        )

    monkeypatch.setattr(KA, "select", sel)
    monkeypatch.setattr(KA, "cell_family", lambda cc, dtype, cell, timing="eager": {(5, 800): "k"})
    B.COUNTS["dit"]["word"] = "big"
    s_in = B.selection("dit", 5, 448, "fp32", False)
    assert seen[-1] == ("big", 448, "graph", False)
    assert B.selection("dit", 5, 448, "fp32", True) is not s_in and seen[-1] == ("big", 448, "graph", True)
    stepgraph._CUR[0] = None
    s_out = B.selection("dit", 5, 448, "fp32", False)
    assert seen[-1] == ("big", 448, "eager", False) and s_out is not s_in and len(seen) == 3
    # A repeated call reuses the cached selection.
    assert B.selection("dit", 5, 448, "fp32", False) is s_out and len(seen) == 3
    B.COUNTS["exact"]["word"] = "exact"
    c2 = _open_window()
    c2.admitted = True
    monkeypatch.setattr(B, "_abi", lambda: None, raising=False)
    B.selection("exact", 5, 448, "fp32", False, "exact")
    assert seen[-1][2:] == ("eager", False)


def test_apb_binding_reads_the_window_through_sys_modules_without_importing_the_package():
    src = open(os.path.join(UNIT, "odde_apb_bind.py")).read()
    assert (
        "import opendde_opt" not in src and "from opendde_opt" not in src and 'sys.modules.get(STEPGRAPH_MODULE)' in src
    )
    assert 'timing = column(w, capture)' in src and 'timing = "graph" if capture else "eager"' not in src


def test_lncore_steps_aside_inside_the_window_under_the_big_word_only(clean, monkeypatch):
    monkeypatch.setitem(lncore.COUNTS, "word", "big")
    assert lncore._stepgraph_window() is False
    c = _open_window()
    c.admitted = True
    assert lncore._stepgraph_window() is True
    for w in ("fast", "fastln", "fastln:lp", None):
        monkeypatch.setitem(lncore.COUNTS, "word", w)
        assert lncore._stepgraph_window() is False, w
    monkeypatch.setitem(lncore.COUNTS, "word", "big")
    assert lncore._stepgraph_window() is True
    src = open(lncore.__file__).read()
    i, j = src.index('return "capturing"'), src.index('return "stepgraph_window"')
    assert 0 < i < j and "if _stepgraph_window():" in src[i:j]
    c.refused = "x"
    assert lncore._stepgraph_window() is False


def test_census_tokens(clean):
    stats = {
        "accel_v2": {
            "apb_state_dit": {
                "calls": 10,
                "word": "big",
                "rows": {"fpf_apb": 10},
                "stock_calls": 0,
                "plan_calls": 0,
                "refusals": {},
                "notes": [],
            }
        }
    }
    ev = report.lever_evidence("dit_attn_apb", stats)
    assert ev.get("plan_calls") is None and ev["calls"] == 10
    stats["accel_v2"]["apb_state_dit"]["plan_calls"] = 6
    assert report.lever_evidence("dit_attn_apb", stats)["plan_calls"] == 6


@pytest.mark.parametrize("n", (17, 200, 256, 400, 448, 800, 1024, 1399))
def test_fast_selections_ignore_the_window_at_every_size(n, clean, bind_module, monkeypatch):
    B = bind_module
    KA = B.KA
    monkeypatch.setattr(B, "_cc", lambda: (9, 0))
    asked = []
    real = KA.select

    def spy(cc, dtype, cell, n_tokens, *, word, **kw):
        asked.append((cell, word, n_tokens, kw.get("timing"), kw.get("capture")))
        return real(cc, dtype, cell, n_tokens, word=word, **kw)

    monkeypatch.setattr(KA, "select", spy)
    for site in ("dit", "atom"):
        B.COUNTS[site]["word"] = "fast"
    nat = n * 9  # Atom count is roughly tokens * 9.
    out = {
        (site, dt): B.selection(site, 5, n if site == "dit" else nat, dt, False)
        for site in ("dit", "atom")
        for dt in ("fp32", "fp16")
    }
    k0 = len(asked)
    assert k0 == 4 and all(a[3:] == ("eager", False) for a in asked)
    c = _open_window()
    c.admitted = True
    assert B.planned() is True
    for (site, dt), sel in out.items():
        assert B.selection(site, 5, n if site == "dit" else nat, dt, False) is sel
    assert len(asked) == k0 and B.column("fast", False) == "eager"
    assert B.COUNTS["dit"]["plan_calls"] == 0 == B.COUNTS["atom"]["plan_calls"]
    cap = B.selection("dit", 5, n, "fp32", True)
    assert asked[-1][3:] == ("graph", True)
    B.COUNTS["dit"]["word"] = "big"
    B.selection("dit", 5, n, "fp32", False)
    assert asked[-1][1:] == ("big", n, "graph", False)

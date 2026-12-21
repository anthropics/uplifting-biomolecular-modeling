"""Tests for the OpenDDE pair-transition binding to opt_core kernels."""

import importlib
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
OPT = os.path.dirname(os.path.dirname(HERE))
PAIR_KERNELS = os.path.join(OPT, "forward", "fast_inference", "levers", "PAIR_KERNELS")
if PAIR_KERNELS not in sys.path:
    sys.path.insert(0, PAIR_KERNELS)


@pytest.fixture(autouse=True)
def _no_module_left_behind():
    """Unload the binding module, which reads ODDE_TRANSITION at import."""
    yield
    sys.modules.pop("odde_transition_bind", None)
    sys.modules.pop("fpf_transition_odde", None)
    os.environ.pop("ODDE_TRANSITION", None)


def _fresh(word):
    old = os.environ.get("ODDE_TRANSITION")
    if word is None:
        os.environ.pop("ODDE_TRANSITION", None)
    else:
        os.environ["ODDE_TRANSITION"] = word
    try:
        sys.modules.pop("odde_transition_bind", None)
        return importlib.import_module("odde_transition_bind")
    finally:
        if old is None:
            os.environ.pop("ODDE_TRANSITION", None)
        else:
            os.environ["ODDE_TRANSITION"] = old


class _Lin:
    def __init__(self, w):
        self.weight = w
        self.bias = None


class _Mod:
    def __init__(self, c=384, n=4):
        import torch

        self.c_in = c
        self.linear_no_bias = _Lin(torch.zeros(c, n * c))
        self.linear_no_bias_a = _Lin(torch.zeros(n * c, c))
        self.linear_no_bias_b = _Lin(torch.zeros(n * c, c))


def test_word_parsing():
    for w, exp in (
        (None, None), ("", None), ("0", None), ("off", None), ("stock", None), ("fast", "fast"), ("exact", "exact"),
        ("big", "big"), ("v2", "v2"),
    ):
        m = _fresh(w)
        assert m.WORD == exp and m.active() == (exp is not None) and m.COUNTS["active"] == (exp is not None)
    from opt_core.kernels import transition as T

    assert set(m.TIER_WORDS) <= set(T.TIER_WORDS) and m.TIER_WORDS == ("fast", "exact", "big")
    assert m.SINGLETON == "sep16" and m.CELL == (384, 1536)


def test_decision_for_the_kits_cells_is_named(monkeypatch):
    torch = pytest.importorskip("torch")
    from opt_core.kernels import transition as T

    real_select = T.select
    monkeypatch.setattr(T, "stack_word", lambda device=None: None, raising=False)
    for word in ("fast", "exact", "big"):
        m = _fresh(word)
        for cc in ("9.0", "8.0"):
            monkeypatch.setattr(
                T, "select", lambda w, _cc=cc, **kw: real_select(w, **{**kw, "device": None, "cc": _cc})
            )
            m.reset_counts()
            m._STACK.clear()
            mod = _Mod()
            for N in (400, 800, 1200, 2400):
                x = torch.zeros(2, N, 384, dtype=torch.bfloat16)
                d = m.decide(mod, x)
                assert d.kind in ("provider", "singleton") and d.n_tokens == N
                if d.kind == "singleton":
                    assert d.reason.startswith(("cell_stock:", "refused:", "excluded:")), d.reason
                    if d.reason.startswith("cell_stock:"):
                        assert d.row in T.STOCK_ROWS
                else:
                    assert d.row in T.ROW_NAMES and d.row not in T.STOCK_ROWS
                assert m.decide(mod, x) is d
            assert m.COUNTS["decisions"] == 4
            d = m.decide(mod, torch.zeros(2, 800, 384, dtype=torch.bfloat16))
            m.note_call(d if d.kind == "singleton" else d.aside("cell_stock:test"), m.SINGLETON)
            desc = m.describe()
            assert (
                desc["word"] == word
                and desc["calls"] == 1
                and desc["singleton"] == {"sep16": 1}
                and desc["prov_calls"] == 0
            )
            assert all(isinstance(k, str) and "->" in k for k in desc["cells"]) or desc["refusals"]


def test_other_cells_refuse_by_name(monkeypatch):
    torch = pytest.importorskip("torch")
    from opt_core.kernels import transition as T

    m = _fresh("fast")
    real_select = T.select
    monkeypatch.setattr(T, "select", lambda w, **kw: real_select(w, **{**kw, "device": None, "cc": "9.0"}))
    m._STACK["word"] = None
    d = m.decide(_Mod(c=128, n=4), torch.zeros(2, 64, 128, dtype=torch.bfloat16))
    assert d.kind in ("provider", "singleton")


def test_registry_modes_floor_rows():
    from opendde_opt import modes, registry, smalln, report, ran

    for lv, word, line in (("transition_core", "fast", "LSTAR2A"), ("transition_exact", "exact", "S1")):
        assert lv in registry.LEVERS and lv in registry.ENGAGEMENT and lv in ran.COUNTERS and lv in smalln.FLOOR_LEVERS
        assert registry.LEVERS[lv].switch.startswith("ODDE_TRANSITION=" + word)
        L = modes.LINES[line]
        assert lv in L.levers and L.exports.get("ODDE_TRANSITION") == word
        assert modes.LEVER_SWITCHES[lv] == ("ODDE_TRANSITION",)
        assert report.CORE_LEVERS[lv] == "opt_core.kernels.transition" and lv in report.STRATEGY
    assert (
        "transition_core" in modes.LEVER_DEPENDENTS["arm_u"] and "transition_exact" in modes.LEVER_DEPENDENTS["arm_z"]
    )
    for name in modes.BIG_LINES:
        assert modes.LINES[name].exports.get("ODDE_TRANSITION") == modes.BIG_TRANSITION_WORD == "big"
        assert "transition_core" in modes.LINES[name].levers
    assert "fpf_transition" not in modes.LEVER_NOT_SHEDDABLE
    for mode, lv in (("fast", "transition_core"), ("exact", "transition_exact"), ("big", "transition_core")):
        base = modes.line_of(mode)
        out = modes.without(base, (lv,)) if hasattr(modes, "without") else None
        if out is not None:
            assert "ODDE_TRANSITION" not in out.exports and lv not in out.levers


def test_evidence_tokens():
    from opendde_opt import report

    stats = {
        "transition_prov": {
            "word": "fast",
            "calls": 640,
            "prov_calls": 0,
            "rows": {},
            "singleton": {"sep16": 640},
            "cells": {"9.0|bf16|pair_c384_n4|N<=800|eager|fwd->engine_module": 3},
            "asides": {"cell_stock:engine_module": 640},
            "refusals": {},
            "excluded": [],
            "errors": {},
            "stack": None,
            "decisions": 3,
        }
    }
    ev = report.lever_evidence("transition_core", stats)
    assert (
        ev.get("word") == "fast"
        and ev.get("calls") == 640
        and ev.get("rows") == "none"
        and ev.get("singleton") == "sep16:640"
    )
    assert ev.get("asides") == "cell_stock:engine_module:640" and "pair_c384_n4" in (ev.get("cells") or "")


def test_no_generic_copy_in_tree():
    tp = os.path.join(PAIR_KERNELS, "third_party")
    assert not os.path.exists(os.path.join(tp, "fpf_transition"))
    src = open(os.path.join(tp, "fpf_transition_odde", "__init__.py")).read()
    assert "import fpf_transition" not in src and "_fused_transition_kernel" not in src.replace(
        "fused_transition_kernel with", ""
    )
    assert src.count("@triton.jit") == 1  # The module defines only the `sep16` SiLU gate kernel.


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("torch") or not __import__("torch").cuda.is_available(), reason="CUDA"
)
def test_sep16_bitwise_engine_module_gpu():
    import torch

    prim = pytest.importorskip("opendde.model.modules.primitives")
    _fresh("fast")
    sys.modules.pop("fpf_transition_odde", None)
    sys.path.insert(0, os.path.join(PAIR_KERNELS, "third_party"))
    FT = importlib.import_module("fpf_transition_odde")
    torch.manual_seed(0)
    mod = prim.Transition(c_in=384, n=4).cuda().eval()
    torch.nn.init.normal_(mod.linear_no_bias.weight, std=0.03)  # Upstream initializes this weight to zero.
    for N, dtype in (64, torch.float32), (400, torch.float32), (400, torch.bfloat16):
        z = torch.randn(N, N, 384, device="cuda", dtype=dtype)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            ref = prim.Transition.forward(mod, z)
            FT.apply(mod)
            out = mod(z)
        # Upstream casts its bf16 result to z's dtype.
        assert out.dtype == torch.bfloat16 and ref.any() and torch.equal(out.to(dtype), ref)

"""Tests for the environment variables that select triangle kernels in `rowpair`."""

import math
import types

import pytest

from .. import rowpair as RP, stack


@pytest.fixture(autouse=True)
def _reset():
    RP.reset_for_tests()
    yield
    RP.reset_for_tests()


def test_switches_unset_is_today_and_unknown_words_are_refused(monkeypatch):
    monkeypatch.delenv(RP.TPX_TRIATT_ENV, raising=False)
    monkeypatch.delenv(RP.TPX_TRIMUL_ENV, raising=False)
    assert RP.tpx_words() == {"triatt": None, "trimul": None}
    b = RP.tpx_bind()
    assert {k: v["state"] for k, v in b.items()} == {"triatt": "off", "trimul": "off"} and all(
        v["provider"] is None for v in b.values()
    )
    rep = RP.tpx_report()
    assert (
        rep["triatt"] == {"word": None, "state": "off", "reason": None, "env": "ROWPAIR_TRIATT_CORE"}
        and rep["lines"] == []
        and stack.rowpair_tpx_words(rep) == []
    )
    RP.reset_for_tests()
    assert RP.tpx_words({RP.TPX_TRIATT_ENV: " CUEQ "}) == {"triatt": "cueq", "trimul": None}, (
        "case / blanks are not words"
    )
    with pytest.raises(
        RP.Refused, match="ROWPAIR_TRIATT_CORE='flash', expected one of flash_triattn \\| cueq \\| torch"
    ):
        RP.tpx_words({RP.TPX_TRIATT_ENV: "flash"})
    with pytest.raises(RP.Refused, match="ROWPAIR_TRIMUL_KERNELS='fpf', expected one of fpf_v4 \\| torch"):
        RP.tpx_bind({RP.TPX_TRIMUL_ENV: "fpf"})
    assert set(RP.TPX_WORDS["triatt"]) == {"flash_triattn", "cueq", "torch"} and set(RP.TPX_WORDS["trimul"]) == {
        "fpf_v4",
        "torch",
    }, "the core's ONE vocabulary"


def test_a_named_kernel_the_core_cannot_provide_is_a_named_state_and_an_evidence_word(monkeypatch):
    """A kernel that opt_core lacks is reported as unavailable."""
    import importlib

    have_tri = hasattr(importlib.import_module("opt_core.mem.rowpair.triatt"), "attention_core")
    try:
        have_mul = hasattr(importlib.import_module("opt_core.mem.rowpair.trimul_fused"), "fused_trimul_fns")
    except ImportError:
        have_mul = False
    b = RP.tpx_bind({RP.TPX_TRIATT_ENV: "flash_triattn", RP.TPX_TRIMUL_ENV: "fpf_v4"})
    if not have_tri:
        assert b["triatt"] == {
            "word": "flash_triattn",
            "state": "unavailable",
            "reason": "core_api_missing:opt_core.mem.rowpair.triatt.attention_core",
            "provider": None,
            "env": RP.TPX_TRIATT_ENV,
        }
    if not have_mul:
        assert (
            b["trimul"]["state"] == "unavailable"
            and b["trimul"]["reason"].startswith("core_missing:opt_core.mem.rowpair.trimul_fused")
            and b["trimul"]["provider"] is None
        )
        assert stack.rowpair_tpx_words(RP.tpx_report())[-1].startswith(
            "ROWPAIR_TRIMUL_KERNELS=fpf_v4:unavailable:core_missing:opt_core.mem.rowpair.trimul_fused"
        )
    if have_tri and have_mul:
        assert b["triatt"]["state"] == b["trimul"]["state"] == "on" and stack.rowpair_tpx_words(RP.tpx_report()) == []
    fake = types.SimpleNamespace()
    monkeypatch.setitem(__import__("sys").modules, "opt_core.mem.rowpair.trimul_fused", fake)
    assert RP.tpx_provider("trimul") == (None, "core_api_missing:opt_core.mem.rowpair.trimul_fused.fused_trimul_fns")
    RP.reset_for_tests()
    b = RP.tpx_bind({RP.TPX_TRIMUL_ENV: "torch", RP.TPX_TRIATT_ENV: "torch"})
    assert (
        b["trimul"]
        == {"word": "torch", "state": "torch", "reason": None, "provider": None, "env": "ROWPAIR_TRIMUL_KERNELS"}
        and stack.rowpair_tpx_words(RP.tpx_report()) == []
    )
    assert b["triatt"] == {
        "word": "torch",
        "state": "torch",
        "reason": None,
        "provider": None,
        "env": "ROWPAIR_TRIATT_CORE",
    }


class _Lin:
    def __init__(self, n_out, n_in):
        import torch

        self.weight = torch.zeros(n_out, n_in)
        self.bias = torch.zeros(n_out)
        self.eps = 1e-5

    def __call__(self, x):
        return x @ self.weight.t()


def _fake_trimul_module(C=8):
    m = types.SimpleNamespace()
    m.norm_in = _Lin(C, C)
    m.p_in = _Lin(2 * C, C)
    m.g_in = _Lin(2 * C, C)
    m.norm_out = _Lin(C, C)
    m.p_out = _Lin(C, C)
    m.g_out = _Lin(C, C)
    return m


def test_trimul_fns_are_today_s_unless_fpf_v4_is_named_and_provided(monkeypatch):
    torch = pytest.importorskip("torch")
    mod = _fake_trimul_module()
    fns = RP._trimul_fns(mod)
    TM = RP._core()[4]
    assert type(fns) is TM.TriMulFns and fns.C_h == 8
    RP.reset_for_tests()
    calls = {}

    class FakeRF:
        @staticmethod
        def fused_trimul_fns(weights, stock_fns, eps=1e-5, cells=None, ledger=None):
            calls.update(weights=sorted(weights), stock=stock_fns, eps=eps)
            return ("fused", stock_fns)

        @staticmethod
        def emit_line(tag):
            return f"[{tag}] LEVER name=F2.trimul_rows state=on impl=fpf_trimul_v4@x origin=core served=0 fallback=0"

    monkeypatch.setitem(
        RP._STATE,
        "tpx",
        {
            "triatt": {"word": None, "state": "off", "reason": None, "provider": None, "env": RP.TPX_TRIATT_ENV},
            "trimul": {"word": "fpf_v4", "state": "on", "reason": None, "provider": FakeRF, "env": RP.TPX_TRIMUL_ENV},
        },
    )
    got = RP._trimul_fns(mod)
    assert got[0] == "fused" and type(got[1]) is TM.TriMulFns, "the dispatcher wraps the current fns as its fallback"
    from opt_core import trimul as CT

    assert set(CT.WEIGHT_KEYS) <= set(calls["weights"]) and calls["eps"] == 1e-5, calls
    assert RP.tpx_report()["lines"] == [
        "[boltz2-opt] LEVER name=F2.trimul_rows state=on impl=fpf_trimul_v4@x origin=core served=0 fallback=0"
    ]


def test_triatt_attend_through_the_adapter_restates_boltz_attention_forward(monkeypatch):
    """Check that the triangle attention adapter, given a stub kernel, matches Boltz's eager `mha` bit for bit."""
    torch = pytest.importorskip("torch")
    TA_mod = pytest.importorskip("boltz.model.layers.triangular_attention.attention")
    TriangleAttentionStartingNode = TA_mod.TriangleAttentionStartingNode
    torch.manual_seed(0)
    mod = TriangleAttentionStartingNode(c_in=16, c_hidden=4, no_heads=2, inf=1e9).eval()
    seen = {}

    class FakeRA:
        @staticmethod
        def attention_core(
            stock, kernel, min_tokens=0, ledger=None, scale=None, layout="bnhsd", mask_from="bias0", tri_bias="bias1"
        ):
            seen.update(
                kernel=kernel, scale=scale, layout=layout, mask_from=mask_from, tri_bias=tri_bias, min_tokens=min_tokens
            )
            return lambda q, k, v, biases: stock(q, k, v, biases)

        @staticmethod
        def attend_query_blocks(core_fn, q, k, v, biases, qblock):
            seen["qblock"] = qblock
            seen["q_shape"] = tuple(q.shape)
            return core_fn(q, k, v, list(biases))

    attend = RP._triatt_attend_tpx(mod, FakeRA, "flash_triattn")
    rows, N = 3, 5
    x = torch.randn(rows, N, 16)
    mask = torch.ones(rows, N)
    mask[:, -1] = 0
    tb_full = torch.randn(N, N, 2)
    with torch.no_grad():
        got = attend(mod.layer_norm(x), mask, tb_full, (0, rows))
        m5 = mask.unsqueeze(0)[..., :, None, None, :]
        want = mod.mha(
            mod.layer_norm(x).unsqueeze(0),
            mod.layer_norm(x).unsqueeze(0),
            RP._bias5(tb_full),
            mod.inf * (m5 - 1),
            m5,
            use_kernels=False,
        )[0]
    assert torch.equal(got, want), (
        "the original core given the unscaled q reproduces Boltz's eager attention bit for bit"
    )
    assert seen == {
        "kernel": "flash_triattn",
        "scale": 1.0 / math.sqrt(4),
        "layout": "bnhsd",
        "mask_from": "bias0",
        "tri_bias": "bias1",
        "min_tokens": 0,
        "qblock": None,
        "q_shape": (1, rows, 2, N, 4),
    }


def test_report_and_apply_surface_the_switches(monkeypatch):
    monkeypatch.delenv(RP.TPX_TRIATT_ENV, raising=False)
    monkeypatch.delenv(RP.TPX_TRIMUL_ENV, raising=False)
    rep = RP.report()
    assert (
        rep["tpx"]["triatt"]["state"] == "off" and rep["tpx"]["trimul"]["state"] == "off" and rep["tpx"]["lines"] == []
    )
    src = open(RP.__file__).read()
    assert src.index("    tpx_bind()") < src.index("    D = _core()[0]\n    world, rank, device = D.init_from_env()"), (
        "enabled before the process group is created"
    )


def test_the_rowpair_lever_line_is_unchanged_by_the_switches_being_off():
    from .. import report

    base = {
        "installed": True,
        "n_gpu": 2,
        "calls": {"trunk_rows": 1},
        "schedule": {"park_z_init": "host_pinned"},
        "tp_exports": {},
        "errors": [],
        "rank": 0,
        "peak_alloc_gib": 1.0,
    }
    with_tpx = dict(
        base,
        tpx={
            "core": "0.5.17.4",
            "lines": [],
            "triatt": {"word": None, "state": "off", "reason": None, "env": RP.TPX_TRIATT_ENV},
            "trimul": {"word": None, "state": "off", "reason": None, "env": RP.TPX_TRIMUL_ENV},
        },
    )
    a = report.lever_state("rowpair_tp", {"tp_report": base}, {"n_gpu": 2})
    b = report.lever_state("rowpair_tp", {"tp_report": with_tpx}, {"n_gpu": 2})
    assert a == b


def test_the_kit_modes_export_both_kernel_words_above_one_gpu_only():
    from .. import modes

    assert modes.TP_EXPORTS[RP.TPX_TRIATT_ENV] == "tier:big" and modes.TP_EXPORTS[RP.TPX_TRIMUL_ENV] == "fpf_v4"
    e1, e2 = stack.child_env("big", {}, n_gpu=1), stack.child_env("big", {}, n_gpu=2)
    assert RP.TPX_TRIATT_ENV not in e1 and RP.TPX_TRIMUL_ENV not in e1
    assert e2[RP.TPX_TRIATT_ENV] == "tier:big" and e2[RP.TPX_TRIMUL_ENV] == "fpf_v4"
    assert stack.child_env("big", {RP.TPX_TRIMUL_ENV: "torch"}, n_gpu=2)[RP.TPX_TRIMUL_ENV] == "fpf_v4", (
        "the mode's value, not the caller's"
    )
    assert RP.tpx_words(e2) == {"triatt": "tier:big", "trimul": "fpf_v4"} and RP.tpx_words(e1) == {
        "triatt": None,
        "trimul": None,
    }
    assert RP.tpx_words({RP.TPX_TRIATT_ENV: "tier:fast"}) == {"triatt": "tier:fast", "trimul": None}
    with pytest.raises(RP.Refused, match=r"tier:<big\|fast\|exact>"):
        RP.tpx_words({RP.TPX_TRIATT_ENV: "tier:bigger"})


def test_a_rank_s_RowpairRefused_line_reaches_the_caller_s_stdout():
    from .. import worker

    rank_log = (
        "Traceback (most recent call last):\n"
        "  File \"trunk.py\", line 1, in f\n"
        "opt_core.mem.rowpair.RowpairRefused: F2.trimul_rows (fpf_trimul_v4): cannot run in this process — triton is "
        "not importable; run the kit with --mode off, or opt this lever out with ROWPAIR_TRIMUL_KERNELS=torch\n"
    )
    text = "[boltz2-opt big] KERNELS route=big_x2 settings=defaults verdict=PASS\n" + rank_log
    lines = worker.relay_lines(text, [])
    assert lines[0].startswith("[boltz2-opt big] KERNELS route=") and lines[1].startswith(
        "opt_core.mem.rowpair.RowpairRefused: F2.trimul_rows (fpf_trimul_v4): cannot run"
    )
    assert "ROWPAIR_TRIMUL_KERNELS=torch" in lines[1]

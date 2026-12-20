"""Tests for the row-sharded triangle attention kernel."""

import os

import pytest

torch = pytest.importorskip("torch")
RA = pytest.importorskip("opt_core.mem.rowpair.triatt")

from opendde_opt import modes, registry, report, tp_kernels as TK  # noqa: E402

ROWS, N, C, H, D = 3, 20, 16, 4, 8


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for k in ("ROWPAIR_TRIATT_QBLOCK", "ROWPAIR_TRIATT_CORE"):
        monkeypatch.delenv(k, raising=False)
    saved = dict(TK.TRIATT)
    TK.TRIATT.update(
        {"kernel": None, "bound": 0, "calls": 0, "door": None, "door_calls": 0, "door_rows": {}, "door_asides": {}}
    )
    yield
    TK.TRIATT.update(saved)


def _layers():
    return pytest.importorskip(
        "opendde.model.triangular.layers",
        reason="the stock opendde package is the statement the dispatch falls back to",
    )


def _ta(seed=1):
    tri = pytest.importorskip("opendde.model.triangular.triangular", reason="the stock TriangleAttention module")
    try:
        ta = tri.TriangleAttention(c_in=C, c_hidden=D, no_heads=H, starting=True, inf=1e9)
    except (TypeError, AttributeError):
        pytest.skip(
            "opendde.model.triangular.triangular is a test stand-in here: the kernel tests run where the "
            "stock wheel is installed"
        )
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in ta.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.3)
    return ta.eval()


def _operands(seed=7):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(ROWS, N, C, generator=g)
    mask = (torch.rand(ROWS, N, generator=g) > 0.15).float()
    tb = torch.randn(1, H, N, N, generator=g) * 0.5  # Triangle bias, [1, H, N, N].
    return x, mask, tb


def _run(core_word, monkeypatch, ta, x, mask, tb):
    if core_word is None:
        monkeypatch.delenv("ROWPAIR_TRIATT_CORE", raising=False)
    else:
        monkeypatch.setenv("ROWPAIR_TRIATT_CORE", core_word)
    run = TK.attention_dispatch(ta, None)
    mask_bias = (ta.inf * (mask - 1))[..., :, None, None, :]
    with torch.no_grad():
        return run(x.clone(), mask_bias, tb), mask_bias


def test_kernel_word_is_a_constant_of_the_line():
    assert TK.KERNEL_WORDS == {"triatt": "tier:big", "trimul": "fpf_v4"} and TK.KERNEL_WORDS["triatt"].startswith(
        RA.TIER_PREFIX
    )
    ln = modes.LINES["BIG_TP"]
    assert ln.levers[-2:] == ("rowpair_tp", "tp_triatt"), ln.levers
    assert not any(k.endswith(("_KERNEL", "_KERNELS", "TRIATT_CORE")) for k in ln.exports), ln.exports
    assert "tp_triatt" not in modes.LINES["BIG_F"].levers and "tp_triatt" not in modes.LINES["LSTAR2A"].levers
    lv = registry.LEVERS["tp_triatt"]
    assert (lv.kit, lv.cls, lv.tier) == (registry.HOUSE, "forward", "tier2") and registry.PIN_STATUS["tp_triatt"][
        0
    ] == "tested"
    assert (
        registry.ENGAGEMENT["tp_triatt"].multi_gpu
        and "tp_triatt" in report.CORE_LEVERS
        and "tp_trimul" not in registry.LEVERS
    )


def test_the_trimul_seam_is_the_engines_torch_statements():
    from opt_core.mem.rowpair import trimul as RT

    tri = pytest.importorskip("opendde.model.triangular.triangular", reason="the stock TriangleMultiplication module")
    try:
        tm = tri.TriangleMultiplicationOutgoing(c_z=C, c_hidden=C).eval()
    except (TypeError, AttributeError):
        pytest.skip(
            "opendde.model.triangular.triangular is a test stand-in here: the kernel tests run where the "
            "stock wheel is installed"
        )
    from opendde_opt import tp

    fns = tp._trimul_fns(tm)
    assert isinstance(fns, RT.TriMulFns) and int(fns.C_h) == C, (type(fns).__name__, TK.TRIMUL)
    assert type(fns) is RT.TriMulFns or (
        type(fns).__name__ == "FusedTriMulFns" and TK.TRIMUL["kernels"] == "fpf_v4" and TK.TRIMUL["modules"] >= 1
    ), TK.TRIMUL
    z = torch.randn(4, N, C)
    m = torch.ones(4, N, 1)
    with torch.no_grad():
        assert torch.equal(
            fns.proj(z, m, True),
            (m * torch.sigmoid(tm.linear_a_g(tm.layer_norm_in(z))) * tm.linear_a_p(tm.layer_norm_in(z))).to(z.dtype),
        )


def test_the_opt_out_runs_the_engines_statement_through_the_dispatch(monkeypatch):
    L = _layers()
    ta = _ta()
    x, mask, tb = _operands()
    out, mask_bias = _run("torch", monkeypatch, ta, x, mask, tb)
    with torch.no_grad():
        ref = ta.mha(q_x=x, kv_x=x, biases=[mask_bias, tb], triangle_attention="torch")
    assert torch.equal(out, ref) and {k: TK.TRIATT[k] for k in ("kernel", "bound", "calls", "door", "door_calls")} == {
        "kernel": "tier:big",
        "bound": 1,
        "calls": 1,
        "door": None,
        "door_calls": 0,
    }, TK.TRIATT
    c = TK.triatt_census()
    assert (
        c["served"] == 0
        and c["fallback"] == c["calls"] >= 1
        and set(c["fallback_by"]) == {"kernel_torch"}
        and not c["unexpected"]
    ), c
    assert TK.triatt_census_line().startswith("TRIATT kernel=tier:big bound=1 calls=1 served=0 fallback=")
    assert TK.undeclared() == []
    del L


def test_flash_word_on_cpu_tensors_is_refused_by_name(monkeypatch):
    """Check that CPU tensors raise an error unless `ROWPAIR_TRIATT_CORE=torch` is set."""
    from opt_core.mem.rowpair import RowpairRefused

    monkeypatch.setenv("ODDE_TP_TRIATT_DOOR", "0")
    ta = _ta()
    x, mask, tb = _operands()
    _run("torch", monkeypatch, ta, x, mask, tb)
    with pytest.raises((RowpairRefused, TK.TpKernelRefused)) as ei:
        _run(None, monkeypatch, ta, x, mask, tb)
    assert "torch" in str(ei.value) or "--mode off" in str(ei.value), str(ei.value)


def test_the_rowpair_lever_line_names_the_kernel_word(monkeypatch):
    TK.TRIATT.update(kernel="flash_triattn", bound=2)
    from opendde_opt import tp

    d = dict(tp.evidence_pairs())
    assert d["triatt_kernel"] == "flash_triattn" and d["trimul_kernels"] in ("-", "fpf_v4")
    ev = report.lever_evidence("tp_triatt", {})
    assert ev["kernel"] == "flash_triattn" and "declined" in ev

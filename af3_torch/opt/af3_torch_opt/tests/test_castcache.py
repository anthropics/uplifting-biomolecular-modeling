"""Tests that `castcache` restates `nn.Linear.forward` (torch's, pinned here).

Its forward uses cached bf16 casts of the weight and bias where autocast would cast them.
"""

import inspect

import pytest

from af3_torch_opt import castcache, modes, registry


def test_lever_tables():
    assert (
        "castcache" in registry.PACKAGE_LEVERS
        and "castcache" in registry.LEVERS
        and registry.EVIDENCE["castcache"] == "package"
    )
    assert registry.BITWISE_EVIDENCE["castcache"] == {
        "bitwise_vs_off": True,
        "bitwise_vs_stock_kernels": True,
        "kept": True,
    }
    assert registry.STRATEGY["castcache"] == "LOCAL.af3_torch.castcache" and registry.IMPL["castcache"] == (
        "castcache.install",
        "kit",
    )
    # Modes with `bf16w` skip `castcache`, since autocast has nothing to cast.
    assert [m for m in modes.MODES if "castcache" in modes.MODE_PACKAGE_LEVERS[m]] == ["exact"]
    assert (
        "bf16w" in modes.kit_lever_sets()[modes.MODE_SETS["fast"]]
        and "bf16w" in modes.kit_lever_sets()[modes.MODE_SETS["big"]]
        and "bf16w" not in registry.EXACT
    )
    assert castcache.take() == {"served": 0, "stock": 0}


def test_the_stock_statement_is_torchs_linear_forward():
    torch = pytest.importorskip("torch")
    src = inspect.getsource(torch.nn.Linear.forward)
    assert "return F.linear(input, self.weight, self.bias)" in src, src
    mine = inspect.getsource(castcache.forward)
    assert (
        "return F.linear(input, w, self._castcache_bias)" in mine
        and "return F.linear(input, self.weight, self.bias)" in mine
    )


def test_memoised_cast_is_bit_for_bit_autocasts_and_eligibility():
    torch = pytest.importorskip("torch")
    import types

    torch.manual_seed(0)
    lin = torch.nn.Linear(48, 40, bias=True)
    nob = torch.nn.Linear(48, 24, bias=False)
    x = torch.randn(7, 48)
    for m in (lin, nob):
        w16 = m.weight.detach().to(torch.bfloat16)
        b16 = None if m.bias is None else m.bias.detach().to(torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            stock = m(x)
            memo = torch.nn.functional.linear(x, w16, b16)
        assert stock.dtype == torch.bfloat16 and torch.equal(stock, memo)
    # Only fp32 CUDA `nn.Linear` modules, excluding subclasses, are eligible.
    assert not castcache.eligible(lin, torch)

    class Sub(torch.nn.Linear):
        pass

    assert not castcache.eligible(Sub(4, 4), torch)
    model = torch.nn.Sequential(lin, nob)
    r = castcache.install(model)
    assert (
        r["installed"]
        and not r["already"]
        and r["linears"] == 0
        and r["reason"] == "no_fp32_cuda_linear(weights_not_fp32)"
    )
    assert castcache.install(model)["already"] is True
    lin._castcache_weight, lin._castcache_bias = (
        lin.weight.detach().to(torch.bfloat16),
        lin.bias.detach().to(torch.bfloat16),
    )
    lin.forward = types.MethodType(castcache.forward, lin)
    castcache.take()
    assert torch.equal(lin(x), torch.nn.functional.linear(x, lin.weight, lin.bias)) and castcache.take() == {
        "served": 0,
        "stock": 1,
    }

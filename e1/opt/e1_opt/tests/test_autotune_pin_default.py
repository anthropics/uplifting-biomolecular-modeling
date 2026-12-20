"""Tests for the RMSNorm autotune pin and its default for GPUs with no table entry."""

import sys, types
import pytest
from forward.e1_engines.e1.kits import pins


class _Cfg:
    def __init__(self, kwargs, num_warps):
        self.kwargs, self.num_warps = kwargs, num_warps


class _Autotuner:
    def __init__(self):
        self.configs = [_Cfg({}, w) for w in (1, 2, 4, 8, 16, 32)]
        self.cache = {}


@pytest.fixture
def fake_triton(monkeypatch):
    """Stub out triton and the RMSNorm autotuner."""
    mod = types.ModuleType("triton")
    mod.Config = _Cfg
    monkeypatch.setitem(sys.modules, "triton", mod)
    k = _Autotuner()
    monkeypatch.setattr(pins, "rmsnorm_autotuner", lambda: k)
    return k


def test_uncensused_cell_is_served_the_default_pin_with_one_line(fake_triton, capsys):
    with pytest.raises(pins.PinUncensused):
        pins.w_cell("600m", (1, 202), "NVIDIA A10G")
    assert issubclass(pins.PinUncensused, pins.PinDrift)
    rec = pins.apply_autotune_pin("600m", gpu_name="NVIDIA A10G")
    W_default = int(pins.TRITON_AUTOTUNE_PIN[pins.DEFAULT_W_ROW]["600m"])
    assert (
        rec["num_warps"] == W_default
        and rec["pinned"] is True
        and rec["uncensused"] is True
        and rec["cell"] is None
        and rec["outcome_set"] == []
        and rec["default_row"] == pins.DEFAULT_W_ROW
    )
    assert [c.num_warps for c in fake_triton.configs] == [W_default]
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith(
        "[e1-opt] NOTE: No tested RMSNorm setting for 600m on 'NVIDIA A10G'. Using num_warps=%d (as on %r)"
        % (W_default, pins.DEFAULT_W_ROW)
    ), out
    rec2 = pins.apply_autotune_pin("600m", gpu_name="NVIDIA A10G", num_warps=4)
    assert rec2["num_warps"] == 4 and "num_warps=4 (as requested)" in capsys.readouterr().out


def test_censused_cell_path_is_unchanged_and_silent(fake_triton, capsys):
    rec = pins.apply_autotune_pin("600m", gpu_name="NVIDIA H100 80GB HBM3")
    assert (
        rec["num_warps"] == 8
        and rec["uncensused"] is False
        and rec["cell"]["gpu_key"] == "NVIDIA H100 80GB HBM3"
        and rec["cell"]["first_call_shape"] == [1, 202]
    )
    assert capsys.readouterr().out == ""
    rec = pins.apply_autotune_pin("600m", gpu_name="NVIDIA A100-SXM4-80GB")
    assert (rec["num_warps"], rec["uncensused"]) == (4, False)
    assert pins.apply_autotune_pin("600m", gpu_name="NVIDIA A100 80GB PCIe")["num_warps"] == 4
    with pytest.raises(pins.PinDrift):
        pins.apply_autotune_pin("600m", gpu_name="NVIDIA H100 80GB HBM3", num_warps=3)
    assert capsys.readouterr().out == ""


def test_the_default_row_is_the_compute_capability_classs(fake_triton, capsys, monkeypatch):
    assert pins.default_w_row("8.0") == "NVIDIA A100-SXM4-80GB" and pins.default_w_row("9.0") == "NVIDIA H100 80GB HBM3"
    assert pins.default_w_row("8.6") == pins.DEFAULT_W_ROW == pins.default_w_row("12.0")
    monkeypatch.setattr(pins, "_cc_now", lambda: None)
    assert pins.default_w_row() == pins.DEFAULT_W_ROW
    monkeypatch.setattr(pins, "_cc_now", lambda: "8.0")
    assert pins.default_w_row() == "NVIDIA A100-SXM4-80GB"
    rec = pins.apply_autotune_pin("600m", gpu_name="NVIDIA A30", cc="8.0")
    assert (rec["num_warps"], rec["uncensused"], rec["default_row"]) == (4, True, "NVIDIA A100-SXM4-80GB")
    assert [c.num_warps for c in fake_triton.configs] == [4]
    out = capsys.readouterr().out.strip().splitlines()
    assert (
        len(out) == 1
        and "No tested RMSNorm setting for 600m on 'NVIDIA A30'" in out[0]
        and "Using num_warps=4 (as on 'NVIDIA A100-SXM4-80GB')" in out[0]
    ), out
    fake_triton.configs = [_Cfg({}, w) for w in (1, 2, 4, 8, 16, 32)]
    rec = pins.apply_autotune_pin("600m", gpu_name="NVIDIA H100 PCIe-ish", cc="9.0")
    assert (rec["num_warps"], rec["default_row"]) == (8, "NVIDIA H100 80GB HBM3")
    capsys.readouterr()
    fake_triton.configs = [_Cfg({}, w) for w in (1, 2, 4, 8, 16, 32)]
    rec = pins.apply_autotune_pin("600m", gpu_name="NVIDIA A10G")
    assert (rec["num_warps"], rec["default_row"]) == (4, "NVIDIA A100-SXM4-80GB")
    capsys.readouterr()
    for name in ("NVIDIA H100 80GB HBM3", "NVIDIA A100-SXM4-80GB", "NVIDIA A100 80GB PCIe"):
        fake_triton.configs = [_Cfg({}, w) for w in (1, 2, 4, 8, 16, 32)]
        r = pins.apply_autotune_pin("600m", gpu_name=name, cc="8.0")
        assert r["uncensused"] is False and r["default_row"] is None
    assert capsys.readouterr().out == ""

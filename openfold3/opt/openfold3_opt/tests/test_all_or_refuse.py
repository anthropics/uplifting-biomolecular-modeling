"""Test that the modes drop their kernels only below compute capability 8.0."""

from openfold3_opt import stack


def _probe(cc, name="NVIDIA Test GPU"):
    g = {"name": name, "cc": cc, "sm": "sm" + cc.replace(".", ""), "memory_mib": 16000, "probe": "test"}
    g["supported"] = float(cc) >= stack.MIN_CC
    return g


def test_a_card_below_sm80_runs_without_the_kernels(monkeypatch):
    monkeypatch.setattr(stack, "gpu_probe", lambda environ=None: _probe("7.0", "Tesla V100"))
    rep = stack.activate("exact", dry_run=True, environ={"PATH": "/bin"}, strict=False)
    assert "trimul_exact" in rep["levers_off"] and "trimul_exact" not in rep["levers"]


def test_an_untested_card_at_or_above_the_floor_is_not_refused_for_that(monkeypatch):
    monkeypatch.setattr(stack, "gpu_probe", lambda environ=None: _probe("8.9", "NVIDIA L40S"))
    rep = stack.activate("exact", dry_run=True, environ={"PATH": "/bin"}, strict=False)
    assert "trimul_exact" in rep["levers"]

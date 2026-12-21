"""Test fallback counting for the fused pair kernels without torch or a model."""

import pytest

from openfold3_ob0_opt.cells import pairfused, rollout


@pytest.fixture(autouse=True)
def fresh_counts():
    saved = {k: pairfused.STATE[k] for k in ("counts", "reasons", "degraded", "levers", "strict")}
    pairfused.STATE["counts"] = {n: {"served": 0, "fallback": 0} for n in pairfused.LEVER_NAMES}
    pairfused.STATE["reasons"] = {n: {} for n in pairfused.LEVER_NAMES}
    pairfused.STATE["degraded"] = {n: {} for n in pairfused.LEVER_NAMES}
    pairfused.STATE["levers"] = list(pairfused.LEVER_NAMES)
    pairfused.STATE["strict"] = False
    yield
    pairfused.STATE.update(saved)


def test_routes_by_design_are_not_degradations():
    C = pairfused.TRUNK_C
    assert not pairfused._is_degradation("c:64x64", 64)
    assert not pairfused._is_degradation("n<256", C)
    assert not pairfused._is_degradation("chunk", C) and not pairfused._is_degradation("training", C)
    assert not pairfused._is_degradation("stream:float32", C)
    assert not pairfused._is_degradation("cell:cueq", C)
    assert not pairfused._is_degradation("cell:torch_math", C)
    assert not pairfused._is_degradation("cell:e01:stock_block(256<keys<512)", C)
    # Other fallback reasons at the trunk width count as degradations.
    assert pairfused._is_degradation("dtype:float16", C)
    assert pairfused._is_degradation("mask-shape", C)


def test_fallbacks_counts_degradations_only():
    C = pairfused.TRUNK_C
    pairfused._count("trimul_v4", False, "c:64x64", C=64)
    pairfused._count("trimul_v4", False, "n<256", C=C)
    pairfused._count("triatt_block", True)
    assert pairfused.fallbacks() == {}
    pairfused._count("triatt_block", False, "mask-shape", C=C)
    pairfused._count("triatt_block", False, "mask-shape", C=C)
    pairfused._count("pair_transition", False, "dtype:float16", C=C)
    assert pairfused.fallbacks() == {"triatt_block:mask-shape": 2, "pair_transition:dtype:float16": 1}
    cen = "\n".join(pairfused.census_lines())
    assert "name=triatt_block state=on served=1 fallback=2 degraded=2 fallback:mask-shape=2" in cen
    assert "name=trimul_v4 state=on served=0 fallback=2 degraded=0" in cen


def test_strict_raises_on_exactly_the_degradations():
    C = pairfused.TRUNK_C
    pairfused.STATE["strict"] = True
    pairfused._strict_refusal("trimul_v4", "n<256", C, 100)  # An expected fallback, so strict mode does not raise.
    pairfused._strict_refusal("trimul_v4", "c:64x64", 64, 400)
    with pytest.raises(RuntimeError):
        pairfused._strict_refusal("trimul_v4", "mask-shape", C, 400)


def test_rollout_has_no_fallback_path():
    assert rollout.fallbacks() == {}

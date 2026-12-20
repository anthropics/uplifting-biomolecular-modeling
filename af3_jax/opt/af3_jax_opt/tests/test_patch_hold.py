"""Test that install() keeps upstream kernels on GPUs without tile tables."""

import os
import sys
import types

import pytest

pytest.importorskip("haiku")
pytest.importorskip("jax")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "forward", "flashpairformer"))
os.environ["AF3_FLASHPAIRFORMER"] = "off"  # Keep the patch from installing at import.
from af3_flashpairformer import patch  # noqa: E402


class StockTM:
    pass


class StockGA:
    pass


def test_no_tiles_holds_each_requested_kernel_by_name(monkeypatch):
    modules = types.SimpleNamespace(TriangleMultiplication=StockTM, GridSelfAttention=StockGA, __name__="stub_modules")
    monkeypatch.setattr(
        patch, "NO_TILES", patch.S.Refusal(patch.S.NO_TILES, "no-tiles:8.0 (tile tables: ['10.0', '9.0'])")
    )
    monkeypatch.setattr(patch, "CC", "8.0")
    patch.STATE.update(modules=None, stock_tm=None, stock_ga=None)
    assert patch.install("both", modules=modules) == "both"
    assert modules.TriangleMultiplication is StockTM and modules.GridSelfAttention is StockGA
    assert (
        patch.HELD == {"trimul": "fallback:no_tiles_cc80(trimul)", "triatt": "fallback:no_tiles_cc80(triattn)"}
        and patch.status()["held"] == patch.HELD
    )
    assert patch.install("trimul", modules=modules) == "trimul" and patch.HELD == {
        "trimul": "fallback:no_tiles_cc80(trimul)"
    }
    patch.uninstall()
    assert patch.HELD == {} and patch.status()["mode"] == "off"

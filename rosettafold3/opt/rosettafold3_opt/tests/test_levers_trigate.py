"""Tests for the fused triangle attention size threshold and `big` mode settings."""

import sys
import types

from rosettafold3_opt import levers


class _Pair:
    def __init__(self, n, c=128):
        self.shape = (1, n, n, c)

    def dim(self):
        return 4


def test_gate_dispatch_marks_and_routes(monkeypatch):
    calls = []
    monkeypatch.setitem(levers.STATE, "tri_rows", 512)
    monkeypatch.setitem(levers.STATE, "tri_gate", 2048)
    monkeypatch.setitem(levers.STATE, "tri_owner", True)
    monkeypatch.setitem(
        levers.STATE,
        "orig",
        dict(
            levers.STATE.get("orig") or {},
            tri_forward=lambda self, pair: calls.append(("gflash", pair.shape[1])) or "fused",
        ),
    )
    adapter = types.ModuleType("fpf_rf3_adapter")
    adapter._ORIG = {"tri_forward": lambda self, pair: calls.append(("stock", pair.shape[1])) or "stock"}
    monkeypatch.setitem(sys.modules, "fpf_rf3_adapter", adapter)
    A = types.ModuleType("rf3.model.layers.attention")
    A.SHOULD_USE_CUEQUIVARIANCE = False
    monkeypatch.setitem(sys.modules, "rf3.model.layers.attention", A)
    marks = []
    monkeypatch.setattr(levers, "mark", lambda lever, detail=None: marks.append(detail))
    monkeypatch.setattr(levers, "fallback", lambda lever, reason: marks.append("fallback"))
    m = types.SimpleNamespace(use_cuequivariance=True, start_node=True)
    assert (
        levers.tri_forward_chunked(m, _Pair(1200)) == "fused"
        and calls[-1] == ("gflash", 1200)
        and marks[-1] == "gflash:N<=2048"
    )
    assert levers.tri_forward_chunked(m, _Pair(2048)) == "fused" and calls[-1] == ("gflash", 2048)
    assert (
        levers.tri_forward_chunked(m, _Pair(3000)) == "stock"
        and calls[-1] == ("stock", 3000)
        and "gate:N=3000>2048:gflash-steps-aside" in marks
    )
    # With the gflash kernel enabled, a threshold of 0 bypasses it at every size.
    monkeypatch.setitem(levers.STATE, "tri_gate", 0)
    assert (
        levers.tri_forward_chunked(m, _Pair(1200)) == "stock"
        and calls[-1] == ("stock", 1200)
        and "gate:N=1200>0:gflash-steps-aside" in marks
    )
    monkeypatch.setitem(levers.STATE, "tri_owner", False)
    assert levers.tri_forward_chunked(m, _Pair(3000)) == "fused" and calls[-1] == ("gflash", 3000)


def test_the_gate_has_no_per_card_row_today():
    from rosettafold3_opt import big

    assert big.TRI_GFLASH_GATE == 0 and big.TRI_GFLASH_GATE_ROWS == {}
    assert big.tri_gflash_gate({"name": "NVIDIA H100 80GB HBM3", "cc": "9.0", "sm": "sm90", "memory_mib": 81559}) == 0
    assert big.tri_gflash_gate({"name": "NVIDIA A100-SXM4-80GB", "cc": (8, 0), "memory_mib": "81920"}) == 0
    assert big.tri_gflash_gate(None) == 0 and big.tri_gflash_gate({}) == 0


def test_big_sets_the_transition_pack_residency_to_lru():
    from rosettafold3_opt import big

    calls = []

    class TR:
        @staticmethod
        def pack_residency(word):
            calls.append(word)

    assert big.set_pack_residency(TR) == "lru" and calls == ["lru"] and big.PACK_RESIDENCY == "lru"

    class Old:
        pass

    assert big.set_pack_residency(Old).startswith("absent:")

    class Bad:
        @staticmethod
        def pack_residency(word):
            raise RuntimeError("x")

    assert big.set_pack_residency(Bad).startswith("error:")

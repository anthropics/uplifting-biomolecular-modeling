"""Tests for `odde_conf_chunk`, which tracks triangle-attention calls in the confidence head."""

import importlib
import os
import sys
import types

import pytest

from opendde_opt import ran, registry, report, stack

torch = pytest.importorskip("torch")

PAIR_KERNELS = os.path.join(os.path.abspath(stack.tree_root()), "opt", "forward", "fast_inference", "levers", "PAIR_KERNELS")


UNIT = "odde_arm_t.odde_conf_chunk"


def _load(monkeypatch):
    """Load `odde_conf_chunk` from its file under its package name."""
    import importlib.util

    sys.modules.pop(UNIT, None)
    sys.modules.pop("odde_conf_chunk", None)
    spec = importlib.util.spec_from_file_location(UNIT, os.path.join(PAIR_KERNELS, "odde_arm_t", "odde_conf_chunk.py"))
    m = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, UNIT, m)
    spec.loader.exec_module(m)
    return m


def _fake_arm(monkeypatch):
    arm = types.ModuleType("odde_arm_t")
    arm.STATE = {"n_token": 1400, "in_scope": 0, "in_conf": 0}
    arm.COUNTS = {"att_conf_calls": 0, "att_conf_prov_calls": 0, "att_prov_calls": 0}
    arm.CFG = {"MIN_TOKENS": 300}
    monkeypatch.setitem(sys.modules, "odde_arm_t", arm)
    return arm


class _MHA(torch.nn.Module):
    def __init__(self, arm, script):
        super().__init__()
        self.arm, self.script, self.seen = arm, script, []

    def forward(self, q_x, kv_x=None, biases=None, triangle_attention="cuequivariance"):
        verdict = self.script.pop(0) if self.script else "core"
        self.seen.append((int(self.arm.STATE["in_conf"]), tuple(q_x.shape), verdict))
        if verdict == "raise":
            raise RuntimeError("kernel fault")
        if verdict in ("core", "stock") and self.arm.STATE["in_conf"] > 0:
            self.arm.COUNTS["att_conf_calls"] += 1
            if verdict == "core":
                self.arm.COUNTS["att_conf_prov_calls"] += 1
        return q_x


def _fake_model(arm, n_blocks=4, script=None):
    blocks = []
    for _ in range(n_blocks):
        blk = types.SimpleNamespace(
            tri_att_start=types.SimpleNamespace(mha=_MHA(arm, script)),
            tri_att_end=types.SimpleNamespace(mha=_MHA(arm, script)),
        )
        blocks.append(blk)
    cps = type("Stack", (), {"blocks": blocks})()
    return types.SimpleNamespace(confidence_head=types.SimpleNamespace(pairformer_stack=cps))


def _row_driver(model, n=100, rows=32, c=8):
    """Call each triangle-attention module once per row block, outside the stack's forward."""
    x = torch.zeros(n, n, c)
    nblk = 0
    for blk in model.confidence_head.pairformer_stack.blocks:
        for ta in (blk.tri_att_start, blk.tri_att_end):
            for r0 in range(0, n, rows):
                xr = x[r0 : r0 + rows]
                ta.mha(
                    q_x=xr,
                    kv_x=xr,
                    biases=[xr.new_zeros((xr.shape[0], 1, 1, n)), x.new_zeros((1, 4, n, n))],
                    triangle_attention="cuequivariance",
                )
                nblk += 1
    return nblk


def test_row_blocks_are_marked_and_routed_per_block(monkeypatch):
    arm = _fake_arm(monkeypatch)
    cc = _load(monkeypatch)
    model = _fake_model(arm)
    rec = cc.bind(model)
    assert rec == {"bound": 8} and cc.COUNTS["bound"] == 8 and cc.COUNTS["models"] == 1
    assert cc.bind(model).get("already") is True and cc.COUNTS["bound"] == 8
    nblk = _row_driver(model, n=100, rows=32)
    assert nblk == 32
    d = cc.describe()
    assert (
        d["paths"] == {"offload_rows": 32}
        and d["core"] == {"offload_rows": 32}
        and d["blocks"] == 32
        and d["calls"] == 32
    )
    assert d["rows"] == {32: 24, 4: 8} and d["stock"] == {} and d["unmarked"] == {} and d["module_chunks"] == 0
    assert cc.conf_path() == "offload_rows_core"
    assert arm.STATE["in_conf"] == 0 and arm.COUNTS["att_conf_calls"] == 32 and arm.COUNTS["att_conf_prov_calls"] == 32
    for blk in model.confidence_head.pairformer_stack.blocks:
        assert all(s[0] == 1 for s in blk.tri_att_start.mha.seen + blk.tri_att_end.mha.seen)
    cc.unbind()


def test_refusal_to_stock_is_named_and_unmarked_is_its_own_word(monkeypatch):
    arm = _fake_arm(monkeypatch)
    cc = _load(monkeypatch)
    model = _fake_model(arm, n_blocks=1, script=None)
    ta = model.confidence_head.pairformer_stack.blocks[0]
    ta.tri_att_start.mha.script = ["stock", "stock", "unmarked", "core"]
    ta.tri_att_end.mha.script = ["unmarked"] * 4
    cc.bind(model)
    _row_driver(model, n=64, rows=16)
    d = cc.describe()
    assert (
        d["paths"] == {"offload_rows": 8}
        and d["core"] == {"offload_rows": 1}
        and d["stock"] == {"offload_rows": 2}
        and d["unmarked"] == {"offload_rows": 5}
    )
    assert d["rows"] == {16: 1} and cc.conf_path() == "offload_rows_core"
    cc.reset_counts()
    ta.tri_att_start.mha.script = ["stock"] * 4
    ta.tri_att_end.mha.script = ["stock"] * 4
    _row_driver(model, n=64, rows=16)
    assert cc.conf_path() == "offload_rows_stock" and cc.describe()["core"] == {}
    cc.reset_counts()
    ta.tri_att_start.mha.script = ["unmarked"] * 4
    ta.tri_att_end.mha.script = ["unmarked"] * 4
    _row_driver(model, n=64, rows=16)
    assert cc.conf_path() == "offload_rows_unmarked"
    cc.unbind()


def test_module_path_and_upstreams_chunk_loop(monkeypatch):
    arm = _fake_arm(monkeypatch)
    cc = _load(monkeypatch)
    model = _fake_model(arm, n_blocks=1)
    cc.bind(model)
    mha = model.confidence_head.pairformer_stack.blocks[0].tri_att_start.mha
    x = torch.zeros(48, 48, 8)
    arm.STATE["in_conf"] += 1  # Simulate the confidence stack's forward pre-hook.
    mha(q_x=x, kv_x=x, biases=[], triangle_attention="cuequivariance")
    for r0 in range(0, 48, 16):  # Mimic upstream's chunk_layer: one call per row chunk.
        mha(q_x=x[r0 : r0 + 16], kv_x=x[r0 : r0 + 16], biases=[], triangle_attention="cuequivariance")
    arm.STATE["in_conf"] -= 1
    d = cc.describe()
    assert (
        d["paths"] == {"module": 4}
        and d["core"] == {"module": 4}
        and d["module_chunks"] == 3
        and d["blocks"] == 0
        and d["rows"] == {}
    )
    assert cc.conf_path() == "module" and arm.STATE["in_conf"] == 0
    assert [s[0] for s in mha.seen] == [2, 2, 2, 2]
    cc.unbind()


def test_the_mark_comes_down_when_a_block_raises(monkeypatch):
    arm = _fake_arm(monkeypatch)
    cc = _load(monkeypatch)
    model = _fake_model(arm, n_blocks=1)
    cc.bind(model)
    mha = model.confidence_head.pairformer_stack.blocks[0].tri_att_start.mha
    mha.script = ["raise"]
    x = torch.zeros(8, 32, 4)
    with pytest.raises(RuntimeError):
        mha(q_x=x, kv_x=x, biases=[], triangle_attention="cuequivariance")
    assert arm.STATE["in_conf"] == 0 and not cc._STACK
    assert cc.describe()["unmarked"] == {"offload_rows": 1}
    cc.unbind()


def test_no_confidence_head_is_named(monkeypatch):
    _fake_arm(monkeypatch)
    cc = _load(monkeypatch)
    assert cc.bind(types.SimpleNamespace()) == {"bound": 0, "reason": "model has no confidence_head.pairformer_stack"}
    assert cc.describe()["errors"]["bind"].startswith("model has no confidence_head")
    cc.unbind()
    cc.COUNTS["errors"].clear()


def _offload(monkeypatch, calls_conf):
    off = types.ModuleType("odde_offload")
    off.STATS = {"calls_conf": calls_conf}
    monkeypatch.setitem(sys.modules, "odde_offload", off)
    return off


def test_registry_engaged_when_the_hook_served_inert_only_unbound(monkeypatch):
    arm = _fake_arm(monkeypatch)
    cc = _load(monkeypatch)
    trib = types.ModuleType("odde_triattn_bind")
    trib.COUNTS = {"calls": 900, "stock_calls": 0, "asides": {}, "unavailable": {}, "errors": {}}
    monkeypatch.setitem(sys.modules, "odde_triattn_bind", trib)
    _offload(monkeypatch, calls_conf=1)
    facts = {"n_gpu": 1, "token_floors": {"q": 1400}}
    cc.COUNTS["bound"] = 8
    arm.COUNTS.update(att_conf_calls=1760, att_conf_prov_calls=1760)
    assert ran.engagement("triattn_conf", facts) == (True, None)
    arm.COUNTS.update(att_conf_calls=1760, att_conf_prov_calls=0)
    ok, why = ran.engagement("triattn_conf", facts)
    assert not ok and why.startswith("conf_cells_stock:1760")
    arm.COUNTS.update(att_conf_calls=0, att_conf_prov_calls=0)
    assert ran.engagement("triattn_conf", facts) == (True, None)
    cc.COUNTS["bound"] = 0
    ok, why = ran.engagement("triattn_conf", facts)
    assert not ok and why.startswith("conf_path=offload_rows:1 (replaced_by=pair_offload_conf")
    monkeypatch.delitem(sys.modules, UNIT)
    ok, why = ran.engagement("triattn_conf", facts)
    assert not ok and why.startswith("conf_path=offload_rows:1")
    _offload(monkeypatch, calls_conf=0)
    assert ran.engagement("triattn_conf", facts) == (True, None)
    ok, why = ran.engagement("triattn_conf", {"n_gpu": 2})
    assert not ok and why.startswith("replaced_by=tp_triatt")


def test_lever_evidence_tokens(monkeypatch):
    arm = _fake_arm(monkeypatch)
    cc = _load(monkeypatch)
    _offload(monkeypatch, calls_conf=1)
    cc.COUNTS.update(
        bound=8,
        calls=1760,
        blocks=1760,
        paths={"offload_rows": 1760},
        core={"offload_rows": 1760},
        rows={32: 1720, 24: 40},
    )
    stats = {"arm_t": {"att_conf_calls": 1760, "att_conf_prov_calls": 1760, "triattn": {"word": "big"}}}
    ev = report.lever_evidence("triattn_conf", stats)
    assert (
        ev["conf_path"] == "offload_rows_core"
        and ev["rows"] == "32:1720,24:40"
        and ev["blocks"] == 1760
        and ev["word"] == "big"
    )
    assert ev["conf_calls"] == 1760 and ev["conf_prov_calls"] == 1760 and "chunks" not in ev
    cc.COUNTS.update(core={}, stock={"offload_rows": 1760}, rows={})
    assert report.lever_evidence("triattn_conf", stats)["conf_path"] == "offload_rows_stock"
    cc.COUNTS.update(bound=0)
    stats0 = {"arm_t": {"att_conf_calls": 0, "att_conf_prov_calls": 0, "triattn": {"word": "big"}}}
    assert report.lever_evidence("triattn_conf", stats0)["conf_path"] == "offload_rows:1"
    _offload(monkeypatch, calls_conf=0)
    cc.COUNTS.update(bound=8, calls=96, blocks=0, paths={"module": 96}, core={"module": 96}, module_chunks=64)
    ev = report.lever_evidence("triattn_conf", stats)
    assert ev["conf_path"] == "module" and ev["chunks"] == 64 and "rows" not in ev
    cc.unbind()
    cc.reset_counts()


def test_registry_row_and_the_arms_glue_name_the_unit():
    lv = registry.LEVERS["triattn_conf"]
    assert "odde_conf_chunk.py:bind" in lv.file
    assert registry.ENGAGEMENT["triattn_conf"].stepped_aside is not None
    src = open(os.path.join(PAIR_KERNELS, "odde_arm_t", "__init__.py")).read()
    assert "from . import odde_conf_chunk as _CC" in src and "_CC.bind(model)" in src
    unit = open(os.path.join(PAIR_KERNELS, "odde_arm_t", "odde_conf_chunk.py")).read()
    assert not os.path.exists(os.path.join(PAIR_KERNELS, "odde_conf_chunk.py"))
    assert 'st["in_conf"]' in unit and "att_conf_prov_calls" in unit


def _real_arm(monkeypatch, conf_stock: bool):
    """Import the real modules, optionally forcing upstream attention in the confidence head."""
    monkeypatch.setenv("ODDE_TRIATTN", "big")
    monkeypatch.setenv("ODDE_ARM_T_SCOPE", "all")
    if conf_stock:
        monkeypatch.setenv("ODDE_TRIATTN_CONF", "stock")
    else:
        monkeypatch.delenv("ODDE_TRIATTN_CONF", raising=False)
    if PAIR_KERNELS not in sys.path:
        monkeypatch.syspath_prepend(PAIR_KERNELS)
    for m in ("odde_triattn_bind", "odde_arm_t", "odde_arm_t.odde_conf_chunk", "odde_conf_chunk"):
        sys.modules.pop(m, None)
    tb = importlib.import_module("odde_triattn_bind")
    monkeypatch.setitem(sys.modules, "odde_triattn_bind", tb)
    arm = importlib.import_module("odde_arm_t")
    monkeypatch.setitem(sys.modules, "odde_arm_t", arm)
    cc = importlib.import_module("odde_arm_t.odde_conf_chunk")
    monkeypatch.setitem(sys.modules, "odde_arm_t.odde_conf_chunk", cc)
    assert arm._triattn_bind() is tb and tb.active() and tb.CONF == ("stock" if conf_stock else None)
    arm.STATE["n_token"] = 1400
    return tb, arm, cc


class _SiteMHA(torch.nn.Module):
    """Stub of upstream's Attention.forward that calls the given attention wrapper."""

    def __init__(self, wrapper, H=4, D=8):
        super().__init__()
        self.wrapper, self.H, self.D = wrapper, H, D

    def forward(self, q_x, kv_x=None, biases=None, triangle_attention="cuequivariance"):
        rows, keys, _ = q_x.shape
        q = torch.zeros(rows, self.H, keys, self.D)
        bias = torch.zeros(1, self.H, keys, keys)
        mask = torch.ones(rows, 1, 1, keys, dtype=torch.bool)
        return (
            self.wrapper(q, q, q, bias, mask, 1.0)[0].reshape(rows, keys, -1)[..., :1].expand(rows, keys, q_x.shape[-1])
            * 0
            + q_x
        )


def test_ablation_keeps_the_stock_statement_per_row_block_by_name_through_the_real_wrapper(monkeypatch):
    tb, arm, cc = _real_arm(monkeypatch, conf_stock=True)
    stock_calls = []

    def orig(q, k, v, bias, mask, scale):
        stock_calls.append(tuple(q.shape))
        return (q.clone(),)

    wrapper = arm.make_attn(orig)
    blocks = [
        types.SimpleNamespace(
            tri_att_start=types.SimpleNamespace(mha=_SiteMHA(wrapper)),
            tri_att_end=types.SimpleNamespace(mha=_SiteMHA(wrapper)),
        )
        for _ in range(4)
    ]
    model = types.SimpleNamespace(
        confidence_head=types.SimpleNamespace(pairformer_stack=type("Stack", (), {"blocks": blocks})())
    )
    assert cc.bind(model) == {"bound": 8}
    a0 = int(arm.COUNTS["att_conf_calls"])
    s0 = int((tb.COUNTS.get("asides") or {}).get("conf_stock") or 0)
    nblk = _row_driver(model, n=96, rows=32)
    assert nblk == 24 and len(stock_calls) == 24
    assert arm.COUNTS["att_conf_calls"] - a0 == 24 and arm.COUNTS["att_conf_prov_calls"] == 0
    assert (
        arm.COUNTS["att_stock_reasons"].get("conf_stock") == 24
        and (tb.COUNTS["asides"].get("conf_stock") or 0) - s0 == 24
    )
    d = cc.describe()
    assert (
        d["paths"] == {"offload_rows": 24}
        and d["stock"] == {"offload_rows": 24}
        and d["core"] == {}
        and cc.conf_path() == "offload_rows_stock"
    )
    assert arm.STATE["in_conf"] == 0
    cc.unbind()


def test_without_the_ablation_the_real_wrapper_reaches_the_provider_gate_inside_the_mark(monkeypatch):
    """On CPU, the wrapper falls back to upstream without counting a confidence call."""
    tb, arm, cc = _real_arm(monkeypatch, conf_stock=False)

    def orig(q, k, v, bias, mask, scale):
        return (q.clone(),)

    wrapper = arm.make_attn(orig)
    blocks = [
        types.SimpleNamespace(
            tri_att_start=types.SimpleNamespace(mha=_SiteMHA(wrapper)),
            tri_att_end=types.SimpleNamespace(mha=_SiteMHA(wrapper)),
        )
    ]
    model = types.SimpleNamespace(
        confidence_head=types.SimpleNamespace(pairformer_stack=type("Stack", (), {"blocks": blocks})())
    )
    cc.bind(model)
    _row_driver(model, n=64, rows=32)
    assert arm.COUNTS["att_stock_reasons"].get("cell_D8_cuda0") == 4 and not arm.COUNTS["att_stock_reasons"].get(
        "conf_stock"
    )
    d = cc.describe()
    assert (
        d["paths"] == {"offload_rows": 4}
        and d["unmarked"] == {"offload_rows": 4}
        and cc.conf_path() == "offload_rows_unmarked"
    )
    assert arm.STATE["in_conf"] == 0
    cc.unbind()

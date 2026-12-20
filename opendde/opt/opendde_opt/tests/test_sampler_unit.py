"""CPU tests for the OpenDDE diffusion-sampler optimizations."""

import hashlib
import importlib
import json
import os
import sys

import pytest

from opendde_opt import modes, ran, registry

OPT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UNIT = os.path.join(OPT, "forward", "fast_inference", "levers", "SAMPLER")
TP = os.path.join(UNIT, "third_party")
LEVERS = ("dit_attn_apb", "atom_attn_apb", "cond_dedupe", "dit_fused", "dit_lowp", "atom_fused", "dit_attn_exact")


def test_unit_files_and_notices_are_carried():
    for rel in ("odde_sampler.py", "odde_apb_bind.py", "LICENSE", "NOTICE", "third_party/opendde_fpf_ditfast/NOTICE"):
        assert os.path.isfile(os.path.join(UNIT, rel)), rel


def test_every_unit_lever_has_registry_pin_ran_and_ablation_rows():
    assert tuple(modes.SAMPLER_LEVERS) == LEVERS
    for lv in LEVERS:
        assert (
            lv in registry.LEVERS
            and registry.LEVERS[lv].kit == "fast_inference"
            and registry.LEVERS[lv].file.startswith(registry.SM)
        ), lv
        assert registry.PIN_STATUS[lv][0] == "tested", lv
        assert lv in ran.COUNTERS and lv not in ran.UNCOUNTED, lv
        assert lv in modes.LEVER_SWITCHES and modes.LEVER_SWITCHES[lv], lv
    assert registry.LEVERS["dit_attn_exact"].tier == "exact"
    assert all(registry.LEVERS[lv].tier == "tier2" for lv in LEVERS if lv != "dit_attn_exact")


def test_switch_words_are_in_the_pool_and_the_probe_is_a_test_hook():
    for k in (
        "ODDE_DIT_ATTN_FP16",
        "ODDE_ATOM_ATTN",
        "ODDE_COND_DEDUPE",
        "ODDE_DIT_FUSED",
        "ODDE_DIT_LOWP",
        "ODDE_ATOM_FUSED",
        "ODDE_DIT_ATTN_EXACT",
    ):
        assert k in modes.SAMPLER_SWITCHES and k in modes._ALL_SWITCHES, k
    assert "ODDE_SAMPLER_PROBE" in modes.TEST_HOOKS and "ODDE_SAMPLER_PROBE" in registry.KNOBS
    for ln in modes.LINES.values():
        assert "ODDE_SAMPLER_PROBE" not in ln.exports, ln.name


def test_dependents_leave_with_their_lever():
    ln = modes.LINES["LSTAR2A"]
    out = modes.line_without(ln, ("dit_attn_apb",))
    assert not {"dit_attn_apb", "dit_attn_fp16", "dit_fused", "dit_lowp"} & set(out.levers)
    for k in ("ODDE_DIT_ATTN", "ODDE_DIT_ATTN_FP16", "ODDE_DIT_FUSED", "ODDE_DIT_LOWP"):
        assert k not in out.exports and k in out.unset, k
    assert {"atom_attn_apb", "atom_fused", "cond_dedupe"} <= set(out.levers)
    out = modes.line_without(ln, ("atom_attn_apb",))
    assert not {"atom_attn_apb", "atom_fused"} & set(out.levers) and "dit_fused" in out.levers
    out = modes.line_without(ln, ("dit_lowp",))
    assert (
        "dit_fused" in out.levers
        and "dit_lowp" not in out.levers
        and out.exports.get("ODDE_DIT_FUSED") == "1"
        and "ODDE_DIT_LOWP" not in out.exports
    )
    out = modes.line_without(ln, ("cond_dedupe",))
    assert "cond_dedupe" not in out.levers and "ODDE_COND_DEDUPE" not in out.exports and "dit_fused" in out.levers


@pytest.fixture
def sampler_module(monkeypatch):
    for k in modes.SAMPLER_SWITCHES + ("ODDE_DIT_ATTN", "ODDE_SAMPLER_PROBE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.syspath_prepend(UNIT)
    sys.modules.pop("odde_sampler", None)
    m = importlib.import_module("odde_sampler")
    yield m
    sys.modules.pop("odde_sampler", None)


def test_requested_reads_the_kit_words(sampler_module, monkeypatch):
    m = sampler_module
    assert m.requested() == {}
    monkeypatch.setenv("ODDE_DIT_ATTN", "bf16")
    assert m.requested() == {}
    for k, v in modes._SP_FAST_EXPORTS.items():
        monkeypatch.setenv(k, v)
    assert set(m.requested()) == set(modes._SP_FAST_LEVERS)
    monkeypatch.setenv("ODDE_DIT_LOWP", "off")
    assert "dit_lowp" not in m.requested() and "dit_fused" in m.requested()
    monkeypatch.setenv("ODDE_DIT_ATTN", "exact")
    assert (
        "dit_attn_exact" in m.requested()
        and "dit_attn_apb" not in m.requested()
        and m.requested()["dit_attn_exact"] == "exact"
    )
    # `ODDE_DIT_ATTN_EXACT=1` also selects exact attention.
    monkeypatch.delenv("ODDE_DIT_ATTN")
    monkeypatch.setenv("ODDE_DIT_ATTN_EXACT", "1")
    assert m.requested().get("dit_attn_exact") == "exact"
    monkeypatch.setenv("ODDE_DIT_ATTN", "apb")
    assert m.requested().get("dit_attn_apb") == "fast" and "dit_attn_exact" not in m.requested()
    monkeypatch.setenv("ODDE_DIT_ATTN", "fpf_apb:fp16")
    assert m.requested().get("dit_attn_apb") == "fpf_apb:fp16"


def test_words_that_cannot_compose_refuse_by_name(sampler_module, monkeypatch):
    m = sampler_module
    monkeypatch.setenv("ODDE_DIT_LOWP", "fp16")
    with pytest.raises(RuntimeError, match="dit_lowp: requires the dit_fused optimization"):
        m.install(object())
    monkeypatch.delenv("ODDE_DIT_LOWP")
    monkeypatch.setenv("ODDE_DIT_FUSED", "1")
    with pytest.raises(RuntimeError, match="dit_fused: requires the dit_attn_apb optimization"):
        m.install(object())
    monkeypatch.setenv("ODDE_DIT_ATTN", "exact")
    with pytest.raises(RuntimeError, match="dit_fused: requires the dit_attn_apb optimization"):
        m.install(object())
    monkeypatch.delenv("ODDE_DIT_FUSED")
    monkeypatch.delenv("ODDE_DIT_ATTN")
    monkeypatch.setenv("ODDE_ATOM_FUSED", "1")
    with pytest.raises(RuntimeError, match="atom_fused: requires the atom_attn_apb optimization"):
        m.install(object())
    monkeypatch.delenv("ODDE_ATOM_FUSED")
    monkeypatch.setenv("ODDE_DIT_ATTN", "bogus_word")
    with pytest.raises(RuntimeError, match="dit_attn_apb: invalid ODDE_DIT_ATTN value bogus_word, expected a mode"):
        m.install(object())


def test_lines_never_set_two_token_attention_routes():
    from opt_core.kernels import apb

    for ln in modes.LINES.values():
        e = ln.exports
        assert "ODDE_DIT_ATTN_EXACT" not in e and "ODDE_DIT_ATTN_FP16" not in e, ln.name
        w = e.get("ODDE_DIT_ATTN")
        if w is not None:
            assert w in apb.TIER_WORDS, (ln.name, w)
            assert (w == "exact") == (ln.tier == "exact"), (ln.name, w, ln.tier)
        if e.get("ODDE_DIT_FUSED"):
            assert w in ("fast", "big"), ln.name
        if e.get("ODDE_ATOM_FUSED"):
            assert e.get("ODDE_ATOM_ATTN") in ("fast", "big"), ln.name
        if e.get("ODDE_DIT_LOWP"):
            assert e.get("ODDE_DIT_FUSED") == "1", ln.name
        if ln.name in modes.BIG_LINES and w is not None:
            assert w == modes.SAMPLER_BIG_WORD and e.get("ODDE_ATOM_ATTN") in (None, modes.SAMPLER_BIG_WORD), ln.name


def test_carried_kernel_files_are_the_donor_bytes_where_declared():
    donor = os.path.join(OPT, "..", "..", "protenix_v2", "opt", "forward", "flashpairformer", "third_party")
    if not os.path.isdir(donor):
        pytest.skip("the donor kit's tree is not beside this kit in this checkout")
    same = {
        "opendde_fpf_ditfast": ("protenix_fpf_ditfast", ["NOTICE"]),
    }
    for mine, (theirs, files) in same.items():
        for f in files:
            a = open(os.path.join(TP, mine, f), "rb").read()
            b = open(os.path.join(donor, theirs, f), "rb").read()
            assert a == b, f"{mine}/{f} differs from the donor's bytes"


def test_the_binding_imports_no_provider_row_and_carries_no_table():
    src = open(os.path.join(UNIT, "odde_apb_bind.py")).read()
    for banned in (
        "apb_triton",
        "atom_triton",
        "pf_triton",
        "carried_module(",
        "load_prebuilt",
        "ExtensionFileLoader",
        "CELLS",
    ):
        assert banned not in src, banned
    for used in ("KA.select(", "KA.pair_bias_attention(", "KA.atom_attention(", "KA.TIER_WORDS", "KA.STOCK_ROWS"):
        assert used in src, used
    assert sorted(os.listdir(TP)) == ["opendde_fpf_ditfast"], os.listdir(TP)
    pack = os.path.join(TP, "opendde_fpf_ditfast")
    for gone in ("kernels.py", "atom_kernels.py", "CELLS.json"):
        assert not os.path.exists(os.path.join(pack, gone)), gone
    for f, imp in (
        ("dit_fast.py", "from opt_core.kernels.apb.ditfast import kernels as K"),
        ("atom_fast.py", "from opt_core.kernels.apb.ditfast import atom_kernels as K2"),
    ):
        assert imp in open(os.path.join(pack, f)).read(), (f, imp)
    from opt_core.kernels.apb import ditfast as core_ditfast

    assert all(
        os.path.isfile(os.path.join(os.path.dirname(core_ditfast.__file__), f))
        for f in ("kernels.py", "atom_kernels.py")
    ), core_ditfast.__file__
    from opt_core.kernels import apb

    assert {"fast", "big", "exact"} <= set(apb.TIER_WORDS)
    for row in ("fpf_apb", "fpf_atom", "dit_exact"):
        assert row in apb.ROW_NAMES, row
    kit_stack = "torch2.7.1-cu126-sm90"
    assert kit_stack in apb.DIT_EXACT_ABIS, (kit_stack, apb.DIT_EXACT_ABIS)


@pytest.fixture
def bind_module(monkeypatch):
    for k in modes.SAMPLER_SWITCHES + ("ODDE_DIT_ATTN", "ODDE_SAMPLER_PROBE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.syspath_prepend(UNIT)
    for name in ("odde_apb_bind", "odde_sampler"):
        sys.modules.pop(name, None)
    B = importlib.import_module("odde_apb_bind")
    B.reset()
    yield B
    B.reset()
    for name in ("odde_apb_bind", "odde_sampler"):
        sys.modules.pop(name, None)


def test_dit_attn_exact_steps_aside_by_name_when_the_provider_names_the_stock_op(bind_module, monkeypatch):
    """Check that exact attention falls back to upstream when the dispatcher picks upstream SDPA."""
    B = bind_module
    KA = B.KA
    monkeypatch.setattr(B.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(B, "_cc", lambda: (8, 0))
    asked = []

    def stock_naming_select(cc, dtype, cell, n_tokens, *, word, **kw):
        asked.append((cc, dtype, cell, n_tokens, word, kw.get("samples"), kw.get("stack")))
        return KA.Selection(
            "sdpa", "auto", word, "8.0|fp32|dit_h16d48|S5|N<=800|eager|fwd", True, kw.get("stack"), True, "stock", None,
            True, True, 1.0, None, "exact: no vouched kernel row on this stack: the stock op", None,
        )

    monkeypatch.setattr(KA, "select", stock_naming_select)
    monkeypatch.setattr(KA, "stack_word", lambda *a, **k: "A100:torch2.7.1+cu126/3.3.1/cueq0.10.0")
    monkeypatch.setattr(KA, "dit_exact_abi", lambda: "torch2.7.1-cu126-sm80")
    monkeypatch.setenv("ODDE_DIT_ATTN", "exact")
    prim = sys.modules.get("opendde.model.modules.primitives")
    orig_attention = getattr(prim, "_attention", None)
    marker = B.install_exact()
    assert (
        marker.startswith("DITATTN:aside(provider_exact_names_stock:sdpa:auto@sm80")
        and "falling back to the original fp32 SDPA attention" in marker
    ), marker
    assert asked and asked[0][4] == "exact" and asked[0][2] == "dit_h16d48" and asked[0][6] is not None
    assert (
        B.COUNTS["exact"]["aside"] == "provider_exact_names_stock:sdpa:auto@sm80"
        and B.COUNTS["exact"]["installed"] is False
    )
    if prim is not None:
        assert prim._attention is orig_attention
    assert B.install_exact() == marker
    monkeypatch.delenv("ODDE_DIT_ATTN")
    monkeypatch.setenv("ODDE_DIT_ATTN_EXACT", "1")
    assert B.word("dit") == "exact"
    S = importlib.import_module("odde_sampler")
    monkeypatch.setitem(sys.modules, "odde_sampler", S)
    rep = S.install(model=None)
    assert "dit_attn_exact" not in rep["installed"] and rep["aside"] == {
        "dit_attn_exact": "provider_exact_names_stock:sdpa:auto@sm80"
    }, rep
    from opendde_opt import ran

    monkeypatch.setitem(sys.modules, "odde_apb_bind", B)
    engaged, why = ran.engagement("dit_attn_exact", {"det": True, "n_gpu": 1, "token_floors": {"item": 600}})
    assert engaged is False and why.startswith("aside:provider_exact_names_stock:sdpa:auto@sm80"), why


def test_apb_dit_attention_call_forms_the_rows_do_not_serve_step_aside_by_name_to_the_stock_forward(
    bind_module, monkeypatch
):
    """Check that unsupported attention call forms fall back to the upstream forward."""
    import types
    import torch

    B = bind_module

    class StubAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.num_heads, self.c_hidden, self.gating = 16, 48, True
            self.linear_q = torch.nn.Linear(8, 16 * 48, bias=False)
            self.linear_k = self.linear_v = self.linear_g = self.linear_q
            self.linear_o = torch.nn.Linear(16 * 48, 8, bias=False)
            self.seen = []

        def forward(
            self,
            q_x,
            kv_x,
            attn_bias=None,
            trunked_attn_bias=None,
            n_queries=None,
            n_keys=None,
            inf=1e10,
            inplace_safe=False,
            chunk_size=None,
        ):
            self.seen.append(
                dict(
                    n_queries=n_queries,
                    bias=None if attn_bias is None else tuple(attn_bias.shape),
                    trunked=trunked_attn_bias is not None,
                )
            )
            return q_x * 2.0 + (0.0 if attn_bias is None else float(attn_bias.sum()))

    att = StubAttention()
    st = B.COUNTS["dit"]
    fwd = B._make_dit_forward(att)
    q = torch.randn(5, 32, 8)
    out = fwd(q, q, attn_bias=torch.zeros(1, 16, 32, 32), n_queries=32, n_keys=128)
    assert (
        torch.equal(out, att(q, q, attn_bias=torch.zeros(1, 16, 32, 32), n_queries=32, n_keys=128))
        and att.seen[-1]["n_queries"] == 32
    )
    out = fwd(q, q, attn_bias=None)
    assert torch.equal(out, q * 2.0) and att.seen[-1]["bias"] is None
    b = torch.ones(5, 1, 32, 32)
    assert torch.equal(fwd(q, q, attn_bias=b), att(q, q, attn_bias=b))
    assert torch.equal(fwd(q, q, attn_bias=torch.ones(1, 7, 32, 32)), att(q, q, attn_bias=torch.ones(1, 7, 32, 32)))
    kv = torch.randn(3, 32, 8)
    assert torch.equal(
        fwd(q, kv, attn_bias=torch.zeros(1, 16, 32, 32)), att(q, kv, attn_bias=torch.zeros(1, 16, 32, 32))
    )
    assert (
        B.asides("dit")
        == {"local_attention": 1, "no_bias": 1, "per_sample_bias": 1, "bias_shape": 1, "qkv_sample_dims": 1}
        and st["calls"] == 0
        and st["asides"] == 5
    )
    assert set(B.asides("dit")) <= set(B.ASIDE_WORDS["dit"])
    att2 = StubAttention()
    att2.num_heads, att2.c_hidden = 4, 32
    afwd = B._make_atom_forward(att2)
    assert torch.equal(
        afwd(q, q, attn_bias=torch.zeros(1, 4, 32, 32)), att2(q, q, attn_bias=torch.zeros(1, 4, 32, 32))
    ) and B.asides("atom") == {"call_form": 1}
    from opendde_opt import ran, report

    acc = types.ModuleType("odde_accel_v2")
    acc.STATS = {
        "dit_attn": {"bf16_calls": 0},
        "apb_state_dit": st,
        "apb_state_atom": B.COUNTS["atom"],
        "apb_launch": B.LAUNCHES,
    }
    monkeypatch.setitem(sys.modules, "odde_accel_v2", acc)
    engaged, why = ran.engagement("dit_attn_apb", {"det": False, "n_gpu": 1, "token_floors": {"item": 600}})
    assert engaged is False and why.startswith(
        "asides=bias_shape:1,local_attention:1,no_bias:1,per_sample_bias:1,qkv_sample_dims:1 ("
    ), why
    ev = report.lever_evidence("dit_attn_apb", {"accel_v2": {"apb_state_dit": dict(st)}})
    assert (
        ev.get("calls") == 0
        and ev.get("asides") == "bias_shape:1,local_attention:1,no_bias:1,per_sample_bias:1,qkv_sample_dims:1"
    ), ev
    monkeypatch.setitem(st, "calls", 3)
    monkeypatch.setitem(st, "word", "fast")
    monkeypatch.setitem(st, "rows", {"fpf_apb:fp16": 3})
    assert ran.engagement("dit_attn_apb", {"det": False, "n_gpu": 1, "token_floors": {"item": 600}}) == (True, None)
    ev = report.lever_evidence("dit_attn_apb", {"accel_v2": {"apb_state_dit": dict(st)}})
    assert ev.get("word") == "fast" and ev.get("rows") == "fpf_apb:fp16:3" and ev.get("calls") == 3, ev


def test_selection_keys_a_dtype_without_a_measured_family_on_the_fp32_statement_cell_and_names_it(
    bind_module, monkeypatch
):
    """Check that a dtype missing from the kernel table is looked up as fp32, with a note."""
    B = bind_module
    KA = B.KA
    monkeypatch.setattr(B, "_cc", lambda: (9, 0))
    seen = []

    def sel(cc, dtype, cell, n_tokens, *, word, **kw):
        seen.append((dtype, cell, n_tokens, word, kw.get("samples"), kw.get("timing"), kw.get("stack")))
        return KA.Selection(
            "fpf_apb", "fp16", word, "9.0|fp32|dit_h16d48|S5|N<=800|eager|fwd", True, None, True, "tolerance", None,
            False, True, 3.0, None, "fast winner", None,
        )

    monkeypatch.setattr(KA, "select", sel)
    monkeypatch.setattr(
        KA,
        "cell_family",
        lambda cc, dtype, cell, timing="eager": {} if KA.dtype_word(dtype) == "fp16" else {(5, 800): "k"},
    )
    B.COUNTS["dit"]["word"] = "fast"
    s1 = B.selection("dit", 5, 800, "fp16", False)
    assert seen[-1][:4] == ("fp32", "dit_h16d48", 800, "fast") and seen[-1][6] is None
    assert any(n.startswith("cell_dtype=fp32(for fp16 operands") for n in B.COUNTS["dit"]["notes"])
    assert B.selection("dit", 5, 800, "fp16", False) is s1 and len(seen) == 1
    B.selection("dit", 5, 800, "fp16", True)
    assert seen[-1][5] == "graph"
    B.COUNTS["atom"]["word"] = "big"
    B.selection("atom", 5, 4096, "fp32", False)
    assert seen[-1][:5] == ("fp32", "atom_h4d32w32x128", 512, "big", 5)

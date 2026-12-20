"""CPU tests for the `dit_apb` pair-bias attention hook, using a stub kernel module."""

import importlib
import math
import types

import pytest
import torch

from atlasfold_opt import modes, registry
from atlasfold_opt.hooks import installers


def _restore(cls, attr):
    fn = getattr(cls, attr)
    while getattr(fn, "__wrapped_stock__", None) is not None:
        fn = fn.__wrapped_stock__
    setattr(cls, attr, fn)


def test_row_registry_installer():
    for mode in (modes.FAST, modes.BIG, modes.EXACT):
        row = modes.MODES[mode]
        assert "dit_apb" in row, mode
        for earlier in ("sampler_hoist", "atom_kdedup") + (("atom_sdpa",) if mode != modes.EXACT else ()):
            assert row.index(earlier) < row.index("dit_apb"), (mode, earlier)
    assert registry.LEVERS["dit_apb"]["cls"] == "fast"
    assert "dit_apb" in installers()


def test_the_word_is_the_modes_tier_word_no_kit_table(monkeypatch):
    from atlasfold_opt.hooks import dit_apb as H

    src = open(H.__file__).read()
    for gone in ("(9, 0)", "(8, 0)"):
        assert gone not in src, gone
    monkeypatch.delenv(H.ENV, raising=False)
    monkeypatch.setitem(H._STATE, "override", None)
    assert H.tier_word("fast") == "fast" and H.tier_word("big") == "big" and H.tier_word("exact") == "exact"
    assert H.word("fast") == "fast" and H.word("big") == "big" and H.word("exact") == "exact"
    monkeypatch.setenv(H.ENV, "l3a")
    assert H.word("fast") == "l3a"
    monkeypatch.setenv(H.ENV, "0")
    assert H.word("big") == ""
    monkeypatch.setenv(H.ENV, " ")
    assert H.word("big") == "big"


def test_expected_words_are_the_module_literals():
    from atlasfold_opt.hooks import dit_apb

    assert tuple(registry.LEVERS["dit_apb"]["expected"]) == dit_apb.EXPECTED
    src = open(dit_apb.__file__).read()
    for word in dit_apb.EXPECTED:
        if word.endswith(":"):
            assert f'"{word}" +' in src or f"'{word}' +" in src, word
        else:
            assert f'ledger.fallback("{word}")' in src, word


def test_sampler_hoist_knows_the_wrapper():
    from atlasfold_opt.hooks import sampler_hoist

    assert "Attention.forward[atlasfold_opt:dit_apb]" in sampler_hoist.DIT_BIAS_WRAPPERS
    assert "Attention.forward[atlasfold_opt:dit_apb]" in sampler_hoist.ATOM_BIAS_WRAPPERS


class _Refusal(Exception):
    def __init__(self, kind, row=None, fallback=None):
        super().__init__(kind)
        self.kind, self.row, self.fallback = kind, row, fallback


ROWS_OF_TIER = {"fast": "fpf_apb", "big": "apb_attn"}


def _double(refuse_rows=(), refuse_words=(), exact_row=None):
    """Return a stub `apb` kernel module that computes pair-bias attention in fp32."""
    calls, selects = [], []
    TIER_WORDS = ("fast", "exact", "faithful", "big")
    EXACT_ROWS = ("dit_exact",)
    STOCK_ROWS = ("sdpa", "sdpa_upcast", "naive")

    def dtype_word(dt):
        s = str(dt).replace("torch.", "")
        return {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32", "float64": "fp64"}.get(s, s)

    def _sel(word):
        if word in refuse_words:
            raise _Refusal(f"unknown_word:{word}", row=word, fallback=None)
        if word == "exact":
            row, variant = exact_row or ("sdpa", "auto")
            return types.SimpleNamespace(
                row=row,
                variant=variant,
                cls=("exact" if row in EXACT_ROWS else "stock"),
                word=word,
                exact_vs=("sdpa_upcast" if row in EXACT_ROWS else None),
                reason="cell_hit; exact vouch not recorded on TEST:stack" if row not in EXACT_ROWS else "cell_hit",
            )
        row = ROWS_OF_TIER.get(word, word)
        r, _, v = row.partition(":")
        return types.SimpleNamespace(
            row=r,
            variant=(v or None),
            cls=("tol" if r not in STOCK_ROWS else "stock"),
            word=word,
            exact_vs=None,
            reason="cell_hit",
        )

    def select(
        cc,
        dtype,
        cell,
        n_tokens,
        *,
        word,
        samples=1,
        capture=False,
        head_dim=None,
        heads=None,
        stack=None,
        abi=None,
        **kw,
    ):
        assert cell == "dit_h16d48" and isinstance(cc, tuple) and dtype in ("bf16", "fp16", "fp32")
        selects.append((word, dtype, n_tokens, samples, capture, stack))
        return _sel(word)

    def pair_bias_attention(
        q,
        k,
        v,
        bias,
        key_mask=None,
        gate=None,
        *,
        word=None,
        selection=None,
        layout="shnd",
        cell=None,
        cache=None,
        capture=False,
        **kw,
    ):
        sel = selection or _sel(word)
        arm = sel.row + ((":" + sel.variant) if sel.variant else "")
        if sel.row in refuse_rows or arm in refuse_rows:
            raise _Refusal("cc:0.0_not_admitted", row=sel.row, fallback="sdpa")
        assert layout == "shnd" and key_mask is None and gate is None
        calls.append((tuple(q.shape), tuple(bias.shape), arm, word))
        s = torch.einsum("nhqd,nhkd->nhqk", q.float(), k.float()) / math.sqrt(q.shape[-1]) + bias.float()
        out = torch.einsum("nhqk,nhkd->nhqd", torch.softmax(s, -1), v.float()).to(q.dtype)
        return out, sel

    return types.SimpleNamespace(
        pair_bias_attention=pair_bias_attention,
        select=select,
        dtype_word=dtype_word,
        Refusal=_Refusal,
        SERVES_CPU=True,
        TIER_WORDS=TIER_WORDS,
        EXACT_ROWS=EXACT_ROWS,
        STOCK_ROWS=STOCK_ROWS,
        stack_word=lambda dev=None: "TEST:stack",
        dit_exact_abi=lambda: "torchT-cuC-sm0",
        calls=calls,
        selects=selects,
    )


def _install_with(monkeypatch, double, mode="fast"):
    import opt_core.kernels as K
    from atlasfold_opt.hooks import dit_apb

    # Patch the package attribute, which `from opt_core.kernels import apb` reads first.
    monkeypatch.setattr(K, "apb", double, raising=False)
    return dit_apb.install(mode, "atlasfold-opt", {})


def _dit_inputs(B, N, L, C, H, dtype=torch.bfloat16):
    a = torch.randn(B, N, L, C).to(dtype)
    # [B, 1, 1, L], as SelfAttention passes it.
    mask = torch.ones(B, 1, 1, L, dtype=torch.bool)
    mask[..., L - 3 :] = False
    pb = torch.randn(B, 1, H, L, L).to(dtype)  # [B, 1, H, L, L], shared over N.
    return a, mask, pb


@pytest.mark.parametrize("mode", ["fast", "big"])
def test_tier_word_serves_the_folded_statement_equal_to_stock(monkeypatch, mode):
    from atlasfold_opt.hooks import dit_apb

    att = importlib.import_module(dit_apb.TARGET)
    monkeypatch.delenv("AFO_DIT_APB_WORD", raising=False)
    dit_apb._STATE["override"] = None
    _restore(att.Attention, "forward")
    stock = att.Attention.forward
    dbl = _double()
    ins = _install_with(monkeypatch, dbl, mode)
    try:
        assert ins.applied and ins.lever == "dit_apb" and ins.facts["word"] == mode and ins.facts["tier"] == mode
        torch.manual_seed(0)
        C, H, L = 64, 4, 24
        m = att.Attention(C, H).to(torch.bfloat16).eval()
        for B, N in ((1, 3), (2, 2)):
            a, mask, pb = _dit_inputs(B, N, L, C, H)
            with torch.no_grad():
                ref = stock(m, a, a, mask, pb)
                out = m(a, a, mask, pb)
            assert out.shape == ref.shape == (B, N, L, C) and out.dtype == ref.dtype
            assert (out.float() - ref.float()).abs().max().item() <= 2e-2 * ref.float().abs().max().item()
        want = ROWS_OF_TIER[mode]
        assert (
            dbl.calls
            and all(c[1] == (1, H, L, L) and c[2] == want and c[3] == mode for c in dbl.calls)
            and len(dbl.calls) == 1 + 2
        )
        assert all(s[0] == mode for s in dbl.selects) and len(dbl.selects) == 2
        line = ins.lines[0]()
        for tok in (
            "name=LOCAL.atlasfold.dit_apb", "served=2", f"word={mode}", f"row={want}", f"rows={want}:2",
            f"plan=24e:{want}", "refused=none", "cls=tol",
        ):
            assert tok in line, (tok, line)
        assert "eager_min_tokens" not in line and "eager_small" not in line
        s = torch.randn(1, L, C).to(torch.bfloat16)
        m3 = torch.ones(1, 1, L, dtype=torch.bool)
        with torch.no_grad():
            assert torch.equal(m(s, s, m3, None), stock(m, s, s, m3, None))
        assert "rank:1" in ins.lines[0]()
        a, mask, pb = _dit_inputs(1, 2, L, C, H)
        maskn = torch.rand(1, 2, 1, L) > 0.3
        maskn[..., 0] = True
        with torch.no_grad():
            assert torch.equal(m(a, a, maskn, pb), stock(m, a, a, maskn, pb))
        assert "bias_form:1" in ins.lines[0]()
        m32 = att.Attention(C, H).eval()
        a32, mask32, pb32 = _dit_inputs(1, 2, L, C, H, torch.float32)
        with torch.no_grad():
            out32 = m32(a32, a32, mask32, pb32)
            ref32 = stock(m32, a32, a32, mask32, pb32)
        assert (out32 - ref32).abs().max().item() <= 1e-4 * max(
            1.0, ref32.abs().max().item()
        ) and "24e:fp32" in ins.lines[0]()
        monkeypatch.setenv("AFO_DIT_APB_WORD", "0")
        with torch.no_grad():
            assert torch.equal(m(a, a, mask, pb), stock(m, a, a, mask, pb))
        assert "disabled:1" in ins.lines[0]()
        assert ins.gates[0]().ok
    finally:
        _restore(att.Attention, "forward")
        dit_apb._STATE["override"] = None


def test_a_row_refusing_at_launch_follows_the_providers_named_fallback_once(monkeypatch):
    from atlasfold_opt.hooks import dit_apb

    att = importlib.import_module(dit_apb.TARGET)
    monkeypatch.delenv("AFO_DIT_APB_WORD", raising=False)
    dit_apb._STATE["override"] = None
    _restore(att.Attention, "forward")
    stock = att.Attention.forward
    dbl = _double(refuse_rows=("fpf_apb",))
    ins = _install_with(monkeypatch, dbl, "fast")
    try:
        C, H, L = 64, 4, 16
        m = att.Attention(C, H).to(torch.bfloat16).eval()
        a, mask, pb = _dit_inputs(1, 2, L, C, H)
        with torch.no_grad():
            for _ in range(3):
                out = m(a, a, mask, pb)
                ref = stock(m, a, a, mask, pb)
                assert (out.float() - ref.float()).abs().max().item() <= 2e-2 * ref.float().abs().max().item()
        line = ins.lines[0]()
        assert (
            "served=3" in line
            and "rows=sdpa:3" in line
            and "refused=fpf_apb:cc:0.0_not_admitted->sdpa" in line
            and "plan=16e:sdpa" in line
        ), line
        assert all(c[2] == "sdpa" for c in dbl.calls) and ins.gates[0]().ok
    finally:
        _restore(att.Attention, "forward")
        dit_apb._STATE["override"] = None


def test_a_refused_word_steps_aside_by_name(monkeypatch):
    from atlasfold_opt.hooks import dit_apb

    att = importlib.import_module(dit_apb.TARGET)
    monkeypatch.setenv("AFO_DIT_APB_WORD", "dit_exact")
    dit_apb._STATE["override"] = None
    _restore(att.Attention, "forward")
    stock = att.Attention.forward
    ins = _install_with(monkeypatch, _double(refuse_rows=("dit_exact", "sdpa")), "fast")
    try:
        C, H, L = 64, 4, 16
        m = att.Attention(C, H).to(torch.bfloat16).eval()
        a, mask, pb = _dit_inputs(1, 2, L, C, H)
        with torch.no_grad():
            for _ in range(3):
                assert torch.equal(m(a, a, mask, pb), stock(m, a, a, mask, pb))
        line = ins.lines[0]()
        for tok in (
            "fallback_by=refused:dit_exact:3",
            "refused=dit_exact:cc:0.0_not_admitted->sdpa,sdpa:cc:0.0_not_admitted",
            "served=0",
            "word=dit_exact",
            "state=skipped reason=all_fallback:refused:dit_exact",
            "plan=16e:refused/dit_exact",
            "rows=none",
        ):
            assert tok in line, (tok, line)
        assert " row=" not in line
        assert ins.gates[0]().ok
    finally:
        _restore(att.Attention, "forward")
        dit_apb._STATE["override"] = None


def test_exact_tier_serves_nothing_unvouched_bitwise_stock(monkeypatch):
    """Check that `exact` mode runs upstream's attention when no kernel is verified bit-identical to it."""
    from atlasfold_opt.hooks import dit_apb

    att = importlib.import_module(dit_apb.TARGET)
    monkeypatch.delenv("AFO_DIT_APB_WORD", raising=False)
    for exact_row, why in (
        (None, "vouch_not_recorded_on:TEST:stack"),
        (("dit_exact", None), "dit_exact_replicates:sdpa_upcast"),
    ):
        dit_apb._STATE["override"] = None
        _restore(att.Attention, "forward")
        stock = att.Attention.forward
        dbl = _double(exact_row=exact_row)
        ins = _install_with(monkeypatch, dbl, "exact")
        try:
            assert ins.applied and ins.facts["word"] == "exact" and ins.facts["tier"] == "exact"
            C, H, L = 64, 4, 16
            m32 = att.Attention(C, H).eval()
            for B, N in ((1, 3), (2, 2)):
                a, mask, pb = _dit_inputs(B, N, L, C, H, torch.float32)
                with torch.no_grad():
                    assert torch.equal(m32(a, a, mask, pb), stock(m32, a, a, mask, pb))
            assert not dbl.calls
            assert dbl.selects and all(s[0] == "exact" and s[5] == "TEST:stack" for s in dbl.selects)
            line = ins.lines[0]()
            arm = "sdpa:auto" if exact_row is None else "dit_exact"
            for tok in (
                "served=0",
                f"state=skipped reason=all_fallback:stock_row:{arm}",
                "word=exact",
                f"plan=16e:fp32:stock_row/{arm}",
                f"refused=exact_word:{why}",
            ):
                assert tok in line, (tok, line)
            assert ins.gates[0]().ok
        finally:
            _restore(att.Attention, "forward")
            dit_apb._STATE["override"] = None


def test_exact_mode_refuses_a_tolerance_word_by_name(monkeypatch):
    from atlasfold_opt.hooks import dit_apb

    att = importlib.import_module(dit_apb.TARGET)
    _restore(att.Attention, "forward")
    try:
        for w in ("l3a", "fast", "sdpa:cudnn"):
            monkeypatch.setenv("AFO_DIT_APB_WORD", w)
            dit_apb._STATE["override"] = None
            ins = _install_with(monkeypatch, _double(), "exact")
            assert not ins.applied and ins.reason == f"not_an_exact_word:{w}"
            assert getattr(att.Attention.forward, "__wrapped_stock__", None) is None
        monkeypatch.setenv("AFO_DIT_APB_WORD", "0")
        dit_apb._STATE["override"] = None
        ins = _install_with(monkeypatch, _double(), "exact")
        assert ins.applied and ins.facts["word"] == "off"
    finally:
        _restore(att.Attention, "forward")
        dit_apb._STATE["override"] = None


def test_graph_context_selects_the_graph_cells(monkeypatch):
    """Check that kernel selection during graph warm-up or capture passes `capture=True`."""
    from atlasfold_opt.hooks import dit_apb

    att = importlib.import_module(dit_apb.TARGET)
    monkeypatch.delenv("AFO_DIT_APB_WORD", raising=False)
    dit_apb._STATE["override"] = None
    _restore(att.Attention, "forward")
    dbl = _double()
    state = {"g": False}
    monkeypatch.setattr(dit_apb, "graph_context", lambda t: state["g"])
    ins = _install_with(monkeypatch, dbl, "fast")
    try:
        C, H, L = 64, 4, 16
        m = att.Attention(C, H).to(torch.bfloat16).eval()
        a, mask, pb = _dit_inputs(1, 2, L, C, H)
        with torch.no_grad():
            m(a, a, mask, pb)
            state["g"] = True
            m(a, a, mask, pb)
            m(a, a, mask, pb)
        caps = [s[4] for s in dbl.selects]
        assert caps == [False, True], caps
        line = ins.lines[0]()
        assert "plan=16e:fpf_apb,16g:fpf_apb" in line and "served=3" in line, line
        assert ins.gates[0]().ok
    finally:
        _restore(att.Attention, "forward")
        dit_apb._STATE["override"] = None


def test_the_override_and_the_off_switch(monkeypatch):
    from atlasfold_opt.hooks import dit_apb

    monkeypatch.delenv("AFO_DIT_APB_WORD", raising=False)
    try:
        dit_apb._STATE["override"] = None
        dit_apb._STATE["mode"] = "big"
        assert dit_apb.word() == "big"
        dit_apb._STATE["override"] = "apb_attn"
        assert dit_apb.word() == "apb_attn"
        dit_apb._STATE["override"] = None
        monkeypatch.setenv("AFO_DIT_APB_WORD", "off")
        assert dit_apb.word() == ""
    finally:
        dit_apb._STATE["override"] = None
        dit_apb._STATE["mode"] = None

"""Tests for the triangle-attention dispatcher, without a GPU."""

import os

import re

import pytest

from openfold3_opt import modes, of3_triattn as T3, registry, stack
from opt_core.kernels import triattn as T

H100, A100 = (9, 0), (8, 0)
HOME = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OF3_STACK = "torch2.10.0+cu128-cpython-311-x86_64-linux-gnu-sm90"
# Torch ABI without a prebuilt sm_90a extension.
NO_PREBUILT_STACK = "torch0.0.0+none-cpython-311-x86_64-linux-gnu-sm90"


def _router(word, stack=OF3_STACK, **kw):
    r = T3.Router("t", word, **kw)
    r._stack_key = stack  # Stub the torch ABI key that `cuda_sm90a` would report.
    return r


def test_pair_spec_grammar():
    assert T3.parse_pair_spec("provider") == "fast" == T3.TIER_PAIR
    assert T3.parse_pair_spec("provider:k2b") == "k2b"
    assert T3.parse_pair_spec(" provider:exact_headsplit ") == "exact_headsplit"
    assert T3.parse_pair_spec("provider:k2b@m128r2") == "k2b@m128r2"
    for bad in ("", "flash_triattn", "provider:", "prov"):
        with pytest.raises(ValueError):
            T3.parse_pair_spec(bad)


def test_call_form_names():
    assert T3.FORM_KEYPAD == "keypad" and T3.FORM_BIAS == "bias_only"


def _cc_str(cc):
    return cc if isinstance(cc, str) else f"{cc[0]}.{cc[1]}"


@pytest.mark.parametrize(
    "stack,facts",
    [
        (OF3_STACK, (H100, "bf16", 32, 4, 384, False, "keypad")),
        (OF3_STACK, (H100, "bf16", 32, 4, 511, False, "keypad")),
        (OF3_STACK, (H100, "bf16", 32, 4, 768, False, "keypad")),
        (OF3_STACK, (H100, "bf16", 32, 4, 1152, False, "keypad")),
        (OF3_STACK, (H100, "bf16", 32, 4, 2000, False, "keypad")),
        (NO_PREBUILT_STACK, (H100, "bf16", 32, 4, 384, False, "keypad")),
        (NO_PREBUILT_STACK, (H100, "bf16", 32, 4, 768, False, "keypad")),
        (NO_PREBUILT_STACK, (H100, "bf16", 32, 4, 1152, False, "keypad")),
        (OF3_STACK, (H100, "bf16", 16, 4, 384, False, "keypad")),
        (OF3_STACK, (H100, "bf16", 16, 4, 1152, False, "keypad")),
        (OF3_STACK, (H100, "bf16", 32, 4, 768, False, "bias_only")),
        (OF3_STACK, (A100, "bf16", 32, 4, 768, False, "keypad")),
        (OF3_STACK, (A100, "bf16", 16, 4, 768, False, "keypad")),
    ],
)
def test_pair_router_serves_the_providers_tier_word_row(stack, facts):
    cc, dt, d, h, n, _grad, form = facts
    r = _router("fast", stack=stack)
    hit = r._select(facts)
    assert hit[0] == "row", hit
    sel = hit[1]
    assert sel.cls in ("fast", "exact") and sel.row in T.ROW_NAMES and sel.row not in ("cueq", "ds4sci", "sdpa"), (
        T.describe(sel)
    )
    want = T.select(_cc_str(cc), dt, d, h, n, word="fast", stack=stack if cc == H100 else None, form=form)
    assert sel.row == want.row and sel.cell == want.cell, (T.describe(sel), T.describe(want))
    assert sel.cell in r.cells and r.cells[sel.cell] == sel.row
    assert r._select(facts) is hit


def test_the_big_lines_word_is_the_providers_big_tier():
    from openfold3_opt import _core_gate

    assert T3.parse_pair_spec("provider:big") == "big" and "big" in T.TIER_WORDS
    pin = _core_gate.read_table(os.path.join(HOME, "opt", "pyproject.toml"), "tool.opt_core")
    assert _core_gate.version_tuple(pin["version"]) >= (0, 5, 114, 0), pin
    for cc, stack in ((H100, OF3_STACK), (A100, None)):
        for d in (32, 16):
            for n in (400, 1200, 2000):
                b = _router("big", stack=stack)._select((cc, "bf16", d, 4, n, False, "keypad"))
                f = _router("fast", stack=stack)._select((cc, "bf16", d, 4, n, False, "keypad"))
                assert b[0] == f[0] == "row" and b[1].row == f[1].row, (cc, d, n, T.describe(b[1]), T.describe(f[1]))


def test_this_stacks_rows_at_these_shapes():
    for n, row in (
        (400, "cuda_sm90a"),
        (511, "cuda_sm90a"),
        (512, "triattn_native"),
        (800, "triattn_native"),
        (1200, "triattn_native"),
        (2000, "triattn_native"),
    ):
        sel = _router("fast")._select((H100, "bf16", 32, 4, n, False, "keypad"))[1]
        assert sel.row == row, (n, T.describe(sel))
    for cc in (H100, A100):
        for d in (32, 16):
            for n in (400, 800, 1200, 2000):
                sel = _router("fast")._select((cc, "bf16", d, 4, n, False, "keypad"))[1]
                assert sel.measured or "beyond_measured" not in (sel.reason or ""), (cc, d, n, T.describe(sel))


def test_exact_router_defers_to_the_providers_exact_word():
    r = _router("exact")
    for cc in (H100, A100):
        for d, n in ((32, 768), (32, 1152), (32, 1536), (16, 768)):
            s = r._select((cc, "bf16", d, 4, n, False, "keypad"))[1]
            p = T.select(_cc_str(cc), "bf16", d, 4, n, word="exact", form="keypad")
            assert s.row == p.row and s.cls == p.cls and s.cls in ("exact", "stock"), (cc, d, n, T.describe(s))
            if s.cls == "exact":
                assert s.exact_vs in ("cueq", "ds4sci", "sdpa"), T.describe(s)
            else:
                assert s.row in ("cueq", "ds4sci", "sdpa"), T.describe(s)


def test_a_row_that_cannot_serve_is_refused_by_name_with_the_cells_fallback(capsys):
    r = _router("cuda_sm90a", stack=NO_PREBUILT_STACK)
    hit = r._select((H100, "bf16", 32, 4, 768, False, "keypad"))
    assert (
        hit[0] == "fallback" and hit[1].startswith("no_prebuilt:") and hit[2] in T.ROW_NAMES and hit[2] != "cuda_sm90a"
    ), hit
    assert "not supported" in capsys.readouterr().err
    hit = _router("cuda_sm90a")._select((A100, "bf16", 32, 4, 768, False, "keypad"))
    assert (
        hit[0] == "fallback" and isinstance(hit[1], str) and hit[1] and hit[2] in T.ROW_NAMES and hit[2] != "cuda_sm90a"
    ), hit


def test_census_fields():
    r = _router("fast", stack=NO_PREBUILT_STACK)
    r._select((H100, "bf16", 32, 4, 384, False, "keypad"))
    r._bump(r.served, "k2b")
    r._bump(r.served, "k2b")
    r._bump(r.refused, "smem")
    r.fallback_calls = 1
    f = r.fields()
    assert re.match(
        r"^word=fast rows=k2b:2 fallback=1 fallback:smem=1 cells=9\.0\|bf16\|D32\|H4\|[^|:]+\|fwd:[A-Za-z0-9_]+", f
    ), f
    e = _router("exact", prove_exact=True)
    e.proven[((H100, "bf16", 32, 4, 612, False, "keypad"), (1, 612), True)] = True
    assert e.fields().endswith("proven=S612 bits_differ=none"), e.fields()


def test_wiring():
    fast, exact = modes.LINES[("fast", None)], modes.LINES[("exact", "cueq")]
    assert (
        fast.env["OPENFOLD3_OPT_PAIR_CORE"] == "provider"
        and "triatt_provider" in fast.levers
        and fast.levers.index("triatt_provider") == fast.levers.index("triatt_block") + 1
    )
    assert (
        exact.env["OPENFOLD3_OPT_TRIATT_EXACT"] == "1"
        and "triatt_exact" in exact.levers
        and "triatt_exact" not in fast.levers
    )
    assert (
        modes.LEVER_SWITCHES["triatt_provider"] == ("OPENFOLD3_OPT_PAIR_CORE",)
        and modes.LEVER_SWITCHES["triatt_exact"] == modes.TRIATT_EXACT_ENVS
    )
    assert (
        modes.LEVERS_OFF_TAKES["triatt_block"] == ("triatt_provider",)
        and modes.TRIATT_EXACT_ENVS in modes.CELL_FAMILIES
    )
    assert (
        registry.LEVERS["triatt_provider"].tier == registry.TOLERANCE
        and registry.LEVERS["triatt_exact"].tier == registry.EXACT
    )
    assert "triatt_provider" in stack._PROBES and "triatt_exact" in stack._PROBES
    # The triangle-attention dispatcher must stay a package module, since a top-level `triattn`
    # module would shadow the bundled package.
    assert (
        stack.CORE_CELL_LEVERS["triatt_provider"] == ("fpf_triatt_k2b", "flash_triattn")
        and "triatt_exact" not in stack.CORE_CELL_LEVERS
    )
    hook = open(
        os.path.join(os.path.dirname(__file__), "..", "hooks", "cells", "sitecustomize.py"), encoding="utf-8"
    ).read()
    assert '"OPENFOLD3_OPT_TRIATT_EXACT"' in hook and "triatt_exact.install()" in hook
    home = os.path.join(os.path.dirname(__file__), "..", "..", "..")
    from openfold3_opt.tests import _stubs

    home = _stubs.tree_home()
    r = modes.resolve("fast", home, environ={"MODEL_OPT_LEVERS_OFF": "triatt_provider"}, n_tokens=612)
    assert (
        r.conflicts == []
        and "OPENFOLD3_OPT_PAIR_CORE" not in r.exports
        and "OPENFOLD3_OPT_PAIR_CORE" in r.unsets
        and "triatt_block" in r.levers
    )
    r = modes.resolve("fast", home, environ={"MODEL_OPT_LEVERS_OFF": "triatt_block"}, n_tokens=612)
    assert (
        r.levers_off == ["triatt_block", "triatt_provider"]
        and r.exports["OPENFOLD3_OPT_PAIR"] == "trimul_v4:pair_transition"
    )
    r = modes.resolve("exact", home, environ={"MODEL_OPT_LEVERS_OFF": "triatt_exact"}, n_tokens=400)
    assert r.conflicts == [] and "OPENFOLD3_OPT_TRIATT_EXACT" not in r.exports and "triatt_exact" not in r.levers


def test_the_exact_cell_refuses_by_name_beside_the_trunk_kernels_dispatcher():
    from openfold3_opt.cells import triatt_exact as C

    prev = dict(C.STATE)
    try:
        C.STATE.update(installed=False, state="off", reason="")
        st = C.install(environ={"OPENFOLD3_OPT_TRIATT_EXACT": "1", "OF3T_TRIATT": "triton"})
        assert st["state"] == "refused" and st["reason"] == "of3t_triatt_routes" and not C.serving()
        assert "state=refused" in C.census_line()
        assert C.requested({"OPENFOLD3_OPT_TRIATT_EXACT": "1"}) and not C.requested({})
        with pytest.raises(ValueError):
            C.requested({"OPENFOLD3_OPT_TRIATT_EXACT": "yes"})
    finally:
        C.STATE.clear()
        C.STATE.update(prev)


def test_pair_core_builds_the_block_router_with_the_flash_terminal():
    T3.PAIR.update(router=None, spec=None)
    try:
        r = T3.pair_core("provider:k2b")
        assert isinstance(r, T3.Router) and r.word == "k2b" and r.terminal[0] == T3.TERMINAL_PAIR == "flash_triattn"
        assert T3.pair_core("provider:k2b") is r
        T3.PAIR.update(router=None, spec=None)
        p = T3.pair_core("provider")
        assert p.word == "fast" == T3.TIER_PAIR
    finally:
        T3.PAIR.update(router=None, spec=None)

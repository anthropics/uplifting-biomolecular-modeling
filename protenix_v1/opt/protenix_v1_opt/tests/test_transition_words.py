"""Tests for the `xtr` and `ttr` transition optimizations."""

import ast

import pytest

from .conftest import KIT


def test_words_wired():
    from protenix_v1_opt import kit as K, modes as M

    _, levers = K.lever_grammar(KIT)
    assert "xtr" in levers and "ttr" in levers
    assert M.LEVERS["xtr"]["class"] == "exact" and M.LEVERS["ttr"]["class"] == "tolerance"
    assert "xtr" in K.parse_arm(M.KIT_MODES["exact"].arm, KIT)[1]
    for m in ("fast", "big"):
        lv = K.parse_arm(M.KIT_MODES[m].arm, KIT)[1]
        assert "ttr" in lv and "xtr" not in lv, m


def test_the_tier_word_per_mode_is_stated_in_the_lever_file():
    from protenix_v1_opt import kit as K

    src = open(K.levers_file(KIT)).read()
    tree = ast.parse(src)
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "transition_tier"]
    assert len(fn) == 1
    body = ast.get_source_segment(src, fn[0])
    assert 'return "exact"' in body and 'return "big" if kit_mode() == "big" else "fast"' in body
    seg = src[src.index("def _transition_forward(") : src.index("\ndef ", src.index("def _transition_forward("))]
    assert "T.select(word," in seg and "T.transition, xs," in seg and "word=word" in seg
    assert "ln_given=(lever == \"xtr\")" in seg and "x_ln=(self.layernorm1(xs) if lever == \"xtr\" else None)" in seg
    assert "rows_count=rows" in seg
    assert "sel.row in T.STOCK_ROWS" in seg and "return orig(self, x)" in seg


def test_provider_face_serves_the_kits_shapes_by_tier_word():
    T = pytest.importorskip("opt_core.kernels.transition")
    for w in ("exact", "fast", "big"):
        assert w in T.TIER_WORDS, w
    assert T.cell_word(128, 512, "pair") == "pair_c128_n4" and T.cell_word(64, 256, "rows") == "rows_c64_n4"
    H = "H100:torch2.13.0+cu130/3.7.1"
    for w in ("fast", "big"):
        for c, h, fam in ((128, 512, "pair"), (64, 256, "rows")):
            s = T.select(w, c=c, hidden=h, n_tokens=800, cc="9.0", stack=H, family=fam, rows_count=800 * 800)
            assert s.tier == w and s.row in T.ROW_NAMES, (w, c, s.line())
    s = T.select(
        "exact", c=128, hidden=512, n_tokens=800, cc="9.0", stack=H, family="pair", rows_count=800 * 800, ln_given=True
    )
    assert s.tier == "exact" and (s.row not in T.STOCK_ROWS)
    with pytest.raises(T.Refusal) as r:
        T.select("fast", c=96, hidden=192, n_tokens=800, cc="9.0", stack=H, family="pair")
    assert r.value.kind and r.value.fallback in T.STOCK_ROWS
    if hasattr(__import__("opt_core.attn.pair_fused", fromlist=["x"]), "exact_rows_word"):
        A = "A100:torch2.13.0+cu130/3.7.1"
        with pytest.raises(T.Refusal) as r:
            T.select(
                "exact",
                c=128,
                hidden=512,
                n_tokens=1028,
                cc="8.0",
                stack=A,
                family="pair",
                rows_count=1028 * 1028,
                ln_given=True,
            )
        assert r.value.kind == "exact_rows_above_max_rows_on_cc_8.0" and r.value.fallback in T.STOCK_ROWS
        assert (
            T.select(
                "fast", c=128, hidden=512, n_tokens=1028, cc="8.0", stack=A, family="pair", rows_count=1028 * 1028
            ).tier
            == "fast"
        )


def test_evidence_words_served_gated_refused():
    """Check the transition counters in the optimization report."""
    from protenix_v1_opt import report as R

    cell = "9.0|bf16|pair_c128_n4|N<=800|eager|fwd"
    levers = {
        "cfg": {"trimul": "fast", "ttr": True},
        "counts": {
            "trimul": {"fast": 40},
            "transition": {"ttr:C=128": 40, "ttr:C=64": 8, "stock:C=384": 96, "stock:ttr:no_cell:pair_c128_n2": 4},
        },
        "transition": {
            "lever": "ttr",
            "word": "fast",
            "selections": {"ttr:pair:c128x512": "transition:v2:fast word=fast tier=fast cell=%s" % cell},
            "refusals": {"no_cell:pair_c128_n2": 4},
        },
    }
    ev = R.kit_evidence(levers, "fast", ("ttr",))
    assert (
        ev["ttr"]["served"] == 48
        and ev["ttr"]["fallback"] == {}
        and ev["ttr"]["gated"] == {"stock:C=384": 96, "stock:ttr:no_cell:pair_c128_n2": 4}
    )
    assert ev["ttr"]["facts"] == ["word=fast"] and ev["ttr"]["selections"] == [
        "transition:v2:fast word=fast tier=fast cell=%s" % cell
    ]
    assert R.partial_of(ev) == ([], None)
    line = [l for l in R.lever_lines(ev, {"mode": "fast"}) if l.endswith(" lever=ttr")][0]
    assert " served=48 gated=100 " in line and " word=fast " in line and " selections=transition:v2:fast" in line
    levers["counts"]["transition"]["fallback:ttr:error:RuntimeError"] = 1
    ev = R.kit_evidence(levers, "fast", ("ttr",))
    assert ev["ttr"]["fallback"] == {"fallback:ttr:error:RuntimeError": 1} and R.partial_of(ev)[0] == ["ttr"]
    xl = {
        "cfg": {"trimul": "exact", "xtr": True},
        "counts": {
            "trimul": {"exact": 40},
            "transition": {"stock:above_max_rows": 1084, "stock:xtr:row=torch_swiglu": 8, "stock:C=384": 100},
        },
        "card_rows": {
            "xtr": {
                "cc": "8.0",
                "min_rows": 4096,
                "max_rows": 1048544,
                "below": "stock:below_min_rows",
                "above": "stock:above_max_rows",
            }
        },
        "transition": {
            "lever": "xtr",
            "word": "exact",
            "selections": {},
            "refusals": {"exact_rows_above_max_rows_on_cc_8.0": 1084},
        },
    }
    ev = R.kit_evidence(xl, "exact", ("xtr",), [{"N_token": 1028}])
    assert ev["xtr"]["served"] == 0 and ev["xtr"]["rows"]["state"] == "range-off" and R.partial_of(ev) == ([], None)

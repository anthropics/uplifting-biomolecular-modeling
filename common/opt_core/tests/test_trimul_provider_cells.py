"""Tests for the triangle-multiplication kernel table and kernel selection. No GPU needed."""

import ast
import filecmp
import json
import os

import pytest

from opt_core import kernels
from opt_core.kernels import trimul as T

CORE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RELEASE_TREE = os.path.dirname(os.path.dirname(CORE_DIR))
CARDS = ("9.0", "8.0", "10.0", "10.3", "12.0")  # Compute capabilities allowed in the kernel table.
SIZES = (400, 800, 1200)
# Triangle-multiplication shapes as (precision, c_z, c_hidden, z's storage dtype).
SHAPES = [
    ("bf16", 128, 128, None),
    ("bf16", 128, 128, "fp32"),
    ("fp32", 128, 128, None),
    ("tf32", 128, 128, None),
    ("bf16", 256, 256, None),
    ("fp32", 256, 256, None),
    ("bf16", 384, 384, None),
    ("fp32", 384, 384, None),
    ("tf32", 384, 384, None),
    ("bf16", 64, 64, None),
    ("fp32", 64, 64, None),
]


def test_table_schema_rows_words():
    t = T.table()
    assert t["schema"] == "trimul_cells/v1"
    assert set(t["rows"]) == set(T.ROW_NAMES)
    assert tuple(t["weights"]) == T.WEIGHT_KEYS
    for name, row in t["rows"].items():
        assert row["class"] in ("fast", "exact", "stock"), name
        assert "backward" in row and "capture_safe" in row and "fallback" in row, name
        assert (row["class"] == "exact") == (name in T.EXACT_ROWS), name
        assert bool(row["backward"]) == (name in T.BACKWARD_ROWS), name
    assert t["rows"]["tx_sm90a"]["fallback"] == "v4" and t["rows"]["tx_sm90a_exact"]["fallback"] == "cueq"
    assert t["rows"]["ef2_fused"]["fallback"] == "cueq" and t["rows"]["cueq"]["fallback"] == "torch_math"
    assert set(t["tiers"]["exact"]) == set(T.EXACT_ROWS + T.STOCK_ROWS)
    ccs = set()
    for key, cell in t["cells"].items():
        cc, prec, c, h, n, d, p = key.split("|")
        ccs.add(cc)
        assert (
            cc in CARDS
            and prec in T.PRECISIONS
            and c[0] == "C"
            and h[0] == "H"
            and n.startswith("N<=")
            and d in ("out", "in", "outin")
            and p in ("fwd", "fwdbwd")
        ), key
        assert cell["measured"] is True and cell["ref_stack"] in t["stacks"], key
        assert cell["fast"] == cell["fast_order"][0], key
        for st, w in cell["fast_per_stack"].items():
            assert st in t["stacks"] and w in T.ROW_NAMES, (key, st, w)
        for st, w in cell["exact_per_stack"].items():
            assert w in T.EXACT_ROWS + T.STOCK_ROWS + ("torch_module",), (key, st, w)
            # Per library stack, a kernel chosen for `exact` must be bit-identical to upstream and,
            # when timed, no slower.
            if w in T.EXACT_ROWS:
                assert cell["class"][w][st].startswith("bitwise"), (key, st, w)
                if st in (cell.get("byte_vouch") or {}) and st not in (cell.get("x_stock", {}).get(w) or {}):
                    continue
                assert cell["x_stock"][w][st] >= 1.0, (key, st, w)
    assert {"9.0", "8.0"} <= ccs <= set(CARDS), ccs


def test_the_torch_211_h100_column_resolves_fast_and_big_to_esm_v61_at_c256_forward():
    t = T.table()
    S = "H100:2.11.0+cu128/3.6.0/cueq0.10.0"
    ABI = "torch2.11.0+cu128-cpython-312-x86_64-linux-gnu-sm90"
    for N in (200, 256, 400, 431, 800):
        for d in ("outgoing", "incoming"):
            for w in ("fast", "big"):
                assert T.select("9.0", "bf16", 256, 256, N, d, word=w, stack=S, abi=ABI, has_cueq=True).row in (
                    "esm_v61",
                    "native",
                ), (N, d, w)
            ex = T.select("9.0", "bf16", 256, 256, N, d, word="exact", stack=S, abi=ABI, has_cueq=True).row
            assert (ex == "cueq" and N <= 256) or ex == "native_exact", (N, d, ex)
            assert (
                T.select("9.0", "bf16", 256, 256, N, d, word="fast", stack=S, abi=ABI, has_cueq=True, backward=True).row
                == "ef2_fused"
            ), (N, d)
            assert T.select("9.0", "bf16", 256, 256, N, d, word="v4", stack=S, abi=ABI).row == "v4"
            assert T.select("9.0", "bf16", 256, 256, N, d, word="tx_sm90a", stack=S, abi=ABI).row == "tx_sm90a"
    for N in (1200,):
        for w in ("fast", "big"):
            assert T.select("9.0", "bf16", 256, 256, N, "outgoing", word=w, stack=S, abi=ABI, has_cueq=True).row in (
                ("v4", "native") if w == "fast" else ("v4", "native", "esm_shapes", "esm_v5_fwd")
            ), (N, w)


def test_exact_class_rows_serve_under_the_exact_word_only_on_a_vouched_stack():
    t = T.table()
    n_gate = 0
    for key, cell in t["cells"].items():
        v = cell.get("vouched_on") or {}
        for row, sts in v.items():
            assert row in T.EXACT_ROWS and sts, (key, row)
            for st in sts:
                assert str(cell["class"][row][st]).startswith("bitwise"), (key, row, st)
        for st, w in cell["exact_per_stack"].items():
            if w in T.EXACT_ROWS:
                assert st in v.get(w, []), (key, st, w)
        if cell["exact"] in T.EXACT_ROWS:
            assert cell["ref_stack"] in v.get(cell["exact"], []), (key, cell["exact"])
    # Version strings with no entry in the table's `stacks`.
    UNL = {"9.0": "H100:2.13.0+cu130/3.7.9/cueq0.11.1", "8.0": "A100:2.13.0+cu130/3.7.9/cueq0.11.1"}
    assert not any(UNL[c] in t["stacks"] for c in UNL)
    for key, cell in t["cells"].items():
        cc, prec, c, h, nb, d, mode = key.split("|")
        if mode != "fwd" or cell["exact"] not in T.EXACT_ROWS:
            continue
        dt = {"bf16": "bf16", "f32z_bf16": "bf16", "fp32": "fp32", "tf32": "fp32"}[prec]
        kw = dict(word="exact", residency=("fp32" if prec == "f32z_bf16" else None), tf32=(prec == "tf32"))
        dn = "outgoing" if d == "out" else "incoming"
        ref = T.select(
            cc,
            dt,
            int(c[1:]),
            int(h[1:]),
            int(nb[3:]),
            dn,
            stack=cell["ref_stack"],
            has_cueq=(not cell["ref_stack"].endswith("nocueq")),
            **kw,
        )
        assert ref.row == cell["exact"], (key, ref.row)
        g = T.select(
            cc,
            dt,
            int(c[1:]),
            int(h[1:]),
            int(nb[3:]),
            dn,
            stack=UNL.get(cc, "X9:9.9.9+cu999/9.9.9/cueq9.9.9"),
            has_cueq=True,
            **kw,
        )
        assert (
            g.row in T.STOCK_ROWS
            and "exact_vouch_not_recorded_on:%s" % UNL.get(cc, "X9:9.9.9+cu999/9.9.9/cueq9.9.9") in g.reason
        ), (key, g.row, g.reason)
        g2 = T.select(
            cc,
            dt,
            int(c[1:]),
            int(h[1:]),
            int(nb[3:]),
            dn,
            stack=UNL.get(cc, "X9:9.9.9+cu999/9.9.9/cueq9.9.9"),
            has_cueq=False,
            **kw,
        )
        assert g2.row == "torch_math", (key, g2.row)
        assert (
            T.select(
                cc,
                dt,
                int(c[1:]),
                int(h[1:]),
                int(nb[3:]),
                dn,
                word=cell["exact"],
                stack=UNL.get(cc, "X9:9.9.9+cu999/9.9.9/cueq9.9.9"),
                residency=kw["residency"],
                tf32=kw["tf32"],
            ).row
            == cell["exact"]
        )
        n_gate += 1
    assert n_gate >= 50, n_gate


def test_coverage_cells_exact_records_and_the_stock_op_guard():
    t = T.table()
    H10 = "H100:2.10.0+cu128/3.6.0/cueq0.10.0"
    for cc in ("9.0", "8.0"):
        for d in ("outgoing", "incoming"):
            for n in (1556, 2048):
                s = T.select(cc, "bf16", 384, 384, n, d, word="fast")
                assert s.size_measured and s.cell.endswith("|N<=%d|%s|fwd" % (n, d[:3] if d == "outgoing" else "in")), (
                    cc,
                    n,
                    d,
                    s,
                )
        for C, H in ((64, 64), (64, 128), (128, 128), (256, 256), (384, 384)):
            s = T.select(cc, "bf16", C, H, 1024, "outgoing", word="fast")
            assert s.size_measured and "|N<=1024|" in s.cell, (cc, C, H, s)
        for prec, kw in (("f32z_bf16", dict(residency="fp32")), ("tf32", dict(tf32=True))):
            for C, H in ((64, 64), (64, 128)):
                s = T.select(cc, "bf16" if prec == "f32z_bf16" else "fp32", C, H, 2048, "outgoing", word="fast", **kw)
                assert s.cell is not None and s.row not in T.STOCK_ROWS and (s.x_stock is None or s.x_stock > 1.5), (
                    cc,
                    prec,
                    C,
                    H,
                    s,
                )
    for n in (400, 800, 1200):
        for st in ("H100:2.13.0+cu130/3.7.1/cueq0.11.1", H10, "H100:2.12.0+cu130/3.7.0/cueq0.10.0"):
            s = T.select("9.0", "bf16", 384, 384, n, "outgoing", word="fast", residency="fp32", stack=st)
            assert s.row == "esm_shapes" and s.x_stock > 2.0, (n, st, s)
            assert (
                T.select("9.0", "bf16", 384, 384, n, "outgoing", word="exact", residency="fp32", stack=st).row
                == "cueq"
            )
    assert T.select("8.0", "bf16", 384, 384, 800, "outgoing", word="fast", residency="fp32").row == "cueq"
    keyed = 0
    for key, cell in t["cells"].items():
        w = cell["exact_per_stack"].get(H10)
        if w in T.EXACT_ROWS:
            assert T.exact_vouched(cell, w, H10) and cell["x_stock"][w][H10] >= 1.0, (key, w)
            keyed += 1
    assert keyed >= 30, keyed
    assert T.select("9.0", "bf16", 128, 128, 256, "outgoing", word="exact", residency="fp32", stack=H10).row == "cueq"
    for key, cell in t["cells"].items():
        if key.startswith("8.0|fp32|C128|H128|"):
            assert all(w in T.STOCK_ROWS for w in cell["exact_per_stack"].values()) and cell["exact"] in T.STOCK_ROWS, (
                key
            )
    import sys, types

    def raising(z, direction, mask, eps, **kw):  # Stub for an upstream op that fails its own assert.
        assert False, "pair width 64 unsupported by this build"

    class _Tens:  # Minimal tensor stub with the attributes `weights_key` reads.
        shape, dtype, device = (4, 4), "float32", "cpu"

        def data_ptr(self):
            return id(self)

        def stride(self):
            return (4, 1)

    w = {k: _Tens() for k in T.WEIGHT_KEYS}
    cache = {("cueq_w",) + T.weights_key(w): ({}, w["w_ap"], w["w_o"])}
    had = "torch" in sys.modules
    if not had:
        sys.modules["torch"] = types.ModuleType("torch")
    try:
        with pytest.raises(T.Refusal) as e:
            T._cueq_call(raising, object(), None, "outgoing", w, 1e-5, cache)
    finally:
        if not had:
            del sys.modules["torch"]
    assert (
        e.value.kind.startswith("stock_op_raised:AssertionError(pair_width_64")
        and e.value.row == "cueq"
        and e.value.fallback == "torch_math"
    ), e.value.kind


def test_an_unlisted_stack_word_reads_its_nearest_listed_column_for_fast_and_big():
    """Check that an unlisted library stack uses the nearest listed stack for `fast` and `big`."""
    U, L = "H100:2.12.0+cu130/3.7.0/cueq0.11.1", "H100:2.12.0+cu130/3.7.0/cueq0.10.0"
    ABI = "torch2.12.0+cu130-cpython-311-x86_64-linux-gnu-sm90"
    assert ABI not in T.TX_PREBUILT_ABIS
    t = T.table()
    ref9 = T.cc_reference_column("9.0")
    assert ref9 == "H100:2.13.0+cu130/3.7.1/cueq0.11.1" and T.cc_reference_column("8.0").startswith(
        "A100:2.13.0+cu130/"
    )
    c = t["cells"]["9.0|bf16|C256|H256|N<=800|out|fwd"]
    assert T.sibling_column(c, U) == (L, "sibling:torch")
    assert T.sibling_column(c, L) == (L, "listed")
    assert T.sibling_column(c, "H100:2.12.1+cu128/3.7.2/cueq0.12.0") == (L, "sibling:minor")
    assert T.sibling_column(c, "H100:2.14.0+cu131/3.8.0/cueq0.12.0") == (ref9, "reference")
    assert T.sibling_column(c, None) == (c["ref_stack"], "reference")
    assert T.sibling_column(t["cells"]["8.0|bf16|C256|H256|N<=800|out|fwd"], "A100:2.12.0+cu130/3.7.0/cueq0.11.1") == (
        "A100:2.12.0+cu130/3.7.0/cueq0.10.0",
        "sibling:torch",
    )
    seen_sibling = 0
    for C in (128, 256):
        for d in ("outgoing", "incoming"):
            for word in ("fast", "big"):
                served = []
                for N in (256, 400, 512, 800, 1024, 1200, 1536, 2048, 3072, 4096):
                    s = T.select("9.0", "bf16", C, C, N, d, word=word, stack=U, abi=ABI)
                    cell = t["cells"][s.cell]
                    col, rule = T.sibling_column(cell, U)
                    assert s.stack == col and rule in ("sibling:torch", "reference"), (C, d, word, N, s, rule)
                    assert (
                        "column=%s:%s" % ("sibling" if rule.startswith("sibling") else "reference", col)
                    ) in s.reason, s.reason
                    seen_sibling += rule == "sibling:torch"
                    colw = cell.get(word + "_per_stack", {}).get(col, cell[word])
                    try:
                        T.admits(colw, "9.0", "bf16", C, C, N, abi=ABI, triton="3.7.0")
                        col_admits = True
                    except T.Refusal:
                        col_admits = False
                    if col_admits:
                        assert s.row == colw, (C, d, word, N, s.row, colw)
                    else:
                        assert s.row != colw and ("skip %s(" % colw) in s.reason, s.reason
                    same = T.select("9.0", "bf16", C, C, N, d, word=word, stack=col, abi=ABI)
                    assert s.row == same.row, (C, d, word, N, s.row, same.row)
                    served.append(s.row)
                assert "tx_sm90a" not in served and "tx_sm90a_exact" not in served, served
    assert seen_sibling >= 40, seen_sibling
    e = T.select("9.0", "bf16", 256, 256, 512, "incoming", word="exact", stack=U)
    assert (
        e.row in T.STOCK_ROWS
        and ("exact_vouch_not_recorded_on:%s" % U) in e.reason
        and e.stack == t["cells"][e.cell]["ref_stack"]
    ), e
    r = T.select("9.0", "bf16", 256, 256, 800, "outgoing", word="native", stack=U)
    assert r.row == "native" and r.stack == L and r.reason.startswith("column=sibling:" + L), r


def test_the_exact_tier_refuses_by_name_beyond_the_vouched_envelope():
    """Check that `exact` falls back to upstream beyond the largest verified size."""
    t = T.table()
    ODDE, R9 = "H100:2.7.1+cu126/3.3.1/cueq0.10.0", "H100:2.13.0+cu130/3.7.1/cueq0.11.1"
    big = max(
        int(k.split("|")[4][3:].split("+")[0])
        for k in t["cells"]
        if k.startswith("9.0|bf16|C384|H384|") and k.endswith("|out|fwd")
    )
    assert big >= 2048, big
    assert T.exact_envelope("9.0", "bf16", 384, 384, "outgoing", "native_exact", ODDE) == (big, 2048)
    buckets = sorted(
        int(k.split("|")[4][3:].split("+")[0])
        for k in t["cells"]
        if k.startswith("9.0|bf16|C384|H384|") and k.endswith("|out|fwd")
    )
    for st in (ODDE, R9, None):
        for d in ("outgoing", "incoming"):
            inside = T.select("9.0", "bf16", 384, 384, 2048, d, word="exact", stack=st)
            assert inside.row == "native_exact" and inside.size_measured, (st, d, inside)
            for N in sorted({2049, 2708, big + 1, 4096, 2 * big}):
                s = T.select("9.0", "bf16", 384, 384, N, d, word="exact", stack=st)
                assert s.row in T.STOCK_ROWS, (st, d, N, s)
                for r in T.EXACT_ROWS:
                    assert s.row != r
                if N > big:
                    top = t["cells"]["9.0|bf16|C384|H384|N<=%d|%s|fwd" % (big, "out" if d == "outgoing" else "in")]
                    topw = top["exact_per_stack"].get(s.stack, top["exact"])
                    want = (
                        ("skip %s(exact_beyond_vouched_envelope:N>%d)" % (topw, big))
                        if topw in T.EXACT_ROWS
                        else ("beyond_measured(N<=%d)" % big)
                    )
                    assert not s.size_measured and want in s.reason, (N, want, s.reason)
            cover = min((bN for bN in buckets if bN >= 2708), default=None)
            f = T.select("9.0", "bf16", 384, 384, 2708, d, word="fast", stack=st)
            near = t["cells"][
                "9.0|bf16|C384|H384|N<=%d|%s|fwd" % (cover or max(buckets), "out" if d == "outgoing" else "in")
            ]
            col = f.stack
            assert f.row == near["fast_per_stack"].get(col, near["fast"]), (st, d, f)
            assert (cover is not None) or (
                "beyond_measured(N<=%d)" % max(buckets) in f.reason and not f.size_measured
            ), (st, d, f)
            b = T.select("9.0", "bf16", 384, 384, 2708, d, word="big", stack=st)
            assert b.row not in T.STOCK_ROWS and (cover is not None or "beyond_measured" in b.reason), (st, d, b)
    rw = T.select("9.0", "bf16", 384, 384, 2708, "outgoing", word="native_exact", stack=ODDE)
    assert rw.row == "native_exact"
    fc = t["form_cells"]
    fams = {}
    for k, c in fc.items():
        base, _, form = k.partition("+")
        pp = base.split("|")
        fams.setdefault((pp[0], pp[1], pp[2], pp[3], pp[5], pp[6], form), []).append((int(pp[4][3:]), k))
    tried = 0
    for (cc, prec, C, H, d, mode, form), lst in sorted(fams.items()):
        if mode != "fwd" or prec != "bf16":
            continue
        nmax, kmax = max(lst)
        stacks = list((fc[kmax].get("stacks") or {}))
        if not stacks:
            continue
        st = stacks[0]
        direction = "outgoing" if d == "out" else ("incoming" if d == "in" else d)
        with pytest.raises(T.Refusal) as e:
            T.select(cc, "bf16", int(C[1:]), int(H[1:]), nmax + 500, direction, word="exact", form=form, stack=st)
        assert (
            e.value.kind.startswith("form_vouch_not_recorded")
            and ("N>%d" % nmax) in e.value.kind
            and e.value.row == T.FORMS[form]
        ), e.value.kind
        rec = fc[kmax]["stacks"][st]
        n_in = next((n for n in range(nmax, 15, -1) if T.vouched(n, rec) is not None), None)
        if n_in is not None:
            ok = T.select(cc, "bf16", int(C[1:]), int(H[1:]), n_in, direction, word="exact", form=form, stack=st)
            assert ok.row == T.FORMS[form], ok
        tried += 1
    assert tried >= 1


def test_every_column_word_is_what_select_returns_on_that_stack():
    """Check that select() returns the kernel the table lists for each stack, unless skipped."""
    t = T.table()
    n = skipped = 0
    for key, cell in t["cells"].items():
        cc, prec, c, h, nb, d, mode = key.split("|")
        if mode != "fwd" or d not in ("out", "in"):
            continue
        dt = {
            "bf16": "bf16",
            "f32z_bf16": "bf16",
            "fp32": "fp32",
            "tf32": "fp32",
            "fp16": "fp16",
            "f32z_fp16": "fp16",
        }.get(prec)
        if dt is None:
            continue
        for tier in ("fast", "exact", "big"):
            for st, row in (cell.get(tier + "_per_stack") or {}).items():
                sel = T.select(
                    cc,
                    dt,
                    int(c[1:]),
                    int(h[1:]),
                    int(nb[3:]),
                    "outgoing" if d == "out" else "incoming",
                    word=tier,
                    stack=st,
                    residency=("fp32" if prec.startswith("f32z") else None),
                    tf32=(prec == "tf32"),
                    has_cueq=(not st.endswith("nocueq")),
                )
                if row in t["policy"]["fp32_skips"].get(key, {}).get("%s|%s" % (st, tier), ()):
                    assert sel.row in ("cueq", "native"), (key, tier, st, row, sel)
                elif sel.row != row:
                    assert "skip %s(" % row in sel.reason, (key, tier, st, row, sel)
                    skipped += 1
                n += 1
    assert n >= 2000 and skipped <= n // 20, (n, skipped)


@pytest.mark.parametrize("cc", ("9.0", "8.0"))
def test_every_shape_the_tree_runs_lands_on_a_measured_cell_or_a_named_stock_row(cc):
    t = T.table()
    for prec, C, H, res in SHAPES:
        for N in SIZES:
            for d in ("outgoing", "incoming"):
                dt = "bf16" if prec == "bf16" else prec
                sel = T.select(cc, dt, C, H, N, d, word="fast", residency=res, tf32=(prec == "tf32"))
                assert sel.row in T.ROW_NAMES
                if sel.cell is None:
                    assert sel.row in T.STOCK_ROWS and sel.reason.startswith(
                        "no tuned configuration, using the original cueq or torch_math op"
                    ), (cc, prec, C, N, d, sel)
                else:
                    assert sel.cell in t["cells"] and sel.stack in t["stacks"], sel
                ex = T.select(cc, dt, C, H, N, d, word="exact", residency=res, tf32=(prec == "tf32"))
                assert ex.row in T.EXACT_ROWS + T.STOCK_ROWS, ex
    cov = [k for k in t["coverage"] if k.startswith(cc + "|")]
    assert cov
    for k in cov:
        v = t["coverage"][k]
        assert v["cell_sizes"] or (v.get("value", "").startswith("stock:") and v.get("n/a")), k


def test_default_rule_a_row_word_serves_that_row():
    for cc in CARDS:
        for row in ("v4", "cueq", "torch_math"):
            sel = T.select(cc, "bf16", 128, 128, 800, "outgoing", word=row)
            assert sel.row == row and sel.word == row, sel
        assert T.select("9.0", "bf16", 256, 256, 800, "outgoing", word="tx_sm90a").row == "tx_sm90a"
        assert T.select("9.0", "bf16", 256, 256, 800, "outgoing", word="tx_sm90a_exact").row == "tx_sm90a_exact"
        assert T.select(cc, "bf16", 256, 256, 500, "outgoing", word="ef2_fused", backward=True).row == "ef2_fused"
    sel = T.select("9.0", "fp16", 128, 128, 800, "outgoing", word="cueq")
    assert sel.row == "cueq" and sel.cell is None


def test_tier_words_are_the_measured_winners():
    t = T.table()
    pol = t.get("policy") or {}
    ESM = tuple(pol["big_excluded"]["rows"])
    for key, cell in t["cells"].items():
        ref = cell.get("ref_stack")
        for tier in ("fast", "big"):
            if ref in cell.get(tier + "_per_stack", {}):
                assert cell[tier] == cell[tier + "_per_stack"][ref], (key, tier, cell[tier], ref)
        assert cell["fast_order"][0] == cell["fast"], key
    for key, cell in t["cells"].items():
        c128 = key.split("|")[2:4] == ["C128", "H128"]
        assert cell["big"] not in ESM and not [st for st, w in cell["big_per_stack"].items() if w in ESM], key
        if c128:
            assert cell["fast"] not in ESM and not [st for st, w in cell["fast_per_stack"].items() if w in ESM], key
    for key, cell in t["cells"].items():
        cc, prec, c, h, nb, d, mode = key.split("|")
        if (
            cc == "8.0"
            and prec == "bf16"
            and mode == "fwd"
            and (c, h) == ("C128", "H128")
            and 400 < int(nb[3:]) <= 4096
            and d in ("out", "in")
        ):
            for st, w in cell["fast_per_stack"].items():
                assert w == "native" and cell["big_per_stack"][st] == "native", (key, st, w)
    for key, cell in t["cells"].items():
        cc, prec, c, h, nb, d, mode = key.split("|")
        if (c, h, mode) != ("C128", "H128", "fwd"):
            continue
        if cc == "8.0":
            assert cell["exact"] in T.STOCK_ROWS or (
                cell["exact"] == "native_exact" and T.exact_vouched(cell, "native_exact", cell.get("ref_stack"))
            ), (key, cell["exact"])
            for st, row in cell["exact_per_stack"].items():
                assert (
                    row in T.STOCK_ROWS
                    or (row == "native_exact" and st in ((cell.get("vouched_on") or {}).get("native_exact") or ()))
                ), (key, st, row)
    assert T.select("9.0", "bf16", 128, 128, 400, "outgoing", word="esm_v5_fwd").row == "esm_v5_fwd"
    assert T.select("9.0", "bf16", 256, 256, 800, "outgoing", word="fast", prefer=("v4", "native")).row == "v4"
    assert T.select("8.0", "bf16", 256, 256, 800, "outgoing", word="fast", prefer=("v4",)).row == "v4"
    s = T.select("9.0", "bf16", 256, 256, 800, "outgoing", word="exact", has_cueq=False)
    assert s.row == "torch_math", s
    for n in (1536, 2048):
        for d in ("outgoing", "incoming"):
            assert T.select("8.0", "bf16", 256, 256, n, d, word="exact").row == "native_exact", (n, d)
    assert T.select("9.0", "fp32", 384, 384, 800, "incoming", word="exact", tf32=True).row == "cueq"
    assert T.select("8.0", "fp32", 64, 64, 800, "outgoing", word="exact").row == "cueq"
    for cc in ("9.0", "8.0"):
        s = T.select(cc, "bf16", 256, 256, 400, "outgoing", word="fast", backward=True)
        assert s.row == "ef2_fused" and s.backward and s.cell.endswith("|outin|fwdbwd"), s
        assert T.select(cc, "bf16", 256, 256, 400, "incoming", word="exact", backward=True).row == "cueq"
    assert T.select("9.0", "bf16", 256, 256, 800, "incoming", word="exact", backward=True).row == "cueq"
    top = max(
        int(k.split("|")[4][3:].split("+")[0])
        for k in t["cells"]
        if k.startswith("9.0|bf16|C128|H128|") and k.endswith("|out|fwd")
    )
    s = T.select("9.0", "bf16", 128, 128, top + 904, "outgoing", word="fast")
    assert not s.size_measured and "beyond_measured" in s.reason, (top, s)


def test_an_unmeasured_capability_inherits_the_nearest_measured_columns_portable_rows():
    FAM = ("bf16", 128, 128, "out", "fwd")
    top9 = max((c for c in T.measured_ccs() if float(c) < 12.9 and T._has_family(c, FAM)), key=float)
    assert (
        T.inherited_cc("12.9", family=FAM) == top9
        and T.inherited_cc("8.6", family=FAM) == "8.0"
        and T.inherited_cc("7.5") is None
    )
    assert T.inherited_cc("9.0") is None and T.inherited_cc("8.0") is None
    B = "B300:2.9.0+cu129/3.5.0/cueq0.7.0"
    CUBIN = ("tx_sm90a", "tx_sm90a_exact", "esm_v61")
    for cc, st in (("12.9", B), ("12.0", B), ("8.6", "A10G:2.13.0+cu130/3.7.1/cueq0.11.1")):
        for C, H in ((128, 128), (256, 256), (384, 384), (64, 64), (64, 128)):
            for N in (400, 1536, 2048):
                for d in ("outgoing", "incoming"):
                    for word in ("fast", "big"):
                        s = T.select(cc, "bf16", C, H, N, d, word=word, stack=st, has_cueq=True)
                        assert s.row in T.INHERIT_PORTABLE_ROWS + T.STOCK_ROWS and s.row not in CUBIN, (
                            cc,
                            C,
                            H,
                            N,
                            d,
                            word,
                            s,
                        )
                        if s.row in T.STOCK_ROWS and s.cell:
                            donor = T.table()["cells"][s.cell]
                            dead = (
                                {r for (r, c_) in (T._TABLE.get("dead_rows") or set()) if c_ == cc}
                                if isinstance(T._TABLE.get("dead_rows"), (set, dict, list))
                                else set()
                            )
                            live = [
                                r
                                for r in [donor.get(word)] + list(donor.get("fast_order") or [])
                                if r in T.INHERIT_PORTABLE_ROWS and r not in dead
                            ]
                            assert not live or cc == "8.6", (cc, C, H, N, d, word, s, live)
                        icc = T.inherited_cc(cc, family=("bf16", C, H, "out" if d == "outgoing" else "in", "fwd"))
                        if T.cell_family(cc, "bf16", C, H, "out" if d == "outgoing" else "in", "fwd"):
                            continue
                        assert (
                            "inherited_cc:unmeasured(%s->%s)" % (cc, icc) in s.reason
                            and s.cell.startswith(icc + "|")
                            and not s.size_measured
                        ), s
                        if s.row.startswith("native"):
                            from opt_core.kernels.trimul import native as NT

                            assert NT.admits(cc, "bf16", C, H, N, d) is None, (cc, s)
                    e = T.select(cc, "bf16", C, H, N, d, word="exact", stack=st, has_cueq=True)
                    assert (
                        e.row == ("cueq" if C == H else "torch_math")
                        and "exact_vouch_not_recorded_on_cc:%s" % cc in e.reason
                    ), (cc, C, H, N, d, e)
        with pytest.raises(T.Refusal) as ex:
            T.select(cc, "bf16", 256, 256, 800, "outgoing", word="tx_sm90a", stack=st)
        assert ex.value.kind.startswith("cc:")
    assert (
        T.select("12.9", "fp32", 128, 128, 800, "outgoing", word="fast", stack=B, tf32=True).row
        in T.INHERIT_PORTABLE_ROWS
    )
    s9 = T.select(
        "9.0",
        "bf16",
        256,
        256,
        800,
        "outgoing",
        word="fast",
        stack="H100:2.13.0+cu130/3.7.1/cueq0.11.1",
        abi="torch2.13.0+cu130-cpython-312-x86_64-linux-gnu-sm90",
    )
    assert (
        "inherited_cc" not in s9.reason
        and s9.cell.startswith("9.0|")
        and T.select("8.0", "bf16", 256, 256, 800, "outgoing", word="exact").cell.startswith("8.0|")
    )


def test_cc_10_3_with_ONE_injected_cell_still_inherits_the_portable_row_for_every_OTHER_key():
    """Check that a capability with one table entry inherits kernels for other shapes."""
    import copy

    t = T.table()
    cells = t["cells"]
    B = "B300:2.13.0+cu130/3.7.1/cueq0.11.1"
    inj = "12.9|bf16|C256|H256|N<=800|out|fwd"
    cells.pop(inj, None)
    T._FAMILIES.clear()
    src = cells["9.0|bf16|C256|H256|N<=800|out|fwd"]
    fake = copy.deepcopy(src)
    fake["fast"] = fake["big"] = "v4"
    fake["exact"] = "cueq"
    fake["fast_per_stack"] = {B: "v4"}
    fake["big_per_stack"] = {B: "v4"}
    fake["exact_per_stack"] = {B: "cueq"}
    fake["ref_stack"] = B
    fake["fast_order"] = ["v4", "cueq"]
    try:
        cells[inj] = fake
        T._FAMILIES.clear()
        assert "12.9" in T.measured_ccs()
        assert T.inherited_cc("12.9") is None
        fam128 = ("bf16", 128, 128, "out", "fwd")
        near = T.inherited_cc("12.9", family=fam128)
        assert near is not None and float(near) < 12.9 and T._has_family(near, fam128)
        own = T.select("12.9", "bf16", 256, 256, 800, "outgoing", word="fast", stack=B)
        assert own.cell == inj and own.row == "v4" and "inherited_cc" not in own.reason, own
        for C, H in ((128, 128), (384, 384), (64, 64), (64, 128)):
            for N in (400, 2048):
                for d in ("outgoing", "incoming"):
                    fam = ("bf16", C, H, "out" if d == "outgoing" else "in", "fwd")
                    icc = T.inherited_cc("12.9", family=fam)
                    assert icc is not None, fam
                    for word in ("fast", "big"):
                        s = T.select("12.9", "bf16", C, H, N, d, word=word, stack=B, has_cueq=True)
                        assert s.row in T.INHERIT_PORTABLE_ROWS or s.row in T.STOCK_ROWS, (C, H, N, d, word, s)
                        assert "inherited_cc:unmeasured(12.9->%s)" % icc in s.reason and s.cell.startswith(icc + "|"), s
                        if H == 128:
                            assert "partial_cc" in s.reason, s
                        else:  # No portable kernel has these widths.
                            assert s.row == "cueq", s
                    e = T.select("12.9", "bf16", C, H, N, d, word="exact", stack=B, has_cueq=True)
                    assert e.row in T.STOCK_ROWS and "exact_vouch_not_recorded_on_cc:12.9" in e.reason, e
        inn = T.select("12.9", "bf16", 256, 256, 800, "incoming", word="fast", stack=B)
        assert not inn.cell.startswith("12.9|") and "partial_cc" in inn.reason, inn
    finally:
        cells.pop(inj, None)
        T._FAMILIES.clear()


def test_listed_fp32_calls_fall_back_to_the_library_and_not_to_a_bf16_kernel():
    def row(cc, stack, c, n, **kw):
        return T.select(cc, "fp32", c, c, n, word="big", tf32=True, stack=stack, **kw).row

    l40s = "NVIDIA_L40S:2.13.0+cu130/3.7.1/"
    assert row("9.0", "H100:2.10.0+cu128/3.6.0/cueq0.10.0", 128, 64) == "cueq"
    assert row("8.9", l40s + "cueq0.11.1", 256, 400) == "cueq"
    assert row("8.9", l40s + "cueq0.11.1", 256, 400, prefer=("v4",)) == "v4"
    assert row("8.9", l40s + "nocueq", 256, 400) == "v4"
    assert T.select("8.9", "bf16", 256, 256, 400, word="fast", residency="fp32", stack=l40s + "cueq0.11.1").row == "cueq"


def test_an_inherited_row_whose_launch_raises_steps_aside_by_name_and_is_not_retried():
    """Check that an inherited kernel that fails to launch falls back and is not retried."""
    B = "B300:2.9.0+cu129/3.5.0/cueq0.7.0"
    T._TABLE.pop("dead_rows", None)
    try:
        s1 = T.select("12.9", "bf16", 128, 128, 800, "outgoing", word="fast", stack=B, has_cueq=True)
        assert s1.row in T.INHERIT_PORTABLE_ROWS and "inherited_cc:unmeasured" in s1.reason, s1
        tried, cache = [], {}
        r1 = s1.row
        assert r1 in T.INHERIT_PORTABLE_ROWS, s1
        assert (
            T._inherited_step_aside(
                s1, RuntimeError("no kernel image is available for execution on the device"), tried, cache, "12.9"
            )
            is True
        )
        assert (
            (r1, "12.9") in T._TABLE["dead_rows"]
            and tried == [r1]
            and cache["_stepaside"] == ["%s(stepped_aside:error:RuntimeError)" % r1]
        ), (tried, cache)
        s2 = T.select("12.9", "bf16", 128, 128, 800, "outgoing", word="fast", stack=B, has_cueq=True)
        assert s2.row == "cueq" and "inherited_cc:unmeasured" in s2.reason, s2
        assert T.select("12.9", "bf16", 256, 256, 800, "outgoing", word="fast", stack=B, has_cueq=True).row != r1
    finally:
        T._TABLE.pop("dead_rows", None)
    s9 = T.select("9.0", "bf16", 128, 128, 800, "outgoing", word="fast")
    with pytest.raises(RuntimeError):
        T._inherited_step_aside(s9, RuntimeError("measured selection: unchanged"), [], {}, "9.0")
    s1 = T.select("12.9", "bf16", 128, 128, 800, "outgoing", word="fast", stack=B, has_cueq=True)

    class OutOfMemoryError(RuntimeError):
        pass

    with pytest.raises(OutOfMemoryError):
        T._inherited_step_aside(s1, OutOfMemoryError("CUDA out of memory"), [], {}, "12.9")
    with pytest.raises(T.Refusal):
        T._inherited_step_aside(s1, T.Refusal("shape:n=3", "v4", "cueq"), [], {}, "12.9")
    assert not T._TABLE.get("dead_rows")

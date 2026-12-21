"""Test how exact mode selects the triangle multiplication kernel at batch sizes above one.

Exact kernels are verified bitwise (`bitwise=cueq`, vouched_on) only at batch size 1.
cuEquivariance's own batched call (B > 1) is not bitwise equal to B single-sample calls. OpenFold3's
confidence head batches 5 diffusion samples (table entry 9.0|bf16|C128|H128|N<=256).
"""

import copy, inspect, re
import pytest
from opt_core.kernels import trimul as T
from opt_core import cell_census as CC
import opt_core.trimul as BIND

OF3 = "H100:2.10.0+cu128/3.6.0/cueq0.10.0"
PTX2 = "H100:2.13.0+cu130/3.7.1/cueq0.11.1"
B2 = "H100:2.12.0+cu130/3.7.0/cueq0.10.0"
NOCUEQ = "H100:2.13.0+cu130/3.7.1/nocueq"
NOTE = "exact_batch_unvouched"


def _sel(N, direction="outgoing", C=128, **kw):
    return T.select(9.0, "bf16", C, C, N, direction, word="exact", **kw)


def test_the_openfold3_confidence_head_class_is_the_stock_op_at_batch_5():
    for d in ("outgoing", "incoming"):
        assert _sel(118, d, stack=OF3, batch=5).row == "cueq"
        one = _sel(118, d, stack=PTX2)
        assert one.row == "native_exact" and str(one.cls).startswith("bitwise"), (d, one.row, one.cls)
        assert _sel(118, d, stack=PTX2, batch=1) == one
        assert _sel(118, d, stack=PTX2, batch=None) == one
        five = _sel(118, d, stack=PTX2, batch=5)
        assert five.row == "cueq" and str(five.cls).startswith("stock"), (d, five.row, five.cls, five.reason)
        assert "%s(native_exact->cueq:B5)" % NOTE in five.reason, five.reason
        assert five.cell == one.cell  # Batch size changes the kernel but not the lookup table entry.


def test_every_served_exact_class_row_steps_to_this_process_stock_op_at_batch_gt_1():
    n_changed = n_same = 0
    for st in (
        OF3,
        PTX2,
        B2,
        "H100:2.7.1+cu128/3.3.1/cueq0.10.0",
        "H100:2.7.1+cu126/3.3.1/cueq0.8.0",
        "A100:2.7.1+cu126/3.3.1/cueq0.10.0",
    ):
        for C in (128, 256):
            for N in (
                2, 24, 100, 101, 118, 128, 200, 256, 257, 400, 448, 512, 513, 700, 995, 1200, 1201, 1400,
                1536, 2048, 2049, 4096,
            ):
                for d in ("outgoing", "incoming"):
                    one = _sel(N, d, C, stack=st)
                    for b in (2, 5, 8):
                        got = _sel(N, d, C, stack=st, batch=b)
                        if one.row in T.EXACT_ROWS:
                            n_changed += 1
                            assert got.row == "cueq" and str(got.cls).startswith("stock"), (
                                st, C, N, d, b, one.row, got.row, got.reason,
                            )
                            assert "%s(%s->cueq:B%d)" % (NOTE, one.row, b) in got.reason, got.reason
                        else:
                            n_same += 1
                            assert got == one, (st, C, N, d, b, one, got)
                            assert NOTE not in got.reason
    assert n_changed > 100 and n_same > 100, (n_changed, n_same)


def test_fast_big_v4_and_row_words_ignore_the_batch_extent():
    for st in (OF3, PTX2, B2, NOCUEQ, None):
        for C in (128, 256):
            for N in (2, 100, 101, 118, 256, 400, 512, 513, 1200, 1400, 2048, 4096):
                for d in ("outgoing", "incoming"):
                    for word in ("fast", "big", "v4", "native_exact", "cueq", "torch_math"):
                        for res, tf32 in ((None, None), ("fp32", None), (None, True)):
                            kw = dict(word=word, stack=st, residency=res, tf32=tf32)
                            try:
                                one = T.select(9.0, "bf16" if not tf32 else "fp32", C, C, N, d, **kw)
                            except T.Refusal as e1:
                                with pytest.raises(T.Refusal) as e5:
                                    T.select(9.0, "bf16" if not tf32 else "fp32", C, C, N, d, batch=5, **kw)
                                assert (e5.value.kind, e5.value.row, e5.value.fallback) == (
                                    e1.kind,
                                    e1.row,
                                    e1.fallback,
                                )
                                continue
                            assert T.select(9.0, "bf16" if not tf32 else "fp32", C, C, N, d, batch=5, **kw) == one, (
                                st,
                                C,
                                N,
                                d,
                                word,
                                res,
                                tf32,
                            )


def test_unvouched_stack_beyond_envelope_library_less_and_planning_calls():
    # Unverified library versions keep their own fallback reason, without `exact_batch_unvouched`.
    s = _sel(118, stack=NOCUEQ, batch=5)
    assert (
        s.row == "cueq"
        and "skip native_exact(exact_vouch_not_recorded_on:%s)" % NOCUEQ in s.reason
        and NOTE not in s.reason
    ), s.reason
    assert _sel(118, stack=NOCUEQ, batch=5) == _sel(118, stack=NOCUEQ)
    assert _sel(9000, stack=OF3, batch=5) == _sel(9000, stack=OF3)
    assert _sel(300, stack=PTX2, has_cueq=False, batch=5) == _sel(300, stack=PTX2, has_cueq=False)
    assert _sel(300, stack=PTX2, has_cueq=False, batch=5).row == "torch_math"
    a = T.select(9.0, "bf16", 64, 128, 300, "outgoing", word="exact", stack=OF3)
    assert (
        T.select(9.0, "bf16", 64, 128, 300, "outgoing", word="exact", stack=OF3, batch=5) == a and a.row == "torch_math"
    )
    p = _sel(118, batch=5)
    assert p.row == "cueq" and "%s(" % NOTE in p.reason, (p.row, p.reason)
    assert _sel(118).row in T.EXACT_ROWS
    q = _sel(118, stack=PTX2, batch=5, prefer=("native_exact",))
    assert q.row == "cueq", (q.row, q.reason)
    assert _sel(118, stack=PTX2, prefer=("native_exact",)).row == "native_exact"


def test_a_recorded_batched_vouch_admits_the_row_at_that_extent_only(monkeypatch):
    tab = T.table()
    key = "9.0|bf16|C128|H128|N<=256|out|fwd"
    cells = copy.deepcopy({key: tab["cells"][key]})
    cells[key][T.BATCH_VOUCH_KEY] = {"native_exact": {PTX2: [5]}}
    patched = dict(tab)
    patched["cells"] = dict(tab["cells"])
    patched["cells"].update(cells)
    monkeypatch.setattr(T, "table", lambda: patched)
    assert _sel(118, stack=PTX2, batch=5).row == "native_exact"
    assert _sel(118, stack=PTX2, batch=2).row == "cueq"
    assert _sel(118, "incoming", stack=PTX2, batch=5).row == "cueq"
    assert _sel(118, stack=B2, batch=5).row == "cueq"
    cells[key][T.BATCH_VOUCH_KEY] = {"native_exact": {PTX2: "any"}}
    assert _sel(118, stack=PTX2, batch=2).row == _sel(118, stack=PTX2, batch=64).row == "native_exact"


def test_batch_extent_and_exact_batch_vouched_words():
    assert T.batch_extent(None) is None and T.batch_extent(True) is None and T.batch_extent("x") is None
    assert (
        T.batch_extent(1) == 1
        and T.batch_extent(5) == 5
        and T.batch_extent("5") == 5
        and T.batch_extent(0) == 1
        and T.batch_extent(-3) == 1
    )
    cell = T.table()["cells"]["9.0|bf16|C128|H128|N<=256|out|fwd"]
    assert T.BATCH_VOUCH_KEY not in cell
    assert not any(T.BATCH_VOUCH_KEY in c for c in T.table()["cells"].values())
    assert T.exact_batch_vouched(cell, "native_exact", PTX2, None) is True
    assert T.exact_batch_vouched(cell, "native_exact", PTX2, 1) is True
    assert T.exact_batch_vouched(cell, "native_exact", PTX2, 5) is False
    assert T.exact_batch_vouched(cell, "native_exact", None, 5) is False
    assert T.exact_batch_vouched(None, "native_exact", PTX2, 5) is False


def test_census_a_batched_exact_class_is_its_own_key_and_names_the_row():
    CC.reset()
    _sel(118, stack=PTX2)
    _sel(118, stack=PTX2, batch=5)
    _sel(118, stack=PTX2, batch=1)
    T.select(9.0, "bf16", 128, 128, 118, "outgoing", word="fast", stack=OF3, batch=5)
    _sel(60, stack=OF3, batch=5)  # Already uses the library op for N <= 100.
    _sel(118, stack=NOCUEQ, batch=5)
    toks = CC.tokens()
    b5 = [t for t in toks if ".B5 " in t]
    assert len(b5) == 1, toks
    assert re.match(
        r"^STOCK_CELL:trimul\|cc9\.0\|%s\|bf16\|C128H128\|N<=256\|out\.fwd\.B5 word=exact served=cueq cell=9\.0\|bf16\|C128\|H128\|N<=256\|out\|fwd note=%s\(native_exact->cueq:B5\)$"
        % (re.escape(PTX2), NOTE),
        b5[0],
    ), b5[0]
    assert any(
        t.startswith("CELL_HIT:trimul|cc9.0|%s|bf16|C128H128|N<=256|out.fwd word=exact served=native_exact " % PTX2)
        for t in toks
    ), toks
    assert any(
        t.startswith("CELL_HIT:trimul|cc9.0|%s|bf16|C128H128|N<=256|out.fwd word=fast served=v4 " % OF3) for t in toks
    ), toks
    assert any(
        t.startswith("STOCK_CELL:trimul|cc9.0|%s|bf16|C128H128|N<=100|out.fwd word=exact served=cueq " % OF3)
        for t in toks
    ), toks
    assert any(
        t.startswith(
            "NAMED_FALLBACK:trimul|cc9.0|%s|bf16|C128H128|N<=256|out.fwd word=exact "
            "refused=native_exact:exact_vouch_not_recorded_on:" % NOCUEQ
        )
        for t in toks
    ), toks
    assert not [t for t in CC.alerts() if ".B5" in t]
    for t in toks:
        assert CC.TOKEN_RE.match(t) is not None, t
    CC.reset()


def test_the_binding_and_the_serving_call_state_the_batch_extent():
    src = inspect.getsource(BIND.by_word)
    call = src[src.index("sel = KT.select(") : src.index("KT.admits(sel.row")]
    assert "batch=int(zs.shape[0])" in call, "by_word.eligible must pass batch= to KT.select: %r" % call
    tm = inspect.getsource(T.triangle_multiplication)
    assert "batch=int(B)" in tm and "exact_batch_vouched(" in tm
    assert "batch" in inspect.signature(T.select).parameters and "batch" in inspect.signature(T._select).parameters

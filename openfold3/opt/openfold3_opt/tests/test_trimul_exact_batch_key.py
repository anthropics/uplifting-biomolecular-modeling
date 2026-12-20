"""Test that `trimul_exact` keys TriMul calls by their leading batch size.

Batched calls, such as the confidence head's `[5, N, N, 128]`, use the library op unless verified.

The exact kernels are verified against the library op only at batch size 1. A batched library call
was observed not to be bit-identical to separate calls on each sample.
"""

from openfold3_opt.cells import trimul_exact as TE, trimul_form as F
from opt_core.kernels import trimul as KT
import opt_core

OF3 = "H100:2.10.0+cu128/3.6.0/cueq0.10.0"  # GPU and library version string, as returned by `KT.stack_word()`.
NEWER = "H100:2.13.0+cu130/3.7.1/cueq0.11.1"  # Versions for which the table lists an exact kernel.
CELL = "9.0|bf16|C128|H128|N<=256|%s|fwd"  # Table key for 101 to 256 tokens, bf16.


def _plan(N, B, direction="outgoing", prec="bf16", statement="library", use_form=False, stack=OF3):
    return TE.plan_class(
        KT,
        F,
        cc=(9, 0),
        prec=prec,
        C=128,
        D=128,
        N=N,
        B=B,
        direction=direction,
        statement=statement,
        stack=stack,
        use_form=use_form,
    )


def test_batch_extent_is_the_product_of_the_leading_dims():
    assert TE.batch_extent((118, 118, 128)) == 1
    assert TE.batch_extent((1, 118, 118, 128)) == 1
    assert TE.batch_extent((5, 118, 118, 128)) == 5
    assert TE.batch_extent((1, 5, 118, 118, 128)) == 5
    assert TE.batch_extent((2, 3, 64, 64, 128)) == 6


def test_class_key_proof_unit_and_census_cell_carry_the_extent_above_batch_1():
    k = CELL % "out"
    assert TE.BATCH_TAG == "|B"
    assert TE.batch_key(k, 1) == k
    assert TE.batch_key(k, 5) == k + "|B5"
    assert TE.batch_key(F.class_key(k, F.MODULE_TAG), 5) == k + "|module|B5"
    assert F.proof_unit(TE.batch_key(k, 5), "library", 118) == k + "|B5" != F.proof_unit(k, "library", 118)
    assert F.proof_unit(TE.batch_key(k + "|module", 5), F.MODULE_TAG, 118) == k + "|module|B5@118"


def test_the_pinned_core_reads_the_batch_extent_under_the_exact_word():
    assert tuple(int(x) for x in opt_core.__version__.split(".")[:4]) >= (0, 5, 212, 5)
    assert (
        "batch" in KT.select.__code__.co_varnames
        and hasattr(KT, "exact_batch_vouched")
        and KT.BATCH_NOTE == "exact_batch_unvouched"
    )


def test_trunk_class_serves_the_kernel_row_head_class_is_the_lines_statement():
    for d, dw in (("outgoing", "out"), ("incoming", "in")):
        hit, cell = _plan(118, 1, d, stack=NEWER)
        assert hit == ("row", "native_exact", CELL % dw, "native_exact"), hit
        assert cell == (CELL % dw, "native_exact")
        hit5, cell5 = _plan(118, 5, d, stack=NEWER)
        assert hit5 == ("line", "batched_cell:cueq"), hit5
        assert cell5 == ((CELL % dw) + "|B5", "cueq")
        sel = KT.select(9.0, "bf16", 128, 128, 118, d, word="exact", stack=NEWER, has_cueq=True, batch=5)
        assert sel.row == "cueq" and "exact_batch_unvouched(native_exact->cueq:B5)" in sel.reason, sel.reason


def test_sizes_the_table_already_gives_the_line_are_unchanged_but_named():
    assert _plan(60, 1)[0] == ("line", "cell:cueq")
    assert _plan(60, 5)[0] == ("line", "batched_cell:cueq")
    assert _plan(700, 1)[0] == ("line", "cell:cueq")
    assert _plan(700, 5)[0] == ("line", "batched_cell:cueq")
    for N in (101, 256, 257, 400, 512):
        assert _plan(N, 1)[0] == ("line", "cell:cueq"), (N, _plan(N, 1))
        assert _plan(N, 1, stack=NEWER)[0][:2] == ("row", "native_exact"), N
        assert _plan(N, 5, stack=NEWER)[0] == ("line", "batched_cell:cueq"), N
        assert _plan(N, 2, stack=NEWER)[0] == ("line", "batched_cell:cueq")


def test_tf32_head_class_and_module_statement_classes():
    hit, cell = _plan(118, 5, prec="tf32")
    assert hit == ("line", "batched_cell:cueq") and cell == ("9.0|tf32|C128|H128|N<=256|out|fwd|B5", "cueq"), (
        hit,
        cell,
    )
    assert _plan(118, 5, statement=F.MODULE_TAG, use_form=False) == (("line", "form_off"), None)
    h, c = _plan(118, 5, statement=F.MODULE_TAG, use_form=True)
    assert h[0] in ("row", "line") and (c is None or c[0].endswith("|B5")), (h, c)
    if h[0] == "row":
        assert h[1] == F.ROW and h[3] == F.WORD


def test_census_fields_name_the_batched_class_and_reason():
    saved = {
        k: (dict(v) if isinstance(v, dict) else list(v) if isinstance(v, list) else v) for k, v in TE.STATE.items()
    }
    try:
        TE.STATE["cells"].clear()
        TE.STATE["line"].clear()
        TE.STATE["served"].clear()
        TE.STATE["cells"][CELL % "out"] = "native_exact"
        TE.STATE["cells"][(CELL % "out") + "|B5"] = "cueq"
        TE.STATE["line"]["batched_cell:cueq"] = 8
        TE.STATE["served"]["native_exact"] = 1054
        f = TE.fields()
        assert "cells=9.0|bf16|C128|H128|N<=256|out|fwd:native_exact|9.0|bf16|C128|H128|N<=256|out|fwd|B5:cueq" in f, f
        assert "line=batched_cell:cueq:8" in f and "rows=native_exact:1054" in f, f
    finally:
        TE.STATE.clear()
        TE.STATE.update(saved)


def test_the_serving_closure_states_the_extent():
    import inspect

    src = inspect.getsource(TE.install)
    assert "key, cc, prec, C, D, N, B = _class(z, mod, direction, statement)" in src
    assert "_select(key, cc, prec, C, D, N, direction, statement, B)" in src
    assert "batch=int(B)" in inspect.getsource(TE.plan_class)

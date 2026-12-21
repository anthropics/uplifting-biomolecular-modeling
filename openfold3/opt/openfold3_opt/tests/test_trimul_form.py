"""Tests for the `trimul_form` optimization and its opt_core contract."""

import os
import re

import pytest

from openfold3_opt import _autoload, _core_gate, modes, registry, stack
from openfold3_opt.cells import trimul_exact as TE, trimul_form as F
from openfold3_opt.tests import _stubs
from opt_core.kernels import trimul as KT

HOME = _stubs.tree_home()
H100 = "H100:2.10.0+cu128/3.6.0/cueq0.10.0"  # H100 GPU and library versions, in `KT.stack_word()` format.


def test_statement_and_word_policy():
    assert F.statement_word(True) == "library" and F.statement_word(False) == F.MODULE_TAG == "module"
    assert F.provider_word("library") == "exact" == TE.WORD
    assert F.provider_word(F.MODULE_TAG) == F.WORD == "exact+of3_module"
    assert F.FORM == "of3_module" and F.ROW == "of3_form" and F.WORD == "exact+" + F.FORM
    k = "9.0|bf16|C64|H64|N<=400|out|fwd"
    assert F.class_key(k, "library") == k and F.class_key(k, F.MODULE_TAG) == k + "|module"
    assert F.proof_unit(k, "library", 384) == k
    # the module row: one proof per class and token count (cuBLAS heuristics are per shape)
    assert F.proof_unit(k + "|module", F.MODULE_TAG, 384) == k + "|module@384"
    assert F.proof_unit(k + "|module", F.MODULE_TAG, 400) != F.proof_unit(k + "|module", F.MODULE_TAG, 384)


def test_the_core_keys_the_exact_tier_by_this_engines_form():
    assert KT.FORMS[F.FORM] == F.ROW
    assert F.ROW in KT.ROW_NAMES and F.ROW in KT.EXACT_ROWS and F.ROW in KT.MODULE_EXACT_ROWS
    assert F.ROW not in KT.STOCK_ROWS and F.ROW not in TE.LINE_ROWS
    row = KT.table()["rows"][F.ROW]
    assert row["class"] == "exact" and "module" in row["exact_vs"].lower() and row.get("backward") is False


@pytest.mark.parametrize("cc", ["9.0", "8.0"])
@pytest.mark.parametrize("c", [64, 128])
@pytest.mark.parametrize("n", [199, 400, 800, 956, 1200])
@pytest.mark.parametrize("direction", ["outgoing", "incoming"])
def test_the_form_is_admitted_or_refused_by_name_at_this_engines_classes(cc, c, n, direction):
    answers = []
    for kw in (dict(word="exact", form=F.FORM), dict(word=F.WORD)):
        try:
            sel = KT.select(cc, "bf16", c, c, n, direction, stack=H100, has_cueq=True, **kw)
        except KT.Refusal as e:
            assert e.row == F.ROW and e.kind
            answers.append(("refused",))
            continue
        assert sel.row == F.ROW and sel.word == "exact"
        assert sel.cls and sel.reason
        answers.append((sel.row, sel.cell))
    assert answers[0] == answers[1]


@pytest.mark.parametrize("c,n", [(64, 400), (64, 1200), (128, 400), (128, 1200)])
def test_a_bare_tier_word_never_names_the_module_row(c, n):
    for word in ("exact", "fast", "big"):
        try:
            sel = KT.select("9.0", "bf16", c, c, n, "outgoing", word=word, stack=H100, has_cueq=True)
        except KT.Refusal:
            continue
        assert sel.row not in KT.MODULE_EXACT_ROWS, (word, c, n, sel.row)


def test_switch_grammar_and_arming(monkeypatch):
    assert F.ENV == "OPENFOLD3_OPT_TRIMUL_EXACT_FORM" and F.VALUES == ("1",)
    assert F.requested({F.ENV: "1"}) and not F.requested({}) and not F.requested({F.ENV: " "})
    with pytest.raises(ValueError):
        F.requested({F.ENV: "yes"})
    saved = dict(F.STATE)
    try:
        F.STATE.update(installed=False, state="off", reason=None)
        assert F.arm(KT, {}) is False and F.STATE["state"] == "off" and not F.serving()
        assert re.match(
            r"^\[openfold3-opt/trimul_form\] LEVER name=trimul_form state=off reason=not_requested$", F.census_line()
        )
        F.STATE.update(installed=False, state="off", reason=None)
        fake = type(
            "KT", (), {"MODULE_EXACT_ROWS": ("of3_form",), "ROW_NAMES": ("v4", "cueq", "of3_form"), "FORMS": {}}
        )
        assert (
            F.arm(fake, {F.ENV: "1"}) is False
            and F.STATE["state"] == "refused"
            and F.STATE["reason"].startswith("core_form_absent:of3_module")
        )
        F.STATE.update(installed=False, state="off", reason=None)
        assert F.arm(KT, {F.ENV: "1"}) is True and F.serving()
        F.bump("served", "calls", 2)
        F.note_proven("9.0|bf16|C64|H64|N<=400|out|fwd|module", "9.0|bf16|C64|H64|N<=400|out|fwd|module@400")
        F.bump("line", "first_call_proof", 2)
        F.STATE["cells"]["9.0|bf16|C64|H64|N<=400|out|fwd"] = 1
        line = F.census_line()
        assert re.match(
            r"^\[openfold3-opt/trimul_form\] LEVER name=trimul_form state=on word=exact\+of3_module row=of3_form served=\d+ proven=\S+ shapes=\d+ refused=\S+ line=\S+ cells=\S+$",
            line,
        ), line
        assert (
            " served=2 " in line
            and " shapes=1 " in line
            and " refused=none " in line
            and " line=first_call_proof:2 " in line
        )
    finally:
        F.STATE.clear()
        F.STATE.update(saved)
        F.STATE.update(served=0, proven=[], shapes=[], refused={}, line={}, cells={})


def test_trimul_exact_census_names_the_form_state():
    saved = dict(TE.STATE)
    try:
        TE.STATE.update(installed=True, state="on", form="on")
        line = TE.census_line()
        assert re.match(
            r"^\[openfold3-opt/trimul_exact\] LEVER name=trimul_exact state=on word=exact form=on rows=\S+ line=\S+ proven=\S+ bits_differ=\S+ cells=\S+$",
            line,
        ), line
    finally:
        TE.STATE.clear()
        TE.STATE.update(saved)


def test_wiring_modes_registry_stack_autoload_pin():
    ln = modes.LINES[("exact", "cueq")]
    lv = list(ln.levers)
    # `trimul_form` is off by default. Mode `exact` enables `trimul_exact` but does not set the form's flag.
    assert "trimul_exact" in lv and "trimul_form" not in lv
    assert ln.env.get(F.ENV) is None and ln.env.get(TE.ENV) == "1"
    assert all("trimul_form" not in modes.LINES[k].levers for k in modes.LINES)
    assert modes.TRIMUL_EXACT_ENVS == (TE.ENV, F.ENV) and modes.TRIMUL_EXACT_ENVS in modes.CELL_FAMILIES
    assert modes.LEVER_SWITCHES["trimul_form"] == (F.ENV,) and modes.LEVER_SWITCHES["trimul_exact"] == (TE.ENV, F.ENV)
    assert modes.LEVERS_OFF_TAKES["trimul_exact"] == ("trimul_form",)
    lever = registry.LEVERS["trimul_form"]
    assert lever.tier == registry.EXACT and lever.env_keys == (F.ENV,) and lever.modes == () and lever.kit == "cells"
    assert "trimul_form" not in registry.A100_TESTED
    assert "trimul_form" in stack._PROBES and F.ENV in _autoload.DECLARED
    pin = _core_gate.read_table(os.path.join(HOME, "opt", "pyproject.toml"), "tool.opt_core")
    assert _core_gate.version_tuple(pin["version"]) >= _core_gate.version_tuple(F.CORE_FLOOR) == (0, 5, 67, 0)


def test_levers_off_form_alone_and_taken_along():
    res = modes.resolve("exact", HOME, environ={modes.ENV_LEVERS_OFF: "trimul_form"}, n_tokens=400)
    assert "trimul_form" not in res.levers and "trimul_exact" in res.levers
    assert F.ENV not in res.exports and res.exports.get(TE.ENV) == "1"
    res2 = modes.resolve("exact", HOME, environ={modes.ENV_LEVERS_OFF: "trimul_exact"}, n_tokens=400)
    assert "trimul_exact" not in res2.levers and "trimul_form" not in res2.levers
    assert TE.ENV not in res2.exports and F.ENV not in res2.exports

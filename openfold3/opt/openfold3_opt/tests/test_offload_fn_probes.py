"""Test detection of offload optimizations when the patched method is wrapped or replaced."""

import sys
import types

from openfold3_opt import stack


def _fake_offload(**extra):
    ns = types.SimpleNamespace(_APPLIED=True, **extra)
    sys.modules["of3_offload"] = ns
    return ns


def _fake_model_module(run_trunk_fn):
    class OpenFold3:
        pass

    OpenFold3.run_trunk = run_trunk_fn
    mod = types.SimpleNamespace(OpenFold3=OpenFold3)
    sys.modules["openfold3.projects.of3_all_atom.model"] = mod
    return OpenFold3


def _clear():
    for k in ("of3_offload", "openfold3.projects.of3_all_atom.model"):
        sys.modules.pop(k, None)


def test_direct_identity_is_applied():
    def offload_run_trunk(self, *a, **k):
        pass

    _fake_offload(run_trunk=offload_run_trunk)
    _fake_model_module(offload_run_trunk)
    try:
        assert stack.lever_applied("recycle_rows") is True
    finally:
        _clear()


def test_transparent_wrapper_reads_as_applied_not_unavailable():
    def offload_run_trunk(self, *a, **k):
        pass

    def install_timer(orig):
        def run_trunk(self, *a, **k):
            return orig(self, *a, **k)

        return run_trunk

    _fake_offload(run_trunk=offload_run_trunk)
    cls = _fake_model_module(install_timer(offload_run_trunk))
    try:
        assert stack.lever_applied("recycle_rows") is True
        r = stack.levers_record({"levers_requested": ["recycle_rows"]})
        assert r["levers_applied"] == ["recycle_rows"] and r["levers_unavailable"] == []
    finally:
        _clear()


def test_double_wrapped_still_reachable():
    """Check that an optimization behind two wrapper layers is still detected."""

    def offload_run_trunk(self, *a, **k):
        pass

    def wrap(orig):
        def inner(self, *a, **k):
            return orig(self, *a, **k)

        return inner

    _fake_offload(run_trunk=offload_run_trunk)
    _fake_model_module(wrap(wrap(offload_run_trunk)))
    try:
        assert stack.lever_applied("recycle_rows") is True
    finally:
        _clear()


def test_genuinely_untouched_is_unavailable_with_the_stock_qualname_named():
    def offload_run_trunk(self, *a, **k):
        pass

    def stock_run_trunk(self, *a, **k):
        pass

    stock_run_trunk.__module__ = "openfold3.projects.of3_all_atom.model"
    stock_run_trunk.__qualname__ = "OpenFold3.run_trunk"

    _fake_offload(run_trunk=offload_run_trunk)
    _fake_model_module(stock_run_trunk)
    try:
        assert stack.lever_applied("recycle_rows") is False
        r = stack.levers_record({"levers_requested": ["recycle_rows"]})
        assert r["levers_unavailable"] == ["recycle_rows"]
        assert "openfold3.projects.of3_all_atom.model.OpenFold3.run_trunk" in r["lever_evidence"]["recycle_rows"]
    finally:
        _clear()


def test_a_different_functions_wrapper_is_not_a_false_positive():
    def offload_run_trunk(self, *a, **k):
        pass

    def unrelated(self, *a, **k):
        pass

    def wrap(orig):
        def inner(self, *a, **k):
            return orig(self, *a, **k)

        return inner

    _fake_offload(run_trunk=offload_run_trunk)
    _fake_model_module(wrap(unrelated))
    try:
        assert stack.lever_applied("recycle_rows") is False
        r = stack.levers_record({"levers_requested": ["recycle_rows"]})
        evidence = r["lever_evidence"]["recycle_rows"]
        assert "inner" in evidence and "offload_run_trunk" not in evidence
    finally:
        _clear()


def test_offload_fn_detail_reports_absent_when_class_unresolvable():
    _fake_offload(run_trunk=lambda self, *a, **k: None)
    sys.modules.pop("openfold3.projects.of3_all_atom.model", None)
    try:
        assert stack._offload_fn_detail("recycle_rows") == "absent"
    finally:
        _clear()


def test_offload_fn_detail_is_none_for_a_lever_outside_the_table():
    assert stack._offload_fn_detail("chunk_pin") is None
    assert stack._offload_fn_detail("not_a_real_lever") is None

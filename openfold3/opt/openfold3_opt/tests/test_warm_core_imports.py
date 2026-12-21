"""Tests for `warm_core_imports`, which preloads libraries when a mode other than `off` is enabled."""

import sys
import types

import openfold3_opt as pkg


def test_a_core_without_the_attribute_is_tolerated():
    fake = types.ModuleType("opt_core")
    assert pkg.warm_core_imports(fake) is None


def test_torch_is_asked_before_the_ops_library():
    """Check that torch is preloaded first so cuEquivariance can find libnvrtc and libcudart."""
    seen = {}
    fake = types.ModuleType("opt_core")

    def rec(libraries=None, rows=None, *, origin="kit"):
        seen["libraries"] = tuple(libraries)
        return {n: "absent" for n in libraries}

    fake.warm_imports = rec
    rep = pkg.warm_core_imports(fake)
    libs = seen["libraries"]
    assert (
        libs == pkg.WARM_LIBRARIES
        and libs[0] == "torch"
        and libs.index("cuequivariance_ops_torch") < libs.index("cuequivariance_torch")
    )
    assert rep == {n: "absent" for n in libs}


def test_a_warm_imports_without_the_libraries_parameter_is_called_plain():
    calls = []
    fake = types.ModuleType("opt_core")
    fake.warm_imports = lambda: (calls.append(1), "warm")[1]
    assert pkg.warm_core_imports(fake) == "warm" and calls == [1]


def test_enable_off_never_warms(monkeypatch):
    called = []
    monkeypatch.setattr(pkg, "warm_core_imports", lambda core=None: called.append(1))
    rep = pkg.enable("off")
    assert called == [] and rep.get("active") is False

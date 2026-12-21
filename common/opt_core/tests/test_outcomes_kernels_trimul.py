"""Tests of opt_core.trimul fallback and error handling, using stub kernel modules without a GPU."""

import sys
import types

import pytest

from opt_core import trimul as T


class _TU(ValueError):
    """Stub for fpf_trimul_v4's TrimulUnsupported exception."""

    def __init__(self, reason, detail=""):
        super().__init__("fpf_trimul_v4.generic: unsupported (%s) %s" % (reason, detail))
        self.reason = reason
        head = str(reason).split(":", 1)[0]
        if head in ("none", "probe-failed"):
            self.cannot_run = True


class _Z:
    is_cuda = True

    def __init__(self, n=512, c=128, dtype="bfloat16"):
        self.shape, self.dtype = (n, n, c), dtype
        self.device = types.SimpleNamespace(type="cuda")

    def dim(self):
        return 3


def _weights(m):
    return {k: types.SimpleNamespace(detach=lambda: None, dtype="bfloat16") for k in T.WEIGHT_KEYS}


@pytest.fixture
def stub_v4(monkeypatch):
    """Install a stub fpf_trimul_v4 package controlled by `state`."""
    top = types.ModuleType("fpf_trimul_v4")
    top.__version__ = "4.3.0-stub"
    top.__file__ = "/nonexistent/fpf_trimul_v4/__init__.py"
    G = types.ModuleType("fpf_trimul_v4.generic")
    G.TrimulUnsupported = _TU
    G.COUNTS = {"version": "4.3.0-stub"}
    G.state = {"supported": (True, ""), "raise": None, "served": 0}
    G.pack_weights = lambda **kw: {"packed": True}
    G.supported = lambda z, mask=None, weights=None: G.state["supported"]

    def trimul(z, mask, direction, weights, residual, pad):
        if G.state["raise"] is not None:
            raise G.state["raise"]
        G.state["served"] += 1
        return "kernel-out"

    G.trimul = trimul
    monkeypatch.setitem(sys.modules, "fpf_trimul_v4", top)
    monkeypatch.setitem(sys.modules, "fpf_trimul_v4.generic", G)
    monkeypatch.setattr(T, "_compute_input", lambda call, autocast_input: call.z)
    return G


def _lever(**kw):
    return T.Lever(
        "acme-opt", "fast", provider=T.fpf_v4(_weights), expected=("mode_stock", "below_min_tokens", "c=64/64"), **kw
    )


def _call(**kw):
    return T.Call(
        module=types.SimpleNamespace(),
        z=_Z(**kw),
        mask=None,
        direction="outgoing",
        residual=False,
        orig=lambda: "engine-out",
    )


def test_structural_refusal_mid_call_is_a_counted_fallback(stub_v4):
    L = _lever()
    assert L.serve(_call()) == "kernel-out"
    stub_v4.state["raise"] = _TU("c=64/64", "c_z=64 d=64")
    assert L.serve(_call()) == "engine-out"
    c = L.census()
    assert c["served"] == 1 and c["fallback"] == {"c=64/64": 1} and c["errors"] == {} and L.gate().ok


@pytest.mark.parametrize("reason", ["none:CompilationError", "probe-failed"])
def test_cannot_run_mid_call_propagates_and_is_never_rerouted(stub_v4, reason):
    L = _lever()
    stub_v4.state["raise"] = _TU(reason, "the SAFE cell failed to build")
    with pytest.raises(_TU) as e:
        L.serve(_call())
    assert T.cannot_run(e.value) and e.value.reason == reason
    c = L.census()
    assert c["served"] == 0 and c["fallback"] == {} and c["errors"] == {}


def test_cannot_run_without_the_attribute_is_wrapped_by_reason_head(stub_v4):
    class _Old(ValueError):
        def __init__(self, reason):
            super().__init__(reason)
            self.reason = reason

    stub_v4.TrimulUnsupported = _Old
    L = _lever()
    stub_v4.state["raise"] = _Old("none:OutOfResources")
    with pytest.raises(T.CannotRun) as e:
        L.serve(_call())
    assert (
        e.value.cannot_run
        and e.value.reason == "none:OutOfResources"
        and "fpf_v4" in str(e.value)
        and "Use a mode without this optimization" in str(e.value)
    )


def test_supported_false_with_a_cannot_run_reason_refuses_at_eligibility(stub_v4):
    L = _lever()
    stub_v4.state["supported"] = (False, "probe-failed")
    with pytest.raises(T.CannotRun) as e:
        L.serve(_call())
    assert e.value.reason == "probe-failed" and L.census()["fallback"] == {}
    stub_v4.state["supported"] = (False, "no-cell")
    assert L.serve(_call()) == "engine-out" and L.census()["fallback"] == {"no-cell": 1}


def test_the_packages_cannot_run_function_is_consulted_when_present(stub_v4):
    stub_v4.cannot_run = lambda reason: str(reason) == "custom-off"
    assert T._v4_cannot_run(stub_v4, reason="custom-off") and not T._v4_cannot_run(stub_v4, reason="none:X")
    del stub_v4.cannot_run
    assert (
        T._v4_cannot_run(stub_v4, reason="none:X")
        and T._v4_cannot_run(stub_v4, reason="probe-failed")
        and not T._v4_cannot_run(stub_v4, reason="c=64/64")
    )
    assert T._v4_cannot_run(stub_v4, exc=_TU("none:E")) and not T._v4_cannot_run(
        stub_v4, exc=types.SimpleNamespace(cannot_run=False, reason="none:E")
    )


def test_generic_kernel_errors_still_reroute_per_call(stub_v4):
    L = _lever()
    stub_v4.state["raise"] = RuntimeError("illegal memory access")
    assert L.serve(_call()) == "engine-out"
    assert L.census()["errors"] == {"RuntimeError": 1} and not L.gate().ok

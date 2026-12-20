"""Test that routed kernels resolve to the opt_core copies."""

import os
import sys

import pytest
from opt_core import kernels as KR

from protenix_v1_opt import kit as K
from protenix_v1_opt import report as R
from protenix_v1_opt import stack

from .conftest import KIT


def _core_kernel_drift():
    """Return the first mismatch between a routed kernel and its opt_core copy, or None."""
    for name in stack.ROUTED_KERNELS:
        problems = KR.verify_carry(name)
        if problems:
            return problems[0]
    return None


_CORE_DRIFT = _core_kernel_drift()


def _export_vars():
    out = set()
    for name in stack.ROUTED_KERNELS:
        out.update((KR.sums(name).get("exports") or {}).keys())
    return sorted(out)


_EXPORT_VARS = _export_vars()


@pytest.fixture(autouse=True)
def _no_routes():
    saved = list(sys.meta_path)
    env = {k: os.environ.get(k) for k in _EXPORT_VARS}
    for name in stack.ROUTED_KERNELS:
        sys.modules.pop(name, None)
    yield
    sys.meta_path[:] = saved
    for k, v in env.items():
        (os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v))


@pytest.mark.skipif(_CORE_DRIFT is not None, reason=f"opt_core kernel drift, core-side: {_CORE_DRIFT}")
def test_the_kit_dirs_answer_no_routed_name():
    for name in stack.ROUTED_KERNELS:
        assert KR.resolve(name, K.kit_sys_paths(KIT)) is None, name
    assert "fpf_trimul_v4" not in stack.ROUTED_KERNELS


@pytest.mark.skipif(_CORE_DRIFT is not None, reason=f"opt_core kernel mismatch: {_CORE_DRIFT}")
def test_routes_resolve_to_the_core_and_check_before_import():
    out = stack.route_kernels(KIT)
    assert set(out["routed"]) == set(stack.ROUTED_KERNELS)
    for name, v in out["routed"].items():
        assert v["resolved"] == v["core_copy"] == KR.carried_path(name), v
        assert name not in sys.modules
    from opt_core.attn import pair_fused as PF

    assert (
        out["exports"] == PF.carried_exports(list(stack.ROUTED_KERNELS)) and "FPF_TRIMUL_V4_CELLS" not in out["exports"]
    )
    assert set(out["exports"]) == set(_EXPORT_VARS) and all(os.path.isfile(v) for v in out["exports"].values())
    assert all(os.environ[k] == v for k, v in out["exports"].items())
    assert KR.routed() == sorted(stack.ROUTED_KERNELS)
    line = R.kernels_line({"kernels": out})
    assert (
        line.startswith("[protenix-v1-opt] KERNELS flash_triattn=")
        and all(f"{n}={v['resolved']}" in line for n, v in out["routed"].items())
        and line.endswith(")")
    )


@pytest.mark.skipif(_CORE_DRIFT is not None, reason=f"opt_core kernel drift, core-side: {_CORE_DRIFT}")
def test_an_unrouted_kit_copy_is_still_the_kit_path():
    stack.route_kernels(KIT)
    assert KR.resolve("fastln_prebuilt", [os.path.join(KIT, "lib")]) == os.path.join(KIT, "lib", "fastln_prebuilt.py")


def test_a_missing_export_refuses_by_name(monkeypatch):
    from opt_core.attn import pair_fused as PF

    needed = sorted(
        (n, var)
        for n in stack.ROUTED_KERNELS
        for var, spec in (KR.sums(n).get("exports") or {}).items()
        if spec.get("required")
    )
    if not needed:
        pytest.skip("no dispatched kernel has a required export in this opt_core version")
    monkeypatch.setattr(PF, "carried_exports", lambda names: {})
    name, var = needed[0]
    with pytest.raises(stack.ActivationError, match=f"{name} exports: {var} not exported"):
        stack.route_kernels(KIT)

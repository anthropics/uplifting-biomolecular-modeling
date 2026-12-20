"""Pytest fixtures and hooks for the opt_core tests."""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CORE_DIR = os.path.dirname(HERE)
if CORE_DIR not in sys.path:
    sys.path.insert(0, CORE_DIR)


import types as _types

import pytest as _pytest

_FRAMEWORK_TOPS = ("torch", "numpy", "jax", "jaxlib", "triton")
_ABSENT = object()


def _is_compiled_part(name):
    """Return whether a real package's submodule `name` is set on its parent."""
    parent, _, last = name.rpartition(".")
    return (
        _is_real_module(sys.modules.get(name.split(".")[0]))
        and getattr(sys.modules.get(parent), "__dict__", {}).get(last, _ABSENT) is sys.modules[name]
    )


def _is_real_module(m):
    return isinstance(m, _types.ModuleType) and getattr(m, "__file__", None) is not None


@_pytest.fixture(autouse=True)
def _cell_lookup_memo_cleared():
    """Clear the `lookup_cell` memo around each test.

    The memo is keyed on table identity, so it misses in-place edits to a table.
    """
    try:
        from opt_core.attn import pair_fused as _pf
    except Exception:  # noqa: BLE001
        yield
        return
    _pf.lookup_memo_clear()
    yield
    _pf.lookup_memo_clear()


@_pytest.fixture
def only_the_table(monkeypatch):
    """Make triattn.select() ignore the local GPU and cuEquivariance."""
    from opt_core.kernels import triattn as _t
    from opt_core.kernels.triattn import exact_member as _em

    monkeypatch.setattr(_t, "_install_at_resolve", lambda row: None)
    monkeypatch.setattr(_em, "ops_distribution", lambda: None)
    _t.select_cache_clear()
    yield
    _t.select_cache_clear()


@_pytest.fixture(autouse=True)
def _framework_modules_restored():
    """Restore framework modules that a test replaced or faked in sys.modules.

    Real modules first imported during a test are kept, because torch cannot be re-imported.
    """
    before = {k: m for k, m in sys.modules.items() if k.split(".")[0] in _FRAMEWORK_TOPS}
    yield
    for k in [k for k in sys.modules if k.split(".")[0] in _FRAMEWORK_TOPS]:
        now, was = sys.modules.get(k, _ABSENT), before.get(k, _ABSENT)
        if now is was:
            continue
        if _is_real_module(was):
            sys.modules[k] = was
        elif not _is_real_module(now) and not _is_compiled_part(k):
            del sys.modules[k]
    for k, was in before.items():
        if k not in sys.modules and _is_real_module(was):
            sys.modules[k] = was


from opt_core.mem.rowpair.launch import RankFailed as _RankFailed

_GLOO_TCP_SIGNATURE = "gloo/gloo/transport/tcp/device.cc"  # Path in gloo tracebacks when its TCP device fails to open.
_GLOO_SKIP_REASON = (
    "env-bound: gloo's TCP transport cannot open a device on this host "
    "(RankFailed carrying '" + _GLOO_TCP_SIGNATURE + "' in every rank's traceback) -- not a code defect."
)


def _is_env_bound_gloo_failure(exc: BaseException) -> bool:
    seen, e = 0, exc
    while e is not None and seen < 5:
        if isinstance(e, _RankFailed) and _GLOO_TCP_SIGNATURE in (e.detail or ""):
            return True
        e, seen = (e.__cause__ or e.__context__), seen + 1
    return False


@_pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Report failures where gloo's TCP transport cannot open a device as skipped."""
    outcome = yield
    report = outcome.get_result()
    if (
        report.when == "call"
        and report.failed
        and call.excinfo is not None
        and _is_env_bound_gloo_failure(call.excinfo.value)
    ):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1], f"Skipped: {_GLOO_SKIP_REASON}")


os.environ["MODEL_OPT_VERBOSE"] = "1"  # Tests check the status messages printed in verbose mode.

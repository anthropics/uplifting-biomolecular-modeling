"""Shared pytest fixtures and collection hooks for the kit's tests."""

import importlib.util
import os
import sys

import pytest

try:  # Without CUDA, run the row-sharded mode's triangle attention in PyTorch.
    import torch as _torch

    if not _torch.cuda.is_available():
        os.environ.setdefault("ROWPAIR_TRIATT_CORE", "torch")
except Exception:  # noqa: BLE001
    pass

from opendde_opt import _core_gate, _producers as _prod


def _gate_refusal():
    import io
    import os

    try:
        _core_gate.gate(
            os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "__init__.py"),
            "opendde-opt",
            stream=io.StringIO(),
        )
    except _core_gate.CoreGateRefused as e:
        return e.line.strip()
    return None


sys.dont_write_bytecode = True
os.environ.pop("OPENDDE_ROOT_DIR", None)  # The tests must not pick up installed weights.


@pytest.fixture(autouse=True, scope="module")
def _import_opendde_afresh():
    from opt_core import autoload
    from opendde_opt import schedhost, structoksync, zprephoist

    for site in [site for site in autoload._PATCHES if site[0].startswith(("opendde.", "runner."))]:
        patch = autoload._PATCHES.pop(site)
        patch.disarm()
        patch.state = "disarmed"
    schedhost._PATCH.update(sched=None, aug=None)
    structoksync._PATCH.clear()
    zprephoist._PATCH.update(perm=None)
    for name in [name for name in sys.modules if name.partition(".")[0] in ("opendde", "runner")]:
        del sys.modules[name]


@pytest.fixture(autouse=True, scope="module")
def no_gpu_in_sharded_cpu_tests(request):
    """Hide the GPU from sharded tests."""
    with pytest.MonkeyPatch.context() as patch:
        if request.path.match("test_tp_*.py") and "_torch" in globals():
            _torch.cuda.device_count()  # PyTorch caches the device count, so read it before hiding the GPU.
            patch.setenv("ROWPAIR_TRIATT_CORE", "torch")
            patch.setenv("CUDA_VISIBLE_DEVICES", "")
            patch.setattr(_torch.cuda, "is_available", lambda: False)
        yield


@pytest.fixture(autouse=True)
def _chunk_lift_plan_reset():
    from opendde_opt import chunklift

    chunklift._reset()
    yield
    chunklift._reset()


@pytest.fixture(autouse=True)
def _house_lever_state_reset():
    from opendde_opt import ablate, lnstream, lncore, tmpldedup, keeppool, stepgraph, schedhost, structoksync

    lnstream._reset()
    lncore._reset()
    ablate._reset()
    tmpldedup._reset()
    keeppool._reset()
    stepgraph._reset()
    schedhost._reset()
    structoksync._reset()
    from opendde_opt import writer_overlap, prefetch, zprephoist

    writer_overlap._reset()
    prefetch._reset()
    zprephoist._reset()
    yield
    lnstream._reset()
    lncore._reset()
    ablate._reset()
    tmpldedup._reset()
    keeppool._reset()
    stepgraph._reset()
    schedhost._reset()
    structoksync._reset()
    writer_overlap._reset()
    prefetch._reset()
    zprephoist._reset()


@pytest.fixture(autouse=True)
def _card_memory_unprobed(monkeypatch):
    """Mark GPU memory as probed but unknown, so the `big` mode defaults ignore the local GPU."""
    from opendde_opt import big

    monkeypatch.setitem(big._CARD, "probed", True)
    monkeypatch.setitem(big._CARD, "memory_mib", None)
    yield


NEEDS_FPF_BYTES = {
    "test_exact_arms_the_kits_own_shim_and_wraps_get_default_runner": (
        "activates S1 in-process (fpf_engines.enable_from_env on the kit's bytes)"
    ),
    "test_exact_strips_preset_switches_before_the_shim_reads_them": "activates S1 in-process",
    "test_overrides_are_exported_after_the_line_and_recorded": "activates S1 in-process",
    "test_env_route_fires_after_the_trigger_and_arms_the_kit_shim": (
        "activates S1 through the autoload finder in a subprocess"
    ),
}
FPF_BYTES_IMPORTABLE = all(importlib.util.find_spec(m) is not None for m in ("torch", "triton"))


def pytest_collection_modifyitems(config, items):
    # Skip most tests if the installed opt_core fails this kit's version check.
    older = _gate_refusal() or _prod.refusal()
    if older:
        skip = pytest.mark.skip(
            reason=f"opt_core {older} is too old, requires >= {_prod.MIN_CORE}. Only tests/test_core_gate.py runs."
        )
        for item in items:
            if "test_core_gate.py" not in str(item.fspath):
                item.add_marker(skip)
    if FPF_BYTES_IMPORTABLE:
        return
    for item in items:
        why = NEEDS_FPF_BYTES.get(item.name)
        if why:
            item.add_marker(
                pytest.mark.skip(
                    reason=(
                        f"{why}; the kit's FPF TriMul kernels import torch and triton, which are not installed "
                        "(opt[test] requires triton, and torch must match the expected environment)"
                    )
                )
            )


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "pending_rebase: the test sees the registry's real testing of the pinned opendde (no test testing)"
    )
    config.addinivalue_line(
        "markers",
        "stack_gate: the test sees the real start-up stack assertion (stack.stack_mismatch) instead of a passing one",
    )


@pytest.fixture(autouse=True)
def weights_digest_memo(tmp_path_factory, monkeypatch):
    d = str(tmp_path_factory.mktemp("weights_digest"))
    monkeypatch.setenv("MODEL_OPT_WEIGHTS_DIGEST_DIR", d)
    monkeypatch.delenv("MODEL_OPT_WEIGHTS_SHA256", raising=False)
    monkeypatch.delenv("LAYERNORM_TYPE", raising=False)
    monkeypatch.setenv("MODEL_OPT_TEST_KERNELS_UNCONFIRMED", "1")
    return d


@pytest.fixture(autouse=True)
def tested_pin(request, monkeypatch):
    from opendde_opt import registry, stack
    from opendde_opt.tests import _stubs

    if not request.node.get_closest_marker("stack_gate"):
        monkeypatch.setattr(stack, "stack_mismatch", lambda tree=None: None)
    if request.node.get_closest_marker("pending_rebase"):
        return None
    monkeypatch.setitem(registry.TESTED_ON, _stubs.PINNED, frozenset(registry.LEVERS))
    for k in list(registry.LINES_ON_HOLD):
        monkeypatch.delitem(registry.LINES_ON_HOLD, k)
    return _stubs.PINNED


@pytest.fixture
def weights_root(tmp_path, monkeypatch):
    from opendde_opt.tests import _stubs

    root = _stubs.weights_root(str(tmp_path / "weights_root"))
    monkeypatch.setenv("OPENDDE_ROOT_DIR", root)
    return root


def run_sharded_or_skip(*args, **kwargs):
    from opt_core.mem.rowpair import launch

    try:
        return launch.run_sharded(*args, **kwargs)
    except launch.RankFailed as e:
        detail = e.detail or ""
        if "gloo/transport/tcp/device.cc" in detail and "Operation not permitted" in detail:
            last_line = detail.strip().splitlines()[-1] if detail.strip() else str(e)
            pytest.skip(
                f"gloo's CPU TCP transport is refused at the OS level (rank {e.rank}: {last_line}) "
                "-- a network restriction on this box, not a kit correctness issue"
            )
        raise


os.environ["MODEL_OPT_VERBOSE"] = "1"  # Tests check the status lines printed in verbose mode.

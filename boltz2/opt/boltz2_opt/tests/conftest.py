"""Skip markers for tests that need boltz2_opt and opt_core installed, or a CUDA GPU."""

import os
import subprocess
import sys

import pytest

_CORE_INSTALLED = None
_GPU_AVAILABLE = None
requires_core = pytest.mark.requires_core
requires_gpu = pytest.mark.requires_gpu


def _core_installed() -> bool:
    """Return whether boltz2_opt and opt_core import without PYTHONPATH."""
    global _CORE_INSTALLED
    if _CORE_INSTALLED is None:
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        r = subprocess.run(
            [sys.executable, "-c", "import boltz2_opt, opt_core"], env=env, capture_output=True, timeout=30
        )
        _CORE_INSTALLED = r.returncode == 0
    return _CORE_INSTALLED


def _gpu_available() -> bool:
    global _GPU_AVAILABLE
    if _GPU_AVAILABLE is None:
        try:
            import torch

            _GPU_AVAILABLE = bool(torch.cuda.is_available())
        except Exception:
            _GPU_AVAILABLE = False
    return _GPU_AVAILABLE


@pytest.fixture(autouse=True)
def _forget_earlier_runs(monkeypatch):
    """Re-enable optimizations that an earlier test may have turned off."""
    monkeypatch.setattr("boltz2_opt.modes._RUN_OFF", {})


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "requires_core(reason): needs boltz2_opt/opt_core actually pip-installed (not just on PYTHONPATH)"
    )
    config.addinivalue_line("markers", "requires_gpu(reason): needs a real CUDA device")


def _skip_reason(mark, default):
    return mark.kwargs.get("reason") or (mark.args[0] if mark.args else None) or default


def pytest_collection_modifyitems(config, items):
    for item in items:
        core_mark = item.get_closest_marker("requires_core")
        if core_mark is not None and not _core_installed():
            item.add_marker(
                pytest.mark.skip(
                    reason=_skip_reason(core_mark, "requires_core: boltz2_opt/opt_core not pip-installed on this box")
                )
            )
        gpu_mark = item.get_closest_marker("requires_gpu")
        if gpu_mark is not None and not _gpu_available():
            item.add_marker(pytest.mark.skip(reason=_skip_reason(gpu_mark, "requires_gpu: no CUDA device on this box")))


os.environ["MODEL_OPT_VERBOSE"] = "1"  # Tests check the status lines that verbose mode prints.

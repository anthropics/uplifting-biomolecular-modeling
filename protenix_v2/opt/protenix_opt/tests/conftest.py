"""Pytest fixtures that run each test in a temporary directory holding stub inputs.

Don't install a .pth for `protenix_opt` here, as it would leak into venvs that use system site packages.
"""

import os
import subprocess
import sys
import textwrap
from unittest import mock

import pytest

os.environ["MODEL_OPT_VERBOSE"] = "1"  # Tests check the verbose status output.

from protenix_opt.tests import _stock_stub

STUB_INPUTS = ("x", "in.json", "a.json", "b.json", "FAIL", "IMPORT_KIT")

_GLOO_PROBE = textwrap.dedent("""
    import os
    os.environ["MASTER_ADDR"] = "127.0.0.1"; os.environ["MASTER_PORT"] = "0"
    import torch.distributed as dist
    try:
        dist.init_process_group(backend="gloo", rank=0, world_size=1, store=dist.HashStore())
        dist.destroy_process_group()
        print("PROBE_OK")
    except RuntimeError as e:
        print("PROBE_FAIL" if "Operation not permitted" in str(e) else f"PROBE_OTHER:{e}")
""")


def _can_use_gloo() -> bool:
    try:
        r = subprocess.run([sys.executable, "-c", _GLOO_PROBE], capture_output=True, text=True, timeout=30)
    except Exception:  # noqa: BLE001
        return False
    return r.returncode == 0 and r.stdout.strip() == "PROBE_OK"


GLOO_OK = _can_use_gloo()
needs_gloo = pytest.mark.skipif(
    not GLOO_OK, reason="gloo TCP device setup refuses 'Operation not permitted' (no raw socket option here)"
)


def _has_durable_protenix_opt_install() -> bool:
    """Return whether `protenix_opt` imports without PYTHONPATH."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    try:
        r = subprocess.run(
            [sys.executable, "-s", "-c", "import protenix_opt"], capture_output=True, env=env, timeout=30
        )
    except Exception:  # noqa: BLE001
        return False
    return r.returncode == 0


HAS_DURABLE_INSTALL = _has_durable_protenix_opt_install()
needs_durable_install = pytest.mark.skipif(
    not HAS_DURABLE_INSTALL,
    reason=(
        "protenix_opt is reachable only via this process's own PYTHONPATH, not a durable site install (pip install "
        "-e opt); the stock 'clean subprocess' route strips PYTHONPATH and needs the real thing"
    ),
)


@pytest.fixture(autouse=True)
def _fresh_warnings(monkeypatch):
    """Reset opt_core's warn-once state so that each test sees its warnings."""
    if lost := sys.modules.get("opt_core.lost"):
        monkeypatch.setattr(lost, "_WARNED", set())
        monkeypatch.setattr(lost, "_LINES", [])


@pytest.fixture(autouse=True)
def _isolate(request, monkeypatch):
    """Restore `os.environ` after each test, and unload Protenix modules for some test files."""
    if request.path.stem in ("test_enable_gates", "test_instance_counter", "test_supported_gpu", "test_surface_lines"):
        for name in [name for name in sys.modules if name.partition(".")[0] == "protenix"]:
            monkeypatch.delitem(sys.modules, name)
    with mock.patch.dict(os.environ):
        yield


@pytest.fixture(autouse=True)
def _stub_inputs_cwd(tmp_path, monkeypatch):
    for name in STUB_INPUTS:
        _stock_stub.input_json(str(tmp_path / name), names=(name.split(".")[0],))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(_stock_stub.SHORT_ENV, raising=False)

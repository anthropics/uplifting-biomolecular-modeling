"""Define a marker that skips tests unless opt_core is installed, not just on PYTHONPATH."""

import os
import subprocess
import sys

import pytest


def _has_durable_opt_core_install() -> bool:
    """Return whether opt_core can be imported without PYTHONPATH."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    try:
        r = subprocess.run([sys.executable, "-s", "-c", "import opt_core"], capture_output=True, env=env, timeout=30)
    except Exception:  # noqa: BLE001
        return False
    return r.returncode == 0


HAS_DURABLE_OPT_CORE = _has_durable_opt_core_install()
needs_durable_opt_core = pytest.mark.skipif(
    not HAS_DURABLE_OPT_CORE,
    reason=(
        "opt_core is reachable only via this process's own PYTHONPATH, not a durable site install; configs/*.env's "
        "own stack-key probe needs the real thing before any hook-gate code runs"
    ),
)

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(TREE, "opt"))


def run_routes_text(run_sh_src: str) -> str:
    """Return the part of run.sh that follows its install block."""
    return run_sh_src.split('if [ "$VERB" = install ]; then', 1)[1].split("\n  exit 0\nfi\n", 1)[1]


@pytest.fixture
def tree():
    return TREE


@pytest.fixture
def clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith(("PXD_", "PXDESIGN_", "MODEL_OPT", "CUBLAS_WORKSPACE_CONFIG")) and k != "MODEL_OPT_VERBOSE":
            monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("PXDESIGN_OPT_HOME", TREE)
    return TREE


@pytest.fixture
def fresh_stack(clean_env):
    from . import _stubs
    from pxdesign_opt import stack

    stack.reset_for_tests()
    _stubs.uninstall()
    yield stack
    stack.reset_for_tests()
    _stubs.uninstall()
    for k in list(os.environ):  # Remove variables set by activate().
        if k.startswith(("PXD_", "PXDESIGN_HOIST")):
            del os.environ[k]


os.environ["MODEL_OPT_VERBOSE"] = "1"  # Tests check the verbose status lines.

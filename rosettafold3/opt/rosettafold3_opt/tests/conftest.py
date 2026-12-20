import os
import sys

import pytest

from .. import changes as _changes
from .. import mem as _mem
from .. import stack as _stack
from .. import stock_fold as _stock_fold
from . import _stubs


@pytest.fixture(autouse=True)
def _clean_process(monkeypatch):
    """Reset kit state between tests."""
    _stack.STATE["report"] = None
    _changes.FAILED.clear()
    prefixes = _stock_fold.must_be_absent(_stack.pins())
    for k in list(os.environ):
        if k.startswith(tuple(prefixes)) or k in _mem.EXPORTS:
            monkeypatch.delenv(k, raising=False)
    for m in [m for m in sys.modules if m == "rf3" or m.startswith("rf3.")]:
        sys.modules.pop(m, None)
    for f in list(sys.meta_path):
        if type(f).__name__ == "_ImportWatch":
            sys.meta_path.remove(f)
    yield
    _stack.STATE["report"] = None
    for m in [m for m in sys.modules if m == "rf3" or m.startswith("rf3.")]:
        sys.modules.pop(m, None)


@pytest.fixture
def patched_tree(tmp_path, monkeypatch):
    root = _stubs.make_tree(str(tmp_path / "sp"), "patched")
    monkeypatch.syspath_prepend(root)
    _stubs.make_dist(root, route="vcs")
    import importlib

    importlib.invalidate_caches()
    monkeypatch.setattr(_stack, "gpu_info", lambda: dict(_stubs.FAKE_GPU))
    return root


os.environ["MODEL_OPT_VERBOSE"] = "1"  # Tests check the printed status lines.

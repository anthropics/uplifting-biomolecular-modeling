import os
import tempfile
import sys

import pytest

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
# Keep the weights checksum cache out of the real ~/.cache.
os.environ["XDG_CACHE_HOME"] = tempfile.mkdtemp(prefix="ef2inv-opt-test-xdg-")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith(("EF2_", "EF2INV_", "ESMFOLD2_")):
            monkeypatch.delenv(k, raising=False)
    monkeypatch.delenv("MODEL_OPT_LEVERS_OFF", raising=False)  # Tests that use this variable set it themselves.
    yield


def pytest_sessionfinish(session, exitstatus):
    from . import _paths as P

    for r, dirs, fns in os.walk(P.FWD):
        assert "__pycache__" not in dirs, f"bytecode written under the kit tree: {r}"

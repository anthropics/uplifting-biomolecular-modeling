"""Pytest settings that keep bytecode out of the vendored BindCraft sources."""

import os
import sys

import pytest

sys.dont_write_bytecode = True

# colabdesign/stock/src
VENDORED = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "stock", "src"
)


@pytest.fixture(scope="session", autouse=True)
def no_bytecode_under_the_vendored_tree():
    yield
    if os.path.isdir(VENDORED):
        found = [os.path.join(r, d) for r, ds, _ in os.walk(VENDORED) for d in ds if d == "__pycache__"]
        assert not found, f"bytecode written under the vendored tree: {found}"

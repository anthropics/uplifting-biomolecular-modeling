"""Set test environment variables, pointing MODEL_OPT at the esm_if1/ directory."""

import os

import pytest

TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # esm_if1/


@pytest.fixture(autouse=True)
def _tree_env(monkeypatch):
    monkeypatch.setenv("MODEL_OPT", TREE)
    monkeypatch.setenv("MODEL_OPT_VERBOSE", "1")
    monkeypatch.delenv("ESM_IF1_OPT", raising=False)
    yield

"""Point MODEL_OPT at the complexa/ directory and unset COMPLEXA_OPT."""

import os

import pytest

TREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # complexa/


@pytest.fixture(autouse=True)
def _tree_env(monkeypatch):
    monkeypatch.setenv("MODEL_OPT", TREE)
    monkeypatch.delenv("COMPLEXA_OPT", raising=False)
    yield

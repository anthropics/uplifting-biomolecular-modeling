# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
import pytest
from opt_core import lost

from .. import report


@pytest.fixture(autouse=True)
def no_earlier_warnings(monkeypatch):
    """Reset warning state, since duplicate warnings are suppressed."""
    monkeypatch.setattr(lost, "_WARNED", set())
    monkeypatch.setattr(lost, "_LINES", [])
    monkeypatch.setitem(report._TALLY, "lost", {})

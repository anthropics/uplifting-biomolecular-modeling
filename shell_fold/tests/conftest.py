# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@pytest.fixture(autouse=True)
def no_gpu_and_no_earlier_notes_or_faults(monkeypatch):
    monkeypatch.setattr("shell_fold.engines.DEVICE", "cpu")
    monkeypatch.setattr("shell_fold.notes.said", [])
    monkeypatch.setattr("shell_fold.faults.count", 0)

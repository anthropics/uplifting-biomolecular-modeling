"""Run the `opt_core.mem` CPU self-test, skipping if torch is missing."""

import pytest


def test_mem_selftest_passes_on_cpu():
    pytest.importorskip("torch")
    from opt_core.mem import _selftest

    assert _selftest.main() == 0

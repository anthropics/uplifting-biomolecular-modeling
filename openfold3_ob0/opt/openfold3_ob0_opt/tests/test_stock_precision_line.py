"""Tests that `effective_precision` reports each predict YAML's precision, or Lightning's default."""

import os

from openfold3_ob0_opt import modes, stock_pred

HOME = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def test_effective_precision_words():
    assert stock_pred.effective_precision(os.path.join(HOME, modes.SHIPPED_YAML)).startswith(
        "32-true (Lightning default"
    )
    assert stock_pred.effective_precision(os.path.join(HOME, modes.KERNELS_OFF_YAML)) == "32-true"
    assert stock_pred.effective_precision(os.path.join(HOME, modes.STOCK_YAML)) == "bf16-mixed"
    assert stock_pred.LIGHTNING_DEFAULT_PRECISION == "32-true"

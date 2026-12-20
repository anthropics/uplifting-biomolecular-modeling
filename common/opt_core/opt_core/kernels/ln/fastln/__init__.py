"""Triton LayerNorm over rows with two-pass statistics.

The kernel modules import torch and triton, so the dispatcher imports them only when selected.
"""

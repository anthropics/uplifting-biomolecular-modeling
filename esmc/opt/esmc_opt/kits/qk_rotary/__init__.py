"""Fused q/k LayerNorm and rotary embedding in a single Triton kernel."""

from .qk_rotary import ops  # noqa: F401

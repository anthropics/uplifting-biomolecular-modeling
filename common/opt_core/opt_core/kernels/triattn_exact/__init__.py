"""Triangle attention kernels with output bit-identical to cuEquivariance."""

from __future__ import annotations


class Refused(RuntimeError):
    """Raised when a call falls outside the proven library versions, GPUs, shapes and settings."""

    def __init__(self, reason: str, cell: dict | None = None):
        self.reason = reason
        self.cell = cell or {}
        super().__init__(f"triattn_exact refused: {reason} cell={self.cell}")

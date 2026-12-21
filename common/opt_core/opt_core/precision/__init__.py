"""Precision policies and deterministic primitives that kits use to define their modes.

Submodules are imported lazily on first access, so importing this package loads no framework.
"""

from __future__ import annotations

from .. import lazy_getattr

__all__ = ("PrecisionError", "FrameworkMissing", "require_torch")


class PrecisionError(RuntimeError):
    """Base class for errors raised when a precision precondition fails."""

    event = "precision_refused"

    def __init__(self, message: str = "", **fields):
        super().__init__(message)
        self.fields = dict(fields)

    def record(self) -> dict:
        out = {"event": self.event, "reason": str(self)}
        out.update(self.fields)
        return out


class FrameworkMissing(PrecisionError):
    event = "framework_missing"


def require_torch(torch=None):
    """Return the given torch module, else import torch or raise FrameworkMissing."""
    if torch is not None:
        return torch
    try:
        import torch as _torch  # noqa: PLC0415
    except ImportError as exc:
        raise FrameworkMissing("torch is not importable: %s" % (exc,), framework="torch")
    return _torch


__getattr__ = lazy_getattr(__name__)

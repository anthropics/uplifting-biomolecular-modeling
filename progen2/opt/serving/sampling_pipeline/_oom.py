"""Detect out-of-memory errors from torch, CUDA, host memory or XLA.

Uses only the standard library and never imports torch.
"""

from __future__ import annotations

import sys

__all__ = ["is_oom"]

_OOM_CLASS_NAMES = frozenset({"OutOfMemoryError"})


def _torch_oom_types() -> tuple:
    torch = sys.modules.get("torch")
    if torch is None:
        return ()
    found = []
    for cls in (
        getattr(torch, "OutOfMemoryError", None),
        getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
    ):
        if isinstance(cls, type) and cls not in found:
            found.append(cls)
    return tuple(found)


def _is_oom_one(exc) -> bool:
    if not isinstance(exc, BaseException):
        return False
    if isinstance(exc, MemoryError):
        return True
    torch_types = _torch_oom_types()
    if torch_types and isinstance(exc, torch_types):
        return True
    name = type(exc).__name__
    if name in _OOM_CLASS_NAMES:
        return True
    if name == "XlaRuntimeError" and "RESOURCE_EXHAUSTED" in str(exc):
        return True
    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
        return True
    return False


def is_oom(exc: BaseException) -> bool:
    """Return True if `exc`, its `__cause__` or its `__context__` is an out-of-memory error."""
    return (
        _is_oom_one(exc)
        or _is_oom_one(getattr(exc, "__cause__", None))
        or _is_oom_one(getattr(exc, "__context__", None))
    )

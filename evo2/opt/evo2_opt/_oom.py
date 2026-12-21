"""Detect out-of-memory errors from torch, JAX, TensorFlow or the host."""

import sys

__all__ = ["is_oom"]

_MESSAGES = ("cuda out of memory", "cuda error: out of memory")


def _is_oom_here(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    torch = sys.modules.get("torch")
    if torch is not None:
        kinds = tuple(
            k
            for k in (
                getattr(torch, "OutOfMemoryError", None),
                getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
            )
            if isinstance(k, type)
        )
        if kinds and isinstance(exc, kinds):
            return True
    names = [k.__name__ for k in type(exc).__mro__]
    # Match by name to avoid importing the frameworks.
    if "OutOfMemoryError" in names or "ResourceExhaustedError" in names:
        return True
    msg = str(exc)
    low = msg.lower()
    if any(m in low for m in _MESSAGES):
        return True
    if "XlaRuntimeError" in names and "RESOURCE_EXHAUSTED" in msg:
        return True
    return False


def is_oom(exc: BaseException) -> bool:
    if _is_oom_here(exc):
        return True
    for inner in (getattr(exc, "__cause__", None), getattr(exc, "__context__", None)):
        if inner is not None and _is_oom_here(inner):
            return True
    return False

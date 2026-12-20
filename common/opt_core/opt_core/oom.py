"""Detect out-of-memory errors from torch, JAX, TensorFlow or the host."""

import sys

__all__ = ["is_oom", "is_oom_text"]

_MESSAGES = ("cuda out of memory", "cuda error: out of memory")
# On MIG or without NVML, torch may raise this assert while reporting an OOM.
_MESSAGES += ("nvml_success == ",)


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
    # Matched by class name so torch and TensorFlow need not be imported.
    if "OutOfMemoryError" in names or "ResourceExhaustedError" in names:
        return True
    msg = str(exc)
    low = msg.lower()
    if any(m in low for m in _MESSAGES):
        return True
    # Newer JAX renamed XlaRuntimeError to JaxRuntimeError and kept the old name as an alias.
    if ("XlaRuntimeError" in names or "JaxRuntimeError" in names) and "RESOURCE_EXHAUSTED" in msg:
        return True
    return False


def is_oom(exc: BaseException) -> bool:
    if _is_oom_here(exc):
        return True
    for inner in (getattr(exc, "__cause__", None), getattr(exc, "__context__", None)):
        if inner is not None and _is_oom_here(inner):
            return True
    return False


_TEXT_NAMES = ("OutOfMemoryError", "ResourceExhaustedError", "RESOURCE_EXHAUSTED", "MemoryError")


def is_oom_text(text: str) -> bool:
    """Return True if the text reports an out-of-memory error."""
    s = str(text)
    if any(n in s for n in _TEXT_NAMES):
        return True
    low = s.lower()
    return any(m in low for m in _MESSAGES)

"""Detect out-of-memory errors so that fallback handlers can re-raise them.

Recognizes torch, TensorFlow, JAX and host OOMs without importing any framework.
"""

import sys

__all__ = ["is_oom"]

_CUDA_OOM_TEXT = ("CUDA out of memory", "CUDA error: out of memory")


def _text(e):
    try:
        return str(e)
    except Exception:  # noqa: BLE001
        return ""


def _framework_class(module_name, *attr_path):
    obj = sys.modules.get(module_name)
    for a in attr_path:
        if obj is None:
            return None
        obj = getattr(obj, a, None)
    return obj if isinstance(obj, type) else None


def _is_oom_one(e):
    if e is None or not isinstance(e, BaseException):
        return False
    if isinstance(e, MemoryError):
        return True
    t = type(e)
    mod = getattr(t, "__module__", "") or ""
    name = t.__name__
    for cls in (
        _framework_class("torch", "OutOfMemoryError"),
        _framework_class("torch", "cuda", "OutOfMemoryError"),
        _framework_class("tensorflow", "errors", "ResourceExhaustedError"),
    ):
        if cls is not None and isinstance(e, cls):
            return True
    if name == "OutOfMemoryError" and (mod == "torch" or mod.startswith("torch.")):
        return True
    if name == "ResourceExhaustedError" and (mod == "tensorflow" or mod.startswith("tensorflow.")):
        return True
    msg = _text(e)
    if isinstance(e, RuntimeError) and any(s in msg for s in _CUDA_OOM_TEXT):
        return True
    if name in ("XlaRuntimeError", "JaxRuntimeError") and "RESOURCE_EXHAUSTED" in msg:
        return True
    return False


def is_oom(e):
    """Return True if `e`, its cause or its context is an OOM."""
    return _is_oom_one(e) or _is_oom_one(getattr(e, "__cause__", None)) or _is_oom_one(getattr(e, "__context__", None))

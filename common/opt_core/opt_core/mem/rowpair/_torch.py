"""Lazy proxies for `torch` and `torch.distributed` that import on first attribute access."""

from __future__ import annotations

import importlib
import threading

__all__ = ["torch", "dist", "real_torch"]


class _LazyModule(object):
    __slots__ = ("_name", "_mod", "_lock")

    def __init__(self, name: str):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_mod", None)
        object.__setattr__(self, "_lock", threading.Lock())

    def _load(self):
        mod = object.__getattribute__(self, "_mod")
        if mod is None:
            with object.__getattribute__(self, "_lock"):
                mod = object.__getattribute__(self, "_mod")
                if mod is None:
                    name = object.__getattribute__(self, "_name")
                    try:
                        mod = importlib.import_module(name)
                    except Exception as exc:  # noqa: BLE001
                        from . import RowpairRefused

                        raise RowpairRefused(f"failed to import {name} ({type(exc).__name__}: {exc})") from None
                    object.__setattr__(self, "_mod", mod)
        return mod

    def __getattr__(self, attr):
        return getattr(self._load(), attr)

    def __repr__(self):
        return f"<lazy module {object.__getattribute__(self, '_name')}>"


torch = _LazyModule("torch")
dist = _LazyModule("torch.distributed")


def real_torch():
    """Import and return the real `torch` module."""
    return torch._load()

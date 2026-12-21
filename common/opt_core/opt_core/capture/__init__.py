"""CUDA graph capture, torch.compile and XLA compile-cache helpers."""

from __future__ import annotations

from .. import lazy_getattr

__getattr__ = lazy_getattr(__name__)

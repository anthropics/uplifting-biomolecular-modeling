"""Shared optimizations for sequence models.

Submodules load lazily on first attribute access.
"""

from __future__ import annotations

__all__ = []


from .. import lazy_getattr

__getattr__ = lazy_getattr(__name__)

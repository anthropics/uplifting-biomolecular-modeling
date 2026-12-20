"""Borzoi inference optimizations, enabled by `enable(mode)` or `BORZOI_OPT`.

The entry script `optimized_scripts/borzoi_sad.py` is the upstream script's bytes plus anchored insertions that
build the optimizations around upstream's own loop.
"""

from __future__ import annotations

__version__ = "0.1.0"
ENV = "BORZOI_OPT"  # Environment variable that selects the mode.

__all__ = ["ActivationError", "DEFAULT_MODE", "ENV", "MODES", "enable", "resolve", "status", "__version__"]
_FROM_MODES = ("ActivationError", "DEFAULT_MODE", "MODES", "enable", "resolve", "status")


def __getattr__(name):  # Import `modes` lazily, since a .pth hook imports this package at every interpreter start.
    if name in _FROM_MODES:
        from . import modes

        return getattr(modes, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_FROM_MODES))

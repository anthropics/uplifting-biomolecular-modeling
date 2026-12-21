"""Trunk optimizations for OF3-family models, imported lazily.

`configure()` rebinds module globals, so use one kit per process.
"""

from __future__ import annotations

_MODULES = ("templ_embed", "castcache", "apb_hoist", "trunk_graph")


def __getattr__(name):
    if name in _MODULES:
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

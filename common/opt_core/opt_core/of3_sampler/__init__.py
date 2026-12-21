"""Diffusion sampler and attention optimizations for OF3-family models.

Use one kit per process, since `configure()` rebinds module globals.
"""

from __future__ import annotations

_MODULES = ("atom_hoist", "dit_glue", "token_agg", "atom_window", "dit_rows", "apb_trunk", "post_release")


def __getattr__(name):
    if name in _MODULES:
        import importlib

        return importlib.import_module("." + name, __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

"""Pair-bias attention kernels.

Submodules load lazily on first attribute access. Keep top-level imports standard-library only, so
importing needs no torch or Triton.
"""

import importlib

_LAZY = ("fab_batched", "bias_layout")


def __getattr__(name):
    if name in _LAZY:
        return importlib.import_module(__name__ + "." + name)
    raise AttributeError("module %r has no attribute %r" % (__name__, name))


def __dir__():
    return sorted(list(globals()) + list(_LAZY))

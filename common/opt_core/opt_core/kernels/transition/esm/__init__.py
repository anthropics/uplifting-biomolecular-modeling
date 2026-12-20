"""Pair transition kernels for ESMFold2.

Importing ef2_pair_v2 or ef2_autograd_kernels requires the ESMFold2 fork of transformers.
"""

import importlib
import sys

# Keep ef2_t16_nvjit first because ef2_t16_transition imports it.
SIBLING_NAMES = ("ef2_t16_nvjit", "ef2_t16_transition")


def bind_names():
    """Register the ef2_t16 modules in sys.modules under their top-level names if absent.

    Call this before importing ef2_t16_transition, which imports ef2_t16_nvjit by top-level name.
    """
    bound = {}
    for name in SIBLING_NAMES:
        mod = sys.modules.get(name)
        if mod is None:
            mod = importlib.import_module(__name__ + "." + name)
            mod = sys.modules.setdefault(name, mod)
        bound[name] = getattr(mod, "__file__", None)
    return bound

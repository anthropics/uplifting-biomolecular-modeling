"""Inference optimizations for DeepMind's Enformer SavedModel, with one mode, `exact`.

    ENFORMER_DEEPMIND_OPT=exact python your_script.py
"""

from ._runtime import PREFIX, ActivationError, apply, check, disable, enable, status  # noqa: F401

__version__ = "0.1.0"
__all__ = ["enable", "disable", "apply", "check", "status", "ActivationError", "PREFIX", "__version__"]

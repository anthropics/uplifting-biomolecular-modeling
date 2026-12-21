"""Exact inference optimizations for Enformer (enformer-pytorch 0.8.12).

Start Python with `ENFORMER_OPT=exact`, or call `enformer_opt.enable()` before the first forward pass.
"""

from ._runtime import PREFIX, ActivationError, apply, check, disable, enable, status  # noqa: F401

__version__ = "1.0.0"
__all__ = ["enable", "disable", "apply", "check", "status", "ActivationError", "PREFIX", "__version__"]

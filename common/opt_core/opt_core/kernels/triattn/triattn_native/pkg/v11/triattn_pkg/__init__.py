"""Triangle-attention forward kernels for H100 and A100, with per-call kernel dispatch."""

from ._face import BEST_COMMIT, CUDA_SEATS, PINS, prebuilt_status, route, stack_tag, triangle_attention  # noqa: F401
from ._face import __getattr__  # noqa: F401  # Resolve `Unsupported` lazily to defer importing torch and Triton.

__version__ = "11"
__all__ = [
    "triangle_attention", "route", "Unsupported", "prebuilt_status", "stack_tag", "PINS", "BEST_COMMIT", "__version__",
]

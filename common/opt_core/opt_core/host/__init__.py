"""Host-side utilities for caching, prefetching, output transfer and fast model loading.

Torch and JAX are imported only when used.

For exact outputs, cache keys must cover every input, and each cached or prefetched computation must
use its own seed, not global RNG state.
"""

from __future__ import annotations

from .events import HostEvent, HostRefused

__all__ = ["HostEvent", "HostRefused", "memo", "workers", "outputs", "coldstart"]

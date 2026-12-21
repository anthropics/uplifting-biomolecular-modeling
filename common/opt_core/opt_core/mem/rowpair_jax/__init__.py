"""Shard the pair representation [N, N, C] by rows across local JAX devices.

Pair sub-layers run on each device's row block [N/P, N, C] inside `shard_map`. Import jax and haiku
inside functions, since kits may run without them installed.

The sharded model code in this package is pinned to the upstream version that it transcribes.
"""

from __future__ import annotations

LEVER = "rowpair"  # Default optimization name for error and log messages.
AXIS = "row"
SHARDING = "rowpair"

__all__ = ["LEVER", "AXIS", "SHARDING"]

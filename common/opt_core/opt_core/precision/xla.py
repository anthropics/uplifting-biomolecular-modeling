"""Build XLA deterministic-execution recipes for JAX models."""

from __future__ import annotations

import os
from typing import Mapping, Optional, Sequence

from .. import det as _det

__all__ = ["XLA_FLAGS", "xla_flags_value", "xla_recipe"]

XLA_FLAGS = "XLA_FLAGS"


def xla_flags_value(words: Sequence[str], current: Optional[str]) -> str:
    have = (current or "").split()
    new = [w for w in words if w not in have]
    return " ".join(new + have).strip()


def xla_recipe(
    lv: int,
    flags: Sequence[str] = ("--xla_gpu_autotune_level=0",),
    extra_env: Optional[Mapping[str, str]] = None,
    environ: Optional[Mapping[str, str]] = None,
    note: str = "XLA deterministic flags",
) -> _det.Recipe:
    """Return the XLA recipe for a determinism level."""
    if int(lv) == 0:
        return _det.PRODUCTION
    environ = os.environ if environ is None else environ
    env = {XLA_FLAGS: xla_flags_value(tuple(flags), environ.get(XLA_FLAGS))}
    if extra_env:
        env.update({str(k): str(v) for k, v in dict(extra_env).items()})
    return _det.Recipe(level=int(lv), env=env, note=note)

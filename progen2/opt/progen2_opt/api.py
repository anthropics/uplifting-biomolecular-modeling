"""Python API for sampling and scoring with a ProGen2 model kept loaded."""

from __future__ import annotations

from . import generate as _generate
from . import score as _score
from .generate import Sampled, sample  # noqa: F401
from .score import Scored, score  # noqa: F401
from .stack import one_at_a_time

__all__ = ["load", "sample", "score", "close", "Sampled", "Scored"]


@one_at_a_time
def load(
    model: str,
    *,
    route: str = "sample",
    fp16: bool = True,
    device: str = "cuda:0",
    rng_seed=None,
    rng_deterministic: bool = True,
    **kw,
):
    """Load a model for sampling or scoring and return its handle."""
    if route not in ("sample", "score"):
        raise ValueError(f"unknown route {route!r} (choose from sample, score)")
    import torch

    on_gpu = torch.device(device).type == "cuda" and torch.cuda.is_available()
    with torch.cuda.device(device if on_gpu else -1):  # Restores the caller's current GPU.
        return (_generate if route == "sample" else _score).load(
            model, fp16=fp16, device=device, rng_seed=rng_seed, rng_deterministic=rng_deterministic, **kw
        )


@one_at_a_time
def close(handle) -> dict:
    return handle.close()

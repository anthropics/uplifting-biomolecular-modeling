"""Determinism settings for ProteinMPNN, such as a non-zero --seed and --backbone_noise 0.0."""

from __future__ import annotations

from typing import List

from opt_core import det as core_det

ENV_RECIPE = core_det.PRODUCTION

RECIPE: List[str] = [
    "explicit non-zero --seed",
    "--backbone_noise 0.0",
    "the same parsed.jsonl, in the same order, and the same chains to design",
]


def recipe() -> List[str]:
    return list(RECIPE)


def describe() -> str:
    """Return a one-line description of `ENV_RECIPE`."""
    return core_det.describe(ENV_RECIPE)

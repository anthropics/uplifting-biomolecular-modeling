"""Deterministic seeding for `--det`, applied the same in every mode including `off`.

`--det 1` seeds as in protenix/utils/seed.py:22-34, and `--det 0` as in runner/inference.py:236.

`apply_env` and `seed` avoid importing opt_core, since they also run in the upstream-only `off` mode.
"""

import os
from typing import Dict, Optional

RECIPE_ENV: Dict[str, str] = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}  # Must be set before the first cuBLAS call.
LEVELS = (0, 1)
NOTE = "deterministic settings for all modes: CUBLAS_WORKSPACE_CONFIG and seed_everything(seed, deterministic=True)"


def recipe(det: int):
    from opt_core.det import PRODUCTION, Recipe

    if not det:
        return PRODUCTION
    return Recipe(level=1, env=dict(RECIPE_ENV), note=NOTE)


def stock_exception(det: int) -> Optional[dict]:
    from opt_core.det import stock_exception as _stock_exception

    return _stock_exception(recipe(det))


def apply_env(det: int, environ=None) -> Dict[str, str]:
    environ = os.environ if environ is None else environ
    if not det:
        return {}
    for k, v in RECIPE_ENV.items():
        environ[k] = v
    return dict(RECIPE_ENV)


def seed(seed_value: int, det: int) -> dict:
    from protenix.utils.seed import seed_everything

    seed_everything(seed=int(seed_value), deterministic=bool(det))
    import torch

    return {
        "seed": int(seed_value),
        "deterministic": bool(det),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }

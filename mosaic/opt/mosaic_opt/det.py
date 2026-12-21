"""Environment settings and precision checks for design runs.

`--det 1` only turns off output buffering.
"""

import os
from typing import Dict, Optional, Tuple

from opt_core.det import Recipe, describe as _describe

LEVELS: Tuple[int, ...] = (0, 1)
DEFAULT_LEVEL = 0  # Off unless `--det 1` is passed.
# Don't add XLA_PYTHON_CLIENT_PREALLOCATE=false here, since it fragments GPU memory and can cause OOM errors.
ENV: Dict[str, str] = {"PYTHONUNBUFFERED": "1"}
# Must stay unset, since they change numerical precision.
MUST_BE_UNSET: Tuple[str, ...] = ("JAX_ENABLE_X64", "JAX_DEFAULT_MATMUL_PRECISION")
RECIPES: Dict[int, Recipe] = {
    0: Recipe(0, note="default output buffering"),
    1: Recipe(1, env=ENV, note="unbuffered log output"),
}


def describe(lv: int) -> str:
    return _describe(RECIPES[level(lv)])


def level(value) -> int:
    try:
        lv = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"--det expects one of {LEVELS}, got {value!r}")
    if lv not in LEVELS:
        raise ValueError(f"--det expects one of {LEVELS}, got {value!r}")
    return lv


def apply_env(env: dict, lv: int) -> dict:
    """Return a copy of `env` with the level's variables added where unset."""
    out = dict(env)
    for k, v in RECIPES[level(lv)].env.items():
        out.setdefault(k, v)
    return out


def precision_refusal(env: Optional[dict] = None) -> Optional[str]:
    env = os.environ if env is None else env
    bad = [k for k in MUST_BE_UNSET if env.get(k)]
    if bad:
        return f"{' / '.join(bad)} must be unset. Run `unset {' '.join(bad)}` and try again."
    return None

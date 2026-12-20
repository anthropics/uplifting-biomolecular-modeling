"""Deterministic settings for the `--det` flag.

Level 1 enables deterministic algorithms and sets the cuBLAS workspace. Level 0 changes nothing.
"""

import os
from typing import Dict, Optional

LEVELS = (0, 1)
LEVEL_WHAT = {
    0: "off",
    1: (
        "deterministic algorithms, cuBLAS workspace :4096:8 and OF3_DETERMINISTIC=1 (plus OF3_GRAPHS_STRICT=1 in "
        "modes that use CUDA graphs)"
    ),
}
# Environment variable read by the `det_site` startup hook and other code.
SWITCH: Dict[str, str] = {"OF3_DETERMINISTIC": "1"}
CUBLAS: Dict[str, str] = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
ENV: Dict[str, str] = {**SWITCH, **CUBLAS}  # Environment variables for level 1. Must match `recipe(1).env`.
GRAPHED_EXTRA: Dict[str, str] = {"OF3_GRAPHS_STRICT": "1"}
# Directory whose sitecustomize.py enables deterministic settings at interpreter startup.
DET_SITE = os.path.join("opt", "openfold3_ob0_opt", "det_site")


def level(value) -> int:
    lv = int(value or 0)
    if lv not in LEVELS:
        raise ValueError(f"--det must be one of {LEVELS}, got {value!r} (0 = off, 1 = {LEVEL_WHAT[1]})")
    return lv


def det_site(home: str) -> str:
    return os.path.join(home, DET_SITE)


def recipe(lv: int, home: Optional[str] = None):
    from opt_core.precision import recipe as _recipe

    return _recipe.torch_recipe(
        level(lv), switches=SWITCH, det_site=det_site(home) if (home and level(lv) >= 1) else None, note=LEVEL_WHAT[1]
    )


def stock_exception(lv: int, home: str) -> Optional[dict]:
    from opt_core.det import stock_exception as _stock_exception

    return _stock_exception(recipe(lv, home))


def apply_env(lv: int, graphed: bool = False, environ: Optional[dict] = None) -> dict:
    """Set missing deterministic environment variables and return those added."""
    environ = os.environ if environ is None else environ
    added = {}
    if level(lv) < 1:
        return added
    items = dict(ENV)
    if graphed:
        items.update(GRAPHED_EXTRA)
    for k, v in items.items():
        if environ.get(k) is None:
            environ[k] = v
            added[k] = v
    return added


def apply_inprocess(lv: int, graphed: bool = False, environ: Optional[dict] = None) -> dict:
    """Apply the settings in this process before CUDA is initialized."""
    lv = level(lv)
    if lv < 1:
        return {"det": 0}
    added = apply_env(lv, graphed=graphed, environ=environ)
    from opt_core.precision import recipe as _recipe

    rec = _recipe.apply_torch(recipe(lv), environ=os.environ if environ is None else environ)
    rec["env_added"] = added
    return rec

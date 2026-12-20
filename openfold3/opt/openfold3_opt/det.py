"""Deterministic settings for `--det 0|1`, applied identically in every mode.

Level 1 sets OF3_DETERMINISTIC=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8 before torch is imported.
Graphed code paths also set OF3_GRAPHS_STRICT=1.

Level 1 is the fast-inference kit's reference configuration.
"""

import os
from typing import Dict, Optional

from . import modes

LEVELS = (0, 1)
LEVEL_WHAT = {
    0: "off",
    1: (
        "deterministic settings: OF3_DETERMINISTIC=1 and CUBLAS_WORKSPACE_CONFIG=:4096:8 (plus OF3_GRAPHS_STRICT=1 "
        "in modes that use CUDA graphs)"
    ),
}
KIT_SWITCH: Dict[str, str] = {"OF3_DETERMINISTIC": "1"}
ENV: Dict[str, str] = {"OF3_DETERMINISTIC": "1", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}  # Must match `recipe(1).env`.
GRAPHED_EXTRA: Dict[str, str] = {"OF3_GRAPHS_STRICT": "1"}
KIT_HOOK_RELPATH = os.path.join(modes.HOOK_DIR["fast_inference"], modes.HOOK_FILE)


def level(value) -> int:
    lv = int(value or 0)
    if lv not in LEVELS:
        raise ValueError(f"--det must be one of {LEVELS}, got {value!r} (0 = off, 1 = deterministic settings)")
    return lv


def recipe(lv: int):
    """Return the settings for a `--det` level as an opt_core recipe.

    The import is lazy because `off` mode must not load extra opt_core modules.
    """
    from opt_core.precision import recipe as _recipe

    return _recipe.torch_recipe(level(lv), switches=KIT_SWITCH, note=LEVEL_WHAT[1])


def describe(lv: int) -> str:
    from opt_core.det import describe as _describe

    return _describe(recipe(lv))


def apply_env(lv: int, graphed: bool = False, environ: Optional[dict] = None) -> dict:
    """Set any unset environment variables for the level and return the ones added."""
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


def carrier(home: str) -> str:
    return os.path.join(home, modes.KITS["fast_inference"], KIT_HOOK_RELPATH)


def stock_arm_carrier(home: str) -> dict:
    import runpy
    import sys

    d = os.path.dirname(carrier(home))
    if d not in sys.path:
        sys.path.insert(0, d)
    runpy.run_path(carrier(home), run_name="openfold3_opt_det_carrier")
    finders = [type(f).__name__ for f in sys.meta_path if type(f).__name__ == "_LeverFinder"]
    return {"carrier": carrier(home), "lever_finder_installed": bool(finders)}

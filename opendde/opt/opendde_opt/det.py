"""Deterministic-execution settings that `--det 1` applies in every mode, including `off`."""

from __future__ import annotations

from opt_core import det as _core_det
from opt_core.precision import recipe as _recipe

LEVELS = (0, 1)
CUBLAS = _recipe.CUBLAS_WORKSPACE
NOTE = "OpenDDE --deterministic true (deterministic torch algorithms and cuDNN) and cuBLAS workspace setting"


def check_level(level) -> int:
    lv = int(level or 0)
    if lv not in LEVELS:
        raise ValueError(f"invalid --det value {level!r}, expected one of {LEVELS}")
    return lv


def cli_args(level: int) -> list[str]:
    return ["--deterministic", "true"] if check_level(level) else []


def recipe(level: int) -> _core_det.Recipe:
    lv = check_level(level)
    return _recipe.torch_recipe(lv, switches={}, note=NOTE)


def env(level: int) -> dict:
    return dict(recipe(level).env)


def describe(level: int) -> dict:
    lv = check_level(level)
    r = recipe(lv)
    return {
        "level": lv,
        "cli_args": cli_args(lv),
        "env": dict(r.env),
        "recipe": _core_det.describe(r),
        "note": (
            "deterministic settings of the original code, applied in every mode" if lv else "no deterministic recipe"
        ),
    }

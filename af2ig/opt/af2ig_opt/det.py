"""Disable XLA autotuning for `--det`, in every mode, so processes pick the same kernels."""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional

from opt_core import det as _core_det
from opt_core.precision import xla as _core_xla

ENV_XLA = _core_xla.XLA_FLAGS
FLAG = "--xla_gpu_autotune_level=0"
LEVELS = {1: "XLA_FLAGS=--xla_gpu_autotune_level=0 on every process"}
PREFIX = "[det]"


def recipe(level: int, environ: Optional[dict] = None) -> "_core_det.Recipe":
    """Return the `--det` recipe, which prepends `FLAG` to the caller's XLA_FLAGS."""
    environ = os.environ if environ is None else environ
    if int(level) not in LEVELS:
        raise ValueError(f"--det takes {sorted(LEVELS)} (got {level!r})")
    return _core_xla.xla_recipe(int(level), flags=(FLAG,), environ=environ, note=LEVELS[int(level)])


def env(level: int, environ: Optional[dict] = None) -> Dict[str, str]:
    return dict(recipe(level, environ).env)


def describe(level: Optional[int], environ: Optional[dict] = None) -> dict:
    environ = os.environ if environ is None else environ
    if level is None:
        return {"on": False, "level": None, "env": {}, "flag_present": FLAG in (environ.get(ENV_XLA) or "")}
    return {
        "on": True,
        "level": int(level),
        "what": LEVELS[int(level)],
        "env": {ENV_XLA: environ.get(ENV_XLA)},
        "flag_present": FLAG in (environ.get(ENV_XLA) or ""),
    }


def line(level: int, environ: dict) -> str:
    return f"{PREFIX} applied level={int(level)} {ENV_XLA}={environ.get(ENV_XLA)!r}"


def print_line(level: int, environ: dict, stream=None) -> str:
    s = line(level, environ)
    print(s, file=stream or sys.stderr, flush=True)
    return s

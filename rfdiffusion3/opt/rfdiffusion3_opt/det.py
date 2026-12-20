"""Deterministic settings for RFdiffusion3 (`--det 1`), for repeatable runs at a fixed seed.

The settings also replace `scatter_mean`, which uses atomics, with a fixed-order reduction.
"""

from __future__ import annotations

import os
import sys
from typing import Dict

LEVELS = (0, 1)
DEFAULT_LEVEL = 0
ENV_LEVEL = "RFDIFFUSION3_OPT_DET"
CUBLAS_ENV = ("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
SCATTER_ENV = ("FOUNDRY_DET_SCATTER", "1")
RECIPE_ENV = (CUBLAS_ENV[0], SCATTER_ENV[0])
SCATTER_TARGET = ("foundry.utils.torch", "scatter_mean")
_MARK = "__rfdiffusion3_opt_det__"


def level(lv) -> int:
    lv = int(lv)
    if lv not in LEVELS:
        raise ValueError(f"--det must be 0 or 1, not {lv}")
    return lv


def level_from_env(environ=None) -> int:
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV_LEVEL) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"{ENV_LEVEL} must be 0 or 1, not {v!r}")
    return int(v)


def env_before_torch(lv: int) -> Dict[str, str]:
    """Return the variables to export before torch is imported."""
    return {CUBLAS_ENV[0]: CUBLAS_ENV[1], SCATTER_ENV[0]: SCATTER_ENV[1]} if level(lv) else {}


def install_scatter() -> dict:
    """Replace `scatter_mean` with a fixed-order version, also in modules that imported it."""
    import importlib
    from . import det_scatter

    mod = importlib.import_module(SCATTER_TARGET[0])
    orig = getattr(mod, SCATTER_TARGET[1])
    if getattr(orig, _MARK, False):
        return {"target": ".".join(SCATTER_TARGET), "installed": "already", "rebound": []}

    def scatter_mean(zeros, dim, index, source):
        if zeros.device.type == "mps":  # Keep upstream's own MPS path.
            return orig(zeros, dim, index, source)
        return det_scatter.foundry_scatter_mean(zeros, dim, index, source)

    setattr(scatter_mean, _MARK, True)
    scatter_mean.__wrapped__ = orig
    setattr(mod, SCATTER_TARGET[1], scatter_mean)
    rebound = []
    for name, m in list(sys.modules.items()):
        if m is None or m is mod:
            continue
        try:
            if getattr(m, SCATTER_TARGET[1], None) is orig:
                setattr(m, SCATTER_TARGET[1], scatter_mean)
                rebound.append(name)
        except Exception:
            continue
    return {"target": ".".join(SCATTER_TARGET), "installed": "yes", "rebound": sorted(rebound)}


def apply(lv: int, environ=None) -> dict:
    """Apply the deterministic settings to this process.

    Call before `rfd3` is imported.
    """
    lv = level(lv)
    if not lv:
        return {"level": 0}
    environ = os.environ if environ is None else environ
    torch_was_imported = "torch" in sys.modules
    for k, v in env_before_torch(lv).items():
        environ[k] = v
    import torch

    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    scatter = install_scatter()
    return {
        "level": 1,
        CUBLAS_ENV[0]: environ.get(CUBLAS_ENV[0]),
        SCATTER_ENV[0]: environ.get(SCATTER_ENV[0]),
        "deterministic_algorithms": True,
        "warn_only": True,
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "torch_imported_before": torch_was_imported,
        "scatter": scatter,
    }


def word(lv: int) -> str:
    """Return the setting string for a level, such as `det=1`."""
    return f"det={level(lv)}"

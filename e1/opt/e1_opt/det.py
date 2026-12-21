"""Apply the deterministic-run settings from `pins.DET_RECIPE` when `--det 1` is given, in every mode."""

from __future__ import annotations

import os
import random
import sys
from typing import Optional

LEVELS = (0, 1)


def check_level(det) -> int:
    try:
        lv = int(det)
    except (TypeError, ValueError):
        raise ValueError(f"--det must be one of {LEVELS}, got {det!r}")
    if lv not in LEVELS:
        raise ValueError(f"--det must be one of {LEVELS}, got {det!r}")
    return lv


def recipe(pins) -> dict:
    r = pins.DET_RECIPE
    return {
        "seed": r.get("seed"),
        "deterministic_algorithms": r.get("deterministic_algorithms"),
        "tf32": r.get("tf32"),
        "cudnn_benchmark": r.get("cudnn_benchmark"),
        "env": dict(r.get("env") or {}),
        "framework": r.get("framework"),
        "triton_autotune_pin": "pins.apply_autotune_pin(size)",
    }


def env_for(pins, level: int) -> dict:
    if level == 0:
        return {}
    return {k: str(v) for k, v in (pins.DET_RECIPE.get("env") or {}).items()}


def env_missing(pins, level: int, environ=None) -> list:
    """Return (key, current, expected) for each recipe variable not set to its expected value."""
    environ = os.environ if environ is None else environ
    return [(k, environ.get(k), v) for k, v in env_for(pins, level).items() if environ.get(k) != v]


def apply_env(pins, level: int, environ=None) -> dict:
    """Set the environment variables for deterministic runs.

    Call before importing NumPy or torch.
    """
    environ = os.environ if environ is None else environ
    out = env_for(pins, level)
    for k, v in out.items():
        environ[k] = v
    return out


def warm_cpu_cosine() -> None:
    """Run a CPU cosine before the model is built.

    The rotary tables are the same in every run only if the process's first cosine ran on one thread.
    """
    import torch

    torch.ones(8, dtype=torch.float, device="cpu").cos()


def apply_torch(pins, level: int = 1) -> dict:
    """Apply the recipe's seeds and torch settings, and return what was applied."""
    applied = {"level": level, "applied": {}}
    if level == 0:
        return applied
    warm_cpu_cosine()
    r = pins.DET_RECIPE
    seed = int(r["seed"])
    random.seed(seed)
    applied["applied"]["random.seed"] = seed
    try:
        import numpy as np

        np.random.seed(seed)
        applied["applied"]["numpy.random.seed"] = seed
    except ImportError:
        pass
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if r["deterministic_algorithms"]:
        torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = bool(r["tf32"])
    torch.backends.cudnn.allow_tf32 = bool(r["tf32"])
    torch.backends.cudnn.benchmark = bool(r["cudnn_benchmark"])
    applied["applied"].update(
        {
            "torch.manual_seed": seed,
            "torch.use_deterministic_algorithms": bool(r["deterministic_algorithms"]),
            "torch.tf32": bool(r["tf32"]),
            "torch.cudnn.benchmark": bool(r["cudnn_benchmark"]),
        }
    )
    return applied


def describe(pins, level: int) -> dict:
    if level == 0:
        return {"level": 0, "what": "E1's default settings"}
    return {
        "level": 1,
        "what": "fixed seeds, environment variables and RMSNorm setting, with PyTorch's deterministic algorithms",
        "recipe": recipe(pins),
    }


def torch_state() -> Optional[dict]:
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        return {
            "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
            "matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
            "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
            "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        }
    except Exception:  # noqa: BLE001
        return None

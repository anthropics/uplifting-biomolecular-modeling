"""Deterministic settings for the `--det` levels 0, 1 and 2.

Level 2 sets LM dropout to zero in the model config, because passing `lm_dropout=0` to `fold()`
leaves the checkpoint's per-loop LM dropout active.
"""

import os
import re
import sys
from typing import Dict, Optional

LEVELS = (0, 1, 2)
LEVEL_WHAT = {
    0: "off",
    1: "deterministic settings (fixed cuBLAS workspace, deterministic algorithms, no MSA column masking, fixed seed)",
    2: "level 1 plus lm_encoder.lm_dropout=0, set in the model config before the weights are loaded",
}
ENV: Dict[str, str] = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
FOLD_OVERRIDES: Dict[str, float] = {"lm_dropout": 0.0, "msa_column_mask_rate": 0.0}
TORCH_DETERMINISTIC = {"mode": True, "warn_only": True}
MODEL_CONFIG_OVERRIDES: Dict[str, float] = {"lm_encoder.lm_dropout": 0.0}


def recipe(lv: int = 1):
    from opt_core.precision.recipe import torch_recipe

    return torch_recipe(level(lv), note=LEVEL_WHAT[min(level(lv), 1)] if level(lv) else "off")


def level(value) -> int:
    lv = int(value or 0)
    if lv not in LEVELS:
        raise ValueError(
            f"--det must be one of {LEVELS}, got {value!r} (0 = off, 1 = deterministic settings, 2 = level 1 plus "
            "lm_encoder.lm_dropout=0)"
        )
    return lv


def apply_config(config, lv: int) -> dict:
    """Apply the level 2 config overrides and return what was set.

    Call before `from_pretrained`.
    """
    applied = {}
    if level(lv) < 2:
        return applied
    for dotted, value in MODEL_CONFIG_OVERRIDES.items():
        obj, parts = config, dotted.split(".")
        for part in parts[:-1]:
            obj = getattr(obj, part)
        setattr(obj, parts[-1], value)
        applied[dotted] = value
    return applied


def apply_env(environ: Optional[dict] = None) -> dict:
    """Set the variables in `ENV` that are unset, and return those added.

    Call this before torch is imported.
    """
    environ = os.environ if environ is None else environ
    added = {}
    for k, v in ENV.items():
        if k not in environ:
            environ[k] = v
            added[k] = v
    return added


def apply_torch() -> dict:
    import torch

    torch.use_deterministic_algorithms(TORCH_DETERMINISTIC["mode"], warn_only=TORCH_DETERMINISTIC["warn_only"])
    out = {"use_deterministic_algorithms": dict(TORCH_DETERMINISTIC)}
    return out


def settle_arctan() -> None:
    """Warm up CPU arctan, as concurrent first calls can be imprecise.

    Call this even with `--det 0`.
    """
    if hasattr(torch := sys.modules.get("torch"), "arctan"):
        torch.ones(1, dtype=torch.float32, device="cpu").arctan()


def fold_overrides(lv: int = 1) -> Dict[str, float]:
    return dict(FOLD_OVERRIDES) if level(lv) else {}

"""Deterministic mode settings (`--det 0|1`)."""

from __future__ import annotations

import os
from typing import Dict

LEVELS = (0, 1)
DEFAULT_LEVEL = 0
ENV_KIT = "CHAI_DETERMINISTIC"
ENV_JIT = "CHAI_JIT_PROFILING_OFF"
CUBLAS_ENV = ("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def level(lv) -> int:
    lv = int(lv)
    if lv not in LEVELS:
        raise ValueError(f"invalid --det value {lv}, expected one of {LEVELS}")
    return lv


def level_from_env(environ=None) -> int:
    """Return the level set by `CHAI_DETERMINISTIC`, which must be 0 or 1."""
    environ = os.environ if environ is None else environ
    v = (environ.get(ENV_KIT) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"invalid {ENV_KIT}={v!r}, expected 0 or 1 ('warn' is not supported)")
    return int(v)


def env_before_torch(lv: int) -> Dict[str, str]:
    return {CUBLAS_ENV[0]: CUBLAS_ENV[1]} if level(lv) else {}


def env_for_driver(lv: int) -> Dict[str, str]:
    return {ENV_KIT: "1"} if level(lv) else {}


def apply(lv: int, torch=None, environ=None) -> dict:
    """Apply deterministic settings and return them.

    Call before any CUDA work.
    """
    lv = level(lv)
    environ = os.environ if environ is None else environ
    if not lv:
        return {"level": 0}
    if torch is None:
        import torch  # noqa: F811
    profiling_off = environ.get(ENV_JIT, "1") != "0"
    if profiling_off:
        # Disable JIT profiling so the traced ESM2 module runs the same graph on every call.
        torch._C._jit_set_profiling_mode(False)
    environ.setdefault(*CUBLAS_ENV)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=False)
    return {
        "level": 1,
        "jit_profiling_mode_off": profiling_off,
        CUBLAS_ENV[0]: environ.get(CUBLAS_ENV[0]),
        "cudnn_deterministic": True,
        "cudnn_benchmark": False,
        "deterministic_algorithms": True,
        "warn_only": False,
    }

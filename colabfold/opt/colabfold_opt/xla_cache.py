"""Enable JAX's compilation cache, keyed by library versions, GPU and determinism settings.

XLA reuses cached autotune results regardless of XLA_FLAGS. Deterministic runs therefore use a
separate directory without autotune caching, unless JAX_COMPILATION_CACHE_DIR is already set.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional

from opt_core.oom import is_oom

from . import modes as _modes

NAME = "XLA_CACHE"
ROOT_ENV = _modes.ENV + "_JIT_ROOT"
PRESET_ENV = "JAX_COMPILATION_CACHE_DIR"
SUBDIR = "jax"
XLA_FLAGS_ENV = "XLA_FLAGS"
RECIPES = ("default", "det")
DET_OPS_FLAG, DET_AUTOTUNE_FLAG = "--xla_gpu_deterministic_ops", "--xla_gpu_autotune_level"
XLA_CACHES_ENV, XLA_CACHES_OPTION = "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES", "jax_persistent_cache_enable_xla_caches"
XLA_CACHES_FENCE, XLA_CACHES_DEFAULT = "none", "jax_default"
ROOT_KEPT = "caller"

_STATE: Dict[str, object] = {
    "enabled": False,
    "state": "off",
    "reason": None,
    "detail": None,
    "source": None,
    "dir": None,
    "root": None,
    "recipe": None,
    "xla_caches": None,
}


def recipe(xla_flags: Optional[str]) -> str:
    """Return `det` if XLA_FLAGS request deterministic numerics, else `default`."""
    for word in (xla_flags or "").split():
        name, eq, value = word.partition("=")
        value = value.strip().lower()
        if name == DET_OPS_FLAG and (not eq or value in ("true", "1")):
            return "det"
        if name == DET_AUTOTUNE_FLAG and eq and value == "0":
            return "det"
    return "default"


def _fence(rec: str) -> Dict[str, str]:
    return {XLA_CACHES_ENV: XLA_CACHES_FENCE} if rec == "det" else {}


def _fence_in_process(rec: str) -> None:
    if rec != "det" or "jax" not in sys.modules:
        return
    import jax  # noqa: PLC0415

    try:
        jax.config.update(XLA_CACHES_OPTION, XLA_CACHES_FENCE)
    except AttributeError:  # JAX versions without this option store no XLA caches in the persistent cache.
        _STATE["xla_caches"] = "uncoupled"


def apply(stack_key: str, environ=None) -> dict:
    """Set up the cache for this process and its children."""
    env = os.environ if environ is None else environ
    preset, root = env.get(PRESET_ENV), env.get(ROOT_ENV)
    rec = recipe(env.get(XLA_FLAGS_ENV))
    _STATE.update(
        recipe=rec, xla_caches=env.get(XLA_CACHES_ENV) or XLA_CACHES_DEFAULT, root=None, dir=None, source=None
    )
    # Use a preset JAX_COMPILATION_CACHE_DIR unchanged.
    # Do not disable autotune caching here, or outputs could differ from upstream runs using
    # this directory.
    if preset:
        _STATE.update(enabled=True, state="on", reason=None, source="kept", dir=preset, root=ROOT_KEPT)
        return dict(_STATE)
    if not root:
        _STATE.update(enabled=False, state="skipped", reason="no_cache_root")
        return dict(_STATE)
    try:
        from opt_core.capture import xla_cache as _core_xla_cache
    except ImportError:
        _STATE.update(enabled=False, state="skipped", reason="opt_core.capture_unavailable")
        return dict(_STATE)
    cache_env = _core_xla_cache.persistent_cache_env(root, stack_key, os.path.join(rec, SUBDIR))
    directory = cache_env[PRESET_ENV]
    cache_env.update(_fence(rec))
    if "jax" in sys.modules:  # JAX already read its environment at import, so configure it directly.
        try:
            _core_xla_cache.enable_persistent_cache(directory)
        except Exception as e:  # noqa: BLE001
            if is_oom(e):
                raise
            _STATE.update(enabled=False, state="skipped", reason="jax_config_refused", detail=str(e))
            return dict(_STATE)
    else:
        os.makedirs(directory, exist_ok=True)
    if rec == "det":
        _STATE["xla_caches"] = XLA_CACHES_FENCE
        _fence_in_process(rec)
    env.update(cache_env)
    _STATE.update(enabled=True, state="on", reason=None, source="keyed", dir=directory, root=root)
    return dict(_STATE)


def entries() -> Optional[int]:
    d = _STATE.get("dir")
    if not d or not os.path.isdir(str(d)):
        return None
    return sum(len(files) for _, _, files in os.walk(str(d)))


def exit_evidence() -> dict:
    return {
        "source": _STATE["source"],
        "recipe": _STATE["recipe"],
        "root": _STATE["root"],
        "dir": _STATE["dir"],
        "xla_caches": _STATE["xla_caches"],
        "entries": entries(),
    }


def reset_for_tests() -> None:
    _STATE.update(
        enabled=False,
        state="off",
        reason=None,
        detail=None,
        source=None,
        dir=None,
        root=None,
        recipe=None,
        xla_caches=None,
    )

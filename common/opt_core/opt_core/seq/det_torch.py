"""Set environment variables, seeds and PyTorch flags for deterministic runs.

:func:`apply` raises DetRecipeError if a required PYTHONPATH entry is missing, or if an environment
variable needs to change after CUDA is initialized.
"""

from __future__ import annotations

import os
import random
import sys
from typing import Mapping, MutableMapping, Optional, Sequence

from ..det import Recipe, apply_env
from ..precision import recipe as _recipe
from ..precision.recipe import RecipeOrderError as DetRecipeError
from . import numerics as _numerics

_ROOT_APPLY = getattr(_recipe, "apply_switches", None)
SEED_SCOPES = getattr(_recipe, "SEED_SCOPES", ("random", "numpy", "torch"))
SKIPPED_NUMPY = getattr(_recipe, "SKIPPED_NUMPY", "skipped:numpy-unavailable")
SKIPPED_CUDA = getattr(_recipe, "SKIPPED_CUDA", "skipped:cuda-unavailable")
RECORD_KEYS = ("applied", "env", "env_late", "torch_imported_before", "readback", "applier")


def env_missing(
    recipe: Recipe,
    environ: Optional[Mapping[str, str]] = None,
    env_accept: Optional[Mapping[str, Sequence[str]]] = None,
) -> dict:
    """Return {name: (current, wanted)} for recipe environment variables with the wrong value.

    `wanted` is None for a variable that should be unset.
    """
    if hasattr(_recipe, "env_missing"):
        return _recipe.env_missing(recipe, environ, env_accept)
    environ = os.environ if environ is None else environ
    accept = env_accept or {}
    out = {}
    for name, want in recipe.env.items():
        have = environ.get(name)
        if have == want or (have is not None and have in tuple(accept.get(name, ()))):
            continue
        out[name] = (have, want)
    for name in recipe.unset:
        if name in environ:
            out[name] = (environ.get(name), None)
    return out


def pythonpath_missing(recipe: Recipe, environ: Optional[Mapping[str, str]] = None) -> list:
    """Return the `recipe.pythonpath` entries that are missing from PYTHONPATH."""
    if hasattr(_recipe, "pythonpath_missing"):
        return _recipe.pythonpath_missing(recipe, environ)
    environ = os.environ if environ is None else environ
    have = [e for e in (environ.get("PYTHONPATH") or "").split(os.pathsep) if e]
    return [e for e in recipe.pythonpath if e not in have]


def apply(
    recipe: Optional[Recipe] = None,
    *,
    seed: Optional[int] = None,
    seed_scope: Sequence[str] = SEED_SCOPES,
    deterministic_algorithms: Optional[bool] = None,
    warn_only: bool = False,
    cudnn_deterministic: Optional[bool] = None,
    cudnn_benchmark: Optional[bool] = None,
    tf32: Optional[bool] = None,
    env_accept: Optional[Mapping[str, Sequence[str]]] = None,
    environ: Optional[MutableMapping[str, str]] = None,
    torch=None,
) -> dict:
    """Apply the given recipe, seed and torch settings, and return a summary dict."""
    environ = os.environ if environ is None else environ
    imported_before = "torch" in sys.modules
    if _ROOT_APPLY is not None:
        full = _ROOT_APPLY(
            recipe,
            torch=torch,
            seed=seed,
            seed_scope=tuple(seed_scope),
            deterministic_algorithms=deterministic_algorithms,
            warn_only=warn_only,
            cudnn_deterministic=cudnn_deterministic,
            cudnn_benchmark=cudnn_benchmark,
            tf32=tf32,
            env_accept=env_accept,
            export_env=True,
            check_order=True,
            environ=environ,
        )
        rec = {
            "applied": dict(full["applied"]),
            "env": dict(full["env"]),
            "env_late": list(full["env_late"]),
            "torch_imported_before": imported_before,
            "applier": "opt_core.precision.recipe",
        }
    else:
        rec = _apply_here(
            recipe,
            torch=torch,
            seed=seed,
            seed_scope=tuple(seed_scope),
            deterministic_algorithms=deterministic_algorithms,
            warn_only=warn_only,
            cudnn_deterministic=cudnn_deterministic,
            cudnn_benchmark=cudnn_benchmark,
            tf32=tf32,
            env_accept=env_accept,
            environ=environ,
        )
        rec["torch_imported_before"] = imported_before
        rec["applier"] = "opt_core.seq.det_torch"
    rec["readback"] = _numerics.readback(environ, torch=torch)
    return {k: rec[k] for k in RECORD_KEYS}


def _apply_here(
    recipe,
    *,
    torch,
    seed,
    seed_scope,
    deterministic_algorithms,
    warn_only,
    cudnn_deterministic,
    cudnn_benchmark,
    tf32,
    env_accept,
    environ,
) -> dict:
    """Implement :func:`apply` when `precision.recipe` lacks `apply_switches`."""
    bad_scope = [s for s in seed_scope if s not in SEED_SCOPES]
    if bad_scope:
        raise ValueError("invalid seed_scope %r, expected names from %r" % (bad_scope, SEED_SCOPES))
    rec = {"applied": {}, "env": {}, "env_late": []}
    torch = _numerics.require_torch(torch)
    lv = int(recipe.level) if recipe is not None else None
    if recipe is not None:
        no_path = pythonpath_missing(recipe, environ)
        if no_path:
            raise DetRecipeError(
                "PYTHONPATH is missing entries required by the deterministic recipe: %s. Set them "
                "before the interpreter starts" % (no_path,),
                det=lv,
                pythonpath=no_path,
            )
        missing = env_missing(recipe, environ, env_accept)
        if missing:
            if _cuda_initialised(torch):
                raise DetRecipeError(
                    "CUDA is already initialized, but environment variables do not have the values required for a "
                    "deterministic run: {name: (present, wanted)} = %s. Export the required values before the process "
                    "uses CUDA, as the kit's command line does" % (missing,),
                    det=lv,
                )
            apply_env(
                Recipe(
                    level=recipe.level,
                    env={k: w for k, (_h, w) in missing.items() if w is not None},
                    unset=tuple(k for k, (_h, w) in missing.items() if w is None),
                ),
                environ,
            )
            rec["env_late"] = sorted(missing)
        rec["env"] = {k: environ.get(k) for k in list(recipe.env) + list(recipe.unset)}
    if seed is not None:
        s = int(seed)
        if "random" in seed_scope:
            random.seed(s)
            rec["applied"]["random.seed"] = s
        if "numpy" in seed_scope:
            try:
                import numpy as np  # noqa: PLC0415
            except ImportError:
                rec["applied"]["numpy.random.seed"] = SKIPPED_NUMPY
            else:
                np.random.seed(s)
                rec["applied"]["numpy.random.seed"] = s
        if "torch" in seed_scope:
            torch.manual_seed(s)
            rec["applied"]["torch.manual_seed"] = s
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(s)
                rec["applied"]["torch.cuda.manual_seed_all"] = s
            else:
                rec["applied"]["torch.cuda.manual_seed_all"] = SKIPPED_CUDA
    if deterministic_algorithms is not None:
        torch.use_deterministic_algorithms(bool(deterministic_algorithms), warn_only=bool(warn_only))
        rec["applied"]["torch.use_deterministic_algorithms"] = {
            "mode": bool(deterministic_algorithms),
            "warn_only": bool(warn_only),
        }
    if cudnn_deterministic is not None:
        torch.backends.cudnn.deterministic = bool(cudnn_deterministic)
        rec["applied"]["torch.backends.cudnn.deterministic"] = bool(cudnn_deterministic)
    if cudnn_benchmark is not None:
        torch.backends.cudnn.benchmark = bool(cudnn_benchmark)
        rec["applied"]["torch.backends.cudnn.benchmark"] = bool(cudnn_benchmark)
    if tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
        torch.backends.cudnn.allow_tf32 = bool(tf32)
        rec["applied"]["torch.backends.cuda.matmul.allow_tf32"] = bool(tf32)
        rec["applied"]["torch.backends.cudnn.allow_tf32"] = bool(tf32)
    return rec


def _cuda_initialised(torch) -> bool:
    try:
        return bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    except Exception:  # noqa: BLE001
        return False


__all__ = [
    "DetRecipeError", "RECORD_KEYS", "SEED_SCOPES", "SKIPPED_CUDA", "SKIPPED_NUMPY", "apply",
    "env_missing", "pythonpath_missing",
]

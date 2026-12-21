"""Build determinism recipes for `--det` levels and apply their torch settings in-process.

A recipe's CUBLAS_WORKSPACE_CONFIG must be set before CUDA is initialized. Recipes above level 0
change reduction order and are off by default.
"""

from __future__ import annotations

import os
import random
import sys
from typing import Mapping, MutableMapping, Optional, Sequence

from .. import det as _det
from . import PrecisionError, require_torch

CUBLAS_WORKSPACE = ("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
SEED_SCOPES = ("random", "numpy", "torch")
SKIPPED_NUMPY = "skipped:numpy-unavailable"
SKIPPED_CUDA = "skipped:cuda-unavailable"


class RecipeOrderError(PrecisionError):
    """Raised when recipe settings can no longer take effect in this process."""

    event = "det_recipe_order"


class RecipeLevelError(PrecisionError, ValueError):
    """Raised for an unsupported `--det` level or seed scope."""

    event = "det_level_refused"


def level(lv, levels: Sequence[int] = (0, 1)) -> int:
    """Return `lv` as an int if it is a valid level, else raise RecipeLevelError."""
    try:
        v = int(lv)
    except (TypeError, ValueError):
        raise RecipeLevelError("invalid --det level %r, expected one of %s" % (lv, tuple(levels)), levels=tuple(levels))
    if v not in tuple(levels):
        raise RecipeLevelError("invalid --det level %r, expected one of %s" % (lv, tuple(levels)), levels=tuple(levels))
    return v


def torch_recipe(
    lv: int,
    switches: Optional[Mapping[str, str]] = None,
    det_site: Optional[str] = None,
    extra_env: Optional[Mapping[str, str]] = None,
    cublas: bool = True,
    unset: Sequence[str] = (),
    note: str = "deterministic algorithms + cuBLAS workspace",
) -> _det.Recipe:
    """Return the torch recipe for a determinism level."""
    if int(lv) == 0:
        return _det.PRODUCTION
    env: dict = {}
    if cublas:
        env[CUBLAS_WORKSPACE[0]] = CUBLAS_WORKSPACE[1]
    for src in (switches, extra_env):
        if src:
            env.update({str(k): str(v) for k, v in dict(src).items()})
    return _det.Recipe(
        level=int(lv), env=env, unset=tuple(unset), pythonpath=((det_site,) if det_site else ()), note=note
    )


def apply_env(recipe: _det.Recipe, environ: Optional[MutableMapping[str, str]] = None) -> dict:
    """Export the recipe's environment and return the previous values."""
    return _det.apply_env(recipe, environ)


def _level_of(recipe_or_level) -> int:
    return int(recipe_or_level.level) if isinstance(recipe_or_level, _det.Recipe) else int(recipe_or_level)


def env_missing(
    recipe: _det.Recipe,
    environ: Optional[Mapping[str, str]] = None,
    env_accept: Optional[Mapping[str, Sequence[str]]] = None,
) -> dict:
    """Return {name: (current, wanted)} for environment variables that don't match the recipe."""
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


def pythonpath_missing(recipe: _det.Recipe, environ: Optional[Mapping[str, str]] = None) -> list:
    """Return the recipe's PYTHONPATH entries that are missing from PYTHONPATH."""
    environ = os.environ if environ is None else environ
    have = [e for e in (environ.get("PYTHONPATH") or "").split(os.pathsep) if e]
    return [e for e in recipe.pythonpath if e not in have]


def _state(torch, environ) -> dict:
    from . import policy  # noqa: PLC0415

    out = dict(policy.numerics_signature(torch))
    out["cublas_workspace"] = environ.get(CUBLAS_WORKSPACE[0])
    return out


def apply_switches(
    recipe: Optional[_det.Recipe] = None,
    *,
    torch=None,
    seed: Optional[int] = None,
    seed_scope: Sequence[str] = SEED_SCOPES,
    deterministic_algorithms: Optional[bool] = None,
    warn_only: bool = False,
    cudnn_deterministic: Optional[bool] = None,
    cudnn_benchmark: Optional[bool] = None,
    tf32: Optional[bool] = None,
    env_accept: Optional[Mapping[str, Sequence[str]]] = None,
    export_env: bool = True,
    check_order: bool = True,
    hold_pythonpath: bool = True,
    order_sensitive: Optional[Sequence[str]] = None,
    environ: Optional[MutableMapping[str, str]] = None,
) -> dict:
    """Apply seeds, torch settings and the recipe's environment variables.

    Args:
        hold_pythonpath: If False, record missing PYTHONPATH entries instead of raising.
        order_sensitive: Variables whose mismatch raises RecipeOrderError once CUDA is initialized.
            None means all.
    """
    environ = os.environ if environ is None else environ
    bad_scope = [s for s in seed_scope if s not in SEED_SCOPES]
    if bad_scope:
        raise RecipeLevelError(
            "invalid seed_scope %r, expected names from %r" % (bad_scope, SEED_SCOPES), seed_scope=list(bad_scope)
        )
    rec = {
        "applied": {},
        "env": {},
        "env_late": [],
        "env_missing": [],
        "pythonpath_missing": [],
        "torch_imported_before": "torch" in sys.modules,
    }
    torch = require_torch(torch)
    lv = int(recipe.level) if recipe is not None else None
    if recipe is not None:
        no_path = pythonpath_missing(recipe, environ)
        if no_path and hold_pythonpath:
            raise RecipeOrderError(
                "PYTHONPATH is missing entries required by the deterministic recipe: %s. Set them "
                "before the interpreter starts" % (no_path,),
                det=lv,
                pythonpath=no_path,
            )
        rec["pythonpath_missing"] = list(no_path)
        missing = env_missing(recipe, environ, env_accept)
        if missing:
            sensitive = (
                dict(missing)
                if order_sensitive is None
                else {k: v for k, v in missing.items() if k in tuple(order_sensitive)}
            )
            if sensitive and check_order and _cuda_initialised(torch):
                raise RecipeOrderError(
                    "CUDA is already initialized, but environment variables do not have the values required for a "
                    "deterministic run: {name: (present, wanted)} = %s. Export the required values before the process "
                    "uses CUDA, as the kit's command line does" % (sensitive,),
                    det=lv,
                    cublas_workspace=str(environ.get(CUBLAS_WORKSPACE[0])),
                )
            if export_env:
                _det.apply_env(
                    _det.Recipe(
                        level=recipe.level,
                        env={k: w for k, (_h, w) in missing.items() if w is not None},
                        unset=tuple(k for k, (_h, w) in missing.items() if w is None),
                    ),
                    environ,
                )
                rec["env_late"] = sorted(missing)
            else:
                rec["env_missing"] = sorted(missing)
        rec["env"] = {k: environ.get(k) for k in list(recipe.env) + list(recipe.unset)}
    rec["before"] = _state(torch, environ)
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
    rec["readback"] = _state(torch, environ)
    rec["changed"] = [k for k in sorted(rec["readback"]) if rec["readback"][k] != rec["before"].get(k)]
    return rec


def apply_torch(
    recipe_or_level,
    torch=None,
    warn_only: bool = False,
    cudnn: bool = True,
    check_order: bool = True,
    environ: Optional[Mapping[str, str]] = None,
) -> dict:
    """Apply a `--det` level's torch settings without exporting environment variables.

    At level >= 1, raise RecipeOrderError if CUDA is initialized and CUBLAS_WORKSPACE_CONFIG differs
    from the recipe, unless `check_order` is False.
    """
    environ = os.environ if environ is None else environ
    lv = _level_of(recipe_or_level)
    rcp = recipe_or_level if isinstance(recipe_or_level, _det.Recipe) else (torch_recipe(lv) if lv >= 1 else None)
    on = lv >= 1
    full = apply_switches(
        rcp,
        torch=torch,
        deterministic_algorithms=(True if on else None),
        warn_only=warn_only,
        cudnn_deterministic=(True if (on and cudnn) else None),
        cudnn_benchmark=(False if (on and cudnn) else None),
        export_env=False,
        check_order=check_order,
        hold_pythonpath=False,
        order_sensitive=(CUBLAS_WORKSPACE[0],),
        environ=environ,
    )
    rb = full["readback"]
    ws = rb.get("cublas_workspace")
    rec = {
        "det": lv,
        "deterministic_algorithms": bool(rb["deterministic_algorithms"]),
        "warn_only": bool(rb["warn_only"]),
        "cudnn_deterministic": bool(rb["cudnn_deterministic"]),
        "cudnn_benchmark": bool(rb["cudnn_benchmark"]),
        "cublas_workspace": ws if ws is not None else "unset",
    }
    rec["changed"] = [
        k
        for k in full["changed"]
        if k in ("deterministic_algorithms", "warn_only", "cudnn_deterministic", "cudnn_benchmark")
    ]
    return rec


def apply(
    recipe: _det.Recipe,
    torch=None,
    warn_only: bool = False,
    cudnn: bool = True,
    environ: Optional[MutableMapping[str, str]] = None,
) -> dict:
    """Export the recipe's environment, then apply its torch settings.

    Call before CUDA is initialized.
    """
    torch = require_torch(torch)
    environ = os.environ if environ is None else environ
    lv = _level_of(recipe)
    if (
        lv >= 1
        and CUBLAS_WORKSPACE[0] in recipe.env
        and environ.get(CUBLAS_WORKSPACE[0]) != recipe.env[CUBLAS_WORKSPACE[0]]
        and _cuda_initialised(torch)
    ):
        raise RecipeOrderError(
            "--det %d: CUDA was initialized before %s could be exported" % (lv, CUBLAS_WORKSPACE[0]),
            det=lv,
            cublas_workspace=str(environ.get(CUBLAS_WORKSPACE[0])),
        )
    _det.apply_env(recipe, environ)
    rec = apply_torch(recipe, torch=torch, warn_only=warn_only, cudnn=cudnn, check_order=True, environ=environ)
    rec["env"] = sorted(recipe.env) or None
    return rec


def _cuda_initialised(torch) -> bool:
    try:
        cuda = torch.cuda
    except AttributeError:
        return False
    return bool(cuda.is_available() and cuda.is_initialized())

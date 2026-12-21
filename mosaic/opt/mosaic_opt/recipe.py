"""Access the kit's design recipe module and its settings."""

from __future__ import annotations

import importlib.util
import os
import sys
from typing import Optional

KIT_RECIPE_RELPATH = os.path.join("tools", "recipe.py")
_MODULES = {}


def kit_home_default() -> str:
    """Return the kit directory from MOSAIC_OPT_KIT, else this package's directory.

    Matches stack.kit_home, duplicated here to avoid importing `opt_core`.
    """
    env = os.environ.get("MOSAIC_OPT_KIT")
    if env:
        return os.path.abspath(env)
    return os.path.dirname(os.path.abspath(__file__))


def module(kit_home: Optional[str] = None):
    """Import the kit's tools/recipe.py by path, caching one module per kit directory."""
    home = os.path.abspath(kit_home or kit_home_default())
    if home in _MODULES:
        return _MODULES[home]
    path = os.path.join(home, KIT_RECIPE_RELPATH)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{path} was not found. If you set MOSAIC_OPT_KIT, it must name the opt/mosaic_opt directory."
        )
    tools = os.path.dirname(path)
    if tools not in sys.path:
        sys.path.append(tools)  # The recipe module imports its sibling modules.
    spec = importlib.util.spec_from_file_location("mosaic_kit_recipe", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MODULES[home] = mod
    return mod


def recipe(
    kit_home: Optional[str] = None,
    *,
    binder_length: int,
    target_fasta: Optional[str] = None,
    target_seq: Optional[str] = None,
    target_name: Optional[str] = None,
    target_copies: int = 1,
    msa: Optional[str] = None,
    seed: int = 0,
    steps1: Optional[int] = None,
    steps2: Optional[int] = None,
    first_record: bool = False,
    epitope: Optional[str] = None,
) -> dict:
    """Return the design recipe as a dict, including the loaded recipe module."""
    from .inputs import shape_of

    M = module(kit_home)
    T = M.target(
        fasta=target_fasta,
        sequence=target_seq,
        name=target_name,
        copies=target_copies,
        msa=msa,
        first_record=first_record,
    )
    E = M.epitope(epitope, T) if epitope is not None else None
    S = shape_of(T, binder_length, target_copies, E)
    st = M.stages(steps1, steps2)
    return {
        "module": M,
        "kit_home": os.path.abspath(kit_home or kit_home_default()),
        "recipe_path": os.path.join(os.path.abspath(kit_home or kit_home_default()), KIT_RECIPE_RELPATH),
        "target": T,
        "binder_length": int(binder_length),
        "target_copies": int(target_copies),
        "tokens": M.tokens(T, binder_length),
        "seed": int(seed),
        "loss_terms": [list(t) for t in M.LOSS_TERMS],
        "mpnn": {"weights": M.MPNN_WEIGHTS, "temp": M.MPNN_TEMP},
        "boltz2_loss": dict(M.BOLTZ2_LOSS),
        "x0": {"form": "softmax(scale * gumbel(key(seed), (L, 20)))", "scale": M.X0_GUMBEL_SCALE},
        "stages": st,
        "stage_call": M.STAGE_CALL,
        "refold_key": M.REFOLD_KEY,
        "epitope": E,
        "shape": S.record(),
        "flags": S.flags(),
    }

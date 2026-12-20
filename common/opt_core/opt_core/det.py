"""Environment settings for deterministic runs, selected by `--det <level>`. Level 0 changes nothing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, MutableMapping, Optional

import os


@dataclass(frozen=True)
class Recipe:
    level: int
    env: Mapping[str, str] = field(default_factory=dict)
    unset: tuple = ()
    pythonpath: tuple = ()
    note: str = ""

    def __post_init__(self):
        object.__setattr__(self, "env", {str(k): str(v) for k, v in dict(self.env).items()})
        object.__setattr__(self, "unset", tuple(self.unset))
        object.__setattr__(self, "pythonpath", tuple(self.pythonpath))


PRODUCTION = Recipe(level=0, note="production numerics")


def apply_env(recipe: Recipe, environ: Optional[MutableMapping[str, str]] = None) -> dict:
    """Apply the recipe to the environment and return the previous values."""
    environ = os.environ if environ is None else environ
    before: dict = {}
    for name in recipe.unset:
        before[name] = environ.get(name)
        environ.pop(name, None)
    for name, value in recipe.env.items():
        before.setdefault(name, environ.get(name))
        environ[name] = value
    if recipe.pythonpath:
        before.setdefault("PYTHONPATH", environ.get("PYTHONPATH"))
        kept = [e for e in (environ.get("PYTHONPATH") or "").split(os.pathsep) if e and e not in recipe.pythonpath]
        environ["PYTHONPATH"] = os.pathsep.join(list(recipe.pythonpath) + kept)
    return before


def describe(recipe: Recipe) -> str:
    names = ",".join(recipe.env) or "none"
    unset = ",".join(recipe.unset) or "none"
    line = f"det={recipe.level} env={names} unset={unset} pythonpath={len(recipe.pythonpath)}"
    return line + (f" ({recipe.note})" if recipe.note else "")


def stock_exception(recipe: Recipe) -> Optional[dict]:
    """Return the recipe's env and PYTHONPATH entries, or None if both are empty."""
    if not recipe.env and not recipe.pythonpath:
        return None
    return {"env": dict(recipe.env), "pythonpath": list(recipe.pythonpath)}

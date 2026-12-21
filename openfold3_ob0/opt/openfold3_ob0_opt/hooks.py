"""Run optimization hooks in-process and report which import finders they installed."""

from __future__ import annotations

import os
import runpy
import sys
from typing import Dict, List, Optional

from . import env as _env
from . import modes


def put_on_sys_path(dirs: List[str]) -> List[str]:
    for d in reversed(dirs):
        if d in sys.path:
            sys.path.remove(d)
        sys.path.insert(0, d)
    return sys.path[: len(dirs)]


def run(entry_hook: str, kit: str) -> dict:
    """Run `entry_hook` as Python would run sitecustomize at startup.

    Pass only the mode's first hook, since it runs the remaining hooks.
    """
    run_name = f"openfold3_ob0_opt_hook_{kit}"
    runpy.run_path(entry_hook, run_name=run_name)
    return {"file": entry_hook, "run_name": run_name}


def _class_file(obj) -> Optional[str]:
    return _env.finder_file(obj)


def installed(home: Optional[str] = None) -> List[Dict[str, object]]:
    home = home or _env.tree_home()
    out = []
    for f in sys.meta_path:
        cls = type(f).__name__
        file = _class_file(f)
        kit = None
        for k in list(modes.KITS) + list(modes.PACKAGE_HOOKS):
            dirs = modes.hook_dirs_of(home, k)
            if file and _env._under(file, dirs):
                kit = k
                break
        if kit is None:
            continue
        targets = getattr(type(f), "_targets", None) or getattr(type(f), "_target", None)
        out.append(
            {
                "cls": cls,
                "file": file,
                "kit": kit,
                "hook_dir": os.path.dirname(file) if file else None,
                "targets": sorted(targets) if isinstance(targets, (set, frozenset, list, tuple)) else targets,
            }
        )
    return out


def expected(res: modes.Resolution) -> List[str]:
    return list(res.hooks)


def missing(res: modes.Resolution, home: Optional[str] = None) -> List[str]:
    have = {h["kit"] for h in installed(home)}
    return [k for k in expected(res) if k not in have]


def targets_imported() -> List[str]:
    """Return hook target modules already imported, which the hooks can no longer patch."""
    names = (
        "openfold3.core.model.primitives.linear",
        "openfold3.core.model.structure.diffusion_module",
        "openfold3.core.model.latent.pairformer",
        "openfold3.core.model.heads.prediction_heads",
        "openfold3.projects.of3_all_atom.model",
    )
    return [n for n in names if n in sys.modules]

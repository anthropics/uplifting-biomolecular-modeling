"""Run the kits' sitecustomize hooks in-process and report which finders they installed."""

from __future__ import annotations

import inspect
import os
import runpy
import sys
from typing import Dict, List, Optional

from . import env as _env
from . import modes

FINDER_CLASSES = _env.HOOK_FINDER_CLASSES


def put_on_sys_path(dirs: List[str]) -> List[str]:
    for d in reversed(dirs):
        if d in sys.path:
            sys.path.remove(d)
        sys.path.insert(0, d)
    return sys.path[: len(dirs)]


def run(entry_hook: str, kit: str) -> dict:
    """Execute the entry hook file as the interpreter would at startup."""
    run_name = f"openfold3_opt_hook_{kit}"
    runpy.run_path(entry_hook, run_name=run_name)
    return {"file": entry_hook, "run_name": run_name}


def _class_file(obj) -> Optional[str]:
    """Return the file defining the finder's class.

    Use find_spec's code object, since inspect.getfile fails for classes from runpy-executed hook files.
    """
    fn = getattr(type(obj), "find_spec", None)
    code = getattr(fn, "__code__", None)
    if code is not None and code.co_filename and os.path.isfile(code.co_filename):
        return os.path.abspath(code.co_filename)
    try:
        return os.path.abspath(inspect.getfile(type(obj)))
    except Exception:
        return None


def installed(home: Optional[str] = None) -> List[Dict[str, object]]:
    """List hook-installed finders on sys.meta_path with their kit and target modules."""
    home = home or _env.tree_home()
    out = []
    for f in sys.meta_path:
        cls = type(f).__name__
        if cls not in FINDER_CLASSES:
            continue
        file = _class_file(f)
        kit = None
        for k in list(modes.KITS) + list(modes.PACKAGE_HOOKS):
            dirs = modes.hook_dirs_of(home, k)
            if file and any(file == os.path.join(hd, modes.HOOK_FILE) or file.startswith(hd + os.sep) for hd in dirs):
                kit = k
                break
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
    """Return hook target modules that are already imported."""
    names = (
        "openfold3.core.model.primitives.linear",
        "openfold3.core.model.structure.diffusion_module",
        "openfold3.core.model.latent.pairformer",
        "openfold3.core.model.heads.prediction_heads",
        "openfold3.projects.of3_all_atom.model",
    )
    return [n for n in names if n in sys.modules]

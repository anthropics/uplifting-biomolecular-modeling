"""Check that the required files under opt/forward/ are present."""

from __future__ import annotations

import json
import os
from typing import Iterable, Optional

REQUIRED_FILES_NAME = "kit_required_files.json"


def _required_files() -> dict:
    with open(os.path.join(os.path.dirname(__file__), REQUIRED_FILES_NAME), encoding="utf-8") as f:
        return json.load(f)


def carry_check(kits: Optional[Iterable[str]] = None) -> dict:
    """Report missing and unexpected files for the given kits (default all)."""
    from .stack import KITS, opt_home

    opt = opt_home()
    names = list(kits) if kits is not None else list(KITS)
    required = _required_files()
    res = {"kits": names, "files": 0, "ok": False, "missing": [], "extra": []}
    for name in names:
        rel, marker = KITS[name]
        root = os.path.join(opt, rel)
        want = set(required[name])
        missing_here = sorted(p for p in want if not os.path.isfile(os.path.join(root, p)))
        if marker in missing_here:  # Put the marker file first so errors name it.
            missing_here.remove(marker)
            missing_here.insert(0, marker)
        res["missing"].extend(os.path.join(rel, p) for p in missing_here)
        res["files"] += len(want) - len(missing_here)
        found = set()
        for d, dirs, fs in os.walk(root):
            dirs[:] = [x for x in dirs if x != "__pycache__"]
            reldir = os.path.relpath(d, root)
            for fn in fs:
                if fn.endswith((".pyc", ".pyo")):
                    continue
                found.add(fn if reldir == "." else os.path.join(reldir, fn))
        res["extra"].extend(os.path.join(rel, p) for p in sorted(found - want))
    res["ok"] = not res["missing"]
    return res

"""Opt-in fixes for confirmed upstream issues, enabled with `--upstream-fix <ID>[,<ID>...]`.

Each fix file is loaded by path, only when its ID is requested.
"""

from __future__ import annotations

import glob
import importlib.util
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

PREFIX = "[esm_if1-opt]"
DIR = "upstream_issues"
FLAG = "--upstream-fix"
MODULE_PREFIX = "esm_if1_opt_upstream_issues"


class UnknownUpstreamFix(ValueError):
    """Raised when `--upstream-fix` names an unknown ID."""


def available(home: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(glob.escape(home), DIR, "*_*.py"))):
        fid = os.path.basename(path).split("_", 1)[0]
        if fid in out:
            raise ValueError(
                f"two fixes have the same ID {fid!r}: {out[fid]} and {path}. Rename or remove one of them."
            )
        out[fid] = path
    return out


def parse(value: Optional[str]) -> List[str]:
    ids: List[str] = []
    for item in (value or "").split(","):
        item = item.strip()
        if item and item not in ids:
            ids.append(item)
    return ids


def resolve(ids: List[str], home: str) -> List[Tuple[str, str]]:
    if not ids:
        return []
    avail = available(home)
    for fid in ids:
        if fid not in avail:
            raise UnknownUpstreamFix(
                f"unknown {FLAG} ID {fid!r}. Available fixes: {', '.join(sorted(avail)) or 'none'} "
                f"(see the {DIR} directory)."
            )
    return [(fid, avail[fid]) for fid in ids]


def child_tokens(resolved: List[Tuple[str, str]]) -> List[str]:
    return [FLAG, ",".join(p for _, p in resolved)] if resolved else []


def split_argv(argv: List[str]) -> Tuple[List[str], List[str]]:
    """Split a child's argv into fix file paths and the remaining arguments."""
    argv = list(argv)
    if len(argv) >= 2 and argv[0] == FLAG:
        # Split only after `.py`, since folder names may contain commas.
        return [p for p in re.split(r"(?<=\.py),", argv[1]) if p], argv[2:]
    return [], argv


def load(path: str):
    """Import one fix file by path, caching it in `sys.modules`."""
    fid = os.path.basename(path).split("_", 1)[0]
    name = f"{MODULE_PREFIX}.{fid}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules[name] = mod
    return mod


def apply_files(paths: List[str]) -> List[dict]:
    """Load and apply each fix file.

    Call this in the process that runs the model.
    """
    records = []
    for path in paths:
        mod = load(path)
        rec = dict(mod.apply())
        rec["path"] = path
        records.append(rec)
        sys.stderr.write(
            f"{PREFIX} UPSTREAM-FIX {mod.ID} applied ({getattr(mod, 'WORDS', 'see ' + os.path.basename(path))})\n"
        )
        sys.stderr.flush()
    return records

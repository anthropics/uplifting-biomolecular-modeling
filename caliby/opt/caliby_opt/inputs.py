"""Resolve `--input` structure files, directories and list files into sorted structure paths.

List files hold one path per line, relative to the list file.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import List

from . import stack

STRUCTURE_SUFFIXES = (".pdb", ".cif", ".pdb.gz", ".cif.gz", ".mmcif")


def is_structure(path: str) -> bool:
    low = path.lower()
    return any(low.endswith(s) for s in STRUCTURE_SUFFIXES)


def absolute(path: str) -> str:
    """Return an absolute path without collapsing a '..' that follows a symlink."""
    full = Path(path).absolute()
    return (
        str(full)
        if any(part.name == ".." and os.path.islink(os.path.abspath(part.parent)) for part in (full, *full.parents))
        else os.path.abspath(path)
    )


def resolve(items: List[str]) -> List[str]:
    out: List[str] = []
    for it in items:
        if os.path.isdir(it):
            files = sorted(p for p in glob.glob(os.path.join(glob.escape(it), "*")) if is_structure(p))
            if not files:
                raise FileNotFoundError(f"No PDB or CIF files found in {it}")
            out += files
        elif is_structure(it):
            if not os.path.isfile(it):
                raise FileNotFoundError(f"File not found: {it}")
            out.append(it)
        elif it.lower().endswith((".txt", ".list")):
            base = os.path.dirname(absolute(it))
            with open(it, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    p = line if os.path.isabs(line) else os.path.join(base, line)
                    if not os.path.isfile(p):
                        raise FileNotFoundError(f"File not found: {p} (listed in {it})")
                    out.append(p)
        elif os.path.exists(it):
            raise ValueError(
                f"Unsupported file type: {it}. Use a .pdb or .cif file, a directory, or a .txt or .list file of paths."
            )
        else:
            raise ValueError(f"File or directory not found: {it}")
    by_name = {}
    for p in map(absolute, out):
        # Upstream names the cleaned structure and its designs after this stem.
        name = os.path.splitext(os.path.basename(p))[0]
        if by_name.setdefault(name, p) != p:
            raise ValueError(
                f"{by_name[name]} and {p} share the name '{name}', so one would be designed in place "
                "of the other. Rename one."
            )
    return sorted(by_name.values())


def public_inputs_dir() -> str:
    return os.path.join(stack.kit_dir(stack.KIT_ADDON), "tests", "public_inputs")


def public_inputs() -> List[str]:
    return resolve([public_inputs_dir()])


def smallest_public_input() -> str:
    files = public_inputs()
    return min(files, key=os.path.getsize)

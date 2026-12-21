"""Resolve a design run's input: one .pdb/.cif file or a directory of them."""

from __future__ import annotations

import collections
import glob
import os
from typing import List, Tuple

SUFFIXES = (".pdb", ".cif")


class InputError(ValueError):
    """Raised for missing, duplicate or ambiguous structure inputs."""


def input_arg(ns) -> str:
    pos, opt = getattr(ns, "pdbfile", None), getattr(ns, "input", None)
    if pos and opt:
        raise InputError(f"got two inputs ({pos} and --input {opt}). Specify only one.")
    if not (pos or opt):
        raise InputError("no input given. Specify a .pdb or .cif file, or use --input with a file or directory.")
    return pos or opt


def resolve(input_path: str) -> Tuple[List[str], List[str]]:
    """Return sorted structure files and their basename stems."""
    p = os.path.abspath(input_path)
    if os.path.isdir(p):
        files = sorted(f for s in SUFFIXES for f in glob.glob(os.path.join(glob.escape(p), "*" + s)))
        if not files:
            raise InputError(f"no .pdb or .cif files found in {input_path}")
    elif os.path.exists(p):
        files = [p]
    else:
        raise InputError(f"file or directory not found: {input_path}")
    stems = [os.path.splitext(os.path.basename(f))[0] for f in files]
    dup = sorted(s for s, n in collections.Counter(stems).items() if n > 1)
    if dup:
        raise InputError(
            f"some files in {input_path} have the same name apart from the extension ({', '.join(dup[:5])}), so their "
            "outputs would overwrite each other. Give each file a unique name."
        )
    return files, stems

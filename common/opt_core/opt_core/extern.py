"""Hashes for artifacts outside git, such as downloaded weights."""

import fnmatch
import hashlib
import os
from typing import Iterable, List, Optional

from .gates import sha256_file as digest_file

IGNORED_DIRS = (
    "__pycache__", "*.egg-info", ".venv", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".ipynb_checkpoints",
    ".idea", ".vscode", ".git",
)
IGNORED_FILES = ("*.py[cod]", ".python-version", ".env", ".env.*", "*.pem", "*.key", ".DS_Store")


def tree_files(root: str) -> List[str]:
    """Return sorted relative paths of files under `root`, skipping ignored names."""
    out = []
    for d, dns, fns in os.walk(root):
        dns[:] = sorted(x for x in dns if not any(fnmatch.fnmatchcase(x, p) for p in IGNORED_DIRS))
        out += [
            os.path.relpath(os.path.join(d, f), root)
            for f in fns
            if not any(fnmatch.fnmatchcase(f, p) for p in IGNORED_FILES)
        ]
    return sorted(out)


def digest_tree(root: str, files: Optional[Iterable[str]] = None) -> str:
    """Return the sha256 of the file paths and contents under `root`."""
    paths = sorted(files) if files is not None else tree_files(root)
    lines = [f"{digest_file(os.path.join(root, p))}  {p}" for p in paths]
    return hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()

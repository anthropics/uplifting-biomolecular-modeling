"""Locate opt_core and check it against the version pinned in pyproject.toml.

Do not import opt_core at module level here, because the version check must run first.
"""

import importlib
import importlib.util
import os
import sys

from ._core_gate import gate, read_table
from .codes import TAG

PYPROJECT = os.path.join(os.path.dirname(os.path.realpath(os.path.dirname(__file__))), "pyproject.toml")


def tree_core_dir() -> str:
    path = read_table(PYPROJECT, "tool.opt_core").get("path")
    if not path:
        raise ValueError(f"{PYPROJECT}: [tool.opt_core] path missing")
    return os.path.normpath(os.path.join(os.path.dirname(PYPROJECT), path))


def reach() -> None:
    """Append the repository's opt_core to sys.path if it is not importable."""
    if importlib.util.find_spec("opt_core") is not None:
        return
    try:
        d = tree_core_dir()
    except (OSError, ValueError):
        return
    if os.path.isdir(os.path.join(d, "opt_core")) and d not in sys.path:
        sys.path.append(d)
        importlib.invalidate_caches()


def core_gate() -> dict:
    """Check opt_core against the pinned minimum version, and exit if the check fails.

    Call this first in every entry point, before any code imports opt_core.
    """
    reach()
    return gate(__file__, tag=TAG)


def ensure_importable() -> str:
    if importlib.util.find_spec("opt_core") is not None:
        d = tree_core_dir()
        return f"tree:{d}" if d in sys.path else "installed"
    reach()
    if importlib.util.find_spec("opt_core") is not None:
        return f"tree:{tree_core_dir()}"
    raise ImportError(
        f"opt_core is not installed and was not found in {tree_core_dir()}. Run 'pip install -e common/opt_core' from "
        "the top of this repository."
    )

"""Make `opt_core` importable, from an install or the path set in pyproject.toml.

Import this module before `opt_core`, and do not import `opt_core` here.
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from typing import Optional

PYPROJECT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pyproject.toml")
PIN_TABLE = "[tool.opt_core]"
_PATH_LINE = re.compile(r'^\s*path\s*=\s*"([^"]*)"', re.M)


def pinned_path(pyproject: str = PYPROJECT) -> str:
    """Return the pinned `opt_core` directory."""
    with open(pyproject, encoding="utf-8") as fh:
        text = fh.read()
    i = text.find(PIN_TABLE)
    if i < 0:
        raise ImportError(f"{pyproject}: {PIN_TABLE} table not found")
    table = re.split(r"^\[", text[i + len(PIN_TABLE) :], maxsplit=1, flags=re.M)[0]
    m = _PATH_LINE.search(table)
    if not m:
        raise ImportError(f"{pyproject}: {PIN_TABLE} has no path")
    return os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(pyproject)), m.group(1)))


def place() -> Optional[str]:
    """Add the pinned path to sys.path if `opt_core` isn't importable."""
    if importlib.util.find_spec("opt_core") is not None:
        return None
    try:
        p = pinned_path()
    except (ImportError, OSError):
        return None
    if not os.path.isfile(os.path.join(p, "opt_core", "__init__.py")):
        return None
    sys.path.append(p)
    return p


def gate():
    """Exit if `opt_core` is missing or below the pinned version, or the pin is unreadable.

    Call this before importing any `opt_core` module.
    """
    from ._core_gate import gate as _gate

    return _gate(__file__, tag="protenix-opt")


def producer_refusal() -> Optional[str]:
    from ._autoload import producer_refusal as _refusal, _core_version

    found = importlib.util.find_spec("opt_core")
    if found is None or not found.submodule_search_locations:
        return None
    root = list(found.submodule_search_locations)[0]
    return _refusal(root, _core_version(root))


PLACED = place()

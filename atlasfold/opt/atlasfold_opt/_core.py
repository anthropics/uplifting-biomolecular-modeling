"""Check that the installed opt_core meets the kit's minimum version before importing it."""

import os
import sys

from . import _core_gate

TAG = "atlasfold-opt"
_FACTS = None


def pyproject_path() -> str:
    return _core_gate.find_pyproject(__file__)


def gate(stream=None) -> dict:
    """Run the opt_core version check once and add opt_core to sys.path."""
    global _FACTS
    if _FACTS is None:
        _FACTS = _core_gate.gate(__file__, tag=TAG, stream=stream)
        root = _FACTS.get("installed", {}).get("root")
        if root and root not in sys.path:
            sys.path.insert(0, root)
    return _FACTS


def facts() -> dict:
    return dict(_FACTS or {})

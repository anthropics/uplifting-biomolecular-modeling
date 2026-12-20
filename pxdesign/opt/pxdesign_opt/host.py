# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Helpers to wrap upstream functions and track process state."""

import contextlib
import functools
import os
import sys
from pathlib import Path

from . import report

MARK = "_pxdesign_opt_"
LAYERNORM = "fast LayerNorm"
_LOST = set()
_FAILED = []
_ALONE = {}  # Empty unless the process runs only `design` or `pxdesign infer`, and so none of the user's code.


def _rebind(owner, name: str, lever: str, new) -> bool:
    stock = getattr(owner, name, None)
    if stock is not None and not hasattr(stock, MARK + lever):
        wrapped = functools.wraps(stock)(lambda *args, **kwargs: new(stock, *args, **kwargs))
        setattr(wrapped, MARK + lever, True)
        setattr(owner, name, staticmethod(wrapped) if isinstance(vars(owner).get(name), staticmethod) else wrapped)
    return stock is not None


def went_without(lever: str, used: str, why: str) -> None:
    from opt_core.lost import hide_secrets

    why = hide_secrets(why)
    if (lever, why) not in _LOST:
        _LOST.update([lever, (lever, why)]), report.log(f"WARNING: SPEED-UP OFF: {lever}: {why}. Fallback: {used}")


def load_fast_layernorm() -> None:
    """Load Protenix's LayerNorm extension, or fall back to PyTorch's LayerNorm.

    Do not call in mode `off`, which lacks the guard.py fix for very large inputs.
    """
    if os.environ.get("LAYERNORM_TYPE") != "fast_layernorm":
        return
    try:
        import protenix.model.layer_norm.layer_norm  # noqa: F401
    except Exception as e:  # noqa: BLE001
        cause = f"{type(e).__name__}: {e}".splitlines()[0].rstrip(".")
        if not (isinstance(e, ModuleNotFoundError) and str(e.name).startswith("protenix")):
            del os.environ["LAYERNORM_TYPE"]
            went_without(LAYERNORM, "PyTorch's LayerNorm, which rounds slightly differently", cause)


def design_process() -> contextlib.ExitStack:
    """Mark the current process as one that runs only `design` or `pxdesign infer`.

    Closing the returned ExitStack removes the mark.
    """
    undo = contextlib.ExitStack()
    undo.callback(_ALONE.clear), _ALONE.update(tasks=[])
    return undo


def is_upstreams_infer() -> bool:
    return sys.argv[1:2] == ["infer"] and Path(sys.argv[0]).name == "pxdesign"

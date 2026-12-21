"""Verify bundled kernel binaries against SHA256SUMS before loading."""

from __future__ import annotations

import json
import os
import sys
from typing import Optional

from opt_core import gates as _gates

SUMS = _gates.BINARY_SUMS
_VERDICTS: dict = {}


def binary_refusal(path: str) -> Optional[str]:
    """Return None if the binary matches its SHA256SUMS entry, else the rejection reason.

    A binary with no SHA256SUMS file in its directory is rejected.
    """
    p = os.path.abspath(path)
    if p in _VERDICTS:
        return _VERDICTS[p]
    if os.path.isfile(os.path.join(os.path.dirname(p), SUMS)):
        why = _gates.binary_refusal(p)
    else:
        why = f"no {SUMS} in its directory"
        print(f"[opt_core] {SUMS}: not loading {p}: {why}", file=sys.stderr, flush=True)
    _VERDICTS[p] = why
    return why


def manifest_binary_refusal(pre_dir: str, key: str = "so") -> Optional[str]:
    """Check the binary named by manifest.json under `key`."""
    try:
        with open(os.path.join(pre_dir, "manifest.json"), encoding="utf-8") as fh:
            name = json.load(fh).get(key)
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(name, str) or not name:
        return None
    so = os.path.join(pre_dir, name)
    if not os.path.isfile(so):
        return None
    return binary_refusal(so)

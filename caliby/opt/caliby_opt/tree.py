"""Check upstream packages against the pinned hash, and create scratch directories.

Never write into the installed upstream packages, or their hash will no longer match the pin.
"""

from __future__ import annotations

import os
import time
from typing import Optional, Tuple

from . import stack

REINSTALL = 'Reinstall caliby and protpardelle as described in STOCK.md.'


class TreeError(RuntimeError):
    """Raised when the installed packages differ from the pinned upstream."""


def scratch_dir(tag: str) -> str:
    d = os.path.join(stack.state_dir(), "scratch", f"{tag}-{os.getpid()}-{int(time.time())}")
    os.makedirs(d, exist_ok=True)
    return d


def digest() -> Tuple[str, dict]:
    return stack.tree_digest()


def assert_upstream_digest(pins: Optional[dict] = None) -> Tuple[str, str]:
    p = pins or stack.pins()
    want = p["tree_digest_upstream"]["sha256"]
    have, _ = digest()
    if have != want:
        raise TreeError(
            f"The installed caliby or protpardelle package differs from the required version (checksum {have[:16]}, "
            f"expected {want[:16]}). {REINSTALL}"
        )
    return have, want

# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect edits to upstream files that optimizations replace."""

import hashlib
import importlib.util
import re
from pathlib import Path

from .hooks import unwrap

PACKAGES = "atlasfold atlaslm atlasfold_opt cuequivariance_torch einops huggingface_hub numba numpy scipy".split()


def _code(text: bytes) -> bytes:
    """Remove blank lines, and comments with no quote before them on their line."""
    return re.sub(rb"\s+\n", b"\n", re.sub(rb"(?m)^([^#'\"\n]*)#[^\r\n]*", rb"\1", text) + b"\n").lstrip()


def _texts(patterns) -> dict:
    root = Path(importlib.util.find_spec("atlasfold").origin).parents[1]
    files = (f for p in patterns for f in sorted(root.glob(p)) if f.is_file() and f.stem.isidentifier())
    return {".".join(f.relative_to(root).with_suffix("").parts): _code(f.read_bytes()) for f in files}


def edited(sha256: str, *patterns: str, word: bytes = b"") -> bool:
    """Return whether lines with `word` in files matching `patterns` no longer hash to `sha256`."""
    return (
        hashlib.sha256(
            b"".join(line for text in _texts(patterns).values() for line in text.splitlines(True) if word in line)
        ).hexdigest()
        != sha256
    )


def edited_at_import(sha256: str, *patterns: str) -> bool:
    return (
        hashlib.sha256(
            re.sub(rb"(?m)^(( *)def (?s:.*?):\n)(?:\2 .*\n|\n)*", rb"\1", b"".join(_texts(patterns).values()))
        ).hexdigest()
        != sha256
    )


def patched(*things) -> bool:
    from opt_core.changes import foreign

    return any(foreign(x, *PACKAGES) or foreign(unwrap(x), *PACKAGES) for x in things)


def edited_files(sums: list, *patterns: str) -> list:
    return [
        name for name, text in _texts(patterns).items() if not hashlib.sha256(text).hexdigest().startswith(tuple(sums))
    ]

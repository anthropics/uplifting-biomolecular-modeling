"""Print status messages to stderr, with a leading newline to separate them from tqdm bars."""

from __future__ import annotations

import os
import sys

FRESH = "\n"


def fresh(line: str) -> str:
    return FRESH + line


def emit(line: str, stream=None) -> None:
    stream = sys.stderr if stream is None else stream
    stream.write(fresh(line) + "\n")
    stream.flush()


def verbose() -> bool:
    return os.environ.get("MODEL_OPT_VERBOSE") == "1"


def emit_status(line: str) -> None:
    """Print a status line when MODEL_OPT_VERBOSE=1."""
    if verbose():
        emit(line)

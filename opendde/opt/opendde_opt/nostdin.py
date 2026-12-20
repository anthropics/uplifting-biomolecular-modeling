"""Redirect non-terminal stdin to /dev/null so kalign template alignment cannot hang.

kalign reads a non-terminal stdin before its input file. Pass `CHILD_STDIN` to every subprocess this
package launches, since some callers never call `detach()`.
"""

from __future__ import annotations

import functools
import os
import subprocess
import types
import sys

CHILD_STDIN = subprocess.DEVNULL


def detach() -> bool:
    """Point fd 0 at /dev/null unless it is a terminal."""
    try:
        if os.isatty(0):
            return False
    except OSError:
        pass
    fd = os.open(os.devnull, os.O_RDONLY)
    try:
        if fd != 0:
            os.dup2(fd, 0)
    finally:
        if fd != 0:
            os.close(fd)
    try:
        sys.stdin = open(0, "r", closefd=False)  # noqa: SIM115
    except OSError:
        sys.stdin = None
    return True


def detach_kalign() -> None:
    """Patch upstream to run kalign with stdin set to /dev/null."""
    from opt_core import autoload

    without = lambda theirs: types.SimpleNamespace(
        **vars(theirs) | {"run": functools.partial(theirs.run, stdin=CHILD_STDIN)}
    )
    autoload.patch_attr_at_import("opendde.data.tools.kalign", "subprocess", without, tag="opendde-opt", name="nostdin")

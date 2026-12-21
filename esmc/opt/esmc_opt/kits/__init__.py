"""Optimization kits for ESM C."""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
import sys
import tempfile
import traceback
from pathlib import Path

KIT_ENV = "ESMC_KIT"  # Environment variable that marks a kit as active.


def temporary_root(size: int = 0, executable: bool = False) -> str:
    """Choose a directory with `size` bytes free, and warn if other users can rename our temporary files in it."""
    from .stock_faults import warn

    def private(folder: Path) -> bool:
        # In a container, root's directories can appear to belong to user 65534.
        stats = [path.stat() for path in (folder, *folder.parents)]
        return all(
            s.st_uid in (0, 65534, os.geteuid()) and (s.st_mode & 0o1000 or not s.st_mode & 0o022) for s in stats
        )

    def fits(folder: Path) -> bool:
        usable = os.access(folder, os.W_OK | os.X_OK) and shutil.disk_usage(folder).free >= size
        return usable and not (executable and os.statvfs(folder).f_flag & os.ST_NOEXEC)

    usual, *others, home = (
        Path(os.path.realpath(n)) for n in (tempfile.gettempdir(), "/tmp", "/var/tmp", os.path.expanduser("~"))
    )
    choices = (usual, *others) if fits(usual) else (*others, home)
    for folder in choices:
        if fits(folder) and private(folder):
            return str(folder)
    if not private(usual):
        warn(f"other users may be able to change files in {str(usual)!a}. Set TMPDIR to a private directory.")
    return str(usual)


def may_retry(error: Exception) -> bool:
    """Return whether to run the original code after this error in ours. A caller's own errors must still stop the run."""
    from .._oom import is_oom
    from ..stack import _STATE

    known = {"esmc_opt", "esm", "flash_attn", "torch", "transformer_engine", "triton", *sys.stdlib_module_names}
    handlers = {getattr(signal.getsignal(number), "__code__", None) for number in signal.valid_signals()}
    return (
        not (_STATE.get("strict") or is_oom(error))
        and all(
            frame.f_globals.get("__name__", "").split(".")[0] in known and frame.f_code not in handlers
            for frame, _ in traceback.walk_tb(error.__traceback__)
        )
        and type(error).__module__.split(".")[0] in known
    )


def failure_mark(path) -> Path:
    """Return the path that records that this version of a weights file failed install's check."""
    stat = os.stat(path)
    name = hashlib.sha256(ascii((os.path.realpath(path), stat.st_size, stat.st_mtime_ns)).encode()).hexdigest()
    return Path(os.path.expanduser("~/.cache"), "esmc_failed_weights", name)

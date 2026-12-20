"""Choose the IGSO(3) schedule cache directory, avoiding ones that any user can write."""

import atexit
import os
import shutil
import stat
import tempfile
from typing import List, Optional

from . import report as _report
from . import stack

KEY = "inference.schedule_directory_path"
NAME = "rfdiffusion1_schedules-uid%d"


def checkout_dir() -> Optional[str]:
    root = stack.rfd_root()
    return os.path.join(root, "schedules") if root and os.path.isdir(root) else None


def open_to_all(d: str) -> bool:
    """Return True if `d` is a directory that every user can write."""
    try:
        st = os.stat(d)
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and bool(st.st_mode & stat.S_IWOTH)


def writable(d: str) -> bool:
    if os.path.isdir(d):
        return os.access(d, os.W_OK | os.X_OK)
    return not os.path.lexists(d) and os.access(os.path.dirname(d) or ".", os.W_OK | os.X_OK)


def per_user_dir(environ=None) -> str:
    environ = os.environ if environ is None else environ
    # Use an absolute path, since upstream may run in another directory.
    return os.path.join(stack.unless_shared(os.path.abspath(environ.get("TMPDIR") or "/tmp")), NAME % os.getuid())


def refusal(d: str, make: bool = True) -> Optional[str]:
    """Return why `d` can't be used, or None."""
    try:
        if make:
            os.mkdir(d, 0o700)
    except OSError:
        pass
    try:
        st = os.lstat(d)
    except OSError as e:
        return f"could not be created ({e.strerror})" if make else None
    if stat.S_ISLNK(st.st_mode):
        return "is a symbolic link"
    if not stat.S_ISDIR(st.st_mode):
        return "is not a directory"
    if st.st_uid != os.getuid():
        return f"belongs to another user (uid {st.st_uid})"
    if st.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return "is writable by group or others (mode %04o)" % stat.S_IMODE(st.st_mode)
    return None


def override(overrides, dry_run: bool = False) -> List[str]:
    """Return the schedule directory override, or []."""
    from .upstream_args import parse

    if KEY in parse([str(o) for o in (overrides or [])]).typed():
        return []
    d = checkout_dir()
    if d is None:
        return []
    if open_to_all(d):
        open_d = (
            f"{d} is writable by all users (mode {stat.S_IMODE(os.stat(d).st_mode):04o}), so its pickle files aren't "
            f"safe to load. To use it again, run 'chmod o-w {d}', then delete those files."
        )
    elif writable(d):
        return []
    else:
        open_d = None
    t = per_user_dir()
    bad = refusal(t, make=not dry_run)
    if bad is None:
        _report.emit(
            f"{_report.PREFIX} WARNING: using {KEY}={t} for the schedule cache. {open_d}"
            if open_d
            else f"{_report.PREFIX} NOTE: using {KEY}={t} for the schedule cache because {d} is not writable."
        )
        return [f"{KEY}={stack.hydra_path(t)}"]
    also = f" The default directory {open_d}" if open_d else f" The default directory {d} is not writable."
    fix = f"Remove {t}, or pass {KEY}=<your directory>."
    if dry_run:
        _report.emit(
            f"{_report.PREFIX} WARNING: not using {t} for the schedule cache because it {bad}. Every run will "
            f"recompute the schedule. {fix}{also}"
        )
        return []
    parent = os.path.dirname(t) if os.access(os.path.dirname(t), os.W_OK) else stack.private_tmp()
    tmp = tempfile.mkdtemp(prefix="rfdiffusion1_schedules-", dir=parent)
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    _report.emit(
        f"{_report.PREFIX} WARNING: not using {t} for the schedule cache because it {bad}. This run will recompute "
        f"the schedule in a temporary directory ({tmp}). {fix}{also}"
    )
    return [f"{KEY}={stack.hydra_path(tmp)}"]

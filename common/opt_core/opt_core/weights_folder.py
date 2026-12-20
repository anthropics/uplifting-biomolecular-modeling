# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Helpers for installing and checking a weights folder."""

from __future__ import annotations

import contextlib
import glob
import os
import re
import stat
import sys


def real(path) -> str:
    """Resolve symlinks, raising OSError if a later load could open a different file.

    Don't replace this with os.path.realpath, which lacks these checks.
    """
    os.stat(path := os.fspath(path))  # Also raises on a symlink loop.
    done, left = "/" if os.path.isabs(path) else os.getcwd(), path.split("/")
    allowed = int(path.startswith(("/proc/", "/dev/fd/")))
    while left:
        step = os.path.normpath(os.path.join(done, left.pop(0)))
        if step in ("/proc", "/sys") and (allowed := allowed - 1) < 0:
            raise OSError(
                f"a link on the path {path!r} leads through {step}, so a run could load a different file from the one "
                "checked. Replace the link with a copy"
            )
        # Limit path length with a margin, since a loader may reach the same file by a longer path.
        if len(os.fsencode(step)) > 2048:
            raise OSError(
                f"the links on the path {path!r} are nested too deeply to be verified. Replace the link with a copy"
            )
        if not stat.S_ISLNK(os.lstat(step).st_mode):
            done = step
        else:
            target = os.readlink(step)
            done, left = "/" if os.path.isabs(target) else done, target.split("/") + left
    # Manual resolution can differ from the kernel's, e.g. under /proc/PID/root of another container.
    if not os.path.samefile(done, path):
        raise OSError(
            f"the links on the path {path!r} cannot be checked. Copy the weights to a directory without links"
        )
    return done


def _absolute(path) -> str:
    """Like os.path.abspath, but resolve `..` after a symlink as the OS does."""
    plain, (folder, name) = os.path.abspath(path), os.path.split(path)
    if os.path.realpath(plain) == os.path.realpath(path):
        return plain
    return os.path.normpath(os.path.join(os.path.realpath(folder), name))


def _nearest(path: str) -> str:
    return path if os.path.lexists(path) else _nearest(os.path.dirname(path) or ".")


def can_change(path: str) -> bool:
    """Return whether `real()` rejects the part of `path` that exists."""
    try:
        return not real(_nearest(path))
    except OSError:
        return True


def for_install(prefix: str, folder, names, hub: bool = False) -> str:
    """Create the folder and return its absolute path, or exit with an error."""
    try:
        os.makedirs(folder, exist_ok=True), real(folder)
        folder = _absolute(folder)
        for path in (os.path.join(folder, name) for name in names):
            real(_nearest(os.path.dirname(path) if hub and not os.path.exists(path) else path))
    except OSError as error:
        advice = (
            ". That path is a link. If its target isn't mounted or readable here, fix that. Otherwise delete the link"
        )
        sys.exit(
            f"{prefix} ERROR: {error}"
            + advice * (os.path.islink(name := error.filename or "") and not os.path.exists(name))
        )
    if re.search(r"[\x00-\x1f\x7f-\x9f]", folder):
        sys.exit(f"{prefix} ERROR: the path {folder!r} contains a control character. Rename that directory")
    if code := [
        path
        for pattern in ("*.py", "*.pyc", "*.so", "*/__init__.*")
        for path in glob.glob(os.path.join(glob.escape(folder), pattern))
    ]:
        print(
            f"{prefix} WARNING: {folder} contains code that was not verified, such as {code[0]!r}. Keep it only if "
            "you trust its source",
            file=sys.stderr,
            flush=True,
        )
    return folder


def record_check(path: str, passed: bool) -> None:
    """Mark a file that failed install's check, or clear that mark, so that runs can warn without hashing."""
    with contextlib.suppress(OSError):  # The folder may be read-only.
        (os.rmdir if passed else os.mkdir)(path + ".failed-check")


def warn_of_failed(prefix: str, paths) -> None:
    for path in paths:
        if os.path.isdir(path + ".failed-check"):
            print(
                f"{prefix} WARNING: {path} didn't match the expected checksum during an install. Replace it and run "
                f"'run.sh install --weights DIR'. If it's your own, delete {path}.failed-check to stop this warning",
                file=sys.stderr,
                flush=True,
            )


@contextlib.contextmanager
def download_folder(beside):
    """Yield a temporary directory next to a file. It is removed even on SIGTERM or SIGHUP."""
    import signal, tempfile, threading

    def leave(number, _):
        if not isinstance(sys.exc_info()[1], SystemExit):  # Don't let a second signal interrupt the cleanup.
            sys.exit(128 + number)

    stops = (signal.SIGTERM, signal.SIGHUP) if threading.current_thread() is threading.main_thread() else ()
    with contextlib.ExitStack() as stack:
        for stop in stops:
            if signal.getsignal(stop) is signal.SIG_DFL:
                stack.callback(signal.signal, stop, signal.signal(stop, leave))
        yield stack.enter_context(
            tempfile.TemporaryDirectory(".part", dir=os.path.dirname(beside), ignore_cleanup_errors=True)
        )


def checked_urlretrieve(pins: dict):
    import unittest.mock, urllib.request
    from .gates import sha256_file

    def checked(url, filename, *args, fetch=urllib.request.urlretrieve, **kwargs):
        with download_folder(filename) as scratch:
            new, headers = fetch(url, f"{scratch}/new", *args, **kwargs)
            if any(str(filename).endswith(f"/{name}") and sha256_file(new) != pin for name, pin in pins.items()):
                raise OSError(
                    f"the download from {url} does not match the expected checksum, so it was deleted. Install again. "
                    "If that fails too, the file may have changed on the server"
                )
            if not os.path.exists(filename):
                os.replace(new, filename)
        return filename, headers

    return unittest.mock.patch("urllib.request.urlretrieve", checked)


def checked_download(prefix: str, path: str, sha256: str, call, *args):
    from .gates import sha256_file

    pending = [os.path.abspath(path)]

    def rejected(file) -> bool:
        pending.clear()
        if bad := os.path.isfile(file) and sha256_file(file) != sha256:
            os.replace(file, path + ".part")
            print(
                "\n"  # End any progress bar's line.
                f"{prefix} ERROR: the download does not match the expected checksum, so it was renamed to {path}.part. "
                "Unless it is your own file, delete it and install again. If that fails too, the file may have "
                "changed on the server",
                file=sys.stderr,
                flush=True,
            )
        return bad

    # If the downloader renames a temporary file into place, check that file first.
    # Audit hooks can't be removed, so emptying `pending` turns this one off.
    def before_rename(event, names):
        if event == "os.rename" and os.path.abspath(names[1]) in pending and rejected(names[0]):
            raise OSError("wrong checksum")

    sys.addaudithook(before_rename)
    try:
        return call(*args)
    finally:
        if pending:
            rejected(path)

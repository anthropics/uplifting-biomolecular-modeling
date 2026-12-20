"""Read back a design's outputs and manage its output folder."""

from __future__ import annotations

import contextlib
import fcntl
import filecmp
import json
import os
import re
import shutil
import threading
import time
import weakref
from pathlib import Path
from typing import Dict, List

from .names import DESIGN_PDB, OUTPUTS, RUN_LOG, TRAJECTORY, sha256_file


def files(out_dir: str, names=OUTPUTS) -> Dict[str, dict]:
    out = {}
    for n in names:
        p = os.path.join(out_dir, n)
        out[n] = {
            "present": os.path.isfile(p),
            "sha256": sha256_file(p) if os.path.isfile(p) else None,
            "bytes": os.path.getsize(p) if os.path.isfile(p) else None,
        }
    return out


def trajectory_rows(out_dir: str) -> List[dict]:
    p = os.path.join(out_dir, TRAJECTORY)
    with open(p, "r", encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def complete(fs: Dict[str, dict], names=OUTPUTS) -> List[str]:
    return [n for n in names if not fs.get(n, {}).get("present")]


# Mounts whose locks may hold on one host only.
LOCAL_LOCKS = ",localflock|,local_lock=(all|flock)| - (gpfs|beegfs|fuse)"


def _locked_for_all_hosts(lock) -> bool:
    """Lock the file, and return False if its file system has no locks or keeps them to one host."""
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        mounts = Path("/proc/self/mountinfo").read_text(errors="replace")
    except BlockingIOError:
        raise
    except OSError:
        return False
    device = os.fstat(lock.fileno()).st_dev
    local = rf"^\d+ \d+ {os.major(device)}:{os.minor(device)} .*({LOCAL_LOCKS})"
    return not re.search(local, mounts, re.MULTILINE)


def _mark(marker: Path, lock) -> None:
    """Create a folder, and keep its date fresh while `lock` exists. Raise FileExistsError if another run is doing so."""
    with contextlib.suppress(FileNotFoundError):
        before = marker.stat().st_mtime
        time.sleep(6)
        os.listdir(marker)  # Make a network file system fetch the date again.
        if marker.stat().st_mtime == before:  # That run was killed.
            marker.rmdir()
    marker.mkdir()

    def remove():
        with contextlib.suppress(OSError):
            marker.rmdir()

    held = weakref.finalize(lock, remove)

    def refresh():
        while time.sleep(1) or held.alive:
            with contextlib.suppress(OSError):
                os.utime(marker)

    threading.Thread(target=refresh, daemon=True).start()


def claim(out_dir: str):
    """Return (run_dir, lock), using a new subfolder if out_dir is locked."""
    lock = open(os.path.join(out_dir, ".lock"), "a")
    try:
        if not _locked_for_all_hosts(lock):
            _mark(Path(out_dir, ".in-use"), lock)
    except (BlockingIOError, FileExistsError):
        os.mkdir(out_dir := os.path.join(out_dir, f"run-{time.time_ns()}-{os.getpid()}"))
    except OSError:  # The file system allows no marker either.
        pass
    return out_dir, lock


def keep_earlier(out_dir: str):
    """Back up an earlier design's outputs unless already copied, and return the folder or None."""
    if (design := Path(out_dir, DESIGN_PDB)).is_file() and not any(
        filecmp.cmp(design, copy, shallow=False) for copy in design.parent.glob(f"earlier-*/{DESIGN_PDB}")
    ):
        os.makedirs(kept := os.path.join(out_dir, f"earlier-{time.time_ns()}"))
        for name in {*OUTPUTS, RUN_LOG}:
            if os.path.isfile(path := os.path.join(out_dir, name)):
                shutil.copyfile(path, os.path.join(kept, name), follow_symlinks=False)
                if os.path.islink(path):  # Remove the symlink so this run cannot overwrite its target.
                    os.unlink(path)
        return kept

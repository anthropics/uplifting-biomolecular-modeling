"""Pass large CPU tensor storages between processes through disk files instead of /dev/shm.

By default, PyTorch copies each storage into /dev/shm, and the data loader can hang if it fills up.
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
import tempfile
import threading
import time
from typing import Any, Dict, Optional

TAG = "boltz2-opt"
ENV_WORD = "BOLTZ_OPT_XFER"  # auto | shm | file
ENV_MIN_MIB = "BOLTZ_OPT_XFER_MIN_MIB"
ENV_DIR = "BOLTZ_OPT_XFER_DIR"
WORKDIR_ENV = "BOLTZ_OPT_WORKDIR"
WORDS = ("auto", "shm", "file")
DEFAULT_WORD = "auto"
MIN_BYTES_DEFAULT = 4 << 30  # Default size at which `auto` sends a storage through a file.
SUBDIR = "_xfer"
TMP_PREFIX = "bz2xfer_"
WRITE_CHUNK = 1 << 30  # Linux caps a single write at 0x7ffff000 bytes.
FREE_MARGIN = 64 << 20  # Free space to leave after writing.

_LOCK = threading.Lock()
_STATE: Dict[str, Any] = {
    "installed": False,
    "word": None,
    "min_bytes": MIN_BYTES_DEFAULT,
    "dir": None,
    "orig": None,
    "count": 0,
    "files_written": 0,
    "bytes_written": 0,
    "write_s": 0.0,
    "files_read": 0,
    "bytes_read": 0,
    "read_s": 0.0,
    "delegated": 0,
    "largest_file_bytes": 0,
    "errors": [],
}


class Refused(RuntimeError):
    """Raised when a storage can't be transferred or a setting is invalid."""


def _say(*words) -> None:
    sys.stderr.write(f"[{TAG} xfer] " + " ".join(str(w) for w in words) + "\n")
    sys.stderr.flush()


def word(environ=None) -> str:
    env = os.environ if environ is None else environ
    w = (env.get(ENV_WORD) or DEFAULT_WORD).strip().lower() or DEFAULT_WORD
    if w not in WORDS:
        raise Refused(
            f"invalid {ENV_WORD}={env.get(ENV_WORD)!r}, expected one of {' | '.join(WORDS)} (default: {DEFAULT_WORD})"
        )
    return w


def min_bytes(environ=None) -> int:
    env = os.environ if environ is None else environ
    v = (env.get(ENV_MIN_MIB) or "").strip()
    if not v:
        return MIN_BYTES_DEFAULT
    try:
        return max(0, int(v)) << 20
    except ValueError:
        raise Refused(f"{ENV_MIN_MIB}={v!r} must be an integer (MiB)") from None


def private_dir_refusal(path: str) -> Optional[str]:
    """Return why the per-user temp dir is unusable, or None if usable."""
    uid = os.geteuid()
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    except OSError as e:
        return f"failed to create {path} ({e.strerror or type(e).__name__}). Set {ENV_DIR} to a directory you own"
    try:
        st = os.lstat(path)
    except OSError as e:
        return f"failed to read {path} ({e.strerror or type(e).__name__}). Set {ENV_DIR} to a directory you own"
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        return f"{path} is a symbolic link or not a directory. Remove it, or set {ENV_DIR} to a directory you own"
    if st.st_uid != uid:
        return (
            f"{path} is owned by uid {st.st_uid}, not by this process (uid {uid}). Remove it, or set "
            f"{ENV_DIR} to a directory you own"
        )
    if st.st_mode & 0o022:
        return f"{path} is writable by group or others (mode {st.st_mode & 0o7777:04o}). To fix, run chmod go-w {path}"
    return None


def xfer_dir(environ=None) -> str:
    env = os.environ if environ is None else environ
    d = (env.get(ENV_DIR) or "").strip()
    if d:
        return os.path.abspath(d)
    wd = (env.get(WORKDIR_ENV) or "").strip()
    if wd and os.path.isdir(wd):
        return os.path.join(os.path.abspath(wd), SUBDIR)
    d = os.path.join(tempfile.gettempdir(), f"{TMP_PREFIX}{os.geteuid()}")
    why = private_dir_refusal(d)
    if why is None:
        return os.path.abspath(d)
    private = os.path.abspath(tempfile.mkdtemp(prefix=TMP_PREFIX))
    _say(f"{why}. Falling back to the private directory {private} for this run.")
    return private


def install(environ=None) -> bool:
    """Register the file-based storage reducer on ForkingPickler in this process.

    Children forked afterward inherit it. With BOLTZ_OPT_XFER=shm, nothing is registered and False
    is returned.
    """
    with _LOCK:
        if _STATE["installed"]:
            return _STATE["word"] != "shm"
        w = word(environ)
        _STATE.update(word=w, min_bytes=(0 if w == "file" else min_bytes(environ)), dir=xfer_dir(environ))
        import torch

        # Import to register torch's reducers before we replace the UntypedStorage one.
        import torch.multiprocessing  # noqa: F401
        from multiprocessing.reduction import ForkingPickler
        from torch.multiprocessing import reductions as TR

        _STATE["orig"] = ForkingPickler._extra_reducers.get(torch.UntypedStorage) or TR.reduce_storage
        _STATE["installed"] = True
        if w == "shm":
            return False
        ForkingPickler.register(torch.UntypedStorage, reduce_storage)
        return True


def installed() -> bool:
    return bool(_STATE["installed"]) and _STATE["word"] != "shm"


def describe() -> Dict[str, Any]:
    return {
        "word": _STATE["word"] or None,
        "min_mib": (_STATE["min_bytes"] >> 20) if _STATE["word"] else None,
        "dir": _STATE["dir"],
        "installed": installed(),
    }


def goes_by_file(nbytes: int, device_type: str = "cpu") -> bool:
    if not installed() or device_type != "cpu" or int(nbytes) <= 0:
        return False
    return _STATE["word"] == "file" or int(nbytes) >= int(_STATE["min_bytes"])


def reduce_storage(storage):
    """Pickle a storage through a file if `goes_by_file` allows, else use torch's reducer."""
    nbytes = int(storage.nbytes())
    if not goes_by_file(nbytes, storage.device.type):
        try:
            reduced = _STATE["orig"](storage)
        except RuntimeError:
            # If the /dev/shm transfer fails, for example when it is full, use a file for CPU storages.
            if storage.device.type != "cpu":
                raise
        else:
            with _LOCK:
                _STATE["delegated"] += 1
            return reduced
    path = _write_file(storage, nbytes)
    return (rebuild_storage_file, (path, nbytes))


def _written_path() -> str:
    d = _STATE["dir"] or xfer_dir()
    os.makedirs(d, exist_ok=True)
    with _LOCK:
        _STATE["count"] += 1
        n = _STATE["count"]
    return os.path.join(d, f"st_{os.getpid()}_{n}_{os.urandom(4).hex()}.bin")


def _write_file(storage, nbytes: int) -> str:
    """Write the storage's bytes to a new file and return its path."""
    import torch

    path = _written_path()
    d = os.path.dirname(path)
    try:
        free = shutil.disk_usage(d).free
    except OSError:
        free = None
    if free is not None and free < nbytes + FREE_MARGIN:
        msg = (
            f"cannot transfer the featurized data: {d} has {free / 2**30:.2f} GiB free, {nbytes / 2**30:.2f} GiB "
            f"needed. Set {ENV_DIR} to a directory on a disk with enough space, or set {ENV_WORD}=shm to use "
            "torch's /dev/shm transport."
        )
        with _LOCK:
            _STATE["errors"].append(msg)
        _say(msg)
        raise Refused(f"[{TAG} xfer] {msg}")
    view = torch.empty(0, dtype=torch.uint8)
    view.set_(storage)
    mv = memoryview(view.numpy()).cast("B")
    t0 = time.perf_counter()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        off = 0
        while off < nbytes:
            n = os.write(fd, mv[off : off + WRITE_CHUNK])
            if n <= 0:
                raise OSError(f"write returned {n} at offset {off} of {nbytes}")
            off += n
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except (AttributeError, OSError):
            pass
    except BaseException:
        os.close(fd)
        fd = None
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    finally:
        if fd is not None:
            os.close(fd)
        del mv, view
    dt = time.perf_counter() - t0
    with _LOCK:
        _STATE["files_written"] += 1
        _STATE["bytes_written"] += nbytes
        _STATE["write_s"] += dt
        _STATE["largest_file_bytes"] = max(_STATE["largest_file_bytes"], nbytes)
    return path


def rebuild_storage_file(path: str, nbytes: int):
    """Map the file privately as a storage and unlink it."""
    import torch

    t0 = time.perf_counter()
    if not os.path.isfile(path):
        raise Refused(
            f"[{TAG} xfer] transfer file {path} ({nbytes} bytes) not found in the receiving process. See the sending "
            "process's messages for the cause."
        )
    got = os.path.getsize(path)
    if got != int(nbytes):
        raise Refused(f"[{TAG} xfer] {path}: expected {nbytes} bytes, got {got}. The transfer file is incomplete.")
    storage = (
        torch.UntypedStorage.from_file(path, shared=False, nbytes=int(nbytes))
        if int(nbytes) > 0
        else torch.UntypedStorage(0)
    )
    try:
        os.unlink(path)
    except OSError:
        pass
    with _LOCK:
        _STATE["files_read"] += 1
        _STATE["bytes_read"] += int(nbytes)
        _STATE["read_s"] += time.perf_counter() - t0
    return storage


def stats() -> Dict[str, Any]:
    with _LOCK:
        st = dict(_STATE)
    return {
        "word": st["word"],
        "min_mib": (st["min_bytes"] >> 20) if st["word"] else None,
        "dir": st["dir"],
        "installed": bool(st["installed"]) and st["word"] != "shm",
        "files_written": st["files_written"],
        "bytes_written": st["bytes_written"],
        "gib_written": round(st["bytes_written"] / 2**30, 3),
        "write_s": round(st["write_s"], 2),
        "files_read": st["files_read"],
        "bytes_read": st["bytes_read"],
        "gib_read": round(st["bytes_read"] / 2**30, 3),
        "read_s": round(st["read_s"], 2),
        "largest_file_gib": round(st["largest_file_bytes"] / 2**30, 3),
        "delegated": st["delegated"],
        "errors": list(st["errors"]),
    }


def cleanup() -> Optional[str]:
    """Remove the default transfer directory and return its path, or return None.

    Call at exit, after the helper process has been told to stop.
    """
    d = _STATE["dir"]
    if not d or (os.environ.get(ENV_DIR) or "").strip():
        return None
    if os.path.basename(d) != SUBDIR and not os.path.basename(d).startswith(TMP_PREFIX):
        return None
    shutil.rmtree(d, ignore_errors=True)
    return d


def reset_for_tests() -> None:
    with _LOCK:
        orig = _STATE["orig"]
        if _STATE["installed"] and orig is not None:
            try:
                import torch
                from multiprocessing.reduction import ForkingPickler

                ForkingPickler.register(torch.UntypedStorage, orig)
            except Exception:  # noqa: BLE001
                pass
        _STATE.update(
            installed=False,
            word=None,
            min_bytes=MIN_BYTES_DEFAULT,
            dir=None,
            orig=None,
            count=0,
            files_written=0,
            bytes_written=0,
            write_s=0.0,
            files_read=0,
            bytes_read=0,
            read_s=0.0,
            delegated=0,
            largest_file_bytes=0,
            errors=[],
        )

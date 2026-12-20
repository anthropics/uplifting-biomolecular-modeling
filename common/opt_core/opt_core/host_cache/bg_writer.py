"""Write per-item output files in background workers while the GPU computes the next item.

Callers may reuse their buffers once `submit()` returns. `join()` waits for all writes and raises if
any failed.
"""

from __future__ import annotations

import atexit
import itertools
import os
import pickle
import sys
import threading
import weakref
from typing import Any, Callable, Optional

MODES = ("off", "thread", "fork", "spawn")
UNJOINED_LINE = (
    "[opt_core.host_cache] BG-WRITER NOT JOINED name={name} mode={mode} pending={pending} "
    "submitted={submitted} written={written} failed={failed}"
)
EXIT_UNJOINED_LOSS = 70  # Exit status when an unjoined writer lost a write.
GUARD_TIMEOUT_S = 120.0  # Per-write timeout in `_guard`, after which the write counts as failed.

_LIVE = weakref.WeakSet()


class BackgroundWriterError(RuntimeError):
    def __init__(self, message: str, census: dict):
        super().__init__(message)
        self.census = census


def _call_pickled(payload: bytes) -> None:
    fn, args, kwargs = pickle.loads(payload)
    fn(*args, **kwargs)


_TMP_SEQ = itertools.count()


def _write_bytes(path: str, data: bytes, makedirs: bool, seq: int) -> None:
    """Write `data` atomically via a unique temporary file and `os.replace`."""
    if makedirs:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.part{os.getpid()}.{seq}"
    with open(tmp, "wb") as fh:
        fh.write(data)
    os.replace(tmp, path)


class BackgroundWriter:
    """Run per-item writes inline or in a thread or process pool."""

    def __init__(
        self,
        mode: str = "off",
        workers: int = 1,
        *,
        name: str = "bg_writer",
        max_pending: int = 512,
        on_unjoined: Optional[Callable[[dict], None]] = None,
    ):
        if mode not in MODES:
            raise ValueError(f"unknown bg_writer mode {mode!r} (expected {'|'.join(MODES)})")
        self.mode = mode
        self.workers = max(int(workers), 1) if mode != "off" else 0
        self.name = name
        self.max_pending = max(int(max_pending), 2)
        self.on_unjoined = on_unjoined
        self._pool = None
        self._pending = []
        self._lock = threading.Lock()
        self._submitted = 0
        self._written = 0
        self._failed = 0
        self._errors = []
        self._joined = False
        self._guarded = False

    def submit(self, fn: Callable[..., Any], *args, label: Optional[str] = None, **kwargs) -> None:
        if self._joined:
            raise RuntimeError(f"bg_writer {self.name!r}: submit after join")
        label = str(label if label is not None else (args[0] if args else getattr(fn, "__name__", "write")))
        with self._lock:
            seq = self._submitted
            self._submitted += 1
        if self.mode == "off":
            try:
                fn(*args, **kwargs)
            except Exception as e:
                self._record_failure(seq, label, e)
                raise
            with self._lock:
                self._written += 1
            return
        try:
            payload = pickle.dumps((fn, args, kwargs), protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as e:
            with self._lock:
                self._submitted -= 1
            raise TypeError(
                f"bg_writer {self.name!r}: cannot snapshot the arguments of write #{seq} "
                f"{label}: {type(e).__name__}: {e}"
            ) from e
        pool = self._ensure_pool()
        if self.mode == "thread":
            handle = pool.submit(_call_pickled, payload)
        else:
            handle = pool.apply_async(_call_pickled, (payload,))
        self._pending.append((seq, label, handle))
        if len(self._pending) >= self.max_pending:
            half = len(self._pending) // 2
            self._drain(self._pending[:half])
            self._pending = self._pending[half:]

    def write_bytes(self, path: str, data: bytes, *, makedirs: bool = False) -> None:
        if not isinstance(data, (bytes, bytearray)):
            raise TypeError("write_bytes expects bytes. Convert text with data.encode() first.")
        self.submit(_write_bytes, str(path), bytes(data), bool(makedirs), next(_TMP_SEQ), label=str(path))

    def join(self) -> dict:
        if not self._joined:
            try:
                self._drain(self._pending)
                self._pending = []
            finally:
                self._close_pool()
                self._joined = True
        census = self.census()
        if self._errors:
            seq, label, reason = self._errors[0]
            raise BackgroundWriterError(
                f"bg_writer {self.name!r}: {len(self._errors)} of {census['submitted']} writes failed; "
                f"first: #{seq} {label}: {reason}",
                census,
            )
        return census

    close = join

    def census(self) -> dict:
        with self._lock:
            return {
                "name": self.name,
                "mode": self.mode,
                "workers": self.workers,
                "submitted": self._submitted,
                "written": self._written,
                "failed": self._failed,
                "pending": len(self._pending),
                "complete": self._joined and self._failed == 0 and self._written == self._submitted,
                "errors": [f"#{s} {l}: {r}" for s, l, r in self._errors],
            }

    def fields(self) -> dict:
        c = self.census()
        return {"bg_writer": f"{c['mode']}:{c['workers']}", "bg_written": f"{c['written']}/{c['submitted']}"}

    def __enter__(self) -> "BackgroundWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is None:
            self.join()
            return False
        try:  # Drain writes, then let the caller's exception propagate.
            self.join()
        except BackgroundWriterError:
            pass
        return False

    def __del__(self):
        try:
            if self._pending and not self._joined and not self._guarded:
                self._guard()
        except Exception:
            pass

    def _ensure_pool(self):
        if self._pool is None:
            # Flush so forked workers don't repeat buffered output.
            sys.stdout.flush()
            sys.stderr.flush()
            if self.mode == "thread":
                from concurrent.futures import ThreadPoolExecutor

                self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix=self.name)
            else:
                import multiprocessing as mp

                self._pool = mp.get_context(self.mode).Pool(self.workers)
            _LIVE.add(self)
            # Register after creating the pool so that atexit, which is LIFO, runs the guard before pool finalizers.
            _register_exit_guard()
        return self._pool

    def _drain(self, entries, timeout: Optional[float] = None) -> None:
        for seq, label, handle in entries:
            try:
                handle.result(timeout=timeout) if self.mode == "thread" else handle.get(timeout=timeout)
            except Exception as e:
                self._record_failure(seq, label, e)
            else:
                with self._lock:
                    self._written += 1

    def _record_failure(self, seq: int, label: str, e: BaseException) -> None:
        with self._lock:
            self._failed += 1
            self._errors.append((seq, label, f"{type(e).__name__}: {e}"))

    def _close_pool(self) -> None:
        pool, self._pool = self._pool, None
        if pool is None:
            return
        if self.mode == "thread":
            pool.shutdown(wait=True)
        else:
            pool.close()
            pool.join()

    def _guard(self) -> dict:
        self._guarded = True
        c0 = self.census()
        try:
            self._drain(self._pending, timeout=GUARD_TIMEOUT_S)
            self._pending = []
            self._close_pool()
        except Exception as e:
            for seq, label, _ in self._pending:
                self._record_failure(seq, label, e)
            self._pending = []
        self._joined = True
        c = dict(self.census(), pending=c0["pending"])
        if self.on_unjoined is not None:
            self.on_unjoined(c)
        else:
            print(UNJOINED_LINE.format(**c), file=sys.stderr, flush=True)
        return c


_GUARD_REGISTERED = False


def _register_exit_guard() -> None:
    global _GUARD_REGISTERED
    if not _GUARD_REGISTERED:
        atexit.register(_exit_guard)
        _GUARD_REGISTERED = True


def _exit_guard() -> None:
    lost = 0
    for w in list(_LIVE):
        if w._pending and not w._joined and not w._guarded:
            lost += w._guard()["failed"]
    if lost:
        sys.stderr.flush()
        os._exit(EXIT_UNJOINED_LOSS)

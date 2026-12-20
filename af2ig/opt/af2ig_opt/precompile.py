"""Precompile the model for the first input length, then for the rest in the background.

Each design waits only for its own length to compile.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

IMPL = "streaming_precompile"


def host_cpus() -> int:
    """Return the usable CPU count, honoring cgroup quotas."""
    import math as _math, os as _os

    try:
        n = max(1, len(_os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        n = max(1, _os.cpu_count() or 1)
    for path, form in (("/sys/fs/cgroup/cpu.max", "v2"), ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "v1")):
        try:
            txt = open(path).read().split()
            if form == "v2" and txt and txt[0] != "max":
                n = min(n, max(1, _math.ceil(int(txt[0]) / int(txt[1]))))
            elif form == "v1" and txt and int(txt[0]) > 0:
                period = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read().split()[0])
                n = min(n, max(1, _math.ceil(int(txt[0]) / period)))
            break
        except (OSError, ValueError, IndexError, ZeroDivisionError):
            continue
    return n


HOLD_TIMEOUT_S = 120.0  # Maximum time that background compiles wait for Streaming.release().


def background_threads(requested: int, cpus: Optional[int] = None) -> int:
    """Cap the requested thread count to leave a few CPUs for inference."""
    cpus = int(cpus if cpus is not None else host_cpus())
    return max(1, min(int(requested or 1), max(1, cpus - 3)))


class Streaming:
    def __init__(self, prepare: Callable[[Tuple[Any, Any]], Any], threads: int = 1):
        self.prepare = prepare
        self.threads = max(1, int(threads or 1))
        self.t0 = None
        self.order: List[Any] = []
        self.futures: Dict[Any, Future] = {}
        self.ready_at: Dict[Any, float] = {}
        self.began_at: Dict[Any, float] = {}
        self._ready: List[tuple] = []
        self._lock = threading.Lock()
        self._pool: Optional[ThreadPoolExecutor] = None
        self._first_done = threading.Event()
        self._rest: List[Tuple[Any, Any]] = []
        self._feeder: Optional[threading.Thread] = None
        self._closed = False
        self._released = threading.Event()
        self.hold_s = None

    def start(self, items: Sequence[Tuple[Any, Any]]) -> None:
        seen, todo = set(), []
        for key, payload in items:
            if key in seen:
                continue
            seen.add(key)
            todo.append((key, payload))
        self.t0 = time.time()
        self.order = [todo[0][0]] if todo else []
        if not todo:
            self._first_done.set()
            self._closed = True
            return
        self._pool = ThreadPoolExecutor(max_workers=self.threads, thread_name_prefix="precompile")
        first = todo[0]
        self.futures[first[0]] = self._submit(first, first_alone=True)
        self._feeder = threading.Thread(target=self._feed_rest, name="precompile-feeder", daemon=True)
        self._feeder.start()
        self.add_rest(todo[1:])

    def add_rest(self, items: Sequence[Tuple[Any, Any]]) -> None:
        """Queue more (key, payload) items for background compilation."""
        with self._lock:
            for key, payload in items:
                if key in self.futures:
                    continue
                self.futures[key] = Future()
                self.order.append(key)
                self._rest.append((key, payload))

    def close(self) -> None:
        with self._lock:
            self._closed = True

    def _submit(self, item, first_alone=False) -> Future:
        key = item[0]
        self.began_at[key] = time.time() - self.t0
        fut = self._pool.submit(self._run, item)
        return fut

    def _run(self, item):
        key = item[0]
        t = time.time()
        try:
            res = self.prepare(item)
            exc = None
        except BaseException as e:
            res, exc = None, e
        dt = time.time() - t
        with self._lock:
            self.ready_at[key] = time.time() - self.t0
            self._ready.append((key, dt, res, exc))
        if key == self.order[0]:
            self._first_done.set()
        if exc is not None:
            raise exc
        return res

    def release(self) -> None:
        """Let background compiles start.

        Call this after the first design is written.
        """
        self._released.set()

    def _feed_rest(self):
        self._first_done.wait()
        t_hold = time.time()
        self._released.wait(HOLD_TIMEOUT_S)
        self.hold_s = time.time() - t_hold
        fed = 0
        while True:
            with self._lock:
                pending = self._rest[fed:]
                closed = self._closed
            if not pending:
                if closed:
                    return
                time.sleep(0.05)
                continue
            for item in pending:
                key = item[0]
                placeholder = self.futures[key]
                real = self._submit(item)

                def _relay(f, ph=placeholder):
                    try:
                        ph.set_result(f.result())
                    except BaseException as e:
                        ph.set_exception(e)

                real.add_done_callback(_relay)
                fed += 1

    def __contains__(self, key) -> bool:
        return key in self.futures

    def wait(self, key, timeout: Optional[float] = None):
        """Block until `key` is ready and return (result, seconds waited)."""
        fut = self.futures.get(key)
        if fut is None:
            return None, 0.0
        t = time.time()
        res = fut.result(timeout=timeout)
        return res, time.time() - t

    def drain(self) -> List[tuple]:
        with self._lock:
            out, self._ready = self._ready, []
        return out

    def finish(self, timeout: Optional[float] = None) -> dict:
        """Wait for all compiles to finish and return a summary with failed keys."""
        self.close()
        self.release()
        if self._feeder is not None:
            self._feeder.join(timeout)
        failed = []
        for key in self.order:
            fut = self.futures.get(key)
            try:
                if fut is not None:
                    fut.result(timeout=timeout)
            except BaseException as e:
                failed.append((key, repr(e)))
        if self._pool is not None:
            self._pool.shutdown(wait=True)
        ra = [self.ready_at.get(k) for k in self.order if k in self.ready_at]
        return {
            "impl": IMPL,
            "n": len(self.order),
            "threads": self.threads,
            "order": list(self.order),
            "first": (self.order[0] if self.order else None),
            "dt_first": (self.ready_at.get(self.order[0]) if self.order else None),
            "dt_all": (max(ra) if ra else None),
            "failed": failed,
            "began_at": {k: round(v, 3) for k, v in self.began_at.items()},
            "ready_at": {k: round(v, 3) for k, v in self.ready_at.items()},
            "hold_s": self.hold_s,
        }

"""Prefetch inputs and write outputs on background threads to overlap host work with the GPU."""

from __future__ import annotations

import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Callable, Dict, List, Optional, Sequence, Tuple

IMPL = "thread_lookahead"


class Prefetcher:
    """Featurize upcoming inputs on worker threads, at most `depth` ahead of the loop."""

    def __init__(
        self,
        prepare: Callable,
        order: Sequence,
        depth: int = 1,
        skip: Optional[Callable[[object], bool]] = None,
        workers: int = 1,
        info: Optional[dict] = None,
    ):
        if depth < 1:
            raise ValueError("prefetch depth must be >= 1")
        self.prepare, self.order, self.depth = prepare, list(order), int(depth)
        self.skip = skip or (lambda item: False)
        self.workers = max(1, int(workers))
        self.pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="af2ig_prefetch")
        self.futures: Dict[int, Future] = {}
        self.next_submit = 0
        self.pos = 0
        self.lock = threading.Lock()
        self.info = dict(info or {})
        self.stats = {
            "impl": IMPL, "depth": self.depth, "workers": self.workers, "queued": 0, "taken": 0, "ready": 0,
            "waited": 0, "skipped": 0, "unscheduled": 0, "errors": 0, "wait_s": 0.0, "work_s": 0.0,
        }
        self._fill()

    def _work(self, item):
        t = time.time()
        try:
            if self.skip(item):
                return ("skipped", None, 0.0)
            return ("ok", self.prepare(item), time.time() - t)
        except BaseException as e:  # Re-raised in take().
            return ("error", e, time.time() - t)

    def _fill(self):
        with self.lock:
            self.next_submit = max(self.next_submit, self.pos)
            while self.next_submit < len(self.order) and self.next_submit < self.pos + self.depth:
                i = self.next_submit
                self.futures[i] = self.pool.submit(self._work, self.order[i])
                self.next_submit += 1
                self.stats["queued"] += 1

    def take(self, item) -> Tuple[Optional[object], float]:
        """Return (prepared, waited_s) for `item`, blocking until it is ready.

        `prepared` is None for skipped or unscheduled items.
        """
        with self.lock:
            i = self.pos
            if i >= len(self.order) or self.order[i] != item:
                try:
                    i = self.order.index(item, self.pos)
                except ValueError:
                    self.stats["unscheduled"] += 1
                    return None, 0.0
            self.pos = i + 1
            fut = self.futures.pop(i, None)
        self._fill()
        if fut is None:
            with self.lock:
                self.stats["unscheduled"] += 1
            return None, 0.0
        t = time.time()
        ready = fut.done()
        status, payload, work_s = fut.result()
        waited = time.time() - t
        with self.lock:
            self.stats["work_s"] += work_s
            self.stats["wait_s"] += waited
            if status == "skipped":
                self.stats["skipped"] += 1
                return None, waited
            self.stats["taken"] += 1
            self.stats["ready" if ready else "waited"] += 1
            if status == "error":
                self.stats["errors"] += 1
        if status == "error":
            raise payload
        return payload, waited

    def census(self) -> dict:
        with self.lock:
            c = dict(self.stats)
        c["wait_s"], c["work_s"] = round(c["wait_s"], 3), round(c["work_s"], 3)
        c["overlap_s"] = round(max(0.0, c["work_s"] - c["wait_s"]), 3)  # Worker time hidden behind the GPU.
        c.update(self.info)
        return c

    def close(self) -> dict:
        for f in list(self.futures.values()):
            f.cancel()
        self.pool.shutdown(wait=True)
        c = self.census()
        c["state"] = "on"
        return c


class OutputWriter:
    """Run each design's output step on one writer thread, in submission order."""

    def __init__(self, depth: int = 1, on_error: Optional[Callable] = None):
        self.depth = max(1, int(depth))
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="af2ig_writer")
        self.slots = threading.Semaphore(self.depth + 1)
        self.on_error = on_error or (lambda tag, exc: None)
        self.futures: List[Future] = []
        self.tags: set = set()
        self.lock = threading.Lock()
        self.stats = {
            "impl": "thread_writer",
            "depth": self.depth,
            "jobs": 0,
            "errors": 0,
            "busy_s": 0.0,
            "lag_s": 0.0,
            "blocked_s": 0.0,
            "max_pending": 0,
        }

    def submit(self, tag, fn: Callable, always: Optional[Callable] = None) -> None:
        t = time.time()
        self.slots.acquire()
        blocked = time.time() - t
        t_sub = time.time()

        def job():
            t0 = time.time()
            try:
                fn()
            except BaseException as e:
                with self.lock:
                    self.stats["errors"] += 1
                try:
                    self.on_error(tag, e)
                except Exception:
                    pass
            finally:
                try:
                    if always is not None:
                        always()
                finally:
                    with self.lock:
                        self.stats["busy_s"] += time.time() - t0
                        self.stats["lag_s"] += t0 - t_sub
                    self.slots.release()

        with self.lock:
            self.tags.add(tag)
            self.stats["jobs"] += 1
            self.stats["blocked_s"] += blocked
            pending = sum(1 for f in self.futures if not f.done()) + 1
            self.stats["max_pending"] = max(self.stats["max_pending"], pending)
            self.futures.append(self.pool.submit(job))

    def submitted(self, tag) -> bool:
        with self.lock:
            return tag in self.tags

    def drain(self) -> None:
        for f in list(self.futures):
            f.result()

    def census(self) -> dict:
        with self.lock:
            c = dict(self.stats)
        for k in ("busy_s", "lag_s", "blocked_s"):
            c[k] = round(c[k], 3)
        return c

    def close(self) -> dict:
        self.drain()
        self.pool.shutdown(wait=True)
        c = self.census()
        c["state"] = "on"
        return c


def writer_line(census: Optional[dict], tag: str = "af2ig-opt") -> str:
    if not census:
        return f"[{tag}] LEVER name=L16 state=off reason=not_requested flag=-overlap_output"
    c = census
    return (
        f"[{tag}] LEVER name=L16 state=on impl=thread_writer origin=kit flag=-overlap_output depth={c.get('depth')} "
        f"jobs={c.get('jobs')} errors={c.get('errors')} busy_s={c.get('busy_s')} lag_s={c.get('lag_s')} "
        f"blocked_s={c.get('blocked_s')} max_pending={c.get('max_pending')}"
    )


def line(census: Optional[dict], depth: int = 0, tag: str = "af2ig-opt") -> str:
    if not census:
        return f"[{tag}] LEVER name=L15 state=off reason=not_requested flag=-prefetch"
    c = census
    return (
        f"[{tag}] LEVER name=L15 state=on impl={IMPL} origin=kit flag=-prefetch depth={c.get('depth')} "
        f"workers={c.get('workers')} offdevice={c.get('offdevice')} queued={c.get('queued')} taken={c.get('taken')} "
        f"ready={c.get('ready')} waited={c.get('waited')} skipped={c.get('skipped')} errors={c.get('errors')} "
        f"wait_s={c.get('wait_s')} work_s={c.get('work_s')} overlap_s={c.get('overlap_s')}"
    )

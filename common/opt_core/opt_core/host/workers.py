"""Build upcoming items on background workers and deliver them in input order.

With `workers > 1`, builds run concurrently, so `build` should use its own RNG, seeded from the
item, instead of a global one.
"""

from __future__ import annotations

import collections
import pickle
import time
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Deque, Iterable, Iterator, Optional, Tuple

from .. import report
from .events import HostEvent, HostRefused

LEVER = "host.workers"
EXECUTORS = ("thread", "process")


class WorkerError(RuntimeError):
    """Raised when `build(item)` fails."""

    def __init__(self, index: int, item: Any, cause: BaseException) -> None:
        self.index, self.item = index, item
        super().__init__(f"HOST {LEVER} build failed for item #{index}: {cause!r}")


@dataclass
class Record:
    index: int
    item: Any
    value: Any = None
    error: Optional[BaseException] = None
    build_s: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None


def _timed_build(build: Callable[[Any], Any], item: Any) -> Tuple[Any, float]:
    t0 = time.perf_counter()
    value = build(item)
    return value, time.perf_counter() - t0


class Prefetcher:
    def __init__(
        self,
        build: Callable[[Any], Any],
        items: Iterable[Any],
        *,
        workers: int = 1,
        depth: int = 2,
        executor: str = "thread",
        name: str = "featurise",
    ) -> None:
        if workers < 1 or depth < 1:
            raise ValueError("workers and depth must be >= 1")
        if executor not in EXECUTORS:
            raise ValueError(f"executor must be one of {EXECUTORS}")
        self.build, self.name = build, str(name)
        self.workers, self.depth, self.executor = int(workers), int(depth), executor
        self._total = len(items) if hasattr(items, "__len__") else None  # Used by `close` to count unsubmitted items.
        self._items = iter(items)
        self._next_index = 0
        self._exhausted = False
        self._inflight: Deque[Tuple[int, Any, Future]] = collections.deque()
        self._closed = False
        self._iter_form: Optional[str] = None
        self._t = {
            "submitted": 0,
            "produced": 0,
            "consumed": 0,
            "failed": 0,
            "cancelled": 0,
            "discarded": 0,
            "unsubmitted": 0,
            "build_s": 0.0,
            "wait_s": 0.0,
        }
        if executor == "process":
            try:
                pickle.dumps(build)
            except Exception as exc:  # noqa: BLE001
                raise HostRefused(LEVER, "unpicklable", what="build", error=type(exc).__name__) from exc
            self._pool = ProcessPoolExecutor(max_workers=self.workers)
        else:
            self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix=f"opt-core-{self.name}")
        self._fill()

    def _fill(self) -> None:
        """Submit items until `depth` are in flight."""
        while not self._exhausted and not self._closed and len(self._inflight) < self.depth:
            try:
                item = next(self._items)
            except StopIteration:
                self._exhausted = True
                break
            idx = self._next_index
            self._next_index += 1
            fut = None
            if self.executor == "process":
                try:
                    pickle.dumps(item)
                except Exception as exc:  # noqa: BLE001  # Mark this item as failed if it cannot be pickled.
                    fut = Future()
                    refusal = HostRefused(LEVER, "unpicklable", what=f"item#{idx}", error=type(exc).__name__)
                    refusal.__cause__ = exc
                    fut.set_exception(refusal)
            if fut is None:
                fut = self._pool.submit(_timed_build, self.build, item)
            self._inflight.append((idx, item, fut))
            self._t["submitted"] += 1

    def _take(self) -> Optional[Record]:
        if self._closed or not self._inflight:
            return None
        idx, item, fut = self._inflight.popleft()
        t0 = time.perf_counter()
        try:
            value, build_s = fut.result()
            err = None
        except Exception as exc:  # noqa: BLE001
            value, build_s, err = None, 0.0, exc
        self._t["wait_s"] += time.perf_counter() - t0
        if err is None:
            self._t["produced"] += 1
            self._t["build_s"] += build_s
        else:
            self._t["failed"] += 1
        self._fill()
        return Record(idx, item, value, err, build_s)

    def __iter__(self) -> Iterator[Tuple[Any, Any]]:
        self._choose("iter")
        return self._values()

    def _values(self) -> Iterator[Tuple[Any, Any]]:
        while True:
            rec = self._take()
            if rec is None:
                return
            if rec.error is not None:
                self.close()
                raise WorkerError(rec.index, rec.item, rec.error) from rec.error
            self._t["consumed"] += 1
            yield rec.item, rec.value

    def records(self) -> Iterator[Record]:
        self._choose("records")
        return self._records()

    def _records(self) -> Iterator[Record]:
        while True:
            rec = self._take()
            if rec is None:
                return
            if rec.error is None:
                self._t["consumed"] += 1
            yield rec

    def _choose(self, form: str) -> None:
        if self._iter_form not in (None, form):
            raise RuntimeError("cannot use both __iter__ and records() on the same Prefetcher")
        self._iter_form = form

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for _, _, fut in self._inflight:
            if fut.cancel():
                self._t["cancelled"] += 1
        for _, _, fut in self._inflight:  # Wait for running builds. A build that never returns blocks here.
            if not fut.cancelled():
                try:
                    fut.result()
                    self._t["produced"] += 1
                    self._t["discarded"] += 1  # Built but never delivered.
                except Exception:  # noqa: BLE001
                    self._t["failed"] += 1
        self._inflight.clear()
        if not self._exhausted:
            self._t["unsubmitted"] = (self._total - self._next_index) if self._total is not None else "unknown"
            self._exhausted = True
        self._pool.shutdown(wait=True)

    def __enter__(self) -> "Prefetcher":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def evidence(self) -> dict:
        return {
            "lever": LEVER,
            "pool": self.name,
            "workers": self.workers,
            "depth": self.depth,
            "executor": self.executor,
        }

    def active_line(self, tag: str, name: str = "F6.item_ordering_prefetch", origin: str = "core") -> str:
        """Return the log line reporting that this optimization is active."""
        ev = self.evidence()
        return HostEvent(LEVER, "ACTIVE", "", {k: v for k, v in ev.items() if k != "lever"}).lever_line(
            tag, name, origin
        )

    def tally(self) -> dict:
        out = dict(self._t)
        out["name"] = self.name
        out["build_s"] = round(out["build_s"], 3)
        out["wait_s"] = round(out["wait_s"], 3)
        return out

    def tally_line(self, tag: str) -> str:
        t = self.tally()
        fields = collections.OrderedDict(
            (k, t[k])
            for k in (
                "name", "submitted", "produced", "consumed", "failed", "cancelled", "discarded",
                "unsubmitted", "build_s", "wait_s",
            )
        )
        return HostEvent(LEVER, "TALLY", "", fields).line(tag)

    def register_exit_tally(self, tag: str) -> bool:
        return report.register_exit_tally(tag + ":" + LEVER + ":" + self.name, lambda: self.tally_line(tag))

"""Write device outputs on background threads while the next forward pass runs."""

from __future__ import annotations

import operator
import queue
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

_STOP = object()


def _slot_key(slot):
    """Return a key comparing integer and string slots by value, other slots by identity."""
    if isinstance(slot, str):
        return ("s", slot)
    if hasattr(slot, "__index__") and not isinstance(slot, (bytes, bytearray)):
        return ("i", operator.index(slot))
    return ("o", id(slot))


def _same_slot(a, b) -> bool:
    return _slot_key(a) == _slot_key(b)


class D2HWriter:
    """Run `write_fn` on background threads and deliver its result rows in submission order.

    `pool.pinned(slot)` must block until the output is computed and copied to the host.
    """

    def __init__(
        self,
        pool,
        write_fn: Callable[[object, object, object], dict],
        threads: int = 1,
        depth: Optional[int] = None,
        on_row: Optional[Callable[[dict], None]] = None,
        name: str = "hostio-writer",
    ):
        if int(threads) < 1:
            raise ValueError("threads must be >= 1, got {t}".format(t=threads))
        self.pool, self.write_fn, self.on_row = pool, write_fn, on_row
        self.n_threads = int(threads)
        self.depth = None if depth is None else int(depth)
        self._q = queue.Queue()
        self._cv = threading.Condition()  # Never held while `on_row` runs.
        self._emit_cv = threading.Condition(threading.Lock())
        self._emit_next = 0
        self._emit_tickets = 0
        self._finalised = False
        self._in_flight = {}  # type: Dict[int, Tuple[object, object]]   seq -> (slot, item_id)
        self._done = {}  # type: Dict[int, dict]     seq -> row, waiting for in-order delivery
        self._rows = []  # type: List[dict]          delivered, submission order
        self._failed = []  # type: List[dict]
        self._next_seq = 0
        self._next_emit = 0
        self._closed = False
        self._stats = {
            "submitted": 0,
            "written": 0,
            "failed": 0,
            "on_row_failed": 0,
            "release_failed": 0,
            "late": 0,
            "blocked_s": 0.0,
            "wait_s": 0.0,
            "host_s": 0.0,
            "max_in_flight": 0,
        }
        self._threads = [
            threading.Thread(target=self._loop, name="{n}-{i}".format(n=name, i=i), daemon=True)
            for i in range(self.n_threads)
        ]
        for t in self._threads:
            t.start()

    def submit(self, item_id, slot, meta=None) -> int:
        """Queue an item whose copy into `slot` has started."""
        with self._cv:
            if self._closed:
                raise RuntimeError("submit after close")
            t0 = time.perf_counter()
            while self.depth is not None and len(self._in_flight) >= self.depth:
                self._cv.wait()
            self._stats["blocked_s"] += time.perf_counter() - t0
            seq = self._next_seq
            self._next_seq += 1
            self._in_flight[seq] = (slot, item_id)
            self._stats["submitted"] += 1
            self._stats["max_in_flight"] = max(self._stats["max_in_flight"], len(self._in_flight))
        self._q.put((seq, item_id, slot, meta))
        return seq

    def wait_for(self, slot) -> None:
        """Block until no in-flight item holds `slot`."""
        with self._cv:
            t0 = time.perf_counter()
            while any(_same_slot(s, slot) for s, _ in self._in_flight.values()):
                self._cv.wait()
            self._stats["blocked_s"] += time.perf_counter() - t0

    def in_flight(self) -> int:
        with self._cv:
            return len(self._in_flight)

    def close(self, timeout: Optional[float] = None) -> dict:
        """Drain all items, stop the threads, and return the results."""
        with self._cv:
            already = self._closed
            self._closed = True
        if not already:
            for _ in self._threads:
                self._q.put(_STOP)
            for t in self._threads:
                t.join(timeout)
        alive = [t.name for t in self._threads if t.is_alive()]
        emit = []  # type: List[dict]
        with self._cv:
            if not self._finalised:
                if alive:  # A join timed out, so mark unfinished items as failed.
                    for seq in sorted(self._in_flight):
                        if seq not in self._done and seq >= self._next_emit:
                            slot, item_id = self._in_flight[seq]
                            row = {
                                "id": item_id,
                                "ok": False,
                                "stage": "close",
                                "error": "undelivered at close: writer thread alive after timeout={t}".format(
                                    t=timeout
                                ),
                            }
                            self._done[seq] = row
                            self._failed.append(row)
                            self._stats["failed"] += 1
                    emit = self._drain_locked()
                    self._in_flight.clear()
                self._finalised = True
            ticket = self._take_ticket_locked() if emit else None
        self._emit(ticket, emit)
        out = {"rows": self.rows, "failed": list(self._failed), "stats": self.stats()}
        if alive:
            out["stats"]["threads_alive"] = alive
        return out

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _loop(self) -> None:
        while True:
            item = self._q.get()
            if item is _STOP:
                return
            seq, item_id, slot, meta = item
            row, failed, release_fault = None, None, None
            stage = "pinned"
            try:
                t0 = time.perf_counter()
                arrays = self.pool.pinned(slot)
                t1 = time.perf_counter()
                stage = "write"
                row = self.write_fn(item_id, arrays, meta)
                t2 = time.perf_counter()
                if not isinstance(row, dict):
                    raise TypeError("write_fn returned {t}, not a dict row".format(t=type(row).__name__))
                timing = (t1 - t0, t2 - t1)
            except Exception as e:  # noqa: BLE001
                row = {"id": item_id, "ok": False, "stage": stage, "error": "{t}: {m}".format(t=type(e).__name__, m=e)}
                failed = row
                timing = (0.0, 0.0)
            finally:
                try:
                    self.pool.release(slot)
                except Exception as e:  # noqa: BLE001
                    release_fault = {
                        "id": item_id,
                        "ok": False,
                        "stage": "release",
                        "error": "release({s!r}) raised {t}: {m}".format(s=slot, t=type(e).__name__, m=e),
                    }
            self._deliver(seq, row, failed, release_fault, timing)

    def _deliver(
        self, seq: int, row: dict, failed: Optional[dict], release_fault: Optional[dict], timing: Tuple[float, float]
    ) -> None:
        with self._cv:
            if self._finalised:  # close() already marked this item as failed.
                self._stats["late"] += 1
                return
            self._stats["wait_s"] += timing[0]
            self._stats["host_s"] += timing[1]
            if failed is not None:
                self._failed.append(failed)
                self._stats["failed"] += 1
            else:
                self._stats["written"] += 1
            if release_fault is not None:
                self._failed.append(release_fault)
                self._stats["release_failed"] += 1
            self._done[seq] = row
            emit = self._drain_locked()
            self._in_flight.pop(seq, None)
            self._cv.notify_all()
            ticket = self._take_ticket_locked() if emit else None
        self._emit(ticket, emit)

    def _drain_locked(self) -> List[dict]:
        out = []  # type: List[dict]
        while self._next_emit in self._done:
            r = self._done.pop(self._next_emit)
            self._rows.append(r)
            out.append(r)
            self._next_emit += 1
        return out

    def _take_ticket_locked(self) -> int:
        """Return the next ticket, so that `on_row` runs in submission order across threads."""
        t = self._emit_tickets
        self._emit_tickets += 1
        return t

    def _emit(self, ticket: Optional[int], rows: List[dict]) -> None:
        if ticket is None:
            return
        with self._emit_cv:
            while ticket != self._emit_next:
                self._emit_cv.wait()
            try:
                if self.on_row is not None:
                    for r in rows:
                        try:
                            self.on_row(r)
                        except Exception as e:  # noqa: BLE001
                            with self._cv:
                                self._failed.append(
                                    {
                                        "id": r.get("id"),
                                        "ok": False,
                                        "stage": "on_row",
                                        "error": "on_row raised {t}: {m}".format(t=type(e).__name__, m=e),
                                    }
                                )
                                self._stats["on_row_failed"] += 1
            finally:
                self._emit_next += 1
                self._emit_cv.notify_all()

    @property
    def rows(self) -> List[dict]:
        with self._cv:
            return list(self._rows)

    def stats(self) -> dict:
        with self._cv:
            s = dict(self._stats)
            s.update(
                {"writer": "thread", "threads": self.n_threads, "depth": self.depth, "in_flight": len(self._in_flight)}
            )
            for k in ("blocked_s", "wait_s", "host_s"):
                s[k] = round(s[k], 4)
            return s


class LeasedHost:
    """Host copy of one item's outputs and its leased pinned buffers."""

    __slots__ = ("tree", "leases", "stats")

    def __init__(self, tree, leases, stats=None):
        self.tree, self.leases, self.stats = tree, list(leases), dict(stats or {})


class HostLeases:
    """Adapt a `PinnedPool` to the writer's `pinned` and `release` protocol."""

    def __init__(self, pool):
        self.pool = pool
        self.items = 0
        self.unpinned_leaves = 0

    def pinned(self, handle):
        if not isinstance(handle, LeasedHost):
            raise TypeError(
                "HostLeases.pinned: expected a LeasedHost handle from stage(), got {t}".format(t=type(handle).__name__)
            )
        self.items += 1
        self.unpinned_leaves += int(handle.stats.get("unpinned", 0))
        return handle.tree

    def release(self, handle):
        for buf in handle.leases:
            self.pool.release(buf)
        handle.leases = []


def stage(pool, tree) -> LeasedHost:
    """Copy a tensor tree into leased pinned buffers and return a writer slot.

    Synchronizes only the current stream.
    """
    from opt_core.host.outputs import to_host

    leases = []  # type: List[object]
    stats = {}  # type: Dict[str, int]
    host = to_host(tree, pool=pool, leases=leases, stats=stats)
    return LeasedHost(host, leases, stats)


def witness(paths) -> str:
    """Return "" if every path is a non-empty file and JSON files parse, else the first failure."""
    import json
    import os

    for p in [str(x) for x in paths]:
        if not os.path.isfile(p) or os.path.getsize(p) == 0:
            return "witness:" + p
        if p.endswith(".json"):
            try:
                with open(p) as fh:
                    json.load(fh)
            except (OSError, ValueError):
                return "json:" + p
    return ""


def line_fields(writer, key: str = "writer", when: str = "exit") -> Dict[str, str]:
    s = writer.stats() if hasattr(writer, "stats") else dict(writer)
    fields = {key: str(s.get("writer", "thread")), "threads": str(s["threads"])}  # type: Dict[str, str]
    if when == "active":
        fields["depth"] = "none" if s.get("depth") is None else str(s.get("depth"))
        return fields
    if when != "exit":
        raise ValueError("when must be 'active' or 'exit', got {w!r}".format(w=when))
    for k in ("submitted", "written", "failed"):
        fields[k] = str(s[k])
    fields["on_row_failed"] = str(s.get("on_row_failed", 0))
    fields["release_failed"] = str(s.get("release_failed", 0))
    fields["blocked_s"] = str(s["blocked_s"])
    return fields

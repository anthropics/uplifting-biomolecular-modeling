"""Copy result trees to host in one pass, and write outputs in background workers."""

from __future__ import annotations

import atexit
import collections
import copy
import gc
import os
import pickle
import sys
import threading
import time
import weakref
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import report
from .events import HostEvent, HostRefused, require

LEVER = "host.outputs"
MODES = ("thread", "fork", "spawn")
EXIT_UNDRAINED_LOSS = 70
GUARD_TIMEOUT_S = 120.0  # Seconds the exit guard waits on each pending write before counting it failed.
GUARD_TAG = "opt_core.host"
_LIVE = weakref.WeakSet()  # Writers with a pool, checked by the exit guard.


def _kind(x: Any) -> str:
    mod = type(x).__module__
    if mod == "torch" or mod.startswith("torch."):
        torch = sys.modules.get("torch")
        if torch is not None and isinstance(x, torch.Tensor):
            return "torch"
    if mod.startswith("jax") or mod.startswith("jaxlib"):
        return "jax"
    return "other"


def _leaves(tree: Any, path: Tuple = ()) -> List[Tuple[Tuple, Any]]:
    if isinstance(tree, dict):
        out = []
        for k in tree:
            out.extend(_leaves(tree[k], path + (k,)))
        return out
    if isinstance(tree, (list, tuple)):
        out = []
        for i, v in enumerate(tree):
            out.extend(_leaves(v, path + (i,)))
        return out
    return [(path, tree)]


def _rebuild(tree: Any, repl: Dict[Tuple, Any], path: Tuple = ()) -> Any:
    if isinstance(tree, dict):
        items = [(k, _rebuild(v, repl, path + (k,))) for k, v in tree.items()]
        try:
            return type(tree)(items)
        except Exception:  # noqa: BLE001  # Dict subclass with a different constructor.
            return dict(items)
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
        return type(tree)(*[_rebuild(v, repl, path + (i,)) for i, v in enumerate(tree)])
    if isinstance(tree, (list, tuple)):
        seq = [_rebuild(v, repl, path + (i,)) for i, v in enumerate(tree)]
        return seq if isinstance(tree, list) else tuple(seq)
    return repl.get(path, tree)


def snapshot(item: Any) -> Any:
    """Copy the mutable parts of `item` so the caller can reuse its buffers."""
    if isinstance(item, dict):
        items = [(k, snapshot(v)) for k, v in item.items()]
        try:
            return type(item)(items)
        except Exception:  # noqa: BLE001
            return dict(items)
    if isinstance(item, tuple) and hasattr(item, "_fields"):
        return type(item)(*[snapshot(v) for v in item])
    if isinstance(item, (list, tuple)):
        seq = [snapshot(v) for v in item]
        return seq if isinstance(item, list) else tuple(seq)
    if item is None or isinstance(item, (str, bytes, int, float, bool)):
        return item
    if isinstance(item, (bytearray, memoryview)):
        return bytes(item)
    kind = _kind(item)
    if kind == "torch":
        return item.detach().clone()
    if kind == "jax":
        return item
    mod = type(item).__module__
    if (mod == "numpy" or mod.startswith("numpy.")) and hasattr(item, "copy"):
        return item.copy()
    return copy.deepcopy(item)


class PinnedPool:
    """Reusable page-locked host buffers, bucketed by power-of-two byte size.

    Requests over budget get unpinned buffers.
    """

    def __init__(self, max_bytes: int, *, name: str = "pool") -> None:
        torch = require(LEVER, "torch")
        if not torch.cuda.is_available():
            raise HostRefused(LEVER, "no_cuda", part="pool")
        self._torch = torch
        self.name, self.max_bytes = str(name), int(max_bytes)
        from ..mem.torch_hostpair import PinPool  # noqa: PLC0415

        self._pool = PinPool(self.max_bytes, pageable=True, lever=LEVER)
        self._free: Dict[int, List[Any]] = collections.defaultdict(list)
        self._lock = threading.Lock()
        self._t = {"leases": 0, "reuses": 0, "allocations": 0, "unpinned": 0}
        self._seen: set = set()
        self.events: List[HostEvent] = []

    @staticmethod
    def _bucket(nbytes: int) -> int:
        b = 1 << 12
        while b < nbytes:
            b <<= 1
        return b

    _REASON_OF_KIND = {"pin_budget_exceeded": "over_budget", "pin_alloc_failed": "pin_failed"}

    def lease(self, nbytes: int):
        size = self._bucket(max(1, int(nbytes)))
        with self._lock:
            self._t["leases"] += 1
            if self._free[size]:
                self._t["reuses"] += 1
                return self._free[size].pop()
        buf, denied = self._pool.alloc_counted((size,), self._torch.uint8, tag=self.name)
        with self._lock:
            if denied is None:
                self._t["allocations"] += 1
            else:
                self._t["unpinned"] += 1
                reason = self._REASON_OF_KIND.get(denied, denied)
                if reason not in self._seen:
                    self._seen.add(reason)
                    self.events.append(
                        HostEvent(LEVER, "FALLBACK", reason, {"part": "pool", "max_bytes": self.max_bytes})
                    )
        return buf

    def release(self, buf) -> None:
        if buf.is_pinned():
            with self._lock:
                self._free[buf.numel()].append(buf)

    def evidence(self) -> dict:
        return {"lever": LEVER, "part": "pool", "pool": self.name, "max_mib": self.max_bytes >> 20}

    def active_line(self, tag: str, name: str = "F6.output_overlap", origin: str = "core") -> str:
        ev = self.evidence()
        return HostEvent(LEVER, "ACTIVE", "", {k: v for k, v in ev.items() if k != "lever"}).lever_line(
            tag, name, origin
        )

    def tally(self) -> dict:
        with self._lock:
            out = dict(self._t)
        out.update(name=self.name, pinned_mib=self._pool.bytes_now >> 20)
        return out

    def tally_line(self, tag: str) -> str:
        t = self.tally()
        fields = collections.OrderedDict(
            (k, t[k]) for k in ("name", "leases", "reuses", "allocations", "unpinned", "pinned_mib")
        )
        fields["part"] = "pool"
        fields.move_to_end("part", last=False)
        return HostEvent(LEVER, "TALLY", "", fields).line(tag)


def to_host(
    tree: Any, *, pool: Optional[PinnedPool] = None, leases: Optional[list] = None, stats: Optional[dict] = None
) -> Any:
    """Copy torch and jax device arrays in `tree` to host, with one sync per CUDA device.

    With `pool` and a `leases` list, torch results are views of leased buffers, and callers must
    release each buffer after use.
    """
    leaves = _leaves(tree)
    repl: Dict[Tuple, Any] = {}
    census = {"leaves": 0, "bytes": 0, "pinned": 0, "unpinned": 0, "jax_leaves": 0}
    torch_leaves = [(p, x) for p, x in leaves if _kind(x) == "torch" and x.device.type != "cpu"]
    jax_leaves = [(p, x) for p, x in leaves if _kind(x) == "jax"]
    if torch_leaves:
        torch = sys.modules["torch"]
        pending = []
        for path, x in torch_leaves:
            src = x.detach().contiguous()
            nbytes = src.numel() * src.element_size()
            buf = pool.lease(nbytes) if (pool is not None and nbytes) else None
            if buf is not None:
                dst = buf[:nbytes].view(src.dtype).view(src.shape)
                census["pinned" if buf.is_pinned() else "unpinned"] += 1
            else:
                dst = torch.empty(src.shape, dtype=src.dtype)
                census["unpinned"] += 1
            dst.copy_(src, non_blocking=(src.device.type == "cuda"))  # Non-blocking on CUDA, synchronized below.
            pending.append((path, dst, buf))
            census["leaves"] += 1
            census["bytes"] += nbytes
        for dev in {x.device for _, x in torch_leaves}:
            if dev.type == "cuda":
                torch.cuda.current_stream(dev).synchronize()
        for path, dst, buf in pending:
            if buf is not None and leases is None:
                repl[path] = dst.clone()
                pool.release(buf)
            else:
                repl[path] = dst
                if buf is not None:
                    leases.append(buf)
    if jax_leaves:
        jax = require(LEVER, "jax")
        host_vals = jax.device_get([x for _, x in jax_leaves])
        for (path, _), hv in zip(jax_leaves, host_vals):
            repl[path] = hv
        census["jax_leaves"] = len(jax_leaves)
        census["leaves"] += len(jax_leaves)
    if stats is not None:
        stats.update(census)
    if not repl:
        return tree
    if not isinstance(tree, (dict, list, tuple)):
        return repl.get((), tree)
    return _rebuild(tree, repl)


def _call_pickled(blob: bytes) -> None:
    write, item = pickle.loads(blob)
    write(item)


class WorkerDied(RuntimeError):
    """Raised when a writer process dies during a write or none is left."""


_HOST_SIGNALS = ("SIGTERM", "SIGINT", "SIGHUP", "SIGUSR1", "SIGUSR2")


def _worker_main(conn: Any, inherited: Tuple = ()) -> None:
    import signal  # noqa: PLC0415

    gc.freeze()  # Freeze inherited objects so parent finalizers cannot hang the child.
    gc.enable()
    signal.set_wakeup_fd(-1)
    for s in _HOST_SIGNALS[1:]:  # Ignore these signals and leave them to the parent, so submitted writes still finish.
        signal.signal(getattr(signal, s), signal.SIG_IGN)
    # Restore default SIGTERM, since an inherited handler might ignore it.
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    # Unblock signals only after the handlers above are set.
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {getattr(signal, s) for s in _HOST_SIGNALS})
    for c in inherited:  # Close inherited pipe ends, or workers never see the parent exit.
        c.close() if hasattr(c, "close") else os.close(c)
    if inherited:
        conn.send_bytes(b"")
    while True:
        try:
            blob = conn.recv_bytes()
        except (EOFError, OSError):
            return
        if not blob:
            return
        try:
            _call_pickled(blob)
            answer = b""
        except BaseException as e:  # noqa: BLE001
            if not isinstance(e, Exception):
                e = RuntimeError(f"the write raised {type(e).__name__}: {e}")
            try:
                answer = pickle.dumps(e)
                pickle.loads(answer)
            except Exception:  # noqa: BLE001
                answer = pickle.dumps(RuntimeError(f"{type(e).__name__}: {e}"))
        try:
            conn.send_bytes(answer)
        except OSError:
            return


class _Workers:
    """Pool of writer processes."""

    JOIN_S = 5.0
    BIRTH_S = 10.0

    def __init__(self, mode: str, n: int, name: str, tag: str = GUARD_TAG) -> None:
        import multiprocessing  # noqa: PLC0415
        import signal  # noqa: PLC0415
        from multiprocessing import connection  # noqa: PLC0415

        ctx = multiprocessing.get_context(mode)
        self._ready = connection.wait
        self._lock = threading.Lock()
        self._queue: collections.deque = collections.deque()
        self._live: List[list] = []
        self._closing = False
        self._killing = False
        self._broken: Optional[BaseException] = None
        self._lost: List[Any] = []
        self._woken, self._wake = os.pipe()
        os.set_blocking(self._wake, False)
        os.set_blocking(self._woken, False)
        before = (
            signal.pthread_sigmask(signal.SIG_BLOCK, {getattr(signal, s) for s in _HOST_SIGNALS})
            if mode == "fork"
            else None
        )
        collecting = mode == "fork" and gc.isenabled()
        if collecting:
            gc.disable()  # Disable gc while forking so no parent finalizer runs in a child before `gc.freeze()`.
        try:
            for i in range(n):
                here, there = ctx.Pipe()
                ends = tuple(w[1] for w in self._live) + (here, self._woken, self._wake) if mode == "fork" else ()
                p = ctx.Process(target=_worker_main, args=(there, ends), daemon=True, name=f"opt-core-{name}-{i}")
                try:
                    p.start()
                finally:
                    there.close()
                self._live.append([p, here, None])
            collecting, before = self._restore(collecting, before)
            # Forked workers can deadlock on inherited locks, so kill any that don't report ready.
            if mode == "fork":
                until = time.monotonic() + self.BIRTH_S
                for w in list(self._live):
                    try:
                        up = w[1].poll(max(0.0, until - time.monotonic())) and w[1].recv_bytes() == b""
                    except (EOFError, OSError):
                        up = False
                    if not up:
                        self._reap(w, kill=True)
                        self._live.remove(w)
                if not self._live:
                    raise WorkerDied(f"none of the {n} forked writer processes started within {self.BIRTH_S:g} s")
                if len(self._live) < n:
                    try:
                        print(
                            HostEvent(
                                LEVER,
                                "TALLY",
                                "workers_not_up",
                                collections.OrderedDict(
                                    [
                                        ("part", "writer"),
                                        ("name", name),
                                        ("mode", mode),
                                        ("asked", n),
                                        ("up", len(self._live)),
                                    ]
                                ),
                            ).line(tag),
                            file=sys.stderr,
                            flush=True,
                        )
                    except Exception:  # noqa: BLE001
                        pass
            self._thread = threading.Thread(target=self._serve, name=f"opt-core-{name}-serve", daemon=True)
            self._thread.start()  # Keep inside the try block, since starting a thread can fail under process limits.
        except BaseException:
            for w in self._live:
                self._reap(w, kill=True)
            self._live = []
            self._close_wake()
            raise
        finally:
            self._restore(collecting, before)

    @staticmethod
    def _restore(collecting: bool, before: Any) -> Tuple[bool, None]:
        import signal  # noqa: PLC0415

        if collecting:
            gc.enable()
        if before is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, before)
        return False, None

    def _poke(self) -> None:
        try:
            os.write(self._wake, b"x")
        except (BlockingIOError, OSError):
            pass

    def _close_wake(self) -> None:
        with self._lock:  # Close the wake fds only once, since fd numbers may be reused.
            fds, self._woken, self._wake = (self._woken, self._wake), -1, -1
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass

    def _reap(self, w: list, kill: bool = False) -> None:
        if kill:
            w[0].kill()
        w[0].join(self.JOIN_S)
        w[1].close()

    def submit(self, blob: bytes, account: Callable[[Any, Optional[BaseException]], None]) -> Any:
        f: Any = Future()
        f.set_running_or_notify_cancel()  # Mark the future as running so callers cannot cancel it.
        # `account` must run before waiters wake, so add_done_callback would be too late.
        f._opt_core_account = account
        with self._lock:
            if self._broken is not None:
                raise WorkerDied(
                    "the serving thread of the writer processes has ended: "
                    f"{type(self._broken).__name__}: {self._broken}"
                )
            if self._closing or self._killing:
                raise RuntimeError("the writer processes are closed")
            if not self._live:
                raise WorkerDied("no writer process is left to take this write")
            self._queue.append((blob, f))
        self._poke()
        return f

    @staticmethod
    def _finish(f: Any, exc: Optional[BaseException] = None) -> None:
        if f.done():
            return
        try:
            f._opt_core_account(f, exc)
        finally:
            if exc is None:
                f.set_result(None)
            else:
                f.set_exception(exc)

    def _serve(self) -> None:
        try:
            self._serve_loop()
        except BaseException as e:  # noqa: BLE001
            with self._lock:
                self._broken = e
                left, self._queue = (
                    [f for _b, f in self._queue] + [w[2] for w in self._live if w[2]] + self._lost,
                    collections.deque(),
                )
                live, self._live = self._live, []
            for w in live:
                try:
                    self._reap(w, kill=True)
                except Exception:  # noqa: BLE001
                    pass
            for f in left:
                try:
                    self._finish(
                        f, WorkerDied(f"the serving thread of the writer processes ended: {type(e).__name__}: {e}")
                    )
                except BaseException:  # noqa: BLE001
                    pass

    def _serve_loop(self) -> None:
        while True:
            hand = []
            with self._lock:
                killing = self._killing
                if not killing:
                    for w in self._live:
                        if w[2] is None and self._queue:
                            blob, w[2] = self._queue.popleft()
                            hand.append((w, blob))
                if killing or not self._live:
                    self._lost += [f for _b, f in self._queue]
                    self._queue = collections.deque()
            if killing:
                for w in self._live:
                    w[0].kill()
                for w in self._live:
                    self._reap(w)
                    if w[2]:
                        self._lost.append(w[2])
                with self._lock:
                    self._live = []
            while self._lost:  # Pop one at a time so `_serve` can fail the rest if this loop raises.
                self._finish(
                    self._lost.pop(),
                    WorkerDied(
                        "the writer processes were killed before this write returned"
                        if killing
                        else "no writer process is left to take this write"
                    ),
                )
            with self._lock:
                if killing or (self._closing and not self._queue and not any(w[2] for w in self._live)):
                    return
            gone = []
            for w, blob in hand:
                try:
                    w[1].send_bytes(blob)
                except OSError:
                    w[0].kill()
                    gone.append(w[0].sentinel)
            ready = (
                list(
                    self._ready(
                        [self._woken] + [w[1] for w in self._live if w[2]] + [w[0].sentinel for w in self._live],
                        0 if gone else None,
                    )
                )
                + gone
            )
            if self._woken in ready:
                try:
                    while os.read(self._woken, 4096):
                        pass
                except BlockingIOError:
                    pass
            for w in list(self._live):
                f, answer = w[2], None
                if f and w[1] in ready:
                    try:
                        answer = w[1].recv_bytes()
                    except (EOFError, OSError):
                        w[0].kill()
                        ready.append(w[0].sentinel)
                if answer is not None:
                    exc = None
                    if answer:
                        try:
                            exc = pickle.loads(answer)
                        except BaseException as e:  # noqa: BLE001
                            exc = RuntimeError(
                                "the write failed, and its exception could not be unpickled in this process "
                                f"({type(e).__name__}: {e})"
                            )
                        if not isinstance(exc, BaseException):
                            exc = RuntimeError(repr(exc))
                    self._finish(f, exc)
                    w[2] = f = None  # Clear the future only after `_finish`, so `_serve` can still fail it on error.
                if w[0].sentinel in ready:  # Not elif, so a worker that answered and then died gets no new write.
                    self._reap(w)
                    if f:
                        how = (
                            f"ended with exit code {w[0].exitcode}"
                            if w[0].exitcode is not None
                            else f"was killed and did not exit within {self.JOIN_S:g} s"
                        )
                        self._finish(
                            f, WorkerDied(f"the writer process {w[0].name} (pid {w[0].pid}) {how} during this write")
                        )
                    with self._lock:
                        self._live.remove(w)

    def close(self) -> None:
        with self._lock:
            self._closing = True
        self._poke()
        self._thread.join()
        for w in self._live:
            try:
                w[1].send_bytes(b"")
            except OSError:
                pass
        for w in self._live:
            w[0].join(self.JOIN_S)
        for w in self._live:
            self._reap(w, kill=True)
        self._live = []
        self._close_wake()

    def kill(self) -> None:
        """Kill workers directly, since `_serve` may be blocked sending to a stopped worker."""
        with self._lock:
            self._killing = True
            live = list(self._live)
        for w in live:
            w[0].kill()
        self._poke()
        self._thread.join(self.JOIN_S * (len(self._live) + 1))
        if not self._thread.is_alive():
            self._close_wake()


def _label(item: Any, seq: int) -> str:
    if isinstance(item, dict):
        for k in ("path", "name", "file", "id"):
            if k in item:
                return "#%d %s" % (seq, item[k])
    if isinstance(item, (tuple, list)) and item and isinstance(item[0], (str, bytes, os.PathLike)):
        return "#%d %s" % (seq, item[0])
    return "#%d %s" % (seq, type(item).__name__)


def _done(handle: Any) -> bool:
    return handle.done() if hasattr(handle, "done") else handle.ready()


class AsyncWriter:
    """Run `write(item)` in background workers with bounded pending writes."""

    def __init__(
        self,
        write: Callable[[Any], Any],
        *,
        workers: int = 1,
        max_pending: int = 4,
        name: str = "writer",
        copy_on_submit: bool = True,
        mode: str = "thread",
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"unknown AsyncWriter mode {mode!r} (known: {'|'.join(MODES)})")
        if workers < 1 or max_pending < 1:
            raise ValueError("workers and max_pending must be >= 1")
        if mode != "thread" and not copy_on_submit:
            raise ValueError(
                "copy_on_submit=False is supported in thread mode only: fork and spawn workers receive "
                "the item pickled at submit"
            )
        self.write, self.name, self.workers, self.max_pending, self.mode = (
            write,
            str(name),
            int(workers),
            int(max_pending),
            mode,
        )
        self.copy_on_submit = bool(copy_on_submit)
        self._pool: Any = None
        self._slots = threading.BoundedSemaphore(self.max_pending)
        self._lock = threading.Lock()
        self._futures: List[Tuple[Any, Any]] = []
        self.failures: List[Tuple[Any, BaseException]] = []
        self._t = {"submitted": 0, "written": 0, "failed": 0}
        self._given_up: set = set()
        self._making = threading.Lock()
        self._pid: Optional[int] = None
        self._closed = False
        self._guarded = False
        self._tag = GUARD_TAG

    def submit(self, item: Any) -> Any:
        self._own()
        self._slots.acquire()
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("AsyncWriter is closed")
                seq = self._t["submitted"]
            if self.mode == "thread":
                if self.copy_on_submit:
                    try:
                        payload = snapshot(item)
                    except Exception as e:  # noqa: BLE001
                        raise TypeError(
                            f"HOST {LEVER} writer {self.name!r}: cannot copy item #{seq} ({type(e).__name__}: "
                            f"{e}). Submit plain containers, arrays or bytes, or set copy_on_submit=False if the "
                            "caller no longer uses the item"
                        ) from e
                else:
                    payload = item
                keep = payload
            else:
                try:
                    payload = pickle.dumps((self.write, item), protocol=pickle.HIGHEST_PROTOCOL)
                except Exception as e:  # noqa: BLE001
                    raise TypeError(
                        f"HOST {LEVER} writer {self.name!r}: cannot pickle (write, item #{seq}) for a "
                        f"{self.mode} worker ({type(e).__name__}: {e}). `write` must be a module-level "
                        "function and the item must be picklable"
                    ) from e
                keep = _label(item, seq)
            pool = self._ensure_pool()
            with self._lock:
                if self._closed:
                    raise RuntimeError("AsyncWriter is closed")
                self._futures[:] = [(k, h) for k, h in self._futures if not _done(h)]
                if self.mode == "thread":
                    handle = pool.submit(self._run, payload)
                else:
                    handle = pool.submit(payload, lambda f, exc, k=keep: self._record(k, f, exc))
                self._t["submitted"] += 1
                self._futures.append((keep, handle))
        except BaseException:
            self._release()
            raise
        return handle

    def _run(self, item: Any) -> Any:
        try:
            out = self.write(item)
            with self._lock:
                self._t["written"] += 1
            return out
        except BaseException as exc:
            with self._lock:
                self._t["failed"] += 1
                self.failures.append((item, exc))
            raise
        finally:
            self._release()

    def _release(self) -> None:
        try:
            self._slots.release()
        except ValueError:  # A slot can be released twice if `submit` is interrupted after queuing the write.
            pass

    def _record(self, keep: Any, handle: Any, exc: Optional[BaseException]) -> None:
        try:
            with self._lock:
                handle._opt_core_counted = True
                if id(handle) in self._given_up:
                    self._given_up.discard(id(handle))
                elif exc is None:
                    self._t["written"] += 1
                else:
                    self._t["failed"] += 1
                    self.failures.append((keep, exc))
        finally:
            self._release()

    def _ensure_pool(self) -> Any:
        with self._making:
            return self._ensure_pool_locked()

    def _ensure_pool_locked(self) -> Any:
        global _GUARD_REGISTERED, _GUARD_AFTER_MP
        if self._pool is None:
            with self._lock:
                if self._closed:
                    raise RuntimeError("AsyncWriter is closed")
            self._pid = os.getpid()
            if self.mode == "thread":
                self._pool = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix=f"opt-core-{self.name}")
            else:
                sys.stdout.flush()
                sys.stderr.flush()  # Flush so forked children do not repeat buffered output.
                self._pool = _Workers(self.mode, self.workers, self.name, self._tag)
            _LIVE.add(self)
            # Register after creating the pool, and again for the first process pool, so that LIFO
            # atexit runs the guard before multiprocessing's exit handler.
            if not _GUARD_REGISTERED or (self.mode != "thread" and not _GUARD_AFTER_MP):
                atexit.register(_exit_guard)
                _GUARD_REGISTERED = True
                _GUARD_AFTER_MP = _GUARD_AFTER_MP or self.mode != "thread"
        return self._pool

    def pending(self) -> int:
        with self._lock:
            return sum(1 for _, h in self._futures if not _done(h))

    def _wait(self, handle: Any, timeout: Optional[float]) -> bool:
        try:
            # Not result(), which would re-raise the write's exception, even SystemExit.
            handle.exception(timeout=timeout)
        except FuturesTimeout:
            return handle.done()
        except Exception:  # noqa: BLE001
            return True
        return True

    def _wait_all(self, timeout: Optional[float] = None) -> int:
        given_up: List[Any] = []
        while True:
            with self._lock:
                entries = [(k, h) for k, h in self._futures if not _done(h) and not any(h is g for g in given_up)]
            if not entries:
                return len(given_up)
            for keep, h in entries:
                if not self._wait(h, timeout):
                    with self._lock:
                        if getattr(h, "_opt_core_counted", False):
                            continue
                        self._given_up.add(id(h))
                        self._t["failed"] += 1
                        self.failures.append((keep, TimeoutError(f"write still running after {timeout}s at exit")))
                    given_up.append(h)

    def drain(self) -> None:
        """Wait for every write, then raise RuntimeError if any failed.

        Do not call from a signal handler, since this takes locks. Callers must not clear `failures`.
        """
        self._own()
        self._wait_all()
        with self._lock:
            first, n, t, busy = (
                self.failures[:1],
                len(self.failures),
                dict(self._t),
                any(not _done(h) for _, h in self._futures),
            )
        if first:
            raise RuntimeError(
                f"HOST {LEVER} writer {self.name!r}: {n} write(s) failed; first item {first[0][0]!r}"
            ) from first[0][1]
        if t["failed"] or (not busy and t["written"] + t["failed"] < t["submitted"]):
            raise RuntimeError(
                f"HOST {LEVER} writer {self.name!r}: {t['submitted']} write(s) submitted, {t['written']} written, "
                f"{t['failed']} failed, but `failures` is empty"
            )

    def _shutdown_pool(self, *, terminate: bool = False) -> None:
        with self._making:
            pool, self._pool = self._pool, None
        if pool is None:
            return
        if self.mode == "thread":
            pool.shutdown(wait=not terminate)
        elif terminate:
            pool.kill()
        else:
            pool.close()

    def _own(self) -> None:
        if self._pid not in (None, os.getpid()):
            raise RuntimeError(
                f"HOST {LEVER} writer {self.name!r} was created in process {self._pid} and cannot be used in process "
                f"{os.getpid()}. Create a new writer in this process"
            )

    def close(self) -> None:
        if self._closed:  # Checked without the lock, which a forked child may have inherited locked.
            return
        self._own()
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self.drain()
        finally:
            self._shutdown_pool()

    def __enter__(self) -> "AsyncWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()
            return
        try:
            self.close()
        except RuntimeError:
            pass

    def __del__(self) -> None:
        try:
            if self._undrained():
                self._guard()
            elif self._pool is not None and self._pid == os.getpid() and not sys.is_finalizing():
                self._shutdown_pool()  # Skip during finalization, when joining a daemon thread would hang.
        except Exception:  # noqa: BLE001
            pass

    def _undrained(self) -> bool:
        if self._closed or self._guarded or self._pool is None or self._pid != os.getpid():
            return False
        with self._lock:
            failed = self._t["failed"]
        return self.pending() > 0 or failed > 0

    def _guard(self) -> dict:
        self._guarded = True
        with self._lock:
            self._closed = True  # Reject new submits so no second pool is created during exit.
        found = self.pending()
        try:
            hung = self._wait_all(timeout=GUARD_TIMEOUT_S)
            self._shutdown_pool(terminate=hung > 0)
        except Exception as e:  # noqa: BLE001
            with self._lock:
                for keep, h in self._futures:
                    if not _done(h):
                        self._t["failed"] += 1
                        self.failures.append((keep, e))
            self._pool = None
        t = self.tally()
        fields = collections.OrderedDict(
            [
                ("part", "writer"),
                ("name", self.name),
                ("mode", self.mode),
                ("pending_at_exit", found),
                ("submitted", t["submitted"]),
                ("written", t["written"]),
                ("failed", t["failed"]),
            ]
        )
        print(HostEvent(LEVER, "TALLY", "undrained_at_exit", fields).line(self._tag), file=sys.stderr, flush=True)
        if t["failed"]:
            global _LOST_BEFORE_EXIT
            with _LOST_LOCK:
                _LOST_BEFORE_EXIT += int(t["failed"])
        return t

    def evidence(self) -> dict:
        return {
            "lever": LEVER,
            "part": "writer",
            "writer": self.name,
            "mode": self.mode,
            "workers": self.workers,
            "max_pending": self.max_pending,
            "copy_on_submit": "on" if self.copy_on_submit else "off",
        }

    def active_line(self, tag: str, name: str = "F6.output_overlap", origin: str = "core") -> str:
        ev = self.evidence()
        return HostEvent(LEVER, "ACTIVE", "", {k: v for k, v in ev.items() if k != "lever"}).lever_line(
            tag, name, origin
        )

    def tally(self) -> dict:
        with self._lock:
            out = dict(self._t)
        out.update(name=self.name, mode=self.mode, pending=self.pending())
        return out

    def tally_line(self, tag: str) -> str:
        t = self.tally()
        fields = collections.OrderedDict(
            [("part", "writer")] + [(k, t[k]) for k in ("name", "mode", "submitted", "written", "failed", "pending")]
        )
        return HostEvent(LEVER, "TALLY", "", fields).line(tag)

    def register_exit_tally(self, tag: str, **options) -> bool:
        self._tag = str(tag)
        return report.register_exit_tally(tag + ":" + LEVER + ":" + self.name, lambda: self.tally_line(tag), **options)


_GUARD_REGISTERED = False
_LOST_BEFORE_EXIT = 0
_LOST_LOCK = threading.Lock()
_GUARD_AFTER_MP = False


def _exit_guard() -> None:
    lost = 0
    for w in list(_LIVE):
        try:
            if w._undrained():
                w._guard()
            elif w._pool is not None and w._pid == os.getpid():
                w.close()
        except Exception:  # noqa: BLE001
            lost += 1
    lost += _LOST_BEFORE_EXIT
    if lost:
        report.forced_exit(EXIT_UNDRAINED_LOSS)

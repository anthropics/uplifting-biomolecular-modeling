"""Side processes for the prefetching featurizer and the asynchronous writer.

Start them before the model is built. They are forked to inherit the parent's hash seed and objects.
"""

from __future__ import annotations

import mmap
import multiprocessing.util
import os
import pickle
import signal
import sys
import threading
import time
import traceback
import weakref
from typing import Any, Callable, Optional

from . import _core
from .swaps import Swaps

NICE = 10  # Niceness increment for side processes.
STOP = ("stop",)
_LIVE: list = []


_CLOSING, _ENDINGS = Swaps(), weakref.WeakKeyDictionary()


def _close(stock, engine, *error):
    for end in _ENDINGS.pop(engine, ()):
        end()
    return stock(engine, *error)


def watch_closing(kind: type) -> None:
    if hasattr(kind, "__exit__"):
        _CLOSING.install({"__exit__": _close}, kind)


def when_done(engine, end: Callable[[int], None]) -> None:
    """Call `end` with this process's id once `engine` is closed or deleted."""
    _ENDINGS.setdefault(engine, []).append(ending := weakref.finalize(engine, end, os.getpid()))
    ending.atexit = False


class SidecarError(RuntimeError):
    """Raised when a side process is gone or does not answer."""


SHM_MIN = 1 << 16
TRANSPORT: dict = {"mode": None, "reason": None, "shm_blocks": 0, "shm_bytes": 0, "inline_bytes": 0}


def _shm_mode() -> str:
    if TRANSPORT["mode"] is None:
        try:
            from multiprocessing import shared_memory

            blk = shared_memory.SharedMemory(create=True, size=4096)
            # unlink() also unregisters the name, so don't call _untrack here.
            blk.close()
            blk.unlink()
            TRANSPORT["mode"] = "shm"
        except Exception as e:  # noqa: BLE001
            TRANSPORT["mode"], TRANSPORT["reason"] = "bytes", f"{type(e).__name__}: {e}"
    return TRANSPORT["mode"]


def _untrack(name: str) -> None:
    """Unregister a block from the resource tracker, since the receiver unlinks it."""
    try:
        from multiprocessing import resource_tracker

        resource_tracker.unregister("/" + name if not name.startswith("/") else name, "shared_memory")
    except Exception:  # noqa: BLE001
        pass


def _put(mv) -> tuple:
    """Pack bytes into a payload, using shared memory for large buffers when available."""
    n = mv.nbytes if hasattr(mv, "nbytes") else len(mv)
    if n >= SHM_MIN and _shm_mode() == "shm":
        from multiprocessing import shared_memory

        try:
            blk = shared_memory.SharedMemory(create=True, size=n)
            try:
                # Reserve the space first, since writing to a full /dev/shm would kill the process.
                os.posix_fallocate(blk._fd, 0, n)
            except Exception:
                blk.close()
                blk.unlink()
                raise
            _untrack(blk.name)
            blk.buf[:n] = mv
            name = blk.name
            blk.close()
            TRANSPORT["shm_blocks"] += 1
            TRANSPORT["shm_bytes"] += n
            return ("shm", name, n)
        except Exception as e:  # noqa: BLE001
            TRANSPORT["reason"] = f"{type(e).__name__}: {e}"
    TRANSPORT["inline_bytes"] += n
    return ("bytes", bytes(mv), n)


def _get(payload):
    """Return a uint8 array over a received payload, unlinking shm blocks."""
    import numpy as np

    if payload[0] == "shm":
        from multiprocessing import shared_memory

        blk = shared_memory.SharedMemory(name=payload[1])
        try:
            blk.unlink()
        except FileNotFoundError:
            pass
        # Unlike the block's own mapping, this one lasts exactly as long as its arrays.
        mapped = mmap.mmap(blk._fd, payload[2])
        blk.close()
        return np.frombuffer(mapped, dtype=np.uint8)
    return np.frombuffer(bytearray(payload[1]), dtype=np.uint8) if payload[2] else np.zeros((0,), dtype=np.uint8)


def _rebuild_ndarray(payload, dtype, shape):
    import numpy as np

    raw = _get(payload)
    # Copy so the array does not keep the shared-memory mapping open.
    return raw.view(np.dtype(dtype)).reshape(shape).copy()


def _rebuild_tensor(payload, dtype, offset, size, stride, requires_grad):
    import torch

    raw = _get(payload)
    if not raw.flags.writeable:
        raw = raw.copy()
    base = torch.from_numpy(raw)
    t = torch.empty((0,), dtype=getattr(torch, dtype)).set_(base.untyped_storage(), offset, tuple(size), tuple(stride))
    if requires_grad:
        t.requires_grad_(True)
    return t


def _reduce_tensor(t):
    import torch

    st = t.untyped_storage()
    n = st.nbytes()
    u8 = torch.empty((0,), dtype=torch.uint8).set_(st, 0, (n,), (1,))
    payload = _put(memoryview(u8.numpy())) if n else ("bytes", b"", 0)
    return (
        _rebuild_tensor,
        (payload, str(t.dtype).replace("torch.", ""), t.storage_offset(), tuple(t.size()), tuple(t.stride()), False),
    )


def _reduce_ndarray(a):
    payload = _put(memoryview(a).cast("B"))
    return (_rebuild_ndarray, (payload, a.dtype.str, a.shape))


class _Pickler(pickle.Pickler):
    """Pickler that avoids torch.multiprocessing's Unix socket, which some environments block."""

    def __init__(self, f):
        super().__init__(f, protocol=5)
        self._torch = sys.modules.get("torch")
        import numpy as np

        self._np = np

    def reducer_override(self, obj):  # noqa: D401
        np = self._np
        if isinstance(obj, np.ndarray):
            if obj.dtype.hasobject or not obj.flags.c_contiguous or obj.nbytes < SHM_MIN:
                return NotImplemented
            return _reduce_ndarray(obj)
        t = self._torch
        if t is not None and isinstance(obj, t.Tensor):
            if (
                type(obj) not in (t.Tensor, t.nn.Parameter)
                or obj.device.type != "cpu"
                or obj.is_sparse
                or obj.is_quantized
            ):
                return NotImplemented
            return _reduce_tensor(obj.detach())
        return NotImplemented


def dumps(obj) -> bytes:
    import io

    f = io.BytesIO()
    _Pickler(f).dump(obj)
    return f.getvalue()


def loads(buf: bytes):
    return pickle.loads(buf)


def transport_word() -> str:
    m = _shm_mode()
    return m if m == "shm" else f"bytes({TRANSPORT['reason']})"


def send(tx, obj) -> int:
    buf = dumps(obj)
    tx.send_bytes(buf)
    return len(buf)


def cuda_initialized() -> Optional[bool]:
    t = sys.modules.get("torch")
    if t is None:
        return False
    try:
        return bool(t.cuda.is_initialized())
    except Exception:  # noqa: BLE001
        return None


def _child_main(rx, tx, parent_ends: tuple, name: str, target: Callable, args: tuple, nice: int) -> None:
    for c in parent_ends:
        try:
            c.close()
        except Exception:  # noqa: BLE001
            pass
    for sc in list(_LIVE):  # Close inherited pipes to the parent's other children.
        for c in (sc.wconn, sc.rconn):
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
    del _LIVE[:]
    try:
        os.nice(int(nice))
    except Exception:  # noqa: BLE001
        pass
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:  # noqa: BLE001
        pass
    try:
        target(rx, tx, *args)
    except (EOFError, BrokenPipeError, KeyboardInterrupt):
        pass
    except BaseException:  # noqa: BLE001
        sys.stderr.write(f"[rosettafold3-opt] SIDECAR {name} pid={os.getpid()} died:\n{traceback.format_exc()}\n")
        sys.stderr.flush()
    finally:
        for c in (rx, tx):
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass


class Sidecar:
    """Forked side process running `target(rx, tx, *args)` over two one-way pipes."""

    def __init__(self, name: str, target: Callable, args: tuple = (), nice: int = NICE):
        self.name, self.target, self.args, self.nice = name, target, tuple(args), int(nice)
        self.proc = None
        self.wconn = None
        self.rconn = None
        self.forked_before_cuda: Optional[bool] = None
        self.threads_at_fork: Optional[int] = None
        self.bytes_out = 0
        self.bytes_in = 0
        self.stopped = False

    def start(self) -> "Sidecar":
        import multiprocessing as mp

        ctx = mp.get_context("fork")
        child_rx, parent_tx = ctx.Pipe(duplex=False)
        parent_rx, child_tx = ctx.Pipe(duplex=False)
        self.forked_before_cuda = cuda_initialized() is False
        self.threads_at_fork = threading.active_count()
        # Not daemonic, so the featurizer can start its own pools.
        self.proc = ctx.Process(
            target=_child_main,
            args=(child_rx, child_tx, (parent_tx, parent_rx), self.name, self.target, self.args, self.nice),
            name=f"rosettafold3_opt-{self.name}",
            daemon=False,
        )
        self.proc.start()
        child_rx.close()
        child_tx.close()
        self.wconn, self.rconn = parent_tx, parent_rx
        _LIVE.append(self)
        # Unlike atexit, this also runs in multiprocessing workers, before they join their children.
        multiprocessing.util.Finalize(None, self.stop, exitpriority=0)
        return self

    @property
    def pid(self) -> Optional[int]:
        return getattr(self.proc, "pid", None)

    def alive(self) -> bool:
        return self.proc is not None and not self.stopped and self.proc.is_alive()

    def send(self, msg) -> int:
        buf = dumps(msg)
        try:
            self.wconn.send_bytes(buf)
        except (OSError, ValueError, EOFError) as e:
            self.wconn.close()
            _core.load("lost").raise_if_from_a_signal(e)  # A script's time limit may raise TimeoutError, an OSError.
            raise SidecarError(f"{self.name}: send failed ({type(e).__name__}: {e})") from e
        except BaseException:
            self.wconn.close()  # Prevent writes after a partial message.
            raise
        self.bytes_out += len(buf)
        return len(buf)

    def recv(self, timeout: Optional[float] = None, tick: float = 5.0):
        """Return `(message, n_bytes)`, raising SidecarError if the child dies or the wait times out."""
        t0 = time.perf_counter()
        while True:
            try:
                ready = self.rconn.poll(
                    tick if timeout is None else min(tick, max(0.0, timeout - (time.perf_counter() - t0)))
                )
            except (OSError, ValueError, EOFError) as e:
                _core.load("lost").raise_if_from_a_signal(e)
                raise SidecarError(f"{self.name}: pipe closed ({type(e).__name__})") from e
            if ready:
                try:
                    buf = self.rconn.recv_bytes()
                except (OSError, EOFError) as e:
                    raise SidecarError(f"{self.name}: pipe closed while reading ({type(e).__name__})") from e
                self.bytes_in += len(buf)
                return loads(buf), len(buf)
            if not self.alive():
                raise SidecarError(
                    f"{self.name}: side process exited (exitcode={getattr(self.proc, 'exitcode', None)})"
                )
            if timeout is not None and time.perf_counter() - t0 >= timeout:
                raise SidecarError(f"{self.name}: no response within {timeout:.0f} s")

    def poll(self) -> bool:
        try:
            return bool(self.rconn.poll(0))
        except (OSError, ValueError, EOFError):
            return False

    def stop(self, timeout: float = 10.0) -> Optional[int]:
        if self.proc is None or self.stopped:
            return getattr(self.proc, "exitcode", None)
        self.stopped = True
        try:
            self.wconn.send_bytes(dumps(STOP))
        except Exception:  # noqa: BLE001
            pass
        self.proc.join(timeout)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(5.0)
        for c in (self.wconn, self.rconn):
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass
        return self.proc.exitcode


def stop_all() -> None:
    for sc in list(_LIVE):
        try:
            sc.stop()
        except Exception:  # noqa: BLE001
            pass


def parent_gone() -> bool:
    """Return True if this process has been reparented to init."""
    return os.getppid() == 1


def serve_loop(
    rx,
    tx,
    handle: Callable[[tuple], Any],
    idle: Optional[Callable[[], bool]] = None,
    tick: float = 2.0,
    threaded: bool = False,
) -> None:
    """Run a child's message loop until a stop message, a closed pipe or parent exit."""
    send_lock = threading.Lock()

    def reply(out):
        if out is not None:
            with send_lock:
                tx.send_bytes(dumps(out))

    if not threaded:
        while True:
            if idle is not None and not rx.poll(0):
                if idle():
                    continue
            if not rx.poll(tick):
                if parent_gone():
                    return
                continue
            try:
                buf = rx.recv_bytes()
            except (EOFError, OSError):
                return
            msg = loads(buf)
            if not isinstance(msg, tuple) or not msg:
                continue
            if msg[0] == STOP[0]:
                return
            reply(handle(msg))
        return

    import queue

    q: "queue.Queue" = queue.Queue()
    END = object()

    def reader():
        while True:
            try:
                if not rx.poll(tick):
                    if parent_gone():
                        break
                    continue
                buf = rx.recv_bytes()
            except (EOFError, OSError):
                break
            try:
                msg = loads(buf)
            except Exception:  # noqa: BLE001
                continue
            if isinstance(msg, tuple) and msg and msg[0] == STOP[0]:
                break
            q.put(msg)
        q.put(END)

    th = threading.Thread(target=reader, name="rosettafold3_opt-sidecar-reader", daemon=True)
    th.start()
    while True:
        try:
            msg = q.get(timeout=tick)
        except queue.Empty:
            if idle is not None:
                idle()
            continue
        if msg is END:
            return
        if not isinstance(msg, tuple) or not msg:
            continue
        reply(handle(msg))

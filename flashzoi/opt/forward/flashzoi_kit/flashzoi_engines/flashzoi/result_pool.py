"""Pooled host buffers for predict_tracks_fast results, with direct device-to-host copies."""

from __future__ import annotations
import math
import sys, threading
import numpy as np

try:
    import torch
except Exception:
    torch = None


class _Registered:
    __slots__ = ("arr",)

    def __init__(self, arr):
        self.arr = arr

    def __del__(self):
        try:
            torch.cuda.cudart().cudaHostUnregister(self.arr.ctypes.data)
        except Exception:
            pass


class ResultPool:
    """Size-keyed pool of pre-faulted host result buffers, recycled by refcount.

    With kind="registered", buffers are pinned with cudaHostRegister, since torch's pinned allocator
    would round sizes up.
    """

    def __init__(self, kind: str = "numpy", cap: int = 4):
        assert kind in ("numpy", "registered"), kind
        self.kind, self.cap = kind, cap
        self._pool = {}
        self._lock = threading.Lock()
        self.stats = dict(hits=0, allocs=0, overflow=0, checks=0)

    def _new(self, shape, dtype):
        if self.kind == "registered":
            assert torch is not None, "pinned memory needs torch"
            arr = np.empty(tuple(shape), dtype=dtype)
            arr.reshape(-1)[::1024] = 0
            rc = torch.cuda.cudart().cudaHostRegister(arr.ctypes.data, arr.nbytes, 0)
            assert int(rc) == 0, f"cudaHostRegister failed: {rc}"
            return dict(arr=arr, holder=_Registered(arr), backing="registered")
        arr = np.empty(tuple(shape), dtype=dtype)
        arr.reshape(-1)[::1024] = 0
        return dict(arr=arr, holder=None, backing="numpy-prefaulted")

    @staticmethod
    def _owner(entry):
        # Find the base array, whose refcount includes the caller's views.
        o = entry["arr"]
        while isinstance(getattr(o, "base", None), np.ndarray):
            o = o.base
        return o

    @classmethod
    def _refs(cls, entry) -> int:
        return sys.getrefcount(cls._owner(entry))

    def take(self, shape, dtype=np.float32):
        n = math.prod(shape)
        key = (n.bit_length(), np.dtype(dtype).str)

        def lend(e):
            arr = e["arr"][:n].reshape(shape)
            return arr, dict(e, arr=arr)

        with self._lock:
            lst = self._pool.setdefault(key, [])
            fitting = [e for e in lst if e["arr"].size >= n]
            for e in fitting:
                self.stats["checks"] += 1
                # Reuse if only the pool holds a reference. Results overwrite every byte, so skip zeroing.
                if self._refs(e) <= e["baseline"]:
                    self.stats["hits"] += 1
                    return lend(e)
            if len(fitting) >= self.cap:
                self.stats["overflow"] += 1
                arr = np.empty(shape, dtype=dtype)
                return arr, dict(arr=arr, holder=None, backing="fresh-np.empty(overflow)", baseline=None)
            e = self._new([n if len(fitting) == len(lst) else 2 ** key[0]], dtype)
            lst.append(e)
            e["baseline"] = self._refs(e)
            self.stats["allocs"] += 1
            return lend(e)


def land_direct(out_entry, k: int, ys, side, main):
    """Copy ys into slot k of the pinned result buffer on the side stream.

    Return an event recorded after the copy. The caller must wait on it before returning the array.
    """
    assert torch is not None and out_entry["backing"] == "registered", out_entry.get("backing")
    t = torch.from_numpy(out_entry["arr"])
    ev_f = torch.cuda.Event()
    ev_f.record(main)
    with torch.cuda.stream(side):
        side.wait_event(ev_f)
        t[:, k : k + 1].copy_(ys, non_blocking=True)
        ev_c = torch.cuda.Event()
        ev_c.record(side)
    return ev_c

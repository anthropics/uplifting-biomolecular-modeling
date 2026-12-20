"""Host-memory pair tensors, pinned host buffer pools, and a layer_norm row-split guard.

The guard exists because some torch builds give wrong results for layer_norm on very large inputs.
"""

from __future__ import annotations

import functools
import threading
from typing import Any, Dict, Optional, Sequence, Tuple

from . import Ledger, MemLeverRefused, row_blocks
from .torch_rowchunk import torch_module

__all__ = [
    "PinPool", "PinRefused", "PIN_REFUSALS", "host_mem_available_bytes", "PinnedPool", "HostPair", "HostChunks",
    "chunk_bytes", "chunk_sizes", "ENV_CHUNK_GIB", "ln_rowsplit", "LayerNormGuard", "LN_LIMIT_DEFAULT", "GiB",
]

LN_LIMIT_DEFAULT = 1 << 31


GiB = 1 << 30
PIN_REFUSALS = {
    "pin_budget_exceeded": "the pinned total would exceed the pool's byte budget",
    "host_ram_insufficient": "request + reserve exceeds the host's MemAvailable",
    "host_ram_unknown": "MemAvailable could not be read (/proc/meminfo)",
    "pin_alloc_failed": "the driver failed to page-lock the buffer",
}


class PinRefused(MemLeverRefused):
    """PinPool allocation error whose `kind` is a key of PIN_REFUSALS."""

    def __init__(self, lever: str, kind: str, reason: str, **details: Any):
        super().__init__(lever, f"{kind}: {reason}")
        self.kind, self.details = str(kind), dict(details)
        self.detail = str(reason)


def host_mem_available_bytes(meminfo: str = "/proc/meminfo", lever: str = "pinpool") -> int:
    """Return MemAvailable from /proc/meminfo in bytes."""
    try:
        with open(meminfo) as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError as e:
        raise PinRefused(lever, "host_ram_unknown", f"{meminfo}: {e}") from None
    raise PinRefused(lever, "host_ram_unknown", f"{meminfo} has no MemAvailable line")


class PinPool:
    """Allocate host buffers, pinned by default, under an optional byte budget.

    Pinning can also be limited by free RAM. Rejected allocations raise PinRefused unless
    `pageable=True`, which returns a pageable buffer instead.
    """

    def __init__(
        self,
        max_bytes: Optional[int] = None,
        *,
        reserve_bytes: Optional[int] = None,
        pin: bool = True,
        pageable: bool = False,
        lever: str = "pinpool",
        avail=None,
    ):
        self.max_bytes = None if max_bytes is None else int(max_bytes)
        self.reserve_bytes = None if reserve_bytes is None else int(reserve_bytes)
        self.pin = bool(pin)
        self.pageable = bool(pageable)
        self.lever = str(lever)
        self._avail = avail if avail is not None else (lambda: host_mem_available_bytes(lever=self.lever))
        self.bytes_now = 0
        self.bytes_peak = 0
        self.n_alloc = 0
        self.n_pageable = 0
        self.events: list = []
        self._live: Dict[int, int] = {}
        self._lock = threading.RLock()

    def alloc(self, shape: Sequence[int], dtype: Any, tag: str = "buf", pin: Optional[bool] = None) -> Any:
        return self.alloc_counted(shape, dtype, tag, pin)[0]

    def alloc_counted(
        self, shape: Sequence[int], dtype: Any, tag: str = "buf", pin: Optional[bool] = None
    ) -> Tuple[Any, Optional[str]]:
        """Like `alloc`, but also return the reason for any fallback to pageable memory."""
        torch = torch_module(self.lever)
        shape = tuple(int(s) for s in shape)
        numel = 1
        for s in shape:
            numel *= s
        nbytes = numel * int(torch.empty((), dtype=dtype).element_size())
        pin = self.pin if pin is None else bool(pin)
        gb = round(nbytes / GiB, 3)
        with self._lock:  # Reserve before allocating so concurrent callers respect the budget.
            if self.max_bytes is not None and self.bytes_now + nbytes > self.max_bytes:
                return self._deny(
                    torch,
                    shape,
                    dtype,
                    "pin_budget_exceeded",
                    f"{tag}: pinned total would exceed pin_max_gb",
                    tag=tag,
                    request_gb=gb,
                    pinned_gb=round(self.bytes_now / GiB, 3),
                    pin_max_gb=round(self.max_bytes / GiB, 3),
                )
            self.bytes_now += nbytes
        try:
            if pin:
                if self.reserve_bytes is not None:
                    avail = int(self._avail())
                    if nbytes + self.reserve_bytes > avail:
                        raise PinRefused(
                            self.lever,
                            "host_ram_insufficient",
                            f"{tag}: request + host_reserve_gb exceeds MemAvailable",
                            tag=tag,
                            request_gb=gb,
                            avail_gb=round(avail / GiB, 3),
                            host_reserve_gb=round(self.reserve_bytes / GiB, 3),
                        )
                try:
                    t = torch.empty(shape, dtype=dtype, pin_memory=True)
                except RuntimeError as e:
                    raise PinRefused(
                        self.lever, "pin_alloc_failed", f"{tag}: {str(e)[:160]}", tag=tag, request_gb=gb
                    ) from None
            else:
                t = torch.empty(shape, dtype=dtype)
        except BaseException as exc:
            with self._lock:
                self.bytes_now -= nbytes
            if isinstance(exc, PinRefused):
                return self._deny(torch, shape, dtype, exc.kind, exc.detail, **exc.details)
            raise
        with self._lock:
            self.bytes_peak = max(self.bytes_peak, self.bytes_now)
            self.n_alloc += 1
            self._live[id(t)] = nbytes
        return t, None

    def _deny(self, torch, shape, dtype, kind: str, reason: str, **details):
        if not self.pageable:
            raise PinRefused(self.lever, kind, reason, **details)
        with self._lock:
            self.n_pageable += 1
            if all(e["kind"] != kind for e in self.events):
                self.events.append({"kind": kind, "reason": reason, **details})
        return torch.empty(shape, dtype=dtype), kind

    def live(self) -> Tuple[int, int]:
        with self._lock:
            return len(self._live), int(sum(self._live.values()))

    def release(self, t) -> None:
        with self._lock:
            self.bytes_now -= self._live.pop(id(t), 0)


class PinnedPool:
    """Deprecated host buffer cache keyed by `(numel, dtype)`, built on PinPool.

    Calls with the same key share one buffer.
    """

    def __init__(self, lever: str = "hostpair", pageable_ok: bool = False, ledger: Optional[Ledger] = None):
        self.lever = str(lever)
        self.pageable_ok = bool(pageable_ok)
        self.ledger = ledger
        self.pool = PinPool(None, pageable=self.pageable_ok, lever=self.lever)
        self._lock = threading.Lock()
        self._bufs: Dict[Tuple[int, Any], Any] = {}
        self._pinned: Dict[Tuple[int, Any], bool] = {}

    def get(self, shape: Sequence[int], dtype: Any = None, pin: bool = True) -> Any:
        torch = torch_module(self.lever)
        dtype = dtype or torch.float32
        numel = 1
        for s in shape:
            numel *= int(s)
        key = (numel, dtype)
        with self._lock:
            buf = self._bufs.get(key)
            if buf is None:
                want_pin = bool(pin) and torch.cuda.is_available()
                try:
                    buf = self.pool.alloc((numel,), dtype, tag=f"{numel}x{dtype}", pin=want_pin)
                except PinRefused as r:
                    raise MemLeverRefused(
                        self.lever,
                        f"failed to allocate {numel * _itemsize(torch, dtype) / 2**30:.2f} GiB of pinned host memory "
                        f"({r.kind}: {r.detail[:120]}) and pageable_ok is not set",
                    ) from None
                pinned = bool(want_pin and buf.is_pinned())
                if pin and not pinned and self.ledger is not None:
                    self.ledger.count("host_pageable_buffers")
                self._bufs[key] = buf
                self._pinned[key] = pinned
                if self.ledger is not None:
                    self.ledger.count(
                        "host_pinned_bytes" if pinned else "host_pageable_bytes", numel * _itemsize(torch, dtype)
                    )
            return buf.view(*[int(s) for s in shape])

    def is_pinned(self, shape: Sequence[int], dtype: Any) -> bool:
        numel = 1
        for s in shape:
            numel *= int(s)
        return bool(self._pinned.get((numel, dtype), False))

    def bytes(self) -> int:
        torch = torch_module(self.lever)
        with self._lock:
            return sum(int(b.numel()) * _itemsize(torch, b.dtype) for b in self._bufs.values())

    def drop(self, key: Optional[Tuple[int, Any]] = None) -> None:
        with self._lock:
            keys = list(self._bufs) if key is None else [key]
            for k in keys:
                buf = self._bufs.pop(k, None)
                self._pinned.pop(k, None)
                if buf is not None:
                    self.pool.release(buf)


def _itemsize(torch, dtype) -> int:
    try:
        return int(torch.empty((), dtype=dtype).element_size())
    except Exception:  # noqa: BLE001
        return 4


def proc_mem() -> Dict[str, float]:
    """Return selected Vm* fields from /proc/self/status in GiB."""
    out: Dict[str, float] = {}
    try:
        with open("/proc/self/status", encoding="utf-8") as fh:
            for line in fh:
                k = line.split(":", 1)[0]
                if k in ("VmRSS", "VmHWM", "VmLck", "VmPin", "VmSize"):
                    out[k] = round(int(line.split()[1]) / (1024.0 * 1024.0), 3)  # kB to GiB
    except (OSError, ValueError, IndexError):
        pass
    return out


def host_cached_bytes(lever: str = "pool") -> Optional[Dict[str, int]]:
    torch = torch_module(lever)
    fn = getattr(getattr(torch, "cuda", None), "host_memory_stats", None)
    if fn is None:
        return None
    try:
        st = fn()
    except Exception:  # noqa: BLE001
        return None

    def pick(*names):
        for n in names:
            v = st.get(n)
            if isinstance(v, (int, float)):
                return int(v)
        return None

    alloc = pick("allocated_bytes.current", "allocated_bytes.allocated", "active_bytes.current")
    res = pick("reserved_bytes.current", "segment.current_bytes", "reserved_bytes.allocated")
    if alloc is None and res is None:
        return None
    return {"allocated": alloc if alloc is not None else -1, "reserved": res if res is not None else -1}


def host_cache_trim(lever: str = "pool") -> Dict[str, Any]:
    """Release torch's cached, unused pinned host blocks to the OS."""
    torch = torch_module(lever)
    call = None
    for name in ("_host_emptyCache", "_cuda_hostEmptyCache", "_cuda_host_emptyCache"):
        fn = getattr(torch._C, name, None)
        if callable(fn):
            call = name
            break
    if call is None:
        mem = getattr(getattr(torch, "cuda", None), "memory", None)
        fn = getattr(mem, "host_empty_cache", None) or getattr(getattr(torch, "cuda", None), "host_empty_cache", None)
        if callable(fn):
            call = "torch.cuda.host_empty_cache"
    before = host_cached_bytes(lever)
    rss0 = proc_mem().get("VmRSS")
    out: Dict[str, Any] = {
        "call": call,
        "available": call is not None,
        "ok": False,
        "error": None,
        "reserved_before": (before or {}).get("reserved"),
        "allocated_before": (before or {}).get("allocated"),
        "rss_before": rss0,
    }
    if call is None:
        out["error"] = "no host-allocator empty-cache binding in torch " + str(getattr(torch, "__version__", "?"))
        out["rss_after"] = rss0
        out["reserved_after"] = out["reserved_before"]
        return out
    try:
        import gc

        gc.collect()  # Free unreferenced tensors first so their pinned blocks can be released.
        fn()
        out["ok"] = True
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {str(e)[:160]}"
    after = host_cached_bytes(lever)
    out["reserved_after"] = (after or {}).get("reserved")
    out["allocated_after"] = (after or {}).get("allocated")
    out["rss_after"] = proc_mem().get("VmRSS")
    return out


class HostPair:
    """Pair tensor [..., N, N, C] held in host memory and copied to the device in blocks."""

    def __init__(
        self,
        shape: Sequence[int],
        dtype: Any = None,
        device: Any = "cuda",
        pool: Optional[PinnedPool] = None,
        ledger: Optional[Ledger] = None,
        row_dim: int = -3,
        lever: str = "hostpair",
    ):
        torch = torch_module(lever)
        self.lever = str(lever)
        self.shape = tuple(int(s) for s in shape)
        if len(self.shape) < 3:
            raise MemLeverRefused(lever, f"HostPair needs a pair shape [.., N, N, C], got {self.shape}")
        self.row_dim = row_dim % len(self.shape)
        self.col_dim = self.row_dim + 1
        if self.col_dim >= len(self.shape) - 1 or self.shape[self.row_dim] != self.shape[self.col_dim]:
            raise MemLeverRefused(
                lever, f"HostPair shape {self.shape} is not square on dims ({self.row_dim}, {self.col_dim})"
            )
        self.n = self.shape[self.row_dim]
        self.dtype = dtype or torch.float32
        self.device = torch.device(device)
        self.ledger = ledger
        self.pool = pool if pool is not None else PinnedPool(lever, ledger=ledger)
        self.t = self.pool.get(self.shape, self.dtype, pin=(self.device.type == "cuda"))
        self.pinned = self.pool.is_pinned(self.shape, self.dtype)
        self._stage_key = None

    @property
    def nbytes(self) -> int:
        return int(self.t.numel()) * int(self.t.element_size())

    def _count(self, key: str, t: Any) -> None:
        if self.ledger is not None:
            self.ledger.count(key, int(t.numel()) * int(t.element_size()))

    def rows(self, r0: int, r1: int, non_blocking: bool = False) -> Any:
        x = self.t.narrow(self.row_dim, r0, r1 - r0)
        self._count("h2d_bytes", x)
        return x.to(self.device, non_blocking=non_blocking)

    def put_rows(self, r0: int, r1: int, blk: Any, non_blocking: bool = False) -> None:
        dst = self.t.narrow(self.row_dim, r0, r1 - r0)
        if tuple(blk.shape) != tuple(dst.shape):
            raise MemLeverRefused(
                self.lever, f"put_rows({r0},{r1}): block {tuple(blk.shape)} != slab {tuple(dst.shape)}"
            )
        self._count("d2h_bytes", blk)
        dst.copy_(blk, non_blocking=non_blocking)

    def cols(self, c0: int, c1: int) -> Any:
        """Copy columns `c0:c1` to the device via a staging buffer."""
        src = self.t.narrow(self.col_dim, c0, c1 - c0)
        stage = self.pool.get(tuple(src.shape), self.dtype, pin=(self.device.type == "cuda"))
        if stage.data_ptr() == self.t.data_ptr():
            raise MemLeverRefused(
                self.lever, "cols(): staging buffer aliases the pair buffer (column block as large as the tensor)"
            )
        stage.copy_(src)
        self._count("h2d_bytes", stage)
        return stage.to(self.device)

    def put_cols(self, c0: int, c1: int, blk: Any) -> None:
        dst = self.t.narrow(self.col_dim, c0, c1 - c0)
        if tuple(blk.shape) != tuple(dst.shape):
            raise MemLeverRefused(
                self.lever, f"put_cols({c0},{c1}): block {tuple(blk.shape)} != slab {tuple(dst.shape)}"
            )
        self._count("d2h_bytes", blk)
        dst.copy_(blk)

    @classmethod
    def from_tensor(
        cls,
        z: Any,
        rows: int = 256,
        device: Any = None,
        pool: Optional[PinnedPool] = None,
        ledger: Optional[Ledger] = None,
        row_dim: int = -3,
        lever: str = "hostpair",
    ) -> "HostPair":
        torch = torch_module(lever)
        dev = (
            device
            if device is not None
            else (z.device if z.is_cuda else ("cuda" if torch.cuda.is_available() else "cpu"))
        )
        hp = cls(tuple(z.shape), z.dtype, dev, pool=pool, ledger=ledger, row_dim=row_dim, lever=lever)
        for r0, r1 in row_blocks(hp.n, rows):
            hp.put_rows(r0, r1, z.narrow(hp.row_dim, r0, r1 - r0))
        return hp

    def to_tensor(self, device: Any = None) -> Any:
        x = self.t.to(self.device if device is None else device)
        self._count("h2d_bytes", x)
        return x

    def free(self) -> None:
        key = (int(self.t.numel()), self.dtype)
        self.t = None
        self.pool.drop(key)


ENV_CHUNK_GIB = "ROWPAIR_PARK_CHUNK_GIB"  # Host chunk size in GiB. 0 means a single allocation.
CHUNK_GIB_DEFAULT = 8
CHUNK_TAIL_MIN = 64 << 20  # Smallest piece when splitting the tail of a chunked copy.


def chunk_bytes(chunk_gib=None, lever: str = "hostchunks") -> int:
    """Return the host chunk size in bytes from `chunk_gib` or ROWPAIR_PARK_CHUNK_GIB.

    0 means no chunking.
    """
    import os

    word = os.environ.get(ENV_CHUNK_GIB, "").strip() if chunk_gib is None else str(chunk_gib)
    if not word:
        return CHUNK_GIB_DEFAULT * GiB
    try:
        g = float(word)
    except ValueError:
        raise MemLeverRefused(
            lever, f"{ENV_CHUNK_GIB} must be a number of GiB (0 for a single allocation), got {word!r}"
        ) from None
    if g < 0:
        raise MemLeverRefused(lever, f"{ENV_CHUNK_GIB}={word!r}: must be >= 0")
    return int(g * GiB)


def next_pow2(n: int) -> int:
    n = int(n)
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def chunk_sizes(nbytes: int, chunk: int) -> list:
    """Return allocation sizes for a chunked host copy of `nbytes`.

    PyTorch's caching host allocator rounds pinned blocks up to a power of two, so the remainder is
    split into powers of two.
    """
    nbytes, chunk = int(nbytes), int(chunk)
    if nbytes <= 0:
        return []
    if chunk <= 0 or nbytes <= CHUNK_TAIL_MIN:
        return [nbytes]
    sizes = [chunk] * (nbytes // chunk)
    rest = nbytes - chunk * len(sizes)
    while rest > CHUNK_TAIL_MIN:
        p = 1 << (rest.bit_length() - 1)  # largest power of two <= rest
        sizes.append(p)
        rest -= p
    if rest > 0:
        sizes.append(CHUNK_TAIL_MIN)
    return sizes


class HostChunks:
    """Host copy of a contiguous tensor's bytes, held in `uint8` chunks.

    Copies are non-blocking by default, so synchronize before host reads or freeing device storage.
    """

    def __init__(
        self,
        nbytes: int,
        pool: "PinPool",
        *,
        pin: bool = True,
        chunk: Optional[int] = None,
        tag: str = "host_chunks",
        lever: str = "hostchunks",
    ):
        torch = torch_module(lever)
        self.lever, self.tag, self.pool = str(lever), str(tag), pool
        self.nbytes = int(nbytes)
        self.chunk = chunk_bytes(None, lever) if chunk is None else int(chunk)
        self.sizes = chunk_sizes(self.nbytes, self.chunk)
        self.chunks: list = []
        self.fallback: Optional[str] = None
        self.pinned = bool(pin)
        self.alloc_bytes = 0
        self.pinned_bytes = 0
        complete = False
        try:
            for i, sz in enumerate(self.sizes):
                t, kind = pool.alloc_counted((sz,), torch.uint8, tag=f"{tag}[{i}]", pin=bool(pin))
                self.chunks.append(t)
                self.alloc_bytes += sz
                is_pinned = bool(pin) and kind is None and bool(getattr(t, "is_pinned", lambda: False)())
                if is_pinned:
                    self.pinned_bytes += next_pow2(sz)
                else:
                    self.pinned = False
                if kind is not None and self.fallback is None:
                    self.fallback = str(kind)
            complete = True
        finally:
            if not complete:  # Release chunks already allocated if a later allocation fails.
                self.release()
        if not self.sizes:
            self.pinned = False
        self.where = (
            f"host_pageable:{self.fallback}"
            if self.fallback is not None
            else ("host_pinned" if self.pinned else "host")
        )

    @property
    def n_chunks(self) -> int:
        return len(self.chunks)

    def facts(self) -> Dict[str, Any]:
        return {
            "where": self.where,
            "fallback": self.fallback,
            "pinned": bool(self.pinned),
            "chunks": self.n_chunks,
            "gib": round(self.nbytes / GiB, 3),
            "alloc_gib": round(self.alloc_bytes / GiB, 3),
            "pinned_gib": round(self.pinned_bytes / GiB, 3),
            "chunk_gib": round(self.chunk / GiB, 3),
        }

    def _flat(self, t):
        if not t.is_contiguous():
            raise MemLeverRefused(
                self.lever, f"{self.tag}: a contiguous tensor is required (strides {tuple(t.stride())})"
            )
        torch = torch_module(self.lever)
        if t.dtype == torch.uint8:
            return t.reshape(-1)
        return t.detach().reshape(-1).view(torch.uint8)

    def _span(self, offset: int, n: int):
        offset, n = int(offset), int(n)
        if offset < 0 or n < 0 or offset + n > self.nbytes:
            raise MemLeverRefused(
                self.lever, f"{self.tag}: byte range [{offset}, {offset + n}) is outside [0, {self.nbytes})"
            )
        if self.released:
            raise MemLeverRefused(self.lever, f"{self.tag}: host copy already released")
        base, d = 0, 0
        for ch, sz in zip(self.chunks, self.sizes):
            if n <= 0:
                break
            if offset < base + sz:
                c0 = offset - base
                take = min(sz - c0, n)
                yield ch, c0, c0 + take, d, d + take
                d += take
                offset += take
                n -= take
            base += sz

    @property
    def released(self) -> bool:
        return bool(self.sizes) and not self.chunks

    def store_range(self, src, offset: int = 0, non_blocking: bool = True) -> None:
        flat = self._flat(src)
        for ch, c0, c1, d0, d1 in self._span(offset, int(flat.numel())):
            ch[c0:c1].copy_(flat[d0:d1], non_blocking=non_blocking)

    def load_range(self, dst, offset: int = 0, non_blocking: bool = True):
        flat = self._flat(dst)
        for ch, c0, c1, d0, d1 in self._span(offset, int(flat.numel())):
            flat[d0:d1].copy_(ch[c0:c1], non_blocking=non_blocking)
        return dst

    def store(self, t, non_blocking: bool = True) -> None:
        n = int(t.numel()) * int(t.element_size())
        if n != self.nbytes:
            raise MemLeverRefused(self.lever, f"{self.tag}: store of {n} B into a {self.nbytes} B host copy")
        self.store_range(t, 0, non_blocking)

    def load(self, t, non_blocking: bool = True):
        n = int(t.numel()) * int(t.element_size())
        if n != self.nbytes:
            raise MemLeverRefused(self.lever, f"{self.tag}: load of a {self.nbytes} B host copy into {n} B")
        return self.load_range(t, 0, non_blocking)

    def release(self) -> None:
        chunks, self.chunks = self.chunks, []
        for ch in chunks:
            self.pool.release(ch)


def ln_rowsplit(
    fn,
    x: Any,
    limit: int = LN_LIMIT_DEFAULT,
    *,
    dim: Optional[int] = None,
    per: Optional[int] = None,
    normalized_ndim: int = 1,
    ledger: Optional[Ledger] = None,
    key: str = "ln_guard_hits",
    lever: str = "ln_guard",
) -> Any:
    """Apply row-wise `fn` to `x` in blocks along a leading dim if `x.numel() >= limit`.

    Splitting a normalized dim is rejected because it would change the statistics.
    """
    torch = torch_module(lever)
    nd = int(normalized_ndim)
    if nd < 1:
        raise MemLeverRefused(lever, f"normalized_ndim must be >= 1 (got {normalized_ndim})")
    lead = x.dim() - nd
    if int(x.numel()) < int(limit) or lead < 1:
        return fn(x)
    d = dim
    if d is not None:
        d = d % x.dim()
        if d >= lead:
            raise MemLeverRefused(
                lever, f"split dim {dim} lies inside the normalized dims (last {nd} of shape {tuple(x.shape)})"
            )
    else:
        d = next((i for i, s in enumerate(x.shape[:lead]) if int(s) > 1), None)
        if d is None:
            return fn(x)
    n = int(x.shape[d])
    inner = int(x.numel()) // n
    rows = int(per) if per else max(1, (int(limit) // 2) // max(inner, 1))
    out = torch.empty_like(x)
    for r0, r1 in row_blocks(n, rows):
        out.narrow(d, r0, r1 - r0).copy_(fn(x.narrow(d, r0, r1 - r0)))
    if ledger is not None:
        ledger.count(key)
    return out


class LayerNormGuard:
    """Patch F.layer_norm to split calls of `limit` or more elements into row blocks.

    Before torch 2.13, layer_norm on GPU silently returns wrong results above 2**32 elements.
    """

    def __init__(self, limit: int = 1 << 32, lever: str = "ln_guard", ledger: Optional[Ledger] = None):
        self.limit = int(limit)
        self.lever = str(lever)
        self.ledger = ledger if ledger is not None else Ledger()
        self._orig = None

    def install(self) -> bool:
        torch = torch_module(self.lever)
        F = torch.nn.functional
        if getattr(F.layer_norm, "_opt_core_ln_guard", None) is not None:
            return False
        orig = F.layer_norm
        guard = self

        @functools.wraps(orig)
        def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):  # noqa: A002
            count = input.numel()
            if type(count) is not int or count < guard.limit:  # During tracing, numel() may not be an int.
                return orig(input, normalized_shape, weight, bias, eps)
            guard.ledger.count("ln_guard_hits")
            rows = input[None].flatten(0, -1 - len(normalized_shape))
            # Autocast can change the output dtype.
            out = orig(rows[:1], normalized_shape, weight, bias, eps).new_empty(rows.shape)
            for r0, r1 in row_blocks(len(rows), max(1, guard.limit // 32 // rows[0].numel())):
                out[r0:r1] = orig(rows[r0:r1], normalized_shape, weight, bias, eps)
            return out.view(input.shape)

        layer_norm._opt_core_ln_guard = guard
        layer_norm.__prepare_scriptable__ = lambda: orig  # torch.jit.script can't compile this wrapper
        self._orig = orig
        F.layer_norm = layer_norm
        return True

    def remove(self) -> bool:
        torch = torch_module(self.lever)
        F = torch.nn.functional
        if self._orig is None or getattr(F.layer_norm, "_opt_core_ln_guard", None) is not self:
            return False
        F.layer_norm = self._orig
        self._orig = None
        return True

    @property
    def hits(self) -> int:
        return int(self.ledger.get("ln_guard_hits", 0) or 0)

"""Offload pair tensors and module weights to pinned host memory.

The resident path copies a whole tensor or module to the GPU for each call. `stream_blocks` applies
`fn` to row or column blocks of a [..., N, N, C] tensor, copying blocks on a side stream. `fn` needs
to be block-separable: each output block depends only on its own input block.

Failed preconditions raise OffloadRefusal instead of falling back to pageable memory. Offload is
inference-only and cannot run under CUDA graph capture.

The resident path gives bit-identical results. Each `stream_blocks` call declares its exactness and
a reason.

Torch is imported inside functions so that this module imports without it.

Block-separable is necessary, not sufficient, for `bitwise`: a GEMM inside `fn` runs at M = block·N
instead of N·N and cuBLAS may select a different kernel (a different reduction order) — a
Hopper kernel switch was measured near M ≈ 1e6 rows.
"""

from __future__ import annotations

import ctypes
import math
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from .registry import EXACT_LABELS, Applied, Ctx, Refusal, RefusalError, refuse, register, setting_ref
from .torch_hostpair import GiB, PinPool as _PinPool, PinRefused, host_mem_available_bytes as _host_mem_available_bytes

LEVER = "host_park"
FAMILY = "offload"
SETTINGS = ("pin_max_gb", "min_tokens", "block", "window", "cols", "host_reserve_gb")

REFUSALS: Dict[str, str] = {
    "no_cuda": "a CUDA device is configured but torch reports no CUDA device",
    "bad_setting": "a setting is missing, malformed or out of range",
    "pin_budget_exceeded": "total pinned memory would exceed pin_max_gb (no fallback to pageable memory)",
    "host_ram_insufficient": (
        "a pinned allocation exceeds the host's MemAvailable minus host_reserve_gb (no fallback to "
        "pageable memory or swap)"
    ),
    "host_ram_unknown": "/proc/meminfo is not readable, so the required host RAM check cannot run",
    "pin_alloc_failed": "torch failed to pin the buffer (locked-memory limit), with no fallback to pageable memory",
    "cudart_unavailable": (
        "cols='pitched' requires cudaMemcpy2DAsync from libcudart, which was not found (use cols='rowloop' instead)"
    ),
    "cudart_error": "a cudaMemcpy2DAsync call returned a non-zero cudaError_t",
    "not_parked": "the name is not parked",
    "already_parked": "the name is already parked (restore or unpark it first)",
    "not_contiguous": "only contiguous tensors can be parked",
    "layout_unsupported": (
        "streaming requires a [..., N, N, C] tensor with equal token axes, a block dim of rows "
        "or cols, and dense blocks"
    ),
    "window_invalid": "block must be in [1, N] and window must be >= 2",
    "fn_shape_mismatch": "fn returned a block whose shape or dtype differs from its input block",
    "exact_unlabelled": "a streamed call must declare exact='bitwise', 'band' or 'measured' with a reason",
    "device_mismatch": "a tensor passed to host_park is on a different device than the configured one",
    "graphs": (
        "host offload copies cannot be used with CUDA graph capture (ctx.graphs is set or the "
        "current stream is capturing)"
    ),
    "grad_enabled": "host_park supports inference only, but autograd is enabled (run under torch.no_grad())",
    "not_applied": (
        "host_park was not applied on this ctx (add 'host_park' to the big mode and call mem.apply(...) first)"
    ),
    "closed": "the HostPark is closed and its buffers are released",
}

_COLS_MODES = ("pitched", "rowloop")


class OffloadRefusal(RefusalError):
    """Error raised when an offload precondition fails."""

    def __init__(self, kind: str, reason: str, **details: Any):
        assert kind in REFUSALS, kind
        self.name, self.reason, self.details = kind, reason, details
        super().__init__(refuse(LEVER, kind, reason, **details))

    def gate(self):
        """Return this error as a failed Gate."""
        from opt_core.gates import Gate

        return Gate(name=f"{LEVER}:{self.name}", ok=False, reason=self.reason, details=dict(self.details))


@dataclass(frozen=True)
class Settings:
    pin_max_gb: float
    min_tokens: int
    block: int = 256
    window: int = 2
    cols: str = "pitched"
    host_reserve_gb: float = 4.0
    device: str = "cuda"

    def __post_init__(self):
        if isinstance(self.pin_max_gb, bool) or not (isinstance(self.pin_max_gb, (int, float)) and self.pin_max_gb > 0):
            raise OffloadRefusal("bad_setting", "pin_max_gb must be a positive GiB value", pin_max_gb=self.pin_max_gb)
        if isinstance(self.min_tokens, bool) or not (isinstance(self.min_tokens, int) and self.min_tokens >= 0):
            raise OffloadRefusal("bad_setting", "min_tokens must be an int >= 0", min_tokens=self.min_tokens)
        if isinstance(self.block, bool) or not (isinstance(self.block, int) and self.block >= 1):
            raise OffloadRefusal("bad_setting", "block must be an int >= 1", block=self.block)
        if isinstance(self.window, bool) or not (isinstance(self.window, int) and self.window >= 2):
            raise OffloadRefusal("bad_setting", "window must be an int >= 2", window=self.window)
        if self.cols not in _COLS_MODES:
            raise OffloadRefusal("bad_setting", f"cols must be one of {_COLS_MODES}", cols=self.cols)
        if not (isinstance(self.host_reserve_gb, (int, float)) and self.host_reserve_gb >= 0):
            raise OffloadRefusal("bad_setting", "host_reserve_gb must be >= 0", host_reserve_gb=self.host_reserve_gb)
        if not (self.device == "cpu" or self.device == "cuda" or self.device.startswith("cuda:")):
            raise OffloadRefusal("bad_setting", "device must be 'cpu', 'cuda' or 'cuda:<i>'", device=self.device)

    @classmethod
    def from_ctx(cls, ctx: Ctx) -> "Settings":
        casts = {
            "pin_max_gb": float,
            "min_tokens": int,
            "block": int,
            "window": int,
            "cols": str,
            "host_reserve_gb": float,
        }
        vals: Dict[str, Any] = {}
        for key in SETTINGS:
            v = ctx.setting(LEVER, key, None, cast=casts[key])
            if v is not None:
                vals[key] = v
        missing = [k for k in ("pin_max_gb", "min_tokens") if k not in vals]
        if missing:
            raise OffloadRefusal(
                "bad_setting",
                "required settings are missing (the big mode must set them)",
                missing=missing,
                settings=[setting_ref(LEVER, m) for m in missing],
            )
        vals["device"] = ctx.hook(LEVER, "device", "cuda")
        return cls(**vals)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def host_mem_available_bytes(meminfo: str = "/proc/meminfo") -> int:
    """Return MemAvailable from /proc/meminfo in bytes."""
    try:
        return _host_mem_available_bytes(meminfo, lever=LEVER)
    except PinRefused as r:
        raise OffloadRefusal("host_ram_unknown", r.detail) from None


_CUDART: Dict[str, Any] = {"lib": None, "path": None, "tried": False}


def _loaded_cudart_paths() -> List[str]:
    """Return the paths of libcudart libraries mapped into this process."""
    paths: List[str] = []
    try:
        with open("/proc/self/maps") as fh:
            for line in fh:
                parts = line.split()
                p = parts[-1] if len(parts) >= 6 else ""
                if "libcudart" in os.path.basename(p) and p not in paths:
                    paths.append(p)
    except OSError:
        pass
    return paths


def cudart() -> Tuple[Any, str]:
    """Load libcudart and bind cudaMemcpy2DAsync, preferring a copy already loaded."""
    if _CUDART["tried"]:
        if _CUDART["lib"] is None:
            raise OffloadRefusal(
                "cudart_unavailable", "no libcudart with cudaMemcpy2DAsync loadable via ctypes", tried=_CUDART["path"]
            )
        return _CUDART["lib"], _CUDART["path"]
    _CUDART["tried"] = True
    cands = _loaded_cudart_paths()
    try:
        import nvidia.cuda_runtime as ncr  # type: ignore

        d = os.path.join(os.path.dirname(ncr.__file__), "lib")
        cands += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.startswith("libcudart.so")]
    except Exception:
        pass
    try:
        import torch

        d = os.path.join(os.path.dirname(torch.__file__), "lib")
        cands += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.startswith("libcudart")]
    except Exception:
        pass
    cands += ["libcudart.so.13", "libcudart.so.12", "libcudart.so"]
    tried = []
    for c in cands:
        try:
            lib = ctypes.CDLL(c)
            f = lib.cudaMemcpy2DAsync
            f.restype = ctypes.c_int
            f.argtypes = [
                ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                ctypes.c_int, ctypes.c_void_p,
            ]
            _CUDART["lib"], _CUDART["path"] = lib, c
            return lib, c
        except Exception:
            tried.append(c)
    _CUDART["path"] = tried
    raise OffloadRefusal("cudart_unavailable", "no libcudart with cudaMemcpy2DAsync loadable via ctypes", tried=tried)


_H2D, _D2H = 1, 2  # cudaMemcpyKind


def memcpy2d_async(
    dst_ptr: int, dpitch: int, src_ptr: int, spitch: int, width: int, height: int, kind: int, stream: int
) -> None:
    """Issue one cudaMemcpy2DAsync of `height` rows of `width` bytes."""
    lib, _ = cudart()
    rc = lib.cudaMemcpy2DAsync(
        ctypes.c_void_p(dst_ptr), ctypes.c_size_t(dpitch), ctypes.c_void_p(src_ptr), ctypes.c_size_t(spitch),
        ctypes.c_size_t(width), ctypes.c_size_t(height), ctypes.c_int(kind), ctypes.c_void_p(stream),
    )
    if rc != 0:
        raise OffloadRefusal(
            "cudart_error", "cudaMemcpy2DAsync failed", cudaError=int(rc), memcpy_kind=kind, width=width, height=height
        )


def _dense_block(t3) -> bool:
    """Return whether `t3` is 3-D with its last two dims contiguous, as pitched copies require."""
    return t3.dim() == 3 and t3.stride(2) == 1 and t3.stride(1) == t3.shape[2]


class _Streams:
    """Manage a CUDA side stream for copies. All methods are no-ops on CPU."""

    def __init__(self, device: str):
        self.cuda = device != "cpu"
        if self.cuda:
            import torch

            self.torch = torch
            self.dev = torch.device(device)
            self.copy = torch.cuda.Stream(device=self.dev)
        else:
            self.torch = None
            self.dev = None
            self.copy = None

    def compute(self):
        return self.torch.cuda.current_stream(self.dev) if self.cuda else None

    def event(self):
        return self.torch.cuda.Event() if self.cuda else None

    def record(self, ev, stream):
        if self.cuda:
            ev.record(stream)

    def wait(self, stream, ev):
        if self.cuda:
            stream.wait_event(ev)

    def fence(self, src, dst):
        """Make stream `dst` wait for `src`, so `dst` can use buffers allocated on `src`."""
        if self.cuda and src is not dst:
            ev = self.event()
            ev.record(src)
            dst.wait_event(ev)

    @contextmanager
    def on(self, stream):
        if self.cuda:
            with self.torch.cuda.stream(stream):
                yield
        else:
            yield

    def raw(self, stream) -> int:
        return int(stream.cuda_stream) if self.cuda else 0

    def sync(self, stream):
        if self.cuda:
            stream.synchronize()


class PinPool(_PinPool):
    """Pinned buffer pool capped by `pin_max_gb` and available host RAM, with no pageable fallback."""

    def __init__(self, settings: Settings):
        super().__init__(
            int(settings.pin_max_gb * GiB),
            reserve_bytes=int(settings.host_reserve_gb * GiB),
            pin=settings.device != "cpu",
            pageable=False,
            lever=LEVER,
            avail=lambda: host_mem_available_bytes(),
        )
        self.s = settings

    def alloc(self, shape: Sequence[int], dtype, tag: str):
        try:
            return super().alloc(shape, dtype, tag)
        except PinRefused as r:
            if r.kind == "pin_budget_exceeded":
                raise OffloadRefusal("pin_budget_exceeded", r.detail, **r.details) from None
            if r.kind == "host_ram_insufficient":
                raise OffloadRefusal("host_ram_insufficient", r.detail, **r.details) from None
            if r.kind == "host_ram_unknown":
                raise OffloadRefusal("host_ram_unknown", r.detail, **r.details) from None
            if r.kind == "pin_alloc_failed":
                raise OffloadRefusal("pin_alloc_failed", r.detail, **r.details) from None
            raise OffloadRefusal(r.kind, r.detail, **r.details) from None


class HostTensor:
    """Tensor in pinned host memory that can be copied to the GPU whole or in blocks.

    Block copies need the layout [..., N, N, C]. Copies are asynchronous, so synchronize the stream
    before reading `host` after a put.
    """

    def __init__(self, park: "HostPark", name: str, host, shape: Tuple[int, ...], dtype):
        self.park, self.name, self.host, self.shape, self.dtype = park, name, host, tuple(shape), dtype
        self.pinned = park.pool.pin
        self.nbytes = host.numel() * host.element_size()

    def _pair_dims(self) -> Tuple[int, int, int, int]:
        """Return (B, N, N, C) with leading dims flattened into B."""
        if len(self.shape) < 3 or self.shape[-3] != self.shape[-2]:
            raise self.park._refuse(
                "layout_unsupported", "rows/cols need [..., N, N, C]", name=self.name, shape=self.shape
            )
        b = int(math.prod(self.shape[:-3])) if len(self.shape) > 3 else 1
        return b, self.shape[-3], self.shape[-2], self.shape[-1]

    def _flat(self):
        b, n, _, c = self._pair_dims()
        return self.host.view(b, n, n, c)

    def _out(self, shape, out, stream):
        """Return `out`, or allocate a GPU buffer that `stream` can use.

        Callers that pass `out` must handle stream synchronization themselves.
        """
        import torch

        st = self.park.streams
        if out is not None:
            return out
        g = torch.empty(shape, dtype=self.dtype, device=self.park.device)
        st.fence(st.compute(), stream)
        return g

    def to_device(self, stream=None):
        """Copy the whole host tensor to the GPU."""
        st = self.park.streams
        stream = stream or st.compute()
        with st.on(stream):
            g = self.host.to(self.park.device, non_blocking=True, copy=True)
        self.park._moved(h2d=self.nbytes)
        return g

    def put(self, g, stream=None) -> None:
        """Copy a GPU tensor back into the host buffer."""
        self.park._check_like(self, g)
        st = self.park.streams
        stream = stream or st.compute()
        with st.on(stream):
            self.host.copy_(g, non_blocking=True)
        self.park._moved(d2h=self.nbytes)

    def _check_out(self, out, shape) -> None:
        if out is not None and (tuple(out.shape) != tuple(shape) or out.dtype != self.dtype):
            raise self.park._refuse(
                "fn_shape_mismatch",
                "out buffer differs from the block's shape/dtype",
                want=(tuple(shape), str(self.dtype)),
                got=(tuple(out.shape), str(out.dtype)),
            )

    def rows(self, i0: int, i1: int, out=None, stream=None):
        """Copy the row block [..., i1-i0, N, C] to the GPU asynchronously."""
        b, n, _, c = self._pair_dims()
        st = self.park.streams
        stream = stream or st.compute()
        h = self._flat()
        self._check_out(out, (b, i1 - i0, n, c))
        out = self._out((b, i1 - i0, n, c), out, stream)
        with st.on(stream):
            for k in range(b):
                out[k].copy_(h[k, i0:i1], non_blocking=True)
        self.park._moved(h2d=out.numel() * out.element_size())
        return out.view(self.shape[:-3] + (i1 - i0, n, c))

    def put_rows(self, i0: int, i1: int, g, stream=None) -> None:
        """Copy a row block back to the host asynchronously."""
        b, n, _, c = self._pair_dims()
        st = self.park.streams
        stream = stream or st.compute()
        h = self._flat()
        gv = g.reshape(b, i1 - i0, n, c)
        with st.on(stream):
            for k in range(b):
                h[k, i0:i1].copy_(gv[k], non_blocking=True)
        self.park._moved(d2h=g.numel() * g.element_size())

    def cols(self, j0: int, j1: int, out=None, stream=None):
        """Copy the column block [..., N, j1-j0, C] to the GPU asynchronously."""
        b, n, _, c = self._pair_dims()
        st = self.park.streams
        stream = stream or st.compute()
        h = self._flat()
        w = j1 - j0
        self._check_out(out, (b, n, w, c))
        out = self._out((b, n, w, c), out, stream)
        es = self.host.element_size()
        if not st.cuda:
            for k in range(b):
                out[k].copy_(h[k, :, j0:j1])
        elif self.park.cols_mode == "pitched":
            for k in range(b):
                if not _dense_block(out[k]):
                    raise self.park._refuse(
                        "layout_unsupported",
                        "column block destination is not dense over [w, C]",
                        strides=tuple(out[k].stride()),
                    )
                memcpy2d_async(
                    out[k].data_ptr(), out[k].stride(0) * es, h[k].data_ptr() + j0 * c * es, h[k].stride(0) * es,
                    w * c * es, n, _H2D, st.raw(stream),
                )
        else:
            with st.on(stream):
                for k in range(b):
                    for i in range(n):
                        out[k, i].copy_(h[k, i, j0:j1], non_blocking=True)
        self.park._moved(h2d=out.numel() * out.element_size())
        return out.view(self.shape[:-3] + (n, w, c))

    def put_cols(self, j0: int, j1: int, g, stream=None) -> None:
        """Copy a column block back to the host asynchronously.

        Pitched copies require the last two dims of `g` to be contiguous.
        """
        b, n, _, c = self._pair_dims()
        st = self.park.streams
        stream = stream or st.compute()
        h = self._flat()
        w = j1 - j0
        gv = g.reshape(b, n, w, c)
        es = self.host.element_size()
        if not st.cuda:
            for k in range(b):
                h[k, :, j0:j1].copy_(gv[k])
        elif self.park.cols_mode == "pitched":
            for k in range(b):
                src = gv[k]
                if not _dense_block(src):
                    raise self.park._refuse(
                        "layout_unsupported",
                        "column block source is not dense over [w, C]",
                        strides=tuple(src.stride()),
                    )
                memcpy2d_async(
                    h[k].data_ptr() + j0 * c * es, h[k].stride(0) * es, src.data_ptr(), src.stride(0) * es,
                    w * c * es, n, _D2H, st.raw(stream),
                )
        else:
            with st.on(stream):
                for k in range(b):
                    for i in range(n):
                        h[k, i, j0:j1].copy_(gv[k, i], non_blocking=True)
        self.park._moved(d2h=g.numel() * g.element_size())

    def block(self, dim: str, a: int, b: int, out=None, stream=None):
        return self.rows(a, b, out, stream) if dim == "rows" else self.cols(a, b, out, stream)

    def put_block(self, dim: str, a: int, b: int, g, stream=None) -> None:
        (self.put_rows if dim == "rows" else self.put_cols)(a, b, g, stream)


class ModulePark:
    """Module parameters or buffers offloaded to pinned host memory and loaded to the GPU per call.

    Inference only: the GPU copies are dropped after each call, never written back.
    """

    def __init__(self, park: "HostPark", name: str, module, what: str):
        self.park, self.name, self.module, self.what = park, name, module, what
        self.entries: List[Tuple[str, Any, Any]] = []
        self.nbytes = 0
        self._hooks: List[Any] = []
        self._dev: List[Any] = []

    def _tensors(self):
        if self.what in ("parameters", "all"):
            for n, p in self.module.named_parameters():
                yield n, p
        if self.what in ("buffers", "all"):
            for n, b in self.module.named_buffers():
                yield n, b

    def resident_enter(self):
        import torch

        st = self.park.streams
        comp = st.compute()
        side = st.copy if st.cuda else None
        devs = [torch.empty(h.shape, dtype=h.dtype, device=self.park.device) for _, _, h in self.entries]
        st.fence(comp, side)
        ev = st.event()
        with st.on(side):
            for d, (_, _, h) in zip(devs, self.entries):
                d.copy_(h, non_blocking=True)
        st.record(ev, side)
        st.wait(comp, ev)
        for (_, t, _), d in zip(self.entries, devs):
            t.data = d
        self._dev = devs
        self.park._moved(h2d=self.nbytes)

    def resident_exit(self):
        for _, t, h in self.entries:
            t.data = h
        self._dev = []

    @contextmanager
    def resident(self):
        self.resident_enter()
        try:
            yield self.module
        finally:
            self.resident_exit()


class HostPark:
    """Offloaded tensors and modules sharing one pinned-memory budget and one copy stream."""

    def __init__(self, settings: Settings, tag: str = LEVER, ctx: Optional[Ctx] = None):
        self.s = settings
        self.tag = tag
        self.ctx = ctx
        self.device = settings.device
        self.cols_mode = settings.cols
        self.pool = PinPool(settings)
        self.streams: Optional[_Streams] = None
        self.tensors: Dict[str, HostTensor] = {}
        self.modules: Dict[str, ModulePark] = {}
        self.events: List[Dict[str, Any]] = []
        self.refusals: List[Dict[str, Any]] = []
        self.checks: List[Dict[str, Any]] = []
        self.lines: List[str] = []
        self.gate_crossed: Optional[bool] = None
        self.first_refusal: Optional[str] = None
        self.h2d_bytes = 0
        self.d2h_bytes = 0
        self.cudart_path: Optional[str] = None
        self.closed = False
        self._t0 = time.time()

    def _event(self, kind: str, **kw: Any) -> None:
        self.events.append({"event": kind, "t": round(time.time() - self._t0, 3), **kw})

    def _refuse(self, kind: str, reason: str, **details: Any) -> OffloadRefusal:
        r = OffloadRefusal(kind, reason, **details)
        self._note(r)
        return r

    def _note(self, r: OffloadRefusal) -> None:
        self.refusals.append({"name": r.name, "reason": r.reason, "details": r.details})
        if self.first_refusal is None:
            self.first_refusal = r.name
        rec = getattr(self.ctx, "record", None)
        if rec is not None and hasattr(rec, "note"):
            rec.note(f"{LEVER} refused:{r.name}: {r.reason}")

    @property
    def mode_ran(self) -> Optional[str]:
        """Return the offload paths that ran, or the reason none did, if known."""
        if self.lines:
            return "+".join(self.lines)
        if self.first_refusal is not None:
            return f"refused:{self.first_refusal}"
        if self.gate_crossed is False:
            return "below_gate"
        return None

    def _engaged(self, line: str) -> None:
        if line not in self.lines:
            self.lines.append(line)
        rec = getattr(self.ctx, "record", None)
        if rec is not None and hasattr(rec, "mark"):
            rec.mark(LEVER, detail=line)

    def _moved(self, h2d: int = 0, d2h: int = 0) -> None:
        self.h2d_bytes += h2d
        self.d2h_bytes += d2h

    def _open(self) -> None:
        if self.closed:
            raise self._refuse("closed", "HostPark.close() was called")

    def _check_like(self, ht: HostTensor, g) -> None:
        if tuple(g.shape) != ht.shape or g.dtype != ht.dtype:
            raise self._refuse(
                "fn_shape_mismatch",
                "tensor differs from the parked shape/dtype",
                name=ht.name,
                parked=(ht.shape, str(ht.dtype)),
                given=(tuple(g.shape), str(g.dtype)),
            )

    def _alloc(self, shape, dtype, tag: str):
        try:
            return self.pool.alloc(shape, dtype, tag)
        except OffloadRefusal as r:
            self._note(r)
            raise

    def check(self) -> None:
        """Check and record preconditions, raising on the first failure, then create the side stream."""
        import torch

        self._open()
        if self.ctx is not None and getattr(self.ctx, "graphs", False):
            raise self._refuse("graphs", "ctx.graphs is set: this mode uses CUDA graph capture")
        if self.device != "cpu":
            if not torch.cuda.is_available():
                raise self._refuse("no_cuda", f"settings.device={self.device} but torch.cuda.is_available() is False")
            self.checks.append(
                {"check": "cuda", "ok": True, "device": torch.cuda.get_device_name(torch.device(self.device))}
            )
            try:
                avail = host_mem_available_bytes()
            except OffloadRefusal as r:
                self._note(r)
                raise
            self.checks.append(
                {
                    "check": "host_ram",
                    "ok": True,
                    "avail_gb": round(avail / GiB, 2),
                    "reserve_gb": self.s.host_reserve_gb,
                }
            )
            if self.cols_mode == "pitched":
                try:
                    _, self.cudart_path = cudart()
                except OffloadRefusal as r:
                    self._note(r)
                    raise
                self.checks.append({"check": "cudart", "ok": True, "path": self.cudart_path})
        else:
            self.checks.append(
                {"check": "cpu_line", "ok": True, "note": "CPU mode: no pinning, no side streams, no memory savings"}
            )
        if self.streams is None:
            self.streams = _Streams(self.device)
        self._event("check", ok=True)

    def gate(self, n_tokens: int) -> bool:
        self._open()
        crossed = int(n_tokens) >= self.s.min_tokens
        self._event("gate", n_tokens=int(n_tokens), min_tokens=self.s.min_tokens, crossed=crossed)
        self.gate_crossed = crossed
        rec = getattr(self.ctx, "record", None)
        if not crossed and rec is not None and hasattr(rec, "skip"):
            rec.skip(LEVER, f"below_gate:{int(n_tokens)}/{self.s.min_tokens}")
        return crossed

    def _ready(self) -> _Streams:
        if self.streams is None:
            self.check()
        return self.streams  # type: ignore[return-value]

    def _check_device(self, t, what: str) -> None:
        import torch

        want = torch.device(self.device)
        if t.device.type != want.type or (want.index is not None and t.device.index not in (None, want.index)):
            raise self._refuse("device_mismatch", f"{what} is on {t.device}, settings.device={self.device}")

    def park(self, name: str, t, stream=None) -> HostTensor:
        """Copy a contiguous device tensor into a new pinned buffer under `name`.

        Synchronizes before returning, so the caller may free `t`.
        """
        self._open()
        st = self._ready()
        if name in self.tensors:
            raise self._refuse("already_parked", f"{name} is already parked", name=name)
        self._check_device(t, name)
        if getattr(t, "requires_grad", False):
            raise self._refuse("grad_enabled", f"{name} requires grad (host_park supports inference only)", name=name)
        if not t.is_contiguous():
            raise self._refuse("not_contiguous", f"{name} is not contiguous", name=name, strides=tuple(t.stride()))
        host = self._alloc(tuple(t.shape), t.dtype, name)
        stream = stream or st.compute()
        with st.on(stream):
            host.copy_(t, non_blocking=True)
        st.sync(stream)
        ht = HostTensor(self, name, host, tuple(t.shape), t.dtype)
        self.tensors[name] = ht
        self._moved(d2h=ht.nbytes)
        self._event(
            "park", name=name, shape=list(t.shape), dtype=str(t.dtype), gb=round(ht.nbytes / GiB, 4), pinned=ht.pinned
        )
        self._engaged("resident:tensor")
        return ht

    def park_like(self, name: str, shape: Sequence[int], dtype) -> HostTensor:
        self._open()
        self._ready()
        if name in self.tensors:
            raise self._refuse("already_parked", f"{name} is already parked", name=name)
        host = self._alloc(tuple(shape), dtype, name)
        ht = HostTensor(self, name, host, tuple(shape), dtype)
        self.tensors[name] = ht
        self._event(
            "park_like", name=name, shape=list(shape), dtype=str(dtype), gb=round(ht.nbytes / GiB, 4), pinned=ht.pinned
        )
        return ht

    def get(self, name: str) -> HostTensor:
        self._open()
        ht = self.tensors.get(name)
        if ht is None:
            raise self._refuse("not_parked", f"{name} is not parked", name=name, parked=sorted(self.tensors))
        return ht

    def unpark(self, name: str, stream=None):
        """Copy `name` back to the device, free its host buffer, and return the device tensor."""
        ht = self.get(name)
        g = ht.to_device(stream)
        self.release(name)
        self._event("unpark", name=name)
        return g

    def _quiesce(self) -> None:
        """Wait for copies on both streams before a pinned buffer is freed.

        PyTorch's pinned allocator does not track direct cudaMemcpy2DAsync calls.
        """
        st = self.streams
        if st is not None and st.cuda:
            st.sync(st.copy)
            st.sync(st.compute())

    def release(self, name: str) -> None:
        ht = self.get(name)
        self._quiesce()
        del self.tensors[name]
        self.pool.release(ht.host)
        ht.host = None
        self._event("release", name=name)

    def rename(self, old: str, new: str) -> None:
        ht = self.get(old)
        if new in self.tensors:
            raise self._refuse("already_parked", f"{new} is already parked", name=new)
        del self.tensors[old]
        ht.name = new
        self.tensors[new] = ht

    @contextmanager
    def resident(self, name: str, writeback: bool = True) -> Iterator[Any]:
        """Yield a device copy of an offloaded tensor, writing it back on exit if `writeback`."""
        ht = self.get(name)
        st = self.streams
        g = ht.to_device()
        self._event("resident_enter", name=name)
        try:
            yield g
        finally:
            if writeback:
                ht.put(g)
                st.sync(st.compute())
            self._event("resident_exit", name=name, writeback=writeback)
            del g

    def park_module(self, module, name: str, what: str = "parameters", hooks: bool = True) -> ModulePark:
        """Offload a module's tensors to pinned host memory, optionally with hooks that load them per forward."""
        self._open()
        self._ready()
        if name in self.modules:
            raise self._refuse("already_parked", f"module {name} is already parked", name=name)
        if what not in ("parameters", "buffers", "all"):
            raise self._refuse("bad_setting", "what must be parameters | buffers | all", what=what)
        mp = ModulePark(self, name, module, what)
        try:
            for qn, t in mp._tensors():
                self._check_device(t, f"{name}.{qn}")
                if not t.data.is_contiguous():
                    raise self._refuse("not_contiguous", f"{name}.{qn} is not contiguous", name=f"{name}.{qn}")
                host = self._alloc(tuple(t.shape), t.dtype, f"{name}.{qn}")
                host.copy_(t.data, non_blocking=False)
                mp.entries.append((qn, t, host))
                mp.nbytes += host.numel() * host.element_size()
        except OffloadRefusal:
            for _, _, h in mp.entries:
                self.pool.release(h)
            raise
        for _, t, host in mp.entries:
            t.data = host
        if hooks:
            mp._hooks.append(module.register_forward_pre_hook(lambda m, inp, mp=mp: mp.resident_enter()))
            mp._hooks.append(module.register_forward_hook(lambda m, inp, out, mp=mp: mp.resident_exit()))
        self.modules[name] = mp
        self._moved(d2h=mp.nbytes)
        self._event("park_module", name=name, what=what, n=len(mp.entries), gb=round(mp.nbytes / GiB, 4), hooks=hooks)
        self._engaged("resident:module")
        return mp

    def unpark_module(self, name: str) -> None:
        self._open()
        mp = self.modules.get(name)
        if mp is None:
            raise self._refuse("not_parked", f"module {name} is not parked", name=name, parked=sorted(self.modules))
        for h in mp._hooks:
            h.remove()
        for _, t, host in mp.entries:
            t.data = host.to(self.device, non_blocking=False, copy=True)
            self.pool.release(host)
        self._moved(h2d=mp.nbytes)
        del self.modules[name]
        self._event("unpark_module", name=name)

    def stream_blocks(
        self,
        fn: Callable,
        z,
        dim: str,
        block: Optional[int] = None,
        window: Optional[int] = None,
        out=None,
        exact: Optional[str] = None,
        reason: str = "",
    ) -> HostTensor:
        zt = self.get(z) if isinstance(z, str) else z
        ot = self.get(out) if isinstance(out, str) else out
        return stream_blocks(
            fn,
            zt,
            dim,
            self.s.block if block is None else block,
            self.s.window if window is None else window,
            out=ot,
            exact=exact,
            reason=reason,
        )

    def record(self) -> Dict[str, Any]:
        return {
            "lever": LEVER,
            "family": FAMILY,
            "tag": self.tag,
            "settings": self.s.as_dict(),
            "mode_ran": self.mode_ran,
            "ctx": self.ctx is not None,
            "lines_ran": list(self.lines),
            "gate_crossed": self.gate_crossed,
            "checks": list(self.checks),
            "events": list(self.events),
            "refusals": list(self.refusals),
            "pinned_peak_gb": round(self.pool.bytes_peak / GiB, 4),
            "pinned_now_gb": round(self.pool.bytes_now / GiB, 4),
            "pinned": self.pool.pin,
            "h2d_gb": round(self.h2d_bytes / GiB, 4),
            "d2h_gb": round(self.d2h_bytes / GiB, 4),
            "cudart": self.cudart_path,
            "parked": {
                n: {"shape": list(t.shape), "dtype": str(t.dtype), "gb": round(t.nbytes / GiB, 4)}
                for n, t in self.tensors.items()
            },
            "parked_modules": {
                n: {"what": m.what, "n": len(m.entries), "gb": round(m.nbytes / GiB, 4)}
                for n, m in self.modules.items()
            },
            "closed": self.closed,
        }

    def close(self) -> None:
        if self.closed:
            return
        self._quiesce()
        for name in list(self.modules):
            self.unpark_module(name)
        for name in list(self.tensors):
            self.release(name)
        self.closed = True
        self._event("close")


def describe() -> Dict[str, Any]:
    return {
        "name": LEVER,
        "family": FAMILY,
        "lines": {
            "resident": {
                "exact": "bitwise",
                "reason": "parking and restoring are byte copies, and the op runs on the device at its own shapes",
            },
            "streamed": {
                "exact": "declared per call (bitwise | band | measured)",
                "reason": (
                    "block-separable fn required; a GEMM in fn runs at M = block*N and cuBLAS may pick "
                    "another kernel — measured"
                ),
            },
        },
        "settings": list(SETTINGS),
        "hooks": ("device",),
        "refusals": sorted(REFUSALS),
        "exact_labels": list(EXACT_LABELS),
    }


def _applies(ctx: Ctx) -> Optional[Refusal]:
    """Check the offload preconditions without allocating. Return the failure, or None."""
    try:
        settings = Settings.from_ctx(ctx)
    except RefusalError as e:
        return e.refusal
    if getattr(ctx, "graphs", False):
        return refuse(LEVER, "graphs", REFUSALS["graphs"])
    if settings.device != "cpu":
        try:
            import torch
        except ImportError as e:
            return refuse(LEVER, "no_cuda", f"torch is not importable: {e}")
        if not torch.cuda.is_available():
            return refuse(LEVER, "no_cuda", f"device={settings.device} but torch.cuda.is_available() is False")
        try:
            host_mem_available_bytes()
            if settings.cols == "pitched":
                cudart()
        except RefusalError as e:
            return e.refusal
    return None


@register(
    LEVER,
    family=FAMILY,
    exact="measured",
    exact_reason=(
        "resident mode is bitwise exact, while streamed calls declare their exactness per call because cuBLAS may "
        "pick a different kernel for block shapes"
    ),
    applies=_applies,
    description=(
        "parking of pair tensors and module weights in pinned host memory, copied to the GPU per "
        "call or in row/column blocks"
    ),
    preconditions=tuple(REFUSALS),
    settings=SETTINGS,
)
def host_park(ctx: Ctx) -> Applied:
    """Build and check a HostPark from the ctx settings, and attach it as `ctx.host_park`."""
    settings = Settings.from_ctx(ctx)
    park = HostPark(settings, tag=ctx.tag, ctx=ctx)
    park.check()
    ctx.host_park = park
    return Applied(
        lever=LEVER,
        settings={**settings.as_dict(), "cudart": park.cudart_path, "pinned": park.pool.pin},
        sites=("ctx.host_park",),
        notes=["HostPark is available as ctx.host_park (use park_of(ctx)). park.record() returns the detailed record"],
        undo=park.close,
    )


def park_of(ctx: Ctx) -> "HostPark":
    park = getattr(ctx, "host_park", None)
    if park is None:
        raise OffloadRefusal("not_applied", REFUSALS["not_applied"], prefix=getattr(ctx, "prefix", None))
    return park


def stream_blocks(
    fn: Callable,
    z: HostTensor,
    dim: str,
    block: int,
    window: int,
    out: Optional[HostTensor] = None,
    exact: Optional[str] = None,
    reason: str = "",
) -> HostTensor:
    """Apply a block-separable `fn` to row or column blocks of an offloaded pair tensor.

    Results go to `out`, or back into `z` if `out` is None. Returns after all host copies complete.
    """
    import torch

    if not isinstance(z, HostTensor):
        raise OffloadRefusal("not_parked", f"z must be a parked HostTensor, got {type(z).__name__} (park it first)")
    park = z.park
    park._open()
    st = park._ready()
    if exact not in EXACT_LABELS or not str(reason or "").strip():
        raise park._refuse(
            "exact_unlabelled",
            f"exact={exact!r}, reason={reason!r}; declare one of {EXACT_LABELS} with a non-empty reason",
            fn=getattr(fn, "__name__", "?"),
        )
    if torch.is_grad_enabled():
        raise park._refuse("grad_enabled", "grad mode is on for a streamed call (run under torch.no_grad())")
    if st.cuda and torch.cuda.is_current_stream_capturing():
        raise park._refuse("graphs", "the current CUDA stream is capturing a graph")
    if dim not in ("rows", "cols"):
        raise park._refuse("layout_unsupported", "dim must be 'rows' or 'cols'", dim=dim)
    b, n, _, c = z._pair_dims()
    if block > n:
        park._event("block_clamped", block=block, N=n)
        block = n
    if block < 1 or window < 2:
        raise park._refuse(
            "window_invalid", "block must be >= 1 and window must be >= 2", block=block, window=window, N=n
        )
    if out is not None and (out.shape != z.shape or out.dtype != z.dtype):
        raise park._refuse(
            "fn_shape_mismatch",
            "out differs from z in shape/dtype",
            out=(out.shape, str(out.dtype)),
            z=(z.shape, str(z.dtype)),
        )
    dst = out if out is not None else z
    nb = math.ceil(n / block)
    lead = z.shape[:-3]
    bshape = (b, block, n, c) if dim == "rows" else (b, n, block, c)
    comp = st.compute()
    side = st.copy if st.cuda else None
    bufs = [torch.empty(bshape, dtype=z.dtype, device=park.device) for _ in range(window)]
    obufs = [torch.empty(bshape, dtype=z.dtype, device=park.device) for _ in range(window)]
    st.fence(comp, side)
    ready = [st.event() for _ in range(window)]
    done = [st.event() for _ in range(window)]
    written = [st.event() for _ in range(window)]
    used = [False] * window

    def bounds(k: int) -> Tuple[int, int]:
        return k * block, min(n, (k + 1) * block)

    def slot_view(buf, a: int, e: int):
        return buf[:, : e - a] if dim == "rows" else buf[:, :, : e - a]

    def issue_h2d(k: int) -> None:
        s = k % window
        a, e = bounds(k)
        if used[s]:
            st.wait(side, done[s])
        z.block(dim, a, e, out=slot_view(bufs[s], a, e), stream=side)
        st.record(ready[s], side)

    for k in range(min(window, nb)):
        issue_h2d(k)
    t0 = time.time()
    for k in range(nb):
        s = k % window
        a, e = bounds(k)
        st.wait(comp, ready[s])
        blk = slot_view(bufs[s], a, e).view(lead + ((e - a, n, c) if dim == "rows" else (n, e - a, c)))
        o = fn(blk, a, e)
        if not torch.is_tensor(o) or tuple(o.shape) != tuple(blk.shape) or o.dtype != blk.dtype:
            raise park._refuse(
                "fn_shape_mismatch",
                "fn must return a block of the input block's shape and dtype",
                k=k,
                got=(tuple(getattr(o, "shape", ())), str(getattr(o, "dtype", None))),
                want=(tuple(blk.shape), str(blk.dtype)),
            )
        if used[s]:
            st.wait(comp, written[s])
        oslot = slot_view(obufs[s], a, e)
        oslot.copy_(o.reshape(oslot.shape))
        del o
        st.record(done[s], comp)
        st.wait(side, done[s])
        dst.put_block(dim, a, e, oslot, stream=side)
        st.record(written[s], side)
        used[s] = True
        if k + window < nb:
            issue_h2d(k + window)
    if st.cuda:
        comp.wait_stream(side)
        st.sync(side)
    del bufs, obufs
    park._event(
        "stream",
        name=z.name,
        out=dst.name,
        dim=dim,
        block=block,
        window=window,
        n_blocks=nb,
        N=n,
        C=c,
        batch=b,
        exact=exact,
        reason=reason,
        cols_mode=park.cols_mode if dim == "cols" else None,
        s=round(time.time() - t0, 3),
    )
    park._engaged("streamed")
    return dst

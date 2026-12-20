"""Whole-forward CUDA graphs for `exact` mode, one per small batch shape.

A shape runs eagerly until a call has no self-check or memory fallback. The next call then tries to
capture it for replay. Replays match the eager forward bit for bit.
"""

from __future__ import annotations

import ctypes
import gc
import sys
import threading
import time
import weakref
from typing import Any, Callable

import torch
from torch import nn

from ..report import fallback, verbose, warning
from .patches import core_model

GRAPH_MAX_TOKENS = 2048  # Maximum B * L to capture. Graphs are faster on small batches.
CAPTURE_MARGIN = 1.25  # Free memory needed to capture: margin * eager footprint + fixed bytes.
CAPTURE_FIXED_BYTES = 512 << 20
_INPUT_KEYS = ("input_ids", "source_ids", "target_species")
_FLAG_FALSE_OK = ("output_attentions", "output_hidden_states")
_NONE_OK = ("labels", "output_probs", "loss_weight")
TAG = "[gpnstar-opt]"


def _default_notify(text: str) -> None:
    if verbose():
        print(f"{TAG} {text}", file=sys.stderr, flush=True)


def can_capture() -> bool:
    if torch.cuda.get_allocator_backend() != "cudaMallocAsync":
        return True
    fallback(
        "graph",
        "CUDA graphs are disabled with PyTorch's cudaMallocAsync allocator. Use the default allocator for full speed",
    )
    return False


class Pool:
    """CUDA graphs that share a memory pool and must run serially."""

    capturing = threading.RLock()

    def __init__(self):
        self.graphs, self.stream = weakref.WeakSet(), None

    def capture(self, function):
        if self.stream is None:  # Use a private stream, because a stream from torch.cuda.Stream() may be shared.
            handle, non_blocking = ctypes.c_void_p(), 1
            if error := ctypes.CDLL("libcuda.so.1").cuStreamCreate(ctypes.byref(handle), non_blocking):
                raise RuntimeError(f"cuStreamCreate failed with CUDA error {error}")
            self.stream = torch.cuda.ExternalStream(handle.value)
        with self.capturing:
            torch.cuda.synchronize()
            if sum(torch.cuda.memory_reserved(i) > 0 for i in range(torch.cuda.device_count())) == 1:
                torch.cuda.empty_cache()
            graph, reserved = torch.cuda.CUDAGraph(), torch.cuda.memory_reserved()
            collecting, previous = gc.isenabled(), torch.cuda.current_stream()
            try:
                gc.disable()  # Freeing another model's graphs would break the capture.
                # Thread-local capture mode lets a data loader thread keep pinning memory during capture.
                with torch.cuda.stream(self.stream):
                    try:  # End the capture even if Ctrl-C arrives as it begins or ends.
                        graph.capture_begin(
                            next((g.pool() for g in self.graphs), None), capture_error_mode="thread_local"
                        )
                        out = function()
                        graph.capture_end()
                    finally:
                        if torch.cuda.is_current_stream_capturing():
                            graph.capture_end()
                if collecting:
                    gc.enable()
            except BaseException:  # Ctrl-C can also interrupt the cleanup above.
                if collecting:
                    gc.enable()
                torch.cuda.set_stream(previous)
                graph.reset()
                raise
        self.graphs.add(graph)
        return graph, out, torch.cuda.memory_reserved() - reserved


class _Entry:
    __slots__ = (
        "key", "shape", "calls", "eager_calls", "clean", "graph", "static_in", "rest", "out", "failed", "capture_s",
        "pool_bytes", "need_bytes", "replays",
    )

    def __init__(self, key, shape):
        self.key = key
        self.shape = shape  # (B, L)
        self.calls = 0
        self.eager_calls = 0
        self.clean = False  # True if the last eager call ran without self-checks or low-memory fallbacks.
        self.graph = None
        self.static_in = None
        self.rest = None
        self.out = None
        self.failed = None
        self.capture_s = None
        self.pool_bytes = 0
        self.need_bytes = 0
        self.replays = 0


class ShapeGraphs:
    """Drop-in `model.forward` that replays a CUDA graph per eligible batch shape."""

    def __init__(
        self,
        model: nn.Module,
        inner: Callable,
        *,
        max_tokens: int = GRAPH_MAX_TOKENS,
        notify: Callable[[str], None] | None = None,
    ):
        self.model = model
        self.inner = inner
        self.max_tokens = int(max_tokens)
        self.notify = notify or _default_notify
        self.entries: dict[Any, _Entry] = {}
        self.pool = Pool()
        self.enabled = True
        self.n_eager = 0
        self.n_replay = 0

    def __call__(self, *args, **kwargs):
        e = self._entry_for(args, kwargs) if self.enabled else None
        if e is None:
            return self._eager_call(None, args, kwargs)
        e.calls += 1
        if e.graph is not None:
            return self._replay(e, kwargs)
        if e.failed is None and e.clean:
            ok = self._try_capture(e, kwargs)
            if ok:
                return self._replay(e, kwargs)
        return self._eager_call(e, args, kwargs)

    def _entry_for(self, args, kwargs) -> _Entry | None:
        if args or torch.is_grad_enabled() or self.model.training:
            return None
        try:
            ids, src, ts = kwargs["input_ids"], kwargs["source_ids"], kwargs["target_species"]
        except KeyError:
            return None
        for k, v in kwargs.items():
            if k in _INPUT_KEYS:
                continue
            if k in _FLAG_FALSE_OK and not v:
                continue
            if k in _NONE_OK and v is None:
                continue
            if k == "return_dict" and v in (None, True):
                continue
            return None
        if not (torch.is_tensor(ids) and torch.is_tensor(src) and torch.is_tensor(ts)):
            return None
        if not (ids.is_cuda and src.is_cuda and ts.is_cuda) or not (ids.device == src.device == ts.device):
            return None
        if (
            ids.dim() != 3
            or src.dim() != 3
            or ts.dim() != 2
            or ids.shape[:1] != ts.shape[:1]
            or ids.shape[:2] != src.shape[:2]
        ):
            return None
        B, L = int(ids.shape[0]), int(ids.shape[1])
        if B * L > self.max_tokens or B == 0:
            return None
        if torch.cuda.is_current_stream_capturing() or not can_capture():
            return None
        st = getattr(core_model(self.model), "_exact_state", None)
        if st is None or not st.clade_species:  # Capture needs the sync-free forward of `exact` mode.
            return None
        key = (
            B, L, int(ids.shape[2]), int(src.shape[2]), ids.dtype, src.dtype, ts.dtype, ids.device.index,
            bool(torch.is_inference_mode_enabled()),
            tuple(sorted((k, bool(v)) for k, v in kwargs.items() if k not in _INPUT_KEYS)),
        )
        e = self.entries.get(key)
        if e is None:
            e = _Entry(key, (B, L))
            self.entries[key] = e
        return e

    def _eager_call(self, e: _Entry | None, args, kwargs):
        st = getattr(core_model(self.model), "_exact_state", None)
        n_log = n_mf = None
        if e is not None and st is not None:
            self._route_for_capture(st, e.shape)
            n_log = len(st.validation_log or [])
            n_mf = sum((st.memory_fallbacks or {}).values())
            dev = kwargs["input_ids"].device
            alloc0 = torch.cuda.memory_allocated(dev)
        try:
            out = self.inner(*args, **kwargs)
        except torch.cuda.OutOfMemoryError:
            if not self._release_all("out of GPU memory"):
                raise
            warning(
                "the GPU ran out of memory, so this model's CUDA graphs are disabled. Running without "
                "them (slower, same output)."
            )
            out = None
        if out is None:  # Retry once after releasing the graph pools.
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            out = self.inner(*args, **kwargs)
        self.n_eager += 1
        if e is not None and st is not None:
            e.eager_calls += 1
            e.clean = (len(st.validation_log or []) == n_log) and (sum((st.memory_fallbacks or {}).values()) == n_mf)
            peak = torch.cuda.max_memory_allocated(dev)
            e.need_bytes = max(e.need_bytes, int(peak - alloc0))
        return out

    @staticmethod
    def _route_for_capture(st, shape) -> None:
        """Select a capturable K/V path (`p3b`, which skips deduplication) for this shape.

        Call before the shape's first forward so the self-check validates that path.
        """
        if st.dedup is True:
            m_stock = shape[0] * shape[1] * len(st.clade_species)
            if st.mode_override is None:
                st.mode_override = {}
            if st.mode_override.get(m_stock) is None:
                st.mode_override[m_stock] = "p3b"

    def _fits(self, e: _Entry, dev) -> tuple[bool, int, int]:
        free, _total = torch.cuda.mem_get_info(dev)
        free += max(0, torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev))
        need = int(CAPTURE_MARGIN * e.need_bytes) + CAPTURE_FIXED_BYTES
        return need <= free, need, int(free)

    def _try_capture(self, e: _Entry, kwargs) -> bool:
        dev = kwargs["input_ids"].device
        B, L = e.shape
        fits, need, free = self._fits(e, dev)
        if not fits:
            e.failed = f"capture_needs_{need >> 20}MiB_free_{free >> 20}MiB"
            self.notify(f"GRAPH state=ungraphed shape={B}x{L} reason={e.failed}")
            warning(
                f"a CUDA graph for batch shape {B}x{L} needs {need >> 20} MiB of GPU memory, but only {free >> 20} "
                "MiB is free. Running without it (slower, same output)."
            )
            return False
        t0 = time.perf_counter()
        err = None
        try:
            with torch.cuda.device(dev):
                self._capture(e, kwargs)
        except Exception as ex:  # noqa: BLE001  # Fall back to eager execution for this shape.
            err = ex
        if err is not None:
            e.graph = e.static_in = e.out = e.rest = None
            e.failed = (
                "capture_oom" if isinstance(err, torch.cuda.OutOfMemoryError) else "capture_error:" + type(err).__name__
            )
            gc.collect()
            try:
                torch.cuda.synchronize(dev)
            except Exception:  # noqa: BLE001
                pass
            torch.cuda.empty_cache()
            self.notify(f"GRAPH state=ungraphed shape={B}x{L} reason={e.failed} detail={_token(str(err))[:160]}")
            warning(
                f"could not capture a CUDA graph for batch shape {B}x{L} ({type(err).__name__}). Running without "
                "it (slower, same output)."
            )
            return False
        e.capture_s = time.perf_counter() - t0
        n = sum(1 for x in self.entries.values() if x.graph is not None)
        self.notify(
            f"GRAPH state=captured shape={B}x{L} cost_s={e.capture_s:.2f} "
            f"pool_mib={max(0, e.pool_bytes) >> 20} graphs={n}"
        )
        return True

    def _capture(self, e: _Entry, kwargs) -> None:
        # Clone the inputs as normal tensors so they stay writable in place.
        with torch.inference_mode(False), torch.no_grad():
            static_in = {k: kwargs[k].detach().clone() for k in _INPUT_KEYS}
        rest = {k: v for k, v in kwargs.items() if k not in _INPUT_KEYS}
        gc.collect()
        # Warm up before capturing, so that nothing is created lazily during the capture.
        self.inner(**static_in, **rest)
        gc.collect()
        g, out, e.pool_bytes = self.pool.capture(lambda: self.inner(**static_in, **rest))
        e.graph, e.static_in, e.rest, e.out = g, static_in, rest, out

    def _replay(self, e: _Entry, kwargs):
        sin = e.static_in
        ts = kwargs["target_species"]
        sts = sin["target_species"]
        # The graph has the captured species constants baked in.
        if ts.data_ptr() != sts.data_ptr() and not torch.equal(ts, sts):
            st = getattr(core_model(self.model), "_exact_state", None)
            raise ValueError(
                "gpnstar_opt: the exact mode's CUDA graphs require every target_species value to be "
                f"{getattr(st, 'target_index', 0)}"
            )
        for k in ("input_ids", "source_ids"):
            v = kwargs[k]
            if v.data_ptr() != sin[k].data_ptr():
                sin[k].copy_(v, non_blocking=True)
        e.graph.replay()
        e.replays += 1
        self.n_replay += 1
        return _clone_output(e.out)

    def _release_all(self, reason: str) -> bool:
        """Drop all graphs, disabling capture and returning True if there were any."""
        had = False
        for x in self.entries.values():
            if x.graph is not None:
                had = True
                try:
                    x.graph.reset()
                except Exception:  # noqa: BLE001
                    pass
            x.graph = x.static_in = x.out = x.rest = None
            if x.failed is None:
                x.failed = "released"
        if had:
            self.enabled = False
            self.notify(f"GRAPH state=released shape=all reason={_token(reason)}")
        return had

    def report(self) -> dict:
        return {
            "enabled": self.enabled,
            "max_tokens": self.max_tokens,
            "n_eager": self.n_eager,
            "n_replay": self.n_replay,
            "shapes": {
                f"{x.shape[0]}x{x.shape[1]}": {
                    "calls": x.calls,
                    "eager_calls": x.eager_calls,
                    "replays": x.replays,
                    "state": "captured" if x.graph is not None else ("ungraphed:" + x.failed if x.failed else "eager"),
                    "capture_s": x.capture_s,
                    "pool_mib": x.pool_bytes >> 20,
                    "need_mib": x.need_bytes >> 20,
                }
                for x in self.entries.values()
            },
        }


def _token(s: str) -> str:
    return "_".join(str(s).split()) or "none"


def _clone_output(out):
    """Return a copy of the static output that the caller may keep.

    Tensors are cloned because the next replay overwrites the static output.
    """
    if torch.is_tensor(out):
        return out.clone()
    if isinstance(out, tuple):
        return type(out)(_clone_output(o) for o in out)
    if hasattr(out, "items") and hasattr(out, "__class__"):
        try:
            return out.__class__(**{k: (v.clone() if torch.is_tensor(v) else _clone_output(v)) for k, v in out.items()})
        except Exception:  # noqa: BLE001
            pass
    return out


def patch_graphs(
    model: nn.Module, *, max_tokens: int = GRAPH_MAX_TOKENS, notify: Callable[[str], None] | None = None
) -> ShapeGraphs:
    """Install per-shape CUDA graphs as `model.forward`."""
    sg = getattr(model, "_shape_graphs", None)
    if isinstance(sg, ShapeGraphs):
        sg.max_tokens = int(max_tokens)
        if notify is not None:
            sg.notify = notify
        return sg
    sg = ShapeGraphs(model, model.forward, max_tokens=max_tokens, notify=notify)
    model.forward = sg
    model._shape_graphs = sg
    return sg


def unpatch_graphs(model: nn.Module) -> None:
    sg = getattr(model, "_shape_graphs", None)
    if isinstance(sg, ShapeGraphs):
        sg._release_all("unpatched")
        model.forward = sg.inner
        model._shape_graphs = None
        gc.collect()
        torch.cuda.empty_cache()


def graph_report(model: nn.Module) -> dict | None:
    sg = getattr(model, "_shape_graphs", None)
    return sg.report() if isinstance(sg, ShapeGraphs) else None

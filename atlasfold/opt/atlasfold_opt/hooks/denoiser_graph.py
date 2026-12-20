"""Replay the AtlasFold denoiser from CUDA graphs during diffusion sampling.

r_noisy and single_cond are copied into static buffers. The batch and pair_bias are read by
reference, so their addresses are part of the graph key. Outputs are cloned because the next replay
overwrites the graph's output buffer.
"""

from __future__ import annotations

import contextlib
import os
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from opt_core.counters import Ledger

from . import Installed, kernel_error, rebind, size_gated
from ..registry import LEVERS
from .relpos import LazyFeat

NAME = "LOCAL.atlasfold.denoiser_graph"
TARGET = "atlasfold.model.network.diffusion_head"
STATE_ATTR = "_afo_graph"
MAX_GRAPHS = 4  # Maximum graphs per sample() call.
EXPECTED = tuple(LEVERS["denoiser_graph"]["expected"])

ABOVE_GATE, CPU, OUTSIDE_SAMPLE, CAPTURING, WARMUP_FAILED, RECAPTURE_STORM = (
    "above_gate",
    "cpu",
    "outside_sample",
    "capturing",
    "warmup_failed",
    "recapture_storm",
)


def max_tokens() -> int:
    """Return the largest token count that uses a graph."""
    return int(os.environ.get("AFO_DENOISER_GRAPH_MAX_TOKENS", "1024"))


def gate_word(r_noisy: torch.Tensor, limit: int) -> Optional[str]:
    """Return the reason to run eagerly, or None if a graph can be used."""
    if r_noisy.device.type != "cuda":
        return CPU
    if int(r_noisy.shape[2]) > int(limit):
        return ABOVE_GATE
    return None


def autocast_state(device_type: str = "cuda") -> Tuple[bool, torch.dtype]:
    try:
        return bool(torch.is_autocast_enabled(device_type)), torch.get_autocast_dtype(device_type)
    except TypeError:
        if device_type == "cuda":
            return bool(torch.is_autocast_enabled()), torch.get_autocast_gpu_dtype()
        return bool(torch.is_autocast_cpu_enabled()), torch.get_autocast_cpu_dtype()


def _tensor_sig(t: torch.Tensor, by_reference: bool) -> tuple:
    lay = (tuple(t.size()), tuple(t.stride()), t.dtype, str(t.device))
    return (("T", t.data_ptr()) + lay) if by_reference else (("S",) + lay)


def flatten_key(obj: Any, refs: List[Any], _depth: int = 0) -> tuple:
    """Return a hashable key for `obj`, appending objects keyed by address to `refs`.

    Callers must keep `refs` alive so those addresses are not freed and reused.
    """
    if isinstance(obj, torch.Tensor):
        refs.append(obj)
        return _tensor_sig(obj, True)
    if _depth > 8:
        refs.append(obj)
        return ("O", type(obj).__name__, id(obj))
    if isinstance(obj, dict):
        keys = sorted(obj.keys(), key=repr)
        return ("D", tuple((repr(k), flatten_key(obj[k], refs, _depth + 1)) for k in keys))
    if isinstance(obj, (list, tuple)):
        return ("L" if isinstance(obj, list) else "U", tuple(flatten_key(v, refs, _depth + 1) for v in obj))
    if isinstance(obj, LazyFeat):
        refs.append(obj)
        fn = obj.fn
        held = []
        for c in tuple(getattr(fn, "__closure__", None) or ()):
            try:
                held.append(c.cell_contents)
            except ValueError:
                continue
        held += list(getattr(fn, "args", None) or ()) + list((getattr(fn, "keywords", None) or {}).values())
        inner = tuple(
            flatten_key(v, refs, _depth + 1) for v in held if isinstance(v, (torch.Tensor, dict, list, tuple, LazyFeat))
        )
        return ("F", id(obj), repr(getattr(obj, "ac", None)), inner)
    if obj is None or isinstance(obj, (bool, int, float, str, torch.dtype, torch.device)):
        return ("V", repr(obj))
    refs.append(obj)
    return ("O", type(obj).__name__, id(obj))


def call_key(batch: Any, r_noisy: torch.Tensor, single_cond: torch.Tensor, pair_bias: Any, refs: List[Any]) -> tuple:
    ac = autocast_state(r_noisy.device.type if r_noisy.device.type in ("cuda", "cpu") else "cuda")
    return (
        flatten_key(batch, refs),
        _tensor_sig(r_noisy, False),
        _tensor_sig(single_cond, False),
        flatten_key(pair_bias, refs),
        ("A",) + tuple(repr(x) for x in ac),
        ("G", torch.is_grad_enabled(), torch.is_inference_mode_enabled()),
    )


def static_copy(t: torch.Tensor) -> torch.Tensor:
    """Copy `t` into a new buffer with the same strides, or a dense one if `t` is expanded."""
    if any(st == 0 and sz > 1 for st, sz in zip(t.stride(), t.size())):
        return t.clone()
    out = torch.empty_strided(tuple(t.size()), tuple(t.stride()), dtype=t.dtype, device=t.device)
    out.copy_(t)
    return out


def _fact_text(msg: str, n: int = 96) -> str:
    return "_".join(str(msg).split())[:n]


class CudaGraphs:
    """Warm up and capture CUDA graphs on one side stream per device.

    The autocast cache is off so weight casts run inside the graph. Reusing the stream avoids
    allocating extra cuBLAS workspaces.
    """

    impl = "torch.cuda.graphs"
    _side: Dict[int, Any] = {}

    @classmethod
    def side_stream(cls, device) -> "torch.cuda.Stream":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        if idx not in cls._side:
            cls._side[idx] = torch.cuda.Stream(device=idx)
        return cls._side[idx]

    @staticmethod
    def is_capturing() -> bool:
        return bool(torch.cuda.is_current_stream_capturing())

    @classmethod
    def warmup(cls, fn: Callable[[], torch.Tensor], device) -> torch.Tensor:
        enabled, dtype = autocast_state("cuda")
        side = cls.side_stream(device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.autocast("cuda", dtype=dtype, enabled=enabled, cache_enabled=False):
            with torch.cuda.stream(side):
                out = fn()
            torch.cuda.current_stream().wait_stream(side)
        return out

    @classmethod
    def capture(cls, fn: Callable[[], torch.Tensor], device):
        """Run `fn` once eagerly, then capture it and return (graph, output)."""
        enabled, dtype = autocast_state("cuda")
        side = cls.side_stream(device)
        side.wait_stream(torch.cuda.current_stream())
        # Restore the current stream on exit, even if Ctrl-C interrupts while on the side stream.
        with torch.autocast("cuda", dtype=dtype, enabled=enabled, cache_enabled=False), torch.cuda.stream(
            torch.cuda.current_stream()
        ):
            try:
                with torch.cuda.stream(side):
                    fn()
            finally:  # Wait even if `fn` raises, since it may have written shared tensors.
                torch.cuda.current_stream().wait_stream(side)
            graph, pool = torch.cuda.CUDAGraph(), torch.cuda.graph_pool_handle()
            # On older torch, registering the shared RNG state in inference mode can break other graphs.
            if torch.__version__ < "2.12":
                with torch.inference_mode(False), torch.cuda.stream(side):
                    graph.register_generator_state(torch.cuda.default_generators[side.device_index])
            first: List[BaseException] = []
            try:
                with torch.cuda.graph(graph, pool, stream=side, capture_error_mode="thread_local"):
                    try:
                        out = fn()
                    except Exception as e:  # noqa: BLE001
                        # Save this error, because exiting torch.cuda.graph may raise a different one.
                        first.append(e)
                        raise
            except Exception as e:  # noqa: BLE001
                if first and e is first[0]:
                    raise
                if torch.cuda.is_current_stream_capturing():  # The capture failed as it began.
                    with contextlib.suppress(RuntimeError):
                        graph.capture_end()
                from opt_core.capture.graphs import release_failed_capture_pool, rng_health_probe

                # Torch leaves the CUDA allocator and RNG in capture state. A copy of the RNG's state is free of it.
                release_failed_capture_pool(pool=pool, device=side.device_index)
                if not rng_health_probe():
                    generator = torch.cuda.default_generators[side.device_index]
                    generator.graphsafe_set_state(generator.clone_state())
                traceback.clear_frames(e.__traceback__)  # Break a cycle that would keep the callers' tensors alive.
                raise first.pop() if first else e
            finally:
                if torch.cuda.is_current_stream_capturing():  # End captures interrupted by Ctrl-C.
                    graph.capture_end()
        torch.cuda.current_stream().wait_stream(side)
        return graph, out


def probe() -> dict:
    """Check that this GPU can capture a small graph and replay it bit-exactly."""
    if not torch.cuda.is_available():
        return {"kernel": "cuda_graph", "ok": None, "routed": None, "resolved": None, "reason": "no_cuda"}
    resolved = f"{CudaGraphs.impl}@{torch.__version__.split('+')[0]}"
    try:
        dev = torch.device("cuda", torch.cuda.current_device())
        lin = torch.nn.Linear(32, 32).to(dev)
        x = torch.randn(5, 16, 32, device=dev)
        fn = lambda: torch.nn.functional.silu(lin(x))  # noqa: E731
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            graph, static_out = CudaGraphs.capture(fn, dev)
            x.copy_(torch.randn(5, 16, 32, device=dev))
            graph.replay()
            replayed = static_out.clone()
            eager = fn()
        torch.cuda.synchronize()
        del graph
        if replayed.shape != eager.shape or not bool(torch.equal(replayed, eager)):
            return {
                "kernel": "cuda_graph",
                "ok": False,
                "routed": False,
                "resolved": resolved,
                "reason": "graph replay output differs from eager output on the probe",
            }
        return {"kernel": "cuda_graph", "ok": True, "routed": True, "resolved": resolved, "reason": None}
    except Exception as e:  # noqa: BLE001
        return {
            "kernel": "cuda_graph",
            "ok": False,
            "routed": False,
            "resolved": resolved,
            "reason": f"{type(e).__name__}: {str(e)[:160]}",
        }


class _Entry:
    __slots__ = ("graph", "r", "sc", "out", "refs", "shape", "owner", "table")

    def __init__(self, graph, r, sc, out, refs, shape):
        self.graph, self.r, self.sc, self.out, self.refs, self.shape = graph, r, sc, out, refs, shape
        self.owner = None
        self.table = None

    def release(self) -> None:
        g = self.graph
        self.refs = None
        self.out = None
        self.r = None
        self.sc = None
        self.graph = None
        self.table = None
        self.owner = None
        if g is not None and hasattr(g, "reset"):
            try:
                g.reset()
            except Exception:  # noqa: BLE001
                pass


ROLLOUT_FACTORY = None
INSTALLED: Dict[str, Any] = {}


class RollOut:
    """Hold the graphs of one DiffusionHead.sample call for one DiffusionModule.

    Subclasses may override the hook methods to keep graphs across calls.
    """

    def __init__(self, ledger: Ledger, limit: int, graphs=None):
        self.ledger, self.limit = ledger, int(limit)
        self.backend = graphs if graphs is not None else CudaGraphs
        self.graphs: Dict[tuple, _Entry] = {}
        self.shapes: set = set()
        self.captures = 0
        self.dead: Optional[str] = None
        self.closed = False

    def adopt(
        self, key, refs, shape, stock_forward, module, batch, r_noisy, single_cond, pair_bias
    ) -> Optional[_Entry]:
        """Return an earlier-captured entry whose output already holds this call's result, or None."""
        return None

    def before_capture(self, module, shape) -> None:
        """Run right before each capture."""

    def after_capture(self, module, key, ent: _Entry, batch, pair_bias) -> None:
        """Run right after each successful capture."""

    def owns(self, ent: _Entry) -> bool:
        return True

    def eager(self, reason: str, stock: Callable[[], torch.Tensor]) -> torch.Tensor:
        self.ledger.fallback(reason)
        self.ledger.count("eager")
        return stock()

    def call(self, stock_forward: Callable, module, batch, r_noisy, single_cond, pair_bias) -> torch.Tensor:
        stock = lambda: stock_forward(module, batch, r_noisy, single_cond, pair_bias)  # noqa: E731
        word = gate_word(r_noisy, self.limit)
        if word is not None:
            return self.eager(word, stock)
        if self.dead is not None:
            return self.eager(self.dead, stock)
        if self.backend.is_capturing():
            return self.eager(CAPTURING, stock)
        refs: List[Any] = []
        key = call_key(batch, r_noisy, single_cond, pair_bias, refs)
        ent = self.graphs.get(key)
        if ent is None:
            shape = (tuple(r_noisy.shape), tuple(single_cond.shape))
            seen_shape = shape in self.shapes
            kept = self.adopt(key, refs, shape, stock_forward, module, batch, r_noisy, single_cond, pair_bias)
            if kept is not None:
                self.graphs[key] = kept
                self.shapes.add(shape)
                self.ledger.serve("L%dxN%d" % (int(r_noisy.shape[2]), int(r_noisy.shape[1])))
                self.ledger.count("replays")
                return kept.out.clone()
            if self.captures + 1 > len(self.shapes | {shape}) + 1 or len(self.graphs) >= MAX_GRAPHS:
                return self.trip(RECAPTURE_STORM, stock)
            self.before_capture(module, shape)
            r_s, sc_s = static_copy(r_noisy), static_copy(single_cond)
            try:
                graph, out = self.backend.capture(
                    lambda: stock_forward(module, batch, r_s, sc_s, pair_bias), r_noisy.device
                )
            except Exception as e:  # noqa: BLE001
                # Warm-up or capture failed, so run eagerly for the rest of sample().
                self.ledger.set("capture_error", _fact_text(f"{type(e).__name__}:{e}"))
                # Free the failed call's GPU memory before the eager fallback runs.
                traceback.clear_frames(e.__traceback__)
                return self.trip(f"{WARMUP_FAILED}:{kernel_error('denoiser_graph', e)}", stock)
            ent = _Entry(graph, r_s, sc_s, out, refs, shape)
            self.graphs[key] = ent
            self.shapes.add(shape)
            self.captures += 1
            self.ledger.count("captures")
            if seen_shape:
                self.ledger.count("recaptures")
            self.after_capture(module, key, ent, batch, pair_bias)
        else:
            ent.r.copy_(r_noisy)
            ent.sc.copy_(single_cond)
        ent.graph.replay()
        self.ledger.serve("L%dxN%d" % (int(r_noisy.shape[2]), int(r_noisy.shape[1])))
        self.ledger.count("replays")
        return ent.out.clone()

    def trip(self, reason: str, stock: Callable[[], torch.Tensor]) -> torch.Tensor:
        """Run eagerly for the rest of this sample() call and release held graphs."""
        self.dead = reason
        self._drop()
        return self.eager(reason, stock)

    def _drop(self) -> None:
        for ent in list(self.graphs.values()):
            if self.owns(ent):
                ent.release()
        self.graphs.clear()

    def close(self) -> None:
        self._drop()
        self.shapes.clear()
        self.closed = True


def _line(ledger: Ledger, tag: str):
    def line():
        return ledger.line(tag)

    return line


def install(mode: str, tag: str, ctx: dict) -> Installed:
    import importlib

    try:
        dh = importlib.import_module(TARGET)
    except Exception as e:  # noqa: BLE001
        return Installed("denoiser_graph", False, reason=f"import:{TARGET}:{type(e).__name__}")
    if not (
        hasattr(torch.cuda, "CUDAGraph")
        and hasattr(torch.cuda, "graph")
        and hasattr(torch.cuda, "is_current_stream_capturing")
    ):
        return Installed("denoiser_graph", False, reason=f"torch_cuda_graphs_missing:torch@{torch.__version__}")
    limit = max_tokens()
    ledger = Ledger(
        NAME,
        impl=f"{CudaGraphs.impl}@{torch.__version__.split('+')[0]}",
        origin="kit",
        expected=(*EXPECTED, f"{WARMUP_FAILED}:OutOfMemoryError"),
    )
    for k in ("captures", "replays", "eager", "recaptures", "rollouts"):
        ledger.set(k, 0)
    ledger.set("max_tokens", limit)
    mod_cls, head_cls = dh.DiffusionModule, dh.DiffusionHead
    stock_forward = mod_cls.forward
    inner_sample = head_cls.sample

    def forward(self, batch, r_noisy, single_cond, pair_bias):
        ro = getattr(self, STATE_ATTR, None)
        if ro is None or ro.closed:
            ledger.fallback(OUTSIDE_SAMPLE)
            ledger.count("eager")
            return stock_forward(self, batch, r_noisy, single_cond, pair_bias)
        return ro.call(stock_forward, self, batch, r_noisy, single_cond, pair_bias)

    forward.__qualname__ = "DiffusionModule.forward[atlasfold_opt:denoiser_graph]"

    def sample(self, *args, **kwargs):
        sm = getattr(self, "score_model", None)
        ro = (ROLLOUT_FACTORY or RollOut)(ledger, limit)
        prev = getattr(sm, STATE_ATTR, None) if sm is not None else None
        if sm is not None:
            setattr(sm, STATE_ATTR, ro)
        ledger.count("rollouts")
        try:
            return inner_sample(self, *args, **kwargs)
        finally:  # Free any graphs that are not kept for reuse.
            ro.close()
            if sm is not None:
                setattr(sm, STATE_ATTR, prev)

    sample.__qualname__ = "DiffusionHead.sample[atlasfold_opt:denoiser_graph]"

    rebind(mod_cls, "forward", forward, stock_forward)
    rebind(head_cls, "sample", sample, inner_sample)
    INSTALLED.update(ledger=ledger, limit=limit)
    ctx["denoiser_graph"] = {"ledger": ledger, "limit": limit}
    return Installed(
        "denoiser_graph",
        True,
        lines=[_line(ledger, tag)],
        gates=[size_gated(ledger)],
        facts={"impl": ledger.impl, "max_tokens": limit, "max_graphs": MAX_GRAPHS, "ledger": ledger},
    )

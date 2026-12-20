"""Capture and replay a callable as CUDA graphs at static shapes.

This module must stay compatible with Python 3.8.
"""

from __future__ import annotations

import gc
import sys
import threading
import time
import traceback
import weakref
from collections import OrderedDict
from typing import Any, Callable, Dict, List, Optional, Tuple

from .. import report
from ..oom import is_oom
from . import hoist as _hoist

# Streams are reused because torch before 2.12 keeps a cuBLAS workspace per stream. A stream becomes
# idle only after its graph is destroyed.
_IDLE_STREAMS: Dict[Any, list] = {}

EAGER_KINDS = ("gate", "grad", "device", "sighting", "policy", "full", "budget", "unarmed", "failed", "disabled")
REFUSED_KINDS = ("rng", "verify", "mutates_inputs")


class CaptureUnavailable(RuntimeError):
    """Raised when torch, a CUDA device or CUDA graph support is missing."""

    cannot_run = True


class CaptureRefused(RuntimeError):
    """Raised when a callable cannot be captured faithfully for a given key."""

    cannot_run = True

    def __init__(self, kind: str, message: str, detail: Optional[dict] = None):
        super().__init__(message)
        self.kind = kind
        self.detail = dict(detail or {})


class CaptureFailed(RuntimeError):
    """Raised when a capture throws.

    `healthy` is False if recovery failed and the process should not continue.
    """

    cannot_run = True

    def __init__(self, message: str, recovery: Optional[dict] = None):
        super().__init__(message)
        self.report = dict(recovery or {})
        self.healthy = bool(self.report.get("healthy", False))


def _torch():
    try:
        import torch  # noqa: PLC0415
    except Exception as e:  # noqa: BLE001
        raise CaptureUnavailable(f"CUDA graphs unavailable: torch import failed ({e!r})") from None
    return torch


def availability() -> Tuple[bool, Optional[str]]:
    try:
        torch = _torch()
    except CaptureUnavailable as e:
        return False, str(e)
    if not torch.cuda.is_available():
        return False, "CUDA graphs unavailable: no CUDA device"
    if not (
        hasattr(torch.cuda, "CUDAGraph") and hasattr(torch.cuda, "graph") and hasattr(torch.cuda, "graph_pool_handle")
    ):
        return (
            False,
            (
                f"CUDA graphs unavailable: torch {getattr(torch, '__version__', '?')} has no "
                "torch.cuda.CUDAGraph/graph/graph_pool_handle"
            ),
        )
    return True, None


class _NotingCapture:
    """Wrap torch's capture context and record whether the graph holds a reference to its pool."""

    def __init__(self, ctx):
        self._ctx = ctx
        self.owns_pool = False

    def __enter__(self):
        self._ctx.__enter__()

    def __exit__(self, *exc):
        try:
            out = self._ctx.__exit__(*exc)
        except RuntimeError as e:
            self.owns_pool = "captur" not in str(e).split("\n", 1)[0].lower()
            raise
        self.owns_pool = True
        return out


def _graph_context(torch, graph, pool, stream, capture_error_mode):
    try:
        return torch.cuda.graph(graph, pool=pool, stream=stream, capture_error_mode=capture_error_mode), capture_error_mode
    except TypeError:
        return torch.cuda.graph(graph, pool=pool, stream=stream), "unsupported"


def _is_tensor(x) -> bool:
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(x, torch.Tensor)


def tensor_signature(obj) -> Any:
    """Return a hashable key for an argument tree, ignoring tensor values."""
    if isinstance(obj, Held):
        t = obj.tensor
        return ("H", tuple(t.shape), str(t.dtype), str(t.device), t.data_ptr(), tuple(t.stride()))
    if _is_tensor(obj):
        return ("T", tuple(obj.shape), str(obj.dtype), str(obj.device), bool(obj.is_contiguous()))
    if isinstance(obj, (list, tuple)):
        return (type(obj).__name__, tuple(tensor_signature(x) for x in obj))
    if isinstance(obj, dict):
        return ("dict", tuple((k, tensor_signature(obj[k])) for k in sorted(obj, key=str)))
    try:
        hash(obj)
    except TypeError:
        raise TypeError(
            f"graph key: unhashable non-tensor argument of type {type(obj).__name__}. Pass it through key_fn or "
            "extra_key, or make it hashable"
        ) from None
    return ("v", obj)


def tree_tensors(obj, out: Optional[list] = None) -> list:
    out = [] if out is None else out
    if isinstance(obj, Held):
        out.append(obj.tensor)
    elif _is_tensor(obj):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            tree_tensors(x, out)
    elif isinstance(obj, dict):
        for k in sorted(obj, key=str):
            tree_tensors(obj[k], out)
    return out


def tree_clone(obj):
    if isinstance(obj, Held):
        return obj.tensor
    if _is_tensor(obj):
        return obj.clone()
    if isinstance(obj, tuple):
        return tuple(tree_clone(x) for x in obj)
    if isinstance(obj, list):
        return [tree_clone(x) for x in obj]
    if isinstance(obj, dict):
        return {k: tree_clone(v) for k, v in obj.items()}
    return obj


def tree_copy_into(static, live) -> int:
    """Copy the tensor leaves of `live` into matching static buffers and return the copy count."""
    n = 0
    if live is None or isinstance(live, Held):
        return 0
    if _is_tensor(static):
        if static.data_ptr() != live.data_ptr():
            static.copy_(live, non_blocking=True)
            n = 1
        return n
    if isinstance(static, (list, tuple)):
        for s, l in zip(static, live):
            n += tree_copy_into(s, l)
    elif isinstance(static, dict):
        for k in static:
            n += tree_copy_into(static[k], live[k])
    return n


def bitwise_equal(a, b) -> bool:
    """Return True if two output trees are bit-identical, NaN payloads included."""
    if _is_tensor(a) or _is_tensor(b):
        if not (_is_tensor(a) and _is_tensor(b)):
            return False
        if a.shape != b.shape or a.dtype != b.dtype:
            return False
        if a.numel() == 0:
            return True
        torch = _torch()
        try:
            return bool(
                torch.equal(
                    a.detach().contiguous().reshape(-1).view(torch.uint8),
                    b.detach().contiguous().reshape(-1).view(torch.uint8),
                )
            )
        except (RuntimeError, TypeError):
            return bool(torch.equal(a, b))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(bitwise_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(bitwise_equal(a[k], b[k]) for k in a)
    return a == b


def max_abs_diff(a, b) -> Optional[float]:
    worst = None
    for x, y in zip(tree_tensors(a), tree_tensors(b)):
        if x.shape == y.shape and x.is_floating_point() and x.numel():
            d = float((x.detach().float() - y.detach().float()).abs().max().item())
            worst = d if worst is None else max(worst, d)
    return worst


def storage_signature(module) -> tuple:
    """Return parameter and buffer addresses, which captured graphs bake in."""
    return tuple((t.data_ptr(), str(t.device)) for t in list(module.parameters()) + list(module.buffers()))


class Held:
    """Argument that the graph reads and may write by reference, without a static copy.

    Update the tensor in place, since its address is part of the cache key.
    """

    __slots__ = ("tensor",)

    def __init__(self, tensor):
        self.tensor = tensor


def _unwrap(obj):
    if isinstance(obj, Held):
        return obj.tensor
    if isinstance(obj, tuple):
        return tuple(_unwrap(x) for x in obj)
    if isinstance(obj, list):
        return [_unwrap(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _unwrap(v) for k, v in obj.items()}
    return obj


def _held_tensors(args, kwargs) -> list:
    out: list = []

    def walk(o):
        if isinstance(o, Held):
            out.append(o.tensor)
        elif isinstance(o, (list, tuple)):
            for x in o:
                walk(x)
        elif isinstance(o, dict):
            for k in sorted(o, key=str):
                walk(o[k])

    walk(args)
    walk(kwargs)
    return out


def _restore(tensors, snaps) -> None:
    for t, snap in zip(tensors, snaps):
        t.copy_(snap)


def _strip_held(obj):
    """Replace each Held with None, to exclude it from the mutates-inputs check."""
    if isinstance(obj, Held):
        return None
    if isinstance(obj, tuple):
        return tuple(_strip_held(x) for x in obj)
    if isinstance(obj, list):
        return [_strip_held(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _strip_held(v) for k, v in obj.items()}
    return obj


def modules_in_train_mode(*modules) -> list:
    out = []
    for m in modules:
        if m is None:
            continue
        for name, sub in m.named_modules():
            if getattr(sub, "training", False):
                out.append(name or type(sub).__name__)
    return out


def _gate_reason(decision) -> Optional[str]:
    if decision is None:
        return None
    if isinstance(decision, str):
        return decision or None
    mode = getattr(decision, "mode", None)
    if mode is None and isinstance(decision, dict):
        mode, reason = decision.get("mode"), decision.get("reason")
    else:
        reason = getattr(decision, "reason", None)
    if mode == "capture":
        return None
    if mode == "eager":
        return str(reason or "gate: eager (no reason given)")
    raise TypeError(
        f"gate returned {type(decision).__name__}: expected None, a reason string, or a GateDecision with "
        "mode in ('capture','eager')"
    )


def numerics_mode() -> tuple:
    """Return the global torch numerics settings that a captured graph depends on."""
    torch = _torch()
    try:
        autocast = (bool(torch.is_autocast_enabled()), str(torch.get_autocast_gpu_dtype()))
    except Exception:  # noqa: BLE001
        autocast = None
    return (
        bool(torch.backends.cuda.matmul.allow_tf32),
        bool(torch.backends.cudnn.allow_tf32),
        str(torch.get_float32_matmul_precision()),
        bool(torch.are_deterministic_algorithms_enabled()),
        bool(torch.backends.cudnn.deterministic),
        bool(torch.backends.cudnn.benchmark),
        autocast,
    )


def end_dangling_capture() -> bool:
    """End a capture left open on the current stream by a skipped `capture_end`."""
    torch = _torch()
    try:
        if torch.cuda.is_current_stream_capturing():
            g = torch.cuda.CUDAGraph()
            try:
                g.capture_end()
            except Exception:  # noqa: BLE001
                pass
            del g
            return not torch.cuda.is_current_stream_capturing()
    except Exception:  # noqa: BLE001
        pass
    return False


def reset_generator_capture_state() -> bool:
    """Run a trivial capture to clear the CUDA generator's capture flag after a failed one.

    Does not advance the Philox offset.
    """
    torch = _torch()
    try:
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            torch.cuda.synchronize()
            g.capture_begin()
            x = torch.zeros(1, device="cuda")
            x.add_(1)
            g.capture_end()
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        del g
        return True
    except Exception:  # noqa: BLE001
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        return False


def release_failed_capture_pool(
    graph=None, pool=None, device=None, capture_began: Optional[bool] = None, capture_ended: bool = False
) -> dict:
    """Do the allocator cleanup that `capture_end` skips when a capture fails.

    If `capture_end` completed, pass `capture_ended=True` to avoid freeing a shared pool that is
    still in use.
    """
    torch = _torch()
    rep: Dict[str, Any] = {"pool_id": None, "end_allocate_to_pool": None, "release_pool": None}
    if capture_ended:
        rep["skipped"] = "capture_end completed: the graph owns the pool bookkeeping"
        return rep
    pid = None
    if pool is not None:
        try:
            pid = tuple(pool)
        except TypeError:
            pid = None
    if pid is None and graph is not None:
        try:
            pid = tuple(graph.pool())
        except Exception as e:  # noqa: BLE001
            rep["pool_err"] = repr(e)[:120]
    if not pid or (pid[0] == 0 and pid[1] == 0):
        rep["skipped"] = "no pool id (capture_begin did not reach the allocator)"
        return rep
    rep["pool_id"] = pid
    dev = torch.cuda.current_device() if device is None else int(device)

    def _private(names):
        for n in names:
            f = getattr(torch._C, n, None)
            if f is not None:
                return f
        return None

    f_end = _private(("_cuda_endAllocateCurrentStreamToPool", "_cuda_endAllocateToPool"))
    f_rel = _private(("_cuda_releasePool",))
    was_underway = False
    if f_end is not None:
        try:
            f_end(dev, pid)
            was_underway = True
            rep["end_allocate_to_pool"] = "done"
        except Exception as e:  # noqa: BLE001
            rep["end_allocate_to_pool"] = f"not underway ({str(e)[:80]})"
    else:
        rep["end_allocate_to_pool"] = "unavailable in this torch"
    if f_rel is None:
        rep["release_pool"] = "unavailable in this torch"
    elif bool(capture_began) or was_underway:
        try:
            f_rel(dev, pid)
            rep["release_pool"] = "done"
        except Exception as e:  # noqa: BLE001
            rep["release_pool"] = f"error ({str(e)[:80]})"
    else:
        rep["release_pool"] = "skipped (capture never began allocating to the pool)"
    return rep


def allocator_health_probe() -> bool:
    torch = _torch()
    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        x = torch.empty(1024, device="cuda")
        del x
        torch.cuda.empty_cache()
        return True
    except Exception:  # noqa: BLE001
        return False


def rng_health_probe() -> bool:
    torch = _torch()
    try:
        dev = torch.cuda.current_device()
        cpu_state = torch.random.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(dev)
        try:
            torch.rand(1, device="cuda")
            torch.cuda.synchronize()
        finally:
            torch.cuda.set_rng_state(cuda_state, dev)
            torch.random.set_rng_state(cpu_state)
        return True
    except Exception:  # noqa: BLE001
        return False


def recover_after_failed_capture(
    graph=None,
    pool=None,
    device=None,
    capture_began: Optional[bool] = None,
    capture_ended: bool = False,
    raise_if_unhealthy: bool = True,
) -> dict:
    """Restore the stream, allocator and CUDA generator after a failed capture.

    Raise CaptureFailed if they stay unusable and `raise_if_unhealthy` is set.
    """
    rep: Dict[str, Any] = {"dangling_capture_ended": end_dangling_capture()}
    rep["pool"] = release_failed_capture_pool(
        graph=graph, pool=pool, device=device, capture_began=capture_began, capture_ended=capture_ended
    )
    rep["generator_recovered"] = reset_generator_capture_state()
    rep["allocator_healthy"] = allocator_health_probe()
    rep["rng_healthy"] = rng_health_probe()
    if not (rep["rng_healthy"] and rep["allocator_healthy"]):
        rep["generator_recovered"] = reset_generator_capture_state() or rep["generator_recovered"]
        rep["allocator_healthy"] = allocator_health_probe()
        rep["rng_healthy"] = rng_health_probe()
    rep["healthy"] = bool(rep["rng_healthy"] and rep["allocator_healthy"])
    if raise_if_unhealthy and not rep["healthy"]:
        raise CaptureFailed(
            f"CUDA generator or allocator is unusable after a failed graph capture ({rep}). The "
            "process cannot continue.",
            rep,
        )
    return rep


class GraphByteBudget:
    """Track a graph-pool memory budget that several caches can share."""

    def __init__(self, budget=None):
        self._spec = budget
        self._budget: Optional[int] = None
        self._resolved = budget is None
        self.bytes_total = 0

    @property
    def measuring(self) -> bool:
        return self._spec is not None

    def budget(self) -> Optional[int]:
        if not self._resolved:
            v = self._spec() if callable(self._spec) else self._spec
            self._budget = int(v) if v is not None else None
            self._resolved = True
        return self._budget

    def add(self, n: int) -> None:
        self.bytes_total += int(n or 0)

    def sub(self, n: int) -> None:
        self.bytes_total = max(0, self.bytes_total - int(n or 0))


MemoryBudget = GraphByteBudget


class _Entry:
    __slots__ = (
        "key", "graph", "pool", "static_args", "static_kwargs", "static_out", "pool_bytes", "capture_s", "armed",
        "replays", "device", "capture_error_mode", "_accounted", "eager_s", "replay_s",
    )

    def __init__(self, key):
        self.key = key
        self.graph = None
        self.pool = None
        self.static_args = None
        self.static_kwargs = None
        self.static_out = None
        self.pool_bytes = 0
        self.capture_s = 0.0
        self.armed = False
        self.replays = 0
        self.device = None
        self.capture_error_mode = None
        self._accounted = False
        self.eager_s = None
        self.replay_s = None


class GraphCache:
    """Cache CUDA graphs for a single callable, keyed by argument signature.

    Tensors that change between calls must be passed as arguments or returned by the `watch` callback.
    """

    def __init__(
        self,
        name: str,
        *,
        max_entries: int = 8,
        on_full: Optional[str] = None,
        pool: str = "private",
        mem_budget_bytes=None,
        estimate_bytes: Optional[Callable] = None,
        warmup: int = 2,
        min_sightings: int = 1,
        policy=None,
        policy_key: Optional[Callable] = None,
        key_fn: Optional[Callable] = None,
        verify: int = 1,
        verify_every: int = 0,
        generators: Optional[list] = None,
        on_capture: Optional[Callable] = None,
        on_replay: Optional[Callable] = None,
        on_fail: str = "disable",
        watch: Optional[Callable[[], Any]] = None,
        mutates_copied_inputs: bool = False,
        rng: str = "forbid",
        strict: bool = True,
        gate: Optional[Callable] = None,
        extra_key: Optional[Callable[[], Any]] = None,
        mode_fn: Optional[Callable[[], Any]] = None,
        module=None,
        reset_on_item: bool = False,
        clone_outputs: bool = True,
        capture_error_mode: str = "thread_local",
        log: Optional[Callable[[str], None]] = None,
        verbose: bool = False,
        ledger: Optional["GraphByteBudget"] = None,
    ):
        if pool not in ("private", "generation"):
            raise ValueError(f"pool must be 'private' or 'generation', not {pool!r}")
        on_full = on_full or ("evict" if pool == "private" else "reset")
        if on_full not in ("evict", "reset", "eager"):
            raise ValueError(f"on_full must be 'evict', 'reset' or 'eager', not {on_full!r}")
        if on_full == "evict" and pool == "generation":
            raise ValueError(
                "on_full='evict' with pool='generation' would free a graph while other graphs still share its "
                "pool; use 'reset' or 'eager'"
            )
        if rng not in ("forbid", "graph"):
            raise ValueError(f"rng must be 'forbid' or 'graph', not {rng!r}")
        if int(verify) not in (0, 1, 2):
            raise ValueError("verify must be 0, 1 or 2")
        self.name = str(name)
        self.max_entries = max(1, int(max_entries))
        self.on_full = on_full
        self.pool_kind = pool
        if ledger is not None and mem_budget_bytes is not None:
            raise ValueError("pass either mem_budget_bytes or a shared ledger, not both")
        self.ledger = ledger if ledger is not None else GraphByteBudget(mem_budget_bytes)
        self._budget_announced = False
        self.estimate_bytes = estimate_bytes
        self.warmup = max(1, int(warmup))
        self.min_sightings = max(1, int(min_sightings))
        if policy is None:
            from .pool import FixedK  # noqa: PLC0415

            policy = FixedK(self.min_sightings)
        self.policy = policy
        self.policy_key = policy_key
        self.key_fn = key_fn
        self.verify_every = max(0, int(verify_every))
        self.generators = list(generators or [])
        if self.generators and rng != "graph":
            raise ValueError("generators= requires rng='graph'")
        self.on_capture = on_capture
        self.on_replay = on_replay
        if on_fail not in ("disable", "key"):
            raise ValueError(
                "on_fail must be 'disable' (the site runs eagerly from then on) or 'key' (only the failed key runs "
                "eagerly, counted as eager_failed)"
            )
        self.on_fail = on_fail
        self.watch = watch
        self.mutates_copied_inputs = bool(mutates_copied_inputs)
        self.verify = int(verify)
        self.rng = rng
        self.strict = bool(strict)
        self.gate = gate
        self._gate_reasons: Dict[str, int] = {}
        self.extra_key = extra_key
        self.mode_fn = mode_fn
        self.module = module
        self.reset_on_item = bool(reset_on_item)
        self.clone_outputs = bool(clone_outputs)
        self.capture_error_mode = capture_error_mode
        self._log = log
        self.verbose = bool(verbose)
        self._lock = threading.RLock()
        self.handle_stats = {"handles": 0, "captured": 0, "eager": 0, "replays": 0, "verified": 0, "stale": 0}
        self._entries: "OrderedDict[Any, _Entry]" = OrderedDict()
        self._sightings: Dict[Any, int] = {}
        self._eager_keys: Dict[Any, Tuple[str, str]] = {}
        self._said: set = set()
        self._pool = None
        self._pool_bytes_total = 0
        self._mode = None
        self._mode_seen = False
        self._storage_sig = None
        self._disabled: Optional[str] = None
        self._checked = False
        self.stats_: Dict[str, Any] = {
            "captures": 0,
            "replays": 0,
            "capture_s": 0.0,
            "verify_s": 0.0,
            "failures": 0,
            "evictions": 0,
            "items": 0,
            "verify_pass": 0,
            "verified_replays": 0,
            "drops": 0,
            "pool_bytes": 0,
        }
        for k in EAGER_KINDS:
            self.stats_["eager_" + k] = 0
        for k in REFUSED_KINDS:
            self.stats_["refused_" + k] = 0
        self.resets: Dict[str, int] = {}

    def _say(self, line: str, once_key=None) -> None:
        if once_key is not None:
            if once_key in self._said:
                return
            self._said.add(once_key)
        text = f"[opt_core.graphs:{self.name}] {line}"
        if self._log is not None:
            self._log(text)
        else:
            print(text, file=sys.stderr, flush=True)

    @staticmethod
    def _short(key) -> str:
        s = repr(key)
        return s if len(s) <= 160 else s[:157] + "..."

    def disable(self, reason: str) -> None:
        """Run every later call eagerly, recording the reason."""
        with self._lock:
            if self._disabled is None:
                self._disabled = str(reason)
                self._say(f"DISABLED: {reason}. All later calls at this site run eagerly, which only costs speed.")
                try:
                    self.reset("disabled")
                except CaptureUnavailable:
                    pass

    @property
    def disabled(self) -> Optional[str]:
        return self._disabled

    def reset(self, reason: str = "reset") -> None:
        """Synchronize, drop all graphs and static buffers, and start a fresh pool."""
        with self._lock:
            self.resets[reason] = self.resets.get(reason, 0) + 1
            self._eager_keys.clear()
            self._sightings.clear()
            if not self._entries and self._pool is None:
                return
            torch = _torch()
            try:
                torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
            for e in list(self._entries.values()):
                e.graph = None
                e.static_args = e.static_kwargs = e.static_out = None
                e.pool = None
            self._entries.clear()
            self._pool = None
            self.ledger.sub(self._pool_bytes_total)
            self._pool_bytes_total = 0
            gc.collect()
            try:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    def new_item(self) -> None:
        with self._lock:
            self.stats_["items"] += 1
            if self.reset_on_item and self._entries:
                self.reset("item")
                return
            if self.module is not None and self._entries and self._storage_sig is not None:
                if storage_signature(self.module) != self._storage_sig:
                    self._say("module parameters or buffers moved since capture, dropping all captured graphs")
                    self.reset("storage_moved")

    def _release(self, ent: _Entry) -> None:
        torch = _torch()
        try:
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass
        if getattr(ent, '_accounted', False):
            self._pool_bytes_total -= int(ent.pool_bytes or 0)
            self.ledger.sub(ent.pool_bytes)
            ent._accounted = False
        ent.graph = None
        ent.static_args = ent.static_kwargs = ent.static_out = None
        ent.pool = None
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass

    def _evict_one(self) -> None:
        _, ent = self._entries.popitem(last=False)
        self._release(ent)
        self.stats_["evictions"] += 1

    def _drop_entry(self, ent: _Entry) -> None:
        if ent.key in self._entries:
            del self._entries[ent.key]
        if self.pool_kind == "generation" and self._entries:
            self.reset("dropped_member")  # Graphs that share a pool must be freed together.
            return
        self._release(ent)

    def _eager(self, kind: str, fn, args, kwargs, key=None, reason: str = ""):
        self.stats_["eager_" + kind] += 1
        if kind not in ("sighting", "grad") or self.verbose:
            self._say(
                f"eager ({kind}){': ' + reason if reason else ''}",
                once_key=("eager", kind, key if key is None or isinstance(key, str) else self._short(key), reason),
            )
        return fn(*args, **kwargs)

    def _check_available(self) -> Optional[str]:
        if self._checked:
            return None
        ok, why = availability()
        if not ok:
            if self.strict:
                raise CaptureUnavailable(why)
            self.disable(str(why))
            return why
        self._checked = True
        return None

    def _budget_bytes(self) -> Optional[int]:
        b = self.ledger.budget()
        if b is not None and not self._budget_announced:
            self._budget_announced = True
            self._say(
                f"memory budget for graph pools: {b / 2**30:.2f} GiB. New shapes run eagerly once "
                "captured graphs fill it."
            )
        return b

    def _admit(self, key, args, kwargs) -> Optional[str]:
        """Return None to capture this key, or the reason it runs eagerly."""
        if len(self._entries) >= self.max_entries:
            if self.on_full == "eager":
                return f"full: {len(self._entries)} live graphs (max_entries={self.max_entries}); this key runs eager"
            if self.on_full == "reset":
                self._say(
                    f"cache full ({self.max_entries} graphs), dropping all captured graphs", once_key=("fullreset",)
                )
                self.reset("full")
            else:
                while len(self._entries) >= self.max_entries:
                    self._evict_one()
        budget = self._budget_bytes()
        if budget is not None:
            torch = _torch()
            if self.estimate_bytes is not None:
                est = int(self.estimate_bytes(key, args, kwargs))
            else:
                est = max([int(e.pool_bytes or 0) for e in self._entries.values()] + [0])
            free_now = torch.cuda.mem_get_info()[0] + (torch.cuda.memory_reserved() - torch.cuda.memory_allocated())
            if self.ledger.bytes_total + est > budget:
                return (
                    f"budget: pools {self.ledger.bytes_total / 2**30:.2f} GiB + est {est / 2**30:.2f} GiB > budget "
                    f"{budget / 2**30:.2f} GiB"
                )
            if est > free_now:
                return f"budget: est {est / 2**30:.2f} GiB > free {free_now / 2**30:.2f} GiB"
        return None

    def _key_for(self, args, kwargs):
        body = (
            self.key_fn(args, kwargs) if self.key_fn is not None else (tensor_signature(args), tensor_signature(kwargs))
        )
        wsig = tuple(tensor_signature(Held(t)) for t in tree_tensors(self.watch())) if self.watch is not None else None
        return (self.extra_key() if self.extra_key is not None else None, body, wsig)

    def run(self, fn: Callable, *args, **kwargs):
        """Capture or replay `fn(*args, **kwargs)`.

        `fn` must depend only on its arguments and on state fixed between capture and replay.
        """
        return self._run(fn, args, kwargs, None)

    def _run(self, fn: Callable, args, kwargs, keybox: Optional[list]):
        """Implement `run`, appending the cache key to `keybox` if given."""
        with self._lock:
            if self._disabled is not None:
                return self._eager("disabled", fn, _unwrap(args), _unwrap(kwargs), reason=self._disabled)
            why = self._check_available()
            if why is not None:
                return self._eager("disabled", fn, _unwrap(args), _unwrap(kwargs), reason=str(why))
            torch = _torch()
            tensors = tree_tensors(args) + tree_tensors(kwargs)
            uargs, ukwargs = _unwrap(args), _unwrap(kwargs)
            if torch.is_grad_enabled() and any(t.requires_grad for t in tensors):
                return self._eager("grad", fn, uargs, ukwargs, reason="autograd is enabled and an input requires grad")
            devs = {str(t.device) for t in tensors}
            if not tensors or len(devs) != 1 or not next(iter(devs)).startswith("cuda"):
                return self._eager(
                    "device",
                    fn,
                    uargs,
                    ukwargs,
                    reason=f"tensor arguments must be on one CUDA device, got {sorted(devs) or 'no tensors'}",
                )
            if self.gate is not None:
                g = _gate_reason(self.gate(*uargs, **ukwargs))
                if g is not None and g not in self._gate_reasons:
                    self._gate_reasons[g] = 0
                if g is not None:
                    self._gate_reasons[g] += 1
                if g:
                    return self._eager("gate", fn, uargs, ukwargs, key=str(g), reason=str(g))
            if self.mode_fn is not None:
                mode = self.mode_fn()
                if self._mode_seen and mode != self._mode and self._entries:
                    self._say(
                        f"numerics mode changed from {self._mode} to {mode} since the last capture, "
                        "dropping all captured graphs",
                        once_key=("mode", repr(mode)),
                    )
                    self.reset("numerics_mode")
                self._mode, self._mode_seen = mode, True
            key = self._key_for(args, kwargs)
            if keybox is not None:
                keybox.append(key)
            ent = self._entries.get(key)
            if ent is not None:
                self._entries.move_to_end(key)
                if not ent.armed:
                    return self._verify_second(ent, fn, args, kwargs)
                return self._replay(ent, args, kwargs, fn)
            named = self._eager_keys.get(key)
            if named is not None:
                self.stats_["eager_" + named[0]] += 1
                return fn(*uargs, **ukwargs)
            n = self._sightings.get(key, 0) + 1
            self._sightings[key] = n
            pkey = self.policy_key(args, kwargs) if self.policy_key is not None else key
            action, reason, final = self.policy.decide(pkey, n)
            if action != "capture":
                if final:
                    self._eager_keys[key] = ("policy", reason)
                    return self._eager("policy", fn, uargs, ukwargs, key=key, reason=reason)
                return self._eager("sighting", fn, uargs, ukwargs, key=key, reason=reason)
            refusal = self._admit(key, args, kwargs)
            if refusal is not None:
                kind = refusal.split(":", 1)[0]
                self._eager_keys[key] = (kind, refusal)
                return self._eager(kind, fn, uargs, ukwargs, key=key, reason=refusal)
            return self._capture_and_answer(key, fn, args, kwargs, pkey)

    __call__ = run

    def handle(self, fn: Callable, *args, **kwargs) -> "ReplayHandle":
        """Like `run`, but return a ReplayHandle for fast replays in a hot loop."""
        keybox: list = []
        out = self._run(fn, args, kwargs, keybox)
        with self._lock:
            self.handle_stats["handles"] += 1
            ent, reason = None, None
            if self._disabled is not None:
                reason = "disabled:" + str(self._disabled)
            elif not keybox:
                reason = "eager:ran eagerly before a cache key was computed (unavailable, device, grad or gate)"
            else:
                key = keybox[0]  # Use the key that run() computed, not one recomputed after fn ran.
                ent = self._entries.get(key)
                if ent is None:
                    named = self._eager_keys.get(key)
                    reason = f"{named[0]}:{named[1]}" if named else f"sighting:{self._sightings.get(key, 0)}"
                elif not ent.armed or ent.graph is None:
                    reason, ent = "unarmed:verification pending on the next call", None
            self.handle_stats["captured" if ent is not None else "eager"] += 1
            return ReplayHandle(self, ent, out, reason)

    def handle_fields(self) -> List[Tuple[str, Any]]:
        h = self.handle_stats
        return [
            ("handles", h["handles"]),
            ("handle_captured", h["captured"]),
            ("handle_eager", h["eager"]),
            ("handle_replays", h["replays"]),
            ("handle_verified", h["verified"]),
            ("handle_stale", h["stale"]),
        ]

    def _replay(self, ent: _Entry, args, kwargs, fn=None):
        if fn is not None and self.verify_every and (ent.replays + 1) % self.verify_every == 0:
            return self._verify_periodic(ent, fn, args, kwargs)
        if self.on_replay is not None:
            self.on_replay(ent.key)
        tree_copy_into(ent.static_args, args)
        tree_copy_into(ent.static_kwargs, kwargs)
        ent.graph.replay()
        ent.replays += 1
        self.stats_["replays"] += 1
        return tree_clone(ent.static_out) if self.clone_outputs else ent.static_out

    def _verify_periodic(self, ent: _Entry, fn, args, kwargs):
        """Check a replay bitwise against an eager call and return the eager result."""
        torch = _torch()
        t0 = time.perf_counter()
        rng_ref = self._rng_snapshot(torch, ent.device)
        held = _held_tensors(args, kwargs)
        held_before = [t.clone() for t in held]
        tree_copy_into(ent.static_args, args)
        tree_copy_into(ent.static_kwargs, kwargs)
        ref = fn(*_unwrap(args), **_unwrap(kwargs))
        torch.cuda.synchronize(ent.device)
        rng_after = self._rng_snapshot(torch, ent.device)
        if held:
            ref = tree_clone(ref)
            held_after = [t.clone() for t in held]
            _restore(held, held_before)
        if self.on_replay is not None:
            self.on_replay(ent.key)
        self._verification_replay(ent, torch, ent.device, rng_ref, rng_after)
        ent.replays += 1
        self.stats_["replays"] += 1
        self.stats_["verified_replays"] += 1
        ok = bitwise_equal(ent.static_out, ref) and (not held or bitwise_equal(held, held_after))
        self.stats_["verify_s"] += time.perf_counter() - t0
        if ok:
            return ref
        detail = {"max_abs_diff": max_abs_diff(ent.static_out, ref), "stage": "verify_every", "replay": ent.replays}
        self._drop_entry(ent)
        return self._refuse(
            "verify",
            f"periodic check: replay {ent.replays} differs from the eager result ({detail})",
            detail,
            answer=lambda: ref,
            key=ent.key,
        )

    def _rng_snapshot(self, torch, dev):
        if self.rng != "graph":
            return None
        return (torch.cuda.get_rng_state(dev), [g.get_state() for g in self.generators])

    def _rng_restore(self, snap, torch, dev) -> None:
        if snap is None:
            return
        torch.cuda.set_rng_state(snap[0], dev)
        for g, st in zip(self.generators, snap[1]):
            g.set_state(st)

    def _verification_replay(self, ent: _Entry, torch, dev, rng_ref, rng_after) -> None:
        self._rng_restore(rng_ref, torch, dev)
        try:
            ent.graph.replay()
            torch.cuda.synchronize(dev)
        finally:
            self._rng_restore(rng_after, torch, dev)

    def _verify_second(self, ent: _Entry, fn, args, kwargs):
        torch = _torch()
        dev = ent.device
        t0 = time.perf_counter()
        rng_ref = self._rng_snapshot(torch, dev)
        held = _held_tensors(args, kwargs)
        held_before = [t.clone() for t in held]
        tree_copy_into(ent.static_args, args)  # Copy inputs before the eager call, which may mutate them.
        tree_copy_into(ent.static_kwargs, kwargs)
        ref = fn(*_unwrap(args), **_unwrap(kwargs))
        torch.cuda.synchronize(dev)
        rng_after = self._rng_snapshot(torch, dev)
        if held:
            ref = tree_clone(ref)
            held_after = [t.clone() for t in held]
            _restore(held, held_before)
        if self.on_replay is not None:
            self.on_replay(ent.key)
        self._verification_replay(ent, torch, dev, rng_ref, rng_after)
        ok = bitwise_equal(ent.static_out, ref) and (not held or bitwise_equal(held, held_after))
        self.stats_["verify_s"] += time.perf_counter() - t0
        if ok:
            ent.armed = True
            self.stats_["verify_pass"] += 1
            self.stats_["eager_unarmed"] += 1
            if self.verbose:
                self._say(f"graph enabled after the second verification, key={self._short(ent.key)}")
            return ref
        detail = {"max_abs_diff": max_abs_diff(ent.static_out, ref), "stage": "verify2"}
        self._drop_entry(ent)
        return self._refuse(
            "verify",
            f"replay on a new input differs from the eager result ({detail}). The callable reads "
            "state outside its arguments",
            detail,
            answer=lambda: ref,
            key=ent.key,
        )

    def _refuse(self, kind: str, message: str, detail: Optional[dict], answer: Callable, key):
        self.stats_["refused_" + kind] += 1
        if self.strict:
            raise CaptureRefused(kind, f"{self.name}: {message}", detail)
        self.disable(f"refused ({kind}): {message}")
        return answer()

    def _capture_and_answer(self, key, fn, args, kwargs, pkey=None):
        torch = _torch()
        tensors0 = tree_tensors(args) + tree_tensors(kwargs)
        if self.rng == "forbid" and self.module is not None:
            live = modules_in_train_mode(self.module)
            if live:
                return self._refuse(
                    "rng",
                    f"module has submodules in training mode (dropout active): {live[:5]}. Call "
                    "eval() on them or set rng='graph'",
                    {"stage": "precheck"},
                    answer=lambda: fn(*_unwrap(args), **_unwrap(kwargs)),
                    key=key,
                )
        dev0 = tensors0[0].device
        held = _held_tensors(args, kwargs)
        # Snapshot Held buffers so warm-up, capture and verification start from this call's state.
        ref_box: Dict[str, Any] = {
            "rng_ref": self._rng_snapshot(torch, dev0),
            "held": held,
            "held_before": [t.clone() for t in held],
        }
        if self.verify >= 1 or self.mutates_copied_inputs:
            ref_box["inputs"] = (tree_clone(_strip_held(args)), tree_clone(_strip_held(kwargs)))
        # The capturing call returns this eager result, computed before warm-up and capture.
        v = fn(*_unwrap(args), **_unwrap(kwargs))
        torch.cuda.synchronize(dev0)
        # With Held buffers, clone the outputs, which may alias a buffer that warm-up rewrites.
        ref_box["v"] = tree_clone(v) if held else v
        ref_box["held_after"] = [t.clone() for t in held]
        ref_box["rng_after"] = self._rng_snapshot(torch, dev0)
        if (
            "inputs" in ref_box
            and not self.mutates_copied_inputs
            and not (
                bitwise_equal(ref_box["inputs"][0], _strip_held(args))
                and bitwise_equal(ref_box["inputs"][1], _strip_held(kwargs))
            )
        ):
            ref_box.pop("inputs", None)
            return self._refuse(
                "mutates_inputs",
                "the callable modifies a copied input tensor in place, and a replay would not update the caller's "
                "tensor. Set mutates_copied_inputs=True if the caller uses the returned tensors, pass a persistent "
                "buffer as graphs.Held(buffer), or make the callable functional",
                {"stage": "precheck"},
                answer=lambda: ref_box["v"],
                key=key,
            )
        _hoist.set_capturing(True)  # Hoisted constants are computed inline, not cached, during warm-up and capture.
        try:
            return self._capture_body(torch, key, fn, args, kwargs, pkey, ref_box)
        finally:
            _hoist.set_capturing(False)
            if held:  # Leave the caller's Held buffers as the eager call left them.
                try:
                    _restore(held, ref_box["held_after"])
                    torch.cuda.synchronize(dev0)
                except Exception:  # noqa: BLE001
                    pass

    def _capture_body(self, torch, key, fn, args, kwargs, pkey, ref_box):
        tensors = tree_tensors(args) + tree_tensors(kwargs)
        dev = tensors[0].device
        t0 = time.perf_counter()

        def answer():
            return ref_box["v"]

        ent = _Entry(key)
        ent.device = dev
        ent.static_args = tree_clone(args)
        ent.static_kwargs = tree_clone(kwargs)
        src_args, src_kwargs = ref_box["inputs"] if self.mutates_copied_inputs else (args, kwargs)
        tree_copy_into(ent.static_args, src_args)
        tree_copy_into(ent.static_kwargs, src_kwargs)
        rng_before = torch.cuda.get_rng_state(dev)
        gens_before = [g.get_state() for g in self.generators]
        idle = _IDLE_STREAMS.setdefault(dev, []) if self.pool_kind == "private" else []
        try:
            side = idle.pop()
        except IndexError:
            side = torch.cuda.Stream(device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        try:
            eager_s = None
            with torch.cuda.stream(side):
                for i in range(self.warmup):
                    _restore(ref_box["held"], ref_box["held_before"])
                    if self.mutates_copied_inputs:
                        tree_copy_into(ent.static_args, src_args)
                        tree_copy_into(ent.static_kwargs, src_kwargs)
                    if i == self.warmup - 1:
                        torch.cuda.synchronize(dev)
                        tw = time.perf_counter()
                    fn(*ent.static_args, **ent.static_kwargs)
                torch.cuda.synchronize(dev)
                eager_s = time.perf_counter() - tw
            torch.cuda.current_stream(dev).wait_stream(side)
            torch.cuda.synchronize(dev)
        except Exception as e:  # noqa: BLE001  # Warm-up failed: only the generator state needs restoring.
            if is_oom(e):  # Raise OOM instead of falling back to eager.
                raise
            try:
                torch.cuda.synchronize(dev)
            except Exception:  # noqa: BLE001
                pass
            torch.cuda.set_rng_state(rng_before, dev)
            return self._fail(f"warm-up raised {e!r}", {"healthy": True, "stage": "warmup"}, answer, key)
        drew = not bool(torch.equal(rng_before, torch.cuda.get_rng_state(dev)))
        if drew or self.rng == "graph":
            torch.cuda.set_rng_state(rng_before, dev)  # Warm-up must not advance the caller's RNG state.
            for g, st in zip(self.generators, gens_before):
                g.set_state(st)
        if drew and self.rng == "forbid":
            return self._refuse(
                "rng",
                "the callable drew random numbers from the CUDA generator during warm-up (rng='forbid'). Move the "
                "draws outside the graphed callable or create the cache with rng='graph'",
                {"stage": "warmup"},
                answer=answer,
                key=key,
            )
        tree_copy_into(ent.static_args, src_args)  # Warm-up may have written into the static inputs.
        tree_copy_into(ent.static_kwargs, src_kwargs)
        _restore(ref_box["held"], ref_box["held_before"])
        free0 = None
        if self.ledger.measuring or self.verbose:
            try:
                torch.cuda.empty_cache()
                free0 = torch.cuda.mem_get_info()[0]
            except Exception:  # noqa: BLE001
                free0 = None
        if self.pool_kind == "generation":
            if self._pool is None:
                self._pool = torch.cuda.graph_pool_handle()
            pool = self._pool
        else:
            pool = torch.cuda.graph_pool_handle()
        graph = torch.cuda.CUDAGraph()
        for g in self.generators:
            reg = getattr(graph, "register_generator_state", None)
            if reg is None:
                return self._refuse(
                    "rng",
                    f"torch {torch.__version__} has no CUDAGraph.register_generator_state, so "
                    "generators= is not supported",
                    {"stage": "register"},
                    answer=answer,
                    key=key,
                )
            reg(g)
        began = False
        ended = False
        t1 = time.perf_counter()
        ctx, ent.capture_error_mode = _graph_context(torch, graph, pool, side, self.capture_error_mode)
        ctx, home = _NotingCapture(ctx), torch.cuda.current_stream(dev)
        try:
            with ctx:
                began = True
                ent.static_out = fn(*ent.static_args, **ent.static_kwargs)
            ended = True
            torch.cuda.synchronize(dev)
        except Exception as e:  # noqa: BLE001
            rep: Dict[str, Any] = {"stage": "capture"}
            traceback.clear_frames(e.__traceback__)  # Free the failed call's tensors before a possible retry.
            # graph.reset() releases the graph's share of the pool, so recovery must not release it again.
            if ctx.owns_pool:
                ended = True
                graph.reset()
            try:
                rep.update(
                    recover_after_failed_capture(
                        graph=graph,
                        pool=pool,
                        device=dev.index,
                        capture_began=began,
                        capture_ended=ended,
                        raise_if_unhealthy=False,
                    )
                )
            except Exception as e2:  # noqa: BLE001
                rep["recovery_error"] = repr(e2)[:200]
                rep["healthy"] = False
            if torch.cuda.current_stream(dev) != home:  # PyTorch may leave the capture stream current.
                torch.cuda.set_stream(home)
            try:
                torch.cuda.set_rng_state(rng_before, dev)
            except Exception:  # noqa: BLE001
                pass
            del graph
            ent.static_args = ent.static_kwargs = ent.static_out = None
            # Check health before re-raising OOM, so an unhealthy recovery raises CaptureFailed.
            if not rep.get("healthy"):
                return self._fail(f"capture raised {e!r}", rep, answer, key)
            if is_oom(e):  # Raise OOM instead of falling back to eager.
                raise e
            return self._fail(f"capture raised {e!r}", rep, answer, key)
        if self.rng == "graph":
            torch.cuda.set_rng_state(rng_before, dev)
            for g, st in zip(self.generators, gens_before):
                g.set_state(st)
        ent.graph, ent.pool = graph, pool
        weakref.finalize(graph, idle.append, side)
        ent.capture_s = time.perf_counter() - t1
        if free0 is not None:
            try:
                torch.cuda.empty_cache()
                ent.pool_bytes = max(0, int(free0 - torch.cuda.mem_get_info()[0]))
            except Exception:  # noqa: BLE001
                ent.pool_bytes = 0
        if self.verify >= 1:
            tv = time.perf_counter()
            tree_copy_into(ent.static_args, src_args)
            tree_copy_into(ent.static_kwargs, src_kwargs)
            _restore(ref_box["held"], ref_box["held_before"])
            torch.cuda.synchronize(dev)
            tr = time.perf_counter()
            self._verification_replay(ent, torch, dev, ref_box.get("rng_ref"), ref_box.get("rng_after"))
            replay_s = time.perf_counter() - tr
            ok = bitwise_equal(ent.static_out, ref_box["v"])
            held_ok = bitwise_equal(ref_box["held"], ref_box["held_after"])
            self.stats_["verify_s"] += time.perf_counter() - tv
            if not (ok and held_ok):
                detail = {
                    "max_abs_diff": max_abs_diff(ent.static_out, ref_box["v"]),
                    "held_max_abs_diff": (
                        max_abs_diff(ref_box["held"], ref_box["held_after"]) if ref_box["held"] else None
                    ),
                    "stage": "verify1",
                }
                self._release(ent)
                del graph
                return self._refuse(
                    "verify",
                    f"replay differs from the eager result on the capture inputs ({detail}). A kernel in the callable "
                    "is not capture-safe or reads memory produced outside the graph",
                    detail,
                    answer=answer,
                    key=key,
                )
            self.stats_["verify_pass"] += 1
        else:
            replay_s = None
        ent.eager_s, ent.replay_s = eager_s, replay_s
        try:
            self.policy.observe(
                pkey if pkey is not None else key, capture_s=ent.capture_s, eager_s=eager_s, replay_s=replay_s
            )
        except Exception as e:  # noqa: BLE001
            self._say(f"policy.observe raised {e!r} (ignored)")
        ent.armed = self.verify < 2
        self._entries[key] = ent
        self._pool_bytes_total += int(ent.pool_bytes or 0)
        self.ledger.add(ent.pool_bytes)
        ent._accounted = True
        self.stats_["pool_bytes"] = self._pool_bytes_total
        self.stats_["captures"] += 1
        self.stats_["capture_s"] += time.perf_counter() - t0
        if self.module is not None:
            self._storage_sig = storage_signature(self.module)
        if self.on_capture is not None:
            self.on_capture(key)
        if self.verbose:
            self._say(
                f"captured key={self._short(key)} warmup={self.warmup} capture_s={ent.capture_s:.3f} "
                f"pool_mib={ent.pool_bytes / 2**20:.0f} verify={'pass' if self.verify else 'off'} armed={ent.armed} "
                f"live={len(self._entries)} rng={self.rng} capture_error_mode={ent.capture_error_mode} "
                f"eager_ms={'%.2f' % (1e3 * eager_s) if eager_s is not None else 'na'} "
                f"replay_ms={'%.2f' % (1e3 * replay_s) if replay_s is not None else 'na'}"
            )
        return ref_box["v"]

    def _fail(self, message: str, rep: dict, answer: Callable, key):
        self.stats_["failures"] += 1
        healthy = bool(rep.get("healthy", False))
        self._say(f"graph capture failed: {message}; recovery={rep}")
        if self.strict or not healthy:
            raise CaptureFailed(f"{self.name}: {message} (recovery: {rep})", rep)
        if self.on_fail == "key" and key is not None:
            self._eager_keys[key] = ("failed", message)
            self._say(
                f"key {self._short(key)} will run eagerly after a failed capture (counted as eager_failed): {message}"
            )
        else:
            self.disable(f"capture failed: {message}")
        return answer()

    def drop(self, key) -> bool:
        with self._lock:
            ent = self._entries.get(key)
            if ent is None:
                return False
            if self.pool_kind == "generation":
                self._say(
                    f"drop({self._short(key)}) is not supported for a generation pool; use reset() to drop all graphs"
                )
                return False
            self._drop_entry(ent)
            self.stats_["drops"] += 1
            return True

    def stats(self) -> dict:
        with self._lock:
            d = dict(self.stats_)
            d.update(
                name=self.name,
                strict=self.strict,
                pool=self.pool_kind,
                rng=self.rng,
                verify=self.verify,
                keys=len(self._entries),
                resets=dict(self.resets),
                disabled=self._disabled,
                gate_reasons=dict(self._gate_reasons),
                budget_bytes=self.ledger.budget() if self.ledger.measuring else None,
                ledger_mib=int(self.ledger.bytes_total / 2**20),
                state=self.state(),
                eager=sum(self.stats_["eager_" + k] for k in EAGER_KINDS),
                refused=sum(self.stats_["refused_" + k] for k in REFUSED_KINDS),
                per_key=[
                    {
                        "key": self._short(e.key),
                        "replays": e.replays,
                        "capture_s": round(e.capture_s, 4),
                        "pool_bytes": e.pool_bytes,
                        "armed": e.armed,
                        "eager_s": e.eager_s,
                        "replay_s": e.replay_s,
                    }
                    for e in self._entries.values()
                ],
            )
            return d

    def state(self) -> str:
        s = self.stats_
        if self._disabled is not None:
            return "disabled:" + self._disabled.replace(" ", "_")[:80]
        if s["replays"] > 0:
            return "active"
        if s["captures"] > 0:
            return "captured"
        if sum(s["eager_" + k] for k in EAGER_KINDS) > 0:
            return "eager"
        return "idle"

    def evidence_fields(self) -> List[Tuple[str, Any]]:
        s = self.stats_
        return [
            ("lever", self.name),
            ("state", self.state()),
            ("captures", s["captures"]),
            ("replays", s["replays"]),
            ("eager", {k: s["eager_" + k] for k in EAGER_KINDS if s["eager_" + k]}),
            ("refused", {k: s["refused_" + k] for k in REFUSED_KINDS if s["refused_" + k]}),
            ("failures", s["failures"]),
            ("resets", dict(self.resets) or None),
            ("keys", len(self._entries)),
            ("items", s["items"]),
            ("strict", int(self.strict)),
            ("pool", self.pool_kind),
            ("rng", self.rng),
            ("verify", self.verify),
            ("inputs", "copied-mutable" if self.mutates_copied_inputs else "copied"),
            ("policy", self.policy.describe().replace(" ", "")),
            ("capture_s", round(s["capture_s"], 3)),
            ("pool_mib", int(self._pool_bytes_total / 2**20)),
        ]

    def evidence_line(self, tag: str, name: Optional[str] = None) -> str:
        fields = self.evidence_fields()
        detail = [(k, v) for k, v in fields if k not in ("lever", "state")]
        if self._disabled is not None:
            head = [
                ("name", name or self.name),
                ("state", "skipped"),
                ("reason", self._disabled),
                ("impl", "cuda_graphs"),
                ("origin", "core"),
                ("graphs", "disabled"),
            ]
        else:
            head = [
                ("name", name or self.name),
                ("state", "on"),
                ("impl", "cuda_graphs"),
                ("origin", "core"),
                ("graphs", self.state()),
            ]
        return f"{report.prefix(tag)} LEVER {report.kv(*(head + detail))}"

    def partial(self) -> Optional[str]:
        s = self.stats_
        if self._disabled is not None:
            return f"disabled: {self._disabled}"
        if s["failures"] or any(s["refused_" + k] for k in REFUSED_KINDS):
            return "failures=%d refused=%s" % (s["failures"], {k: s["refused_" + k] for k in REFUSED_KINDS})
        return None


def graphed(cache: GraphCache, fn: Callable) -> Callable:
    def _wrapped(*args, **kwargs):
        return cache.run(fn, *args, **kwargs)

    _wrapped.__wrapped__ = fn  # type: ignore[attr-defined]
    _wrapped.graph_cache = cache  # type: ignore[attr-defined]
    return _wrapped


class HandleUnavailable(RuntimeError):
    """Raised when using a handle that holds no captured graph."""


class HandleStale(RuntimeError):
    """Raised when using a handle whose entry the cache has since dropped."""


class ReplayHandle:
    """Replay one captured GraphCache entry without copying inputs or cloning outputs.

    Each replay overwrites the previous outputs. Moved weights, changed numerics settings and
    changed input shapes are not detected.
    """

    __slots__ = ("cache", "_ent", "first_out", "reason", "key")

    def __init__(self, cache: GraphCache, ent: Optional[_Entry], first_out, reason: Optional[str]):
        self.cache = cache
        self._ent = ent
        self.first_out = first_out
        self.reason = reason
        self.key = ent.key if ent is not None else None

    @property
    def captured(self) -> bool:
        return self._ent is not None

    @property
    def alive(self) -> bool:
        e = self._ent
        return e is not None and e.graph is not None and self.cache._entries.get(e.key) is e

    @property
    def out(self):
        if self._ent is None:
            return self.first_out
        return self._live_entry().static_out

    @property
    def static_args(self):
        return self._ent.static_args if self._ent is not None else None

    @property
    def static_kwargs(self):
        return self._ent.static_kwargs if self._ent is not None else None

    @property
    def replays(self) -> int:
        return int(self._ent.replays) if self._ent is not None else 0

    def _live_entry(self) -> _Entry:
        if self._ent is None:
            raise HandleUnavailable(f"{self.cache.name}: nothing captured for this call ({self.reason})")
        if not self.alive:
            with self.cache._lock:
                self.cache.handle_stats["stale"] += 1
            raise HandleStale(
                f"{self.cache.name}: the cache dropped this entry "
                f"(resets={dict(self.cache.resets)}); call handle() again"
            )
        return self._ent

    def replay(self):
        ent = self._live_entry()
        cache = self.cache
        if cache.on_replay is not None:
            cache.on_replay(ent.key)
        ent.graph.replay()
        with cache._lock:
            ent.replays += 1
            cache.stats_["replays"] += 1
            cache.handle_stats["replays"] += 1
        return ent.static_out

    def copy_in(self, *args, **kwargs) -> int:
        ent = self._live_entry()
        return tree_copy_into(ent.static_args, args) + tree_copy_into(ent.static_kwargs, kwargs)

    def verify(self, fn: Callable, *args, **kwargs) -> bool:
        ent = self._live_entry()
        cache = self.cache
        with cache._lock:
            ref = cache._verify_periodic(ent, fn, args, kwargs)
            cache.handle_stats["verified"] += 1
            ok = self.alive
            if not ok:
                self.first_out = ref
            return ok

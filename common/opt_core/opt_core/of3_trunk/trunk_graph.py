"""CUDA-graph capture and replay of `PairFormerStack.forward`.

The stack is launch-bound at small token counts. Each input signature runs eagerly once, then is
captured and replayed on later calls. Graphs are kept for one token count at a time.

The graph memory pool keeps the stack's activations allocated, so token counts above `nmax` run eagerly.
"""

from __future__ import annotations

import atexit
import os
import sys
import time
from typing import Any, Dict, Optional

from .. import of3_users_code
from ..precision.policy import _fp32_state

PREFIX = "[opt_core/of3_trunk.trunk_graph]"
ENV: Optional[str] = None
ENV_NMAX: Optional[str] = None
VALUES = ("1",)
NMAX_DEFAULT = 1024
M_PF: Optional[str] = None
CONFIGURABLE = ("PREFIX", "ENV", "ENV_NMAX", "M_PF")
# `PairFormerStack.forward` parameter order, for mapping positional arguments.
PF_PARAMS = (
    "s", "z", "single_mask", "pair_mask", "chunk_size", "use_deepspeed_evo_attention", "use_cueq_triangle_kernels",
    "use_triton_triangle_kernels", "use_lma", "inplace_safe", "_mask_trans",
)
TENSOR_ARGS = ("s", "z", "single_mask", "pair_mask")


def configure(**kw) -> None:
    for k, v in kw.items():
        if k not in CONFIGURABLE:
            raise KeyError(f"{__name__}.configure: unknown setting {k!r} (known: {', '.join(CONFIGURABLE)})")
        globals()[k] = v


STATE: Dict[str, Any] = {
    "installed": False, "state": "off", "reason": "", "nmax": None, "eager_first": 0, "captures": 0, "replays": 0,
    "replayed_block_calls": 0, "drops": 0, "fallback": {}, "capture_ms": [], "patched": [],
}
_G: Dict[str, Any] = {"pool": None, "stream": None, "n_tok": None, "entries": {}}


def _log(msg: str) -> None:
    sys.stderr.write(f"{PREFIX} {msg}\n")


def _count(d: dict, k, n: int = 1) -> None:
    d[k] = d.get(k, 0) + n


def requested(environ=None) -> bool:
    environ = os.environ if environ is None else environ
    if not ENV:
        return False
    v = (environ.get(ENV) or "").strip()
    if not v:
        return False
    if v not in VALUES:
        raise ValueError(f"{ENV}={v!r} is not one of {'|'.join(VALUES)}")
    return True


def nmax(environ=None) -> int:
    environ = os.environ if environ is None else environ
    raw = (environ.get(ENV_NMAX) or "").strip() if ENV_NMAX else ""
    if not raw:
        return NMAX_DEFAULT
    try:
        v = int(raw)
    except ValueError:
        raise ValueError(f"{ENV_NMAX} must be an integer token count, got {raw!r}") from None
    if v < 0:
        raise ValueError(f"{ENV_NMAX}={raw!r} must be >= 0")
    return v


def serving() -> bool:
    return STATE["state"] == "on"


REDO = None  # Optional callback on the replayed z output. Returning True reruns the call.


def release() -> int:
    """Drop all captured graphs and the pool, returning the number dropped."""
    n = sum(1 for e in _G["entries"].values() if isinstance(e, dict) and "graph" in e)
    _G["entries"].clear()
    _G["n_tok"] = None
    _G["pool"] = None
    if n:
        STATE["drops"] += n
    return n


def _cueq_min() -> int:
    try:
        from cuequivariance_ops_torch.triangle_attention import CUEQ_TRIATTN_FALLBACK_THRESHOLD  # noqa: N811

        return int(CUEQ_TRIATTN_FALLBACK_THRESHOLD)
    except Exception as e:  # noqa: BLE001
        from ..oom import is_oom

        if is_oom(e):
            raise
        return 100


def _record_now(cached_entry, t):
    import torch

    if isinstance(cached_entry, torch.Size):
        return t.shape
    if (
        isinstance(cached_entry, (tuple, list))
        and len(cached_entry) == 2
        and isinstance(cached_entry[0], torch.Size)
        and isinstance(cached_entry[1], int)
    ):
        return type(cached_entry)((t.shape, t.dtype.itemsize))
    return None


def _tuner_records(stack, s_, z_, chunk_size):
    """Return the chunk-size tuner's cached and current argument data, or None."""
    tuner = getattr(stack, "chunk_size_tuner", None)
    if tuner is None or chunk_size is None:
        return None
    cached = getattr(tuner, "cached_arg_data", None)
    if cached is None:
        return None
    if not isinstance(cached, (tuple, list)) or len(cached) != 2:
        return cached, None
    now = tuple(_record_now(c, t) for c, t in zip(cached, (s_, z_)))
    return cached, (None if any(n is None for n in now) else now)


def _before_capture(forward, *a, **k):
    """Run eagerly using the same kernels as the graph, unless MODEL_OPT_PLAIN_SUMS=1.

    This keeps results the same before and after capture.
    """
    from ..of3_sampler.dit_rows import BEFORE_CAPTURE

    was = BEFORE_CAPTURE.set(os.environ.get("MODEL_OPT_PLAIN_SUMS", "") in ("", "0"))
    try:
        return forward(*a, **k)
    finally:
        BEFORE_CAPTURE.reset(was)


def _tuner_settled(stack, s_, z_, chunk_size) -> bool:
    """Return True if upstream's chunk-size tuner will not run in this call.

    A capture would otherwise record the tuner's trial runs in the graph.
    """
    tuner = getattr(stack, "chunk_size_tuner", None)
    if tuner is None or chunk_size is None:
        return True
    recs = _tuner_records(stack, s_, z_, chunk_size)
    if recs is None:
        return False
    cached, now = recs
    if now is None:
        _count(STATE["fallback"], "tuner_format_unknown")
    return now is not None and tuple(cached) == tuple(now)


def _storage_signature(module) -> tuple:
    """Return the parameter and buffer addresses baked into the graph."""
    return tuple(t.data_ptr() for t in module.parameters()) + tuple(t.data_ptr() for t in module.buffers())


def _make_forward(orig):
    import torch

    NMAX = STATE["nmax"]
    CUEQ_MIN = _cueq_min()

    def _sig(t):
        return (tuple(t.shape), tuple(t.stride()), t.dtype, t.device.index)

    def _mode():
        try:
            on = torch.is_autocast_enabled("cuda")
            dt = torch.get_autocast_dtype("cuda") if on else None
        except TypeError:
            on = torch.is_autocast_enabled()
            dt = torch.get_autocast_gpu_dtype() if on else None
        return (
            on,
            dt,
            torch.are_deterministic_algorithms_enabled(),
            *_fp32_state(torch),
            torch.backends.cudnn.deterministic,
        )

    def _fb(why, self, a, k):
        _count(STATE["fallback"], why)
        return orig(self, *a, **k)

    def forward(self, *a, **k):
        if not serving():
            return orig(self, *a, **k)
        args = dict(zip(PF_PARAMS, a))
        args.update(k)
        ts = [args.get(n) for n in TENSOR_ARGS]
        if any(not isinstance(t, torch.Tensor) for t in ts):
            return _fb("non_tensor_arg", self, a, k)
        z_ = ts[1]
        n_tok = int(z_.shape[-2])
        if self.training or (torch.is_grad_enabled() and any(t.requires_grad for t in ts)):
            return _fb("grad", self, a, k)
        if not z_.is_cuda:
            return _fb("cpu", self, a, k)
        if torch.cuda.is_current_stream_capturing():
            return _fb("already_capturing", self, a, k)
        if n_tok > NMAX:
            return _fb("n_tok_gt_nmax", self, a, k)
        if args.get("use_deepspeed_evo_attention") and (not args.get("use_cueq_triangle_kernels") or n_tok <= CUEQ_MIN):
            # DeepSpeed's DS4Sci attention launches on the legacy default stream, which cannot be captured.
            return _fb("ds4sci_attention", self, a, k)
        if args.get("use_lma"):
            return _fb("lma", self, a, k)
        if torch.cuda.get_allocator_backend() == "cudaMallocAsync":
            of3_users_code.tell("trunk_graph", "it needs PyTorch's own allocator, not cudaMallocAsync")
            return _fb("allocator", self, a, k)
        consts = tuple(
            (n, v)
            for n, v in sorted(args.items())
            if n not in TENSOR_ARGS and isinstance(v, (bool, int, float, str, type(None)))
        )
        key = (id(self), tuple(_sig(t) for t in ts), consts, _mode())
        if _G["n_tok"] != n_tok:
            dropped = release()
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                if dropped:
                    _log(f"token count changed to {n_tok}, dropped {dropped} CUDA graph(s)")
            _G["n_tok"] = n_tok
        e = _G["entries"].get(key)
        if e is None:
            _G["entries"][key] = {"state": "seen"}
            STATE["eager_first"] += 1
            return _before_capture(orig, self, *a, **k)
        dev = z_.device
        if "graph" not in e:
            if e.get("state") == "uncapturable":
                return _fb("uncapturable_key", self, a, k)
            # Capture on a later call if the chunk-size tuner would run in this one.
            if not _tuner_settled(self, ts[0], z_, args.get("chunk_size")):
                STATE["eager_first"] += 1
                _count(STATE["fallback"], "capture_deferred:tuner_unsettled")
                return _before_capture(orig, self, *a, **k)
            t0 = time.perf_counter()
            if _G["pool"] is None:
                _G["pool"] = torch.cuda.graph_pool_handle()
            if _G["stream"] is None:
                _G["stream"] = torch.cuda.Stream(device=dev)
            static_in = [t.clone() for t in ts]
            cargs = dict(args)
            for n, t in zip(TENSOR_ARGS, static_in):
                cargs[n] = t
            st = _G["stream"]
            torch.cuda.synchronize(dev)
            st.wait_stream(torch.cuda.current_stream(dev))
            rng_before = torch.cuda.get_rng_state(dev)
            graph = torch.cuda.CUDAGraph()
            try:
                # Disable the autocast cache, since the graph would outlive the cached weights.
                uncached = torch.autocast(
                    "cuda", torch.get_autocast_dtype("cuda"), torch.is_autocast_enabled("cuda"), cache_enabled=False
                )
                with uncached, torch.cuda.graph(graph, pool=_G["pool"], stream=st, capture_error_mode="thread_local"):
                    static_out = orig(self, **cargs)
            except Exception as ex:  # noqa: BLE001
                from opt_core.oom import is_oom

                if is_oom(ex):
                    raise
                torch.cuda.synchronize(dev)
                _G["entries"][key] = {"state": "uncapturable"}
                _log(
                    f"CUDA graph capture failed for n_tok={n_tok} ({type(ex).__name__}: {str(ex)[:200]}). This shape "
                    "runs eagerly from now on."
                )
                return _fb(f"capture_failed:{type(ex).__name__}", self, a, k)
            torch.cuda.current_stream(dev).wait_stream(st)
            torch.cuda.synchronize(dev)
            if not torch.equal(rng_before, torch.cuda.get_rng_state(dev)):
                torch.cuda.set_rng_state(rng_before, dev)
                _G["entries"][key] = {"state": "uncapturable"}
                return _fb("consumes_rng", self, a, k)
            if not (
                isinstance(static_out, tuple)
                and len(static_out) == 2
                and all(isinstance(o, torch.Tensor) for o in static_out)
            ):
                _G["entries"][key] = {"state": "uncapturable"}
                return _fb("output_form", self, a, k)
            e.update(graph=graph, static_in=static_in, static_out=static_out, storage_sig=_storage_signature(self))
            STATE["captures"] += 1
            ms = (time.perf_counter() - t0) * 1e3
            STATE["capture_ms"].append(round(ms))
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                _log(
                    f"captured PairFormerStack n_blocks={len(getattr(self, 'blocks', []))} n_tok={n_tok} "
                    f"key#{len(_G['entries'])} in {ms:.0f} ms"
                )
        # The graph holds parameter and buffer addresses, so never replay after weights move.
        if e["storage_sig"] != _storage_signature(self):
            del _G["entries"][key]
            return _fb("storage_moved", self, a, k)
        # The graph reuses static buffers, so copy inputs in and clone the outputs.
        for dst, src in zip(e["static_in"], ts):
            with torch.inference_mode():
                dst.copy_(src)
        e["graph"].replay()
        STATE["replays"] += 1
        STATE["replayed_block_calls"] += len(getattr(self, "blocks", []))
        if REDO is not None and REDO(e["static_out"][1]):  # Replay leaves the caller's tensors untouched.
            return forward(self, *a, **k)
        return tuple(o.clone() for o in e["static_out"])

    forward.__wrapped__ = orig
    forward._of3opt_trunk_graph = True
    return forward


def census_line() -> str:
    return (
        f"{PREFIX} LEVER name=trunk_graph state={STATE['state']}"
        + (f" reason={STATE['reason']}" if STATE["reason"] else "")
        + f" nmax={STATE['nmax']} eager_first={STATE['eager_first']} captures={STATE['captures']} "
        f"replays={STATE['replays']} replayed_block_calls={STATE['replayed_block_calls']} "
        f"per_call_censuses_exclude_replayed_calls=true drops={STATE['drops']} "
        f"fallback={','.join('%s:%d' % kv for kv in sorted(STATE['fallback'].items())) or 'none'}"
        + (f" capture_ms={','.join(map(str, STATE['capture_ms'][:8]))}" if STATE["capture_ms"] else "")
    )


def install(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    if STATE["installed"] or not requested(environ):
        return STATE
    if not M_PF:
        raise RuntimeError(
            f"{PREFIX} no model module configured: the kit adapter must call configure(M_PF=) before install"
        )
    STATE["nmax"] = nmax(environ)
    import importlib

    PF = importlib.import_module(M_PF)
    orig = PF.PairFormerStack.forward
    if not getattr(orig, "_of3opt_trunk_graph", False):
        PF.PairFormerStack.forward = _make_forward(orig)
        STATE["patched"].append("PairFormerStack.forward")
    STATE.update(installed=True, state="on")
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        _log(
            "installed: PairFormerStack.forward is captured as a CUDA graph on its second call and replayed "
            f"afterwards (nmax={STATE['nmax']}; unsupported calls run the original forward)"
        )
    from opt_core.report import print_status

    atexit.register(lambda: print_status(census_line()))
    return STATE

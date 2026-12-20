"""Cache tensors that stay constant across one RFdiffusion3 sampler roll-out."""
import os

import torch

HOIST = os.environ.get("RFD3_HOIST", "0").strip().lower() in ("1", "true", "on")
PARTS = frozenset(("pll", "downcast", "valid", "where", "dedup"))
CALL_CACHE = {}

import contextlib  # noqa: E402
import functools  # noqa: E402
import logging  # noqa: E402

from opt_core.capture import compile as _core_compile  # noqa: E402

logger = logging.getLogger(__name__)

# RFD3_COMPILE applies torch.compile to the modules in
# rfd3.engine.RFD3InferenceEngine._COMPILE_TARGETS, as in engine.py.
# Compiled results can differ slightly from eager, so this is not for `exact` mode.
COMPILE = os.environ.get("RFD3_COMPILE", "0").strip().lower() in ("1", "true", "on")
# RFD3_TOKEN_SDPA uses SDPA for token pair-bias attention. Results differ slightly from upstream, so
# it is not for `exact` mode.
TOKEN_SDPA = os.environ.get("RFD3_TOKEN_SDPA", "0").strip().lower() in ("1", "true", "on")

nodynamo = functools.partial(_core_compile.nodynamo, active=COMPILE)
COMPILE_DYNAMIC = None
COMPILE_RECORD = _core_compile.CompileRecord("RFD3_COMPILE", dynamic=COMPILE_DYNAMIC, cache_size_limit=64, log=logger.info) if COMPILE else None
# Expected number of frames dynamo skips, keyed by dynamic-shape mode.
COMPILE_FRAMES_SKIPPED = {"auto": 11}


def compile_install(diffusion_module):
    if COMPILE_RECORD is None or diffusion_module is None or COMPILE_RECORD.stats_["installs"]:
        return 0
    from rfd3.engine import RFD3InferenceEngine

    targets = [getattr(diffusion_module, name) for name in RFD3InferenceEngine._COMPILE_TARGETS]
    # Compile in place so load_checkpoint sees the original parameter names.
    for m in targets:
        m._compiled_call_impl = m._call_impl
    return COMPILE_RECORD.install([(m, "_compiled_call_impl") for m in targets])


def compile_describe():
    d = {"RFD3_COMPILE": COMPILE, "installs": 0, "wrapped": 0, "declared": 0, "graphs": 0, "graph_breaks": 0, "frames_ok": 0, "frames_total": 0,
         "frames_skipped": 0, "recompile_limit_hits": 0, "cache_entries_max": None, "cache_size_limit": None, "at_limit": [], "compile_s": 0.0,
         "dynamic": _core_compile.dynamic_word(COMPILE_DYNAMIC), "frames_skipped_allowed": None, "targets": "-", "gate": ""}
    if COMPILE_RECORD is not None:
        c = COMPILE_RECORD.census()
        d.update({k: c[k] for k in d if k in c and k not in ("RFD3_COMPILE",)})
        d["targets"] = ",".join(c["wrapped_names"]) or "-"
        d["frames_skipped_allowed"] = COMPILE_FRAMES_SKIPPED.get(d["dynamic"])
        d["gate"] = "; ".join(COMPILE_RECORD.gate(require_frames=True, max_frames_skipped=None))
    return d


def compile_lever_line(tag):
    return COMPILE_RECORD.line(tag, "RFD3_COMPILE") if COMPILE_RECORD is not None else None


_CONST_IDS = set()
_CONST_PINS = []


def mark_const(*tensors):
    """Register inputs of the current denoiser call that stay constant for the roll-out.

    Pair biases computed from them can be cached, so do not register tensors that change between calls.
    """
    global _CONST_IDS, _CONST_PINS
    # Keep these tensors alive for the call so their ids cannot be reused.
    _CONST_PINS = [t for t in tensors if torch.is_tensor(t)]
    _CONST_IDS = {id(t) for t in _CONST_PINS}


@nodynamo
def is_const(t):
    return id(t) in _CONST_IDS


def part(name):
    return HOIST and name in PARTS


def call_begin():
    CALL_CACHE.clear()
    _DEDUP_ORDER.clear()


def call_end():
    CALL_CACHE.clear()
    _DEDUP_ORDER.clear()


DEDUP_CAPACITY = 3  # Matches the number of atom-decoder blocks.
_DEDUP_ORDER = []


@nodynamo
def call_get_fifo(key, pin, fn, part_name="dedup"):
    """Like call_get, but keep at most DEDUP_CAPACITY results, evicting the oldest first."""
    if not part(part_name):
        return fn()
    pins = pin if isinstance(pin, (tuple, list)) else (pin,)
    k = (key,) + tuple(id(t) for t in pins)
    hit = CALL_CACHE.get(k)
    if hit is not None:
        return hit[1]
    v = fn()
    CALL_CACHE[k] = (pins, v)
    _DEDUP_ORDER.append(k)
    while len(_DEDUP_ORDER) > DEDUP_CAPACITY:
        CALL_CACHE.pop(_DEDUP_ORDER.pop(0), None)
    return v


@nodynamo
def call_get(key, pin, fn, part_name="valid"):
    """Memoize fn() for one denoiser call, keyed on `key` and the ids of the `pin` tensors.

    Those tensors are kept alive so their ids cannot be reused.
    """
    if not part(part_name):
        return fn()
    pins = pin if isinstance(pin, (tuple, list)) else (pin,)
    k = (key,) + tuple(id(t) for t in pins)
    hit = CALL_CACHE.get(k)
    if hit is not None:
        return hit[1]
    v = fn()
    CALL_CACHE[k] = (pins, v)
    return v

HOIST_CACHE = None
HOIST_STATS = {"rollouts": 0, "entries_last": 0, "hits_last": 0}
_HITS = 0


def hoist_begin():
    global HOIST_CACHE, _HITS
    HOIST_CACHE = {} if HOIST else None
    _HITS = 0


def hoist_end():
    global HOIST_CACHE
    if HOIST_CACHE is not None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        HOIST_STATS["rollouts"] += 1
        HOIST_STATS["entries_last"] = len(HOIST_CACHE)
        HOIST_STATS["hits_last"] = _HITS
    HOIST_CACHE = None
    mark_const()


def stepped_aside():
    """Drop the roll-out cache and return a context that forces eager execution.

    Compiled code would not run hooks that were added after compilation.
    """
    hoist_end()
    return torch.compiler.set_stance("force_eager") if COMPILE else contextlib.nullcontext()


def _graph_entry():
    try:
        from rfd3.model import cudagraph_sampler as _cg
        if _cg.graph_mode() is None:
            return None
        return _cg._STATE.get("entry")
    except Exception:
        return None


def signature_token():
    return f"hoist={int(bool(HOIST))};parts={','.join(sorted(PARTS)) if HOIST else '-'};"


def hoist_refresh(entry):
    """Recompute cached tensors into a reused graph entry's buffers, in place.

    Call only after the new roll-out's inputs are copied into the entry's static input buffers.
    """
    h = getattr(entry, "hoist", None)
    if not h:
        return 0
    thunks = getattr(entry, "hoist_thunks", None) or {}
    n = 0
    ac_on = getattr(entry, "autocast_on", True)
    ac_dtype = getattr(entry, "autocast_dtype", None) or torch.bfloat16
    with torch.no_grad(), torch.autocast("cuda", enabled=bool(ac_on), dtype=ac_dtype, cache_enabled=False):
        for key, buf in h.items():
            fn = thunks.get(key)
            if fn is None:
                raise RuntimeError(f"[RFD3_HOIST] Cannot reuse the CUDA graph, because the cached tensor {key!r} can't be recomputed.")
            fresh = fn()
            if isinstance(buf, (tuple, list)):
                for a, b in zip(buf, fresh):
                    a.copy_(b)
            else:
                buf.copy_(fresh)
            n += 1
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return n


@nodynamo
def hoist_get(key, fn):
    """Return the value cached for `key` in this roll-out, computing fn() on a miss.

    Under CUDA graphs the cache lives on the graph entry so captured buffers stay alive.
    """
    global _HITS
    if not HOIST or (isinstance(key, tuple) and len(key) > 2 and key[2] not in PARTS):
        return fn()
    e = _graph_entry()
    if e is not None:
        h = getattr(e, "hoist", None)
        if h is None:
            h = e.hoist = {}
        v = h.get(key)
        if v is None:
            with torch.autocast("cuda", enabled=torch.is_autocast_enabled("cuda"), dtype=torch.get_autocast_dtype("cuda"), cache_enabled=False):
                v = fn()
            h[key] = v
            if getattr(e, "hoist_thunks", None) is None:
                e.hoist_thunks = {}
            e.hoist_thunks[key] = fn
            return v
        _HITS += 1
        return v
    c = HOIST_CACHE
    if c is None:
        return fn()
    v = c.get(key)
    if v is None:
        v = fn()
        c[key] = v
        return v
    _HITS += 1
    return v


def describe():
    return {"RFD3_HOIST": HOIST, "parts": ",".join(sorted(PARTS)), "RFD3_COMPILE": COMPILE, "RFD3_TOKEN_SDPA": TOKEN_SDPA}


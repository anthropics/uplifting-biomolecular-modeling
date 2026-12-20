"""[rf3_cudagraph] Runtime flags for the CUDA-graph diffusion sampler and the roll-out cache.

RF3_CUDAGRAPH=0 runs the upstream sampler, "replay" uses pregenerated random numbers without graph
capture, and "1" (the default) also captures one CUDA graph per sampler call. RF3_CUDAGRAPH and
RF3_HOIST are read at import time, and set_mode() can change both later.
"""
import logging
import os

logger = logging.getLogger(__name__)


def _norm_mode(v: str) -> str:
    v = (v or "").strip().lower()
    if v in ("1", "true", "on", "graph", "cudagraph"):
        return "1"
    if v in ("replay", "eager", "predraw"):
        return "replay"
    return "0"


CUDAGRAPH_MODE = _norm_mode(os.environ.get("RF3_CUDAGRAPH", "1"))
GRAPH_SAFE_OPS = CUDAGRAPH_MODE == "1"
GRAPH_WARMUP = 3
# [rf3_cudagraph] After the first capture, GRAPH_WARM shortens warm-up to GRAPH_WARMUP_REPEAT steps.
# Keep at least one step to fill HOIST_CACHE and autotune kernels before capture.
GRAPH_WARM = False
GRAPH_WARMUP_REPEAT = 1
GRAPH_STATS = {"captures": 0, "warmup_steps": 0}
# [rf3_hoist] RF3_HOIST=1 computes step-invariant DiffusionModule tensors once per roll-out and reuses them.
HOIST = os.environ.get("RF3_HOIST", "0").strip().lower() in ("1", "true", "on")
HOIST_CACHE = None
HOIST_CALLS = None
HOIST_T = None
HOIST_STATS = {"rollouts": 0, "entries_last": 0}


def hoist_begin(n_calls=None):
    """Create an empty hoist cache for a roll-out if hoisting is enabled."""
    global HOIST_CACHE, HOIST_CALLS, HOIST_T
    HOIST_CACHE = {} if HOIST else None
    HOIST_CALLS = {} if HOIST else None
    HOIST_T = n_calls


def hoist_end():
    """Drop the hoist cache, syncing first so no running kernel reads freed memory."""
    global HOIST_CACHE, HOIST_CALLS, HOIST_T
    if HOIST_CACHE is not None:
        import torch
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        HOIST_STATS["rollouts"] += 1
        HOIST_STATS["entries_last"] = len(HOIST_CACHE)
    HOIST_CACHE = None
    HOIST_CALLS = None
    HOIST_T = None


def hoist_get(key, fn):
    """Return fn(), cached by key while a hoist cache is active."""
    c = HOIST_CACHE
    if c is None:
        return fn()
    n = HOIST_CALLS.get(key, 0) + 1
    HOIST_CALLS[key] = n
    v = c.get(key)
    if v is None:
        v = fn()
        c[key] = v
    return v

def warmup_steps() -> int:
    """[rf3_cudagraph] Return the number of eager warm-up steps before the next capture."""
    if GRAPH_WARM and GRAPH_STATS["captures"] > 0:
        return int(GRAPH_WARMUP_REPEAT)
    return int(GRAPH_WARMUP)


def note_capture(n_warmup: int) -> None:
    """[rf3_cudagraph] Record a capture and its warm-up step count."""
    GRAPH_STATS["captures"] += 1
    GRAPH_STATS["warmup_steps"] += int(n_warmup)


def set_levers(warm=None) -> None:
    """[rf3_cudagraph] Set runtime sampler options. None leaves an option unchanged."""
    global GRAPH_WARM
    if warm is not None:
        GRAPH_WARM = bool(warm)


LAST_CAPTURE: dict = {}
STEP_CALLBACK = None


def set_mode(mode: str, safe_ops=None, warmup=None, hoist=None) -> None:
    """Switch the sampler mode at runtime."""
    global CUDAGRAPH_MODE, GRAPH_SAFE_OPS, GRAPH_WARMUP, HOIST
    if hoist is not None:
        HOIST = bool(hoist)
    CUDAGRAPH_MODE = _norm_mode(mode)
    GRAPH_SAFE_OPS = (CUDAGRAPH_MODE == "1") if safe_ops is None else bool(safe_ops)
    if warmup is not None:
        GRAPH_WARMUP = int(warmup)


def describe() -> dict:
    return dict(
        RF3_CUDAGRAPH=CUDAGRAPH_MODE,
        RF3_GRAPH_SAFE_OPS=GRAPH_SAFE_OPS,
        RF3_CUDAGRAPH_WARMUP=GRAPH_WARMUP,
        RF3_HOIST=HOIST,
    )


def levers_state() -> dict:
    """[rf3_cudagraph] Return the runtime warm-up settings and capture counters."""
    return dict(warm=GRAPH_WARM, warmup_repeat=int(GRAPH_WARMUP_REPEAT), **GRAPH_STATS)

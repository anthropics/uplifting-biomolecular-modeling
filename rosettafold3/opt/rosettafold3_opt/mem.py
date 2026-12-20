"""Memory policy: allocator settings and GPU cache release around diffusion sampling.

Freeing cached blocks keeps reserved memory from growing.
"""

import functools
import os
import sys
from typing import Dict, Optional

from . import _core
from .swaps import Swaps, hidden, replaced

_alloc = _core.load("mem.torch_alloc")
_mem = _core.load("mem")

POLICY = "capped"
EXPORTS = ("PYTORCH_CUDA_ALLOC_CONF", "FPF_RF3_TG_MAX")
GC_THRESHOLD = 0.5
TG_BUDGET = "1"  # Cache only one trunk CUDA graph, since each holds its own memory pool.
ENV_TG_MAX = "FPF_RF3_TG_MAX"
ALLOC_CONF = _alloc.conf_for(POLICY, GC_THRESHOLD)
TRIGGER = "rf3.graph_flags"
SEAMS = ("hoist_begin", "hoist_end")
STATE: Dict[str, object] = {
    "policy": None,
    "installed": False,
    "wrapped": False,
    "releases": 0,
    "freed_gb": 0.0,
    "max_reserved_gb": 0.0,
    "max_allocated_gb": 0.0,
    "reserved_at_begin_gb": [],
    "reserved_at_end_gb": [],
}


class MemPolicyError(RuntimeError):
    """Raised when the memory policy cannot be applied in this process."""


def line(policy: str = POLICY, fpf_tg_max: str = None) -> str:
    seams = f"seams={','.join(TRIGGER + '.' + s for s in SEAMS)}"
    return f"[rosettafold3-opt] MEM policy={policy} {seams} alloc_conf={STATE.get('callers_conf') or ALLOC_CONF}" + (
        f" fpf_tg_max={fpf_tg_max}" if fpf_tg_max else ""
    )


def _release(where: str) -> None:
    from . import scripts as _scripts

    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return
    # A custom allocator has no memory statistics. With optimizations on one GPU, let the calls below raise,
    # as CUDA graphs are unsafe with it.
    if _scripts.STATE["as_stock"] and _alloc.custom_allocator():
        return
    before = torch.cuda.memory_reserved()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    after = torch.cuda.memory_reserved()
    STATE["releases"] += 1
    STATE["freed_gb"] = round(STATE["freed_gb"] + max(0, before - after) / 1e9, 3)
    STATE["max_reserved_gb"] = round(max(STATE["max_reserved_gb"], torch.cuda.max_memory_reserved() / 1e9), 3)
    STATE["max_allocated_gb"] = round(max(STATE["max_allocated_gb"], torch.cuda.max_memory_allocated() / 1e9), 3)
    STATE[f"reserved_at_{where}_gb"].append(round(before / 1e9, 2))


WARM_UP = Swaps()


@WARM_UP("rf3.diffusion_samplers.inference_sampler", "SampleDiffusion._sample_diffusion_predrawn")
def on_the_folds_stream(stock, self, **given):
    """Run graph warm-up steps on the caller's stream to reuse its cuBLAS workspace."""
    from torch import cuda

    if not given["use_graph"]:
        return stock(self, **given)
    body, stream = self._step_body, cuda.current_stream()

    def step(*args):
        with cuda.stream(None if cuda.is_current_stream_capturing() else stream):
            return body(*args)

    with hidden(self, _step_body=step):
        return stock(self, **given)


def _hoist_get(module, get, key, make):
    """When not capturing a graph, build atom-pair `prefix` features with upstream's ops to save memory."""

    def as_upstream():
        with replaced(
            module, "GRAPH_SAFE_OPS", module.GRAPH_SAFE_OPS and sys.modules["torch"].cuda.is_current_stream_capturing()
        ):
            return make()

    return get(key, as_upstream if key[-1] == "prefix" else make)


def wrap(module) -> None:
    """Release cached GPU memory around the module's `hoist_begin` and `hoist_end`."""
    missing = [s for s in SEAMS if not callable(getattr(module, s, None))]
    if missing:
        raise MemPolicyError(
            f"{module.__name__} is missing {', '.join(missing)}, so the memory policy cannot be applied"
        )
    begin, end = module.hoist_begin, module.hoist_end

    def hoist_begin(*a, **k):
        _release("begin")
        return begin(*a, **k)

    def hoist_end(*a, **k):
        r = end(*a, **k)
        _release("end")
        return r

    hoist_begin.__wrapped__, hoist_end.__wrapped__ = begin, end
    module.hoist_begin, module.hoist_end = hoist_begin, hoist_end
    if hasattr(module, "hoist_get"):
        module.hoist_get = functools.partial(_hoist_get, module, module.hoist_get)
    STATE["wrapped"] = True


def apply(rep: dict) -> dict:
    """Export allocator settings, limit cached trunk graphs if used, and record both in `rep`.

    Allocator settings are left alone if `PYTORCH_CUDA_ALLOC_CONF` is already set or CUDA has started.
    """
    torch = sys.modules.get("torch")
    inited = bool(torch is not None and getattr(getattr(torch, "cuda", None), "is_initialized", lambda: False)())
    STATE["callers_conf"], given = None, os.environ.get(name := _alloc.variable(), "").replace(" ", "")
    try:
        _alloc.export(
            POLICY,
            lever="mem",
            gc_threshold=GC_THRESHOLD,
            cuda_initialized=inited,
            graphs_on=True,
            allow_with_graphs=True,
        )
    except _mem.MemLeverRefused as e:
        if "cudaMallocAsync" in given:
            raise MemPolicyError(
                f"memory policy {POLICY}: the kit requires torch's native allocator. Remove "
                f"backend:cudaMallocAsync from {name}."
            ) from e
        STATE["callers_conf"] = given or "default"
        if "expandable_segments:True" not in given:
            print(
                f"[rosettafold3-opt] NOTE {name} was already set, or CUDA had started, so the kit did not set it. "
                f"Large inputs may run out of memory sooner. To avoid that, start with {_alloc.ENV}={ALLOC_CONF}",
                file=sys.stderr,
                flush=True,
            )
    tg = None
    f = rep.get("fpf") or {}
    comps = f.get("components") or ((f.get("arm") or "").split("@")[0].split("+") if f.get("arm") else [])
    if "tg" in comps:
        cur = os.environ.get(ENV_TG_MAX)
        if cur not in (None, ""):
            tg = cur
        else:
            os.environ[ENV_TG_MAX] = tg = TG_BUDGET
    STATE["policy"] = POLICY
    STATE["installed"] = True
    rep["mem"] = {
        "policy": POLICY,
        "trigger": TRIGGER,
        "seams": list(SEAMS),
        "applied": "deferred",
        "alloc_conf": os.environ.get(_alloc.variable()),
        "fpf_tg_max": tg,
    }
    return rep["mem"]


def report() -> Optional[dict]:
    """Return memory statistics, or None if the policy was not applied."""
    if STATE["policy"] is None:
        return None
    return dict(STATE)

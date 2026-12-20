"""Free the previous item's prediction tensors before the next item's forward pass.

Upstream keeps the previous prediction alive during the next predict call.

The previous prediction must be fully written to disk before predict is called again.
"""

from __future__ import annotations
import os
import functools
import gc
import random
import sys

TARGET, CLASS, METHOD = "runner.inference", "InferenceRunner", "predict"
TAG, MARK, ENV = "protenix-opt", "PRED_RELEASE:", "PTX_PRED_RELEASE"
_STATE = {"on": False, "patch": None, "last": None, "last_name": None, "released": [], "error": None}


def from_env(environ=None) -> bool:
    import os

    v = (environ if environ is not None else os.environ).get(ENV, "0")
    if v not in ("", "0", "1"):
        raise ValueError(f"{ENV} must be 0 or 1, got {v!r}")
    return v == "1"


def _purge(obj, depth: int = 0) -> int:
    """Replace CUDA tensors in nested dicts and lists with None and return bytes freed."""
    import torch

    if depth > 8:
        return 0
    n = 0
    items = list(obj.items()) if isinstance(obj, dict) else list(enumerate(obj)) if isinstance(obj, list) else []
    for k, v in items:
        if torch.is_tensor(v):
            if v.is_cuda:
                try:
                    n += v.untyped_storage().nbytes()
                except Exception:
                    pass
                obj[k] = None
        elif isinstance(v, (dict, list)):
            n += _purge(v, depth + 1)
    return n


def _free_sampler_graph(runner, data) -> None:
    """Free an earlier input's sampler graph if this input is too large to have one."""
    loop = getattr(getattr(runner, "model", None), "_infopt_sampler", None)
    if loop and loop.order and 0 < loop.max_tokens < len(data["input_feature_dict"]["restype"]):
        from fpf_clisampler import policy

        policy.release(loop)


def _item_name(data) -> str:
    try:
        return str(data.get("sample_name", "?")) if isinstance(data, dict) else "?"
    except Exception:
        return "?"


def _prepare_retry(data):
    """Return a function that frees earlier inputs' CUDA graphs and undoes this prediction, or None."""
    graphs = sys.modules.get("fpf_stackgraph.stackgraph")
    if graphs is None or graphs.ST.get("pool_gb", 0) < 2:  # Freeing less would rarely help.
        return None
    features = dict(data["input_feature_dict"])  # The model deletes some of these as it runs.
    if features["restype"].is_cuda:  # Keeping them would then cost GPU memory.
        return None
    import numpy
    import torch

    states = {
        random.setstate: random.getstate(),
        numpy.random.set_state: numpy.random.get_state(),
        torch.set_rng_state: torch.get_rng_state(),
        torch.cuda.set_rng_state: torch.cuda.get_rng_state(),
    }

    def undo():
        print(f"[{TAG}] WARNING: out of GPU memory. Retrying after freeing cached CUDA graphs.", file=sys.stderr)
        data["input_feature_dict"] = features
        gc.collect()
        graphs.reset_cache()
        for restore, state in states.items():
            restore(state)

    return undo


def make_wrapper(orig):
    """Wrap `predict` to free the previous result's CUDA tensors on the next call."""
    from opt_core import lost
    from opt_core.oom import is_oom

    @functools.wraps(orig)
    def predict(self, data, *a, **k):
        import torch

        _free_sampler_graph(self, data)
        last, name = _STATE["last"], _STATE["last_name"]
        _STATE["last"] = None
        if last is not None:
            nbytes = _purge(last)
            del last
            alloc = 0.0
            if torch.cuda.is_available():
                torch.cuda.empty_cache(); alloc = torch.cuda.memory_allocated() / 2**30
            _STATE["released"].append((name, nbytes))
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(
                    f"[protenix-opt] PRED-RELEASE item={name} released_gib={nbytes / 2**30:.2f} "
                    f"allocated_gib={alloc:.2f}",
                    flush=True,
                )
        undo = _prepare_retry(data)
        while True:
            try:
                out = lost.interruptible(orig)(self, data, *a, **k)
                break
            except RuntimeError as error:
                if undo is None or not is_oom(error):
                    raise
            undo()  # Do this outside the handler, since the error keeps the failed attempt's tensors alive.
            undo = None
        _STATE["last"] = out
        _STATE["last_name"] = _item_name(data)
        return out

    predict._pred_release = True
    return predict


def install() -> str:
    from opt_core.autoload import patch_attr_at_import

    _STATE["on"] = True
    _STATE["patch"] = patch_attr_at_import(TARGET, f"{CLASS}.{METHOD}", make_wrapper, tag=TAG, name="pred_release")
    return f"{MARK}{'patched' if _STATE['patch'].state == 'installed' else 'armed'}"


def state() -> dict:
    p = _STATE["patch"]
    rel = _STATE["released"]
    return {
        "on": _STATE["on"],
        "patch": (p.state if p is not None else None),
        "items_released": len(rel),
        "released_gib": round(sum(b for _, b in rel) / 2**30, 3),
        "error": _STATE["error"],
    }


def evidence() -> list:
    st = state()
    return [("patch", st["patch"]), ("items_released", st["items_released"]), ("released_gib", st["released_gib"])]

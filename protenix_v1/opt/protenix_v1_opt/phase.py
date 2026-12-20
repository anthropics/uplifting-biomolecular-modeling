"""Per-item stage timing and peak memory logging for Protenix inference.

Resets the device-0 peak memory stats at the start of each item, so they report per-item peaks.

Do not import kit modules here, because the process that runs upstream in mode `off` also loads this file.
"""

from __future__ import annotations

import functools
import os
import re
import sys
import time
from typing import Callable, Dict, Optional

RUNNER_MODULE, RUNNER_CLASS = "runner.inference", "InferenceRunner"
MODEL_MODULE, MODEL_CLASS = "protenix.model.protenix", "Protenix"
PHASES = (("trunk", "get_pairformer_output"), ("sampler", "sample_diffusion"), ("conf", "run_confidence_head"))
LM = "-"
_MISSING = object()
_STATE: Dict[str, object] = {"installed": None, "acc": {}, "notes": [], "carried": {"alloc": 0, "reserved": 0}}
GIB = float(2**30)


def _cuda():
    torch = sys.modules.get("torch")
    try:
        return torch.cuda if torch is not None and torch.cuda.is_available() else None
    except Exception:
        return None


def _peak_reset() -> None:
    cuda = _cuda()
    if cuda is None:
        return
    try:
        c = _STATE["carried"]
        c["alloc"] = max(int(c["alloc"]), int(cuda.max_memory_allocated(0)))
        c["reserved"] = max(int(c["reserved"]), int(cuda.max_memory_reserved(0)))
        cuda.reset_peak_memory_stats(0)
    except Exception:
        pass


def process_peak() -> Dict[str, int]:
    """Return the process-wide allocator peak in bytes, or {} without CUDA."""
    cuda = _cuda()
    if cuda is None:
        return {}
    try:
        c = _STATE["carried"]
        return {
            "alloc": max(int(c["alloc"]), int(cuda.max_memory_allocated(0))),
            "reserved": max(int(c["reserved"]), int(cuda.max_memory_reserved(0))),
        }
    except Exception:
        return {}


def peak_line(prefix: str, item: str) -> Optional[str]:
    cuda = _cuda()
    if cuda is None:
        return None
    try:
        return (
            f"{prefix} PEAK item={item} alloc_gib={cuda.max_memory_allocated(0) / GIB:.2f} "
            f"reserved_gib={cuda.max_memory_reserved(0) / GIB:.2f}"
        )
    except Exception:
        return None


def qualnames() -> Dict[str, str]:
    q = {k: f"{MODEL_MODULE}.{MODEL_CLASS}.{m}" for k, m in PHASES}
    q["total"] = f"{RUNNER_MODULE}.{RUNNER_CLASS}.predict"
    q["lm"] = LM
    return q


def _sync() -> bool:
    """Synchronize the device, returning False during stream capture."""
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available():
        return True
    if torch.cuda.is_current_stream_capturing():
        return False
    torch.cuda.synchronize()
    return True


def _timed(fn: Callable, key: str) -> Callable:
    @functools.wraps(fn)
    def f(*a, **kw):
        ok = _sync()
        t = time.perf_counter()
        try:
            return fn(*a, **kw)
        finally:
            ok = _sync() and ok
            if ok:
                _STATE["acc"][key] = _STATE["acc"].get(key, 0.0) + (time.perf_counter() - t)
            else:
                _STATE["notes"].append(f"PHASE-NOTE {key} not timed: called during CUDA stream capture")

    f.__phase__ = key
    return f


def _wrap_methods():
    """Wrap the model's stage methods with timers and return the list for `_unwrap`.

    The wrappers exist only during an item, so code that patches or inspects these methods outside
    items is unaffected.
    """
    mod = sys.modules.get(MODEL_MODULE)
    cls = getattr(mod, MODEL_CLASS, None) if mod is not None else None
    if cls is None:
        _STATE["notes"].append(
            f"PHASE-NOTE trunk,sampler,conf not timed: model class {MODEL_MODULE}.{MODEL_CLASS} is "
            "not loaded in this process"
        )
        return []
    restore = []
    for key, name in PHASES:
        own = vars(cls).get(name, _MISSING)
        cur = getattr(cls, name, None)
        if cur is None or getattr(cur, "__phase__", None) == key:
            continue
        w = _timed(cur, key)
        setattr(cls, name, w)
        restore.append((cls, name, own, w))
    return restore


def _unwrap(restore) -> None:
    for cls, name, own, w in reversed(restore):
        if vars(cls).get(name) is not w:  # Another patch replaced the wrapper, so leave it in place.
            continue
        if own is _MISSING:
            delattr(cls, name)
        else:
            setattr(cls, name, own)


def item_key(data) -> str:
    name = data.get("sample_name") if isinstance(data, dict) else None
    return re.sub(r"\s+", "_", str(name if name is not None else "?"))


def line(prefix: str, item: str, total_s: float, acc: Optional[Dict[str, float]] = None, lm: str = LM) -> str:
    acc = _STATE["acc"] if acc is None else acc

    def f(k):
        return f"{acc[k]:.3f}" if k in acc else "NA"

    return (
        f"{prefix} PHASE item={item} lm_s={lm} trunk_s={f('trunk')} sampler_s={f('sampler')} "
        f"conf_s={f('conf')} total_s={total_s:.3f}"
    )


def notes(prefix: str, item: str, acc: Optional[Dict[str, float]] = None) -> list:
    acc = _STATE["acc"] if acc is None else acc
    q = qualnames()
    out = [f"{prefix} {n}" for n in dict.fromkeys(_STATE["notes"])]
    out += [
        f"{prefix} PHASE-NOTE {k} not timed: {q[k]} was not called in item={item}"
        for k, _ in PHASES
        if k not in acc and not any(k in n for n in _STATE["notes"])
    ]
    return out


def _stderr(s: str) -> None:
    print(s, file=sys.stderr, flush=True)


def install(prefix: str, log: Optional[Callable[[str], object]] = None) -> Dict[str, str]:
    """Wrap `InferenceRunner.predict` to log item timings and peak memory if MODEL_OPT_VERBOSE=1."""
    if _STATE["installed"]:
        return dict(_STATE["installed"])
    import importlib

    rcls = getattr(importlib.import_module(RUNNER_MODULE), RUNNER_CLASS)
    orig = rcls.predict
    emit = log or _stderr

    @functools.wraps(orig)
    def predict(self, data, *a, **kw):
        item = item_key(data)
        _STATE["acc"] = {}
        _STATE["notes"] = []
        restore = _wrap_methods()
        _sync()
        _peak_reset()  # Reset peak memory stats for this item. `process_peak()` still reports the overall peak.
        t = time.perf_counter()
        done = False
        try:
            out = orig(self, data, *a, **kw)
            done = True
            return out
        finally:
            _sync()
            total = time.perf_counter() - t
            _unwrap(restore)
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                if done:
                    emit(line(prefix, item, total))
                    for n in notes(prefix, item):
                        emit(n)
                    pk = peak_line(prefix, item)
                    if pk:
                        emit(pk)

    predict.__phase__ = "total"
    rcls.predict = predict
    _STATE["installed"] = qualnames()
    return dict(_STATE["installed"])

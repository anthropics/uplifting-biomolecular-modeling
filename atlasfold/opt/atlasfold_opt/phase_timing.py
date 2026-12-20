"""Measure per-batch phase timings and peak GPU memory for AtlasFold.

Spans are timed with CUDA events when the model runs on a GPU, and read after one synchronize at the
end of `model_run`.

Imports only the standard library and takes torch from `sys.modules`.

Call install() after the optimizations are installed, so the timers wrap the optimized methods.
"""

import functools
import importlib
import os
import sys
import time
from typing import Optional

PREFIX = "PHASE"
ENGINE = "atlasfold"
MODEL_SITES = (("atlasfold.model.model", "AtlasFold"), ("atlasfold.model.model_multimer", "AtlasFold_Multimer"))
RUNNER_SITES = (("atlasfold.runner", "FoldingRunner"), ("atlasfold.runner_multimer", "MultimerFoldingRunner"))
CONF_SITES = (
    ("atlasfold.model.network.confidence_head", "ConfidenceHead_Monomer"),
    ("atlasfold.model.network.confidence_head", "ConfidenceHead_Multimer"),
)
SAMPLER_SITE = ("atlasfold.model.network.diffusion_head", "DiffusionHead", "sample")
PHASES = ("trunk", "sampler", "conf")
SPANS = ("lm",) + PHASES + ("fwd",)
_STATE = {
    "installed": None,
    "sites": {},
    "item": "unknown",
    "bucket": None,
    "batch": None,
    "events": {s: [] for s in SPANS},
    "host": {s: 0.0 for s in SPANS},
    "noted": set(),
    "lines": 0,
    "last": None,
}


def _torch():
    return sys.modules.get("torch")


def _cuda():
    """Return torch.cuda if the model runs on an available GPU, else None."""
    cuda = getattr(_torch(), "cuda", None)
    try:
        return cuda if cuda is not None and not _STATE.get("on_cpu") and cuda.is_available() else None
    except Exception:  # noqa: BLE001
        return None


def _note_once(key: str, text: str) -> None:
    if key not in _STATE["noted"]:
        _STATE["noted"].add(key)
        print(f"{PREFIX}-NOTE {text}", flush=True)


def _reset() -> None:
    for s in SPANS:
        _STATE["events"][s] = []
        _STATE["host"][s] = 0.0


def timed(fn, span: str):
    """Wrap `fn` to add its elapsed time to `span`."""
    if getattr(fn, "_afo_phase", None) == span:
        return fn

    @functools.wraps(fn)
    def wrapper(*a, **k):
        cuda = _cuda()
        if cuda is None:
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                _STATE["host"][span] += time.perf_counter() - t0
        ev0 = cuda.Event(enable_timing=True)
        ev1 = cuda.Event(enable_timing=True)
        ev0.record()
        try:
            return fn(*a, **k)
        finally:
            ev1.record()
            _STATE["events"][span].append((ev0, ev1))

    wrapper._afo_phase = span
    try:
        wrapper.__wrapped_stock__ = getattr(fn, "__wrapped_stock__", fn)
    except Exception:  # noqa: BLE001
        pass
    return wrapper


def _span_seconds(span: str) -> float:
    """Return the total seconds recorded for `span`.

    Call only after `cuda.synchronize()`.
    """
    s = _STATE["host"][span]
    for ev0, ev1 in _STATE["events"][span]:
        try:
            s += ev0.elapsed_time(ev1) / 1000.0
        except Exception as e:  # noqa: BLE001
            _note_once(
                "elapsed:" + span,
                f"span {span}: failed to read the CUDA event time ({type(e).__name__}: {str(e)[:80]}), counted as 0",
            )
    return s


def item_token(names) -> str:
    toks = [
        (str(n).strip().replace(" ", "_").replace("=", "_").replace("+", "_") if n is not None else "") or "unnamed"
        for n in (names or [])
    ]
    return "+".join(toks) if toks else "unknown"


def phase_line(item: str, seed, sec: dict, total: float) -> str:
    line = (
        f"{PREFIX} item={item} seed={seed} lm_s={sec['lm']:.3f} "
        + " ".join(f"{p}_s={sec[p]:.3f}" for p in PHASES)
        + f" fwd_s={sec['fwd']:.3f} total_s={total:.3f}"
    )
    s3 = sum(sec[p] for p in PHASES)
    if s3 > sec["fwd"] * 1.001 + 1e-3:
        line += (
            "\n"
            f"{PREFIX}-NOTE timing check failed for {item}: trunk_s+sampler_s+conf_s={s3:.3f} > fwd_s={sec['fwd']:.3f}"
        )
    if sec["fwd"] > total * 1.001 + 1e-3:
        line += f"\n{PREFIX}-NOTE timing check failed for {item}: fwd_s={sec['fwd']:.3f} > total_s={total:.3f}"
    if sec["lm"] > sec["trunk"] * 1.001 + 1e-3:
        line += f"\n{PREFIX}-NOTE timing check failed for {item}: lm_s={sec['lm']:.3f} > trunk_s={sec['trunk']:.3f}"
    return line


def peak_lines(item: str) -> list:
    cuda = _cuda()
    if cuda is None:
        return [f"PEAK-NOTE item={item} cuda=absent"]
    gib = float(2**30)
    return [
        (
            f"PEAK item={item} alloc_gib={cuda.max_memory_allocated() / gib:.2f} "
            f"reserved_gib={cuda.max_memory_reserved() / gib:.2f}"
        )
    ]


def timed_total(fn):
    """Wrap `model_run` to measure phase timings and peak memory for one batch."""
    if getattr(fn, "_afo_phase", None) == "total":
        return fn

    @functools.wraps(fn)
    def model_run(self, feat, *a, **k):
        seed = k.get("seed", a[0] if a else None)
        _reset()
        _STATE["on_cpu"] = str(getattr(self, "device", "")).startswith("cpu")
        cuda = _cuda()
        if cuda is not None and getattr(getattr(self, "device", None), "index", None) not in (
            None,
            cuda.current_device(),
        ):
            with cuda.device(self.device):  # Events and memory peaks are per GPU, so run on the model's device.
                return model_run(self, feat, *a, **k)
        if cuda is not None:
            try:
                cuda.reset_peak_memory_stats()
            except Exception:  # noqa: BLE001
                pass
        t0 = time.perf_counter()
        out = fn(self, feat, *a, **k)
        if cuda is not None:
            cuda.synchronize()
        total = time.perf_counter() - t0
        sec = {s: _span_seconds(s) for s in SPANS}
        item = _STATE["item"]
        B = _STATE["batch"]
        try:
            B = (
                B
                if B is not None
                else (
                    len(feat["seq_mask"])
                    if hasattr(feat.get("seq_mask", None), "__len__") and getattr(feat["seq_mask"], "ndim", 1) > 1
                    else 1
                )
            )
        except Exception:  # noqa: BLE001
            pass
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(phase_line(item, seed, sec, total), flush=True)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(
                f"{PREFIX}-NOTE item={item} seed={seed} engine={ENGINE} bucket={_STATE['bucket']} batch={B} "
                f"lm_in=trunk_s clock={'cuda_events' if cuda is not None else 'host'}",
                flush=True,
            )
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            for ln in peak_lines(item):
                print(ln, flush=True)
        _STATE["lines"] += 1
        _STATE["last"] = {"item": item, "seed": seed, "total_s": total, **{f"{s}_s": sec[s] for s in SPANS}}
        return out

    model_run._afo_phase = "total"
    return model_run


def note_batch(chunk, bucket_length) -> None:
    """Record the batch that the next `model_run` will time."""
    try:
        _STATE["item"] = item_token([getattr(c, "name", None) or "unnamed" for c in chunk])
        _STATE["bucket"] = int(bucket_length)
        _STATE["batch"] = len(chunk)
    except Exception:  # noqa: BLE001
        _STATE["item"], _STATE["bucket"], _STATE["batch"] = "unknown", None, None


def batch_recorder(fn):
    """Wrap `_iter_batch` to record each chunk before it runs."""
    if getattr(fn, "_afo_phase", None) == "batch":
        return fn

    @functools.wraps(fn)
    def _iter_batch(*a, **k):
        for bucket_length, chunk in fn(*a, **k):
            note_batch(chunk, bucket_length)
            yield bucket_length, chunk

    _iter_batch._afo_phase = "batch"
    return _iter_batch


def wrap_like(cls, attr: str, wrapper):
    """Return `wrapper` as the same descriptor type as `cls.<attr>`.

    Upstream's monomer `_iter_batch` is a staticmethod.
    """
    for klass in cls.__mro__:
        if attr in vars(klass):
            raw = vars(klass)[attr]
            if isinstance(raw, staticmethod):
                return staticmethod(wrapper)
            if isinstance(raw, classmethod):
                return classmethod(wrapper)
            break
    return wrapper


def install() -> dict:
    """Wrap AtlasFold methods with phase timers and report any failure."""
    sites = {}
    try:
        for mod, cls_name in MODEL_SITES:
            cls = getattr(importlib.import_module(mod), cls_name)
            for span, attr in (("fwd", "inference"), ("trunk", "run_trunk"), ("lm", "run_lm_embedder")):
                setattr(cls, attr, timed(getattr(cls, attr), span))
                sites.setdefault(span, []).append(f"{mod}.{cls_name}.{attr}")
        mod, cls_name, attr = SAMPLER_SITE
        cls = getattr(importlib.import_module(mod), cls_name)
        setattr(cls, attr, timed(getattr(cls, attr), "sampler"))
        sites.setdefault("sampler", []).append(f"{mod}.{cls_name}.{attr}")
        for mod, cls_name in CONF_SITES:
            cls = getattr(importlib.import_module(mod), cls_name)
            setattr(cls, "forward", timed(getattr(cls, "forward"), "conf"))
            sites.setdefault("conf", []).append(f"{mod}.{cls_name}.forward")
        for mod, cls_name in RUNNER_SITES:
            cls = getattr(importlib.import_module(mod), cls_name)
            setattr(cls, "model_run", timed_total(getattr(cls, "model_run")))
            sites.setdefault("total", []).append(f"{mod}.{cls_name}.model_run")
            setattr(cls, "_iter_batch", wrap_like(cls, "_iter_batch", batch_recorder(getattr(cls, "_iter_batch"))))
            sites.setdefault("item", []).append(f"{mod}.{cls_name}._iter_batch")
    except Exception as e:  # noqa: BLE001
        _STATE["installed"] = False
        _note_once("install", f"timing disabled, failed to install timers: {type(e).__name__}: {e}")
        return {"installed": False, "sites": sites, "reason": f"{type(e).__name__}: {e}"}
    _STATE["installed"] = True
    _STATE["sites"] = sites
    return {"installed": True, "sites": sites, "reason": None}


def lines_printed() -> int:
    return int(_STATE["lines"])


def last() -> Optional[dict]:
    return dict(_STATE["last"]) if _STATE["last"] else None

"""Print per-item PHASE timing and PEAK memory lines for Protenix inference.

Timed methods are wrapped in place, with a CUDA synchronize before and after each call.
"""

from __future__ import annotations

import os
import functools
import importlib
import sys
import time
from typing import Optional

PREFIX = "PHASE"
MODEL_MODULE, MODEL_CLASS = "protenix.model.protenix", "Protenix"
RUNNER_MODULE, RUNNER_CLASS = "runner.inference", "InferenceRunner"
SITES = {"trunk": "get_pairformer_output", "sampler": "sample_diffusion", "conf": "run_confidence_head"}
FWD_SITE = "forward"
FWD = "fwd"
TOTAL_SITE = "predict"
SEED_SITE = "seed_everything"
PHASES = tuple(SITES)
ACCUMULATORS = PHASES + (FWD,)
_STATE = {
    "installed": None,
    "seed": None,
    "acc": {p: 0.0 for p in ACCUMULATORS},
    "calls": {p: 0 for p in ACCUMULATORS},
    "noted": set(),
    "lines": 0,
}


def _sync() -> None:
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_initialized", None)) and cuda.is_initialized():
        cuda.synchronize()


def _note_once(key: str, text: str) -> None:
    if key not in _STATE["noted"]:
        _STATE["noted"].add(key)
        print(f"PHASE-NOTE {text}", flush=True)


def timed(fn, phase: str):
    """Wrap `fn` so its synchronized wall time adds to the `phase` accumulator."""
    if getattr(fn, "_phase_timed", None) == phase:
        return fn

    @functools.wraps(fn)
    def wrapper(*a, **k):
        _sync()
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            _sync()
            _STATE["acc"][phase] += time.perf_counter() - t0
            _STATE["calls"][phase] += 1

    wrapper._phase_timed = phase
    return wrapper


def item_name(data) -> str:
    return data.get("sample_name", "unknown") if isinstance(data, dict) else "unknown"


def item_seed(seed=None):
    return _STATE["seed"] if seed is None else seed


def lm_field(runner) -> str:
    """Return the language model timing field: `NA` if ESM is enabled, else `-`."""
    emb = getattr(getattr(runner, "model", None), "input_embedder", None)
    if emb is not None and (getattr(emb, "esm_configs", None) or {}).get("enable"):
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            _note_once(
                "lm",
                "lm_s not measured: with esm.enable, the ESM embedding is computed by the dataloader (ESMFeaturizer) "
                "before InferenceRunner.predict and is not included in total_s",
            )
        return "NA"
    return "-"


def phase_line(item: str, seed, lm: str, acc: dict, total: float) -> str:
    fwd = acc.get(FWD, 0.0)
    line = (
        f"{PREFIX} item={item} seed={seed} lm_s={lm} "
        + " ".join(f"{p}_s={acc[p]:.3f}" for p in PHASES)
        + f" {FWD}_s={fwd:.3f} total_s={total:.3f}"
    )
    s = sum(acc[p] for p in PHASES)
    if s > fwd * 1.001 + 1e-3:
        line += f"\nPHASE-NOTE inconsistent timings for {item}: trunk_s+sampler_s+conf_s={s:.3f} > fwd_s={fwd:.3f}"
    if fwd > total * 1.001 + 1e-3:
        line += f"\nPHASE-NOTE inconsistent timings for {item}: fwd_s={fwd:.3f} > total_s={total:.3f}"
    return line


def _cuda():
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    return cuda if cuda is not None and cuda.is_available() else None


def peak_reset() -> None:
    cuda = _cuda()
    if cuda is not None:
        cuda.reset_peak_memory_stats()


def peak_lines(item: str, seed) -> list:
    s = "-" if seed is None else seed
    cuda = _cuda()
    if cuda is None:
        return [f"PEAK-NOTE item={item} seed={s} cuda=absent"]
    gib = float(2**30)
    return [
        (
            f"PEAK item={item} alloc_gib={cuda.max_memory_allocated() / gib:.2f} "
            f"reserved_gib={cuda.max_memory_reserved() / gib:.2f}"
        ),
        f"PEAK-NOTE item={item} seed={s}",
    ]


def timed_total(fn):
    """Wrap `predict` to reset counters, time it, and print PHASE and PEAK lines when verbose."""
    if getattr(fn, "_phase_timed", None) == "total":
        return fn

    @functools.wraps(fn)
    def predict(self, data, *a, **k):
        for p in ACCUMULATORS:
            _STATE["acc"][p] = 0.0
            _STATE["calls"][p] = 0
        peak_reset()
        _sync()
        t0 = time.perf_counter()
        out = fn(self, data, *a, **k)
        _sync()
        total = time.perf_counter() - t0
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print(phase_line(item_name(data), item_seed(), lm_field(self), _STATE["acc"], total), flush=True)
        for ln in peak_lines(item_name(data), item_seed()):
            if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                print(ln, flush=True)
        _STATE["lines"] += 1
        return out

    predict._phase_timed = "total"
    return predict


def seed_recorder(fn):
    if getattr(fn, "_phase_timed", None) == "seed":
        return fn

    @functools.wraps(fn)
    def seed_everything(*a, **k):
        _STATE["seed"] = k.get("seed", a[0] if a else None)
        return fn(*a, **k)

    seed_everything._phase_timed = "seed"
    return seed_everything


def install() -> dict:
    """Install the timing wrappers, printing a note instead of raising on failure."""
    try:
        model = importlib.import_module(MODEL_MODULE)
        runner = importlib.import_module(RUNNER_MODULE)
        cls, rcls = getattr(model, MODEL_CLASS), getattr(runner, RUNNER_CLASS)
        sites = {}
        for phase, attr in SITES.items():
            setattr(cls, attr, timed(getattr(cls, attr), phase))
            sites[phase] = f"{MODEL_MODULE}.{MODEL_CLASS}.{attr}"
        # Time the whole forward pass, which includes the phases above.
        setattr(cls, FWD_SITE, timed(getattr(cls, FWD_SITE), FWD))
        sites[FWD] = f"{MODEL_MODULE}.{MODEL_CLASS}.{FWD_SITE}"
        setattr(rcls, TOTAL_SITE, timed_total(getattr(rcls, TOTAL_SITE)))
        sites["total"] = f"{RUNNER_MODULE}.{RUNNER_CLASS}.{TOTAL_SITE}"
        setattr(runner, SEED_SITE, seed_recorder(getattr(runner, SEED_SITE)))
        sites["seed"] = f"{RUNNER_MODULE}.{SEED_SITE}"
    except Exception as e:  # noqa: BLE001
        _STATE["installed"] = False
        _note_once("install", f"timing not installed: {type(e).__name__}: {e}")
        return {"installed": False, "sites": {}, "reason": f"{type(e).__name__}: {e}"}
    _STATE["installed"] = True
    return {"installed": True, "sites": sites, "reason": None}


def lines_printed() -> int:
    return int(_STATE["lines"])

"""Per-phase timing of ESMFold2 folds, reported as a `PHASE` log line.

The timers wrap model methods and synchronize CUDA on entry and exit.
"""

import functools
import time
from typing import Callable, Dict, List, Optional, Tuple

PHASES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (  # Each phase and the attribute path of the model method it times.
    ("lm", ("_compute_lm_hidden_states",)),
    ("trunk", ("_run_one_loop",)),
    ("sampler", ("structure_head", "sample")),
    ("conf", ("confidence_head", "forward")),
)
FIELDS = {"lm": "lm_s", "trunk": "trunk_s", "sampler": "sampler_s", "conf": "conf_s"}
MARK = "_ef2_phase"

_STATE: Dict[str, object] = {"model": None}


def _fresh(model) -> None:
    _STATE.clear()
    _STATE.update(
        model=model,
        bound={},
        acc={p: 0.0 for p, _ in PHASES},
        calls={p: 0 for p, _ in PHASES},
        depth={p: 0 for p, _ in PHASES},
        bad={},
        notes=[],
    )


def _sync() -> bool:
    """Synchronize CUDA, returning False during a CUDA-graph capture."""
    try:
        import torch
    except ImportError:
        return True
    cuda = getattr(torch, "cuda", None)
    avail = getattr(cuda, "is_available", None)
    if cuda is None or not callable(avail) or not avail():
        return True
    capturing = getattr(cuda, "is_current_stream_capturing", None)
    if callable(capturing) and capturing():
        return False
    sync = getattr(cuda, "synchronize", None)
    if callable(sync):
        sync()
    return True


def _name(fn) -> str:
    f = getattr(fn, "__func__", fn)
    return (
        f"{getattr(f, '__module__', None) or '?'}:"
        f"{getattr(f, '__qualname__', None) or getattr(f, '__name__', None) or type(f).__name__}"
    )


def _wrap(phase: str, fn: Callable) -> Callable:
    @functools.wraps(fn)
    def timed(*a, **k):
        st = _STATE
        if st["depth"][phase] > 0:  # Time only the outermost call of a phase.
            return fn(*a, **k)
        ok0 = _sync()
        t0 = time.perf_counter()
        st["depth"][phase] += 1
        try:
            return fn(*a, **k)
        finally:
            st["depth"][phase] -= 1
            ok1 = _sync()
            st["acc"][phase] += time.perf_counter() - t0
            st["calls"][phase] += 1
            if not (ok0 and ok1):
                st["bad"][phase] = "a timing boundary fell inside a CUDA graph capture"

    setattr(timed, MARK, phase)
    return timed


def _resolve(model, path: Tuple[str, ...]):
    owner = model
    for p in path[:-1]:
        owner = getattr(owner, p, None)
        if owner is None:
            return None, None
    cur = getattr(owner, path[-1], None)
    return (owner, cur) if callable(cur) else (owner, None)


def _bind(phase: str, path: Tuple[str, ...]) -> Optional[str]:
    owner, cur = _resolve(_STATE["model"], path)
    if cur is None:
        return None
    if getattr(cur, MARK, None) == phase:
        return _STATE["bound"].get(phase) or _name(getattr(cur, "__wrapped__", cur))
    try:
        setattr(owner, path[-1], _wrap(phase, cur))
    except Exception as e:  # noqa: BLE001
        _STATE["notes"].append(
            f"PHASE-NOTE {phase} not separable: cannot rebind {'.'.join(path)} on "
            f"{type(owner).__name__} ({type(e).__name__})"
        )
        return None
    return _name(cur)


def install(model) -> Dict[str, Optional[str]]:
    """Wrap the phase callables on `model` and return their names by phase."""
    if _STATE.get("model") is not model:
        _fresh(model)
    for phase, path in PHASES:
        _STATE["bound"][phase] = _bind(phase, path)
    return dict(_STATE["bound"])


def boundary_line(bound: Dict[str, Optional[str]]) -> str:
    parts = []
    for phase, path in PHASES:
        parts.append(f"{phase}=model.{'.'.join(path)}->{bound.get(phase) or '-'}")
    return "PHASE-BOUNDARY " + " ".join(parts)


def begin() -> List[str]:
    """Reset timers for a new fold, rewrap replaced methods, and return `PHASE-NOTE` lines."""
    notes: List[str] = list(_STATE.get("notes") or [])
    if _STATE.get("model") is None:
        return notes
    for phase, path in PHASES:
        before = _STATE["bound"].get(phase)
        owner, cur = _resolve(_STATE["model"], path)
        if before is not None and cur is not None and getattr(cur, MARK, None) != phase:
            _STATE["bound"][phase] = _bind(phase, path)
            notes.append(
                f"PHASE-NOTE {phase} was replaced after the timer was installed: the timer for model.{'.'.join(path)} "
                f"now measures {_STATE['bound'][phase]}"
            )
        _STATE["acc"][phase] = 0.0
        _STATE["calls"][phase] = 0
        _STATE["depth"][phase] = 0
    _STATE["bad"] = {}
    _STATE["notes"] = []
    return notes


def line(item_id: str, seed: int, total_s: float) -> Tuple[str, List[str]]:
    """Return the fold's `PHASE` line and its `PHASE-NOTE` lines."""
    notes: List[str] = list(_STATE.get("notes") or [])
    fields = []
    summed = 0.0
    for phase, path in PHASES:
        key = FIELDS[phase]
        if _STATE.get("model") is None or _STATE["bound"].get(phase) is None:
            fields.append(f"{key}=-")
            continue
        if phase in _STATE["bad"]:
            fields.append(f"{key}=NA")
            notes.append(f"PHASE-NOTE {phase} not separable: {_STATE['bad'][phase]}")
            continue
        if _STATE["calls"][phase] == 0:
            fields.append(f"{key}=NA")
            notes.append(
                f"PHASE-NOTE {phase} not observed: model.{'.'.join(path)} was not called in this window (it was "
                "replaced after the timer was installed, or this code path skips it)"
            )
            continue
        v = float(_STATE["acc"][phase])
        summed += v
        fields.append(f"{key}={v:.3f}")
    if summed > float(total_s) + 1e-3:
        notes.append(
            f"PHASE-NOTE phases sum to {summed:.3f}s, more than the total of {float(total_s):.3f}s, because timing "
            "boundaries overlap. The per-phase times are not reliable"
        )
    return f"PHASE item={item_id} seed={'none' if seed is None else int(seed)} " + " ".join(
        fields
    ) + f" total_s={float(total_s):.3f}", notes

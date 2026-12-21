"""Per-item phase timing for OpenDDE predictions.

With MODEL_OPT_VERBOSE=1, prints one PHASE line per item:

    PHASE item=<sample_name> lm_s=- trunk_s=<f> sampler_s=<f> conf_s=<f> total_s=<f>

Methods are rewrapped at each `predict` call so that optimizations installed later are also timed.
"""

from __future__ import annotations

import contextlib
import functools
import os
import re
import sys
import time

RUNNER_MODULE = "runner.inference"
RUNNER_ATTR = ("InferenceRunner", "predict")
MODEL_MODULE = "opendde.model.opendde"
PHASES = {  # OpenDDE methods whose outermost calls are timed, by phase.
    "trunk": ("get_pairformer_output", "expand_to_structural_tokens"),
    "sampler": ("prepare_diffusion_cache_for_sampling", "sample_diffusion"),
    "conf": ("run_confidence_head",),
}
REQUIRED = {"trunk": "get_pairformer_output", "sampler": "sample_diffusion", "conf": "run_confidence_head"}
FIELDS = ("lm", "trunk", "sampler", "conf")
MARK = "_opendde_opt_phase"

CURRENT = {"item": None, "tokens": 0}  # Item that `InferenceRunner.predict` is running, or None between items.
_ACC = {k: 0.0 for k in PHASES}
_DEPTH = {k: 0 for k in PHASES}
_NA = set()  # Phases whose required method is missing from the model class.
_NOTED = set()
_STATE = {"installed": False, "predict_wrapped": False, "predicted": False}
_SUBSCRIBERS: list = []


def _sync():
    torch = sys.modules.get("torch")
    if torch is None:
        return
    cuda = torch.cuda
    if cuda.is_available() and cuda.is_initialized():
        cuda.synchronize()


def _emit(line: str):
    if os.environ.get("RANK", "0") in ("0", ""):  # Under torchrun, only rank 0 prints.
        print(line, flush=True)


PEAK_PROCESS = {"alloc_gib": 0.0, "reserved_gib": 0.0}  # Process-wide peaks, kept across the per-item resets.
PEAK_RE = re.compile(r"PEAK item=(\S+) alloc_gib=([0-9.]+) reserved_gib=([0-9.]+)$", re.M)


def _peak_start() -> bool:
    """Record the allocator peaks so far, then reset them. Return False without CUDA."""
    from opt_core.mem import allocator as _al

    c = _al.counters()
    if c.get("max_allocated_gib") is not None:
        PEAK_PROCESS["alloc_gib"] = max(PEAK_PROCESS["alloc_gib"], c["max_allocated_gib"])
        PEAK_PROCESS["reserved_gib"] = max(PEAK_PROCESS["reserved_gib"], c["max_reserved_gib"])
    return _al.reset_peak()


def peak_line(item: str) -> str | None:
    """Return the item's PEAK line, or None without CUDA."""
    from opt_core.mem import allocator as _al
    from .report import PREFIX

    c = _al.counters()
    if c.get("max_allocated_gib") is None:
        return None
    return f"{PREFIX} PEAK item={item} alloc_gib={c['max_allocated_gib']:.2f} reserved_gib={c['max_reserved_gib']:.2f}"


def peak_summary(transcripts: dict) -> list:
    """Reduce the ranks' PEAK lines to one PEAK-RANKS line per item."""
    from .report import PREFIX

    items = {}
    for rank, text in transcripts.items():
        for m in PEAK_RE.finditer(text or ""):
            items.setdefault(m.group(1), []).append((rank, float(m.group(2)), float(m.group(3))))
    out = []
    for item, rows in items.items():
        r0 = [x for x in rows if x[0] == 0]
        out.append(
            f"{PREFIX} PEAK-RANKS item={item} lines={len(rows)} rank_max_alloc_gib={max(x[1] for x in rows):.2f} "
            f"rank_max_reserved_gib={max(x[2] for x in rows):.2f} "
            f"rank0_alloc_gib={(f'{r0[0][1]:.2f}' if r0 else '-')} "
            f"rank0_reserved_gib={(f'{r0[0][2]:.2f}' if r0 else '-')}"
        )
    return out


def _timed(fn, phase: str):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        outer = _DEPTH[phase] == 0
        if outer:
            _sync()
            t0 = time.perf_counter()
        _DEPTH[phase] += 1
        try:
            return fn(*args, **kwargs)
        finally:
            _DEPTH[phase] -= 1
            if outer:
                _sync()
                _ACC[phase] += time.perf_counter() - t0

    setattr(wrapper, MARK, phase)
    return wrapper


def wrap_model_class(cls) -> dict:
    """Wrap the phase methods on `cls` that are not wrapped yet."""
    out = {}
    for phase, names in PHASES.items():
        for name in names:
            cur = cls.__dict__.get(name) if name in cls.__dict__ else getattr(cls, name, None)
            # A plain-function wrapper would change how static and class methods bind, so treat them as absent.
            if isinstance(cur, (staticmethod, classmethod)):
                cur = None
            if cur is None:
                out[name] = "absent"
                if REQUIRED.get(phase) == name:
                    _NA.add(phase)
                    if phase not in _NOTED:
                        _NOTED.add(phase)
                        _emit(
                            f"PHASE-NOTE {phase} cannot be timed separately: "
                            f"{cls.__module__}.{cls.__qualname__}.{name} not found in the installed OpenDDE"
                        )
                continue
            if getattr(cur, MARK, None) == phase:
                out[name] = "kept"
                continue
            setattr(cls, name, _timed(cur, phase))
            out[name] = "wrapped"
    return out


def _fmt(v) -> str:
    return v if isinstance(v, str) else f"{v:.3f}"


def phase_line(item: str, total_s: float, acc: dict | None = None) -> str:
    acc = _ACC if acc is None else acc
    vals = {"lm": "-"}
    for k in PHASES:
        vals[k] = "NA" if k in _NA else acc[k]
    return "PHASE item={} {} total_s={}".format(item, " ".join(f"{k}_s={_fmt(vals[k])}" for k in FIELDS), _fmt(total_s))


def attempts(runner, data):
    """Return a context for each attempt at a prediction. `retry` replaces this function."""
    return [contextlib.nullcontext()]


def _wrap_predict(predict):
    from opt_core import lost  # Import late, since mode `off` first checks that this isn't loaded.

    @functools.wraps(predict)
    def wrapper(self, data, *args, **kwargs):
        model = getattr(self, "model", None)
        if model is not None:
            wrap_model_class(type(model))
        for k in _ACC:
            _ACC[k] = 0.0
            _DEPTH[k] = 0
        item = "unknown"
        try:
            item = str(data.get("sample_name", "unknown"))
            CURRENT["tokens"] = int(data.get("N_token", 0))
        except Exception:  # noqa: BLE001
            pass
        CURRENT["item"] = item
        _sync()
        have_peak = _peak_start()
        t0 = time.perf_counter()
        ok = False
        try:
            for attempt in attempts(self, data):
                with attempt:
                    out = lost.interruptible(predict)(self, data, *args, **kwargs)
            ok = True
            return out
        finally:
            CURRENT["item"] = None
            _sync()
            total = time.perf_counter() - t0
            if ok:
                _STATE["predicted"] = True
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    _emit(phase_line(item, total))
                pk = peak_line(item) if have_peak else None
                if os.environ.get("MODEL_OPT_VERBOSE") == "1":
                    if pk:
                        print(pk, flush=True)  # Every rank prints its own PEAK line.

    setattr(wrapper, MARK, "total")
    return wrapper


def _serve_subscribers(module) -> None:
    for cb in list(_SUBSCRIBERS):
        try:
            cb(module)
        except Exception as e:  # noqa: BLE001
            _emit(
                f"PHASE-NOTE runner.inference hook {getattr(cb, '__module__', '?')}.{getattr(cb, '__name__', '?')} "
                f"failed: {type(e).__name__}: {e}"
            )


def on_runner_module(callback) -> str:
    """Call `callback` with `runner.inference`, now or when it is imported."""
    if callback not in _SUBSCRIBERS:
        _SUBSCRIBERS.append(callback)
    m = sys.modules.get(RUNNER_MODULE)
    if m is not None:
        callback(m)
        return "called"
    install()
    return "armed"


def wrap_runner_module(module) -> bool:
    _serve_subscribers(module)
    cls = getattr(module, RUNNER_ATTR[0], None)
    fn = getattr(cls, RUNNER_ATTR[1], None) if cls is not None else None
    if fn is None:
        _emit(
            f"PHASE-NOTE total cannot be timed: {RUNNER_MODULE}.{'.'.join(RUNNER_ATTR)} not found in the installed "
            "OpenDDE, so no PHASE lines will be printed"
        )
        return False
    if getattr(fn, MARK, None) != "total":
        setattr(cls, RUNNER_ATTR[1], _wrap_predict(fn))
    _STATE["predict_wrapped"] = True
    return True


class _Loader:
    def __init__(self, loader, hook):
        self._loader, self._hook = loader, hook

    def __getattr__(self, name):
        return getattr(self._loader, name)

    def create_module(self, spec):
        create = getattr(self._loader, "create_module", None)
        return create(spec) if create else None

    def exec_module(self, module):
        self._loader.exec_module(module)
        self._hook.remove()
        wrap_runner_module(sys.modules.get(module.__name__, module))


class _Hook:
    """Meta-path finder that wraps the loader for `runner.inference`.

    Returns None for re-entrant lookups to prevent recursion between finders.
    """

    armed = True

    def __init__(self):
        self._resolving = False

    def find_spec(self, fullname, path=None, target=None):
        if fullname != RUNNER_MODULE or self._resolving:
            return None
        self._resolving = True
        try:
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find = getattr(finder, "find_spec", None)
                if find is None:
                    continue
                try:
                    spec = find(fullname, path, target)
                except Exception:  # noqa: BLE001
                    spec = None
                if spec is not None and spec.loader is not None:
                    spec.loader = _Loader(spec.loader, self)
                    return spec
            return None
        finally:
            self._resolving = False

    def remove(self):
        self.armed = False
        try:
            sys.meta_path.remove(self)
        except ValueError:
            pass


def install() -> str:
    """Wrap `InferenceRunner.predict` now, or install an import hook to wrap it later."""
    if _STATE["installed"]:
        return "wrapped" if _STATE["predict_wrapped"] else "armed"
    _STATE["installed"] = True
    m = sys.modules.get(RUNNER_MODULE)
    if m is not None:
        wrap_runner_module(m)
        return "wrapped"
    sys.meta_path.insert(0, _Hook())
    return "armed"

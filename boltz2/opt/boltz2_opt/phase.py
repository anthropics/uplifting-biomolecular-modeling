"""Per-phase timing of `Boltz2.predict_step`, printed when `MODEL_OPT_VERBOSE=1`.

Timing synchronizes the GPU at each phase boundary and does not change model outputs. Peak GPU
memory for each item is printed after its timing line.
"""

from __future__ import annotations

import functools
import os
import sys
import time

MODEL_MODULE = "boltz.model.models.boltz2"
BOUNDARIES = {  # Upstream code locations of each timed phase, printed by `install`.
    "total": "boltz.model.models.boltz2.Boltz2.predict_step (boltz2.py:1057)",
    "fwd": "boltz.model.models.boltz2.Boltz2.forward (boltz2.py:401)",
    "trunk": "Boltz2.forward entry to DiffusionConditioning.forward entry (input_embedder, recycling loop, distogram)",
    "cond": "boltz.model.modules.diffusion_conditioning.DiffusionConditioning.forward",
    "sampler": "boltz.model.modules.diffusionv2.AtomDiffusion.sample",
    "conf": "boltz.model.modules.confidencev2.ConfidenceModule.forward",
    "lm": "- (Boltz-2 has no protein language model)",
}
_STATE = {"installed_on": None, "orig": None, "n_lines": 0}


def _say(msg: str) -> None:
    if os.environ.get("MODEL_OPT_VERBOSE") == "1":
        print(msg, flush=True)


PEAK_PREFIX = "[boltz2-opt] PEAK"


def _alloc():
    from opt_core.mem import allocator

    return allocator


def _peak_reset() -> None:
    try:
        _alloc().reset_peak()
    except Exception:  # noqa: BLE001
        pass


def _peak_line(item: str) -> None:
    """Print peak GPU memory usage since `_peak_reset`."""
    import os

    rk = os.environ.get("ROWPAIR_RANK", "").strip()
    try:
        c = _alloc().counters()
    except Exception as e:  # noqa: BLE001
        c = {"max_allocated_gib": None, "error": f"{type(e).__name__}: {e}"[:120]}
    if c.get("max_allocated_gib") is None:
        _say(
            f"{PEAK_PREFIX}-NOTE item={item} cuda=absent"
            + (f" error={c['error']}" if c.get("error") else "")
            + (f" rank={rk}" if rk else "")
        )
        return
    _say(f"{PEAK_PREFIX} item={item} alloc_gib={c['max_allocated_gib']:.2f} reserved_gib={c['max_reserved_gib']:.2f}")
    if rk:
        _say(f"{PEAK_PREFIX}-NOTE item={item} rank={rk}")


def _clock():
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.is_initialized() and not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001  # A timing failure must not stop the prediction.
        pass
    return time.perf_counter()


def _item_id(batch) -> str:
    try:
        recs = batch["record"]
        return "+".join(str(getattr(r, "id", r)) for r in recs) or "?"
    except Exception:  # noqa: BLE001
        return "?"


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.3f}"


class _Marks:
    """Track each phase's first start time and total duration."""

    def __init__(self):
        self.first = {}
        self.open = {}
        self.dur = {}

    def start(self, name, *_a, **_k):
        t = _clock()
        self.first.setdefault(name, t)
        self.open[name] = t

    def end(self, name, *_a, **_k):
        t = _clock()
        t0 = self.open.pop(name, None)
        if t0 is not None:
            self.dur[name] = self.dur.get(name, 0.0) + (t - t0)
        self.first.setdefault(name + ":end", t)

    def get(self, name):
        return self.dur.get(name)


def _instrument(model, marks):
    """Attach timing hooks to `model` and return functions that undo them."""
    undo = []
    undo.append(model.register_forward_pre_hook(lambda m, a: marks.start("fwd")).remove)
    undo.append(model.register_forward_hook(lambda m, a, o: marks.end("fwd")).remove)
    dc = getattr(model, "diffusion_conditioning", None)
    if dc is not None and hasattr(dc, "register_forward_pre_hook"):
        undo.append(dc.register_forward_pre_hook(lambda m, a: marks.start("cond")).remove)
        undo.append(dc.register_forward_hook(lambda m, a, o: marks.end("cond")).remove)
    cm = getattr(model, "confidence_module", None)
    if cm is not None and hasattr(cm, "register_forward_pre_hook"):
        undo.append(cm.register_forward_pre_hook(lambda m, a: marks.start("conf")).remove)
        undo.append(cm.register_forward_hook(lambda m, a, o: marks.end("conf")).remove)
    sm = getattr(model, "structure_module", None)
    if sm is not None and callable(getattr(type(sm), "sample", None)):
        inner = sm.__dict__.get("sample")

        def timed_sample(*a, **k):  # Look up `type(sm).sample` at call time so patched samplers are timed.
            marks.start("sampler")
            try:
                return inner(*a, **k) if inner is not None else type(sm).sample(sm, *a, **k)
            finally:
                marks.end("sampler")

        sm.__dict__["sample"] = timed_sample

        def restore():
            if inner is not None:
                sm.__dict__["sample"] = inner
            else:
                sm.__dict__.pop("sample", None)

        undo.append(restore)
    return undo


def _line(item, marks, total):
    fwd = marks.get("fwd")
    cond = marks.get("cond")
    samp = marks.get("sampler")
    conf = marks.get("conf")
    t_fwd0 = marks.first.get("fwd")
    t_edge = marks.first.get("cond", marks.first.get("sampler"))
    if t_fwd0 is not None and t_edge is not None:
        trunk = t_edge - t_fwd0
    elif fwd is not None:
        trunk = fwd
    else:
        trunk = None
    _say(
        f"PHASE item={item} lm_s=- trunk_s={_fmt(trunk)} sampler_s={_fmt(samp)} conf_s={_fmt(conf)} "
        f"total_s={_fmt(total)} cond_s={_fmt(cond)} fwd_s={_fmt(fwd)}"
    )
    _STATE["n_lines"] += 1
    parts = sum(x for x in (trunk, cond, samp, conf) if x is not None)
    if fwd is not None and parts > fwd * 1.001 + 1e-3:
        _say(f"PHASE-WARN item={item} phases sum {parts:.3f}s > fwd_s {fwd:.3f}s")
    if fwd is not None and total is not None and fwd > total * 1.001 + 1e-3:
        _say(f"PHASE-WARN item={item} fwd_s {fwd:.3f}s > total_s {total:.3f}s")


def _wrap_predict_step(orig):
    @functools.wraps(orig)
    def predict_step(self, batch, batch_idx, dataloader_idx: int = 0):
        marks = _Marks()
        item = _item_id(batch)
        _peak_reset()
        try:
            undo = _instrument(self, marks)
        except Exception as e:  # noqa: BLE001  # If hooks can't be placed, run the step untimed.
            _say(f"PHASE-NOTE item={item} timing hooks not installed, running untimed: {type(e).__name__}: {e}")
            try:
                return orig(self, batch, batch_idx, dataloader_idx)
            finally:
                _peak_line(item)
        t0 = _clock()
        try:
            return orig(self, batch, batch_idx, dataloader_idx)
        finally:
            total = _clock() - t0
            for u in reversed(undo):
                try:
                    u()
                except Exception:  # noqa: BLE001
                    pass
            _line(item, marks, total)
            _peak_line(item)

    predict_step._phase_timing = True
    return predict_step


def install(model_cls=None):
    """Wrap `Boltz2.predict_step` with phase timing. Idempotent."""
    if model_cls is None:
        import importlib

        model_cls = importlib.import_module(MODEL_MODULE).Boltz2
    cur = model_cls.predict_step
    if getattr(cur, "_phase_timing", False):
        return False
    _STATE["orig"] = cur
    _STATE["installed_on"] = f"{model_cls.__module__}.{model_cls.__qualname__}"
    model_cls.predict_step = _wrap_predict_step(cur)
    _say(
        "PHASE-NOTE boundaries "
        + "; ".join(f"{k}={v}" for k, v in BOUNDARIES.items())
        + " separable=yes (each phase is a separate Python call, timed with a device sync at each boundary)"
    )
    return True


def install_after(module) -> None:
    try:
        install(getattr(module, "Boltz2"))
    except Exception as e:  # noqa: BLE001
        sys.stderr.write(f"PHASE-NOTE timing instrument not installed: {type(e).__name__}: {e}\n")


def uninstall(model_cls=None) -> bool:
    if _STATE["orig"] is None:
        return False
    if model_cls is None:
        import importlib

        model_cls = importlib.import_module(MODEL_MODULE).Boltz2
    model_cls.predict_step = _STATE["orig"]
    _STATE["orig"] = None
    return True

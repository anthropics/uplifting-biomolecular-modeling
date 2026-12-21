"""Optimizations for Evo 2, installed on a model by `apply(evo2_model)`."""

from __future__ import annotations

import atexit
import gc
import sys
import time
import weakref

from evo2_opt import is_verbose, stock_faults
from evo2_opt.kit.errors import KitRefused  # noqa: F401 — re-exported

PREFIX = "[evo2-kit]"
_state = {"applied": False, "record": None, "forwards": {"scoring": 0, "generation": 0}, "exit_registered": False}


def _te_importable() -> bool:
    import importlib.util

    return importlib.util.find_spec("transformer_engine") is not None


def _count_forwards(model) -> None:
    """Count scoring and generation calls by wrapping StripedHyena.forward.

    Uses a wrapper rather than a hook, because hooked forwards can fall back to upstream code.
    """
    import functools
    import vortex.model.model as _vmm
    from evo2_opt.kit import short_prompts

    inner = _vmm.StripedHyena.forward
    if getattr(inner, "__evo2_kit_counter__", False):
        return

    @functools.wraps(inner)
    def forward(self, x, inference_params_dict=None, padding_mask=None, *args, **kwargs):
        _state["forwards"]["generation" if inference_params_dict is not None else "scoring"] += 1
        out = inner(self, x, inference_params_dict, padding_mask, *args, **kwargs)
        if self is model and inference_params_dict is not None and inference_params_dict["mha"].seqlen_offset == 0:
            if x.shape[1] < (self.config.hcs_filter_length or self.config.short_filter_length) - 1:
                short_prompts.after_prefill(self, inference_params_dict)
        return out

    forward.__evo2_kit_counter__ = True
    forward.__wrapped_stock__ = getattr(inner, "__wrapped_stock__", inner)
    _vmm.StripedHyena.forward = forward


def apply(evo2_model, *, model_name: str | None = None, log=None) -> dict:
    """Install the optimizations on `evo2_model` and return a summary record."""
    log = log or sys.stderr
    if _state["applied"]:
        raise KitRefused("the optimizations were already applied to a model in this process")
    import torch
    from evo2_opt.kit.short_prompts import say_once

    model = evo2_model.model
    dev = next(model.parameters()).device
    if dev.type != "cuda":
        raise KitRefused("the model is not on a CUDA device")
    t0 = time.perf_counter()
    _state["before"] = _upstream_namespaces()
    if hasattr(torch.cuda.CUDAGraph, "register_generator_state") and torch.__version__ < "2.12":
        # Create the RNG graph state outside inference mode so later captures can update it.
        _state["first_graph"] = torch.cuda.CUDAGraph()
        with torch.cuda.device(dev), torch.inference_mode(False):
            _state["first_graph"].register_generator_state(torch.cuda.default_generators[dev.index])
    if _te_importable():
        from evo2_opt.kit import routes as R

        info = R.apply(model)
        route, levers, na = info["route"], list(info["levers"]), dict(info.get("not_applicable") or {})
        from evo2_opt.kit import pipelined

        P = pipelined.install(evo2_model, R.ensure_shape)
        pipeline_words = pipelined.words()
        counters = R.counters
        manager = R._model_gate_parts()[1]
        drop_caches = lambda *_: (manager.release(full=True), manager.reset())[1]  # noqa: E731
    else:
        from evo2_opt.kit import base, bf16

        info = bf16.apply(evo2_model)
        route, levers, na = f"{info['route']}({info['conv_path']})", list(info["levers"]), dict(info["not_applicable"])
        P = {"ok": False, "why": "it needs FP8"}
        pipeline_words = "off(it needs FP8)"
        counters = bf16.counters
        drop_caches = lambda *_: base._filter_cache.clear()  # noqa: E731

    def after_load(*_):
        if "guard" in _state and _state["guard"].lent:
            say_once("WARNING: Your CUDA graph still uses old weights. Call the model, then record it again.")
            _state["guard"].recording = None
        else:
            drop_caches()

    for name, module in model.named_modules():  # Clear caches on weight load, as they are derived from these weights.
        if name.endswith((".filter", ".projections")):
            module.register_load_state_dict_post_hook(after_load)
    import vortex.model.model as _vmm

    interleave = _vmm.interleave  # Skip `interleave` for tensors whose channels the kit has already reordered.
    _vmm.interleave = lambda z: z if hasattr(z, "_evo2_kit_interleaved") else interleave(z)
    from evo2_opt.kit import batch as _batch

    levers.append(_batch.install())  # Make `evo2.scoring.prepare_batch` use numpy arrays for token rows.
    _count_forwards(model)
    n_dev = len({str(p.device) for p in model.parameters()})
    name = (
        model_name
        or info.get("facts", {}).get("model_key")
        or f"hidden{int(model.config.hidden_size)}x{len(list(model.blocks))}blocks"
    )
    rec = {
        "applied": True,
        "model": name,
        "route": route,
        "levers": levers,
        "not_applicable": na,
        "pipeline": bool(P.get("ok")),
        "pipeline_words": pipeline_words,
        "devices": n_dev,
        "gpu": torch.cuda.get_device_name(dev),
        "apply_s": round(time.perf_counter() - t0, 3),
        "counters": counters,
    }
    _state.update(applied=True, record=rec)
    na_words = ("; not applicable: " + ", ".join(sorted(na))) if na else ""
    if is_verbose():
        print(
            f"{PREFIX} APPLIED model={name} route={route} levers={len(levers)} ({', '.join(levers)}){na_words}; "
            f"pipeline={pipeline_words}; gpu={rec['gpu']}x{n_dev}; setup took {rec['apply_s']:.2f}s",
            file=log,
            flush=True,
        )
    elif n_dev > 1 and not rec["pipeline"]:
        print(
            f"{PREFIX} WARNING: Scoring is not pipelined across the GPUs. Set MODEL_OPT_VERBOSE=1 to see why.",
            file=log,
            flush=True,
        )
    if not _state["exit_registered"]:
        atexit.register(exit_line, log)
        _state["exit_registered"] = True
    return rec


def _upstream_namespaces() -> dict:
    modules = [
        m
        for name, m in list(sys.modules.items())
        if name.startswith(("vortex.model.", "evo2.scoring", "transformer_engine.pytorch.module.linear")) and m
    ]
    classes = [
        thing
        for m in modules
        for thing in vars(m).values()
        if isinstance(thing, type) and thing.__module__ == m.__name__
    ]
    return {thing: dict(vars(thing)) for thing in modules + classes}


def _release_model() -> None:
    (guard := _state.pop("guard")).remove(_state.pop("before"))
    stock_faults.use_each_blocks_gpu(guard.evo2)


def remove() -> None:
    """Restore upstream code on the current model."""
    if "guard" not in _state:
        gc.collect()  # Free any deleted model before another is loaded.
        return
    _release_model()
    _start_afresh()
    print(
        f"{PREFIX} NOTE: Only one model is optimized at a time. Switching to the new model. The previous one "
        "will use the original code.",
        file=sys.stderr,
        flush=True,
    )


def remove_when_deleted(owner) -> None:
    """Release the model once the Evo2 object is deleted, unless the user still holds part of it."""
    current, _state["guard"].owner = weakref.ref(_state["guard"]), weakref.ref(owner)

    def holders():
        parts = [getattr(current().evo2, name, None) for name in ("model", "generate", "score_sequences")]
        return [*map(sys.getrefcount, (*parts, current().forward))]

    def release(own):
        if current() is not _state.get("guard", False) or current().lent:
            return
        if sys.modules["torch"].cuda.is_current_stream_capturing():
            return
        if holders() != own:
            gc.collect()
        if holders() == own:
            exit_line()
            _release_model()
            _start_afresh(collect=False)

    weakref.finalize(owner, release, holders()).atexit = False


def undo(evo2_model) -> None:
    """Revert any partial changes made before the kit rejected this model."""
    if "before" in _state:
        from evo2_opt.kit.guard import restore

        restore([evo2_model, *evo2_model.model.modules()], _state.pop("before"))
    _start_afresh()


def _start_afresh(collect: bool = True) -> None:
    _state.update(applied=False, record=None, forwards={"scoring": 0, "generation": 0})
    for name in list(sys.modules):  # Unload kit modules, which hold per-model state, so later imports start fresh.
        package, _, module = name.rpartition(".")
        if package.startswith(("evo2_opt.kit", "evo2_opt.gen")) and module != "errors":
            del sys.modules[name]
            getattr(sys.modules.get(package), "__dict__", {}).pop(module, None)
    if collect:
        gc.collect()
        sys.modules["torch"].cuda.empty_cache()


def record() -> dict | None:
    return _state["record"]


def tally() -> dict:
    """Return the summary that is logged at process exit."""
    rec = _state["record"]
    if rec is None:
        return {"applied": False}
    c = {k: int(v) for k, v in (rec["counters"]() or {}).items()}
    forwards = dict(_state["forwards"])
    stock_reasons = {k.split(":", 1)[1]: v for k, v in c.items() if k.startswith("passthrough:")}
    stock_path = c.get("gate_passthrough", sum(stock_reasons.values()))
    kit_path = c.get("gate_kit", 0)
    out = {
        "applied": True,
        "model": rec["model"],
        "route": rec["route"],
        "forwards": forwards,
        "kit_path": kit_path,
        "stock_path": stock_path,
        "stock_path_reasons": stock_reasons,
    }
    if rec["pipeline"]:
        from evo2_opt.kit import pipelined

        out["pipelined"] = pipelined.tally()
    return out


def exit_line(log=None) -> str:
    t = tally()
    if not t.get("applied"):
        return ""
    f = t["forwards"]
    reasons = ",".join(f"{k}:{v}" for k, v in sorted(t["stock_path_reasons"].items())) or "-"
    kit_path = t["kit_path"] if t["kit_path"] is not None else f["scoring"]
    pipe = f" pipelined_windows={t['pipelined']['pipelined_windows']}" if "pipelined" in t else ""
    line = (
        f"{PREFIX} EXIT model={t['model']} route={t['route']} forwards={f['scoring'] + f['generation']} "
        f"(scoring={f['scoring']} generation={f['generation']}) kit_path={kit_path} "
        f"stock_path={t['stock_path']} ({reasons}){pipe}"
    )
    if is_verbose():
        print(line, file=log or sys.stderr, flush=True)
    return line

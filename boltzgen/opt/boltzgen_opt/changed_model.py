# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fall back to BoltzGen's original code when the model has changes that the optimizations could bypass."""

import contextvars
import functools
import inspect
import re
import sys

from . import TAG, print_fresh, upstream_edited
from .spec_faults import _wrap

PARTS = "AtomDiffusion", "TokenDistanceModule"
METHODS = "forward", "sample", "preconditioned_network_forward"
IN_LOOP = (
    "forward", "sample", "predict_step", "load_checkpoint_weights", "load_state_dict", "configure_callbacks",
    "on_predict_batch_start", "on_predict_batch_end", "write_on_batch_end",
    "on_before_batch_transfer", "transfer_batch_to_device", "on_after_batch_transfer",
)
HELPERS = "center", "compute_random_augmentation", "weighted_rigid_align"
FUSED = "layer_norm", "linear", "scaled_dot_product_attention", "sigmoid", "silu"
KNOWN = "boltzgen_opt.", "torch.", "einops.", "pytorch_lightning.", "torchmetrics."
LEVERS = "bg_graph_patch", "bg_hook", "fl_levers", "hl_levers", "sz_levers", "xa_hoist"
SCRIPT = not next((word for word in sys.orig_argv[1:] if not re.match("-.", word)), "").endswith(
    ("/xa_run.py", "/bg_inproc.py", "/boltzgen", "boltzgen.cli.boltzgen", "/boltzgen/resources/main.py")
)
_REPLACED = {}  # Maps (class, method name) to (original, replacement). Emptied by _restore().
_CHECKED = contextvars.ContextVar("checked", default=False)
_PLAIN_LOOP = contextvars.ContextVar("plain_loop", default=None)  # Last batch's _state(), if _predict() keeps graphs.


def foreign(function) -> bool:
    modules = [str(getattr(inspect.unwrap(function), "__module__", ""))]
    while SCRIPT and hasattr(function, "__wrapped__"):
        modules.append(getattr(function, "__globals__", {}).get("__name__", ""))
        function = function.__wrapped__
    return any(
        upstream_edited(m.removeprefix("boltzgen.").replace(".", "/") + ".py")
        if m.startswith("boltzgen.")
        else not (m.startswith(KNOWN) or m in LEVERS)
        for m in modules
    )


def functions() -> dict:
    files = [
        m
        for name, m in list(sys.modules.items())
        if name.startswith(("boltzgen.model.layers.", "boltzgen.model.modules."))
    ]
    classes = {c for m in files for c in vars(m).values() if inspect.isclass(c)}
    return {(c, name): vars(c)[name] for c in classes for name in METHODS if name in vars(c)}


def _inside(part) -> list:
    """Return (name, module) pairs for the modules that the optimizations could skip."""
    modules = part.named_modules(prefix=type(part).__name__)
    return [
        (name, m)
        for name, m in modules
        if hasattr(part, "sample") or m is part or name.endswith(".token_distance_encoder")
    ]


def _layout(part) -> list:
    return [(type(m).__name__, m.extra_repr()) for _, m in _inside(part) if type(m).__name__ != "OptimizedModule"]


def _built(inner, self, *args, **kwargs):
    inner(self, *args, **kwargs)
    self._built_as = _layout(self)


def changes(part, method: str):
    """Yield reasons why this call must run the original code."""
    import torch
    from boltzgen.model.modules import diffusion, transformers

    if method == "preconditioned_network_forward":
        yield "the denoiser is called outside BoltzGen's sampler"
    if method == "sample" and (torch.is_autocast_enabled("cuda") or next(part.parameters()).is_cpu):
        yield "the sampler runs on the CPU or under autocast"
    if method == "sample":
        yield from (f"{name} was replaced" for name in HELPERS if foreign(getattr(diffusion, name)))
    if method == "sample" and "fl_levers" in sys.modules:
        for owner, name in ((owner, name) for owner in (torch, torch.nn.functional, transformers) for name in FUSED):
            if (f := vars(owner).get(name)) and (
                getattr(f, "__name__", "") != name or not inspect.isbuiltin(f) and foreign(f)
            ):
                yield f"{owner.__name__}.{name} was replaced"
    if torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
        yield "a forward hook is set on all modules"
    for name, module in _inside(part):
        if module._forward_hooks or module._forward_pre_hooks:
            yield f"{name} has a forward hook"
        # Ignore `sample`, since a wrapper of it is already running and can't be skipped.
        if foreign(type(module)) or any(
            foreign(getattr(module, f)) for f in METHODS if f != "sample" and hasattr(type(module), f)
        ):
            yield f"{name} is not from BoltzGen's original code"
    if vars(part).setdefault("_built_as", now := _layout(part)) != now:
        yield f"{type(part).__name__} was changed after it was built"


def _restore(why: str) -> None:
    print_fresh(
        f"[{TAG}] WARNING: {why}, and the optimizations could skip that change. From here on the model runs the "
        "original BoltzGen code, which may be as slow and use as much GPU memory as mode off"
    )
    while _REPLACED:
        (cls, name), (original, ours) = _REPLACED.popitem()
        if vars(cls).get(name) is ours:
            setattr(cls, name, original)


def _forget(model) -> None:
    """Drop the model's CUDA graphs and weight copies.

    The user's code may change, move or copy the model before its next call, leaving them stale.
    """
    for module in model.modules():
        sys.modules["bg_graph_patch"].forget(module)
        vars(module).pop("_fl_wcat", None)


def _state(sampler) -> list:
    """Return a snapshot of the sampler's settings, functions and tensors. If it changes, CUDA graphs are stale."""
    import torch

    modules = list(sampler.modules())
    kinds = dict.fromkeys(map(type, modules))
    owners = torch, torch.nn.functional, *modules, *kinds, *dict.fromkeys(sys.modules[k.__module__] for k in kinds)
    return [
        *(v for o in owners for v in tuple(vars(o).values()) if callable(v) or isinstance(v, (int, float, str))),
        *(id(tensor) for m in modules for tensor in (*m._parameters.values(), *m._buffers.values())),
    ]


def _predict(inner, trainer, model=None, *args, **kwargs):
    """Keep the CUDA graphs to the end of a predict loop that runs none of the user's own code."""
    data = [given for given in (*args, *kwargs.values()) if hasattr(given, "predict_dataloader")]
    if not hasattr(model, "structure_module") or any(
        foreign(type(part))
        or vars(part).get("_forward_hooks")
        or vars(part).get("_forward_pre_hooks")
        or any(foreign(getattr(part, name)) for name in IN_LOOP if hasattr(type(part), name))
        for part in (*data, *trainer.callbacks, *model.modules())
    ):
        return inner(trainer, model, *args, **kwargs)
    before = _PLAIN_LOOP.set([None])
    try:
        return inner(trainer, model, *args, **kwargs)
    finally:
        _PLAIN_LOOP.reset(before)
        _forget(model)
        # Lightning empties the cache before the graphs are dropped, so empty it again.
        sys.modules["torch"].cuda.empty_cache()


def _guarded(method: str, original, inner, self, *args, **kwargs):
    if _REPLACED and not _CHECKED.get() and (why := next(changes(self, method), None)):
        _restore(why)
    if not _REPLACED:
        return original(self, *args, **kwargs)
    if method == "sample" and (last := _PLAIN_LOOP.get()):  # Another thread may have changed the sampler.
        if last != (now := _state(self)):
            last[:] = now
            _forget(self)
        elif "fl_levers" in sys.modules:
            sys.modules["fl_levers"].rewrite_wcat(self)
    before = _CHECKED.set(True)
    try:
        if method == "sample" and "xa_hoist" in sys.modules:
            sys.modules["xa_hoist"].look_for_compiled(self)
        return inner(self, *args, **kwargs)
    finally:
        _CHECKED.reset(before)
        if SCRIPT and method == "sample" and not _PLAIN_LOOP.get():
            _forget(self)


def install(before: dict) -> None:
    """Make the optimized methods fall back if the model changes.

    `before` is the result of calling `functions()` right after importing `bg_hook`.
    """
    from boltzgen.model.models.boltz import Boltz

    if not hasattr(Boltz, "hparams"):
        return
    before |= {(cls, "sample"): cls._bg_stock_sample for cls, _ in before if "_bg_stock_sample" in vars(cls)}
    for (cls, name), original in before.items():
        if vars(cls)[name] is not original:
            if cls.__name__ in PARTS:
                _wrap(cls, name, functools.partial(_guarded, name, original))
            _REPLACED[cls, name] = original, vars(cls)[name]
    for cls in {cls for cls, _ in _REPLACED if cls.__name__ in PARTS}:
        _wrap(cls, "__init__", _built)
    if SCRIPT and "bg_graph_patch" in sys.modules:
        _wrap(sys.modules["pytorch_lightning"].Trainer, "predict", _predict)
    if edited := sorted(f"{cls.__name__}.{name}" for cls, name in _REPLACED if foreign(before[cls, name])):
        _restore(f"{edited[0]} or its file was changed")

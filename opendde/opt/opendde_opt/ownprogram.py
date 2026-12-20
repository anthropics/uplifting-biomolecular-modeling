# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run upstream OpenDDE code when a script has changed the model in ways the kit could miss.

That isn't possible if the script also replaced an OpenDDE function, since the replacement may call
the kit's code or be wrapped by it. Changed weights or layers then raise an error, and other changes
print a warning.
"""

import contextlib
import functools
import gc
import inspect
import os
import re
import sys
import types
import weakref

from opt_core import autoload, changes
from opt_core.oom import is_oom

TAG = "opendde-opt"
# Not restored to upstream's version, which would compile the same kernel again.
LEFT_IN = ("_load_fast_layer_norm_cuda_v2",)
# Attributes where optimizations cache copies of a layer's weights.
COPIES = ("_opt_core_trimul", "_odde_transition_W", "_fpf_odde_w16", "_opendde_fpf_ditfast")
# Packages whose changes to PyTorch are expected.
PACKAGES = ("opendde", "opendde_opt", "odde_offload", "odde_xl")
# Prefixes of layer settings that are private or safe for a script to change.
UNWATCHED = ("_", "training", "blocks_per_ckpt", "msa_chunk_size")
_SEEN = weakref.WeakSet()
_HIDDEN = set()  # OpenDDE functions the user's script replaced before the model finished loading.


@functools.cache
def _is_in_kit(file: str) -> bool:
    from .stack import tree_root

    folders = (
        os.path.dirname(os.path.dirname(__file__)),
        os.path.join(tree_root(), "opt"),
        os.path.dirname(changes.__file__),
    )
    return bool(file) and os.path.realpath(file).startswith(
        tuple(os.path.realpath(folder) + os.sep for folder in folders)
    )


def _authors(f) -> set:
    """Return who wrote a callable or anything it wraps."""
    found, authors = [f], set()
    for f in found:
        f = getattr(f := getattr(f, "func", f), "__func__", f)
        home = getattr(f, "__globals__", None) or getattr(sys.modules.get(type(f).__module__), "__dict__", {})
        if str(home.get("__name__")).partition(".")[0] in ("opendde", "torch", "contextlib", "functools"):
            authors.add("original")
        else:
            authors.add("kit" if _is_in_kit(home.get("__file__") or "") else "user")
        for beneath in map(getattr(f, "__dict__", {}).get, ("__wrapped__", "_orig", "_opt_core_original")):
            if callable(beneath) and beneath not in found:
                found.append(beneath)
    return authors


def _functions():
    for module in [m for name, m in list(sys.modules.items()) if name.startswith("opendde.model.")]:
        for owner in (
            module,
            *(x for x in vars(module).values() if isinstance(x, type) and x.__module__ == module.__name__),
        ):
            yield from [
                (module, owner, name, f) for name, f in vars(owner).items() if callable(f) and not isinstance(f, type)
            ]


def _own_methods(layer) -> dict:
    return {name: f for name, f in vars(layer).items() if callable(f) and hasattr(type(layer), name)}


@functools.cache
def _defined() -> set:
    return {
        name
        for module in {module for module, *_ in _functions()}
        for name in re.findall(r"def (\w+)\(", inspect.getsource(module))
    }


def _replaced(model, layers) -> set:
    """Return names of OpenDDE functions the script replaced, except the model's own forward()."""
    found = [(owner, name, f) for _, owner, name, f in _functions() if name == "__call__" or not name.startswith("__")]
    found += [(layer, *item) for layer in layers for item in _own_methods(layer).items()]
    return {
        name
        for owner, name, f in found
        if (isinstance(f, functools.partial) and inspect.ismodule(owner) or "user" in _authors(f))
        and name in _defined()
        and not (name == "forward" and owner in (model, *type(model).__mro__))
    }


def _weights(layers) -> tuple:
    weights = [w for layer in layers for w in layer._parameters.values() if w is not None]
    return [w.data_ptr() for w in weights], [(id(w), w.device) for w in weights], changes.sums(weights)


def _inner(layers) -> list:
    """Leave out the model itself, and the wrapper that offloading puts around one layer."""
    return [layer for layer in layers[1:] if type(layer).__module__ != "odde_offload"]


def _first_layout(model) -> tuple:
    """Return the model's layers as first seen, and the settings of the deeper ones, such as `eps`."""
    if "_opendde_opt_layout" not in vars(model):
        layers, outer = _inner(list(model.modules())), set(model.children())
        model._opendde_opt_layout = (
            layers,
            [
                (layer, name, value)
                for layer in layers
                if layer not in outer
                for name, value in vars(layer).items()
                if type(value) in (bool, int, float, str, type(None)) and not name.startswith(UNWATCHED)
            ],
        )
    return model._opendde_opt_layout


def _forget_addresses(layers) -> None:
    """Drop cached weight copies that are found by address."""
    for layer in layers:
        for name in COPIES[:-1]:  # The last entry holds its own tensors, so it is not dropped here.
            vars(layer).pop(name, None)
    if native := sys.modules.get("opt_core.kernels.trimul.native"):
        for unused in range(native.SHARED_GEOMETRIES):  # Evict stale copies by filling the cache with dummy sizes.
            native.payload_cache(next(layers[0].parameters()).device.index, unused, 0, 0)


def _changed(model, layers):
    if failure := vars(model).get("_opendde_opt_failure"):
        return failure
    if (before := vars(model).setdefault("_opendde_opt_weights", now := _weights(layers))) != now:
        if before[1:] == now[1:]:  # Only the addresses changed, as after model.cpu() and model.cuda().
            _forget_addresses(layers)
        # Accept new weights at the same addresses before any optimization has cached a copy.
        elif before[0] != now[0] or any(vars(layer).get(name) is not None for layer in layers for name in COPIES):
            return "the model's weights were changed, copied or moved"
        model._opendde_opt_weights = now
    own_forwards = [vars(layer)["forward"] for layer in layers if not layer._modules and "forward" in vars(layer)]
    kinds = [kind for kind in set(map(type, layers[1:])) if not kind.__module__.startswith("opendde.")]
    if any("user" in _authors(f) for f in own_forwards + [kind.forward for kind in kinds]):
        return "the model has an adapter or a replaced layer"
    return None


def _intercepted(model, layers):
    import torch
    from torch.nn.modules import module as every
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    if any(
        "user" in _authors(mode)
        for mode in (*torch.overrides._get_current_function_mode_stack(), *_get_current_dispatch_mode_stack())
    ):
        return "a TorchFunctionMode or TorchDispatchMode is active"
    if name := changes.patched_torch(*PACKAGES):
        return f"{name} was replaced"
    first_layers, settings = _first_layout(model)
    if first_layers != _inner(layers):
        return "a layer was added, removed or replaced"
    for layer, name, value in settings:
        if (now := vars(layer).get(name)) is not value and (type(now) is not type(value) or now != value):
            return f"a layer's {name} was changed"
    offloading = "odde_offload" in sys.modules
    always_called = (
        {model.input_embedder, model.diffusion_module}
        if offloading
        else set(model.children()) - {model.diffusion_module}
    )
    tables = [
        hooks
        for layer in layers[1:]
        for hooks in (layer._forward_pre_hooks, layer._forward_hooks)
        if hooks and layer not in always_called
    ]
    if any(
        "kit" not in _authors(hook)
        for hooks in (*tables, every._global_forward_pre_hooks, every._global_forward_hooks)
        for hook in hooks.values()
    ):
        return "a layer that the kit may skip has a hook"
    return None


@functools.cache
def _originals() -> dict:
    """Return OpenDDE's own functions, which the optimizations keep in various places."""
    found = [
        f
        for f in gc.get_objects()
        if type(f) is types.FunctionType and str(f.__module__).startswith("opendde.") and _authors(f) == {"original"}
    ]
    # Sort decorated functions last so the dict keeps them over their undecorated versions.
    found.sort(key=lambda f: hasattr(f, "__wrapped__"))
    return {key: f for f in found for key in (f.__qualname__, (f.__module__, f.__qualname__))}


@contextlib.contextmanager
def _original_code(layers):
    """Remove the kit's functions and hooks from the model, restoring them on exit."""
    with contextlib.ExitStack() as undo:
        for module, owner, name, ours in _functions():
            if type(ours) is not types.FunctionType or name in LEFT_IN or "kit" not in _authors(ours):
                continue
            if ours.__globals__.get("__name__") == "opt_core.like_ions":  # A bug fix, and no optimization.
                continue
            full = name if owner is module else f"{owner.__qualname__}.{name}"
            undo.callback(setattr, owner, name, ours)
            if theirs := _originals().get((module.__name__, full)) or _originals().get(full):
                setattr(owner, name, theirs)
            elif owner is not module and hasattr(super(owner, owner), name):
                delattr(owner, name)
            elif name in _defined():
                raise RuntimeError(f"the kit cannot restore OpenDDE's {full}. Run this script without the kit")
        for layer in layers:
            for name, ours in _own_methods(layer).items():
                if _authors(ours) - {"original"} == {"kit"}:
                    undo.callback(vars(layer).__setitem__, name, vars(layer).pop(name))
            for hooks in layer._forward_pre_hooks, layer._forward_hooks:
                for key, ours in list(hooks.items()):
                    if "kit" in _authors(ours):
                        undo.callback(hooks.__setitem__, key, ours)
                        hooks[key] = lambda *_: None
        yield


@functools.cache
def _warn(words: str) -> None:
    print(f"[{TAG}] WARNING: {words}", file=sys.stderr, flush=True)


def _checked(orig):
    @functools.wraps(orig)
    def forward(model, *args, **kwargs):
        layers = list(model.modules())
        if model not in _SEEN:  # A new model may reuse a freed model's addresses.
            _SEEN.add(model)
            _forget_addresses(layers)
        why = (changed := _changed(model, layers)) or _intercepted(model, layers)
        advice = "Merge the changes into a checkpoint and load that in a new process"
        replaced = _HIDDEN | _replaced(model, [m for m in layers if m._modules and (why or "forward" in vars(m))])
        if why and not replaced:
            _warn(
                f"running the original OpenDDE code because {why}. This is slower and can use more GPU memory"
                + f". {advice} for full speed" * bool(changed and "_opendde_opt_failure" not in vars(model))
            )
            with _original_code(layers):
                return orig(model, *args, **kwargs)
        if "_opendde_opt_failure" in vars(model):
            raise RuntimeError(changed)
        if changed:
            raise RuntimeError(
                f"{changed}, which the kit would ignore. Cannot fall back to the original code because the script has "
                f"replaced {min(replaced)}(). {advice}, or turn the kit off"
            )
        if why or "forward" in replaced:
            _warn(
                f"{why or 'the script has replaced forward() in a layer'}. The kit may ignore this change, so results "
                "may be wrong. If it is meant to affect results, turn the kit off"
            )
        return orig(model, *args, **kwargs)

    return forward


def _noted(orig):
    @functools.wraps(orig)
    def init_dumper(runner, *args, **kwargs):
        result = orig(runner, *args, **kwargs)
        # The model is loaded by now, but some optimizations are not installed yet.
        _HIDDEN.update(_replaced(runner.model, runner.model.modules()))
        vars(runner.model).setdefault("_opendde_opt_weights", _weights(runner.model.modules()))
        _first_layout(runner.model)
        changes.patched_torch(*PACKAGES)  # The first call records PyTorch's functions.
        return result

    return init_dumper


def _forgiving(orig):
    @functools.wraps(orig)
    def install_on_runner(runner):
        try:
            return orig(runner)
        except Exception as error:
            if is_oom(error):
                raise
            runner.model._opendde_opt_failure = f"an optimization failed to start ({type(error).__name__}: {error})"

    return install_on_runner


def install() -> None:
    autoload.patch_attr_at_import(
        "odde_served_levers", "install_on_runner", _forgiving, tag=TAG, name="ownprogram", optional=True
    )
    autoload.patch_attr_at_import(
        "runner.inference", "InferenceRunner.init_dumper", _noted, tag=TAG, name="ownprogram", optional=True
    )
    autoload.patch_attr_at_import(
        "opendde.model.opendde", "OpenDDE.forward", _checked, tag=TAG, name="ownprogram", optional=True
    )

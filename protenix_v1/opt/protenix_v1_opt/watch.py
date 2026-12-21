# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect changes that callers make to a model, so optimizations fall back to upstream code."""

from __future__ import annotations

import functools
import inspect
import itertools
import operator
import os
import sys
import threading
import types

import torch
from opt_core import changes
from opt_core.gates import guard_captures, part_in_turn, torch_mode
from opt_core.lost import interruptible
from torch.nn.modules import module as every

from . import kit, report

STAGES = ("forward", "main_inference_loop", "get_pairformer_output", "sample_diffusion", "run_confidence_head")
LIBRARIES = (
    "protenix", "triton", "numpy", "scipy", "einops", "optree", "deepspeed", "cuequivariance_torch", "ml_collections",
)
SCALARS = (bool, int, float, str, type(None), torch.dtype)
OBEYED = ("_", "n_blocks", "blocks_per_ckpt", "msa_chunk_size", "stop_gradient", "p_drop")
UNREAD = {
    "training", "p", "r", "drop_prob", "msa_max_size", "use_fine_grained_checkpoint", "in_features", "out_features",
    "use_bias", "initializer",
}
HARMLESS = ("__init__", "_init_params", "_init_", "reset_parameters", "print")
_call = threading.local()
# Whether the optimizations have served any call of the model, and whether the latest call was free of user code.
CALLS = {"served": False, "plain": False}


@functools.cache
def _say() -> None:
    report.log(
        f"{report.PREFIX} WARNING: running the original Protenix code, which is slower and may need more memory: "
        "gradients are enabled, a TorchFunctionMode or TorchDispatchMode is active, or the layers were changed, "
        "hooked, given custom code or belong to another model"
    )


def running_model():
    """Return the model if the outermost call is to it, rather than to one of its parts."""
    return getattr(_call, "model", None)


def _owners(layers) -> list:
    kinds = {base for kind in set(map(type, layers)) for base in kind.__mro__} - {torch.nn.Module, object}
    return [*kinds, *(module for name, module in list(sys.modules.items()) if name.startswith("protenix.model."))]


def _overrides(layers) -> dict:
    return {(m, name): x for m in layers for name, x in vars(m).items() if callable(x) and hasattr(type(m), name)}


def _users_code_finder(owners):
    """Return a check for user code in `owners`, PyTorch or the layers."""
    packages, seen, in_owners = _known_packages(), [], False

    def found(layers) -> bool:
        nonlocal seen, in_owners
        now = [*itertools.chain.from_iterable(vars(owner).values() for owner in owners)]
        # Rescan only after a change, since the search is slow.
        if len(now) != len(seen) or any(map(operator.is_not, now, seen)):
            values = (x for owner in owners for name, x in vars(owner).items() if not name.endswith(HARMLESS))
            values = (x.func if isinstance(x, (functools.partial, functools.partialmethod)) else x for x in values)
            calls = (x for x in values if callable(x) and not isinstance(x, type))
            seen, in_owners = now, any(changes.foreign(x, *packages) for x in calls)
        in_layers = any(changes.foreign(x, *packages) for x in _overrides(layers).values())
        return in_owners or in_layers or bool(changes.patched_torch(__package__))

    return found


def _weights(m) -> list:
    return [(p.data_ptr(), p.is_inference() or p._version) for p in m._parameters.values() if p is not None]


def _code_swapped(functions) -> bool:
    return any(f.__code__.co_filename != f.__globals__["__file__"] for f in functions)


def _known_packages() -> set:
    homes = os.path.dirname(__file__), os.path.dirname(changes.__file__), kit.kit_home()
    folders = tuple(os.path.realpath(home) + os.sep for home in homes)
    files = {name: getattr(module, "__dict__", {}).get("__file__") for name, module in list(sys.modules.items())}
    ours = (
        name for name, file in files.items() if "." not in name and file and os.path.realpath(file).startswith(folders)
    )
    return {*LIBRARIES, *ours}


def _unbound(method):
    return functools.wraps(method)(lambda _, *words, **named: method(*words, **named))


def _of_its_class(name: str):
    # Look up the class method at call time, since it may be replaced later.
    def call(self, *words, **named):
        found = next(vars(kind)[name] for kind in type(self).__mro__ if name in vars(kind))
        return (found.__get__(self, type(self)) if hasattr(found, "__get__") else found)(*words, **named)

    return call


def begin(model):
    """Call before installing the optimizations, and call the returned function after.

    That function's `custom` says whether the model already has custom code, and so will always run upstream's.
    """
    layers, denoiser = list(model.modules()), model.diffusion_module
    before = {owner: dict(inspect.getmembers_static(owner, inspect.isfunction)) for owner in _owners(layers)}
    # Check for the caller's patches now, before the optimizations hide them.
    was_replaced = _users_code_finder(before)(layers)
    # Some optimizations assume that all LayerNorms have upstream's eps.
    was_replaced |= any(m.eps != 1e-5 for m in layers if "LayerNorm" in type(m).__name__ and hasattr(m, "eps"))
    bases = {kind: kind.__mro__ for kind in before if isinstance(kind, type)}
    upstream = {
        f
        for functions in before.values()
        for name, f in functions.items()
        if f.__globals__.get("__name__", "").startswith("protenix.model.") and not name.startswith("__")
    }
    had = _overrides(layers)
    # Skip the model's own attributes, such as N_cycle, since the optimizations read them on each call.
    settings = {
        m: [k for k, v in vars(m).items() if type(v) in SCALARS and not k.startswith(OBEYED) and k not in UNREAD]
        for m in layers[1:]
    }

    def finish() -> None:
        guard_captures()
        patches = {
            (owner, name): theirs
            for owner, functions in before.items()
            for name, theirs in functions.items()
            if vars(owner).get(name, theirs) is not theirs
        }
        own = {place: x for place, x in _overrides(layers).items() if x is not had.get(place)}
        kinds = tuple(owner for owner, _ in patches if isinstance(owner, type))
        patched = {m for m in layers if isinstance(m, kinds)} | {m for m, _ in own}
        # Hooks matter only on layers that an optimization may skip.
        skipped = {*denoiser.modules(), *(x for m in patched - {model} for x in list(m.modules())[1:])}

        def state(m) -> tuple:
            return (
                m.training,
                type(m),
                list(m._modules.values()),
                _weights(m),
                [repr(vars(m).get(k)) for k in settings.get(m, ())],
            )

        first, sums, has_users_code = (
            {m: state(m) for m in layers},
            changes.sums(model.parameters()),
            _users_code_finder(before),
        )

        with_weights = functools.cache(lambda layer: [m for m in layer.modules() if m._parameters and m in first])

        def servable(module) -> bool:
            inside = list(module.modules())
            return not (
                was_replaced
                or torch.is_grad_enabled()
                or torch_mode()
                or every._global_forward_hooks
                or every._global_forward_pre_hooks
                or any(m in skipped and (m._forward_hooks or m._forward_pre_hooks) for m in inside)
                or any(state(m) != first.get(m) for m in inside)
                or has_users_code(inside)
                # Writes through `.data` do not change tensor versions.
                or module is model
                and (
                    changes.sums(model.parameters()) != sums
                    or _code_swapped(upstream)
                    or any(kind.__mro__ != was for kind, was in bases.items())
                )
            )

        def either(ours, theirs):
            @functools.wraps(ours)
            def call(*words, **named):
                nonlocal defaults
                # Apply defaults that user code set on this wrapper to the wrapped function.
                if call.__defaults__ is not defaults:
                    ours.__defaults__ = defaults = call.__defaults__
                if (served := getattr(_call, "served", None)) is None:
                    return outermost(*words, **named)
                # A hook or replaced stage may enable gradients or pass another denoiser or model.
                other = words and isinstance(words[0], torch.nn.Module) and words[0] not in first
                if served and (other or torch.is_grad_enabled() or named.get("denoise_net", denoiser) is not denoiser):
                    served = _say()
                # A pre-hook may have swapped this layer's weights since the outermost check.
                if served and getattr(_call, "prehooked", ()) and words and isinstance(words[0], torch.nn.Module):
                    if words[0] in _call.prehooked and any(_weights(m) != first[m][3] for m in with_weights(words[0])):
                        served = _call.served = bool(_say())
                return (ours if served else theirs)(*words, **named)

            @part_in_turn
            def outermost(*words, **named):
                layer = model if "denoise_net" in named and not words else next(iter(words), None)
                is_layer = isinstance(layer, torch.nn.Module)
                try:
                    _call.served = is_layer and servable(layer)
                    if layer is model:
                        hooked = any(m._forward_hooks or m._forward_pre_hooks for m in layers)
                        CALLS.update(served=CALLS["served"] or _call.served, plain=_call.served and not hooked)
                    if is_layer and not _call.served:
                        _say()
                    elif layer is model:
                        _call.model = model
                        _call.prehooked = {x for m in layers[1:] if m._forward_pre_hooks for x in m.modules()}
                    # Don't wrap calls with user code, which may need to catch the script's time limit itself.
                    plain = CALLS["plain"] if layer is model else _call.served
                    return (interruptible(call) if plain else call)(*words, **named)
                finally:
                    _call.served, _call.model, _call.prehooked = None, None, ()

            call.__defaults__ = defaults = getattr(ours, "__defaults__", None)
            return call

        def checked_once(kind):
            """Check once per part, not once per layer, if user code calls the model's parts directly."""

            def call(part, *words, **named):
                if getattr(_call, "served", None) is None and not torch.compiler.is_compiling():
                    return outermost(part, *words, **named)
                return super(kind, part).__call__(*words, **named)

            @part_in_turn
            def outermost(part, *words, **named):
                hooked = any(m._forward_hooks or m._forward_pre_hooks for m in part.modules())
                try:
                    # None defers the check to each nested layer.
                    _call.served = (not hooked and servable(part)) or None
                    run = super(kind, part).__call__
                    return (interruptible(run) if _call.served else run)(*words, **named)
                finally:
                    _call.served = None

            return call

        for kind in {type(m) for m in layers[1:] if m._modules}:
            if "forward" in vars(kind) and kind.__module__.startswith("protenix.") and (kind, "forward") not in patches:
                kind.__call__ = vars(kind).get("__call__") or checked_once(kind)
        for name in filter(functools.partial(hasattr, type(model)), STAGES):
            patches.setdefault((type(model), name), getattr(type(model), name))
        for (owner, name), theirs in patches.items():
            setattr(owner, name, either(getattr(owner, name), theirs))
        for (m, name), method in own.items():
            # Bind the wrapper to the layer, so that a deep copy does not call the original layer.
            ours = _unbound(method)
            theirs = _unbound(had[m, name]) if (m, name) in had else _of_its_class(name)
            setattr(m, name, types.MethodType(either(ours, theirs), m))

    finish.custom = was_replaced
    return finish

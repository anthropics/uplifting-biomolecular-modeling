# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Warn when user code changes a model in ways the kit can miss."""

import functools
import sys


@functools.lru_cache(None)
def _say(tag, what, advice):
    print(
        f"[{tag}] WARNING: {what}. The kit can miss that, so results may be wrong. {advice}",
        file=sys.stderr,
        flush=True,
    )


def warn(model, tag, packages, unwatched=()):
    """Warn about user hooks and layers, changed weights, and torch function or dispatch modes.

    Call this after the kit is set up and again after each prediction.
    """
    for what, advice in found(model, packages, unwatched):
        _say(tag, what, advice)


def found(model, packages, unwatched=(), suspect=()):
    """Yield (what, advice) for each change found.

    The first call stores a baseline of weight norms.
    """
    import torch
    from torch.nn.modules import module as every
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    def foreign(*functions):
        homes = (
            getattr(getattr(f, "func", f), "__globals__", {}).get("__name__", type(f).__module__) for f in functions
        )
        return not all(
            home.startswith(("torch.", "opt_core.", *packages)) and not home.startswith(suspect) for home in homes
        )

    if foreign(*torch.overrides._get_current_function_mode_stack(), *_get_current_dispatch_mode_stack()):
        yield "a TorchFunctionMode or TorchDispatchMode is on", "If it is meant to change results, turn the kit off"
    functions = {id(f): f for f in (*every._global_forward_pre_hooks.values(), *every._global_forward_hooks.values())}
    weights, todo, seen = {}, [("", model)], {id(model)}
    for prefix, module in todo:  # Walk the model once, since named_modules() and named_parameters() are slower.
        if prefix:
            for f in (module.forward, *module._forward_pre_hooks.values(), *module._forward_hooks.values()):
                f = getattr(f, "__func__", f)
                functions[id(f)] = f
        for name, w in module._parameters.items():
            if (
                w is not None
                and not (prefix + name).startswith(unwatched)
                and w.is_cuda
                and w.is_floating_point()
                and w.numel()
            ):
                weights.setdefault((w.get_device(), w.dtype), []).append(w)
        for name, child in module._modules.items():
            if child is not None and id(child) not in seen:
                seen.add(id(child))
                todo.append((f"{prefix}{name}.", child))
    if foreign(*functions.values()):
        yield (
            "the model has a hook, an adapter or a replaced layer",
            "If it is meant to change results, merge it into the weights or turn the kit off",
        )
    with torch.no_grad():  # Compare norms rather than version counters, which miss writes through `.data`.
        state = [
            ([w.data_ptr() for w in group], torch.stack(torch._foreach_norm(group)).double().view(torch.int64).tolist())
            for group in weights.values()
        ]
    if state and vars(model).setdefault("_opt_core_weights", state) != state:
        yield (
            "the model's weights were changed or moved after the kit was set up",
            "Save changed weights as a checkpoint, and load that in a new process",
        )

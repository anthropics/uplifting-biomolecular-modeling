# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect user code in an OpenFold3 model."""

from __future__ import annotations

import contextlib
import functools
import gc
import inspect
import itertools
import operator
import os
import re
import sys
import types

from .changes import custom_op, other_defaults, patched_anywhere
from .gates import part_in_turn

KNOWN = ("torch.nn.modules.", "openfold3.", "openfold3_opt.", "openfold3_ob0_opt.")
_HOLDERS = {
    types.MethodType: "__func__",
    staticmethod: "__func__",
    classmethod: "__func__",
    functools.partial: "func",
    functools.partialmethod: "func",
    type(functools.lru_cache(None)(id)): "__wrapped__",
}
_PACKAGES = (
    "openfold3", "torch", "triton", "deepspeed", "cuequivariance_torch", "cuequivariance_ops_torch",
    "typing_extensions", "pytorch_lightning", "lightning_fabric", "lightning_utilities",
)
_HELPERS = (
    "torch.nn.functional",
    "openfold3.core.model.structure.augmentation",
    "openfold3.core.utils.relpos",
    "openfold3.core.utils.atomize_utils",
    "openfold3.core.utils.atom_attention_block_utils",
    "openfold3.core.utils.chunk_utils",
)
_FREE = re.compile(
    "_(?!outgoing).*|training|p|r|inplace|gamma_.*|(noise|step)_scale|.*(subsample|chunk_size|ckpt|clear_cache).*"
    "|per_sample_token_cutoff"
)
_KITS = re.compile(r"/(opt_core|openfold3\w*_opt|opt/forward|upstream_issues)/")
_STEERED, _KEPT, _NOTED = None, None, False
GRADIENTS = False  # Whether any fold so far has needed gradients.
# Set when a user script's latest fold needs gradients or has non-binary token or atom masks.
# Optimizations support neither, so changed() then returns True.
FRACTIONAL = False
CODES = {}  # The code that each of upstream's layer functions had at the start. Reloaders replace it in place.
TOLD = set()
BIG_HEADS = "big mode's memory savings after the trunk"


@functools.lru_cache(None)
def own_file(file: str) -> bool:
    places = [
        re.sub(r"__init__\.py$", "", home)
        for name in _PACKAGES
        if (home := getattr(sys.modules.get(name), "__file__", None))
    ]
    rest = re.split("/(?:site|dist)-packages", file)[-1]
    return (
        file.startswith(("<frozen", *places))
        or rest.startswith(os.path.dirname(os.__file__))
        or bool(_KITS.search(rest))
    )


def function_of(x):
    """Return the Python function that calling x runs, or None."""
    while type(x) in _HOLDERS:
        x = getattr(x, _HOLDERS[type(x)])
    x = x if type(x) is types.FunctionType else type(x).__call__
    return x if type(x) is types.FunctionType else None


def _hidden(x) -> bool:
    """Return whether x is user code that a source-file check could miss.

    For example, a user may replace torch.randn with torch.zeros.
    """
    if type(x) is functools.partialmethod:
        # Upstream sets these keywords itself.
        return bool(x.args or x.keywords.keys() - {"batch_dim", "starting", "_outgoing"})
    if type(x) is types.FunctionType or not callable(x) or isinstance(x, type):
        return False
    if type(x) is functools.partial:
        return str(getattr(x.func, "__module__", "")).startswith(
            ("openfold3.core.model.", "openfold3.core.metrics.")
        ) or _hidden(x.func)
    if (
        type(x).__module__ == "unittest.mock"
        or (hasattr(x, "__code__") and not function_of(x))
        or custom_op(x, *_PACKAGES)
    ):
        return True
    import torch

    return isinstance(x, (torch.nn.Module, torch.jit.ScriptFunction)) or x is torch.zeros or x is torch.zeros_like


def _own(x, seen: set) -> bool:
    if not (x := function_of(x)) or x in seen:
        return True
    seen.add(x)
    if CODES.get(x, x.__code__) is not x.__code__:
        return False
    if _NOTED and ("/openfold3/core/" in x.__code__.co_filename or not x.__code__.co_argcount) and other_defaults(x):
        return False
    beneath = getattr(x, "__wrapped__", None), *gc.get_referents(*x.__closure__ or ())
    return own_file(x.__code__.co_filename) and all(_own(one, seen) for one in beneath)


def own(x, seen: set) -> bool:
    return not _hidden(x) and _own(x, seen)


def all_own(found, seen: set) -> bool:
    return all(own(x, seen) for x in found)


def hooks_of(layers: list) -> list:
    every, tables = (
        sys.modules["torch.nn.modules.module"],
        [held for layer in layers for held in (layer._forward_pre_hooks, layer._forward_hooks) if held],
    )
    return [
        hook
        for held in (every._global_forward_pre_hooks, every._global_forward_hooks, *tables)
        for hook in held.values()
    ]


def tables_of(kinds: set) -> list:
    kinds = kinds | {base for kind in kinds for base in kind.__mro__ if base.__module__.startswith("openfold3.")}
    modules = {sys.modules[kind.__module__] for kind in kinds if kind.__module__.startswith(KNOWN)} | {
        x for x in map(sys.modules.get, _HELPERS) if type(x) is types.ModuleType
    }
    # Upstream's `run_trunk` calls this `add` helper, so check it for user code too.
    add = getattr(sys.modules.get("openfold3.projects.of3_all_atom.model"), "__dict__", {}).get("add")
    return [
        *map(vars, kinds | modules),
        {name: getattr(sys.modules["torch"], name) for name in ("randn", "randn_like", "randint", "randperm")}
        | {"add": add},
    ]


def layers_of(model) -> list:
    layers, opened = [model], set()
    for layer in layers:
        if layer._modules and layer not in opened:  # Guard against cycles, since a user's layer may contain the model.
            opened.add(layer)
            layers += [part for part in layer._modules.values() if part is not None]
    return layers


def _parts(layer) -> list:
    return [type(layer), *map(type, layer._modules.values()), *map(type, layer._parameters.values())]


def note(model) -> None:
    global _NOTED
    _NOTED, layers = True, layers_of(model)
    usual = functools.lru_cache(None)(
        lambda kind: all(
            own(vars(base).get("__init__"), set()) for base in kind.__mro__ if not base.__module__.startswith("torch.")
        )
    )
    for layer in {*layers} - {
        x for part in layers if part is not model and not usual(type(part)) for x in layers_of(part)
    }:
        settings = {
            name: x
            for name, x in vars(layer).items()
            if isinstance(x, (int, float, str, type(None))) and not _FREE.fullmatch(name)
        }
        layer._of3opt_built = settings, _parts(layer)


def altered(layers: list) -> bool:
    if any(_borrowed(x, type(x)) for x in layers if "forward" in vars(x)) or any(
        _borrowed(x, x) for x in set(map(type, layers))
    ):
        return True
    # Comparing a tensor or array with a recorded scalar can raise RuntimeError or ValueError.
    with contextlib.suppress(KeyError, RuntimeError, ValueError):
        return _NOTED and not all(
            settings.items() <= vars(x).items() and parts == _parts(x)
            for x in layers
            for settings, parts in [vars(x)["_of3opt_built"]]
        )
    return True


def in_torch() -> str | None:
    from .of3_scripts import in_a_script

    if patched := in_a_script() and patched_anywhere("of3_offload"):
        return patched
    torch = sys.modules["torch"]
    modes = (
        torch.overrides._get_current_function_mode_stack()
        + torch.utils._python_dispatch._get_current_dispatch_mode_stack()
    )
    return next(
        (type(x).__name__ for x in modes if type(x).__module__ not in ("torch.utils._device", "of3_offload")), None
    )


def _borrowed(owner, kind: type) -> bool:
    if (forward := vars(owner).get("forward")) is None:
        return False
    inner = inspect.unwrap(forward)
    from_a_kit = (function := function_of(inner)) and _KITS.search(function.__code__.co_filename)
    its_own = getattr(inner, "__qualname__", "") in [f"{base.__qualname__}.forward" for base in kind.__mro__]
    return (getattr(forward, "__self__", owner) is not owner or not (from_a_kit or its_own)) and own(forward, set())


def changed(*models, seen: set | None = None, deep: bool = True) -> bool:
    """Return whether the models contain user code."""
    if FRACTIONAL or in_torch():
        return True
    layers = [layer for model in models for layer in layers_of(model)] if deep else models
    kinds, seen = set(map(type, layers)), set() if seen is None else seen
    hooks = hooks_of(layers)
    if altered(layers) or not all(str(x.__module__).startswith(KNOWN) for x in (*kinds, *hooks)):
        return True
    if any(isinstance(x, sys.modules["torch"].nn.Dropout) for x in layers if x.training):
        return True
    found = [x for layer in layers for x in filter(callable, vars(layer).values())]
    return not all_own(found + hooks + [x for table in tables_of(kinds) for x in table.values()], seen)


class Snapshot:
    """Cheaply detect replaced layer attributes, hooks or code."""

    def __init__(self, layers: list):
        torch, every = sys.modules["torch"], sys.modules["torch.nn.modules.module"]
        of_a_layer = operator.attrgetter(
            "__dict__", "_modules", "_parameters", "_buffers", "_forward_pre_hooks", "_forward_hooks"
        )
        code = tables_of(set(map(type, layers)))
        of_torch = map(vars, (torch, torch.Tensor, torch.linalg, torch.nn.Module))
        tables = [*itertools.chain(*map(of_a_layer, layers)), *code, *of_torch]
        self.layers, self.views = layers, [x.values() for x in tables]
        self.views += [every._global_forward_pre_hooks.values(), every._global_forward_hooks.values()]
        self.functions = [x for table in code for x in table.values() if type(x) is types.FunctionType]
        self.held = self.objects()

    def objects(self) -> list:
        torch = sys.modules["torch"]
        return [
            *map(type, self.layers),
            *itertools.chain.from_iterable(self.views),
            *itertools.chain.from_iterable(map(operator.attrgetter("__code__", "__defaults__"), self.functions)),
            *torch.overrides._get_current_function_mode_stack(),
            *torch.utils._python_dispatch._get_current_dispatch_mode_stack(),
            *torch.library._impls,
        ]

    def holds(self) -> bool:
        return same(self.objects(), self.held)


def same(these: list, those: list) -> bool:
    return len(these) == len(those) and all(map(operator.is_, these, those))


def in_scores() -> bool:
    if GRADIENTS and "of3_offload" in sys.modules and sys.modules["torch"].is_grad_enabled():
        return True  # `big` mode's scorer would drop the gradients.
    of = lambda name: getattr(sys.modules.get(name), "__dict__", {})
    found = [
        x
        for name in ("aggregate_confidence_ranking", "confidence", "sample_ranking", "rasa")
        for x in of(f"openfold3.core.metrics.{name}").values()
    ]
    return not all_own([of("openfold3.projects.of3_all_atom.runner").get("get_confidence_scores"), *found], set())


def tell(what: str, why: str) -> None:
    if what not in TOLD:
        TOLD.add(what)
        print(f"[opt_core] WARNING: SPEED-UP OFF: {what}: {why}.", file=sys.stderr, flush=True)


def warn() -> None:
    tell(
        "the sampler's caches",
        "your code runs inside the sampler, calls its steps or needs gradients, so each step is computed in full",
    )


def steered() -> bool | None:
    """Return whether user code may affect the running step, or None outside the sampler.

    If True, optimizations must not reuse results from earlier steps or replay a CUDA graph.
    """
    return _STEERED


@contextlib.contextmanager
def marked(value: bool, kept: dict):
    global _STEERED, _KEPT
    before, _STEERED, _KEPT = (_STEERED, _KEPT), value, kept
    try:
        yield
    finally:
        _STEERED, _KEPT = before


def once(make, *args):
    """Return make(*args), cached per rollout by `make` alone when steered() is False."""
    if _STEERED is not False:
        warn()
        return make(*args)
    if make not in _KEPT:
        _KEPT[make] = make(*args)
    return _KEPT[make]


def remembered(check, layers: list, *args) -> bool:
    snapshot, answer = _KEPT.get(key := (check, id(layers[0])), (None, None))
    if not (snapshot and snapshot.holds()):
        _KEPT[key] = Snapshot(layers), (answer := check(*args))
    return answer


def watch(sampler_class) -> None:
    def watched(method):
        @functools.wraps(method)
        def call(sampler, *args, **keywords):
            if (found := _STEERED) is None:
                found = not (own(method, set()) and own(getattr(sampler, "_sample_rollout", None), set())) or changed(
                    sampler.diffusion_module
                )
            with marked(found, {}):
                return method(sampler, *args, **keywords)

        return call

    for name in {"forward", "_sample_rollout"} & vars(sampler_class).keys():
        setattr(sampler_class, name, part_in_turn(watched(getattr(sampler_class, name))))

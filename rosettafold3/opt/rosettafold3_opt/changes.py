# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Keep optimized single-GPU runs correct when user code modifies the RF3 network.

A layer with changed settings or methods, or in training mode, falls back to upstream's code. So
does any layer whose optimization would bypass such a layer or a hook.
"""

from __future__ import annotations

import contextlib
import functools
import gc
import inspect
import itertools
import multiprocessing.util
import operator
import os
import re
import sys
import threading
import weakref
from pathlib import Path

from . import _core, confhoist
from .bonds import row_order
from .scripts import COMMAND, SLOWER, as_stock, ask_for_one_gpu, from_script
from .swaps import ONE_THREAD, Swaps, replaced

MODEL, STRUCTURE, LAYERS = "rf3.model.RF3", "rf3.model.RF3_structure", "rf3.model.layers."
# Layers whose forward the optimizations replace.
FUSED = {
    LAYERS + "attention": ("TriangleMultiplication", "TriangleAttention"),
    LAYERS + "layer_utils": ("Transition",),
    LAYERS + "pairformer_layers": ("PairformerBlock", "AttentionPairBiasPairformerDeepspeed"),
    LAYERS + "outer_product": ("OuterProductMean_AF3",),
    LAYERS + "af3_diffusion_transformer": ("DiffusionTransformer", "AttentionPairBiasDiffusion"),
    "rf3.model.RF3_blocks": ("MSAPairWeightedAverage",),
    STRUCTURE: ("Recycler",),
}
STAGES = ("feature_initializer", "recycler", "diffusion_module", "distogram_head", "confidence_head")
KNOWN = ("torch.nn.modules.", "rf3.", "foundry.", f"{__package__}.", "fpf_rf3_", "opt_core.")
# Attributes where optimizations cache data on a layer.
COPIES = ("_fpf_cache", "_fpf_trimul_rows", "_rf3opt_xtr", "_rf3msa_opm_shim", "_rf3msa_pwa_wot", "_rf3msa_pwa2_w")
NATIVE = "opt_core.kernels.trimul.native"
TABLES = {
    f"{__package__}.mkdit": "_OBJS",
    "fpf_rf3_trimul_rows": "_XW",
    NATIVE: "_CAPTURED_WEIGHTS",
}
# Functions that upstream refers to by a name other than their own.
ALIASES = ("assert_no_nans", "einsum", "linearNoBias")
BONDS = "In fast and big modes, hooks or changes in the diffusion module can also make bond lengths less accurate."
ENTRIES = Swaps()
FAILED = []  # Why fallback.py has switched the network to upstream's code, if it has.
_FOREIGN = []  # Whether the user's code has reached a command's model, once that is known.
_UPSTREAM, _SEEN, _GLANCES = {}, weakref.WeakKeyDictionary(), weakref.WeakSet()


class _Call(threading.local):
    checked = False
    wary = False  # If set, every layer runs upstream's code.
    custom = False
    repeatable = False  # fallback.py can run the whole prediction again.
    fast = frozenset()

    def skips(self, layer) -> bool:
        return self.wary or self.checked and layer not in self.fast


CALL = _Call()


def _scripts(code) -> bool:
    return not str(getattr(code, "__module__", None)).startswith(KNOWN) or from_script(code)


def _globals(kind: type) -> list:
    homes = (
        [kind, *filter(inspect.isfunction, vars(sys.modules[kind.__module__]).values())]
        if kind.__module__.startswith(("rf3.", "foundry."))
        else []
    )
    return [
        vars(sys.modules[name]) for name in {str(x.__module__) for x in homes} if name.startswith(("rf3.", "foundry."))
    ]


def _methods(kind: type) -> dict:
    """Map each method of a class to whether it comes from user code."""

    def torchs(x):
        return str(getattr(x, "__module__", None)).startswith("torch")

    def misplaced(name, x):
        return name not in (getattr(x, "__name__", None), *ALIASES) and not str(
            getattr(x, "__module__", None)
        ).startswith((__package__, "fpf_rf3_", "typing", "collections.abc"))

    every = _scripts(kind) or any(
        from_script(x) or misplaced(name, x)
        for table in _globals(kind)
        for name, x in table.items()
        if callable(x) and not inspect.isclass(x) and name[:2] != "__"
    )
    return {
        name: every or _scripts(value) or torchs(value) > torchs(base)
        for base in kind.__mro__[-2::-1]
        if base.__name__ != "Module"
        for name, value in vars(base).items()
        if callable(value) or isinstance(value, functools.partialmethod)
    }


def _own(x) -> set:
    return {name for name, own in _methods(type(x)).items() if own or name in vars(x)}


def _settings(x) -> set:
    shapes = {(name, getattr(weight, "shape", None)) for name, weight in x._parameters.items()}
    return shapes | {
        (name, value)
        for name, value in vars(x).items()
        if name[0] != "_" and name != "training" and isinstance(value, (int, float, str))
    }


def _altered(x, root) -> bool:
    if "_rf3opt_built" in vars(x):
        return not x._rf3opt_built <= _settings(x) and "Dropout" not in type(x).__name__
    return "_rf3opt_built" in vars(root)


def _bypassed(x):
    return [x.pairformer_stack] if type(x).__name__ == "Recycler" else x.children()


def _is_triangle(x) -> bool:
    """Return whether upstream's forward for x may call our kernels instead of cuEquivariance."""
    return "use_cuequivariance" in vars(x)


def _hooked(x) -> bool:
    return bool(x._forward_hooks) or any(hook is not row_order for hook in x._forward_pre_hooks.values())


def _special(layers: list) -> set:
    """Return the layers that must run upstream's code.

    `layers` must list each parent before its children.
    """
    from torch.nn.modules import module as shared

    root, methods = layers[0], {kind: _methods(kind) for kind in set(map(type, layers))}
    kinds = {
        kind
        for kind, own in methods.items()
        if any(own.values()) or shared._global_forward_hooks or shared._global_forward_pre_hooks
    }
    whole = hasattr(root, "recycler")
    # A checkpoint's subclass needn't turn everything off, as long as its changes to the layers can be seen.
    if whole and not (COMMAND and "_rf3opt_built" in vars(root)) and _own(root) - {"forward"}:
        return set(layers)
    slow = set()
    for x in reversed(layers[whole:]):
        own = type(x) in kinds or not vars(x).keys().isdisjoint(methods[type(x)].keys())
        if own and _is_triangle(x):
            return set(layers)
        if own or x.training or _altered(x, root) or any(below in slow or _hooked(below) for below in _bypassed(x)):
            # torch.compile cannot trace the optimizations.
            slow.update(x.modules() if "_orig_mod" in x._modules else [x])
    return slow


def _renew(layers: list) -> None:
    import torch

    tensors, changed = (
        [[t for t in (*x._parameters.values(), *x._buffers.values()) if t is not None] for x in layers],
        False,
    )
    weights = [t for some in tensors for t in some if t.is_floating_point()]
    with torch.no_grad():
        norms = torch._foreach_norm(weights) if weights else []
    norms = dict(
        zip(
            map(id, weights),
            torch.stack(norms).tolist() if len({t.device for t in weights}) == 1 else map(float, norms),
        )
    )
    for x, some in zip(layers, tensors):
        now = (
            [*map(id, x._modules.values())],
            [(t._version, t.data_ptr(), norms.get(id(t))) for t in some],
            _settings(x),
        )
        if _SEEN.get(x, [None])[0] != now:
            _SEEN[x], changed = (now, some), True  # Hold the tensors so that no new tensor reuses an old address.
    if changed:
        _drop_copies()


def _drop_copies() -> None:
    for root in list(_GLANCES):
        vars(root).pop("_rf3opt_glance", None)
    _GLANCES.clear()
    for x in list(_SEEN):
        for name in COPIES:
            vars(x).pop(name, None)
    getattr(sys.modules.get("fpf_rf3_adapter"), "TG", {}).get("graphs", {}).clear()
    for module, name in TABLES.items():
        getattr(sys.modules.get(module), name, {}).clear()
    while shared := getattr(sys.modules.get(NATIVE), "_SHARED", None):
        # Detach the finalizers, which would otherwise keep their caches alive.
        for final in list(shared.popitem()[1].finals.values()):
            final.detach()


def drop_caches(network) -> None:
    """Free the memory that the optimizations hold for `network`."""
    _SEEN.update(dict.fromkeys(network.modules()))
    _drop_copies()
    _SEEN.clear()


def _forget() -> None:
    """Drop cached state for all networks, unless a forward pass is running."""
    if not CALL.checked and ONE_THREAD.acquire(blocking=False):
        try:
            _drop_copies()
            _SEEN.clear()
        finally:
            ONE_THREAD.release()


@functools.cache
def _guard_forks() -> None:
    """Stop forked workers from collecting this process's garbage, as freeing its CUDA graphs would crash them."""
    # Collect first, so that no automatic collection starts in a worker before `gc.freeze` runs.
    os.register_at_fork(before=functools.partial(gc.collect, 0))
    multiprocessing.util.register_after_fork(gc, lambda _: gc.freeze())


def _versions(tensors) -> tuple:
    return [t._version for t in tensors], [t.data_ptr() for t in tensors]


class _Glance:
    """Snapshot the module tree at `layers[0]` to cheaply detect later changes."""

    def __init__(self, layers: list):
        from torch.nn.modules import module as shared

        self.below, slow, self.at_root = layers[1:], _special(layers), bool(_special(layers[:1]))
        self.fast = set(self.below) - slow  # Exclude the root, since holding it would keep it alive.
        self.slow, self.root_is_slow, self.hooked = bool(slow), layers[0] in slow, any(map(_hooked, self.below))
        tables = [layers[0]._modules, shared._global_forward_hooks, shared._global_forward_pre_hooks]
        tables += [vars(base) for base in {base for kind in set(map(type, layers)) for base in kind.__mro__[:-1]}]
        tables += {id(table): table for kind in set(map(type, layers)) for table in _globals(kind)}.values()
        held = "_modules", "_parameters", "_buffers", "_forward_hooks", "_forward_pre_hooks"
        tables += [vars(x)[name] for x in self.below for name in held]
        methods = {kind: _methods(kind) for kind in set(map(type, layers))}
        self.attributes = [
            (vars(x), name)
            for x in self.below
            for name in (*held, *methods[type(x)], *(name for name in vars(x) if name[0] != "_"))
        ]
        self.empty, self.values = (
            [table for table in tables if not table],
            [table.values() for table in tables if table],
        )
        self.tensors = [t for x in self.below for t in (*x._parameters.values(), *x._buffers.values()) if t is not None]
        self.then, self.sums = self._now(), _core.load("changes").sums(self.tensors)
        self.weights = {}  # Filled by `_skips`.

    def __reduce__(self):  # Leave the snapshot out of deep copies and pickles of the root.
        return tuple, ()

    def written(self) -> bool:
        return _core.load("changes").sums(self.tensors) != self.sums

    def _now(self) -> tuple:
        objects = [
            *itertools.chain.from_iterable(self.values),
            *itertools.starmap(dict.get, self.attributes),
            *map(type, self.below),
            *map(vars, self.below),
        ]
        return objects, (list(map(len, self.values)), _versions(self.tensors))

    def holds(self, root) -> bool:
        objects, numbers = self._now()
        same = not any(self.empty) and numbers == self.then[1] and all(map(operator.is_, objects, self.then[0]))
        return same and self.at_root == bool(_special([root])) and not self.written()


def _look(root, sampler) -> tuple:
    """Drop stale caches and return whether every layer under `root` must run upstream's code.

    Also return the set of layers that may otherwise use the optimizations.
    """
    layers, glance = [root], vars(root).get("_rf3opt_glance") if root in _GLANCES else None
    if not (glance and glance.holds(root)):
        glances = [vars(other).get("_rf3opt_glance") for other in list(_GLANCES)]
        # `written` uses checksums to catch weight changes that `_renew` may miss.
        if any(x and x.written() for x in glances):
            _drop_copies()
        glance = None
        weakref.finalize(root, _forget).atexit = False
        _guard_forks()
        for x in layers:
            layers += [below for below in x._modules.values() if below is not None]
    _renew(layers)
    # Store the snapshot on the root, since a global would keep the network alive through any hook that refers to it.
    vars(root)["_rf3opt_glance"] = glance = glance or _Glance(layers)
    _GLANCES.add(root)
    wary = (
        glance.slow
        and not glance.fast
        or _core.load("gates").torch_mode()
        or _core.load("mem.torch_alloc").custom_allocator()
        or _patched_torch()
    )
    if wary and sampler:  # Drop caches to free memory for upstream's code.
        _forget()
    fast = glance.fast if glance.root_is_slow else glance.fast | {root}
    denoiser = getattr(root, "diffusion_module", root)
    if own_sampler := sampler and _own(sampler):
        fast = fast.difference(denoiser.modules())
    if not wary and (glance.slow or glance.hooked or own_sampler or sampler and _hooked(denoiser)):
        CALL.custom = True
        as_stock(
            "the model has hooks or has been modified, so parts of it may run the slower original code",
            f"If your code changes the model during a prediction, the optimizations can miss that. {BONDS}",
        )
    return bool(wary), fast


def _changed() -> None:
    if CALL.custom and CALL.fast:
        CALL.fast, sys.modules["rf3.graph_flags"].HOIST_CACHE = frozenset(), None
        vars(CALL).pop("unrounded", contextlib.ExitStack()).close()
        as_stock("your code changed the model during a prediction, so the original code runs the rest of it")


def _setting(stock, x, name, value):
    if name[0] != "_" and "_rf3opt_built" in vars(x) and x in CALL.fast and getattr(x, name, None) is not value:
        if hasattr(type(x), name) or name in ("training", *x._modules, *dict(x._rf3opt_built)):
            _changed()
    stock(x, name, value)


def _hooking(stock, x, hook, **options):
    if "_rf3opt_built" in vars(x) and x in CALL.fast and from_script(hook):
        _changed()
    return stock(x, hook, **options)


def _watch(stack: contextlib.ExitStack, glance: _Glance) -> None:
    """Until `stack` closes, notice changes that the user's hooks and layers make to the model."""
    from torch.nn import Module

    CALL.versions = {id(t): t._version for t in glance.tensors}
    CALL.glance, CALL.weights, CALL.harmless = glance, glance.weights, set()
    for name in "__setattr__", "register_forward_hook", "register_forward_pre_hook":
        new = _hooking if "hook" in name else _setting
        stack.enter_context(replaced(Module, name, Swaps._bound(new, vars(Module)[name])))


def _skips(layer) -> bool:
    """Like `CALL.skips`, but first look for weights that have changed during this call."""
    if CALL.custom and layer in CALL.fast:
        if id(layer) not in CALL.weights:
            weights = [*layer.parameters()]
            CALL.weights[id(layer)] = weights, sum(CALL.versions.get(id(t), t._version) for t in weights)
        weights, total = CALL.weights[id(layer)]
        if sum(map(operator.attrgetter("_version"), weights)) != total:  # Versions only ever go up.
            # A write may leave the values as they were, as reapplying a mask does.
            moved = [t for t in CALL.glance.tensors if t._version != CALL.versions[id(t)]]
            write = *map(id, moved), _core.load("changes").sums(moved)
            if write not in CALL.harmless and CALL.glance.written():
                _changed()
            CALL.harmless.add(write)
            CALL.versions, CALL.weights = {id(t): t._version for t in CALL.glance.tensors}, {}
    return CALL.skips(layer)


@contextlib.contextmanager
def _checked(root, sampler):
    import torch

    gradients = torch.is_grad_enabled()
    with _core.load("gates").wait_for(ONE_THREAD), contextlib.ExitStack() as stack:
        if torch.is_inference_mode_enabled():  # Cached data must be usable outside inference mode.
            stack.enter_context(torch.inference_mode(False))
            stack.enter_context(torch.set_grad_enabled(gradients))
        stack.callback(vars(CALL).clear)
        CALL.checked, (CALL.wary, CALL.fast) = True, (True, frozenset()) if FAILED else _look(root, sampler)
        if CALL.custom:
            _watch(stack, root._rf3opt_glance)
        if CALL.wary and not FAILED and _core.load("mem.torch_alloc").custom_allocator():
            as_stock("a custom CUDA allocator is in use, so the original code runs", f"{SLOWER} {BONDS}")
        elif CALL.wary and not FAILED:
            as_stock(
                "the model has been modified, has hooks, or is in training mode or a torch mode, so "
                "the original code runs it"
            )
        failed_before = bool(FAILED)
        try:
            yield
        except Exception:
            if FAILED and not failed_before:
                _fallback().undo()
            raise


@functools.cache
def _torch_calls() -> list:
    import torch

    text = "".join(
        file.read_text("utf-8")
        for top in ("rf3", "foundry")
        for file in Path(sys.modules[top].__path__[0], "model").rglob("[!.]*.py")
    )
    names = {*re.findall(r"(\w+)\(", text), "__add__", "__sub__", "__mul__", "__truediv__", "__getitem__"} - {
        "load",
        "save",
        "compile",
    }
    return [(owner, name) for owner in (torch, torch.Tensor, torch.linalg) for name in names.intersection(dir(owner))]


def _patched_torch():
    core, ours = _core.load("changes"), (__package__, "fpf_rf3_ln_rows")
    # torch_geometric and tensordict patch torch indexing and reshaping on import.
    harmless = *ours, "torch_geometric", "tensordict"
    return (
        core.patched_torch(*ours)
        or _UPSTREAM
        and any(core.foreign(getattr(*call), *harmless) for call in _torch_calls())
    )


def unmodified(layer) -> bool:
    """Return whether `layer` runs upstream's code only because the optimizations can't run."""
    if not (FAILED or _core.load("mem.torch_alloc").custom_allocator()):
        return False
    return (COMMAND and not any(_FOREIGN)) or not (
        _hooked(layer) or _special([*layer.modules()]) or _core.load("gates").torch_mode() or _patched_torch()
    )


def has_user_code(layer) -> bool:
    return any(x not in CALL.fast or _hooked(x) for x in layer.modules() if x is not layer)


def _fallback():
    return sys.modules[f"{__package__}.fallback"]  # It imports this module.


def checked(root, sampler=None):
    return contextlib.nullcontext() if CALL.checked else _checked(root, sampler)


@ENTRIES(MODEL, "RF3.__init__")
@ENTRIES(MODEL, "RF3WithConfidence.__init__")
def built(stock, self, *args, **kwargs):
    _forget()
    stock(self, *args, **kwargs)
    for x in self._modules.get("confidence_head", self).modules():  # Record each layer once, as upstream built it.
        vars(x)["_rf3opt_built"] = _settings(x)


@ENTRIES(MODEL, "RF3.forward")
@ENTRIES(MODEL, "RF3WithConfidence.forward")
def network(stock, self, input, *args, **kwargs):
    with checked(self, self.inference_sampler):
        if not (CALL.custom or CALL.wary):  # User code in the model may need to catch a script's time limit.
            stock = _core.load("lost").interruptible(stock)
        return stock(self, input, *args, **kwargs)


@ENTRIES(MODEL, "DiffusionModule.forward")
def part(stock, self, *args, **kwargs):
    return layer(stock, stock, self, *args, **kwargs)


@ENTRIES(LAYERS + "af3_auxiliary_heads", "ConfidenceHead.forward")
def head(stock, self, *args, **kwargs):
    import torch

    plain = CALL.checked and not _skips(self) and not self._forward_pre_hooks
    held = itertools.chain(
        args,
        kwargs.values(),
        (t for x in self.modules() for table in (vars(x), x._parameters, x._buffers) for t in table.values()),
    )
    with torch.set_grad_enabled(
        torch.is_grad_enabled() and (not plain or any(torch.is_tensor(t) and t.requires_grad for t in held))
    ):
        if not plain or torch.is_grad_enabled():
            confhoist.clear()
        return part(stock, self, *args, **kwargs)


@ENTRIES(MODEL, "SampleDiffusion.sample_diffusion_like_af3")
def sample(stock, self, *, diffusion_module, **given):
    import torch

    flags, usual = (
        sys.modules["rf3.graph_flags"],
        isinstance(diffusion_module, torch.nn.Module) and not torch.is_grad_enabled(),
    )
    with contextlib.ExitStack() as stack:
        if usual:
            stack.enter_context(checked(diffusion_module, self))
            # The sampler caches results for the denoiser's inputs, which these hooks could change.
            sees_inputs = diffusion_module._forward_pre_hooks or diffusion_module._forward_hooks_with_kwargs
            if sees_inputs or _skips(diffusion_module):
                stack.enter_context(replaced(CALL, "wary", True))
            elif diffusion_module._forward_hooks:  # CUDA graph replay would not call these hooks.
                stack.enter_context(replaced(flags, "CUDAGRAPH_MODE", "0"))
        if not usual or CALL.wary:
            # GRAPH_SAFE_OPS changes the input shapes of the atom pair layers, so disable it too.
            for name, value in dict(CUDAGRAPH_MODE="0", HOIST=False, GRAPH_SAFE_OPS=False).items():
                stack.enter_context(replaced(flags, name, value))
        alone = usual and not (CALL.repeatable or CALL.wary or _hooked(diffusion_module))
        rewind = alone and torch.cuda.is_initialized() and _fallback().rewinder()
        try:
            return stock(self, diffusion_module=diffusion_module, **given)
        except Exception as error:
            if not (rewind and _fallback().recovers(error, diffusion_module)):
                raise
        rewind()
        return sample(stock, self, diffusion_module=diffusion_module, **given)


@ENTRIES(MODEL, "RF3.trunk_forward_with_recycling")
def recycles(stock, self, *args, **kwargs):
    steps = stock(self, *args, **kwargs)

    def step():
        with checked(self):
            return next(steps, None)

    with contextlib.closing(steps):
        yield from iter(step, None)


def layer(upstream, fused, self, *args, **kwargs):
    if sys.modules["torch"].is_grad_enabled():
        return upstream(self, *args, **kwargs)
    with checked(self):
        if not _skips(self):
            try:
                return fused(self, *args, **kwargs)
            except Exception as error:
                if not _fallback().recovers(error, self):
                    raise
        with replaced(CALL, "wary", CALL.wary or _is_triangle(self)):
            return upstream(self, *args, **kwargs)


class _Triangles:
    def __init__(self, routed):
        self._real = routed

    def __getattr__(self, name):
        return getattr(
            sys.modules["cuequivariance_torch"] if CALL.wary or sys.modules["torch"].is_grad_enabled() else self._real,
            name,
        )


def _remember(_) -> None:
    _UPSTREAM.update(
        {
            kind: kind.forward
            for module, names in FUSED.items()
            for name in names
            if (kind := getattr(sys.modules.get(module), name, None))
        }
    )


def _install(_) -> None:
    from opt_core.gates import guard_captures

    guard_captures()
    ENTRIES.enable()
    # torch.compile cannot trace the optimizations.
    for kind in sys.modules[MODEL].RF3, sys.modules[MODEL].RF3WithConfidence:
        kind.forward = sys.modules["torch"].compiler.disable(kind.forward)
    for kind, upstream in _UPSTREAM.items():
        own = next(filter(_scripts, (kind.forward, upstream)), None)
        kind.forward = own or Swaps._bound(functools.partial(layer, upstream), kind.forward)
    attention = sys.modules[LAYERS + "attention"]
    if hasattr(attention, "cuet"):
        attention.cuet = _Triangles(attention.cuet)
    if norms := sys.modules.get("fpf_rf3_ln_rows"):
        norms.CALL = CALL
    if adapter := sys.modules.get("fpf_rf3_adapter"):
        adapter.SKIPS = _skips
    _patched_torch()  # The first call snapshots torch's functions to detect later patches.


def first_look(network) -> bool:
    """On a command's first call, return whether the user's code has reached the model, as by an import hook."""
    if not COMMAND or _FOREIGN:
        return False
    # The layers inside the model's main stages.
    below = [x for stage in network.children() for child in stage.children() for x in child.modules()]
    code = [*set(map(type, (*network.modules(), network.inference_sampler))), *_UPSTREAM.values()]
    code += [value for kind in set(map(type, below)) for value in vars(kind).values() if inspect.isfunction(value)]
    code += [vars(x)["forward"] for x in below if "forward" in vars(x)]
    code.append(getattr(network.inference_sampler, "_get_initial_structure", None))
    _FOREIGN.append(any(map(_hooked, below)) or any(map(from_script, code)))
    return _FOREIGN[0]


def _construct(n_gpu: int, stock, self, cfg, *args, **kwargs):
    """Check a command's model like a script's if its checkpoint names a trainer or network of the user's."""
    trainer = cfg.trainer._target_.startswith("rf3.trainers.rf3.")
    if not (trainer and cfg.model.net._target_.startswith(MODEL + ".")):
        _FOREIGN.append(True)
        if n_gpu > 1:
            return _construct_sharded(stock, self, cfg, *args, **kwargs)
        install_once()
    return stock(self, cfg, *args, **kwargs)


def _construct_sharded(stock, self, *args, **kwargs) -> None:
    """Build the model for several GPUs, and ask for one GPU if the user's classes change its main stages."""
    Swaps().install({"RF3.__init__": built, "RF3WithConfidence.__init__": built}, sys.modules[MODEL])
    stock(self, *args, **kwargs)
    networks = [x for x in self.trainer.state["model"].modules() if "recycler" in x._modules]
    for root in networks[-1:]:  # With averaged (EMA) weights there are two networks, and the last one predicts.
        layers = [x for name, x in root.named_modules() if name.partition(".")[0] in STAGES]
        steps = [getattr(root, name, None) for name in ("pre_recycle", "recycle", "trunk_forward_with_recycling")]
        hooked = any(map(_hooked, root.recycler.children()))
        if hooked or _special([root, *layers]) or any(map(from_script, steps)) or _own(root.inference_sampler):
            ask_for_one_gpu()
            raise RuntimeError("the checkpoint's classes change the model, so it must run on one GPU")
    warn_of_several_gpus()


def install_once() -> None:
    """Install the checks that let layers fall back to upstream's code."""
    if not ENTRIES.done:
        _install(None)


def before_levers(rep: dict, install_watch) -> None:
    install_watch(STRUCTURE, _remember, rep)


def after_levers(rep: dict, install_watch) -> None:
    if not COMMAND and rep["n_gpu"] == 1:
        install_watch(MODEL, _install, rep)
    elif not COMMAND:
        warn_of_several_gpus()
    else:
        swap = {"RF3InferenceEngine._construct_trainer": functools.partial(_construct, rep["n_gpu"])}
        install_watch("rf3.inference_engines.rf3", functools.partial(Swaps().install, swap), rep)


def warn_of_several_gpus() -> None:
    print(
        "[rosettafold3-opt] WARNING with several GPUs, your hooks and changes to the network may be ignored",
        file=sys.stderr,
    )

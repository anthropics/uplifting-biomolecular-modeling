# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Limit optimizations to inference on unmodified AtlasFold models.

Modified modules and calls that need gradients run upstream code.
"""

import collections.abc
import contextlib
import dataclasses
import functools
import gc
import hashlib
import inspect
import sys
import threading
import traceback
import weakref

import torch
from opt_core import lost
from opt_core.changes import foreign, patched_torch, sums
from opt_core.gates import guard_captures, torch_mode
from opt_core.mem.torch_alloc import custom_allocator
from opt_core.oom import is_oom

from . import TAG, stack
from .hooks import unwrap
from .hooks.diffusion import _finite
from .hooks.sampler_hoist import _MEMO_FLAG
from .source import PACKAGES, edited, edited_files, patched

ENTRIES = ("inference", "run_trunk")
PARTS = {"DiffusionHead": "sample", "LMStack": "forward", "PairStack": "forward", "PairformerStack": "forward"}
PINNED = """dd3ce0ff c9e48090 d4e3f720 e3b0c442 495cc0cf f596adc6 7c5ca322 4ca8056e 1519d481 8f1b33cb 68a5d3ec 021f8b4f 17f14c0a 1e0de86e cce94445 7289a3f3 b435d162 4e0c9a84
            636f00cb 6eb33606 afa12683 bdd13a6f f0514fb0 fc7877af c5b26376 fec3647a 5889759c 4fe9b12f 85509c0f cd8d85b4 f4ce02a1 76c085bc 0339b62d dca8aa48 73443ad1 a16f5543
            f1b26bb4 6df07488 ab82d35a""".split()
DRIVERS = (  # Files that run the model from the CLI. Edits to them may change the model between calls.
    "b961d809f9f19c6326e7d77992c5d0beb82c8d8c54b3a49f1791c1e3fa56b341",
    "atlasfold/runner*.py",
    "atlasfold/pretrained.py",
    "atlasfold/cli/*.py",
)
FILES = (
    "atlasfold/model/**/*.py",
    "atlasfold/utils/geometry/*.py",
    "atlaslm/**/*.py",
    "atlasfold/utils/torch_utils.py",
    "atlasfold/utils/checkpointing.py",
    "atlasfold/common/residue_constants.py",
)
# Expected hashes of the `_built` snapshots of `PARTS` modules.
BUILT = "51a30f50 5ea95747 7fbaf12e 8c9fea9c a2d29b09 a494c6f1 c9b34f5a".split()
SHARED = ("primitives", "misc", "geometry", "__init__", "torch", "checkpointing")
FREE = {"inference", "download_model_weights", "reset_parameters", "init_buffers", "_apply"}
ALWAYS_ON = ("LinearNoBias", "PairConditioning", "confidence_metrics")
LAYERS = ("Dropout", "Embedding", "GELU", "Identity", "LayerNorm", "Linear", "ReLU", "Sigmoid")
SETTINGS = {bool, int, float, tuple, torch.dtype, type(None)}
IDLE = {"training": False, "_forward_hooks": {}, "_forward_pre_hooks": {}}
LEFT = {"_afo_triatt_w", "_afo_kt_transition_w", "_opt_core_trimul", "forward", _MEMO_FLAG}


class _Call(threading.local):
    model, served = None, {}


_CALL, _PUT_AWAY = _Call(), weakref.WeakKeyDictionary()


@functools.cache
def _note(text: str, level: str = "WARNING:") -> None:
    print(f"[{TAG}] {level} {text}", file=sys.stderr, flush=True)


def _owners() -> list:
    files = [
        file
        for name, file in list(sys.modules.items())
        if name.startswith(("atlasfold.model.", "atlasfold.utils.geometry.", "atlasfold.utils.torch_utils", "atlaslm."))
    ]
    return files + [
        cls
        for file in files
        for cls in vars(file).values()
        if isinstance(cls, type)
        and (cls.__module__ == file.__name__ or any(hasattr(f, "__wrapped_stock__") for f in vars(cls).values()))
    ]


def _functions(owners: list) -> dict:
    return {
        (owner, name): f
        for owner in owners
        for name, f in vars(owner).items()
        if (callable(f) or name == "SIGMA_DATA") and (name[:2] != "__" or name == "__call__") and name not in FREE
    }


def _swapped(owners: list) -> set:
    return {
        (owner, name)
        for (owner, name), f in _functions(owners).items()
        if name[0] != "_" and (isinstance(f, functools.partial) or getattr(unwrap(f), "__name__", name) != name)
    }


def _inside(function) -> tuple:
    # Compare defaults by id, since a default may be a tensor.
    return (
        function.__code__,
        id(function.__defaults__),
        function.__defaults__,
        function.__kwdefaults__ and repr(function.__kwdefaults__),
    )


def _patched_library(names: set):
    """Return the name of a library function in `names` that has been replaced, if any."""
    for owner in torch, torch.Tensor, torch.linalg, *map(sys.modules.get, ("einops", "math")):
        for name in names & vars(owner).keys():
            # Ignore names that other libraries add to tensors, and those that two libraries wrap harmlessly.
            added = owner is torch.Tensor and not hasattr(torch._C.TensorBase, name)
            if not added and foreign(vars(owner)[name], *PACKAGES, "tensordict", "torch_geometric"):
                return f"{owner.__name__}.{name}"


def _is_stock(code) -> bool:
    return str(getattr(code, "__module__", "")).startswith(("atlasfold.", "atlaslm.", "torch.nn.modules."))


def _switched(lever, is_method: bool):
    stock = unwrap(lever)

    @functools.wraps(lever)
    def either(*args, **kwargs):
        if torch.compiler.is_dynamo_compiling():  # Optimizations can't be traced, so run upstream code.
            return stock(*args, **kwargs)
        if _CALL.model is None or torch.is_grad_enabled():
            # A direct call of the language model has no optimization to lose.
            if (_CALL.served or _CALL.served is _Call.served) and stock.__module__ != "atlaslm.layers.attention":
                _note(
                    "a layer runs the slower original AtlasFold code while gradients are enabled or when a "
                    "script calls it directly"
                )
        elif id(args[0]) in _CALL.served if is_method else _CALL.served:
            return lever(*args, **kwargs)
        return stock(*args, **kwargs)

    return either


def _kind(module) -> tuple:
    return (
        type(module),
        len(module._modules),
        module._parameters.get("bias") is None,
        tuple(getattr(module._parameters.get("weight"), "shape", ())),
    )


def _built(module, altered=()) -> tuple:
    if type(module) in altered:
        return False, {}, {}
    settings = {name: x for name, x in vars(module).items() if type(x) in SETTINGS}
    built = (
        _is_stock(type(module)) and _kind(module),
        settings | IDLE,
        {
            name: vars(part).get("_afo_built") or _built(part, altered)
            for name, part in module._modules.items()
            if part is not None
        },
    )
    if type(module).__name__ in PARTS:
        module._afo_built = built
    return built


def _as_built(module, built: tuple, methods: set, files, found: dict) -> bool:
    kind, settings, parts = built
    same = (
        _kind(module) == kind
        and type(module).__module__ not in files
        and settings.items() <= vars(module).items()
        and methods.isdisjoint(vars(module))
    )
    for name, part in module._modules.items():
        same &= part is not None and name in parts and _as_built(part, parts[name], methods, files, found)
    if same:
        found[id(module)] = vars(module)
    return same


def _can_check(part) -> bool:
    traced = (
        torch.compiler.is_compiling()
        or torch.jit.is_tracing()
        or torch._C._are_functorch_transforms_active()
        or torch._C._len_torch_dispatch_stack()
    )
    if (
        part.training
        or traced
        or not hasattr(part, "_afo_built")
        or (weight := next(part.parameters(), None)) is None
        or weight.is_meta
    ):
        return False
    other_autocast = torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16
    return not (weight.is_cuda and (other_autocast or torch.cuda.is_current_stream_capturing()))


def _wants_gradient(served: dict, args: tuple, kwargs: dict) -> bool:
    given = [vars(x) if dataclasses.is_dataclass(x) else x for x in (*args, *kwargs.values())]
    dicts = [x for x in given if isinstance(x, collections.abc.Mapping)] + [
        d for a in served.values() for d in (a, a["_parameters"], a["_buffers"])
    ]
    return torch.autograd.forward_ad._current_level >= 0 or any(
        isinstance(x, torch.Tensor) and x.requires_grad for x in given + [x for d in dicts for x in d.values()]
    )


def _stamp(model):
    """Return a fingerprint of the model, or None if it has meta or quantized tensors."""
    modules = list(model.modules())
    tensors = [t for m in modules for own in (m._parameters, m._buffers) if own for t in own.values() if t is not None]
    with torch.no_grad(), contextlib.suppress(RuntimeError):
        return [
            *[bool(m._forward_hooks or m._forward_pre_hooks) for m in modules],
            *[id(child) for m in modules if m._modules for child in m._modules.values()],
            *map(torch.Tensor.data_ptr, tensors),
            *[t.is_inference() or t._version for t in tensors],
            # Checksums catch writes that the version counter misses. Skip the language model's
            # large weights, which no optimization caches.
            sums(t for t in tensors if t.numel() < 2304**2),
        ]


def _empty_trimul() -> None:
    """Free the triangle multiplication's scratch buffers and cached weight copies."""
    if (native := sys.modules.get("opt_core.kernels.trimul.native")) and native._SHARED:
        torch.cuda.synchronize()
        with native._LOCK:
            for final in [f for cache in native._SHARED.values() for f in list(cache.finals.values())]:
                final.detach()  # Otherwise the cache stays alive as long as the weights.
            native._SHARED.clear()


@contextlib.contextmanager
def _lent(model, served: dict):
    """Attach cached state to the model only during a call.

    Removing it after each call keeps the model copyable.
    """
    (then, left), count = _PUT_AWAY.pop(model, (None, {})), sum(map(len, served.values()))
    # Drop state cached by directly called submodules whose weights have changed.
    for part, (its, copies) in list(_PUT_AWAY.items()) if left else ():
        if any(key in served for key, _ in copies) and _stamp(part) != its:
            _PUT_AWAY.pop(part, None)
            then = None
    if (now := left and lost.interruptible(_stamp)(model)) and now == then:
        for (key, name), thing in left.items():
            served.get(key, {})[name] = thing
    else:
        _empty_trimul()
    del left
    try:
        yield
    finally:
        left = count != sum(map(len, served.values())) and {
            (key, name): a.pop(name) for key, a in served.items() for name in a.keys() & LEFT
        }
        for other, (_, its) in list(_PUT_AWAY.items()) if left else ():
            if not its.keys().isdisjoint(left):
                _PUT_AWAY.pop(other, None)
    if left:
        _PUT_AWAY[model] = now or lost.interruptible(_stamp)(model), left


def _can_retry(error: Exception) -> bool:
    """Return whether `error` may be the optimizations' fault, and is neither the caller's nor about earlier folds."""
    *_, (frame, _) = traceback.walk_tb(error.__traceback__)
    home = frame.f_globals.get("__name__", "").partition(".")[0]
    inside = home in (*PACKAGES, "torch", "triton") or "/opt_core/" in frame.f_code.co_filename
    callers = lost.from_a_signal(error) or patched(type(error)) or isinstance(error, TimeoutError)
    return (inside or is_oom(error)) and not callers and getattr(error, "lever", "") != "graph_reuse"


def install(mode: str, facts: list) -> None:
    """Wrap model methods so that modified modules run upstream code.

    Call after installing all optimizations.
    """
    from atlasfold.model import AtlasFold, AtlasFold_Multimer
    from atlasfold.model.network.diffusion_head import DiffusionHead
    from atlaslm.model import AtlasLM

    guard_captures()
    owners, seen = _owners(), weakref.WeakKeyDictionary()
    edits, hooks = {name: f"{name} has been modified" for name in edited_files(PINNED, *FILES)}, torch.nn.modules.module
    beneath_levers = {
        cls.__module__: f"{cls.__name__}.inference is patched"
        for cls in (AtlasFold, AtlasFold_Multimer)
        if patched(cls.inference)
    }
    # Serialize calls per GPU in `exact` mode, which shares scratch buffers. Other modes share more
    # state, so they use one global lock.
    turns = collections.defaultdict(threading.RLock)
    streams = {}

    unedited = not edits and not edited(*DRIVERS)

    def is_fixed() -> bool:
        status = stack.status()
        # Check the runners on each call, since user code may patch them later.
        runners = (
            getattr(sys.modules.get("atlasfold." + m), c, object)
            for m, c in (("runner", "FoldingRunner"), ("runner_multimer", "MultimerFoldingRunner"))
        )
        return (
            unedited
            and not status.get("partial")
            and status.get("trigger", "").startswith(("cli", "worker"))
            and not any(patched(*vars(runner).values()) for runner in runners)
        )

    def unfit(model, fixed: bool):
        if (
            next(model.parameters()).is_cuda
            and "gpu" in stack.status()
            and stack.status()["gpu"]["cc"] != "%d.%d" % torch.cuda.get_device_capability(0)
        ):
            return (
                "the optimizations were set up for a different GPU model (set "
                "CUDA_VISIBLE_DEVICES before starting Python)"
            )
        if mode == "exact" and not next(model.parameters()).is_cuda:
            return "exact mode's optimizations match the original only on a GPU"
        # The allocator check is for `denoiser_graph`, which only `fast` mode uses.
        if mode == "fast" and custom_allocator():
            return "a custom CUDA allocator is in use"
        name = not fixed and (
            patched_torch(__package__)
            or _patched_library(called)
            or next((f.__qualname__ for f, then in insides.items() if _inside(f) != then), None)
        )
        return name and f"{name} is patched"

    def unchanged(model) -> dict:
        # If the model was built before the mode was enabled, compare it with a fresh one on the meta device.
        if not hasattr(model, "_afo_built"):
            with torch.device("meta"):
                lm = AtlasLM(model.lm.d_model, model.lm.n_heads, model.lm.n_layers)
                model._afo_built = (AtlasFold if isinstance(model, AtlasFold) else AtlasFold_Multimer)(
                    model.cfg, lm=lm
                )._afo_built
        why = (
            {
                getattr(owner, "__module__", owner.__name__): f"{owner.__name__}.{name} is patched"
                for (owner, name), f in _functions(owners).items()
                # Allow our timers.
                if known.get((owner, name)) != (getattr(f, "__wrapped__", f) if hasattr(f, "_afo_phase") else f)
            }
            | beneath_levers
            | edits
        )
        # Some optimizations check their own part of the sampler and may catch changes that the checks above miss.
        skipped = stack.status().get("levers_skipped", {})
        if any(
            lever != "output_overlap" and cause.startswith(("source:", "not_innermost:"))
            for lever, cause in skipped.items()
        ):
            why.setdefault(DiffusionHead.__module__, "the sampler's code is not the original")
        if hooks._global_forward_hooks or hooks._global_forward_pre_hooks:
            why["torch"] = "a global hook is set"
        if torch_mode(__package__):
            why["torch"] = "a TorchFunctionMode or TorchDispatchMode is active"
        # A script may patch a library and then call the kit's command.
        script = getattr(sys.modules["__main__"], "__file__", "")
        if reason := unfit(model, is_fixed() and script.endswith(("/atlasfold-opt", "atlasfold_opt/__main__.py"))):
            why["torch"] = reason
        found = {}
        if why:
            _note(
                f"{', '.join(why.values())}, so the model runs the slower original AtlasFold code"
                + ". The pair stacks and the sampler keep their optimizations if this does not affect them"
                * ("torch" not in why)
            )
            if (
                type(model).__name__ not in PARTS
                or any(word in file for file in why for word in SHARED)
                or not _as_built(model, model._afo_built, methods, why, found)
            ):
                found = {}
        elif not _as_built(model, model._afo_built, methods, why, found):
            names = [
                name for name, module in model.named_modules(prefix=type(model).__name__) if id(module) not in found
            ]
            _note(
                f"{names[-1]} and possibly other modules are modified, hooked or in training mode. Modules running "
                f"the slower original code: {len(names)}"
            )
        return found

    def served_of(model, fixed: bool) -> dict:
        served = seen.pop(model, None)
        if served is None or torch_mode(__package__) or unfit(model, fixed):
            served = unchanged(model)
        if fixed:  # Nothing changes the model during `run.sh pred`, so check it only once.
            seen[model] = served
        return served

    def or_original(call, model, *args, **kwargs):
        """Run a fold of an unmodified model, and repeat it with upstream code if it fails."""
        states = torch.get_rng_state(), torch.cuda.get_rng_state()
        try:
            return call(model, *args, **kwargs)
        except Exception as error:
            # For large inputs, upstream needs more memory than any mode does.
            large = (args[0] if args else kwargs["batch"])["aatype"].shape[-2] > 1024 if is_oom(error) else False
            if large or not _can_retry(error):
                raise
            cause = f"{type(error).__name__}: {str(error).partition('. ')[0]}"
        lost.as_off(f"[{TAG}]", mode, f"a batch failed, so it is folded again ({cause})", loses_fixes=False)
        # Free everything that the optimizations cache, and the failed call's GPU memory.
        for attributes in _CALL.served.values():
            for name in attributes.keys() & LEFT:
                del attributes[name]
        _CALL.served = {}
        _empty_trimul(), [f["keeper"].drop("failed") for f in facts if "keeper" in f]
        gc.collect(), torch.cuda.empty_cache()
        torch.set_rng_state(states[0]), torch.cuda.set_rng_state(states[1])
        if not _finite(out := call(model, *args, **kwargs)) and mode != "exact":
            raise FloatingPointError("the coordinates or confidences aren't finite, even with the original code")
        return out

    def guarded(beneath, name: str):
        is_part, stock = name not in ENTRIES, unwrap(beneath)

        def call(self, *args, **kwargs):
            # The optimized sampler's caches and CUDA graph would break a compiled layer.
            if name == "sample" and any(m._compiled_call_impl for m in self.modules()):
                _note("part of the sampler is compiled, so it runs the original AtlasFold code")
                return stock(self, *args, **kwargs)
            if id(self) in _CALL.served:
                return lost.interruptible(beneath)(self, *args, **kwargs)
            return (beneath if is_part else stock)(self, *args, **kwargs)

        @functools.wraps(beneath)
        def entry(self, *args, **kwargs):
            if torch.compiler.is_dynamo_compiling():
                return (stock if is_part else torch.compiler.disable(entry))(self, *args, **kwargs)
            if _CALL.model is self or (is_part and (_CALL.model is not None or not _can_check(self))):
                return call(self, *args, **kwargs)
            before, fixed = (_CALL.model, _CALL.served), is_fixed()
            weight = next(self.parameters())
            if (turn := turns[mode == "exact" and weight.device]).acquire(blocking=False):
                turn.release()
            else:
                _note(
                    "calls from multiple threads run one at a time, so a hook that waits for "
                    "another thread's call will hang"
                )
            # Switch to the weights' GPU, since kernels launch on the current device.
            with turn, torch.cuda.device_of(weight):
                if (
                    weight.is_cuda
                    and streams.setdefault(weight.device, stream := torch.cuda.current_stream()) != stream
                ):
                    torch.cuda.synchronize()  # A call on the previous stream may still use the scratch buffers.
                    streams[weight.device] = stream
                served = served_of(self, fixed)
                gradients = torch.is_grad_enabled() and (
                    name == "inference"
                    or id(self) not in served
                    or not _can_check(self)
                    or _wants_gradient(served, args, kwargs)
                )
                if served and not gradients and (is_part or torch.is_grad_enabled()):
                    _note(
                        "part of the model keeps its optimizations, so some patches to torch may not apply to it",
                        "NOTE",
                    )
                try:
                    _CALL.model, _CALL.served = self if served else None, served
                    with contextlib.nullcontext() if fixed or not served else _lent(
                        self, served
                    ), torch.set_grad_enabled(gradients):
                        whole = name == "inference" and id(self) in served and weight.is_cuda
                        out = or_original(call, self, *args, **kwargs) if whole else call(self, *args, **kwargs)
                    # Return distogram logits on the same device as `pae`, as upstream does.
                    if name == "inference" and served and not fixed:
                        out["distogram.logits"] = out["distogram.logits"].to(out["pae"].device)
                    # Detach so the output can be modified in place.
                    return (
                        out
                        if gradients == torch.is_grad_enabled()
                        else torch.utils._pytree.tree_map_only(torch.Tensor, torch.Tensor.detach, out)
                    )
                finally:
                    _CALL.model, _CALL.served = before

        return entry

    def recorded(build):
        @functools.wraps(build)
        def __init__(self, *args, **kwargs):
            build(self, *args, **kwargs)
            swapped = any(
                name in LAYERS if owner is torch.nn else name[0].isupper()
                for owner, name in _swapped([*owners, torch.nn])
            )
            # Ignore `torch.nn.Module.__init__`, which some libraries wrap.
            altered = {
                cls
                for cls in set(map(type, self.modules()))
                if swapped
                or patched(
                    *[build]
                    if cls is type(self)
                    else (vars(base).get("__init__") for base in cls.__mro__ if base is not torch.nn.Module)
                )
            }
            self._afo_built = _built(self, altered)
            for part in self.modules() if edits else ():
                if (
                    type(part).__name__ in PARTS
                    and hasattr(part, "_afo_built")
                    and hashlib.sha256(repr(part._afo_built).encode()).hexdigest()[:8] not in BUILT
                ):
                    del part._afo_built
                    _note(
                        f"the modified source builds {type(part).__name__} differently, so it runs "
                        "the slower original code"
                    )
            # If the language model was built before `install()`, let `unchanged()` rebuild `_afo_built`.
            if type(getattr(self, "lm", None)) is AtlasLM and not hasattr(self.lm, "_afo_built"):
                del self._afo_built

        return __init__

    def forgetting(change):
        def changed(model, name, *value):
            if name in vars(model).get("_modules", ()):  # Drop cached state so `del model.lm` frees memory.
                seen.pop(model, None), _PUT_AWAY.pop(model, None)
            return change(model, name, *value)

        return changed

    def moving(convert):
        def _apply(model, *args, **kwargs):
            was, out = model.device, convert(model, *args, **kwargs)
            if model.device != was:
                _PUT_AWAY.pop(model, None)
                if was.type == "cuda":
                    with turns[mode == "exact" and was], torch.cuda.device(was):
                        _empty_trimul(), [f["keeper"].drop("moved") for f in facts if "keeper" in f]
            return out

        return _apply

    # Wrap the sampler's optimizations in `checked`, which may retry sampling.
    for checked in (f["checked"] for f in facts if "checked" in f):
        DiffusionHead.sample = checked(DiffusionHead.sample)
    for (owner, name), f in _functions(owners).items():
        if unwrap(f) is not f and not owner.__name__.endswith(ALWAYS_ON):
            setattr(owner, name, f := _switched(f, isinstance(owner, type)))
        if PARTS.get(owner.__name__) == name:
            setattr(owner, name, guarded(f, name))
    AtlasLM.__init__ = recorded(AtlasLM.__init__)
    for cls in (AtlasFold, AtlasFold_Multimer):
        cls.__init__, cls.__setattr__, cls.__delattr__ = (
            recorded(cls.__init__),
            forgetting(cls.__setattr__),
            forgetting(cls.__delattr__),
        )
        cls._apply = moving(cls._apply)
        for name in ENTRIES:
            setattr(cls, name, guarded(getattr(cls, name), name))
    patched_torch(__package__)  # Record torch's functions now to detect later patches.
    known = {
        (owner, name): f
        for (owner, name), f in _functions(owners).items()
        if not patched(f)
        if not isinstance(owner, type)
        or (
            _is_stock(unwrap(f))
            and unwrap(f).__module__ not in edits
            and getattr(unwrap(f), "__globals__", {}).get("__name__") not in edits
        )
    }
    known = {key: known[key] for key in known.keys() - _swapped(owners)}
    plain = (
        inspect.unwrap(unwrap(f))
        for f in (*known.values(), *(vars(owner).get("__init__") for owner in owners))
        if inspect.isfunction(f)
    )
    insides = {f: _inside(f) for f in plain if inspect.isfunction(f) and _is_stock(f)}
    methods = {name for owner, name in known if isinstance(owner, type)}
    # Names that the model uses while folding. Some libraries wrap the methods that only move tensors.
    replaced = {inspect.unwrap(unwrap(f)) for f in known.values() if unwrap(f) is not f}
    called = {name for f in insides if f.__name__ == "forward" or f in replaced for name in f.__code__.co_names}
    called -= {"to", "cpu", "cuda"}

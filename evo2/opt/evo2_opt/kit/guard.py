# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fall back to upstream code for calls that the optimizations might get wrong.

The optimizations bypass some modules, compute no gradients, share their buffers and cache values
derived from the weights.
"""

import functools
import gc
import inspect
import itertools
import re
import sys
import threading
import traceback

import torch

from evo2_opt import without_secrets
from evo2_opt._interrupts import from_signal_handler
from evo2_opt._oom import is_oom
from evo2_opt.activation import warn_off
from evo2_opt.gen._chain import chain_next
from evo2_opt.gen.cudagraph import CacheFull
from evo2_opt.kit import base, graph, hooks, i32
from evo2_opt.kit.own_loop import ModelChanged, OwnLoop
from evo2_opt.kit.short_prompts import say_once
from evo2_opt.kit.untouched import Untouched

OUT_OF_MEMORY = "out_of_memory|the optimized call ran out of GPU memory"
FAILED = "failed|an optimized call failed"
# Errors whose only `evo2_opt` frames are in these modules are upstream's.
WRAPPERS = {"guard", "_chain", "own_loop", "pipelined", "specdec", "stock_faults"}
STATE = {"training", "t", "data_dtype"}  # Attributes that upstream itself changes at run time.
REPLACED = {"get_workspace"}  # Upstream replaces this whenever it builds a model.
CALLED_AS_IN_STOCK = re.compile(r"blocks\.\d+\.mlp.*|norm")  # Without FP8, hooks on these modules need no fallback.


def in_checked_call(model) -> bool:
    """Return True if this thread is in an optimized `Evo2.generate` or `Evo2.score_sequences`.

    Always True for the draft model.
    """
    return getattr(model, "_evo2_kit_caller", threading.get_ident()) == threading.get_ident()


def _settings(thing) -> set:
    if hasattr(thing, "fp8_meta"):  # Transformer Engine changes the other attributes itself.
        return {"forward", "use_fp8_input_projections", "fp8_recipe"}
    if isinstance(thing, torch.nn.Linear):
        return {"forward", "__class__"}
    methods = [name for name, value in vars(type(thing)).items() if callable(value) and not name.startswith("__")]
    return {"forward", "_linear_scaling_factor", *methods, *(name for name in vars(thing) if name[0] != "_")} - STATE


def _is_ours(value) -> bool:
    return callable(value) and getattr(value, "__globals__", {}).get("__name__", "").startswith("evo2_opt.")


def _without_the_kit(thing) -> dict:
    state = {
        name: value
        for name, value in vars(thing).items()
        if not (name.startswith(("_evo2_", "_hyenafuse", "_v40_w1")) or _is_ours(value))
    }
    if "_fp8_workspaces" in state:
        state["_fp8_workspaces"] = {}
    if table := state.get("_load_state_dict_post_hooks"):
        state["_load_state_dict_post_hooks"] = type(table)(item for item in table.items() if not _is_ours(item[1]))
    return state


def restore(things, before: dict):
    for thing in things:
        state = _without_the_kit(thing)
        vars(thing).clear()
        vars(thing).update(state)
    for thing, had in before.items():
        for name, own in had.items():
            if (now := vars(thing).get(name)) is not own and _is_ours(now):
                setattr(thing, name, own)


def _may_be_ours(error) -> bool:
    """Return whether falling back to upstream might help."""
    names = {frame.f_globals.get("__name__", "") for frame, _ in traceback.walk_tb(error.__traceback__)}
    return not isinstance(error, (CacheFull, i32.ShapeCeiling, TimeoutError)) and any(
        name.startswith("evo2_opt.") and name.rpartition(".")[2] not in WRAPPERS for name in names
    )


def _has_user_hooks(model) -> bool:
    """Return whether the model has hooks other than Evo2's own `return_embeddings` hooks.

    Evo2's own hooks can safely run twice.
    """
    found = [
        hook
        for _, m in hooks.hooked_modules(model)
        for hook in (*m._forward_hooks.values(), *m._forward_pre_hooks.values())
    ]
    return any(getattr(hook, "__module__", None) != "evo2.models" for hook in found)


def _in_torch_mode() -> bool:
    # Ignore `DeviceContext`, the mode for a default device, which changes no values.
    return bool(torch._C._len_torch_dispatch_stack()) or any(
        type(mode).__name__ != "DeviceContext" for mode in torch.overrides._get_current_function_mode_stack()
    )


class Guard:
    """Create only after the kit has finished changing the model."""

    def __init__(self, evo2, before: dict):
        model, inner = evo2.model, type(evo2.model).forward
        self.evo2, self.model, self.gate, self.manager = evo2, model, inner.gate, inner.manager
        self.lock, self.streams, self.short_of_memory = threading.RLock(), [], False
        self.side, self.uncompared = torch.cuda.Stream(model.norm.scale.device), False
        self.kept, self.lent, self.recording = {}, False, None
        self.failed = False
        self.gate.default, model._evo2_kit_caller = "stock", None

        @functools.wraps(inner)
        def forward(called, x, inference_params_dict=None, *args, **kwargs):
            with self.lock:
                before = self.gate.objection
                try:
                    if not in_checked_call(model):
                        # A graph capture may call the model again, but another shape needs other buffers.
                        if self.recording and self.recording != x.shape:
                            self.recording = None
                        plain = (
                            all(value is None for value in (*args, *kwargs.values()))
                            and len(args) <= 1
                            and kwargs.keys() <= {"padding_mask"}
                        )
                        replay = plain and (
                            graph.is_recorded(x)
                            if inference_params_dict is None
                            else self.loop.is_recorded(x, inference_params_dict)
                        )
                        self.gate.objection = self.objection(
                            called, inference_params_dict, compare_later=True, replay=replay
                        )
                        if self.gate.objection or inference_params_dict is None:
                            self.loop.forget()
                        else:
                            return self.loop.step(
                                functools.partial(inner, called), x, inference_params_dict, *args, **kwargs
                            )
                    if self.failed:
                        self.gate.objection = FAILED
                    call = functools.partial(inner, called, x, inference_params_dict, *args, **kwargs)
                    if not in_checked_call(model) and torch.cuda.is_current_stream_capturing():
                        self.recording = None if self.gate.objection else x.shape
                        return self.recorded_by_user(call)
                    if self.gate.objection or inference_params_dict is not None:
                        return call()
                    if _has_user_hooks(model):
                        return self.with_filter_retry(call)
                    return self.compared(lambda: self.with_retry(call, call))
                except ModelChanged:
                    pass
                finally:
                    self.gate.objection = before
                # The recorded graph was dropped, so this retry checks the model first.
                return forward(called, x, inference_params_dict, *args, **kwargs)

        # torch.compile cannot trace the kit's raw pointers and CUDA graphs.
        uncompiled = torch.compiler.disable(forward)
        type(model).forward = functools.wraps(inner)(lambda *args, **kwargs: uncompiled(*args, **kwargs))
        for name in "score_sequences", "generate":
            setattr(evo2, name, self.around(name, vars(evo2).get(name)))

        self.loop = OwnLoop(self)
        modules, generation = list(model.modules()), sys.modules["vortex.model.generation"]
        things = [*modules, *(m.engine for m in modules if hasattr(m, "engine"))]
        watched = [
            (thing, name)
            for thing in things
            for name in _settings(thing)
            if hasattr(thing, name) and (thing, name) != (model, "forward")
        ]
        watched += [(model.config, name) for name in ("interleave", "prefill_style", "use_fp8_input_projections")]
        for module, names in (
            (torch, "cat cos exp multinomial outer roll sin softmax sort sum topk where"),
            (torch.Tensor, "__add__ __matmul__ __mul__ __truediv__ argmax exp flip norm softmax sum"),
            (torch.nn.Embedding, "forward"),
            (torch.nn.Module, "__call__"),
            (torch.fft, "fft ifft irfft rfft"),
            (torch.nn.functional, "conv1d embedding gelu linear pad"),
        ):
            watched += [(module, name) for name in names.split()]
        split = len(set(model.block_idx_to_device.values())) > 1  # Only then is evo2.scoring bypassed.
        for thing, had in before.items():  # The functions that upstream's modules define or import.
            if not isinstance(thing, type) and (split or thing.__name__ != "evo2.scoring"):
                watched += [(thing, name) for name in had if inspect.isroutine(had[name]) and name not in REPLACED]
        self.things, self.names = zip(
            *watched,
            (generation, "sample"),
            (generation, "Generator"),
            (generation.Generator, "generate"),
            (torch.nn.Linear, "forward"),
            (type(model), "forward"),
            (base.HyenaCascade, "forward"),
            (base.HyenaCascade, "sequential_forward"),
        )
        self.modules, self.children = modules, [m._modules for m in modules]
        self.untouched = Untouched([m for m in modules if hasattr(m, "fp8_meta")])
        self.slots = list(
            zip(*((held, name) for m in modules for held in (m._parameters, m._buffers) for name in held))
        )
        self.built, self.layouts, self.forward = self._structure(), self._layouts(), model.forward
        classes = {type(thing) for thing in things if type(thing).__module__.startswith("vortex.")}
        methods = [
            f
            for cls in classes
            for name, f in before.get(cls, vars(cls)).items()
            if callable(f) and not name.startswith("__")
        ]
        self.patched = any(
            not getattr(getattr(f, "__func__", f), "__globals__", {})
            .get("__name__", "")
            .startswith(("vortex.", "evo2_opt."))
            for f in (*base._ORIGINALS.values(), *methods)
        )
        bypassed = torch.fft.irfft, torch.fft.rfft, torch.nn.functional.conv1d, torch.nn.functional.linear
        self.patched |= not all(map(inspect.isbuiltin, bypassed))
        self._note_weights()
        self.untouched.since_last_asked()  # Call now, while only the model and the kit hold the weights.
        hooks.hooked_modules(model)  # Call now, to list the modules before any is swapped out.
        for thing in evo2, *modules:  # Copies drop the kit's functions, which are bound to the original.
            if len(_without_the_kit(thing)) < len(vars(thing)) or getattr(thing, "_load_state_dict_post_hooks", None):
                vars(thing)["__getstate__"] = lambda thing=thing: _without_the_kit(thing)

    def remove(self, before: dict):
        with self.lock:
            for stream in self.streams:
                stream.synchronize()
            self.manager.release(full=True)
            holders = [module for name, module in list(sys.modules.items()) if name.startswith("evo2_opt.")]
            holders += [dict(vars(module)) for module in self.modules]
            restore([self.evo2, *self.modules], before)
            if self.lent:
                # A user's CUDA graph still reads buffers in `holders`. The default argument keeps them alive as
                # long as the model, and copies of the model leave them out.
                vars(self.model)["__getstate__"] = lambda holders=holders: _without_the_kit(self.model)
            # Set to None so an optimized forward that a user still holds keeps running the checks.
            self.forward = self.model._evo2_kit_caller = None

    def _structure(self) -> list:
        return [
            *map(getattr, self.things, self.names, itertools.repeat(None)),
            *itertools.chain(*map(dict.values, self.children)),
        ]

    def _weights(self) -> list:
        return [w for w in map(dict.get, *self.slots) if w is not None]

    def _layouts(self) -> list:
        return [(type(w), w.dtype, w.device, w.shape, w.stride()) for w in self._weights()]

    def _addresses(self) -> list:
        # Building another model replaces `get_workspace`, so a change in it invalidates the caches.
        workspace = getattr(sys.modules.get("transformer_engine.pytorch.module.linear"), "get_workspace", None)
        return [workspace, *((w.data_ptr(), w.requires_grad) for w in self._weights())]

    def _values(self, with_sums: bool = True) -> list:
        return [
            torch.cat(
                [p for p in parts if p.dim() == 1]
                + [p.sum(1).view(torch.int16) for p in parts if with_sums and p.dim() == 2]
            )
            for parts in self.sampled.values()
        ]

    def _note_weights(self):
        """Sample the values of the weights that the caches depend on."""
        self.sampled = {}
        for block in self.model.blocks:
            if hasattr(block, "filter"):
                w = block.projections.weight.detach()
                parts = [w[0], w[:, 0], *(p.detach().flatten() for p in block.filter.parameters())]
                self.sampled.setdefault(w.device, []).extend(part.view(torch.int16) for part in parts)
                if self.model.config.get("use_fp8_input_projections"):
                    self.sampled[w.device].append(w.view(torch.int64))
        self.addresses, self.values = self._addresses(), self._values()

    def objection(self, called, cache=None, compare_later=False, replay=False):
        """Return why this call must run upstream code, or None.

        Drops the caches if the weights have changed.
        """
        model, self.uncompared = self.model, False
        if called is not model:
            return "other_model|only the model most recently loaded with Evo2() is optimized"
        if self.lent and not (self.recording and torch.cuda.is_current_stream_capturing()):
            self.recording = None
            return "own_graph|your CUDA graph is using the optimizations' buffers"
        if self.failed:
            return FAILED
        if self.short_of_memory or (cache and self.loop.too_large and self.loop.too_large() is cache["mha"]):
            return OUT_OF_MEMORY
        if cache is not None and (hooks.hooked_modules(model) or torch.cuda.is_current_stream_capturing()):
            return "own_generation|generation is not optimized with hooks, or while you record a CUDA graph"
        # With FP8, gradient mode also changes Transformer Engine's scales.
        if torch.is_grad_enabled() and (
            cache is not None
            or model.config.get("use_fp8_input_projections")
            or hooks.hooked_modules(model)
            or any(w.requires_grad for w in self._weights())
        ):
            return "autograd|gradients are on; use torch.no_grad() unless you need them"
        if torch.is_autocast_enabled() or _in_torch_mode():
            return "torch_mode|autocast, a TorchFunctionMode or a TorchDispatchMode is active"
        if torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
            return "global_hook|a global module hook is registered"
        if torch.cuda.get_allocator_backend() != "native":
            return "allocator|the optimizations require PyTorch's default memory allocator"
        if self.patched:
            return "edited_upstream|vortex's model code or a PyTorch function was patched"
        hooked = [name for name, _ in hooks.hooked_modules(model)]
        # A replay runs no module code, so the structure can be checked while it is under way.
        self.replay = (
            replay
            and not hooked
            and len(self.sampled) == 1
            and not torch.cuda.is_current_stream_capturing()
            and self._addresses() == self.addresses
        )
        if not self.replay and self._structure() != self.built:
            return "changed_model|a module, method or setting was changed after the model was loaded"
        if hooked and (
            model.config.get("use_fp8_input_projections") or not all(map(CALLED_AS_IN_STOCK.fullmatch, hooked))
        ):
            return (
                f"hooks|{len(hooked)} module(s) have forward hooks (e.g., from "
                f"return_embeddings), including {hooked[:4]}"
            )
        if torch.cuda.is_current_stream_capturing():
            return say_once(
                "WARNING: A CUDA graph that you record around the model is valid only until the weights change, or "
                "the model is deleted. Later calls will use the original code. After changing the weights, call "
                "the model once before recording again."
            )
        if (streams := [torch.cuda.current_stream(device) for device in self.sampled]) != self.streams:
            for stream in self.streams:  # The last call may still be using the kit's buffers.
                stream.synchronize()
            self.streams = streams
        compare_later = compare_later and not hooked and len(self.sampled) == 1
        if (not self.replay and self._addresses() != self.addresses) or (not compare_later and self._values_changed()):
            if self._layouts() != self.layouts:
                return "changed_model|a weight's type, shape or device was changed after the model was loaded"
            self.drop_caches()
            self._note_weights()
        elif compare_later:
            self.uncompared = True
            self.side.wait_stream(streams[0])
        return None

    def _values_changed(self) -> bool:
        values = self._values(with_sums=not self.untouched.since_last_asked())
        return not all(torch.equal(now, then[: len(now)]) for now, then in zip(values, self.values))

    def compared(self, call):
        """Make the call, compare the weights while the GPU runs it, and repeat it if they changed."""
        out = call()
        if self.uncompared:
            self.uncompared = False
            if self.replay and self._structure() != self.built:
                self.streams[0].synchronize()
                self.drop_caches()
                raise ModelChanged
            with torch.cuda.stream(self.side):
                changed = self._values_changed()
            if changed:
                del out
                self.streams[0].synchronize()
                self.drop_caches()
                self._note_weights()
                out = call()
        return out

    def recorded_by_user(self, call):
        """Run a call inside the user's CUDA graph capture.

        Keep the graph's rotary tables alive, and undo any rebuild, since rebuilt tables hold no
        values until replay.
        """
        tables = [
            (m, m._cos_cached, m._sin_cached, m._seq_len_cached) for m in self.modules if hasattr(m, "_cos_cached")
        ]
        self.kept.update({id(cos): (cos, sin) for _, cos, sin, _ in tables})
        if not self.gate.objection:  # The user's graph reads the optimizations' buffers, so never free or reuse them.
            self.lent, self.manager.release = True, lambda full=False: None
        try:
            return call()
        finally:
            for m, *before in tables:
                m._cos_cached, m._sin_cached, m._seq_len_cached = before

    def recover(self):
        """Drop whatever a failed call may have left half built."""
        for m in self.modules:  # A failed CUDA graph capture can leave rotary tables unfilled.
            if hasattr(m, "_cos_cached"):
                m._cos_cached = None
        if runner := getattr(self.model, "_evo2_gen_cudagraph", None):
            runner._drop_graphs()
            for seg in runner.segs:
                seg.pool = seg.sentinel = None
        self.drop_caches()

    def with_filter_retry(self, call):
        """Run a hooked call, which can't be repeated. Only its filters, which have no hooks, are retried."""
        short = False

        def forward(module, *args, **kwargs):
            nonlocal short
            run = functools.partial(type(module).parallel_forward, module, *args, **kwargs)
            if not short:
                try:
                    return run()
                except torch.cuda.OutOfMemoryError:
                    short = True
                self.manager.release(full=True)
            with self.gate.passthrough(OUT_OF_MEMORY):
                return run()

        filters = [block.filter for block in self.model.blocks if hasattr(block, "filter")]
        try:
            for module in filters:
                vars(module)["parallel_forward"] = functools.partial(forward, module)
            return call()
        finally:
            for module in filters:
                vars(module).pop("parallel_forward", None)

    def with_retry(self, optimized, original):
        """Call `optimized`, then `original` if the optimized code fails or runs out of memory.

        If `original` succeeds after a failure other than running out of memory, later calls also
        use the original code.
        """
        random_states = {device: torch.cuda.get_rng_state(device) for device in self.sampled}
        try:
            return optimized()
        except Exception as e:
            cause = e.__cause__ or e
            try:
                if from_signal_handler(cause):
                    self.recover()
                    raise
                if hasattr(cause, "_evo2_kit_retried") or not (is_oom(e) or _may_be_ours(cause)):
                    raise
                failure = None if is_oom(e) else f"{type(cause).__name__}: {without_secrets(str(cause))[:300]}"
            finally:
                del cause  # The exception's traceback holds the failed call's tensors.
        gc.collect()  # Free tensors that the failed call's exception may still reference.
        for device, state in random_states.items():
            torch.cuda.synchronize(device)
            torch.cuda.set_rng_state(state, device)
        self.recover()
        before, self.gate.objection, self.short_of_memory = (
            self.gate.objection,
            FAILED if failure else OUT_OF_MEMORY,
            True,
        )
        try:
            self.failed = bool(failure)
            out = original()
        except Exception as e:
            e._evo2_kit_retried = True
            if failure:
                print(
                    f"[evo2-opt] The optimized call failed ({failure}), and so did the original code.",
                    file=sys.stderr,
                    flush=True,
                )
            raise
        finally:
            self.gate.objection, self.short_of_memory, self.failed = before, False, False
        if failure:
            self.failed = True
            warn_off(f"an optimized call failed ({failure})")
        return out

    def checked(self, call, *args, **kwargs):
        """Run a call that passed `objection` and runs no user code."""
        try:
            self.model._evo2_kit_caller = threading.get_ident()
            with self.gate.using("kit"):
                return call(*args, **kwargs)
        finally:
            self.model._evo2_kit_caller = None

    def drop_caches(self):
        self.loop.forget()
        self.manager.release(full=True)
        self.manager.reset()
        for ctx in getattr(self.model, "_hyenafuse_ctx", {}).values():
            ctx.__init__(ctx.filt, ctx.kind, ctx.block_c, ctx.num_warps)

    def around(self, name: str, optimized):
        """Wrap the Evo2 method `name` so its forward passes are checked once."""
        evo2, model = self.evo2, self.model

        @functools.wraps(getattr(evo2, name))
        def whole_call(*args, **kwargs):
            if (owner := self.owner()) is None:  # The user's own object, whose class they may have changed.
                owner = evo2
            elif owner is not evo2:
                object.__setattr__(evo2, "__class__", type(owner))
                object.__setattr__(evo2, "__dict__", vars(owner))
            original = getattr(type(owner), name)
            with self.lock, torch.no_grad():
                self.loop.forget()
                as_built = (
                    evo2.model is model
                    and model.forward == self.forward
                    and getattr(original, "__module__", None) == "evo2.models"
                )
                if as_built and not hooks.hooked_modules(model) and not self.objection(model):
                    return self.with_retry(
                        lambda: self.checked(chain_next, evo2, optimized, *args, attr=name, **kwargs),
                        lambda: original(evo2, *args, **kwargs),
                    )
            return original(owner, *args, **kwargs)

        return whole_call

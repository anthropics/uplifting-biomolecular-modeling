# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Run optimized forward passes on a shadow copy of a GPNStarModel that shares its weights."""

import contextlib
import copy
import functools
import gc
import operator
import threading

import gpn.star.model as upstream
import numpy as np
import torch
from gpn.star.model import FIRETimeBias, GPNStarColCrossAttention, GPNStarForMaskedLM, GPNStarModel
from torch import nn
from torch.utils._device import DeviceContext

from . import edits, gradients
from ._upstream import model_edited, replaced
from .accel.patches import core_model
from .report import fallback, note, warning

CHANGED = "the model changed during the call"
FAILED = "the optimizations failed"
# Not all of Exception, since a caller's signal handler may raise its own, such as TimeoutError.
_ERRORS = RuntimeError, ArithmeticError, AttributeError, ImportError, LookupError, TypeError, ValueError
_stock_forward = GPNStarModel.forward
_CHECKED_IN = 3  # Number of forwards that check a new batch shape.
_LOCKS = {}  # One lock per GPU, so one call at a time uses the shadows.


def _children(model):
    return model.target_embedding, model.source_embedding, model.encoder


def _parts(module, *parents):
    children = (child for child in module.children() if child not in parents)
    return [module, *(part for child in children for part in _parts(child, module, *parents))]


def _copy(module, weight):
    new = copy.copy(module)
    nn.Module.__init__(new)
    new._parameters.update((name, p if p is None else weight(p)) for name, p in module._parameters.items())
    new._modules.update(
        (name, child if child is None else _copy(child, weight)) for name, child in module._modules.items()
    )
    return new


def copy_model(model, weight):
    new = GPNStarModel.__new__(GPNStarModel)
    nn.Module.__init__(new)
    new.config, new.phylo_info, new.compute_clade_means = (
        model.config,
        copy.copy(model.phylo_info),
        model.compute_clade_means,
    )
    vars(new.phylo_info).update(
        {name: value.clone() for name, value in vars(model.phylo_info).items() if torch.is_tensor(value)}
    )
    new.target_embedding, new.source_embedding, new.encoder = (_copy(child, weight) for child in _children(model))
    return new.eval()


_METHODS = (
    "__call__",
    "_call_impl",
    "__getattr__",
    "forward",
    "feed_forward_chunk",
    "transpose_for_scores",
    "apply_rotary_position_embeddings",
)
_FUNCTIONS = (
    "math.sqrt apply_chunking_to_forward F.dropout F.embedding F.gelu F.layer_norm F.linear F.one_hot "
    "F.scaled_dot_product_attention F.silu nn.functional.softmax torch.embedding torch.layer_norm torch.log "
    "torch.matmul torch.stack Tensor.__add__ Tensor.__mul__ Tensor.softmax"
).split()
_look_up, _own_functions = operator.attrgetter(*_FUNCTIONS), ()


def _is_own(function) -> bool:
    return issubclass(type(function), (type(len), type(str.join))) or not replaced(function)


def _replaced_function():
    global _own_functions
    try:
        functions = _look_up(upstream)
    except AttributeError:
        return "a name in gpn.star.model"
    if functions != _own_functions:
        for name, function in zip(_FUNCTIONS, functions):
            if not (_is_own(function) and function.__name__ == name.split(".")[-1]):
                return name
        _own_functions = functions


def _is_stock(module, config) -> bool:
    cls, own = type(module), vars(module)
    return (
        cls.__module__.startswith(("gpn.", "transformers.", "torch.nn.modules."))
        and not replaced(*(getattr(cls, name) for name in _METHODS if hasattr(cls, name)))
        and all(_is_own(own[name]) for name in own.keys() & {"act", "intermediate_act_fn"} if callable(own[name]))
        and own.get("max_norm") is None
        and not any(callable(value) and hasattr(cls, name) for name, value in own.items())
        and ("dropout" not in module._modules or type(module.dropout) in (nn.Dropout, nn.Identity))
        and not own.get("chunk_size_feed_forward")
        and (
            cls is not GPNStarColCrossAttention
            or all(type(m) is nn.Linear and m.bias is not None for m in (module.key, module.value))
        )
        and (
            "all_head_size" not in own
            or (own["num_attention_heads"], own["all_head_size"])
            == (config.num_attention_heads // 2, config.hidden_size // 2)
        )
    )


def _is_plain(tensor) -> bool:
    return type(tensor) is nn.Parameter and tensor.is_contiguous() and tensor.data_ptr() % 16 == 0


def intercepted(*inputs):
    if name := _replaced_function():
        return f"{name} has been replaced"
    modes = [mode for mode in torch.overrides._get_current_function_mode_stack() if type(mode) is not DeviceContext]
    if modes or torch._C._len_torch_dispatch_stack():
        return "a PyTorch function or dispatch mode is active"
    if torch.autograd.forward_ad._current_level >= 0 or torch._C._are_functorch_transforms_active():
        return "forward-mode differentiation or a torch.func transform is active"
    if any(torch.is_tensor(t) and type(t) is not torch.Tensor for t in inputs):
        return "an input is a subclass of torch.Tensor. Pass plain tensors for full speed"


def _settings():
    """Return the global settings that can change a PyTorch operation's result."""
    cuda, matmul = torch.backends.cuda, torch.backends.cuda.matmul
    autocast = torch.is_autocast_enabled() and (
        torch.get_autocast_dtype("cuda"),
        cuda.fp16_bf16_reduction_math_sdp_allowed(),
        matmul.allow_fp16_accumulation,
        matmul.allow_fp16_reduced_precision_reduction,
        matmul.allow_bf16_reduced_precision_reduction,
    )
    return (
        getattr(matmul, "fp32_precision", None) or matmul.allow_tf32,
        cuda.preferred_blas_library(),
        autocast,
        intercepted(),
    )


class Shadows:
    def __init__(self, model):
        self.by_settings, self.served, self.snapshot = {}, {}, None
        self.parts = parts = [m for child in _children(model) for m in _parts(child)]
        self.class_attributes = {(type(m), name) for m in parts for name in (*_METHODS, *m._modules, *m._parameters)}
        self.hooks = [hooks for m in parts for hooks in (m._forward_hooks, m._forward_pre_hooks)]
        self.backward_hooks = [hooks for m in parts for hooks in (m._backward_hooks, m._backward_pre_hooks)]
        self.tables = [table for m in parts for table in (vars(m), m._modules, m._parameters, m._buffers) if table]
        self.copies = list(map(dict, self.tables))
        self.slots = [
            (table, name, value)
            for table, kept in zip(self.tables, self.copies)
            for name, value in kept.items()
            if torch.is_tensor(value)
        ]
        tensors = [tensor for _, _, tensor in self.slots]
        self.weights = [t for t in tensors if type(t) is nn.Parameter]
        # Include nn.GELU, since the model calls gelu indirectly.
        self.classes = frozenset([GPNStarModel, nn.GELU, *map(type, parts)])
        self.code, self.facts = self.code_now(), self.facts_now(model)
        if model_edited():
            self.why_not = "gpn's model code differs from the supported commit"
        elif replaced(_stock_forward, model.compute_clade_means) or not all(_is_stock(m, model.config) for m in parts):
            self.why_not = (
                "the model has been customized (a module, method or activation was replaced; heads or a bias "
                "were removed; or chunk_size_feed_forward or max_norm is set)"
            )
        elif any(
            hasattr(f, "__wrapped__")
            for f in (_stock_forward, type(model.source_embedding).forward, GPNStarColCrossAttention.forward)
        ):
            self.why_not = "a forward method that the optimizations replace has a decorator"
        elif self.facts[0]:
            self.why_not = self.facts[0]
        elif any(m in child.modules() for m in parts for child in m.children()):
            self.why_not = "a module contains one of its parents as a submodule"
        elif any(m.training for m in parts):
            self.why_not = "all or part of the model is in training mode. Call model.eval() for full speed"
        elif not all(t.is_cuda and t.device == tensors[0].device for t in tensors):
            self.why_not = "the model is not entirely on one GPU"
        elif torch.cuda.get_allocator_backend() == "pluggable":
            self.why_not = (
                "PyTorch's GPU allocator has been replaced (by RMM, for example). Use the default "
                "allocator for full speed"
            )
        elif not all(map(_is_plain, tensors)):
            self.why_not = (
                "a module has a tensor that is not a contiguous, aligned nn.Parameter. For full speed, keep such "
                "tensors outside the model or reload the model"
            )
        else:
            self.why_not, self.device = None, tensors[0].device
            # FIRETimeBias outputs are cached, so watch these modules' parameters for changes.
            self.watched = [
                p.detach().view(-1).view(torch.int16)
                for m in parts
                if isinstance(m, FIRETimeBias)
                for p in m.parameters()
            ]
            self.checked_on = [
                p for m in parts if type(m) is GPNStarColCrossAttention for p in m.parameters() if p.dim() == 2
            ]
            self.bits, self.stream = torch.cat(self.watched).cpu(), torch.cuda.current_stream(self.device)

    def __reduce__(self):
        return bool, ()

    def __del__(self):
        """Break reference cycles in the shadow models so their GPU memory is freed now."""
        for module in [module for shadow in self.by_settings.values() for module in shadow.modules()]:
            vars(module).clear()

    def code_now(self):
        return [getattr(cls, name, ...) for cls, name in self.class_attributes]

    def facts_now(self, model):
        tree = model.phylo_info
        return [
            edits.why_not(self.classes),
            edits.changes,
            *_children(model),
            model.compute_clade_means,
            *map(type, self.parts),
            *self.code_now(),
            *map(torch.Tensor.data_ptr, self.weights),
            *map(torch.Tensor.numel, self.weights),
            *map(list, tree.clade_dict.values()),
            tree.phylo_dist_pairwise[0].tolist(),
            tree.in_clade_phylo_dist.tolist(),
            tree.clade_labels.tolist(),
        ]

    def match(self, model) -> bool:
        try:  # Compare tensors by identity first, so `==` never reads a replaced one.
            return (
                all(table.get(name) is tensor for table, name, tensor in self.slots)
                and self.tables == self.copies
                and self.facts == self.facts_now(model)
            )
        except (RuntimeError, ValueError):
            return False

    def check_model(self, model, bits):
        if not (torch.equal(bits, self.bits) and self.match(model)):
            return CHANGED
        if any(self.hooks):
            return "one of the model's submodules has a forward hook"

    def cannot_check(self):
        if self.checked_on and not torch.stack([weight.any() for weight in self.checked_on]).all():
            return (
                "a column attention weight (query, key or value) is all zeros, so a new batch shape cannot be "
                "verified. Run three batches of that shape before zeroing the weight in place"
            )

    def needs_gradients(self) -> bool:
        return torch.is_grad_enabled() and any(p.requires_grad for p in self.weights)

    def check_call(
        self, model, /, input_ids=None, source_ids=None, target_species=None, output_hidden_states=False, **more
    ):
        if nn.modules.module._global_forward_hooks or nn.modules.module._global_forward_pre_hooks:
            return "a global forward hook is registered"
        distances = model.phylo_info.phylo_dist_pairwise, model.phylo_info.in_clade_phylo_dist
        if torch.is_grad_enabled() and (
            any(self.backward_hooks)
            or any(t.requires_grad for t in distances)
            or (self.needs_gradients() and (output_hidden_states or more or not gradients.can_wait(model)))
        ):
            return "gradients are enabled. Use torch.no_grad() if you do not need them"
        if torch.jit.is_tracing() or torch.cuda.is_current_stream_capturing():
            return "the model is being traced or captured in a CUDA graph"
        if not (
            all(
                torch.is_tensor(t) and t.device == self.device and t.dim() == 3 and t.numel()
                for t in (input_ids, source_ids)
            )
            and input_ids.shape == (*source_ids.shape[:2], 1)
        ):
            return "the optimizations require one target sequence and one alignment per window, on the model's GPU"

    def shadow(self, model, settings):
        if settings not in self.by_settings:
            with torch.cuda.device(self.device), torch.inference_mode(False):
                new = copy_model(model, lambda p: nn.Parameter(p.detach(), False))
                new._is_shadow = True
                _add_levers(new)
            self.by_settings[settings] = new
        return self.by_settings[settings]

    @contextlib.contextmanager
    def turn(self):
        with _LOCKS.setdefault(self.device, threading.RLock()), torch.cuda.device(self.device.index), torch.no_grad():
            stream = torch.cuda.current_stream(self.device.index)
            if stream != self.stream:  # The last call may still be using the CUDA graphs' buffers.
                stream.wait_stream(self.stream)
                self.stream = stream
            yield stream

    def run(self, model, inputs):
        """Run the shadow and return (output, fallback reason or None)."""
        if why := self.why_not or self.check_call(model, **inputs):
            return None, why if self.match(model) else CHANGED
        settings, shape = _settings(), inputs["source_ids"].shape
        same_code = all(map(operator.is_, self.code, self.code_now()))
        # Key on argument names too, so a new set of arguments is checked again.
        served = self.served.get(kind := (settings, shape, *inputs), 0)
        if (any(self.hooks) or not same_code or served < _CHECKED_IN) and (
            why := self.check_model(model, torch.cat(self.watched).cpu())
        ):
            return None, why
        if served < _CHECKED_IN and (why := self.cannot_check()):
            return None, why
        if isinstance(species := inputs.get("target_species"), (np.ndarray, torch.Tensor)):
            inputs["target_species"] = torch.as_tensor(species, device=self.device)
            if inputs["target_species"].dtype not in (torch.int64, torch.int32):
                return None, "target_species is not of type int64 or int32"
        with self.turn() as stream:
            bits, arrived = torch.cat(self.watched).to("cpu", non_blocking=True), stream.record_event()

            def check():
                if not verdict:
                    arrived.synchronize()
                    verdict.append(self.check_model(model, bits))
                return verdict[0]

            shadow, verdict = None, []
            try:
                shadow = self.shadow(model, settings)
                shadow._exact_state.before_wait = check
                out = shadow(**inputs)
            except _ERRORS as e:
                if isinstance(e, ValueError) and species is not None and torch.as_tensor(species).any():
                    return None, "target_species is not 0"
                return None, f"{FAILED} ({type(e).__name__}: {e})"
            finally:
                if shadow is not None:
                    shadow._exact_state.before_wait = None
        why = check()
        self.served[kind] = 0 if why else served + 1
        if not why and self.needs_gradients():
            note(
                "the optimizations also apply outside torch.no_grad(). Gradients from the first backward pass may "
                "differ from the original, mostly by rounding. Later calls give the original gradients."
            )
            self.snapshot = self.snapshot or gradients.Snapshot(model)
            self.snapshot.attach(out, inputs)
        return out, why


def _drop(model) -> None:
    shadows = vars(model).pop("_shadows", None)
    if shadows and shadows.by_settings:
        shadows.stream.synchronize()


def _drop_if_changed(model) -> None:
    if (shadows := vars(model).get("_shadows")) and not shadows.match(model):
        _drop(model)


def _shadows(model) -> Shadows:
    shadows = vars(model)["_shadows"] = vars(model).get("_shadows") or Shadows(model)
    return shadows


_DEFAULTS = {"output_attentions": False, "return_dict": True}


def _forward(model, *args, **kwargs):
    inputs = dict(**dict(zip(("input_ids", "source_ids", "target_species", "output_attentions"), args)), **kwargs)
    if vars(model).get("_is_replica"):
        why = "the batch is split across several GPUs. Set CUDA_VISIBLE_DEVICES to one GPU, or launch with torchrun"
    elif not (why := intercepted(*inputs.values())):
        inputs = {
            name: value for name, value in inputs.items() if name not in _DEFAULTS or value is not _DEFAULTS[name]
        }
        out, why = _shadows(model).run(model, inputs)
        if why is CHANGED:
            _drop(model)
            out, why = _shadows(model).run(model, inputs)
            if not why:
                fallback(
                    "constcache",
                    "the model has changed. After each change, the next few forward passes recheck the optimizations "
                    "and rebuild cached values and CUDA graphs",
                )
        if not why:
            return out
        if why.startswith(FAILED):
            warning(f"{why}. Switching to the original code, without the speedup.")
            _drop(model)
            gc.collect()
            torch.cuda.empty_cache()
            out = _stock_forward(model, *args, **kwargs)
            _shadows(model).why_not = "an optimization failed earlier"
            return out
    fallback("all", f"using the original forward pass because {why}")
    return _stock_forward(model, *args, **kwargs)


def _switch(stock, ours):
    ours = torch.compiler.disable(ours)

    @functools.wraps(stock)
    def forward(self, *args, **kwargs):
        return (ours if self._gpnstar_opt else stock)(self, *args, **kwargs)

    return forward


def _apply(model, *args, **kwargs):
    super(GPNStarModel, model)._apply(*args, **kwargs)
    _drop_if_changed(model)
    return model


def attach(model, add_levers) -> None:
    global _add_levers, _stock_forward
    if not hasattr(GPNStarModel, "_gpnstar_opt"):
        _add_levers, _stock_forward, GPNStarModel._apply = add_levers, GPNStarModel.forward, _apply
        for cls, ours in ((GPNStarModel, _forward), (GPNStarForMaskedLM, GPNStarForMaskedLM.forward)):
            cls._gpnstar_opt, cls.forward = False, _switch(cls.forward, ours)
    core = core_model(model)
    model._gpnstar_opt = core._gpnstar_opt = True
    if replaced(core.forward):
        fallback(
            "all", "the model has a custom forward method, so only its calls to GPNStarModel.forward are optimized"
        )


def of(model):
    core = core_model(model)
    if not (hasattr(GPNStarModel, "_gpnstar_opt") and getattr(core, "_gpnstar_opt", False)):
        return model
    _drop_if_changed(core)
    shadows = _shadows(core)
    return model if shadows.why_not else shadows.shadow(core, _settings())

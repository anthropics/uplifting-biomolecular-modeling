# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Checks on whether the kit can replace a call to upstream Enformer.

The trunk's Python code must be unmodified because the kit's kernels and CUDA graphs bypass it.

The `*_refusal` functions return the reason the kit cannot be used, or None.
"""

from __future__ import annotations

import functools
import math
import operator
import re
import sys
import types
from collections import OrderedDict
from itertools import chain

import einops.layers.torch
import torch
from einops.layers.torch import Rearrange
from enformer_pytorch import modeling_enformer as upstream
from torch import nn
from torch.utils._device import DeviceContext

from . import sha256_file

# True if modeling_enformer.py matches enformer-pytorch 0.8.12.
IS_ORIGINAL_FILE = sha256_file(upstream.__file__) == "a64eb976f809167adef51cfe90e032e9d0d99be9695a34732de9504034b3ab3c"
UPSTREAM_LAYERS = (
    upstream.Residual,
    upstream.GELU,
    upstream.AttentionPool,
    upstream.Attention,
    upstream.TargetLengthCrop,
)
MODAL_LAYERS = nn.Dropout, nn.BatchNorm1d, nn.SyncBatchNorm  # Layers whose behavior changes in training mode.
LIBRARY_LAYERS = *MODAL_LAYERS, nn.Sequential, nn.Conv1d, nn.Conv2d, nn.LayerNorm, nn.Linear, nn.ReLU, Rearrange
HOOKS = "_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"
WEIGHT_NAME = re.compile(r"((\d+|fn|to_(q|k|v|out|rel_k|attn_logits))\.)+(weight|bias|rel_(content|pos)_bias)")
INERT = {bool, int, dict, set, OrderedDict, type(None)}
# Functions that the trunk calls, checked because the kit would bypass a patched version.
CALLED = [
    (owner, name)
    for owner, names in (
        (nn.functional, "batch_norm conv1d conv2d dropout layer_norm linear pad relu"),
        (
            torch,
            (
                "amax arange batch_norm cat einsum exp layer_norm lgamma linspace log relu rsqrt sigmoid "
                "sign xlogy zeros zeros_like"
            ),
        ),
        (torch.Tensor, "__add__ __getitem__ __mul__ __rmul__ abs masked_fill permute reshape softmax sum"),
        (torch.Tensor, "__gt__ __pow__ __rpow__ __rtruediv__ __sub__ __truediv__ reciprocal to"),
        (torch, "pow"),
        (torch._VF, "dropout einsum"),
        (torch._C._nn, "pad"),
        (math, "log"),
        (einops.layers.torch, "apply_for_scriptable_torch"),
        (upstream, "einsum rearrange"),
        (nn.Conv1d, "_conv_forward"),
        (nn.Conv2d, "_conv_forward"),
        *((layer, "__call__ _call_impl") for layer in (nn.Module, *UPSTREAM_LAYERS, *LIBRARY_LAYERS)),
    )
    for name in names.split()
]
# The ATen operators behind those functions, checked for overrides made in C++.
OPERATORS = """
    _convolution _softmax abs add.Tensor addmm amax arange.start batch_norm bmm cat constant_pad_nd conv1d conv2d
    convolution cudnn_batch_norm cudnn_convolution div.Tensor dropout einsum exp gt.Tensor layer_norm lgamma linear
    linspace log masked_fill.Scalar matmul mm mul.Tensor native_batch_norm native_layer_norm pad pow.Scalar
    pow.Tensor_Scalar reciprocal relu sigmoid sign softmax.int sub.Tensor sum.dim_IntList xlogy.Tensor
    _to_copy _unsafe_view clone permute reshape slice.Tensor t unsqueeze view zeros zeros_like
    add_.Tensor clamp_min copy_ fill_.Scalar masked_fill_.Scalar
""".split()
GPU_KEYS = r"\w*CUDA|Autograd|ADInplaceOrView|BackendSelect|Composite\w+"
_originals = []  # Functions last verified as original.
_first_seen = {}
_last_refused = [""]  # Name of the layer that last failed a check.


def code_refusal(forward) -> str | None:
    positional = [f for name, f in vars(upstream).copy().items() if name.startswith(("get_positional", "gamma_pdf"))]
    functions = [
        forward,
        *positional,
        upstream.relative_shift,
        *map(vars(upstream).get, ("exists", "always")),
        *(getattr(layer, "forward", None) for layer in UPSTREAM_LAYERS),
    ]
    if not (
        IS_ORIGINAL_FILE
        and (upstream.torch, upstream.F, upstream.math) == (torch, nn.functional, math)
        and all(_is_from(f, upstream) for f in functions)
        and all(_is_from(c.forward, sys.modules[c.__module__]) for c in LIBRARY_LAYERS)
    ):
        return "uses modified code (in modeling_enformer.py or a layer's forward method)"
    return (
        "has requires_grad set on TF_GAMMAS"
        if getattr(vars(upstream).get("TF_GAMMAS"), "requires_grad", False)
        else None
    )


def checkpointing_refusal(model) -> str | None:
    if model.use_checkpointing:  # With checkpointing on, upstream calls these modules instead of `_trunk`.
        parts = [model.stem, model.conv_tower, model.transformer, model.crop_final, model.final_pointwise]
        if not _is_from(model.trunk_checkpointed, upstream) or parts != [
            m for m in getattr(model, "_trunk", ()) if type(m) is not Rearrange
        ]:
            return "has use_checkpointing=True and a modified trunk"
    return None


def tracing_refusal() -> str | None:
    if (
        torch.jit.is_tracing()
        or torch.cuda.is_current_stream_capturing()
        or torch._C._len_torch_dispatch_stack()
        or torch._C._are_functorch_transforms_active()
        or torch.autograd.forward_ad._current_level >= 0
        or any(type(mode) is not DeviceContext for mode in torch.overrides._get_current_function_mode_stack())
    ):
        return (
            "is being traced, transformed, captured in a CUDA graph or run under a torch mode such as FlopCounterMode"
        )
    return None


def context_refusal() -> str | None:
    if why := tracing_refusal():
        return why
    if torch.is_autocast_enabled():
        return "is called under autocast"
    if not torch.backends.cudnn.enabled:
        return "is called with cuDNN disabled"
    return patch_refusal()


def patch_refusal() -> str | None:
    if any(getattr(nn.modules.module, "_global" + hooks) for hooks in HOOKS):
        return "is called with a hook registered on all modules"
    return function_refusal()


@functools.lru_cache(2)
def _overridden(*_) -> str | None:
    """Return an aten operator the user overrode for the GPU, or None."""
    for name in OPERATORS:
        kernels = torch._C._dispatch_dump("aten::" + name)
        for place in re.findall(rf"^(?:{GPU_KEYS})(?:\[alias])?: (.*?) :: ", kernels, re.M):
            if not re.search("/aten/src/ATen/|/torch/csrc/|/torch/_native/", place):  # Torch's own source folders.
                return "aten::" + name
    for name, key in re.findall(
        rf"^aten/(.+)/({GPU_KEYS}|)$",
        "\n".join(torch.library._impls),
        re.M,
    ):
        # Skip torch's own overrides, which come from torch/_native.
        if not re.search(f"^{key}: .*torch/_native/", torch._C._dispatch_dump("aten::" + name), re.M):
            return "aten::" + name
    return None


def function_refusal() -> str | None:
    # The arguments are cache keys. Torch already overrides bmm, so another override won't show in `_impls`.
    loaded = len(sys.modules), len(torch.ops.loaded_libraries)
    if name := _overridden(frozenset(torch.library._impls), torch._C._dispatch_dump("aten::bmm"), loaded):
        return f"is called with a replaced function ({name})"
    functions = [getattr(owner, name, None) for owner, name in CALLED]
    functions += [f.__code__ for f in functions if type(f) is types.FunctionType]
    if not (_originals and all(map(operator.is_, functions, _originals))):
        for f, (owner, name) in zip(functions, CALLED):
            if not _is_original(f, name):
                return f"is called with a replaced function ({owner.__name__}.{name})"
        _originals[:] = functions
    return None


def input_refusal(x, device) -> str | None:
    return (
        None
        if _is_plain(x, device) and x.ndim == 3 and x.numel()
        else f"got an input that is empty or is not a batch of float32 sequences on {device}"
    )


def layer_refusal(m) -> str | None:
    if any(getattr(m, hooks) for hooks in HOOKS):
        return f"has a hook in its trunk (on {type(m).__name__})"
    if type(m) not in UPSTREAM_LAYERS + LIBRARY_LAYERS or any(
        callable(v) or torch.is_tensor(v) for v in vars(m).values() if type(v) not in INERT
    ):
        return f"has a replaced, modified or compiled layer in its trunk ({type(m).__name__})"
    if type(m) is upstream.AttentionPool and [
        getattr(m.pool_fn, name, None) for name in ("pattern", "axes_lengths")
    ] + [m.pool_size] != ["b d (n p) -> b d n p", {"p": 2}, 2]:
        return "has a modified AttentionPool"
    if type(m) is nn.Conv1d and m.padding_mode != "zeros":
        return "has a convolution that doesn't pad with zeros"
    # The kit's kernels expect a contiguous bias with one value per output channel.
    if (
        type(m) is nn.Conv1d
        and m.bias is not None
        and not (m.bias.shape == m.weight.shape[:1] and m.bias.is_contiguous())
    ):
        return "has a convolution whose bias is not a contiguous vector"
    if type(m) is nn.BatchNorm1d and any(t is None for t in (m.weight, m.bias, m.running_mean, m.running_var)):
        return "has a BatchNorm that is missing its weight, bias or running statistics"
    return f"has a layer in training mode ({type(m).__name__})" if m.training and type(m) in MODAL_LAYERS else None


def parts_refusal(m, device) -> str | None:
    for name, layer in m.named_modules():
        if why := layer_refusal(layer):
            _last_refused[0] = name
            return why
    return (
        None
        if all(_is_plain(t, device) for t in _weights(m))
        else f"has weights that are not float32 tensors on {device}"
    )


def known_refusal(trunk) -> str | None:
    """Recheck only the layer that most recently failed a check."""
    try:
        return layer_refusal(trunk.get_submodule(_last_refused[0]))
    except AttributeError:
        return None


def trunk_refusal(trunk, device) -> str | None:
    return parts_refusal(trunk, device) or (
        None
        if type(trunk) is nn.Sequential and len(trunk) > 2
        else "has a stem or conv tower that differs from the original architecture"
    )


def basis_key() -> tuple:
    """Return the global state that upstream's positional features depend on."""
    try:
        table = upstream.TF_GAMMAS.float().numpy(force=True).tobytes()
    except AttributeError:
        table = None
    except (RuntimeError, TypeError):
        table = upstream.TF_GAMMAS.is_meta or upstream.TF_GAMMAS.tolist()
    return torch.get_default_dtype(), table


class Snapshot:
    """Snapshot of a trunk's layers, settings, hooks and weight storage."""

    def __init__(self, trunk):
        self.trunk, self.layers, self.weights = trunk, list(trunk.modules()), _weights(trunk)
        inner = [getattr(m, name) for m in self.layers for name in ("_modules", "_parameters", "_buffers", *HOOKS)]
        self.views, self.empty = (
            [d.values() for d in (*map(vars, self.layers), *inner) if d],
            [d for d in inner if not d],
        )
        self.then, self.places = self._now(), self._places()
        # The kit caches values derived from these.
        self.cached = [
            t for name, t in trunk.state_dict().items() if "to_rel_k" in name or name.endswith("running_var")
        ]
        self.has_other_weights = not all(WEIGHT_NAME.fullmatch(name) for name, _ in trunk.named_parameters())
        self.values, self.copy = self._values(), None

    def _values(self):
        return torch.cat([t.flatten() for t in self.cached]).view(torch.int32)

    def _now(self) -> list:
        # Include upstream's public globals, which affect the cached positional features.
        return [
            *chain.from_iterable(self.views),
            any(self.empty),
            basis_key(),
            *map(type, self.layers),
            *[(t.data_ptr(), t.dtype, t.shape, t.stride()) for t in self.weights],
            *[v for name, v in vars(upstream).items() if name[0] != "_"],
        ]

    def _places(self) -> list:
        return [any(self.empty), *map(torch.Tensor.data_ptr, self.weights), *[t.nbytes for t in self.weights]]

    def in_place(self) -> bool:
        """Return whether no hook was added and no weight has moved.

        If so, the kit can run without reading freed memory.
        """
        return _gives(self._places, self.places)

    def start_check(self):
        """Return a function that reports whether the trunk is unchanged.

        That function waits for GPU work queued before this call, but not for later work.
        """
        same = (self._values() == self.values).all().to("cpu", non_blocking=True)
        copied = torch.cuda.current_stream().record_event()

        def holds() -> bool:
            unchanged = _gives(self._now, self.then)
            copied.synchronize()
            return unchanged and bool(same)

        return holds


def _gives(function, expected) -> bool:
    try:
        return function() == expected
    except (RuntimeError, ValueError):  # The comparison can raise if a tensor or array was replaced.
        return False


def _is_from(function, module) -> bool:
    function = function.__func__ if type(function) is types.MethodType else function
    if type(function) is not types.FunctionType or function.__code__.co_filename != module.__file__:
        return False
    # Detects a function redefined by reloading an edited file.
    version = function.__code__, repr(function.__defaults__)
    return _first_seen.setdefault((module, function.__qualname__), version) == version


def _is_original(f, name: str) -> bool:
    # Check attributes that functools.wraps does not copy, so wrapped replacements are detected.
    if type(f) is types.FunctionType:
        if f.__globals__ is vars(sys.modules["enformer_opt._runtime"]):
            return (name, f.__code__.co_name) == ("__call__", "call_gelu")  # The kit's own wrapper.
        if f.__globals__ is vars(torch._tensor) and name in ("__pow__", "__rpow__", "__rtruediv__"):
            name = "wrapped"  # Torch wraps these itself.
        return (
            f.__globals__.get("__name__", "").split(".")[0] in ("torch", "einops")
            and f.__code__.co_name in (name, "_wrapped_call_impl")
            and f.__code__.co_filename == f.__globals__.get("__file__")
        )
    return (
        type(f) in (types.BuiltinFunctionType, types.MethodDescriptorType, types.WrapperDescriptorType)
        and f.__name__ == name
    )


def _is_plain(t, device) -> bool:
    # Lazily negated tensors and ZeroTensors do not store their values in memory.
    return (
        type(t) in (torch.Tensor, nn.Parameter)
        and t.layout == torch.strided
        and t.dtype == torch.float32
        and t.device == device
        and not t.is_neg()
        and not t._is_zerotensor()
    )


def _weights(trunk) -> list:
    return [
        *trunk.parameters(),
        *(t for name, t in trunk.named_buffers() if t.is_floating_point() or name.endswith("running_var")),
    ]

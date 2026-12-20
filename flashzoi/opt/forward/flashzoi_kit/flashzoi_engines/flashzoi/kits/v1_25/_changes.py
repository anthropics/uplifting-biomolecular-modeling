# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Detect models and calls where the kit could give different results from upstream."""

import contextlib
import functools
import gc
import sys
import threading
import types

import torch
from torch import nn
from torch.utils._device import DeviceContext

LOCK = threading.RLock()
LAYERS = (
    "conv_dna", "res_tower", "unet1", "_max_pool", "horizontal_conv1", "horizontal_conv0", "transformer",
    "upsampling_unet1", "separable1", "upsampling_unet0", "separable0", "crop", "final_joined_convs", "final_softplus",
)
CACHED = {"calls", "positions", "_seq_len_cached", "_cos_cached", "_sin_cached"}  # Attributes that a call itself sets.
NOT_COMPARED = {
    "training",
    "out_channels",
    "p",
    "inplace",
    "momentum",
}  # Attributes that don't affect output in eval mode.
PLAIN = (nn.Parameter, torch.Tensor)
BUILT_FROM = {
    "torch.nn": "BatchNorm1d Conv1d Dropout GELU Identity LayerNorm Linear MaxPool1d ReLU Sequential Softplus Upsample",
    "flash_attn.modules.mha": "FlashCrossAttention MHA RotaryEmbedding",
    "borzoi_pytorch.pytorch_borzoi_model": (
        "Attention Borzoi ConvBlock ConvDna FlashAttention Residual TargetLengthCrop"
    ),
}
CALLED = [
    (owner, name)
    for owner, names in (
        (
            "torch.nn.functional",
            (
                "batch_norm conv1d conv2d dropout gelu interpolate layer_norm linear max_pool1d "
                "max_pool2d pad relu softplus"
            ),
        ),
        ("torch", "batch_norm layer_norm max_pool1d relu"),
        (torch.Tensor, "__add__ __iadd__ __mul__ contiguous float permute softmax transpose view"),
        (nn.Module, "_call_impl"),
        (nn.LayerNorm, "forward"),
        (torch._VF, "dropout"),
        (nn.Conv1d, "_conv_forward"),
        (torch._C._nn, "upsample_nearest1d"),
        *(
            (layer, "__call__")
            for layer in (
                nn.BatchNorm1d, nn.Conv1d, nn.Dropout, nn.GELU, nn.LayerNorm, nn.Linear, nn.MaxPool1d, nn.ReLU,
                nn.Softplus, nn.Upsample,
            )
        ),
        ("flash_attn.modules.mha", "flash_attn_kvpacked_func rearrange"),
        ("flash_attn.layers.rotary", "apply_rotary apply_rotary_emb_func apply_rotary_emb_kv_"),
        (
            "borzoi_pytorch.pytorch_borzoi_transformer",
            "einsum fast_relative_shift get_positional_embed get_positional_features_central_mask rearrange",
        ),
    )
    for name in names.split()
]
ATTENTION = "flash_attn.flash_attn_interface flash_attn.layers.rotary flash_attn.ops.triton.rotary flash_attn_2_cuda"
DEFINED_AS = {"__call__": "_wrapped_call_impl", "apply_rotary_emb_func": "apply_rotary_emb"}


def _home(method) -> str:
    function = method.__func__ if type(method) is types.MethodType else method
    return function.__globals__.get("__name__", "") if type(function) is types.FunctionType else ""


def is_original_method(method) -> bool:
    return _home(method).startswith(("torch.nn.", "flash_attn.", "borzoi_pytorch."))


def has_original_method(module, name: str) -> bool:
    method = bound = getattr(module, name, None)
    while _home(method) == "flashzoi_opt.stack":
        method = getattr(method, "__wrapped__", None)
    return is_original_method(method) and getattr(bound, "__self__", None) is module


def _is_original(function, name: str) -> bool:
    if type(function) is types.FunctionType:
        return (
            function.__globals__.get("__name__", "").startswith(("torch.", "einops.", "flash_attn.", "borzoi_pytorch."))
            and function.__name__ in (name, DEFINED_AS.get(name))
            and _is_original(getattr(function, "__wrapped__", None), name)
        )
    return (
        function is None
        or type(function) in (types.BuiltinFunctionType, types.MethodDescriptorType, types.WrapperDescriptorType)
        and function.__name__ == name
    )


def intercepted() -> str | None:
    modes = [mode for mode in torch.overrides._get_current_function_mode_stack() if type(mode) is not DeviceContext]
    if modes or torch._C._len_torch_dispatch_stack():
        return "a torch function mode or dispatch mode is active"
    if torch._C._are_functorch_transforms_active() or torch.autograd.forward_ad._current_level >= 0:
        return "a torch.func transform or forward-mode differentiation is active"
    for owner, name in CALLED:
        if not _is_original(getattr(sys.modules.get(owner, owner), name, None), name):
            return f"a replacement of {getattr(owner, '__name__', owner)}.{name} is active"
    if "apply" in vars(getattr(sys.modules.get("flash_attn.flash_attn_interface"), "FlashAttnKVPackedFunc", object)):
        return "a replacement of FlashAttnKVPackedFunc.apply is active"
    return None


def hooked(module) -> bool:
    return any(
        (
            module._forward_hooks,
            module._forward_pre_hooks,
            nn.modules.module._global_forward_hooks,
            nn.modules.module._global_forward_pre_hooks,
        )
    )


def _replaced_class() -> str | None:
    """Return a message naming a replaced class that Borzoi is built from, or None.

    Comparing against a freshly built model can't detect this, since it builds the same replaced class.
    """
    for owner, names in BUILT_FROM.items():
        for name in names.split():
            kind = getattr(sys.modules.get(owner), name, None)
            if kind and not (getattr(kind, "__name__", None) == name and _is_original(kind.__init__, "__init__")):
                return f"{owner}.{name} or its __init__ has been replaced"
    return None


@functools.cache
def _original_model(depth: int, flashed: bool):
    from borzoi_pytorch import Borzoi

    with torch.device("meta"), torch.inference_mode(False):
        return Borzoi.from_hparams(depth=depth, flashed=flashed, enable_human_head=False).float().eval()


def _tensors(module) -> dict:
    return dict([*module._parameters.items(), *module._buffers.items()])


def _fits(t, want, device) -> bool:
    if t is None or want is None:
        return t is want
    return type(t) in PLAIN and (t.shape, t.dtype, t.device) == (want.shape, want.dtype, device) and t.is_contiguous()


def _differences(module, want, name: str, device):
    if (
        type(module) is not type(want)
        or list(module._modules) != list(want._modules)
        or not has_original_method(module, "forward")
    ):
        yield f"{name} differs from the original layer in borzoi-pytorch"
        return
    if hooked(module):
        yield f"{name} has a forward hook"
    if module.training and not isinstance(module, (nn.Sequential, nn.Conv1d, nn.Linear)):
        yield f"{name} is in training mode"
    for key, value in vars(want).items():
        if not key.startswith("_") and key not in NOT_COMPARED | CACHED and getattr(module, key, None) != value:
            yield f"{name}.{key} is not {value!r}"
    for key, t in _tensors(want).items():
        # Also reject a plain attribute that shadows a registered tensor.
        if key in vars(module) or not _fits(_tensors(module).get(key), t, device):
            yield f"{name}.{key} has an unexpected shape, type, layout or device"
    for key, child in module._modules.items():
        yield from _differences(child, want._modules[key], f"{name}.{key}", device)


class _Anything:
    def __eq__(self, other):
        return True


def overridden(model) -> str | None:
    for name in ("forward", "get_embs_after_crop"):
        if not has_original_method(model, name):
            return f"{name} is overridden or wrapped"
    return None


def unusual_model(model) -> str | None:
    if why := overridden(model) or _replaced_class():
        return why
    original, device = _original_model(len(model.transformer._modules) or 1, model.flashed), model.device
    for name in LAYERS:
        for why in _differences(model._modules.get(name), original._modules[name], "model." + name, device):
            return why
    return None


def unusual_call(model, x) -> str | None:
    if model.training or torch.is_grad_enabled() and getattr(x, "requires_grad", False):
        return "the model is in training mode or its input requires gradients"
    if torch.is_grad_enabled() and getattr(nn.parallel.DistributedDataParallel, "_active_ddp_module", None) is not None:
        if any(p.requires_grad for p in model.parameters()):
            return "the call records gradients under DistributedDataParallel"
    if why := intercepted():
        return why
    if torch.jit.is_tracing():
        return "the call is being traced"
    if not torch.backends.cudnn.enabled:
        return "cuDNN is disabled"
    if not (torch.get_autocast_dtype("cuda") == torch.float16 if torch.is_autocast_enabled() else model.flashed):
        return "the call is not under float16 autocast"
    if (device := model.device).index != torch.cuda.current_device():
        return "the model is not on the current GPU"
    if "human_head" not in model._modules:
        return "the model has no human head"
    for name in ("human_head", "mouse_head"):
        if (head := model._modules.get(name)) is not None:
            want = _original_head(len(head.weight) if type(head) is nn.Conv1d else 1)
            for why in _differences(head, want, "model." + name, device):
                return why
    return None


@functools.cache
def _original_head(tracks: int):
    return nn.Conv1d(1920, tracks, 1, device="meta", dtype=torch.float32)


def leave(model, why: str) -> None:
    """Switch a model to the original code permanently.

    Attaching the kit mid-training would change the model's weights.
    """
    print(f"[flashzoi-opt] WARNING: {why}, so the original, slower code runs this model from now on.", flush=True)
    clone_tables(model)
    model._flashzoi_original = True


def refuse_stale_ddp(weights) -> None:
    """Block backward for DDP-wrapped weights, since casting drops DDP's hooks."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return

    def refuse(grad):
        raise RuntimeError(
            "This model ran an optimized call after DistributedDataParallel wrapped it. Train it with FLASHZOI_OPT=off."
        )

    wrapped = {
        id(p)
        for o in gc.get_objects()
        if issubclass(type(o), nn.parallel.DistributedDataParallel)
        for p in o.parameters()
    }
    for p in weights:
        if id(p) in wrapped and p.requires_grad:
            p.register_hook(refuse)


def clone_tables(model) -> None:
    """Clone tensor attributes created in inference mode so autograd can use them."""
    with torch.inference_mode(False), untransformed():
        for module in model.modules():
            vars(module).update(
                {k: t.clone() for k, t in vars(module).items() if torch.is_tensor(t) and t.is_inference()}
            )


@contextlib.contextmanager
def untransformed():
    """Keep the caller's torch modes and transforms from acting on the kit's own bookkeeping."""
    with torch._C.DisableTorchFunction(), torch._C._DisableFuncTorch(), torch.utils._python_dispatch._disable_current_modes():
        yield


@torch.compiler.disable
def attach_or_leave(model, x, attach, why_aside) -> None:
    """On a model's first call, attach the kit or fall back to the original code."""
    with LOCK:
        if not vars(model).keys() & {"_flashzoi_kit_runner", "_flashzoi_original"}:
            why = overridden(model) if why_aside(model) else unusual_call(model, x) or unusual_model(model)
            leave(model, why) if why else attach()


class Watch:
    """Detect changes to an attached model's layers, hooks and float16 weights.

    In-place edits through `.data` go undetected.
    """

    def __init__(self, model):
        self.model = model
        self.modules = list({m for name in LAYERS for m in model._modules[name].modules()})
        self.classes = list({type(m) for m in (model, *self.modules)})
        self.tensors = [t for m in self.modules for t in _tensors(m).values() if type(t) in PLAIN]
        # Keep the original weight storage alive if the caller replaces `.data`, since a replay may still read it.
        self.held = [t.data for t in self.tensors]
        self.versioned = []
        for t in self.tensors:
            with contextlib.suppress(RuntimeError):  # Tensors made in inference mode have no version.
                self.versioned += [t] * (t.dtype == torch.float16 and t._version >= 0)
        self.dicts = [nn.modules.module._global_forward_hooks, nn.modules.module._global_forward_pre_hooks]
        for m in self.modules:
            self.dicts += m._modules, m._parameters, m._buffers, m._forward_hooks, m._forward_pre_hooks, vars(m)
        self.contents = [{key: _Anything() if key in CACHED else value for key, value in d.items()} for d in self.dicts]
        # A CUDA graph keeps using the FlashAttention functions that it was captured with.
        spaces = [vars(m) for name in ATTENTION.split() if (m := sys.modules.get(name))]
        spaces += [vars(c) for s in spaces for c in s.values() if isinstance(c, type) and c.__module__ == s["__name__"]]
        self.functions = [(s, name) for s in spaces for name, f in s.items() if callable(f)]
        self.marks = self._marks()

    def _marks(self) -> list:
        return [
            type(self.model),
            type(self.model).get_embs_after_crop,
            self.model.get_embs_after_crop,
            *map(self.model._modules.get, LAYERS),
            *map(type, self.modules),
            *(c.forward for c in self.classes),
            *map(torch.Tensor.data_ptr, self.tensors),
            *[space.get(name) for space, name in self.functions],
            *(t._version for t in self.versioned),
        ]

    def holds(self, new_versions: bool = False) -> bool:
        if new_versions:
            self.marks[len(self.marks) - len(self.versioned) :] = [t._version for t in self.versioned]
        # Comparing replaced tensors or arrays with == raises, which counts as a change.
        with contextlib.suppress(RuntimeError, ValueError, TypeError):
            return self.contents == self.dicts and self._marks() == self.marks
        return False

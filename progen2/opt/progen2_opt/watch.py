# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Check that a ProGen2 model is unchanged from how upstream builds it."""

import base64
import contextlib
import filecmp
import functools
import hashlib
import importlib.metadata
import itertools
import operator
import pathlib
import sys
import types

import torch
from torch.utils._device import DeviceContext

from .report import warn
from .stack import stock_dir

# Model attributes and functions to watch for changes.
SETTINGS = "training", "eps", "rotary_dim", "head_dim", "num_attention_heads"
FUNCTIONS = (
    "forward", "_compiled_call_impl", "_attn", "_split_heads", "_merge_heads", "get_head_mask", "generate",
    "prepare_inputs_for_generation", "fixed_pos_embedding", "rotate_every_two", "apply_rotary_pos_emb",
)
TORCH_ATTENTION = (
    "arange pow einsum sin cos stack split cat where Tensor.repeat_interleave Tensor.__add__ Tensor.__mul__ "
    "Tensor.__neg__ Tensor.__truediv__ nn.Softmax.__call__ nn.Module._call_impl"
).split()
TORCH_MLP = (
    "tanh pow Tensor.__add__ Tensor.__radd__ Tensor.__mul__ Tensor.__rmul__ nn.functional.linear nn.Module._call_impl"
).split()
TORCH_ELSEWHERE = (
    "matmul embedding layer_norm Tensor.softmax nn.Softmax nn.Softmax.forward nn.functional.embedding "
    "nn.functional.layer_norm nn.functional.softmax nn.functional.dropout Tensor.__getitem__ "
    "Tensor.contiguous Tensor.flatten Tensor.permute Tensor.reshape Tensor.to Tensor.transpose Tensor.view"
).split()
# Library modules with code that the optimizations do not call.
BYPASSED = {
    "torch": ("_tensor", "functional", "nn.functional", "nn.modules.normalization"),
    "transformers": (
        "activations",
        "generation.configuration_utils",
        "generation.logits_process",
        "generation.stopping_criteria",
        "generation.utils",
    ),
}
# Other torch versions may register their own kernels in `torch.library._impls`.
KERNELS = torch.library._impls if torch.__version__ == "2.8.0+cu128" else ()
STOCK_MODULES = ("models.progen.", "progen2_opt.stock_compat", "torch.", "transformers.")


def is_stock(owner, name: str) -> bool:
    function = getattr(owner, name)
    function = function.__func__ if type(function) is types.MethodType else function
    if type(function) is not types.FunctionType:
        return (
            type(function) in (types.BuiltinFunctionType, types.MethodDescriptorType, types.WrapperDescriptorType, type)
            and function.__name__ in (name, name.strip("_"))
            and str(getattr(function, "__objclass__", function).__module__).split(".")[0] == "torch"
        )
    if name == "__call__" and function is torch.nn.Module._wrapped_call_impl:
        return True
    if name == "generate" and getattr(function, "__code__", None) is torch.no_grad()(print).__code__:
        function = function.__wrapped__
    source = getattr(function, "__globals__", {}).get("__name__", "")
    if function is torch.nn.Module.forward:
        return True
    names = [name, *(f"{cls.__name__}.{name}" for cls in (owner if isinstance(owner, type) else type(owner)).__mro__)]
    return (
        source.startswith(STOCK_MODULES)
        and (function.__code__.co_filename, function.__code__.co_name) == (function.__globals__.get("__file__"), name)
        and function.__qualname__.rpartition("<locals>.")[2] in names
        and (source not in sys.modules or function.__globals__ is vars(sys.modules[source]))
    )


@functools.cache
def edited_library():
    """Return a BYPASSED file whose checksum differs from the one it was installed with, or None."""
    for package, names in BYPASSED.items():
        with contextlib.suppress(ImportError, OSError):  # Some installs keep no checksums.
            record = importlib.metadata.distribution(package).read_text("RECORD") or ""
            for name in names:
                path = pathlib.Path(importlib.import_module(f"{package}.{name}").__file__)
                digest = base64.urlsafe_b64encode(hashlib.sha256(path.read_bytes()).digest()).decode().rstrip("=")
                entry = f"{package}/{name.replace('.', '/')}.py,sha256="
                if entry + digest not in record and entry in record:
                    return path
    return None


def under_a_mode() -> bool:
    return bool(torch._C._len_torch_dispatch_stack()) or any(
        type(mode) is not DeviceContext for mode in torch.overrides._get_current_function_mode_stack()
    )


@functools.lru_cache(1)
def _overridden(count: int) -> bool:
    """Return whether KERNELS overrides a CUDA kernel of torch.

    `count` is the cache key, so the check reruns whenever KERNELS changes size.
    """
    return any(key.startswith("aten/") and key.endswith("CUDA") for key in tuple(KERNELS))


def patch_test(names: list, *functions):
    """Return a callable that returns True if `names`, CUDA kernels or `functions` are patched."""
    # Also watch `__rpow__` and `__rtruediv__`, since patching them changes rotary tables built later.
    get = operator.attrgetter(*names, "Tensor.__rpow__", "Tensor.__rtruediv__")
    functions = list({f for f in functions if type(f) is types.FunctionType})
    code = [f.__code__ for f in functions]
    then = all(
        is_stock(functools.reduce(getattr, path, torch), last) for *path, last in (name.split(".") for name in names)
    ) and get(torch)
    return (
        lambda: not then
        or not all(map(operator.is_, get(torch), then))
        or _overridden(len(KERNELS))
        or [f.__code__ for f in functions] != code
    )


def _override(attributes: dict, name: str):
    """Return a module's own entry for `name`, or None if it is the class's method bound to it."""
    value = attributes.get(name)
    if type(value) is types.MethodType and getattr(value.__self__, "__dict__", None) is attributes:
        if value.__func__ is getattr(type(value.__self__), name, None):
            return None
    return value


class Watch:
    def __init__(self, model):
        from models.progen import modeling_progen

        self.modules, self.parameters, self.buffers = (
            list(model.modules()),
            list(model.parameters()),
            list(model.buffers()),
        )
        source = modeling_progen.__file__
        same = filecmp.cmp(source, f"{stock_dir()}/models/progen/modeling_progen.py", shallow=False)
        self.edited = edited_library() if same else source
        self.attentions = [block.attn for block in model.transformer.h]
        tables = [
            table
            for m in self.modules
            for table in (m._modules, m._parameters, m._buffers, m._forward_hooks, m._forward_pre_hooks)
        ]
        self.tables, self.empty_tables = [table for table in tables if table], [table for table in tables if not table]
        self.attributes = [
            (owner, name) for owner in (*self.modules, modeling_progen) for name in FUNCTIONS if hasattr(owner, name)
        ]
        self.attributes += [(cls, "__call__") for cls in set(map(type, self.modules))]
        functions = [getattr(value, "__func__", value) for value in itertools.starmap(getattr, self.attributes)]
        self.patched = patch_test(
            TORCH_ATTENTION + TORCH_MLP + TORCH_ELSEWHERE,
            *functions,
            *(getattr(f, "__wrapped__", None) for f in functions),
        )
        self.replaced = [
            f"{getattr(owner, '__name__', type(owner).__name__)}.{name}"
            for owner, name in self.attributes
            if callable(getattr(owner, name)) and not is_stock(owner, name)
        ]
        # Watch settings and overrides per instance, and methods once per class.
        own = [(vars(m), name) for m in self.modules for name in SETTINGS + FUNCTIONS if hasattr(m, name)]
        self.dicts, self.names = zip(*own)
        shared = {(type(o) if isinstance(o, torch.nn.Module) else o, name) for o, name in self.attributes}
        self.attributes = [(owner, name) for owner, name in shared if hasattr(owner, name)]
        self.loaded, self.versions = self._state(model), None
        # A torch mode or a patch active during the load may have changed the rotary tables.
        self.loaded_under_a_mode, self.loaded_patched = under_a_mode(), self.patched()

    def _state(self, model, get=dict.get) -> list:
        entries, values = (
            itertools.chain.from_iterable(map(dict.values, self.tables)),
            [*itertools.starmap(getattr, self.attributes), *map(get, self.dicts, self.names)],
        )
        # Upstream's rotary angles depend on the default device and dtype.
        state = [
            id(model),
            any(self.empty_tables),
            *map(type, self.modules),
            *map(id, entries),
            *map(torch.Tensor.data_ptr, self.parameters),
            *map(torch.Tensor.stride, self.parameters),
            # Compare types too, since a proxy can compare equal to its function.
            values,
            list(map(type, values)),
            *[torch.as_tensor(attn.scale_attn).tolist() for attn in self.attentions],
            torch.empty(0).device,
            torch.get_default_dtype(),
        ]
        return state

    def _causal(self) -> bool:
        versions = (
            [buffer._version for buffer in self.buffers if not buffer.is_inference()],
            list(map(torch.Tensor.stride, self.buffers)),
        )
        if versions != self.versions or not all(map(getattr(torch._C, "_is_cow_tensor", id), self.buffers)):
            causal = torch.ones_like(self.attentions[0].bias).tril_()
            self.causal = all(
                torch.equal(attn.bias, causal) and attn.masked_bias.item() < -1e8 for attn in self.attentions
            )
            self.versions = versions
            # Older torch lacks `_lazy_clone`, and some tensors cannot be made copy-on-write.
            with contextlib.suppress(AttributeError, RuntimeError):
                for buffer in self.buffers:
                    # Mark as copy-on-write to detect changes, since most writes clear the mark.
                    torch._lazy_clone(buffer)
        return self.causal

    def serves(self, model, other_reason=lambda: None) -> bool:
        """Return whether the optimizations would compute what upstream does."""
        if torch.is_autocast_enabled():
            why = "autocast is on"
        elif torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
            why = "a global forward hook is registered"
        elif under_a_mode() or self.loaded_under_a_mode:
            why = "a TorchFunctionMode or TorchDispatchMode is active, or was when the model loaded"
        elif self.patched() or self.loaded_patched:
            why = "a torch function, CUDA kernel or model function is patched, or was when the model loaded"
        elif self.edited:
            why = f"{self.edited} differs from the original"
        elif self.replaced:
            why = f"{self.replaced[0]} was replaced before the model loaded"
        elif self._state(model) != self.loaded and self._state(model, _override) != self.loaded:
            why = (
                "the model (modules, tensors, functions, hooks or settings) or torch's settings (default "
                "device or dtype) changed after loading"
            )
        elif not self._causal():
            why = "the attention mask is not the standard causal mask"
        else:
            why = other_reason()
        if why:
            warn(f"mostly using the original code, which is slower, because {why}")
        return not why

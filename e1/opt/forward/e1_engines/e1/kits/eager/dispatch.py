# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Enable the optimizations for each E1 forward call that they support, then disable them."""

from __future__ import annotations

import contextlib
import functools
import operator
import os
import sys
import threading
import weakref

import torch

from .. import described, kvcache, pins, precast, stand_aside, tokenmemo
from ..attn import adapter
from ..ew1 import _state as ew1_record, patches as ew1
from . import deferred, guard

FILES = {  # The files of E1 that the optimizations restate, with a prefix of each sha256.
    "batch_preparer.py": "abd11c83ac053dd5",
    "dynamic_cache.py": "976df846a9baffec",
    "modeling.py": "dd29ae4b70f17f8b",
    "model/attention.py": "17aacfb1874a84a4",
    "model/ffn.py": "595719b7f82e8807",
    "model/flash_attention.py": "5481c28ee51def58",
    "model/flash_attention_utils.py": "0d57c658db9f7f23",
    "model/flex_attention.py": "7ab50c5e7c7a0d8f",
}
# These modules may be replaced, since the optimizations still call them.
PROJECTIONS = {"q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"}
CHANGED = "the model is in training mode, or has a hook or an added or replaced module, method or setting"
_LOCK = threading.RLock()  # The optimizations patch functions for the whole process.
_THREAD = threading.local()
_D: dict = {}


def _classes() -> dict:
    """Return each submodule's expected class by attribute name.

    The None key covers the numbered decoder layers.
    """
    from E1 import modeling
    from E1.model import attention, ffn
    from transformers import activations

    return {
        "layers": torch.nn.ModuleList,
        None: modeling.DecoderLayer,
        "norm_attn_norm": modeling.NormAttentionNorm,
        "self_attn": attention.Attention,
        "rotary_emb": attention.RotaryPositionalEmbedding,
        "ffn": ffn.FFN,
        "mlp": ffn.GLUMLP,
        "act_fn": getattr(activations, "SiLUActivation", torch.nn.SiLU),
        **dict.fromkeys(("embed_tokens", "embed_seq_id"), torch.nn.Embedding),
        **dict.fromkeys(("input_layernorm", "post_attention_layernorm", "norm"), modeling.RMSNorm),
        **dict.fromkeys(("q_proj", "k_proj", "v_proj", "o_proj", "w1", "w2", "w3"), torch.nn.Linear),
    }


def _functions() -> dict:
    """Return functions that the optimizations skip or replace, keyed by (owner, name)."""
    from E1 import dynamic_cache, modeling
    from E1.model import attention, flash_attention, flash_attention_utils, flex_attention

    names = {
        **{cls: "forward" for cls in _classes().values() if cls is not torch.nn.ModuleList},
        attention.Attention: "forward prepare_qkv _attn _flash_attn _flex_attn",
        attention.RotaryPositionalEmbedding: "forward rotate_half",
        dynamic_cache.DynamicCache: "update get_seq_length crop batch_repeat_interleave batch_select_indices",
        dynamic_cache.KVCache: "before_forward after_forward",
        modeling: "create_block_causal_mask_optimized",
        attention: "flash_attention_func flex_attention_func is_flash_attention_available",
        modeling.layer_norm: "rms_norm_fn",
        torch.nn.functional: "embedding linear silu",
        torch: "cat gather",
        torch.Tensor: "__add__ __getitem__ __mul__ __neg__ clamp to",
        flash_attention: "_unpad_input pad_input flash_attn_varlen_func",
        flash_attention_utils: "_get_unpad_data index_first_axis",
        flex_attention: "create_block_causal_mask_optimized create_block_mask flex_attention",
    }
    return {(owner, name): getattr(owner, name) for owner, text in names.items() for name in text.split()}


def _own_modules(inner) -> dict:
    return {
        path: module
        for path, module in inner.named_modules()
        if PROJECTIONS.isdisjoint(
            path.split(".")[:-1] if type(module) is torch.nn.Linear and module.bias is None else path.split(".")
        )
    }


def survey(model) -> tuple:
    """Return upstream's functions, and why no call can be optimized (or None).

    Call before applying the optimizations.
    """
    from E1 import modeling
    from E1.batch_preparer import E1BatchPreparer

    functions, classes, inner = _functions(), _classes(), getattr(model, "model", model)
    for name, digest in FILES.items():
        if not pins.sha256_file(os.path.join(os.path.dirname(modeling.__file__), name)).startswith(digest):
            return functions, f"E1/{name} differs from the supported version"
    native = {torch: torch._C._VariableFunctions, torch.Tensor: torch._C.TensorBase, torch.nn.functional: torch._C._nn}
    for owner, name in [*functions, (modeling.E1Model, "forward"), (E1BatchPreparer, "prepare_multiseq")]:
        function = getattr(owner, name)
        origin = (
            "torch."
            if owner in native and function == getattr(native[owner], name.replace("__neg__", "neg"), None)
            else getattr(function, "__globals__", {}).get("__name__", "")
        )
        if not origin.startswith(("E1.", "torch.", "transformers.", "flash_attn.", "triton_layer_norm", "e1_engines.e1.")):
            return functions, f"{owner.__name__}.{name} has been replaced"
    overrides = {"_compiled_call_impl", "weight", "bias", *(name for _, name in functions)}
    for path, module in _own_modules(inner).items():
        expected = classes.get(path.rpartition(".")[2], classes[None]) if path else modeling.E1Model
        if (
            type(module) is not expected
            or not overrides.isdisjoint(vars(module))
            or vars(module).get("max_norm") is not None
        ):
            return functions, CHANGED
    if any(layer.norm_attn_norm.self_attn.layer_idx != i for i, layer in enumerate(inner.layers)):
        return functions, "the model's layers have been rearranged"
    return functions, None


def _file_times() -> list:
    folder = os.path.dirname(sys.modules["E1.modeling"].__file__)
    return [os.stat(os.path.join(folder, name)).st_mtime_ns for name in FILES]


def _replaced() -> str | None:
    # IPython's %autoreload can put new code into an existing function.
    if "IPython.extensions.autoreload" in sys.modules and _file_times() != _D["times"]:
        return "one of E1's files has been edited"
    return _D["never"] or next(
        (
            f"{owner.__name__}.{name} has been replaced"
            for (owner, name), function in _D["off"].items()
            if getattr(owner, name, None) is not function
        ),
        None,
    )


def _untouched() -> bool:
    try:
        return not _D["adapted"] and _D["live"] == _D["copies"]
    except (RuntimeError, ValueError):  # An attribute may now be an array, which can't be compared.
        return False


def _changed(inner) -> str | None:
    if not sys.modules["E1.model.attention"].is_flash_attention_available():
        return "flash-attn is turned off"
    if torch.nn.modules.module._global_forward_hooks or torch.nn.modules.module._global_forward_pre_hooks:
        return CHANGED
    if inner is not _D["inner"]():
        classes = {type(inner), *_classes().values()}
        plain = all(
            type(m) in classes
            and not (m.training or m._forward_hooks or m._forward_pre_hooks)
            and _D["methods"].isdisjoint(vars(m))
            for m in inner.modules()
        )
        return (
            None
            if plain
            and inner.config.hidden_size
            == 64 * inner.config.num_attention_heads
            == 64 * inner.config.num_key_value_heads
            else CHANGED
        )
    if inner.training or inner._modules != _D["children"]:
        return CHANGED
    for own, attributes, children, called in () if _untouched() else _D["modules"]:
        if (
            len(own) != len(attributes)
            or not all(map(operator.is_, own.values(), attributes))
            or not called
            and (own["_forward_hooks"] or own["_forward_pre_hooks"])
        ):
            return CHANGED
        if own["_modules"] != children and any(
            own["_modules"].get(name) is not children.get(name) for name in {*children, *own["_modules"]} - PROJECTIONS
        ):
            return CHANGED
    for parameters, names in _D["parameters"]:
        if (
            parameters.keys() != names
            or type(parameters.get("weight")) not in (torch.nn.Parameter, precast.Precast)
            or parameters.get("bias") is not None
        ):
            return CHANGED
    return None


def _why_not(inner, ids, cache, output_attentions, output_hidden_states) -> str | None:
    if reason := _replaced() or _changed(inner):
        return reason
    if (
        torch._C._len_torch_dispatch_stack()
        or torch.autograd.forward_ad._current_level >= 0
        or torch.jit.is_tracing()
        or any(
            type(mode).__module__ != "torch.utils._device"
            for mode in torch.overrides._get_current_function_mode_stack()
        )
    ):
        return "a torch function or dispatch mode, a trace or forward-mode gradients are active"
    if not (torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16):
        return "the call isn't under torch.autocast('cuda', torch.bfloat16)"
    if output_attentions or output_hidden_states:
        return "output_attentions or output_hidden_states is set"
    empty = type(cache) is sys.modules["E1.dynamic_cache"].DynamicCache and not cache.key_cache
    if cache is not None and not empty and cache is not vars(_THREAD).pop("cache", None):
        return "past_key_values isn't a predictor's own cache"
    device, tables = torch.cuda.current_device(), (inner.embed_tokens.weight, inner.embed_seq_id.weight)
    if not all(
        table.dtype == torch.float32 and table.get_device() == device and table.is_contiguous() for table in tables
    ):
        return "the model isn't in float32 on the current GPU"
    if not all(
        type(t) is torch.Tensor
        and t.dtype in (torch.int64, torch.int32)
        and t.dim() == 2
        and t.numel()
        and t.shape == ids[0].shape
        and t.get_device() == device
        for t in ids
    ):
        return "the ids and positions aren't all integer tensors of shape [rows, tokens] on the current GPU"
    lowest, highest = torch.stack(torch.stack(ids).flatten(1).aminmax(dim=1)).tolist()
    ends = (
        len(tables[0]),
        min(inner.config.max_num_positions_within_seq, ew1._state["n_cache_within"]),
        ew1._state["n_cache_global"],
        len(tables[1]),
    )
    if lowest[0] < 0 or min(lowest) < -1 or any(map(operator.ge, highest, ends)):
        return "an id or a position is outside the model's embedding or rotary tables"
    return None


def _switch(on: bool, methods: bool = True) -> None:
    for owner, name in _D["on"]:
        setattr(owner, name, _D["on" if on else "off"][owner, name])
    for own, name, method in _D["bound"] if methods else ():
        if on:
            own[name] = method
        else:
            own.pop(name, None)
    _D["serving"] = on and methods


@contextlib.contextmanager
def levers_on(methods: bool = True):
    with _LOCK:
        try:
            _switch(True, methods)
            yield
        finally:
            _switch(False, methods)


@contextlib.contextmanager
def _paused():
    """Disable the optimizations for a nested call from a hook or replaced module."""
    states, adapter._S["fwd"], kvcache._R["fwd"] = (adapter._S["fwd"], kvcache._R["fwd"]), None, None
    try:
        _switch(False)
        yield
    finally:
        _switch(True)
        adapter._S["fwd"], kvcache._R["fwd"] = states


def _layer(module, fused, *args, **kwargs):
    if _D.get("in_layer"):  # A hook is calling this layer.
        with _paused():
            return module.forward(*args, **kwargs)
    try:
        _D["in_layer"] = True
        return fused(*args, **kwargs)
    finally:
        _D["in_layer"] = False


def _only_the_predictor_sees(kv_cache) -> bool:
    """Return True if E1's predictor called this KVCache method and no hook can read the cache."""
    caller, hooks = sys._getframe(2), torch.nn.modules.module
    if (
        caller.f_globals.get("__name__") != "E1.predictor"
        or type(kv_cache).__module__ != "E1.dynamic_cache"
        or _replaced()
        or hooks._global_forward_hooks
        or hooks._global_forward_pre_hooks
    ):
        return False
    if not isinstance(model := caller.f_locals["self"].model, torch.nn.Module):
        model = _D["model"]() or torch.nn.Module()  # A plain wrapper probably calls the first model.
    if model._modules.get("model", model) is _D["inner"]():
        modules = [vars(model), vars(model.model), *(own for own, _, _, called in _D["modules"] if not called)]
    else:
        modules = map(vars, model.modules()) if kv_cache.cache_dict else ()
    return not any(own["_forward_hooks"] or own["_forward_pre_hooks"] for own in modules)


def _linear(module, x):
    weight = module._parameters["weight"]
    if adapter._S.get("gradients"):
        # Detach so that autocast doesn't cache a cast with no autograd history for later calls.
        weight = weight.detach()
    return torch.nn.functional.linear(x, vars(weight).get("bf16", weight))


def _needing_gradients(inner, use_cache) -> dict | None:
    """Return the weights that need gradients, or None if deferred.py can't supply those."""
    modules = _untouched() and deferred.untrained(inner)
    if modules and not any(parameters["weight"].requires_grad for parameters, _ in _D["parameters"]):
        return {}
    return deferred.weights(modules) if modules and not use_cache else None


def _from_the_kit(error: Exception) -> bool:
    """Return True for the kit's own refusals, and for a kernel that couldn't be built."""
    return type(error).__module__.startswith(
        ("e1_engines.", "triton.", "torch._dynamo.", "torch._inductor.", "subprocess")
    )


def _upstream(inner, *ids):
    with _LOCK:
        return _D["stock_forward"](inner, *ids)


@torch.compiler.disable
def _serve(inner, ids, cache, use_cache, *wanted):
    """Return the optimized output, or None if upstream must compute it."""
    if torch.is_tensor(ids[0]) and ids[0].is_cuda and ids[0].numel() * inner.config.hidden_size > 2**31:
        raise ValueError(
            f"A batch of {ids[0].numel()} tokens is too large for E1's RMSNorm kernel. Use at most "
            f"{2**31 // inner.config.hidden_size}."
        )
    if inner is not _D["inner"]():
        stand_aside(
            "optimized forward pass", "only the first model of a process is fully optimized", "Other models are slower."
        )
        if (
            cache is not None
            or torch.is_grad_enabled()
            or torch.cuda.current_stream() != _D["stream"]
            or _why_not(inner, ids, None, *wanted)
        ):
            return None
        with levers_on(methods=False):
            try:
                adapter._pre_hook(inner, (), {"sequence_ids": ids[3]})
                return _D["stock_forward"](inner, *ids, None, use_cache)
            finally:
                adapter._S["fwd"] = None
    reason, weights = _why_not(inner, ids, cache if use_cache else None, *wanted), {}
    if not reason and torch.is_grad_enabled() and (weights := _needing_gradients(inner, use_cache)) is None:
        reason = "gradients are on (torch.no_grad() turns them off)"
    if reason:
        stand_aside("optimized forward pass", reason)
        return precast.step_aside()
    if (stream := torch.cuda.current_stream()) != _D["stream"]:
        stream.wait_stream(_D["stream"])  # The previous stream may still be writing cached masks and lengths.
        _D["stream"] = stream
    tables = [table for buffers in _D["buffers"] for table in buffers.values()]
    versions = [(id(table), object() if table.is_inference() else table._version) for table in tables]
    # If a rotary table may have changed, cast the tables again.
    if versions != _D.get("versions") or not all(map(torch._C._is_cow_tensor, _D["marked"])):
        ew1._state["tables"].clear()
        with contextlib.suppress(RuntimeError):
            for table in tables:
                torch._lazy_clone(table)  # Mark it copy-on-write. A write through .data removes the mark.
        _D["marked"] = list(filter(torch._C._is_cow_tensor, tables))  # Tables shared between processes can't be marked.
        _D.update(versions=versions, tables=tables)  # Keep the buffers alive so their ids can't be reused.
    ew1._state.update(customized=not _untouched(), device=ids[0].get_device())
    adapter._S["gradients"] = bool(weights)
    saved = cache is not None and use_cache and (list(cache.key_cache), list(cache.value_cache))
    with levers_on(), torch.no_grad():
        try:
            for lever in (adapter, kvcache):
                lever._pre_hook(inner, (), {"sequence_ids": ids[3], "past_key_values": cache, "use_cache": use_cache})
            output = ew1._e1model_forward_ew(inner, *ids, cache, use_cache)
            kvcache._post_hook(inner, (), {}, output)
        except Exception as error:
            # The original code needs more memory, and a program's own hooks must not run twice.
            if isinstance(error, torch.OutOfMemoryError) or ew1._state["customized"] or not _from_the_kit(error):
                raise
            if saved:
                cache.key_cache[:], cache.value_cache[:] = saved
            _D["never"] = f"it failed ({described(error)})"
            stand_aside("optimized forward pass", _D["never"])
            return precast.step_aside()
        finally:
            adapter._S["fwd"] = adapter._S["gradients"] = kvcache._R["fwd"] = None
    if weights:
        output.last_hidden_state = deferred.Backward.apply(
            output.last_hidden_state, _upstream, inner, ids, weights, *weights.values()
        )
    return output


def install(model, upstream: dict, never: str | None) -> None:
    """Call after the other optimizations are applied, with survey()'s result."""
    from E1.dynamic_cache import KVCache
    from E1.modeling import E1Model

    inner, stock_forward, before, after = model.model, E1Model.forward, KVCache.before_forward, KVCache.after_forward
    on = {key: function for key, function in _functions().items() if function is not upstream[key]}
    for owner, name in on:
        setattr(owner, name, upstream[owner, name])
    for hook in (ew1_record["hook"], adapter._S["hook"], adapter._S["post_hook"], *kvcache._R["hook"]):
        hook.remove()
    _D.update(
        stock_forward=stock_forward,
        bound=[
            (vars(m), "forward", functools.partial(_linear, m))
            for m in _own_modules(inner).values()
            if type(m) is torch.nn.Linear
        ],
    )
    for module, name, earlier in ew1._state["originals"].values():
        method = vars(module).pop(name)
        if earlier is not None:
            vars(module)[name] = earlier
        if module in inner.layers:
            method = functools.partial(_layer, module, method)
        if module is not inner:
            _D["bound"].append((vars(module), name, method))

    @functools.wraps(stock_forward)
    def forward(
        self,
        input_ids,
        within_seq_position_ids,
        global_position_ids,
        sequence_ids,
        past_key_values=None,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
    ):
        ids, options = (
            (input_ids, within_seq_position_ids, global_position_ids, sequence_ids),
            (past_key_values, use_cache, output_attentions, output_hidden_states),
        )
        with _LOCK:
            if _D.get("serving"):
                with _paused():
                    return stock_forward(self, *ids, *options)
            output = _serve(self, ids, *options)
            return stock_forward(self, *ids, *options) if output is None else output

    @functools.wraps(before)
    def before_forward(self, batch):
        with _LOCK, levers_on(methods=False) if (
            private := _only_the_predictor_sees(self)
        ) else contextlib.nullcontext():
            before(self, batch)
        _THREAD.cache = batch.get("past_key_values") if private else None

    @functools.wraps(after)
    def after_forward(self, batch, outputs):
        _THREAD.cache = None
        with _LOCK, levers_on(methods=False) if _only_the_predictor_sees(self) else contextlib.nullcontext():
            after(self, batch, outputs)

    _D["wrapped"] = [
        (E1Model, "forward", stock_forward),
        (KVCache, "before_forward", before),
        (KVCache, "after_forward", after),
    ]
    E1Model.forward, KVCache.before_forward, KVCache.after_forward = forward, before_forward, after_forward
    modules = list(_own_modules(inner).values())[1:]
    # Track __spec__ to detect a reloaded file.
    files = [sys.modules["E1." + name.removesuffix(".py").replace("/", ".")] for name in FILES]
    off = _functions() | {
        (file, name): vars(file)[name] for file in files for name in ("__spec__", "layer_norm") if name in vars(file)
    }
    _D["adapted"] = len(_own_modules(inner)) != len(list(inner.modules()))
    no_hooks = dict.fromkeys(("_forward_hooks", "_forward_pre_hooks", "_backward_hooks", "_backward_pre_hooks"), {})
    _D.update(
        live=[vars(m) for m in modules], copies=[vars(m) | no_hooks | {"_modules": dict(m._modules)} for m in modules]
    )
    _D["methods"] = {name for _, name in upstream}
    if never:
        tokenmemo.uninstall()
    # Keep no reference to the model itself, so that deleting it frees its memory.
    ew1._state["originals"].clear(), guard._G["wrapped"].clear()
    for state, name in (ew1._state, "model"), (adapter._S, "model"), (kvcache._R, "model"), (kvcache._R, "inner"):
        state[name] = weakref.proxy(state[name])
    parts = ("bound", "live", "copies", "children", "buffers", "tables", "marked", "modules", "parameters")
    _D.update(
        model=weakref.ref(model),
        inner=weakref.ref(inner, lambda _: _D.update(dict.fromkeys(parts, ()))),
        never=never,
        times=_file_times(),
        on=on,
        off=off,
        stream=torch.cuda.current_stream(),
        children=dict(inner._modules),
        buffers=[m._buffers for m in modules if m._buffers],
        modules=[
            (vars(m), list(vars(m).values()), dict(m._modules), type(m).__name__ in ("Linear", "GLUMLP", "FFN"))
            for m in modules
        ],
        parameters=[(m._parameters, set(m._parameters)) for m in modules if m._parameters],
    )


def uninstall() -> None:
    for owner, name, function in _D.get("wrapped", ()):
        setattr(owner, name, function)
    _D.clear()
    precast.restore()

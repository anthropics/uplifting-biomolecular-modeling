"""Patch ESM C's eager forward to use fewer kernel launches.

The patched functions otherwise follow upstream's code. Outputs are bit-identical to upstream's
under bf16 autocast. The varlen metadata of layers.py EsmcFlashMultiHeadAttention.forward is
computed once per forward instead of per layer. Unsupported calls fall back to upstream's forward.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
from esmc_opt._oom import is_oom
import inspect
import sys
import threading
import time
import types
import weakref
from itertools import chain, starmap
from operator import attrgetter, is_, itemgetter

from ..stock_faults import warn

PATCH = "fused/_patch"
ESM_COMMIT = "43ccece2ad485f27db46afdb67da2a9601e8f106"
# Expected SHA-256 of the esm files at ESM_COMMIT. `engage` raises on drift.
FILE_PINS = {
    "esm.models.esmc.layers": "5a850fa105a40de514122d46a00cf8a5ec84094baeba012b0283bebb3ccb0a92",
    "esm.models.esmc.model": "3d3a15281d84ee491c94503855abadc168afa0a526b0f9b4ca909c03354ab8a5",
    "esm.models.esmc.compatibility": "82107ae077e5c58fd00d919341848376c7d92bfd1b46470fec25b37380849dd6",
}
COUNTERS = {
    "model_forwards": 0,
    "hs_slab_forwards": 0,
    "s_route_attn": 0,
    "s_route_padded_to_stock": 0,
    "s_route_padded_fast": 0,
    "s_route_thin_off_calls": 0,
    "fast_path": 0,
    "stock_path": 0,
    "attn_forwards": 0,
    "cache_hits": 0,
    "cache_misses": 0,
    "stack_forwards": 0,
    "logits_calls": 0,
    "hidden_requested": 0,
    "rotary_single_launch": 0,
    "fast_unpadded": 0,
    "fast_padded": 0,
}
_TRITON_ROTARY_FORWARD = None
# Hook points for kernel calls on the fast path. A replacement must give the same result as upstream's call.
_OPS = {
    "ln_qkv": lambda mod, x: mod(x),
    "qk_ln": None,
    "rotary": None,
    "attn": None,
    "out_proj": lambda mod, ctx: mod(ctx),
    "ffn": lambda mod, x: mod(x),
    "residual": lambda x, y, sf: x + y / sf,
    # Optional fused hooks, unset by default. Hooks must not share a cache keyed on data_ptr or
    # `_version`. `qk_ln_rotary` must update q and k in place, as its return value is ignored.
}
OPTIONAL_SEAMS = ("residual_ln_qkv", "qk_ln_rotary")
HS_SLAB_MIN_ROWS = 2048  # Below this many tokens, stacking hidden states is faster than filling a preallocated buffer.


_state = {
    "engaged": False,
    "orig": {},
    "arange2": {},
    "cu": {},
    "pins": None,
    "reason": None,
    "last": None,
    "last_blocks": weakref.WeakSet(),
    "norms": [],
}
_CACHE = {
    "mask": None,
    "cu": None,
    "max": None,
    "fast": False,
    "qkv": None,
    "pending": None,
    "defer_ok": False,
    "gains": {},
    "as_loaded": False,
    "hooked": None,
    "same_lengths": False,
}
_TURN = threading.RLock()
_NEXT_BLOCK = threading.local()
_ENDED = {}


class PatchRefused(RuntimeError):
    pass


def counters_snapshot() -> dict:
    return dict(COUNTERS)


def counters_delta(before: dict) -> dict:
    return {k: COUNTERS[k] - before.get(k, 0) for k in COUNTERS}


def _sha_file(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def pins() -> dict:
    """Return SHA-256 of the pinned esm files and of the patched functions' source."""
    import esm.models.esmc.compatibility as C
    import esm.models.esmc.layers as L
    import esm.models.esmc.model as M

    out = {"files": {}, "functions": {}}
    for name, mod in (
        ("esm.models.esmc.layers", L),
        ("esm.models.esmc.model", M),
        ("esm.models.esmc.compatibility", C),
    ):
        out["files"][name] = {"path": mod.__file__, "sha256": _sha_file(mod.__file__), "pinned": FILE_PINS[name]}
    for label, fn in (
        ("EsmcModel.forward", M.EsmcModel.forward),
        ("EsmcFlashMultiHeadAttention.forward", L.EsmcFlashMultiHeadAttention.forward),
        ("EsmcTransformerStack.forward", L.EsmcTransformerStack.forward),
        ("EsmcUnifiedTransformerBlock.forward", L.EsmcUnifiedTransformerBlock.forward),
        ("ESMC.logits", C.ESMC.logits),
    ):
        try:
            out["functions"][label] = hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
        except Exception as ex:  # noqa: BLE001
            out["functions"][label] = f"unavailable: {type(ex).__name__}"
    out["drift"] = [n for n, v in out["files"].items() if v["sha256"] != v["pinned"]]
    return out


def _cu_seqlens(L: int, device, b: int = 1):
    """Return cu_seqlens [0, L, ..., b*L] for b unpadded sequences, cached on device."""
    import torch

    key = (str(device), int(b), int(L))
    t = _state["cu"].get(key)
    if t is None:
        a = _state["arange2"].get((str(device), int(b)))
        if a is None:
            a = torch.arange(int(b) + 1, dtype=torch.int32, device=device)
            _state["arange2"][(str(device), int(b))] = a
        t = a * int(L)
        _state["cu"][key] = t
    return t


def _ln32(module):
    """Return a LayerNorm's weight and bias in fp32.

    Cast on every call, since the weights may have changed.
    """
    return module.weight.float(), None if module.bias is None else module.bias.float()


def _install_default_ops(flash_fn, rotary_fn):
    import torch
    import torch.nn.functional as F

    def qk_ln(ln, x_view):
        w, b = _ln32(ln)
        return F.layer_norm(x_view.float(), (x_view.shape[-1],), w, b, ln.eps)

    def rotary(rot, qkv_packed, cu_seqlens, max_seqlen):
        if rotary_fn is not None and type(rot).forward is _TRITON_ROTARY_FORWARD:
            # The q and k slots are adjacent, so one launch over [T, 2*H, D] rotates both.
            T, _, H, D = qkv_packed.shape
            rot._update_cos_sin_cache(max_seqlen, device=qkv_packed.device, dtype=qkv_packed.dtype)
            rotary_fn(
                qkv_packed[:, :2].view(T, 2 * H, D),
                rot._cos_cached,
                rot._sin_cached,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                inplace=True,
            )
            COUNTERS["rotary_single_launch"] += 1
        else:
            rot(qkv_packed, cu_seqlens, max_seqlen)

    def attn(qkv_packed, cu_seqlens, max_seqlen, scale):
        return flash_fn(qkv_packed, cu_seqlens, max_seqlen, softmax_scale=scale)

    _OPS.update(
        {
            "qk_ln": qk_ln,
            "rotary": rotary,
            "attn": attn,
            "ln_qkv": lambda mod, x: mod(x),
            "out_proj": lambda mod, ctx: mod(ctx),
            "ffn": lambda mod, x: mod(x),
            "residual": lambda x, y, sf: x + y / sf,
        }
    )


def _make_attn_forward(orig, flash_fn, rotary_fn=None, sdpa_class=False):
    import torch
    import torch.nn.functional as F

    def forward(self, x, seq_id, output_attentions=False):
        COUNTERS["attn_forwards"] += 1
        if not (_CACHE["as_loaded"] or _CACHE["same_lengths"]):
            return orig(self, x, seq_id, output_attentions)
        if sdpa_class and not (_CACHE["fast"] and _CACHE.get("s_route") and seq_id is _CACHE["mask"]):
            return orig(self, x, seq_id, output_attentions)
        if output_attentions:
            raise ValueError(
                "output_attentions=True is not supported with attn_implementation='flash_attention_2'. "
                "Re-load the model with attn_implementation='sdpa' (or 'eager')."
            )
        assert seq_id is not None and seq_id.dtype == torch.bool
        hit = seq_id is _CACHE["mask"]
        if hit:
            cu_seqlens, max_seqlen = _CACHE["cu"], _CACHE["max"]
            COUNTERS["cache_hits"] += 1
        else:
            seqlens = seq_id.sum(dim=-1, dtype=torch.int32)
            cu_seqlens = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
            max_seqlen = int(seqlens.max().item())
            COUNTERS["cache_misses"] += 1
        if hit and _CACHE["fast"] and isinstance(self.q_ln, torch.nn.LayerNorm):
            qkv = _CACHE["qkv"]
            if qkv is None:
                qkv = _OPS["ln_qkv"](self.layernorm_qkv, x)
            else:  # Already computed by `residual_ln_qkv` in this block's forward.
                _CACHE["qkv"] = None
            T = qkv.shape[0]
            qkv_packed = qkv.view(T, 3, self.n_heads, self.d_head)
            merged = _OPS.get("qk_ln_rotary")
            if merged is not None:
                merged(self.rotary, self.q_ln, self.k_ln, qkv_packed, cu_seqlens, max_seqlen)
            else:
                # Same fp32 LayerNorm as upstream under autocast. Copying back into `qkv` avoids upstream's torch.stack.
                qkv3 = qkv.view(T, 3, self.d_model)
                qkv3[:, 0].copy_(_OPS["qk_ln"](self.q_ln, qkv3[:, 0]))
                qkv3[:, 1].copy_(_OPS["qk_ln"](self.k_ln, qkv3[:, 1]))
                _OPS["rotary"](self.rotary, qkv_packed, cu_seqlens, max_seqlen)
            if _CACHE.get("s_route"):
                # SDPA model: upstream's attention dispatch on [b, L, d] views.
                from esm.models.esmc.layers import esmc_scaled_dot_product_attention as _sdpa

                b_, L_ = _CACHE["pad_shape"]
                q3 = qkv_packed[:, 0].reshape(b_, L_, self.n_heads * self.d_head)
                k3 = qkv_packed[:, 1].reshape(b_, L_, self.n_heads * self.d_head)
                v3 = qkv_packed[:, 2].reshape(b_, L_, self.n_heads * self.d_head)
                context = _sdpa(
                    q3, k3, v3, n_heads=self.n_heads, d_head=self.d_head, seq_id=_CACHE.get("s_mask")
                ).reshape(T, self.n_heads, self.d_head)
                COUNTERS["s_route_attn"] += 1
            else:
                context = _OPS["attn"](qkv_packed, cu_seqlens, max_seqlen, self.d_head**-0.5)
            n_out, h_out, d_out = context.shape
            return (_OPS["out_proj"](self.out_proj, context.reshape(n_out, h_out * d_out)), None)
        # This fallback repeats upstream's code.
        qkv = self.layernorm_qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=-1)
        q = self.q_ln(q).to(q.dtype)
        k = self.k_ln(k).to(q.dtype)
        T = q.shape[0]
        qkv_packed = torch.stack([q, k, v], dim=1).view(T, 3, self.n_heads, self.d_head)
        qkv_packed = self.rotary(qkv_packed, cu_seqlens, max_seqlen)
        context = flash_fn(qkv_packed, cu_seqlens, max_seqlen, softmax_scale=self.d_head**-0.5)
        n_out, h_out, d_out = context.shape
        return (self.out_proj(context.reshape(n_out, h_out * d_out)), None)

    forward.__wrapped_stock__ = orig
    return forward


def _make_block_forward(orig):
    """Wrap EsmcUnifiedTransformerBlock.forward to use the `_OPS` hooks on the fast path."""

    def forward(self, x, sequence_id, output_attentions=False):
        if not (_CACHE["fast"] and sequence_id is _CACHE["mask"]):
            state = vars(_NEXT_BLOCK).pop("state", None)
            if not state:
                return orig(self, x, sequence_id, output_attentions)
            idle = {key: _CACHE[key] for key in state}
            try:
                _CACHE.update(state)
                return forward(self, x, sequence_id)
            finally:
                _CACHE.update(idle)
        pend = _CACHE["pending"]
        if pend is not None:  # Apply the previous block's deferred FFN residual, fused with this block's QKV LayerNorm.
            _CACHE["pending"] = None
            x, _CACHE["qkv"] = _OPS["residual_ln_qkv"](x, pend[0], pend[1], self.attn.layernorm_qkv)
        row = _CACHE.get("collect_row")
        if row is not None:  # The collected state is this block's input after the deferred residual is applied.
            _CACHE["collect_row"] = None
            _slab_write(row, x)
        attn_out, attn_weights = self.attn(x, sequence_id, output_attentions=output_attentions)
        x = _OPS["residual"](x, attn_out, self.scaling_factor)
        del pend, attn_out  # Free these before the FFN, where memory use peaks.
        y = _OPS["ffn"](self.ffn, x)
        if _CACHE["defer_ok"] and self not in _state["last_blocks"]:
            _CACHE["pending"] = (y, self.scaling_factor)
            return x, attn_weights
        return _OPS["residual"](x, y, self.scaling_factor), attn_weights

    forward.__wrapped_stock__ = orig
    return forward


def _slab_write(row, h):
    """Write one layer's hidden state into the preallocated fp32 buffer."""
    slab, idx = _CACHE["slab"], _CACHE["indices"]
    if idx is None:
        slab[row].copy_(h)
    else:
        from . import _hs_write

        _hs_write.scatter_cast(slab[row], idx, h.contiguous())


def _fast_state(encoder, x, mask) -> dict:
    """Return `_CACHE` entries to run a block on the fast path, or {} if unsupported."""
    import torch

    if (
        torch.is_grad_enabled()
        or not _as_loaded(encoder)
        or type(x) is not torch.Tensor
        or type(mask) is not torch.Tensor
    ):
        return {}
    weight = encoder.embed.weight
    if (x.dtype, x.device, mask.dtype, mask.device, mask.dim()) != (
        weight.dtype,
        weight.device,
        torch.bool,
        weight.device,
        2,
    ):
        return {}
    counts = mask.sum(dim=-1, dtype=torch.int32)
    lengths = counts.tolist()
    if x.shape != (sum(lengths), weight.shape[1]) or not (len(x) and x.is_contiguous()) or x.data_ptr() % 16:
        return {}
    cu = torch.nn.functional.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    return {
        "as_loaded": True,
        "fast": True,
        "mask": mask,
        "cu": cu,
        "max": max(lengths),
        "gains": encoder._esmc_opt.gains(),
    }


def _between_hooks(stack, encoder, x, mask, layers_to_collect):
    collected, state = [], None
    for i, block in enumerate(stack.blocks):
        if i in layers_to_collect:
            collected.append(x)
        hooked = bool(block._forward_hooks or block._forward_pre_hooks)
        if not block._forward_pre_hooks:
            if state is None:
                state = _fast_state(encoder, x, mask) if stack is encoder.transformer and block in stack.blocks else {}
            _NEXT_BLOCK.state = state
        try:
            x, _ = block(x, mask, output_attentions=False)
        finally:
            _NEXT_BLOCK.state = None
        if hooked:
            state = None  # A hook may change the model, so recheck the fast path.
    normed = stack.norm(x)
    return normed, x, tuple(collected + [normed] * (len(stack.blocks) in layers_to_collect)), None


def _make_stack_forward(orig):
    import torch
    import torch.nn.functional as F

    def forward(self, x, sequence_id=None, layers_to_collect=None, output_attentions=False):
        COUNTERS["stack_forwards"] += 1
        encoder, _CACHE["hooked"] = _CACHE["hooked"], None
        if encoder is not None and self is encoder.transformer and not output_attentions and _TURN._is_owned():
            return _between_hooks(self, encoder, x, sequence_id, layers_to_collect or [])
        mine = False
        if (
            (_CACHE["as_loaded"] or _CACHE["same_lengths"])
            and _CACHE["mask"] is None
            and sequence_id is not None
            and sequence_id.dtype == torch.bool
            and sequence_id.ndim == 2
        ):
            seqlens = sequence_id.sum(dim=-1, dtype=torch.int32)
            _CACHE["cu"] = F.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
            _CACHE["max"] = int(seqlens.max().item())
            _CACHE["mask"] = sequence_id
            _CACHE["fast"] = False
            mine = True
        try:
            if (
                _CACHE["fast"]
                and layers_to_collect
                and not output_attentions
                and x.dim() == 2
                and int(x.shape[0]) >= HS_SLAB_MIN_ROWS
                and sequence_id is _CACHE["mask"]
            ):
                # Upstream's loop, but writing collected hidden states into a preallocated slab instead of stacking.
                want = sorted(set(int(i) for i in layers_to_collect))
                pos = {i: j for j, i in enumerate(want)}
                idx = _CACHE["indices"]
                if idx is None:
                    slab = torch.empty(
                        (len(want), int(x.shape[0]), int(x.shape[1])), dtype=_CACHE["dtype"], device=x.device
                    )
                else:  # Padded rows must start at zero to match upstream's pad_input output.
                    bL = int(_CACHE["pad_shape"][0]) * int(_CACHE["pad_shape"][1])
                    slab = torch.zeros((len(want), bL, int(x.shape[1])), dtype=_CACHE["dtype"], device=x.device)
                _CACHE["slab"] = slab
                try:
                    for layer_idx, block in enumerate(self.blocks):
                        _CACHE["collect_row"] = pos.get(layer_idx)
                        x, _ = block(x, sequence_id, output_attentions=False)
                    _CACHE["collect_row"] = None
                    norm_x = self.norm(x)
                    j = pos.get(len(self.blocks))
                    if j is not None:
                        _slab_write(j, norm_x)
                finally:
                    _CACHE["slab"] = None
                    _CACHE["collect_row"] = None
                COUNTERS["hs_slab_forwards"] += 1
                return norm_x, x, slab, None
            return orig(self, x, sequence_id, layers_to_collect, output_attentions)
        finally:
            if mine:
                _CACHE.update(
                    {
                        "mask": None, "cu": None, "max": None, "fast": False, "qkv": None, "pending": None,
                        "defer_ok": False, "s_mask": None, "indices": None, "slab": None,
                        "collect_row": None, "s_route": False,
                    }
                )

    forward.__wrapped_stock__ = orig
    return forward


class _thin_off:
    """Temporarily remove the instance `forward` overrides installed by `thin_launch`.

    Those overrides do not exactly reproduce upstream's fp32 hidden states on padded 3-D inputs.
    """

    def __init__(self, model):
        self.model, self.saved = model, []

    def __enter__(self):
        for m in self.model.modules():
            if hasattr(m, "_thin_launch_orig_forward") and "forward" in m.__dict__:
                self.saved.append((m, m.__dict__.pop("forward")))
        COUNTERS["s_route_thin_off_calls"] += 1
        return self

    def __exit__(self, *exc):
        for m, f in self.saved:
            m.forward = f
        self.saved = []
        return False


@contextlib.contextmanager
def _after_last_call(encoder):
    """Wait for this GPU's previous forward, since calls share scratch memory and rotary tables."""
    import torch

    weight = next(encoder.parameters(), None)
    if weight is None or not weight.is_cuda or torch.cuda.is_current_stream_capturing():
        yield
        return
    ended = _ENDED.get(weight.device) or _ENDED.setdefault(weight.device, torch.cuda.Event())
    stream = torch.cuda.current_stream(weight.device)
    ended.wait(stream)
    try:
        yield
    finally:
        ended.record(stream)


def uncompiled(forward):
    import torch

    @torch.compiler.disable
    def call(compiling, *args, **kwargs):
        if compiling:
            warn("the optimized ESM C transformer does not support torch.compile and will run uncompiled.")
        return forward(*args, **kwargs)

    return functools.wraps(forward)(lambda *args, **kwargs: call(torch.compiler.is_dynamo_compiling(), *args, **kwargs))


def _s_attn_mask(mask, padded):
    """Return the key mask [b, 1, 1, L], or None without padding, as in upstream's model.py."""
    return None if not padded else mask[:, None, None, :]


SETTINGS = (
    "eps", "normalization", "zero_centered_gamma", "use_bias", "activation", "activation_params", "n_heads", "d_head",
    "interleaved", "return_bias", "return_layernorm_output", "tp_size", "scaling_factor",
)
METHODS = ("__call__", "_call_impl", "forward", "_apply_rotary", "_update_cos_sin_cache", "_get_weight_tensors")
TE = "transformer_engine.pytorch."
# Library functions that the fast path skips or replays, by module.
FUNCTIONS = {
    "esm.models.esmc.layers": "flash_attn_varlen_qkvpacked_func apply_triton_rotary",
    "esm.models.esmc.model": "unpad_input pad_input",
    "torch": "layer_norm",
    "torch.nn.functional": "layer_norm",
    "transformer_engine_torch": "layernorm_fwd generic_gemm swiglu",
    TE + "module.linear": "general_gemm",
    TE + "module.layernorm_linear": "general_gemm apply_normalization",
    TE + "module.layernorm_mlp": "general_gemm apply_normalization _act_func",
    "flash_attn.flash_attn_interface": "_wrapped_flash_attn_varlen_forward",
}


def _has_hooks(layers) -> bool:
    return any(chain.from_iterable(map(itemgetter("_forward_hooks", "_forward_pre_hooks"), map(vars, layers))))


class _AsLoaded:
    """Snapshot the encoder's layers to detect later changes.

    The fast path skips some layers, so it would otherwise miss a change to them.
    """

    def __init__(self, encoder):
        self.layers = [encoder.embed, *encoder.transformer.modules()]
        self.weights = [*encoder.embed.parameters(), *encoder.transformer.parameters()]
        self.code = [(kind, name) for kind in set(map(type, self.layers)) for name in METHODS if hasattr(kind, name)]
        sites = [(sys.modules.get(module), name) for module, names in FUNCTIONS.items() for name in names.split()]
        self.code += [site for site in sites if hasattr(*site)]
        slots = [
            (vars(m), name)
            for m in self.layers
            for name in (*SETTINGS, *METHODS[2:], *m._parameters)
            if name in vars(m) or name in m._parameters or hasattr(type(m), name)
        ]
        self.slots = list(zip(*slots))
        # With flash attention, a hook on an outer layer leaves the other blocks on the fast path.
        self.outer = [encoder.embed, encoder.transformer, encoder.transformer.norm, *encoder.transformer.blocks]
        self.inner = list(set(self.layers) - set(self.outer))
        self.parts, self.layout, self.storage = self.current_parts(encoder), self.current_layout(), None
        self.outline, self.details = self.current_outline(encoder), None
        self.norms = [norm for block in encoder.transformer.blocks for norm in (block.attn.q_ln, block.attn.k_ln)]
        self.norm_weights, self.joined = [norm.weight for norm in self.norms], None

    def __reduce__(self):
        return type(None), ()  # A pickled or deep-copied model gets no snapshot.

    def __deepcopy__(self, memo):
        with contextlib.suppress(AttributeError):  # A layer's copy is still empty if the deepcopy began there.
            _restore_layers(memo.get(id(self.layers[1])))

    def current_parts(self, encoder) -> list:
        tables = chain.from_iterable(map(itemgetter("_modules", "_parameters"), map(vars, self.layers)))
        return [
            _has_hooks(self.inner),
            encoder.embed,
            encoder.transformer,
            *map(type, self.layers),
            *starmap(getattr, self.code),
            *map(dict.get, *self.slots),
            *chain.from_iterable(map(dict.values, filter(None, tables))),
        ]

    def current_outline(self, encoder) -> list:
        """List the code of every layer that receives the mask or the sequence lengths."""
        blocks = list(getattr(encoder.transformer, "blocks", ()))
        attentions = [getattr(block, "attn", block) for block in blocks]
        layers = [encoder.transformer, *blocks, *attentions, *(getattr(attn, "rotary", attn) for attn in attentions)]
        return [
            *map(type, layers),
            *(getattr(m, "__dict__", {}).keys().isdisjoint(METHODS) for m in layers),
            *starmap(getattr, self.code),
        ]

    def record_details(self) -> None:
        """Record the layers' attributes and their libraries' functions, which take too long to check at every call."""
        prefixes = ("esm.models.esmc.layers", "flash_attn", TE + "module", TE + "cpp_ext", "transformer_engine_torch")
        libraries = [m for name, m in list(sys.modules.items()) if name.startswith(prefixes) and m]
        values = [v for m in libraries for v in vars(m).values()]
        kinds = {v for v in values if issubclass(type(v), type) and str(v.__module__).startswith(prefixes)}
        self.details = [(vars(o), k, v) for o in (*libraries, *kinds) for k, v in vars(o).items() if callable(v)]
        routine = ("_cached", "training", "activation_dtype", "_is_full_backward_hook")
        self.details += [(vars(m), k, v) for m in self.layers for k, v in vars(m).items() if not k.endswith(routine)]

    def gains(self) -> dict:
        """Return stacked [2, D] q_ln and k_ln weights, keyed by q_ln."""
        import torch

        first = self.norm_weights[0]
        if self.joined is None or self.joined.device != first.device:
            with torch.inference_mode(False):
                self.joined = first.new_empty(len(self.norms) * len(first))
                self.pairs = dict(zip(self.norms[::2], self.joined.view(-1, 2, len(first))))
        torch.cat(self.norm_weights, out=self.joined)
        return self.pairs

    def current_layout(self) -> list:
        import torch

        device = self.weights[0].device
        kind = device.type == "cuda" and torch.cuda.get_device_capability(device)
        return [kind, *((w.dtype, w.device == device, w.shape, w.stride(), w.data_ptr() % 256) for w in self.weights)]

    def matches(self, encoder) -> bool:
        import torch

        parts = self.current_parts(encoder)
        if len(parts) != len(self.parts) or not all(map(is_, parts, self.parts)):
            return False
        storage = [*map(attrgetter("dtype"), self.weights), *map(torch.Tensor.data_ptr, self.weights)]
        if storage != self.storage and self.current_layout() == self.layout:
            self.storage = storage
        return storage == self.storage


def drop_our_forward(layer) -> None:
    """Remove the layer's instance `forward` if esmc_opt installed it."""
    function = getattr(vars(layer).get("forward"), "__func__", None)
    if getattr(function, "__globals__", {}).get("__name__", "").startswith("esmc_opt."):
        del vars(layer)["forward"]


def _restore_layers(stack) -> None:
    """Remove esmc_opt's forward overrides, which keep the transformer's weights in GPU memory."""
    from ..thin.thin_launch import disengage_te

    if stack is not None:
        disengage_te(stack)


def _release_replaced_weights(encoder) -> None:
    record = vars(encoder).get("_esmc_opt")
    if (
        record
        and not vars(encoder).get("_is_replica")
        and set(map(id, record.weights)) - set(map(id, encoder.parameters()))
    ):
        encoder._esmc_opt = None
        _restore_layers(record.layers[1])


@contextlib.contextmanager
def without_hooks(model):
    """Keep the caller's forward hooks from seeing our test calls."""
    tables = [(t, t.copy()) for m in model.modules() for t in (m._forward_hooks, m._forward_pre_hooks) if t]
    try:
        for table, _ in tables:
            table.clear()
        yield
    finally:
        for table, hooks in tables:
            table.update(hooks)


def remember(encoder) -> None:
    encoder._esmc_opt = _AsLoaded(encoder)


def _intercepted() -> bool:
    import torch
    from torch.nn.modules import module
    from transformer_engine.pytorch.module.base import FP8GlobalStateManager as FP8

    modes = map(torch._C._get_function_stack_at, range(torch._C._len_torch_function_stack()))
    return bool(
        module._global_forward_hooks
        or module._global_forward_pre_hooks
        or torch._C._len_torch_dispatch_stack()
        or any(type(mode).__name__ != "DeviceContext" for mode in modes)
        or torch._C._is_tracing()
        or torch.autograd.forward_ad._current_level >= 0
        or FP8.is_fp8_enabled()
        or FP8.is_fp8_calibration()
    )


def _as_loaded(encoder) -> bool:
    import torch

    if torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") != torch.bfloat16:
        return False
    record = vars(encoder).get("_esmc_opt")
    return (
        bool(record)
        and not _intercepted()
        and record.matches(encoder)
        and record.weights[0].get_device() == torch.cuda.current_device()
    )


def _keeps_lengths(encoder) -> bool:
    """Return whether a modified encoder can still compute its sequence lengths once per call."""
    record = vars(encoder).get("_esmc_opt")
    return (
        bool(record)
        and not _intercepted()
        and record.current_outline(encoder) == record.outline
        and not _has_hooks(encoder.modules())
    )


def _is_foreign(function) -> bool:
    module = function.__globals__.get("__name__", "") if isinstance(function, types.FunctionType) else "torch"
    return module.split(".")[0] not in ("esm", "esmc_opt", "flash_attn", "torch", "transformer_engine")


def check_outputs(encoder) -> None:
    """Check the fast path against upstream on a sample input, and disable it if they differ."""
    import torch

    ids = torch.arange(602, device=encoder.embed.weight.device).view(2, 301) ** 2 // 7 % 20 + 4
    with _TURN, _after_last_call(encoder), torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        options = {"return_dict": True, "output_attentions": False, "output_hidden_states": False}
        ours = encoder(ids, **options).last_hidden_state
        theirs = _state["orig"]["model"](encoder, ids, **options).last_hidden_state
        replaced = [f for name, f in _state["orig"].items() if f and name != "logits"]
        if not all(getattr(f, "__globals__", {}).get("__name__", "").startswith("esm.") for f in replaced):
            encoder._esmc_opt = None
            warn(
                "one of ESM C's forward methods has been patched, so this model will use the "
                "slower original forward pass."
            )
        elif foreign := [name for site, name in encoder._esmc_opt.code if _is_foreign(getattr(site, name))]:
            encoder._esmc_opt = None
            warn(f"{foreign[0]!r} has been patched, so this model will use the slower original forward pass.")
        elif not ours.view(torch.uint8).equal(theirs.view(torch.uint8)):
            encoder._esmc_opt = None
            warn(
                "the optimized forward pass did not match the original exactly, so this model will "
                "use the slower original."
            )
    for block in encoder.transformer.blocks:
        # Reset so the caller's first call builds the rotary tables, as upstream does.
        block.attn.rotary._seq_len_cached = 0
    if encoder._esmc_opt:
        encoder._esmc_opt.record_details()


def _same_details(encoder) -> bool:
    """At the first call only, check for changes since the load that `_as_loaded` does not look for."""
    record = encoder._esmc_opt
    for state, name, value in record.details or ():
        if state.get(name) is not value:
            encoder._esmc_opt = None
            warn(f"{name!r} was changed after this model was loaded, so it will use the slower original forward pass.")
            return False
    record.details = record.details and ()
    return True


def _make_model_forward(orig):
    import torch
    from esm.models.esmc.model import EsmcOutput

    from .. import may_retry

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        sequence_id=None,
        output_hidden_states=None,
        output_attentions=None,
        return_dict=None,
        compute_sae=True,
        normalize_sae=False,
    ):
        COUNTERS["model_forwards"] += 1
        oa = output_attentions if output_attentions is not None else self.config.output_attentions
        reason = None
        s_route = not self._use_flash_attn
        if s_route and not _state.get("s_route_ok"):
            reason = "the attention class is not the original EsmcMultiHeadAttention"
        elif input_ids is None or sequence_id is not None:
            reason = "sequence_id was passed, or input_ids is missing"
        elif attention_mask is not None and (attention_mask.shape != input_ids.shape or not attention_mask.is_cuda):
            reason = "attention_mask is not on the GPU, or its shape differs from input_ids"
        elif input_ids.dim() != 2:
            reason = "input_ids is not 2-D"
        elif oa:
            reason = "output_attentions is on"
        elif compute_sae and len(self._sae_models) > 0:
            reason = "an SAE is attached"
        elif torch.is_grad_enabled():
            reason = "gradients are enabled"
        elif not input_ids.is_cuda:
            reason = "input_ids is not on a GPU"
        elif _CACHE["hooked"] is self:
            reason = "in part, because of hooks"
        elif not _CACHE["as_loaded"]:
            reason = "the model or its settings are not supported"
            warn(
                "using the slower original forward pass. The optimized one needs an unmodified model from "
                "esm's from_pretrained, in bfloat16 on the current GPU, with no hooks."
            )
        padded = False
        if reason is None:
            mask = attention_mask.bool() if attention_mask is not None else (input_ids != self.config.pad_token_id)
            # This syncs with the host, as upstream's flash-attention model does in unpad_input.
            padded = not bool(mask.all().item())
        if reason is not None:
            COUNTERS["stock_path"] += 1
            _state["reason"] = reason
            _state.setdefault("reasons", {})[reason] = _state.setdefault("reasons", {}).get(reason, 0) + 1
            if s_route and _state.get("s_route_ok") and _CACHE["as_loaded"]:
                with _thin_off(self):
                    return orig(
                        self, input_ids, attention_mask, sequence_id, output_hidden_states, output_attentions,
                        return_dict, compute_sae, normalize_sae,
                    )
            return orig(
                self, input_ids, attention_mask, sequence_id, output_hidden_states, output_attentions, return_dict,
                compute_sae, normalize_sae,
            )
        COUNTERS["fast_path"] += 1
        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        layers_to_collect = list(range(self.config.num_hidden_layers + 1)) if output_hidden_states else []
        b, L = input_ids.shape
        _ac_on = torch.is_autocast_enabled("cuda") if hasattr(torch, "is_autocast_enabled") else False
        _ac_dtype = torch.get_autocast_dtype("cuda") if hasattr(torch, "get_autocast_dtype") else torch.bfloat16
        with torch.autocast(device_type="cuda", enabled=False):
            x = self.embed(input_ids)
            d = x.shape[-1]
            if not padded:
                x = x.view(b * L, d)
                indices = None
                cu, mx = _cu_seqlens(L, x.device, b), L
                COUNTERS["fast_unpadded"] += 1
            elif s_route:
                x = x.view(b * L, d)
                indices = None
                cu, mx = _cu_seqlens(L, x.device, b), L
                COUNTERS["s_route_padded_fast"] += 1
            else:
                from esm.models.esmc.model import unpad_input as _unpad

                res = _unpad(x, mask)
                x, indices = res[0], res[1]
                seqlens = mask.sum(dim=-1, dtype=torch.int32)
                cu = torch.nn.functional.pad(torch.cumsum(seqlens, dim=0, dtype=torch.int32), (1, 0))
                mx = int(seqlens.max().item())
                COUNTERS["fast_padded"] += 1
            # Don't defer FFN residuals when upstream's loop collects hidden states (below HS_SLAB_MIN_ROWS).
            _CACHE.update(
                {
                    "mask": mask,
                    "cu": cu,
                    "max": mx,
                    "fast": True,
                    "qkv": None,
                    "pending": None,
                    "indices": indices,
                    "pad_shape": (b, L),
                    "slab": None,
                    "collect_row": None,
                    "s_route": bool(s_route),
                    "s_mask": _s_attn_mask(mask, padded) if s_route else None,
                    "defer_ok": ("residual_ln_qkv" in _OPS)
                    and self.transformer.blocks[-1] in _state["last_blocks"]
                    and (not layers_to_collect or int(x.shape[0]) >= HS_SLAB_MIN_ROWS),
                }
            )
            try:
                _CACHE["gains"] = self._esmc_opt.gains()
                _CACHE["dtype"] = torch.float32 if _ac_on else x.dtype  # Output dtype of upstream's final LayerNorm.
                last_hidden_state, prenorm, collected, attentions = self.transformer(
                    x, sequence_id=mask, layers_to_collect=layers_to_collect, output_attentions=False
                )
            finally:
                _CACHE["gains"] = {}
                _CACHE.update(
                    {
                        "mask": None, "cu": None, "max": None, "fast": False, "qkv": None, "pending": None,
                        "defer_ok": False, "s_mask": None, "indices": None, "slab": None,
                        "collect_row": None, "s_route": False,
                    }
                )
            slab = collected if torch.is_tensor(collected) else None
            if indices is None:
                last_hidden_state = last_hidden_state.view(b, L, d)
                prenorm = prenorm.view(b, L, d)
                collected = (
                    (slab.view(slab.shape[0], b, L, d),)
                    if slab is not None
                    else tuple(h.view(b, L, d) for h in collected)
                )
            else:
                from esm.models.esmc.model import pad_input as _pad

                last_hidden_state = _pad(last_hidden_state, indices, b, L)
                prenorm = _pad(prenorm, indices, b, L)
                collected = (
                    (slab.view(slab.shape[0], b, L, d),)
                    if slab is not None
                    else tuple(_pad(h, indices, b, L) for h in collected)
                )
            if slab is not None:
                collected_tensor = collected[0]
            else:
                collected_tensor = torch.stack(collected, dim=0) if collected else None
        hidden_states_tensor = collected_tensor if output_hidden_states else None
        if not return_dict:
            return tuple(v for v in [last_hidden_state, hidden_states_tensor, None, attentions] if v is not None)
        return EsmcOutput(
            last_hidden_state=last_hidden_state,
            hidden_states=hidden_states_tensor,
            sae_outputs=None,
            attentions=attentions,
            last_hidden_state_prenorm=prenorm if output_hidden_states else None,
        )

    @functools.wraps(forward)
    def in_turn(self, *args, **kwargs):
        if vars(self).get("_is_replica"):  # nn.DataParallel copies methods that are bound to the first GPU's layers.
            for layer in self.modules():
                drop_our_forward(layer)
        with _TURN, _after_last_call(self):  # Serialize calls, which share `_CACHE`.
            try:
                _CACHE["as_loaded"] = _as_loaded(self) and _same_details(self)
                if not _CACHE["as_loaded"]:
                    _release_replaced_weights(self)
                    _CACHE["same_lengths"] = torch.is_grad_enabled() and _keeps_lengths(self)
                elif _has_hooks(self._esmc_opt.outer):
                    # With more than 30 hooked blocks, the original forward is faster on small batches.
                    ids = args[0] if args else kwargs.get("input_ids")
                    large = torch.is_tensor(ids) and ids.numel() >= 20_000
                    few = sum(_has_hooks([block]) for block in self.transformer.blocks) <= 30
                    _CACHE.update(as_loaded=False, hooked=self if (few or large) and self._use_flash_attn else None)
                started = COUNTERS["fast_path"]
                try:
                    return forward(self, *args, **kwargs)
                except Exception as e:
                    ours = _CACHE["as_loaded"] and COUNTERS["fast_path"] > started
                    # `details` is None during the load, whose own fallback handles errors.
                    if not ours or self._esmc_opt.details is None or not may_retry(e):
                        raise
                    warn(f"retrying with the original forward pass. Cause: {type(e).__name__}: {e}")
                _CACHE["as_loaded"] = False
                for block in self.transformer.blocks:
                    block.attn.rotary._seq_len_cached = 0  # The error may have left a table half built.
                output = orig(self, *args, **kwargs)  # A bad input or an unusable GPU raises here too.
                self._esmc_opt = None
                warn("using the slower original forward pass from now on.")
                return output
            finally:
                _CACHE.update(as_loaded=False, hooked=None, same_lengths=False)

    in_turn = uncompiled(in_turn)
    in_turn.__wrapped_stock__ = orig
    return in_turn


def _make_final_norm_forward(orig):
    """On the fast path, run the final LayerNorm in fp32 if the caller enabled autocast."""
    import torch
    import torch.nn.functional as F

    def forward(self, input):
        if _CACHE["fast"] and _CACHE["dtype"] == torch.float32 and not torch.is_autocast_enabled():
            w, b = _ln32(self)
            return F.layer_norm(input.float(), self.normalized_shape, w, b, self.eps)
        return type(self).forward(self, input)

    forward.__wrapped_stock__ = orig
    return forward


def _may_read_states(client) -> bool:
    """Return whether a hook or replaced forward may expect all hidden states."""
    from torch.nn.modules import module

    encoder = getattr(client.model, "esmc", None)
    if not getattr(encoder, "_esmc_opt", None) or module._global_forward_hooks or module._global_forward_pre_hooks:
        return True
    return any(
        m._forward_hooks
        or m._forward_pre_hooks
        or not getattr(m.forward, "__globals__", {}).get("__name__", "").startswith(("esm.", "esmc_opt."))
        for m in (client, client.model, encoder, encoder.transformer)
    )


def _make_logits(orig):
    """Replace the SDK wrapper's ESMC.logits to build hidden states only when requested.

    Everything else is identical to the wrapper's.
    """
    import torch

    def logits(self, input, config=None):
        import esm.models.esmc.compatibility as C
        from esm.sdk.api import LogitsConfig

        COUNTERS["logits_calls"] += 1
        if config is None:
            config = LogitsConfig()
        if getattr(orig, "__globals__", None) is not vars(C) or _may_read_states(self):
            return orig(self, input, config)
        if not isinstance(input, C._BatchedESMProteinTensor):
            input = C._BatchedESMProteinTensor.from_protein_tensor(input)
        device = torch.device(input.device)
        want_hidden = bool(config.return_hidden_states)
        COUNTERS["hidden_requested"] += int(want_hidden)
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = self.model(
                input_ids=input.sequence,
                attention_mask=None,
                sequence_id=None,
                output_hidden_states=want_hidden,
                output_attentions=False,
                return_dict=True,
            )
        hidden = C._legacy_hidden_states(out.hidden_states, out.last_hidden_state_prenorm) if want_hidden else None
        if hidden is not None and config.ith_hidden_layer != -1:
            layer = config.ith_hidden_layer
            hidden = hidden[layer : layer + 1]
        return C.LogitsOutput(
            logits=C.ForwardTrackData(sequence=out.logits if config.sequence else None),
            embeddings=out.last_hidden_state if config.return_embeddings else None,
            hidden_states=hidden if want_hidden else None,
        )

    logits.__wrapped_stock__ = orig
    return logits


def _engage_model(model, engaged=None) -> None:
    """Patch one model's final norm and register its last block."""
    esmc = model.esmc if hasattr(model, "esmc") else model
    last = esmc.transformer.blocks[-1]
    if last in _state["last_blocks"]:
        return
    norm = esmc.transformer.norm
    norm.forward = _make_final_norm_forward(type(norm).forward).__get__(norm, type(norm))
    _state["norms"].append(norm)
    _state["last_blocks"].add(last)
    if engaged is not None:
        engaged.append("final LayerNorm in float32")
    if next(model.parameters()).is_cuda:
        _cu_seqlens(2, next(model.parameters()).device)


def engage(model=None) -> dict:
    """Patch the esm classes once per process, then the given model, and return a summary."""
    if _state["engaged"]:
        if model is not None:
            _engage_model(model)
        return _state["last"]
    import esm.models.esmc.layers as L
    import esm.models.esmc.model as M

    p = pins()
    if p["drift"]:
        raise PatchRefused(
            f"{PATCH}: the installed esm differs from the supported commit {ESM_COMMIT[:12]} in {p['drift']}. "
            "Reinstall esm at that commit (this discards any edits)"
        )
    try:
        from flash_attn import flash_attn_varlen_qkvpacked_func
    except Exception as ex:  # noqa: BLE001
        raise PatchRefused(
            f"{PATCH}: flash-attn is required, but could not be imported ({type(ex).__name__}: {ex})"
        ) from ex
    t0 = time.perf_counter()
    global _TRITON_ROTARY_FORWARD
    from esm.models.esmc.kernels import apply_triton_rotary as rotary_fn

    _TRITON_ROTARY_FORWARD = L.EsmcTritonRotaryEmbedding.forward
    _install_default_ops(flash_attn_varlen_qkvpacked_func, rotary_fn)
    _state["orig"] = {
        "attn": L.EsmcFlashMultiHeadAttention.forward,
        "stack": L.EsmcTransformerStack.forward,
        "model": M.EsmcModel.forward,
        "block": L.EsmcUnifiedTransformerBlock.forward,
    }
    L.EsmcFlashMultiHeadAttention.forward = _make_attn_forward(
        _state["orig"]["attn"], flash_attn_varlen_qkvpacked_func, rotary_fn
    )
    _state["orig"]["attn_sdpa"] = L.EsmcMultiHeadAttention.__dict__.get("forward")
    if _state["orig"]["attn_sdpa"] is not None:
        L.EsmcMultiHeadAttention.forward = _make_attn_forward(
            _state["orig"]["attn_sdpa"], flash_attn_varlen_qkvpacked_func, rotary_fn, sdpa_class=True
        )
        _state["s_route_ok"] = True
    L.EsmcUnifiedTransformerBlock.forward = _make_block_forward(_state["orig"]["block"])
    L.EsmcTransformerStack.forward = _make_stack_forward(_state["orig"]["stack"])
    M.EsmcModel.forward = _make_model_forward(_state["orig"]["model"])
    engaged = [
        "sequence lengths computed once per call",
        "in-place query and key LayerNorm",
        "one rotary kernel for queries and keys"
        if rotary_fn is not None
        else "original rotary embedding (Triton kernel unavailable)",
        "no padding step for single sequences",
        "explicit dtypes instead of autocast",
    ]
    if model is not None:
        _engage_model(model, engaged)
    try:
        import esm.models.esmc.compatibility as C

        _state["orig"]["logits"] = C.ESMC.logits
        C.ESMC.logits = _make_logits(_state["orig"]["logits"])
        engaged.append("hidden states on demand")
    except Exception as ex:  # noqa: BLE001
        if is_oom(ex):
            raise
        _state["orig"]["logits"] = None
        engaged.append(f"ESMC.logits not optimized ({type(ex).__name__})")
    _state["engaged"] = True
    _state["pins"] = p
    _state["last"] = {
        "engaged": engaged,
        "pins": p,
        "engage_s": round(time.perf_counter() - t0, 4),
        "esm_commit": ESM_COMMIT,
    }
    return _state["last"]


def disengage(model=None) -> None:
    """Restore the patched class and instance attributes and clear the caches."""
    if not _state["engaged"]:
        return
    import esm.models.esmc.layers as L
    import esm.models.esmc.model as M

    o = _state["orig"]
    L.EsmcFlashMultiHeadAttention.forward = o["attn"]
    if o.get("attn_sdpa") is not None:
        L.EsmcMultiHeadAttention.forward = o["attn_sdpa"]
    _state["s_route_ok"] = False
    L.EsmcUnifiedTransformerBlock.forward = o["block"]
    L.EsmcTransformerStack.forward = o["stack"]
    M.EsmcModel.forward = o["model"]
    for norm in _state["norms"]:
        if "forward" in norm.__dict__:
            del norm.__dict__["forward"]
    if o.get("logits") is not None:
        import esm.models.esmc.compatibility as C

        C.ESMC.logits = o["logits"]
    _state.update(
        {
            "engaged": False,
            "orig": {},
            "arange2": {},
            "cu": {},
            "reason": None,
            "last": None,
            "last_blocks": weakref.WeakSet(),
            "norms": [],
        }
    )
    _CACHE.update(
        {"mask": None, "cu": None, "max": None, "fast": False, "qkv": None, "pending": None, "defer_ok": False}
    )
    for k in OPTIONAL_SEAMS:
        _OPS.pop(k, None)

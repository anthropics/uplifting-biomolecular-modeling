# Parts are from ProGen2's modeling_progen.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-12): the forward passes call this kit's
# fused kernels.
"""Patch ProGen2 to replace chains of elementwise ops with fused kernels.

Patches models.progen.modeling_progen of salesforce/progen @ c27a419c. Fused kernels replace:
- gelu: transformers.activations.NewGELUActivation in ProGenMLP.
- rotary: the QKV split and rotary embedding. The attention forward keeps the rest of upstream's
  forward verbatim.
- residual: the two residual adds in ProGenBlock.
- glue: attention scaling, causal masking and mask addition. The rest of ProGenAttention._attn stays
  upstream's code.

The ln patch calls torch's layer norm for ln_1 and ln_f, with float32 copies of their weights under
autocast.

With `shadow`, upstream also runs at each patched site and bit mismatches are counted.
"""

from __future__ import annotations

import collections
import contextlib
import hashlib
import inspect
import threading
import types

import torch

from . import ext
from .ext import KitRefused

CTR = collections.Counter()
EXACT_LEVERS = ("gelu", "rotary", "residual", "glue", "ln")
_state = {
    "applied": [],
    "bindings": [],
    "ln_fp32": {},
    "tables": {},
    "model": None,
    "shadow": False,
    "scalars": {},
    "stock": None,
}


def _mp():
    from models.progen import modeling_progen as mp

    return mp


def _act():
    from transformers import activations

    return activations


def source_sha256(obj) -> str:
    try:
        return hashlib.sha256(inspect.getsource(obj).encode()).hexdigest()
    except (OSError, TypeError):  # A patched function may have no source.
        return "unknown"


def stock_source_pins() -> dict:
    """Return sha256 hashes of the upstream sources that these patches replace or rely on."""
    mp = _mp()
    A = _act()
    return {
        "ProGenAttention.forward": source_sha256(mp.ProGenAttention.forward),
        "ProGenAttention._attn": source_sha256(mp.ProGenAttention._attn),
        "ProGenBlock.forward": source_sha256(mp.ProGenBlock.forward),
        "ProGenMLP.forward": source_sha256(mp.ProGenMLP.forward),
        "fixed_pos_embedding": source_sha256(mp.fixed_pos_embedding),
        "apply_rotary_pos_emb": source_sha256(mp.apply_rotary_pos_emb),
        "rotate_every_two": source_sha256(mp.rotate_every_two),
        "gelu_new": source_sha256(A.NewGELUActivation.forward),
        "nn.LayerNorm.forward": source_sha256(torch.nn.LayerNorm.forward),
    }


def _stock():
    """Return upstream's functions, captured on first use."""
    if _state["stock"] is None:
        mp = _mp()
        _state["stock"] = {
            "fixed_pos_embedding": mp.fixed_pos_embedding,
            "apply_rotary_pos_emb": mp.apply_rotary_pos_emb,
            "rotate_every_two": mp.rotate_every_two,
            "attn_forward": mp.ProGenAttention.forward,
            "_attn": mp.ProGenAttention._attn,
            "block_forward": mp.ProGenBlock.forward,
            "gelu_new": _act().NewGELUActivation(),
            "ln_forward": torch.nn.LayerNorm.forward,
        }
    return _state["stock"]


def _bits_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    return bool(
        torch.equal(
            a.contiguous().view(torch.int16 if a.dtype == torch.float16 else torch.int32),
            b.contiguous().view(torch.int16 if b.dtype == torch.float16 else torch.int32),
        )
    )


def _shadow(site: str, kit_out: torch.Tensor, stock_out: torch.Tensor):
    CTR[f"shadow_{site}"] += 1
    if not _bits_equal(kit_out, stock_out):
        CTR[f"shadow_mismatch_{site}"] += 1
        d = (kit_out.float() - stock_out.float()).abs()
        CTR[f"shadow_mismatch_elems_{site}"] += int(
            (
                kit_out.contiguous().view(torch.int16 if kit_out.dtype == torch.float16 else torch.int32)
                != stock_out.contiguous().view(torch.int16 if stock_out.dtype == torch.float16 else torch.int32)
            )
            .sum()
            .item()
        )
        _state.setdefault("shadow_maxabs", {})[site] = max(
            _state.get("shadow_maxabs", {}).get(site, 0.0), float(d.max().item())
        )


def gelu_scalars(dtype: torch.dtype) -> tuple[float, float]:
    """Return the two GELU constants as the fp32 values upstream uses for fp16 and fp32 inputs.

    These are the scalars as the mul kernels see them (TensorIterator keeps a CPU scalar operand as
    is; the kernel's scalar_value<float> converts double -> float).

    Pinned by an exhaustive sweep, the fp32 constants match upstream bitwise for fp16 and fp32 inputs.
    """
    import math

    key = ("gelu", dtype)
    if key not in _state["scalars"]:
        c0 = torch.tensor(0.044715, dtype=torch.float64).to(torch.float32).item()
        c1 = torch.tensor(math.sqrt(2.0 / math.pi), dtype=torch.float64).to(torch.float32).item()
        _state["scalars"][key] = (c0, c1)
    return _state["scalars"][key]


def glue_scalars(attn, dtype: torch.dtype) -> tuple[float, float]:
    """Return (1 / scale_attn, masked_bias) rounded as upstream computes them for `dtype`.

    The inverse scale is opmath(1) / opmath(scale_attn) (torch's CPU-scalar true division), where
    opmath is fp32.
    """
    cache = attn.__dict__.setdefault("_v0_ew_glue", {})
    if dtype not in cache:
        scale = attn.scale_attn
        if scale.dim() != 0 or scale.device.type != "cpu":
            raise KitRefused(f"scale_attn must be a scalar CPU tensor (got {scale.shape}, {scale.device})")
        inv = (torch.tensor(1.0, dtype=torch.float32) / scale.to(torch.float32)).item()
        masked = attn.masked_bias.detach().cpu().to(dtype).to(torch.float32).item()
        cache[dtype] = (inv, masked)
    return cache[dtype]


def _gelu_ew(self, x: torch.Tensor) -> torch.Tensor:
    if not in_force():
        return type(self).forward(self, x)
    c0, c1 = gelu_scalars(x.dtype)
    if torch.is_autocast_enabled() and x.is_cuda:
        # Under autocast, fc_out casts GELU's fp32 output to fp16. The kernel can fuse that cast.
        if x.dtype != torch.float16:
            raise KitRefused(f"the GELU kernel needs float16 input under autocast (got {x.dtype})")
        if _state["shadow"]:
            y32 = ext.gelu_new_autocast(x, c0, c1, out_half=False)
            _shadow("gelu_new_autocast", y32, _stock()["gelu_new"](x))
            CTR["gelu_new_autocast"] += 1
            return y32
        y = ext.gelu_new_autocast(x, c0, c1, out_half=True)
        CTR["gelu_new_autocast"] += 1
        return y
    y = ext.gelu_new(x, c0, c1)
    CTR["gelu_new"] += 1
    if _state["shadow"]:
        _shadow("gelu_new", y, _stock()["gelu_new"](x))
    return y


def _tables(attn, device, rd: int, need: int):
    """Return cached (cos, sin) rotary tables, [n_positions, rd / 2] fp32, for `device`."""
    key = (str(device), rd)
    ent = _state["tables"].get(key)
    if ent is None:
        n_pos = int(_state["n_positions"])
        probe = torch.empty((1, 1, 1, rd), dtype=torch.float32, device=device)
        sin, cos = _stock()["fixed_pos_embedding"](probe, 1, seq_len=n_pos)
        ent = (cos.contiguous(), sin.contiguous())
        assert ent[0].shape == (n_pos, rd // 2) and ent[0].dtype == torch.float32, (ent[0].shape, ent[0].dtype)
        _state["tables"][key] = ent
        CTR["rotary_table_built"] += 1
    if need > ent[0].shape[0]:
        raise KitRefused(f"position {need} is beyond the model's limit of {ent[0].shape[0]}")
    return ent


def table_sha() -> dict:
    """Return sha256 hashes of the cached rotary tables per (device, rotary_dim)."""
    import hashlib

    out = {}
    for (dev, rd), (cos, sin) in _state["tables"].items():
        out[f"{dev}/rd{rd}"] = {
            "cos_sha256": hashlib.sha256(cos.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
            "sin_sha256": hashlib.sha256(sin.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
            "rows": int(cos.shape[0]),
        }
    return out


def _stock_qkv_section(self, qkv, layer_past):
    """Run upstream's QKV and rotary code (modeling_progen.py lines 158-197) for shadow checks."""
    mp = _mp()
    S = _stock()
    mp_num = 8
    qkv_split = qkv.reshape(qkv.shape[:-1] + (mp_num, -1))
    local_dim = self.head_dim * self.num_attention_heads // mp_num
    query, value, key = torch.split(qkv_split, local_dim, dim=-1)
    query = self._split_heads(query, self.num_attention_heads, self.head_dim, mp_num=mp_num)
    key = self._split_heads(key, self.num_attention_heads, self.head_dim, mp_num=mp_num)
    value = self._split_heads(value, self.num_attention_heads, self.head_dim, mp_num=mp_num)
    value = value.permute(0, 2, 1, 3)
    seq_len = key.shape[1]
    offset = 0
    if layer_past is not None:
        offset = layer_past[0].shape[-2]
        seq_len += offset
    k_rot = key[:, :, :, : self.rotary_dim]
    k_pass = key[:, :, :, self.rotary_dim :]
    q_rot = query[:, :, :, : self.rotary_dim]
    q_pass = query[:, :, :, self.rotary_dim :]
    sincos = S["fixed_pos_embedding"](k_rot, 1, seq_len=seq_len)
    k_rot = S["apply_rotary_pos_emb"](k_rot, sincos, offset=offset)
    q_rot = S["apply_rotary_pos_emb"](q_rot, sincos, offset=offset)
    key = torch.cat([k_rot, k_pass], dim=-1)
    query = torch.cat([q_rot, q_pass], dim=-1)
    key = key.permute(0, 2, 1, 3)
    query = query.permute(0, 2, 1, 3)
    return query, key, value


def qkv_heads_rotary(self, qkv: torch.Tensor, layer_past=None, q_out=None, k_out=None, v_out=None):
    """Split `qkv` and apply rotary embeddings to the query and key.

    Returns [B, H, L, hd] views of contiguous [B, L, H, hd] buffers, with query and key in fp32.
    Optional `*_out` buffers [B, L, H, hd] with unit stride on hd replace the allocations.
    """
    B, L = qkv.shape[0], qkv.shape[1]
    H, hd, rd = self.num_attention_heads, self.head_dim, self.rotary_dim
    if rd is None:
        raise KitRefused("the custom kernels do not support rotary_dim=None")
    offset = 0 if layer_past is None else int(layer_past[0].shape[-2])
    costab, sintab = _tables(self, qkv.device, rd, offset + L)
    query = q_out if q_out is not None else torch.empty((B, L, H, hd), dtype=torch.float32, device=qkv.device)
    key = k_out if k_out is not None else torch.empty((B, L, H, hd), dtype=torch.float32, device=qkv.device)
    value = v_out if v_out is not None else torch.empty((B, L, H, hd), dtype=qkv.dtype, device=qkv.device)
    ext.rotary_split_qkv(qkv, H, hd, rd, offset, costab, sintab, query, key, value)
    CTR["rotary_split_qkv"] += 1
    query = query.permute(0, 2, 1, 3)
    key = key.permute(0, 2, 1, 3)
    value = value.permute(0, 2, 1, 3)
    if _state["shadow"]:
        sq, sk, sv = _stock_qkv_section(self, qkv, layer_past)
        _shadow("rotary_query", query, sq)
        _shadow("rotary_key", key, sk)
        _shadow("rotary_value", value, sv)
    return query, key, value


def _attn_forward_ew(
    self, hidden_states, attention_mask=None, layer_past=None, head_mask=None, use_cache=False, output_attentions=False
):
    if not in_force():
        return type(self).forward(
            self, hidden_states, attention_mask, layer_past, head_mask, use_cache, output_attentions
        )
    qkv = self.qkv_proj(hidden_states)
    query, key, value = qkv_heads_rotary(self, qkv, layer_past)
    if layer_past is not None:
        past_key = layer_past[0]
        past_value = layer_past[1]
        key = torch.cat((past_key, key), dim=-2)
        value = torch.cat((past_value, value), dim=-2)
    if use_cache is True:
        present = (key, value)
    else:
        present = None
    attn_output, attn_weights = self._attn(query, key, value, attention_mask, head_mask)
    attn_output = self._merge_heads(attn_output, self.num_attention_heads, self.head_dim)
    attn_output = self.out_proj(attn_output)
    attn_output = self.resid_dropout(attn_output)
    outputs = (attn_output, present)
    if output_attentions:
        outputs += (attn_weights,)
    return outputs


def _attn_ew(self, query, key, value, attention_mask=None, head_mask=None):
    if not in_force():
        return type(self)._attn(self, query, key, value, attention_mask, head_mask)
    query_length, key_length = query.size(-2), key.size(-2)
    query = query.to(torch.float32)
    key = key.to(torch.float32)
    attn_weights = torch.matmul(query, key.transpose(-1, -2))
    inv_scale, masked_value = glue_scalars(self, attn_weights.dtype)
    if attention_mask is not None and attention_mask.dim() != 4:
        raise KitRefused(
            f"attention_mask has {attention_mask.dim()} dimensions, expected shape (batch, 1, 1, key_length)"
        )
    w = ext.attn_glue(attn_weights.contiguous(), key_length, inv_scale, masked_value, attention_mask)
    CTR["attn_glue"] += 1
    if _state["shadow"]:
        causal_mask = self.bias[:, :, key_length - query_length : key_length, :key_length]
        s = attn_weights / self.scale_attn
        s = torch.where(causal_mask, s, self.masked_bias.to(s.dtype))
        if attention_mask is not None:
            s = s + attention_mask
        _shadow("attn_glue", w, s)
    attn_weights = torch.nn.Softmax(dim=-1)(w)
    attn_weights = attn_weights.to(value.dtype)
    attn_weights = self.attn_dropout(attn_weights)
    if head_mask is not None:
        attn_weights = attn_weights * head_mask
    attn_output = torch.matmul(attn_weights, value)
    return attn_output, attn_weights


def _block_forward_ew(
    self, hidden_states, layer_past=None, attention_mask=None, head_mask=None, use_cache=False, output_attentions=False
):
    if not in_force():
        return type(self).forward(
            self, hidden_states, layer_past, attention_mask, head_mask, use_cache, output_attentions
        )
    residual = hidden_states
    hidden_states = self.ln_1(hidden_states)
    attn_outputs = self.attn(
        hidden_states,
        layer_past=layer_past,
        attention_mask=attention_mask,
        head_mask=head_mask,
        use_cache=use_cache,
        output_attentions=output_attentions,
    )
    attn_output = attn_outputs[0]
    outputs = attn_outputs[1:]
    feed_forward_hidden_states = self.mlp(hidden_states)
    if attn_output.shape != residual.shape or attn_output.dtype != feed_forward_hidden_states.dtype:
        raise KitRefused(
            f"shapes or dtypes do not match in the residual sum: {attn_output.shape}/{attn_output.dtype} vs "
            f"{residual.shape}/{feed_forward_hidden_states.dtype}"
        )
    h = ext.residual_add2(attn_output, feed_forward_hidden_states, residual)
    CTR["residual_add2"] += 1
    if _state["shadow"]:
        _shadow("residual_add2", h, attn_output + feed_forward_hidden_states + residual)
    hidden_states = h
    if use_cache:
        outputs = (hidden_states,) + outputs
    else:
        outputs = (hidden_states,) + outputs[1:]
    return outputs


def _ln_forward_ew(self, input):
    if not in_force():
        return type(self).forward(self, input)
    if torch.is_autocast_enabled() and input.device.type == "cuda":
        x = input.to(torch.float32)
        w, b = _state["ln_fp32"][self]
        CTR["ln_autocast_fp32"] += 1
    else:
        x, w, b = input, self.weight, self.bias
    if x.dtype != w.dtype or x.dtype != b.dtype:
        raise KitRefused(f"LayerNorm dtypes do not match: input {x.dtype}, weight {w.dtype}, bias {b.dtype}")
    if tuple(self.normalized_shape) != (x.shape[-1],):
        raise KitRefused(f"LayerNorm normalized_shape {self.normalized_shape} does not match the input shape {x.shape}")
    y = torch.nn.functional.layer_norm(x, self.normalized_shape, w, b, self.eps)
    CTR["layer_norm"] += 1
    if _state["shadow"]:
        _shadow("layer_norm", y, _stock()["ln_forward"](self, input))
    return y


def in_force() -> bool:
    """Return whether this thread is inside bound()."""
    return _state.get("thread") == threading.get_ident()


def _bind(obj, name, fn):
    _state["bindings"].append((vars(obj), name, types.MethodType(fn, obj)))


def _bind_all(model, cls, name, fn):
    for mod in model.modules():
        if isinstance(mod, cls):
            _bind(mod, name, fn)


@contextlib.contextmanager
def bound():
    """Enable the fused kernels for this thread within a `with` block."""
    if norms := _state["ln_fp32"]:  # The weights may have changed since their float32 copies were last filled.
        with torch.inference_mode():
            torch._foreach_copy_(
                [copy for pair in norms.values() for copy in pair],
                [getattr(ln, name) for ln in norms for name in ("weight", "bias")],
            )
    try:
        _state["thread"] = threading.get_ident()
        for attributes, name, method in _state["bindings"]:
            attributes[name] = method
        yield
    finally:
        _state["thread"] = None
        for attributes, name, _ in _state["bindings"]:
            attributes.pop(name, None)


def apply(model, levers=EXACT_LEVERS, shadow: bool = False) -> dict:
    """Prepare patches of a loaded ProGenForCausalLM for bound() and return a summary."""
    mp = _mp()
    if not isinstance(model, mp.ProGenForCausalLM):
        raise KitRefused(f"expected ProGenForCausalLM, got {type(model)}")
    if model.training:
        raise KitRefused("the model is in training mode")
    if _state["applied"]:
        raise KitRefused("the custom kernels are already applied in this process")
    levers = tuple(levers)
    unknown = set(levers) - set(EXACT_LEVERS)
    if unknown:
        raise KitRefused(f"unknown optimizations: {unknown}")
    S = _stock()
    if (
        S["attn_forward"] is not mp.ProGenAttention.__dict__.get("forward")
        or S["_attn"] is not mp.ProGenAttention.__dict__.get("_attn")
        or S["block_forward"] is not mp.ProGenBlock.__dict__.get("forward")
    ):
        raise KitRefused(
            "the original model classes were already patched; apply the custom kernels before other patches"
        )
    cfg = model.config
    _state.update(
        model=model,
        bindings=[],
        ln_fp32={},
        shadow=bool(shadow),
        n_positions=int(cfg.n_positions),
    )
    n_layer = int(cfg.n_layer)
    n_mlp = n_attn = n_block = n_ln = 0
    if "gelu" in levers:
        if cfg.activation_function != "gelu_new":
            raise KitRefused(f"activation_function is {cfg.activation_function!r}, but only gelu_new is supported")
        acts = [mod.act for mod in model.modules() if isinstance(mod, mp.ProGenMLP)]
        for act in acts:
            if type(act) is not type(S["gelu_new"]) or "forward" in act.__dict__:
                raise KitRefused(
                    f"ProGenMLP.act ({type(act).__name__}) is a different activation or was patched: the GELU kernel "
                    "needs an unmodified transformers.activations.NewGELUActivation (install the transformers "
                    "version listed in environment/requirements.lock)"
                )
        for act in acts:
            _bind(act, "forward", _gelu_ew)
        n_mlp = len(acts)
    if "rotary" in levers:
        for mod in model.modules():
            if isinstance(mod, mp.ProGenAttention):
                if (
                    mod.rotary_dim is None
                    or mod.rotary_dim % 2
                    or mod.rotary_dim > mod.head_dim
                    or mod.num_attention_heads % 8
                ):
                    raise KitRefused(
                        f"unsupported attention shape: rotary_dim={mod.rotary_dim}, head_dim={mod.head_dim}, "
                        f"heads={mod.num_attention_heads}"
                    )
                n_attn += 1
        _bind_all(model, mp.ProGenAttention, "forward", _attn_forward_ew)
    if "glue" in levers:
        _bind_all(model, mp.ProGenAttention, "_attn", _attn_ew)
    if "residual" in levers:
        _bind_all(model, mp.ProGenBlock, "forward", _block_forward_ew)
        n_block = sum(isinstance(m, mp.ProGenBlock) for m in model.modules())
    if "ln" in levers:
        lns = [blk.ln_1 for blk in model.transformer.h] + [model.transformer.ln_f]
        for ln in lns:
            if (
                not isinstance(ln, torch.nn.LayerNorm)
                or ln.weight is None
                or ln.bias is None
                or ln.normalized_shape[-1] % 8
            ):
                raise KitRefused(f"{ln} must be a LayerNorm with a weight, a bias and a size divisible by 8")
            _bind(ln, "forward", _ln_forward_ew)
            _state["ln_fp32"][ln] = [torch.empty_like(p, dtype=torch.float32) for p in (ln.weight, ln.bias)]
            n_ln += 1
    # Precompute values that forwards would otherwise build on first use.
    dev = model.transformer.wte.weight.device
    for mod in model.modules():
        if isinstance(mod, mp.ProGenAttention):
            for dt in (torch.float32, torch.float16):
                glue_scalars(mod, dt)
    if "rotary" in levers and dev.type == "cuda":
        _tables(None, dev, int(cfg.rotary_dim), 1)
    for dt in (torch.float32, torch.float16):
        gelu_scalars(dt)
    _state["applied"] = list(levers)
    CTR.clear()
    return {
        "levers": list(levers),
        "n_layer": n_layer,
        "n_mlp_patched": n_mlp,
        "n_attention": n_attn,
        "n_block_patched": n_block,
        "n_ln_patched": n_ln,
        "shadow": bool(shadow),
        "n_positions": int(cfg.n_positions),
        "head_dim": int(cfg.n_embd // cfg.n_head),
        "rotary_dim": int(cfg.rotary_dim),
    }


def unapply():
    m = _state.get("model")
    if m is not None:
        for mod in m.modules():
            mod.__dict__.pop("_v0_ew_glue", None)
    _state["bindings"].clear()
    _state["ln_fp32"].clear()
    _state["applied"] = []
    _state["shadow"] = False
    _state["tables"].clear()
    _state["scalars"].clear()
    _state["model"] = None
    CTR.clear()


def expected_counts(model, levers=None, autocast: bool = False) -> dict:
    """Return the expected counter increments for one forward under `levers`."""
    levers = _state["applied"] if levers is None else list(levers)
    n = int((model if model is not None else _state["model"]).config.n_layer)
    exp = {}
    if "gelu" in levers:
        exp["gelu_new" if not autocast else "gelu_new_autocast"] = n
    if "rotary" in levers:
        exp["rotary_split_qkv"] = n
    if "residual" in levers:
        exp["residual_add2"] = n
    if "glue" in levers:
        exp["attn_glue"] = n
    if "ln" in levers:
        exp["layer_norm"] = n + 1
    return exp


def counters_snapshot() -> dict:
    return {k: int(v) for k, v in CTR.items()}


def assert_counts(delta: dict, expected: dict, forwards: int = 1):
    bad = {k: (delta.get(k, 0), v * forwards) for k, v in expected.items() if delta.get(k, 0) != v * forwards}
    mism = {k: v for k, v in delta.items() if k.startswith("shadow_mismatch_") and v}
    if bad or mism:
        raise KitRefused(
            f"the custom kernels failed a self-check: wrong call counts {bad}, mismatched outputs {mism}; counted "
            f"{delta}, expected {forwards} x {expected}"
        )

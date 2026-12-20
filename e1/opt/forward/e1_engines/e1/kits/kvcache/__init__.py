# Restates code from Profluent-E1's E1/dynamic_cache.py and E1/model/
# (Copyright 2025 Profluent Bio Inc.).
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): makes fewer
# copies of the cached keys and values.
"""Avoid redundant copies when Profluent-E1 reuses a prefilled KV cache.

Global layers pack the context and new K/V together, then call flash_attn_varlen_func as in
E1.model.flash_attention.flash_attention_func.
"""

from __future__ import annotations

import collections

import torch

KIT = "kvcache"
LEVERS = ("views", "noappend_within", "pack_global")
CTR = collections.Counter()
_R: dict = {
    "installed": False,
    "orig": {},
    "hook": None,
    "model": None,
    "inner": None,
    "fwd": None,
    "layer_types": {},
    "sig": None,
    "slot": None,
}


class KvcacheRefused(RuntimeError):
    """Raised when an install precondition fails."""


class _Fwd:
    """State for one forward pass with a prefilled cache."""

    __slots__ = ("cache", "ctx_len", "active", "stash", "layout")

    def __init__(self, cache, ctx_len, active):
        self.cache, self.ctx_len, self.active = cache, ctx_len, active
        self.stash = {}
        self.layout = None


class _Layout:
    """Varlen attention offsets from `sequence_ids` [B, Lq], reused across global layers."""

    __slots__ = ("B", "Lq", "ident", "qlens", "max_q", "cu_q", "cu_k", "idx_q", "total_q", "ctx_len")

    def __init__(self, sequence_ids: torch.Tensor, ctx_len: int):
        B, Lq = sequence_ids.shape
        valid = sequence_ids != -1
        qlens = [int(x) for x in valid.sum(dim=1).tolist()]
        self.B, self.Lq, self.ctx_len = int(B), int(Lq), int(ctx_len)
        self.qlens = qlens
        self.ident = all(n == Lq for n in qlens)
        self.max_q = max(qlens) if qlens else 0
        self.total_q = sum(qlens)
        dev = sequence_ids.device
        cu_q = [0]
        for n in qlens:
            cu_q.append(cu_q[-1] + n)
        cu_k = [cu_q[b] + b * self.ctx_len for b in range(B + 1)]
        self.cu_q = torch.tensor(cu_q, dtype=torch.int32, device=dev)
        self.cu_k = torch.tensor(cu_k, dtype=torch.int32, device=dev)
        self.idx_q = None if self.ident else torch.nonzero(valid.flatten(), as_tuple=False).flatten()


def _batch_repeat_interleave(self, repeats: int) -> None:
    for i in range(len(self.key_cache)):
        k = self.key_cache[i]
        if not k.numel():
            continue
        v = self.value_cache[i]
        if k.shape[0] == 1 and v.shape[0] == 1:
            # A batch of one can be expanded as a view instead of copied.
            self.key_cache[i] = k.expand(int(repeats), *k.shape[1:])
            self.value_cache[i] = v.expand(int(repeats), *v.shape[1:])
            CTR["views_expand"] += 1
        else:
            self.key_cache[i] = k.repeat_interleave(repeats, dim=0)
            self.value_cache[i] = v.repeat_interleave(repeats, dim=0)
            CTR["stock_repeat_interleave"] += 1


def _is_expanded(t: torch.Tensor) -> bool:
    """Return True if row 0 can be taken as a view without keeping much extra storage alive."""
    if t.dim() < 1 or t.shape[0] < 1:
        return False
    if t.shape[0] > 1:
        return t.stride(0) == 0
    row_bytes = t[0].numel() * t.element_size()
    return t.untyped_storage().nbytes() <= row_bytes + row_bytes // 4


def _batch_select_indices(self, indices) -> None:
    for i in range(len(self.key_cache)):
        k = self.key_cache[i]
        if not k.numel():
            continue
        v = self.value_cache[i]
        n = int(indices.numel()) if torch.is_tensor(indices) else len(indices)
        if n >= 1 and _is_expanded(k) and _is_expanded(v):
            # All rows are identical, so any selection is row 0 repeated.
            self.key_cache[i] = k[:1].expand(n, *k.shape[1:]) if n != 1 else k[:1]
            self.value_cache[i] = v[:1].expand(n, *v.shape[1:]) if n != 1 else v[:1]
            CTR["views_select"] += 1
        else:
            self.key_cache[i] = k[indices, ...]  # Copy so the cache does not keep the prefill batch's storage alive.
            self.value_cache[i] = v[indices, ...]
            CTR["stock_select"] += 1


def _update(self, key_states, value_states, layer_idx: int):
    f = _R["fwd"]
    if (
        f is None
        or not f.active
        or f.cache is not self
        or layer_idx >= len(self.key_cache)
        or not self.key_cache[layer_idx].numel()
    ):
        CTR["stock_update"] += 1
        return _R["orig"]["update"](self, key_states, value_states, layer_idx)
    if _R["layer_types"].get(layer_idx) == "global":
        f.stash[layer_idx] = (self.key_cache[layer_idx], self.value_cache[layer_idx])
        CTR["global_stashed"] += 1
    else:
        CTR["within_noappend"] += 1
    # Skip appending new K/V, since upstream crops the cache back after the forward.
    return key_states, value_states


def _flash_attn_kv(
    self, query_states, key_states, val_states, sequence_ids, attention_args=None, output_attentions=False
):
    f = _R["fwd"]
    ent = f.stash.pop(self.layer_idx, None) if (f is not None and f.active) else None
    if ent is None:
        return _R["orig"]["_flash_attn"](
            self, query_states, key_states, val_states, sequence_ids, attention_args, output_attentions
        )
    from flash_attn import flash_attn_varlen_func
    from E1.model import flash_attention_utils as U

    assert not output_attentions, "Flash attention doesn't support returning attention masks"
    ck, cv = ent
    B, Lq, nh, hd = query_states.shape
    nkv = key_states.shape[2]
    C = int(ck.shape[1])
    lay = f.layout
    if lay is None or lay.B != B or lay.Lq != Lq or lay.ctx_len != C:
        lay = _Layout(sequence_ids, C)
        f.layout = lay
        CTR["layout_computed"] += 1
    total_k = B * C + lay.total_q
    Kp = torch.empty((total_k, nkv, hd), dtype=key_states.dtype, device=key_states.device)
    Vp = torch.empty((total_k, nkv, hd), dtype=val_states.dtype, device=val_states.device)
    if lay.ident:
        Kv, Vv = Kp.view(B, C + Lq, nkv, hd), Vp.view(B, C + Lq, nkv, hd)
        Kv[:, :C].copy_(ck.expand(B, C, nkv, hd) if ck.shape[0] == 1 else ck)
        Vv[:, :C].copy_(cv.expand(B, C, nkv, hd) if cv.shape[0] == 1 else cv)
        Kv[:, C:].copy_(key_states)
        Vv[:, C:].copy_(val_states)
        q = query_states.reshape(B * Lq, nh, hd)
        CTR["global_pack"] += 1
    else:
        s = 0
        for b in range(B):
            n = lay.qlens[b]
            r = b if ck.shape[0] == B else 0
            Kp[s : s + C].copy_(ck[r])
            Vp[s : s + C].copy_(cv[r])
            if n:
                Kp[s + C : s + C + n].copy_(key_states[b, :n])
                Vp[s + C : s + C + n].copy_(val_states[b, :n])
            s += C + n
        q = U.index_first_axis(query_states.reshape(B * Lq, nh, hd), lay.idx_q)
        CTR["global_pack_padded"] += 1
    out = flash_attn_varlen_func(
        q,
        Kp,
        Vp,
        cu_seqlens_q=lay.cu_q,
        cu_seqlens_k=lay.cu_k,
        max_seqlen_q=lay.max_q,
        max_seqlen_k=C + lay.max_q,
        causal=False,
    )
    if lay.ident:
        out = out.view(B, Lq, nh, hd)
    else:
        out = U.pad_input(out, lay.idx_q, B, Lq)
    return out.reshape(B, Lq, self.hidden_size).contiguous(), None


def _slot():
    """Find where to patch `_flash_attn` and return (getter, setter, name)."""
    from E1.model import attention as A

    try:
        from ..attn import adapter as AD
    except Exception:  # pragma: no cover
        AD = None
    if (
        AD is not None
        and AD._S.get("cfg") is not None
        and A.Attention.__dict__.get("_flash_attn") is AD._flash_attn_routed
    ):
        return (
            lambda: AD._S["orig"].get("_flash_attn"),
            lambda fn: AD._S["orig"].__setitem__("_flash_attn", fn),
            "attn_adapter_fallback",
        )
    return (
        lambda: A.Attention.__dict__.get("_flash_attn"),
        lambda fn: setattr(A.Attention, "_flash_attn", fn),
        "Attention._flash_attn",
    )


def _patches_in_force() -> bool:
    from E1 import dynamic_cache as DC

    slot = _R.get("slot")
    return (
        slot is not None
        and slot[0]() is _flash_attn_kv
        and DC.DynamicCache.update is _update
        and DC.DynamicCache.batch_repeat_interleave is _batch_repeat_interleave
        and DC.DynamicCache.batch_select_indices is _batch_select_indices
    )


def _pre_hook(module, args, kwargs):
    from E1.dynamic_cache import DynamicCache
    from E1.model.flash_attention import is_flash_attention_available

    bound = _R["sig"].bind_partial(*args, **kwargs)
    pkv = bound.arguments.get("past_key_values")
    use_cache = bool(bound.arguments.get("use_cache", False))
    CTR["forwards"] += 1
    if pkv is None or not use_cache or not isinstance(pkv, DynamicCache) or pkv.get_seq_length() <= 0:
        _R["fwd"] = None
        return
    CTR["forwards_prefilled"] += 1
    reason = None
    if not _patches_in_force():
        reason = "patches_not_in_force"
    elif not is_flash_attention_available():
        reason = "flash_attn_unavailable"
    elif bool(bound.arguments.get("output_attentions", False)):
        reason = "output_attentions"
    if reason is not None:
        CTR[f"forwards_stock:{reason}"] += 1
        _R["fwd"] = _Fwd(pkv, int(pkv.get_seq_length()), active=False)
        return
    _R["fwd"] = _Fwd(pkv, int(pkv.get_seq_length()), active=True)


def _post_hook(module, args, kwargs, output):
    f = _R["fwd"]
    _R["fwd"] = None
    if f is not None and f.stash:
        # Results would be silently wrong if a global layer bypassed the packed attention.
        raise RuntimeError(
            f"{len(f.stash)} global attention layer(s) skipped the optimized KV cache, so the results could be wrong"
        )


def _inner_model(model):
    import E1.modeling as M

    if isinstance(model, M.E1Model):
        return model
    inner = getattr(model, "model", None)
    if isinstance(inner, M.E1Model):
        return inner
    raise KvcacheRefused(f"No E1Model found in {type(model).__name__}")


def install(model) -> dict:
    """Patch DynamicCache and `_flash_attn`, and hook the inner E1Model.

    Raises KvcacheRefused if the kit cannot be installed.
    """
    import inspect
    import E1.modeling as M
    from E1 import dynamic_cache as DC
    from E1.model.attention import AttentionLayerType

    if _R["installed"]:
        raise KvcacheRefused("The KV cache optimizations are already installed in this process")
    inner = _inner_model(model)
    types = {}
    for layer in inner.layers:
        att = layer.norm_attn_norm.self_attn
        types[int(att.layer_idx)] = "global" if att.layer_type == AttentionLayerType.GLOBAL else "within"
    slot = _slot()
    below = slot[0]()
    if below is None:
        raise KvcacheRefused(f"Can't install the KV cache optimizations: _flash_attn not found at {slot[2]}")
    _R["orig"] = {
        "update": DC.DynamicCache.update,
        "batch_repeat_interleave": DC.DynamicCache.batch_repeat_interleave,
        "batch_select_indices": DC.DynamicCache.batch_select_indices,
        "_flash_attn": below,
    }
    _R["slot"] = slot
    DC.DynamicCache.update = _update
    DC.DynamicCache.batch_repeat_interleave = _batch_repeat_interleave
    DC.DynamicCache.batch_select_indices = _batch_select_indices
    slot[1](_flash_attn_kv)
    _R["sig"] = inspect.signature(M.E1Model.forward)
    _R["hook"] = (
        inner.register_forward_pre_hook(_pre_hook, with_kwargs=True),
        inner.register_forward_hook(_post_hook, with_kwargs=True),
    )
    _R.update(installed=True, model=model, inner=inner, layer_types=types, fwd=None)
    CTR.clear()
    return {
        "kit": KIT,
        "levers": list(LEVERS),
        "n_global": sum(1 for t in types.values() if t == "global"),
        "n_within": sum(1 for t in types.values() if t == "within"),
        "slot": slot[2],
        "over": getattr(below, "__name__", str(below)),
    }


def uninstall() -> None:
    if not _R["installed"]:
        return
    from E1 import dynamic_cache as DC
    from E1.model import attention as A

    o = _R["orig"]
    DC.DynamicCache.update = o["update"]
    DC.DynamicCache.batch_repeat_interleave = o["batch_repeat_interleave"]
    DC.DynamicCache.batch_select_indices = o["batch_select_indices"]
    slot = _R.get("slot")
    if slot is not None and slot[0]() is _flash_attn_kv:
        slot[1](o["_flash_attn"])
    elif A.Attention.__dict__.get("_flash_attn") is _flash_attn_kv:
        A.Attention._flash_attn = o["_flash_attn"]
    for h in _R["hook"] or ():
        try:
            h.remove()
        except Exception:
            pass
    _R.update(
        installed=False, orig={}, hook=None, model=None, inner=None, fwd=None, layer_types={}, sig=None, slot=None
    )


def in_force() -> bool:
    return bool(_R["installed"]) and _patches_in_force()


def counters() -> dict:
    return {k: int(v) for k, v in CTR.items()}


def is_pristine() -> dict:
    """Report which methods are not currently patched by this kit."""
    from E1 import dynamic_cache as DC
    from E1.model import attention as A

    try:
        from ..attn import adapter as AD

        below_adapter = AD._S.get("orig", {}).get("_flash_attn") is _flash_attn_kv
    except Exception:
        below_adapter = False
    return {
        "update": DC.DynamicCache.update is not _update,
        "batch_repeat_interleave": DC.DynamicCache.batch_repeat_interleave is not _batch_repeat_interleave,
        "batch_select_indices": DC.DynamicCache.batch_select_indices is not _batch_select_indices,
        "_flash_attn": A.Attention.__dict__.get("_flash_attn") is not _flash_attn_kv and not below_adapter,
    }

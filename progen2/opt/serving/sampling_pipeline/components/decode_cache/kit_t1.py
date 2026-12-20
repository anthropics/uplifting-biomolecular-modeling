# Parts are from ProGen2's modeling_progen.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): attention uses cached rotary tables
# and a static KV cache.
"""Exact ProGen2 decode optimizations: cached rotary tables and a static KV cache."""

import contextlib
import threading
import types

import torch
from models.progen import modeling_progen as mp

_ORIG = dict(
    fixed_pos_embedding=mp.fixed_pos_embedding,
    apply_rotary_pos_emb=mp.apply_rotary_pos_emb,
    attn_forward=mp.ProGenAttention.forward,
)


class _State:
    def __init__(self):
        self.level = None
        self.max_slots = None
        self.rot = {}
        self.rot_il = {}
        self.device = "cuda:0"
        self.kv = {}  # (id(attn), B) -> (K cache, V cache)
        self.batches = set()
        self.stats = dict(rot_hits=0, rot_builds=0, allocations=0)


S = _State()


def _rot_tables(x, dim, seq_len):
    key = (str(x.device), dim)
    ent = S.rot.get(key)
    if ent is None or ent[0].shape[0] < seq_len:
        L = max(seq_len, S.max_slots)
        sin, cos = _ORIG["fixed_pos_embedding"](x, 1, seq_len=L)
        S.rot[key] = (sin, cos)
        S.rot_il[key] = (sin.repeat_interleave(2, -1), cos.repeat_interleave(2, -1))
        S.stats["rot_builds"] += 1
        ent = S.rot[key]
    S.stats["rot_hits"] += 1
    return ent


def fixed_pos_embedding_cached(x, seq_dim=1, seq_len=None):
    dim = x.shape[-1]
    if seq_len is None:
        seq_len = x.shape[seq_dim]
    sin, cos = _rot_tables(x, dim, seq_len)
    return sin[:seq_len], cos[:seq_len]


def apply_rotary_pos_emb_cached(x, sincos, offset=0):
    dim = x.shape[-1]
    key = (str(x.device), dim)
    sin_il, cos_il = S.rot_il[key]
    n = x.shape[1]
    sin = sin_il[None, offset : n + offset, None, :]
    cos = cos_il[None, offset : n + offset, None, :]
    return (x * cos) + (mp.rotate_every_two(x) * sin)


def _static_kv(attn, B, H, hd, kdt, vdt, device):
    key = (id(attn), B)
    ent = S.kv.get(key)
    if ent is None:
        with torch.inference_mode(False):  # Keep the caches writable outside inference mode.
            kc = torch.zeros((B, H, S.max_slots, hd), dtype=kdt, device=device)
            vc = torch.zeros((B, H, S.max_slots, hd), dtype=vdt, device=device)
        S.kv[key] = (kc, vc)
        ent = S.kv[key]
    return ent


def attn_forward_static(
    self, hidden_states, attention_mask=None, layer_past=None, head_mask=None, use_cache=False, output_attentions=False
):
    qkv = self.qkv_proj(hidden_states)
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
    if self.rotary_dim is not None:
        k_rot = key[:, :, :, : self.rotary_dim]
        k_pass = key[:, :, :, self.rotary_dim :]
        q_rot = query[:, :, :, : self.rotary_dim]
        q_pass = query[:, :, :, self.rotary_dim :]
        sincos = fixed_pos_embedding_cached(k_rot, 1, seq_len=seq_len)
        k_rot = apply_rotary_pos_emb_cached(k_rot, sincos, offset=offset)
        q_rot = apply_rotary_pos_emb_cached(q_rot, sincos, offset=offset)
        key = torch.cat([k_rot, k_pass], dim=-1)
        query = torch.cat([q_rot, q_pass], dim=-1)
    else:
        sincos = fixed_pos_embedding_cached(key, 1, seq_len=seq_len)
        key = apply_rotary_pos_emb_cached(key, sincos, offset=offset)
        query = apply_rotary_pos_emb_cached(query, sincos, offset=offset)
    key = key.permute(0, 2, 1, 3)
    query = query.permute(0, 2, 1, 3)
    B, H, T, hd = key.shape
    assert offset + T <= S.max_slots, (
        f"the key/value cache is full: {offset} + {T} tokens exceed its size of {S.max_slots}"
    )
    # Cache K in float32 as upstream does, and V in the model's dtype.
    kc, vc = _static_kv(self, B, H, hd, KEY_SLOT_DTYPE, self.qkv_proj.weight.dtype, key.device)
    kc[:, :, offset : offset + T].copy_(key)
    vc[:, :, offset : offset + T].copy_(value)
    if layer_past is None:
        k_use, v_use = key, value
    else:
        k_use, v_use = kc[:, :, : offset + T], vc[:, :, : offset + T]
    if use_cache is True:
        present = (kc[:, :, : offset + T], vc[:, :, : offset + T])
    else:
        present = None
    attn_output, attn_weights = self._attn(query, k_use, v_use, attention_mask, head_mask)
    attn_output = self._merge_heads(attn_output, self.num_attention_heads, self.head_dim)
    attn_output = self.out_proj(attn_output)
    attn_output = self.resid_dropout(attn_output)
    outputs = (attn_output, present)
    if output_attentions:
        outputs += (attn_weights,)
    return outputs


@contextlib.contextmanager
def bound(model):
    """Use the static KV cache for attention in `model` on this thread.

    Only the length of `layer_past` is read, so each call must start a new sequence or continue the
    previous one in the same batch order.
    """
    thread = threading.get_ident()

    def forward(attn, *args, **kwargs):
        return (attn_forward_static if threading.get_ident() == thread else type(attn).forward)(attn, *args, **kwargs)

    try:
        for block in model.transformer.h:
            block.attn.forward = types.MethodType(forward, block.attn)
        yield
    finally:
        for block in model.transformer.h:
            vars(block.attn).pop("forward", None)


def install(model, level="t3s", max_slots=1024, batches=(), device="cuda:0"):
    """Set the KV cache length for bound(), and at level `t3s` allocate caches for `batches`."""
    assert level in ("t3", "t3s"), level
    S.level = level
    S.max_slots = max_slots
    S.device = str(device)
    info = dict(level=level, max_slots=max_slots)
    if level == "t3s":
        import time

        t0 = time.perf_counter()
        for B in batches:
            allocate(model, int(B))
        info["alloc_s"] = time.perf_counter() - t0
        info["batches"] = allocated_batches()
        info["kv_bytes_per_sample"] = kv_bytes_per_sample(model)
    info["stats"] = dict(S.stats)
    return info


KEY_SLOT_DTYPE = torch.float32  # K is float32 upstream because the rotary tables are float32.


def kv_bytes_per_sample(model):
    """Return the size in bytes of one sample's static K/V cache at `max_slots` positions."""
    cfg = model.config
    vbytes = next(model.parameters()).element_size()
    return (
        int(cfg.n_layer)
        * int(S.max_slots)
        * int(cfg.n_embd)
        * (torch.empty((), dtype=KEY_SLOT_DTYPE).element_size() + vbytes)
    )


def kv_bytes_held(B=None):
    return sum(
        kc.numel() * kc.element_size() + vc.numel() * vc.element_size()
        for (_, b), (kc, vc) in S.kv.items()
        if B is None or b == B
    )


def allocated_batches():
    return sorted(S.batches | {b for (_, b) in S.kv})


def allocated(B):
    return int(B) in S.batches


def allocate(model, B):
    """Allocate static KV caches for batch size B by running a prefill and one decode step.

    Callers must check free memory first.
    """
    B = int(B)
    if B in S.batches:
        return False
    assert S.level == "t3s", f"call install() with level 't3s' before allocate() (level is {S.level})"
    device = next(model.parameters()).device
    if not all((id(blk.attn), B) in S.kv for blk in model.transformer.h):
        with torch.no_grad(), bound(model):
            ctx = torch.full((B, 1), 3, dtype=torch.long, device=device)
            out = model(input_ids=ctx, use_cache=True, return_dict=True)
            nxt = torch.full((B, 1), 5, dtype=torch.long, device=device)
            model(
                input_ids=nxt,
                past_key_values=out.past_key_values,
                attention_mask=torch.ones((B, 2), dtype=torch.long, device=device),
                use_cache=True,
                return_dict=True,
            )
            del out
    if device.type == "cuda":
        torch.cuda.synchronize()
    S.batches.add(B)
    S.stats["allocations"] = S.stats.get("allocations", 0) + 1
    return True


def release(keep=()):
    """Free KV caches for batch sizes not in `keep` and report what was freed."""
    keep = {int(b) for b in keep}
    n_kv = 0
    dropped = set()
    for key in [k for k in S.kv if k[1] not in keep]:
        del S.kv[key]
        n_kv += 1
        dropped.add(key[1])
    for b in [b for b in S.batches if b not in keep]:
        S.batches.discard(b)
        dropped.add(b)
    if n_kv or dropped:
        import gc

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return {"evicted_kv_entries": n_kv, "released_batches": sorted(dropped)}


def stats():
    return dict(S.stats)


def rotary_table_check(model, max_len, device="cuda:0"):
    """Count sequence lengths where cached rotary tables differ bitwise from upstream."""
    from progen2_engines.compare.bit_equal import bit_equal

    attn = model.transformer.h[0].attn
    dim = attn.rotary_dim
    x = torch.zeros((1, 1, 1, dim), device=device, dtype=next(model.parameters()).dtype)
    ok = 0
    bad = []
    for n in range(1, max_len + 1):
        s0, c0 = _ORIG["fixed_pos_embedding"](x, 1, seq_len=n)
        s1, c1 = fixed_pos_embedding_cached(x, 1, seq_len=n)
        if bit_equal(s0, s1) and bit_equal(c0, c1):
            ok += 1
        else:
            bad.append(n)
    return dict(n=max_len, equal=ok, mismatch_lengths=bad[:20], n_mismatch=len(bad))

# `_apb_forward` is from modeling_esmfold2_common.py in Biohub's fork of transformers (Copyright 2026 Biohub).
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): reuses the pair bias
# between sampling steps, and can run the attention in one kernel.
"""Hoist the pair bias out of ESMFold2's structure-head attention during diffusion sampling.

This replaces AttentionPairBias.forward l.1107-1200. Since z is fixed for a whole
`structure_head.sample()` call, each block's pair bias is computed once per call and reused. Variant
`hoist` is bit-exact. Variant `fused` also runs the attention core in one Triton kernel.

Everything else is upstream's code, verbatim.
"""

from __future__ import annotations

import contextlib
import functools
import types

import torch
import torch.nn.functional as F
from transformers.models.esmfold2 import modeling_esmfold2_common as C

try:
    import triton
    import triton.language as tl

    TRITON_OK, _TRITON_ERR = True, None
except Exception as e:  # noqa: BLE001
    TRITON_OK, _TRITON_ERR = False, e

VARIANTS = ("hoist", "fused")
# 3xTF32 dots keep fp32 accuracy.
DOT_PRECISION = "tf32x3"
BLOCK_M, BLOCK_N, NUM_WARPS, NUM_STAGES = 32, 64, 4, 2


if TRITON_OK:

    @triton.jit
    def _pba_fwd_kernel(
        Q, K, V, BIAS, G, MASK, O,
        sqb, sqn, sqh, sqd, skb, skn, skh, skd, svb, svn, svh, svd,
        sbb, sbh, sbq, sbk, sgb, sgn, sgh, sgd, smb, smk, sob, son, soh, sod,
        NQ, NK, scale, mask_min,
        H: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_GATE: tl.constexpr,
        IP: tl.constexpr,
        LOWP: tl.constexpr,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H).to(tl.int64)
        h = (pid_bh % H).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        m_valid = offs_m < NQ
        d_valid = offs_d < D
        offs_m64 = offs_m.to(tl.int64)
        offs_d64 = offs_d.to(tl.int64)
        q = tl.load(
            Q + b * sqb + h * sqh + offs_m64[:, None] * sqn + offs_d64[None, :] * sqd,
            mask=m_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_M], tl.float32)
        acc = tl.zeros([BLOCK_M, BLOCK_D], tl.float32)
        for start_n in range(0, NK, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < NK
            offs_n64 = offs_n.to(tl.int64)
            kt = tl.load(
                K + b * skb + h * skh + offs_n64[None, :] * skn + offs_d64[:, None] * skd,
                mask=n_valid[None, :] & d_valid[:, None],
                other=0.0,
            )
            if LOWP:
                s = tl.dot(q, kt)
            else:
                s = tl.dot(q, kt, input_precision=IP)
            bias = tl.load(
                BIAS + b * sbb + h * sbh + offs_m64[:, None] * sbq + offs_n64[None, :] * sbk,
                mask=m_valid[:, None] & n_valid[None, :],
                other=0.0,
            )
            s = s * scale + bias.to(tl.float32)
            if HAS_MASK:
                km = tl.load(MASK + b * smb + offs_n64 * smk, mask=n_valid, other=1)
                s = tl.where(km[None, :] != 0, s, s + mask_min)
            # Clamp scores to a finite minimum so fully masked rows match upstream's uniform average, not NaN.
            s = tl.where(n_valid[None, :], tl.maximum(s * LOG2E, -3.0e38), float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(s - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v = tl.load(
                V + b * svb + h * svh + offs_n64[:, None] * svn + offs_d64[None, :] * svd,
                mask=n_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if LOWP:
                acc = tl.dot(p.to(v.dtype), v, acc)
            else:
                acc = tl.dot(p, v, acc, input_precision=IP)
            m_i = m_new
        acc = acc / l_i[:, None]
        if HAS_GATE:
            g = tl.load(
                G + b * sgb + h * sgh + offs_m64[:, None] * sgn + offs_d64[None, :] * sgd,
                mask=m_valid[:, None] & d_valid[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc * (1.0 / (1.0 + tl.exp2(-g * LOG2E)))
        tl.store(
            O + b * sob + h * soh + offs_m64[:, None] * son + offs_d64[None, :] * sod,
            acc.to(O.dtype.element_ty),
            mask=m_valid[:, None] & d_valid[None, :],
        )


def fused_attention_core(q, k, v, bias_bhqk, gate_raw=None, key_mask=None, scale=None, mask_min=None):
    """Run gated attention with an additive pair bias.

    q, gate_raw: [B, NQ, H, D]. k, v: [B, NK, H, D]. bias_bhqk: [B, H, NQ, NK]. Returns [B, NQ, H, D].
    """
    if not TRITON_OK:
        raise RuntimeError(f"triton unavailable: {_TRITON_ERR!r}")
    B, NQ, H, D = q.shape
    NK = k.shape[1]
    assert k.shape == (B, NK, H, D) and v.shape == (B, NK, H, D), (q.shape, k.shape, v.shape)
    assert bias_bhqk.shape == (B, H, NQ, NK), (bias_bhqk.shape, (B, H, NQ, NK))
    assert q.dtype == k.dtype == v.dtype and q.dtype in (torch.float32, torch.bfloat16, torch.float16)
    lowp = q.dtype != torch.float32
    scale = float(D**-0.5) if scale is None else float(scale)
    mask_min = float(torch.finfo(torch.float32 if not lowp else q.dtype).min) if mask_min is None else float(mask_min)
    out = torch.empty((B, NQ, H, D), device=q.device, dtype=q.dtype)
    BLOCK_D = max(16, triton.next_power_of_2(D))
    has_mask = key_mask is not None
    has_gate = gate_raw is not None
    km = key_mask if has_mask else q
    if has_mask and km.dtype == torch.bool:
        km = km.to(torch.uint8)
    g = gate_raw if has_gate else q
    grid = (triton.cdiv(NQ, BLOCK_M), B * H)
    _pba_fwd_kernel[grid](
        q, k, v, bias_bhqk, g, km, out,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        bias_bhqk.stride(0), bias_bhqk.stride(1), bias_bhqk.stride(2), bias_bhqk.stride(3),
        g.stride(0), g.stride(1), g.stride(2), g.stride(3),
        km.stride(0) if has_mask else 0, km.stride(1) if has_mask else 0,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        NQ, NK, scale, mask_min,
        H=H,
        D=D,
        BLOCK_D=BLOCK_D,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        HAS_MASK=has_mask,
        HAS_GATE=has_gate,
        IP=DOT_PRECISION,
        LOWP=lowp,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
    )
    return out


# The patched AttentionPairBias.forward (upstream's control flow, with the two changes marked
# "Optimization") is `_apb_forward` below.
class _State:
    def __init__(self, variant: str):
        self.variant = variant
        self.blocks: list = []
        self.in_sample = 0
        self.stats = dict(
            served=0, computed=0, unscoped=0, fused_calls=0, fallback_grad=0, fallback_shape=0, stock_cueq=0
        )


@contextlib.contextmanager
def bias_scope(module_or_state):
    """Enable pair-bias caching in this scope and clear the caches on outermost exit."""
    st: _State = module_or_state if isinstance(module_or_state, _State) else module_or_state._pba_state
    st.in_sample += 1
    try:
        yield st
    finally:
        st.in_sample -= 1
        if st.in_sample <= 0:
            for blk in st.blocks:
                blk._pba_cache = None


def _version(z) -> int:
    """Return z's version counter, or -1 for inference tensors.

    Inference tensors do not track versions, so the cache relies on z never being modified in place.
    """
    return -1 if z.is_inference() else z._version


def _cached_bias(self, st: _State, z, key: str, make):
    """Return the block's pair bias for z, cached only inside a bias scope.

    The cache holds a reference to z so its identity cannot be reused by another tensor.
    """
    if st.in_sample <= 0:
        st.stats["unscoped"] += 1
        return make()
    ent = getattr(self, "_pba_cache", None)
    if ent is not None and ent[0] == key and ent[1] is z and ent[2] == _version(z):
        st.stats["served"] += 1
        return ent[3]
    bias = make()
    self._pba_cache = (key, z, _version(z), bias)
    st.stats["computed"] += 1
    return bias


def _apb_forward(self, a, s, z, beta=0.0, attention_mask=None, num_diffusion_samples: int = 1):
    st: _State = self._pba_state
    bsz, n_queries, d_model = a.shape
    if torch.is_grad_enabled():
        st.stats["fallback_grad"] += 1
        return self._pba_orig_forward(a, s, z, beta, attention_mask, num_diffusion_samples)
    if z.dim() != 4 or (z.shape[0] != bsz and num_diffusion_samples > 1) or not hasattr(self, "pair_bias_proj"):
        st.stats["fallback_shape"] += 1
        return self._pba_orig_forward(a, s, z, beta, attention_mask, num_diffusion_samples)
    use_fused_bias = self._can_use_fused_pair_bias(z, n_queries, beta)
    if not use_fused_bias and self._can_use_cueq_pair_bias(z, n_queries, beta):
        st.stats["stock_cueq"] += 1  # Run the cuEquivariance op, as upstream dispatches it.
        return self._pba_orig_forward(a, s, z, beta, attention_mask, num_diffusion_samples)

    # Upstream's prologue starts here, verbatim.
    if s is not None:
        x = self.adaln(a, s)
    else:
        x = self.pre_norm(a)
    n_keys = x.shape[1]
    q = self.q_proj(x).view(bsz, n_queries, self.num_heads, self.head_dim)
    kv = self.kv_proj(x)
    k, v = kv.chunk(2, dim=-1)
    k = k.view(bsz, n_keys, self.num_heads, self.head_dim)
    v = v.view(bsz, n_keys, self.num_heads, self.head_dim)
    if attention_mask is not None and attention_mask.shape[0] != bsz and num_diffusion_samples > 1:
        attention_mask = attention_mask.repeat_interleave(num_diffusion_samples, dim=0)

    if use_fused_bias:
        kernel_mask = (
            attention_mask
            if attention_mask is not None
            else torch.ones(bsz, n_queries, device=a.device, dtype=torch.bool)
        )

        def make_fused():
            pair_norm_w = self.pair_norm.weight
            pair_norm_b = self.pair_norm.bias if self.pair_norm.bias is not None else torch.zeros_like(pair_norm_w)
            z_bf = z if z.dtype == torch.bfloat16 else z.to(torch.bfloat16)
            return C._fused_pair_bias(
                z_bf,
                kernel_mask,
                self.pair_bias_proj.weight,
                num_heads=self.num_heads,
                pair_norm_w=pair_norm_w,
                pair_norm_b=pair_norm_b,
            )

        bias = _cached_bias(self, st, z, "fused", make_fused)  # Optimization: hoisted pair bias.
        if st.variant == "fused":
            st.stats["fused_calls"] += 1
            ctx = fused_attention_core(
                q,
                k,
                v,
                bias,
                gate_raw=self.g_proj(x).view(bsz, n_queries, self.num_heads, self.head_dim),
                key_mask=None,
                scale=self.scale,
            )  # Optimization: fused attention core.
            out = self.out_proj(ctx.view(bsz, n_queries, d_model))
        else:
            attn_out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=bias.to(q.dtype)
            )
            g = torch.sigmoid(self.g_proj(x)).view(bsz, n_queries, self.num_heads, self.head_dim)
            ctx = g * attn_out.transpose(1, 2)
            out = self.out_proj(ctx.reshape(bsz, n_queries, d_model))
        if s is not None:
            out = torch.sigmoid(self.out_gate(s)) * out
        return out

    # With backend `None`, or cuEquivariance up to 750 queries, upstream runs the eager einsum
    # attention in the else branch below.
    if st.variant == "fused":

        def make_bhqk():
            return self.pair_bias_proj(self.pair_norm(z)).permute(0, 3, 1, 2).contiguous()

        bias = _cached_bias(self, st, z, "bhqk", make_bhqk)  # Optimization: hoisted pair bias.
        st.stats["fused_calls"] += 1
        mask_min = float(torch.finfo(q.dtype).min)
        ctx = fused_attention_core(
            q,
            k,
            v,
            bias,
            gate_raw=self.g_proj(x).view(bsz, n_queries, self.num_heads, self.head_dim),
            key_mask=(attention_mask.bool() if attention_mask is not None else None),
            scale=self.scale,
            mask_min=mask_min,
        )  # Optimization: fused attention core.
        out = self.out_proj(ctx.view(bsz, n_queries, d_model))
    else:
        g = torch.sigmoid(self.g_proj(x)).view(bsz, n_queries, self.num_heads, self.head_dim)
        logits = torch.einsum("... i h d, ... j h d -> ... i j h", q, k) * self.scale
        # Optimization: hoisted pair bias.
        pair_bias = _cached_bias(self, st, z, "eager", lambda: self.pair_bias_proj(self.pair_norm(z)))
        logits = logits + pair_bias.to(dtype=logits.dtype)
        if attention_mask is not None:
            min_val = torch.finfo(logits.dtype).min
            mask_bias = torch.where(attention_mask.bool()[:, None, :, None], 0.0, min_val)
            logits = logits + mask_bias.to(dtype=logits.dtype)
        attn = torch.softmax(logits, dim=-2).to(dtype=v.dtype)
        ctx = torch.einsum("... i j h, ... j h d -> ... i h d", attn, v)
        ctx = g * ctx
        out = self.out_proj(ctx.reshape(bsz, n_queries, d_model))
    if s is not None:
        out = torch.sigmoid(self.out_gate(s)) * out
    return out


def _scoped_sample_for(st, w, *args, **kwargs):
    with bias_scope(st):
        return w._ef2_prev(*args, **kwargs)


# Other optimizations may also wrap sample(). Wrappers chain via `_ef2_prev` and are identified by
# `_ef2_tag`, as in ef2_sampler_graph.
TAG = "ef2_pairbias_attn"


class _Wrapped:
    def __init__(self, fn, prev, tag, obj):
        self.fn, self._ef2_prev, self._ef2_tag, self.obj = fn, prev, tag, obj

    def __call__(self, *a, **kw):
        return self.fn(self, *a, **kw)


def _wrap_method(obj, name: str, fn, tag: str) -> None:
    setattr(obj, name, _Wrapped(fn, getattr(obj, name), tag, obj))


def _unwrap_method(obj, name: str, tag: str) -> bool:
    cur, parent = getattr(obj, name, None), None
    while cur is not None and getattr(cur, "_ef2_tag", None) != tag:
        parent, cur = cur, getattr(cur, "_ef2_prev", None)
    if cur is None:
        return False
    if parent is not None:
        parent._ef2_prev = cur._ef2_prev
    elif getattr(cur._ef2_prev, "_ef2_tag", None) is None and name in vars(obj):
        delattr(obj, name)
    else:
        setattr(obj, name, cur._ef2_prev)
    return True


def _structure_heads(model):
    heads = [m for m in model.modules() if isinstance(m, C.DiffusionStructureHead)]
    if isinstance(model, C.DiffusionStructureHead) and model not in heads:
        heads.insert(0, model)
    return heads


def enable(model: torch.nn.Module, variant: str = "hoist") -> _State:
    """Patch AttentionPairBias blocks and cache pair bias within each sample() call.

    variant is 'hoist' (exact) or 'fused'.
    """
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}, got {variant!r}")
    if variant == "fused" and not TRITON_OK:
        raise RuntimeError(f"variant 'fused' requires Triton, which failed to import: {_TRITON_ERR!r}")
    if hasattr(model, "_pba_state"):
        if model._pba_state.variant != variant:
            raise RuntimeError(
                f"ef2_pairbias_attn already enabled with variant {model._pba_state.variant!r}; disable(model) first"
            )
        return model._pba_state
    st = _State(variant)
    st.blocks = [m for m in model.modules() if isinstance(m, C.AttentionPairBias)]
    if not st.blocks:
        raise RuntimeError("no AttentionPairBias module in this model: nothing to patch")
    for blk in st.blocks:
        blk._pba_state, blk._pba_cache = st, None
        blk._pba_orig_forward = blk.forward
        blk.forward = types.MethodType(_apb_forward, blk)
    for sh in _structure_heads(model):
        scoped = functools.partial(_scoped_sample_for, st)
        _wrap_method(sh, "sample", scoped, TAG)
    model._pba_state = st
    return st


def disable(model: torch.nn.Module) -> None:
    for sh in _structure_heads(model):
        _unwrap_method(sh, "sample", TAG)
    for blk in [m for m in model.modules() if isinstance(m, C.AttentionPairBias)]:
        if hasattr(blk, "_pba_orig_forward"):
            blk.forward = blk._pba_orig_forward
            del blk._pba_orig_forward
        for n in ("_pba_state", "_pba_cache"):
            if hasattr(blk, n):
                delattr(blk, n)
    if hasattr(model, "_pba_state"):
        del model._pba_state


def describe(model) -> str:
    st = getattr(model, "_pba_state", None)
    if st is None:
        return "pairbias_attn=off"
    n = len(st.blocks)
    s = st.stats
    fb = s["fallback_grad"] + s["fallback_shape"]
    return (
        f"pairbias_attn variant={st.variant} blocks={n} served={s['served']} computed={s['computed']} "
        f"unscoped={s['unscoped']} fused_calls={s['fused_calls']} stock_cueq={s['stock_cueq']} fallback={fb}"
    )

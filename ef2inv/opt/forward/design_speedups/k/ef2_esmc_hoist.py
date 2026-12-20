"""Compute ESMC hidden states for the last chain only, reusing the other chains' states.

Attention is masked per chain and the other modules are row-wise, so the earlier chains' states stay
fixed. Install after `ef2_esmc_graph` so that this wrapper is the outer one. Calls made while
another graph is being captured must go to the inner forward.

The reduced pass runs the row-wise kernels on the last chain's rows only. Compared with the full
pass, it is Exact on the pinned stack because the per-row arithmetic of those kernels does not
depend on the number of rows (TE LayerNormLinear / Linear / LayerNormMLP, torch LayerNorm, the
rotary: tensor-equal on a row subset at 195 / 431 / 700 tokens) and masked SDPA is per-query-row
invariant when the key columns keep their positions.

PER CARD: the row-count invariance is a property of the kernels the stack selects on the device, so
the lever installs only on a compute capability listed in `PROVEN_CC` (sm_90: every module
tensor-equal on a row subset at 199-804 positions); on any other capability it STEPS ASIDE BY NAME
at enable — the trunk's forward is left untouched, `stats()` reports
`stepped_aside='cc_unproven:sm_NN'`, served 0 (sm_80, A100: TransformerEngine's cuBLASLt GEMMs pick
their algorithm by row count there — `layernorm_qkv` / `out_proj` / the MLP differ between 82 and
199-435 rows by up to 1 bf16 ulp of the activations, so no reduced pass reproduces the full pass's
bits; SDPA and the LayerNorms are row-invariant on both cards).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

_ATTR = "_ef2_esmc_hoist"
NAME = "ef2_esmc_hoist"
KWARGS = frozenset(("input_ids", "sequence_id", "output_hidden_states"))
POOL_BYTES = 0.75 * float(2**30)  # Memory reserved for cached hidden states, buffers and the graph pool.

# Compute capabilities where the reduced pass is expected to be bit-identical to the full pass.
#
# The hoist is not installed on other capabilities. The two passes differ on (8, 0) A100:
# TransformerEngine LayerNormLinear / Linear / LayerNormMLP through cuBLASLt choose their GEMM
# algorithm by row count, so a row subset differs from the full pass by up to one bf16 ulp from
# block 0 on; SDPA / LayerNorm are equal.
PROVEN_CC = {
    (
        9,
        0,
    ): (
        "sm_90 (H100 / H200): TE LayerNormLinear, Linear, LayerNormMLP, torch LayerNorm, the rotary and masked SDPA "
        "tensor-equal on a row subset at 199 / 435 / 704 / 804 positions"
    ),
}


def cc_word(cc) -> str:
    return f"sm_{int(cc[0])}{int(cc[1])}"


def cc_route(cc=None):
    if cc is None:
        if not torch.cuda.is_available():
            return False, None
        cc = torch.cuda.get_device_capability()
    cc = (int(cc[0]), int(cc[1]))
    return cc in PROVEN_CC, cc_word(cc)


def live_block(ids: np.ndarray, seq: np.ndarray):
    """Return the last chain's start position and a cache key, or (None, reason) if unsupported."""
    if ids.ndim != 2 or seq.shape != ids.shape or ids.shape[1] < 2:
        return None, "layout"
    if (seq < 0).any():
        return None, "layout"
    last = seq[:, -1:]
    live = seq == last
    b0s = live.argmax(axis=1)
    b0 = int(b0s[0])
    if b0 <= 0 or not (b0s == b0).all():
        return None, "layout"
    if not live[:, b0:].all() or live[:, :b0].any():
        return None, "layout"
    return b0, ids[:, :b0].tobytes() + b"|" + seq.tobytes()


def structure_problem(esmc) -> str | None:
    try:
        from transformers.models.esmc import modeling_esmc as ME
    except Exception as e:  # noqa: BLE001
        return f"import:{type(e).__name__}"
    if not isinstance(esmc, ME.ESMCModel):
        return f"type:{type(esmc).__name__}"
    if getattr(esmc, "_use_flash_attn", False):
        return "flash_attn_varlen"
    if len(getattr(esmc, "_sae_models", {}) or {}):
        return "sae"
    if getattr(esmc.config, "output_attentions", False):
        return "output_attentions"
    tr = getattr(esmc, "transformer", None)
    if tr is None or not hasattr(tr, "blocks") or not hasattr(tr, "norm") or not hasattr(esmc, "embed"):
        return "modules"
    for blk in tr.blocks:
        at = getattr(blk, "attn", None)
        if type(at) is not ME.MultiHeadAttention or type(getattr(at, "rotary", None)) is not ME.RotaryEmbedding:
            return f"attn:{type(at).__name__}"
        if (
            not all(hasattr(at, n) for n in ("layernorm_qkv", "q_ln", "k_ln", "out_proj", "n_heads", "d_head"))
            or not hasattr(blk, "ffn")
            or not hasattr(blk, "scaling_factor")
        ):
            return "attn_modules"
    return None


class _Entry:
    """Cached hidden states, buffers and CUDA graph for one call signature."""

    def __init__(self, B, L, b0, ids_like, seq, n_states, d_model):
        self.B, self.L, self.b0 = B, L, b0
        self.key_bytes = None
        self.ids_live = torch.zeros((B, L - b0), dtype=ids_like.dtype, device=ids_like.device)
        self.mask = (seq[:, b0:].unsqueeze(-1) == seq.unsqueeze(-2)).unsqueeze(1).contiguous()  # [B, 1, L-b0, L]
        self.hs = None  # [n_states, B, L, D]
        self.kv = {}  # dtype -> (k, v) [B, L, D], zero-filled.
        self.graph = None
        self.anchored = False
        self.n_anchor = 0
        self.n_states, self.d_model = n_states, d_model


class _Hoist:
    def __init__(self, esmc, inner, anchor=1, graphs=True, n_warmup=2, max_entries=2, cc=None):
        self.esmc, self.inner = esmc, inner
        self.anchor, self.graphs, self.n_warmup, self.max_entries = (
            int(anchor),
            bool(graphs),
            int(n_warmup),
            int(max_entries),
        )
        self.entries = {}
        self.installed = False
        proven, self.cc = cc_route(cc) if (cc is not None or torch.cuda.is_available()) else (True, None)
        self.stepped_aside = None if proven else f"cc_unproven:{self.cc}"
        problem = structure_problem(esmc)
        self.off = None if problem is None else f"structure:{problem}"
        self.stats = dict(served=0, full=0, anchored=0, captures=0, replays=0, fallback={})
        self.live = None

    def _fb(self, word, n=1):
        self.stats["fallback"][word] = self.stats["fallback"].get(word, 0) + n

    def _switch_off(self, word):
        self.off = word
        self.entries.clear()

    # Run the ESMC layers on the last chain's tokens, keeping keys at their original positions.
    def _reduced(self, ent: _Entry):
        esmc, tr = self.esmc, self.esmc.transformer
        B, L, b0 = ent.B, ent.L, ent.b0
        nl = L - b0
        hs = ent.hs
        x = esmc.embed(ent.ids_live)
        for i, blk in enumerate(tr.blocks):
            hs[i, :, b0:].copy_(x)
            at = blk.attn
            H, Dh = at.n_heads, at.d_head
            qkv = at.layernorm_qkv(x)
            q, k, v = torch.chunk(qkv, 3, dim=-1)
            q = at.q_ln(q).to(q.dtype)
            k = at.k_ln(k).to(q.dtype)
            # Follows MultiHeadAttention._apply_rotary, at the rows' original positions.
            q = q.unflatten(-1, (H, Dh))
            k = k.unflatten(-1, (H, Dh))
            q, k = at.rotary(q, k, seqlen_offset=b0)
            q = q.flatten(-2, -1)
            k = k.flatten(-2, -1)
            bufs = ent.kv.get(k.dtype)
            if bufs is None:
                bufs = (
                    torch.zeros((B, L, H * Dh), dtype=k.dtype, device=k.device),
                    torch.zeros((B, L, H * Dh), dtype=k.dtype, device=k.device),
                )
                ent.kv[k.dtype] = bufs
            kp, vp = bufs
            kp[:, b0:].copy_(k)
            vp[:, b0:].copy_(v)
            # Follows _scaled_dot_product_attention's masked branch for the last chain's query rows.
            q4 = q.view(B, nl, H, -1).transpose(1, 2)
            k4 = kp.view(B, L, H, -1).transpose(1, 2)
            v4 = vp.view(B, L, H, -1).transpose(1, 2)
            ctx = F.scaled_dot_product_attention(q4, k4, v4, ent.mask)
            _, h, _, d_out = ctx.shape
            ctx = ctx.transpose(1, 2).reshape(B, nl, h * d_out)
            attn_out = at.out_proj(ctx)
            x = x + attn_out / blk.scaling_factor  # Residual updates as in UnifiedTransformerBlock.forward.
            x = x + blk.ffn(x) / blk.scaling_factor
        hs[len(tr.blocks), :, b0:].copy_(tr.norm(x))

    def _capture(self, ent: _Entry):
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(self.n_warmup):
                self._reduced(ent)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._reduced(ent)
        torch.cuda.synchronize()
        ent.graph = g
        # Hold references to the rotary tables the graph reads so a longer input can't free them.
        ent.tables = [(m._cos_cached, m._sin_cached) for m in self.esmc.modules() if hasattr(m, "_cos_cached")]
        self.stats["captures"] += 1

    def _output(self, ent: _Entry):
        from transformers.models.esmc.modeling_esmc import ESMCOutput

        return ESMCOutput(last_hidden_state=ent.hs[-1], hidden_states=ent.hs, sae_outputs=None, attentions=None)

    def __call__(self, *args, **kw):
        if self.off is not None:
            self._fb(self.off)
            return self.inner(*args, **kw)
        input_ids = kw.get("input_ids", args[0] if args else None)
        sequence_id = kw.get("sequence_id")
        ohs = kw.get("output_hidden_states")
        if torch.is_grad_enabled():
            self._fb("grad")
            return self.inner(*args, **kw)
        form = (
            torch.is_tensor(input_ids)
            and input_ids.dim() == 2
            and torch.is_tensor(sequence_id)
            and sequence_id.shape == input_ids.shape
            and sequence_id.device == input_ids.device
            and ohs is True
            and len(args) <= 1
            and set(kw) <= KWARGS
            and not input_ids.dtype.is_floating_point
            and not sequence_id.dtype.is_floating_point
            and (input_ids.is_cuda or not self.graphs)
        )
        if not form:
            self._fb("form")
            return self.inner(*args, **kw)
        if input_ids.is_cuda and torch.cuda.is_current_stream_capturing():
            self._fb("capturing")
            return self.inner(*args, **kw)
        # Copy both tensors to the host in one transfer.
        host = torch.stack((input_ids.to(torch.int64), sequence_id.to(torch.int64))).cpu().numpy()
        b0, key_bytes = live_block(host[0], host[1])
        if b0 is None:
            self._fb(key_bytes)
            return self.inner(*args, **kw)
        B, L = input_ids.shape
        ac = torch.is_autocast_enabled(input_ids.device.type) if input_ids.is_cuda else False
        key = (
            B, L, b0, input_ids.dtype, sequence_id.dtype, str(input_ids.device), ac,
            (torch.get_autocast_dtype(input_ids.device.type) if ac else None), torch.is_inference_mode_enabled(),
        )
        ent = self.entries.get(key)
        if ent is None or ent.key_bytes != key_bytes or ent.hs is None:
            out = self.inner(*args, **kw)  # Run the full forward and cache its hidden states.
            hsf = getattr(out, "hidden_states", None)
            if not torch.is_tensor(hsf) or hsf.dim() != 4 or tuple(hsf.shape[1:3]) != (B, L):
                self._fb("form")
                return out
            if ent is None:
                if len(self.entries) >= self.max_entries:
                    self.entries.pop(next(iter(self.entries)))
                ent = _Entry(B, L, b0, input_ids, sequence_id, hsf.shape[0], hsf.shape[-1])
                self.entries[key] = ent
            if ent.hs is None or ent.hs.shape != hsf.shape or ent.hs.dtype != hsf.dtype:
                ent.hs = torch.empty_like(hsf, memory_format=torch.contiguous_format)
            ent.hs.copy_(hsf)
            ent.key_bytes = key_bytes
            self.stats["full"] += 1
            self.live = f"{L - b0}/{L}"
            return out
        # Earlier chains match the cache, so recompute only the last chain.
        ent.ids_live.copy_(input_ids[:, b0:])
        try:
            if self.graphs and input_ids.is_cuda:
                if ent.graph is None:
                    self._capture(ent)
                ent.graph.replay()
                self.stats["replays"] += 1
            else:
                self._reduced(ent)
        except Exception as e:  # noqa: BLE001
            self._switch_off(f"capture_failed:{type(e).__name__}")
            self._fb(self.off)
            return self.inner(*args, **kw)
        out = self._output(ent)
        # Check each entry's first `anchor` results against the full forward, and disable on mismatch.
        if not ent.anchored and self.anchor > 0:
            ref = self.inner(*args, **kw)
            hr = getattr(ref, "hidden_states", None)
            ok = (
                torch.is_tensor(hr)
                and hr.shape == ent.hs.shape
                and hr.dtype == ent.hs.dtype
                and bool(torch.equal(hr, ent.hs))
            )
            if not ok:
                self._switch_off("anchor")
                self._fb("anchor")
                return ref
            ent.n_anchor += 1
            if ent.n_anchor >= self.anchor:
                ent.anchored = True
            self.stats["anchored"] += 1
        self.stats["served"] += 1
        return out


def _esmc_of(model):
    for name in ("_esmc", "esmc"):
        sub = getattr(model, name, None)
        if isinstance(sub, torch.nn.Module):
            return sub
    if isinstance(model, torch.nn.Module):
        return model
    raise TypeError("enable(model): expected an ESMFold2 model (._esmc), an ESMCForMaskedLM (.esmc) or an ESMC module")


def enable(model, anchor: int = 1, graphs: bool = True, n_warmup: int = 2, max_entries: int = 2, cc=None) -> _Hoist:
    """Wrap ESMC's forward and return the handle.

    The forward is left unchanged if the GPU's compute capability is not in PROVEN_CC.
    """
    esmc = _esmc_of(model)
    h = getattr(esmc, _ATTR, None)
    if h is not None:
        return h
    h = _Hoist(
        esmc,
        esmc.forward,
        anchor=anchor,
        graphs=graphs and torch.cuda.is_available(),
        n_warmup=n_warmup,
        max_entries=max_entries,
        cc=cc,
    )
    setattr(esmc, _ATTR, h)
    if h.stepped_aside is None:
        esmc.forward = h
        h.installed = True
    return h


def disable(model) -> None:
    esmc = _esmc_of(model)
    h = getattr(esmc, _ATTR, None)
    if h is None:
        return
    if h.installed and vars(esmc).get("forward") is h:
        inner = h.inner
        if getattr(inner, "__self__", None) is esmc and getattr(inner, "__func__", None) is type(esmc).forward:
            del esmc.forward  # Remove the instance attribute to restore the class's own forward.
        else:
            esmc.forward = inner
    h.entries.clear()
    delattr(esmc, _ATTR)


def handle(model):
    return getattr(_esmc_of(model), _ATTR, None)


def stats(model) -> dict | None:
    h = handle(model)
    if h is None:
        return None
    return dict(
        h.stats,
        fallback=dict(h.stats["fallback"]),
        entries=len(h.entries),
        off=h.off,
        live=h.live,
        cc=h.cc,
        stepped_aside=h.stepped_aside,
        installed=h.installed,
    )


def release(model) -> None:
    """Drop the cached hidden states and graphs, keeping the wrapper installed."""
    h = handle(model)
    if h is not None:
        h.entries.clear()
    import gc

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

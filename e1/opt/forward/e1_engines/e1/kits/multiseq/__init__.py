# Restates code from Profluent-E1's E1/model/flex_attention.py and attention.py
# (Copyright 2025 Profluent Bio Inc.).
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): builds the
# attention mask from per-block statistics, and calls this kit's compiled flex attention.
"""Speed up E1's flex attention for batch rows that pack several sequences or padding.

The document BlockMask is built from per-block sequence id statistics and keeps upstream's
`mask_mod` closure for partial blocks. The fallback flex attention path uses the attn adapter's
compiled kernel. On a100 / b200 / l40s, the kernel options are torch's defaults, as upstream's are.

On H100 and H200, BLOCK_N (the kv tile a query row reduces over) is upstream's 128, and the block
visit order is the BlockMask's, so the per-row online softmax sees the same sequence of tiles.
"""

from __future__ import annotations

import collections

import torch

KIT = "multiseq"
LEVERS = ("docmask", "flex_opts")
BLOCK = 128  # Default BLOCK_SIZE of create_block_mask, which upstream uses.
CTR = collections.Counter()
_R: dict = {"installed": False, "orig": {}, "flex_key": None}


class MultiseqRefused(RuntimeError):
    """Raised when an install precondition fails."""


def block_grids(sequence_ids: torch.Tensor, block: int = BLOCK):
    """Return (partial, full) block grids [B, 1, nb, nb] for the document mask.

    Ids must ascend per row, with -1 only as a padding suffix.
    """
    B, L = sequence_ids.shape
    nb = (L + block - 1) // block
    pad = nb * block - L
    ids = sequence_ids
    if pad:
        ids = torch.cat([ids, ids.new_full((B, pad), -1)], dim=1)
    blk = ids.view(B, nb, block)
    valid = blk != -1
    big = torch.iinfo(ids.dtype).max
    mn = torch.where(valid, blk, torch.full_like(blk, big)).amin(-1)
    mx = torch.where(valid, blk, torch.full_like(blk, -2)).amax(-1)
    nvalid = valid.sum(-1)
    allvalid = nvalid == block
    anyvalid = nvalid > 0
    any_true = (mx[:, :, None] >= mn[:, None, :]) & anyvalid[:, :, None] & anyvalid[:, None, :]
    all_true = allvalid[:, :, None] & allvalid[:, None, :] & (mn[:, :, None] >= mx[:, None, :])
    return (any_true & ~all_true).unsqueeze(1), all_true.unsqueeze(1)


def ids_sorted_with_pad_suffix(sequence_ids: torch.Tensor) -> bool:
    ids = sequence_ids
    valid = ids != -1
    nxt_valid = valid[:, 1:]
    ok_pad = ~(nxt_valid & ~valid[:, :-1])
    ok_sorted = ~(nxt_valid & valid[:, :-1] & (ids[:, 1:] < ids[:, :-1]))
    return bool((ok_pad & ok_sorted).all())


def document_block_mask(sequence_ids: torch.Tensor):
    """Build upstream's document BlockMask from block statistics."""
    from torch.nn.attention.flex_attention import _create_sparse_block_from_block_mask

    def document_mask(b, h, q_idx, kv_idx):
        # Matches upstream's closure (E1.model.flex_attention.create_block_causal_mask_optimized).
        return (
            (sequence_ids[b, q_idx] >= sequence_ids[b, kv_idx])
            & (sequence_ids[b, q_idx] != -1)
            & (sequence_ids[b, kv_idx] != -1)
        )

    B, L = sequence_ids.shape
    partial, full = block_grids(sequence_ids, BLOCK)
    return _create_sparse_block_from_block_mask((partial, full), document_mask, (L, L), BLOCK, BLOCK)


def _docmask(sequence_ids: torch.Tensor):
    """Drop-in replacement for E1.model.flex_attention.create_block_causal_mask_optimized.

    Falls back to upstream for unsorted ids, padding not at the end, or an unsupported shape or dtype.
    """
    if sequence_ids.dim() != 2 or sequence_ids.dtype not in (torch.int64, torch.int32):
        CTR["docmask_stock:ids_form"] += 1
        return _R["orig"]["stock_create"](sequence_ids)
    if not ids_sorted_with_pad_suffix(sequence_ids):
        CTR["docmask_stock:unsorted_ids"] += 1
        return _R["orig"]["stock_create"](sequence_ids)
    CTR["docmask_built"] += 1
    return document_block_mask(sequence_ids)


def _flex_attn_opts(
    self, query_states, key_states, val_states, sequence_ids, attention_args=None, output_attentions=False
):
    """Run upstream's flex attention with the adapter's compiled kernel when supported."""
    from ..attn import adapter as A

    fn = A._S["flex_fns"].get(_R["flex_key"]) if _R["flex_key"] is not None else None
    fa = attention_args.get("flex_attention_args", None) if attention_args is not None else None
    block_mask = fa.get("block_mask", None) if fa is not None else None
    score_mod = fa.get("score_mod", None) if fa is not None else None
    if fn is None or score_mod is not None or output_attentions or query_states.shape[2] != key_states.shape[2]:
        CTR[
            "flex_stock:"
            + (
                "no_fn"
                if fn is None
                else "score_mod"
                if score_mod is not None
                else "output_attentions"
                if output_attentions
                else "gqa"
            )
        ] += 1
        return _R["orig"]["_flex_attn"](
            self, query_states, key_states, val_states, sequence_ids, attention_args, output_attentions
        )
    bsz, q_len = query_states.shape[0], query_states.shape[1]
    q = query_states.transpose(1, 2).contiguous()
    k = key_states.transpose(1, 2).contiguous()
    v = val_states.transpose(1, 2).contiguous()
    out = fn(q, k, v, block_mask=block_mask)
    CTR["flex_opts_calls"] += 1
    out = out.transpose(1, 2)
    return out.reshape(bsz, q_len, self.hidden_size).contiguous(), None


def install() -> dict:
    """Patch E1's mask builder and the attn adapter's flex attention fallback.

    Requires the attn adapter to be installed first.
    """
    import E1.modeling as M
    from E1.model import attention as A_
    from E1.model import flex_attention as FX
    from ..attn import adapter as A

    if _R["installed"]:
        raise MultiseqRefused("The multi-sequence optimizations are already installed in this process")
    cfg = A._S.get("cfg")
    if (
        cfg is None
        or M.create_block_causal_mask_optimized is not A._block_mask
        or A_.Attention.__dict__.get("_flex_attn") is not A._flex_attn_routed
        or A._S["orig"].get("_flex_attn") is None
    ):
        raise MultiseqRefused("Apply the attention optimizations before the multi-sequence ones")
    key = (cfg.flex_kernel_options, cfg.flex_dynamic)
    if A._S["flex_fns"].get(key) is None:
        A._flex_fn(cfg)  # Build the flex function if the adapter hasn't yet.
    _R["orig"] = {"stock_create": FX.create_block_causal_mask_optimized, "_flex_attn": A._S["orig"]["_flex_attn"]}
    _R["flex_key"] = key
    FX.create_block_causal_mask_optimized = _docmask
    A._S["orig"]["_flex_attn"] = _flex_attn_opts
    _R["installed"] = True
    CTR.clear()
    fn = A._S["flex_fns"].get(key)
    return {
        "kit": KIT,
        "levers": list(LEVERS),
        "block": BLOCK,
        "flex_key": [dict(key[0]), key[1]],
        "flex_callable": getattr(fn, "__name__", str(fn)),
    }


def uninstall() -> None:
    if not _R["installed"]:
        return
    from E1.model import flex_attention as FX

    o = _R["orig"]
    if FX.create_block_causal_mask_optimized is _docmask:
        FX.create_block_causal_mask_optimized = o["stock_create"]
    try:
        from ..attn import adapter as A

        if A._S.get("orig", {}).get("_flex_attn") is _flex_attn_opts:
            A._S["orig"]["_flex_attn"] = o["_flex_attn"]
    except Exception:
        pass
    _R.update(installed=False, orig={}, flex_key=None)


def in_force() -> bool:
    from E1.model import flex_attention as FX

    try:
        from ..attn import adapter as A

        below = A._S.get("orig", {}).get("_flex_attn") is _flex_attn_opts
    except Exception:
        below = False
    return bool(_R["installed"]) and FX.create_block_causal_mask_optimized is _docmask and below


def counters() -> dict:
    return {k: int(v) for k, v in CTR.items()}


def is_pristine() -> dict:
    from E1.model import flex_attention as FX

    try:
        from ..attn import adapter as A

        below = A._S.get("orig", {}).get("_flex_attn") is _flex_attn_opts
    except Exception:
        below = False
    return {
        "create_block_causal_mask_optimized": FX.create_block_causal_mask_optimized is not _docmask,
        "_flex_attn_fallback": not below,
    }

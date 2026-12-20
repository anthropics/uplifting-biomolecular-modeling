"""Deterministic replacement for foundry.utils.torch.scatter_mean over an atom-to-token index."""

from __future__ import annotations
import sys

import torch
from torch import Tensor

_TABLE_CACHE: dict = {}
ACCUMULATE = "fp32"
_MAX_CACHE = 64
STATS = dict(calls=0, fallbacks=0, table_builds=0)


def _gather_table(index: Tensor, dim_size: int):
    """Return a cached padded gather table, valid mask and counts for `index`.

    Outside graph capture, cache hits require the same tensor object, since data pointers can be reused.
    """
    key = (
        index.data_ptr(),
        index.numel(),
        int(dim_size),
        index.device,
        index.is_inference() or index._version,
        index.dtype,
    )
    held = _TABLE_CACHE.get(key)
    # Skip inference tensors, which have no version counter to detect in-place edits.
    if held is not None and held[0] is index and not index.is_inference():
        # Mark as most recent, since graph capture reuses the latest entry.
        _TABLE_CACHE[key] = _TABLE_CACHE.pop(key)
        return held[1]
    # Building a table syncs with the host, so during graph capture reuse the latest same-shape table from warm-up.
    if index.is_cuda and torch.cuda.is_current_stream_capturing():
        shape_key = (index.numel(), int(dim_size), index.device, index.dtype)
        for k in reversed(list(_TABLE_CACHE)):
            if (k[1], k[2], k[3], k[5]) == shape_key:
                STATS["capture_shape_key_hits"] = STATS.get("capture_shape_key_hits", 0) + 1
                return _TABLE_CACHE[k][1]
    STATS["table_builds"] += 1
    idx = index.reshape(-1).long()
    N = idx.numel()
    sorted_idx, order = torch.sort(idx, stable=True)
    counts = torch.bincount(sorted_idx, minlength=dim_size)[:dim_size]
    max_per = int(counts.max().item()) if N > 0 else 1
    max_per = max(max_per, 1)
    starts = torch.cumsum(counts, 0) - counts
    ar = torch.arange(max_per, device=idx.device)
    pos = starts[:, None] + ar[None, :]
    valid = ar[None, :] < counts[:, None]
    pos = torch.where(valid, pos, torch.zeros_like(pos)).clamp_(max=max(N - 1, 0))
    table = order[pos] if N > 0 else pos
    ent = (table, valid, counts)
    _TABLE_CACHE.pop(key, None)
    if len(_TABLE_CACHE) >= _MAX_CACHE:
        _TABLE_CACHE.pop(next(iter(_TABLE_CACHE)))
    _TABLE_CACHE[key] = (index, ent)
    return ent


def segment_reduce_rows(src: Tensor, index: Tensor, dim_size: int, reduce: str = "mean") -> Tensor:
    """Reduce src [..., N, C] over index into [..., dim_size, C] in fixed order."""
    table, valid, counts = held = _gather_table(index, dim_size)
    graph = sys.modules.get("rfd3.model.cudagraph_sampler")
    if graph and graph.graph_phase() == "capture":
        graph._entry().memo[id(held)] = held, None  # Keep the table alive for graph replay even if the cache evicts it.
    lead = src.shape[:-2]
    N, C = src.shape[-2], src.shape[-1]
    g = src[..., table.reshape(-1), :].reshape(*lead, table.shape[0], table.shape[1], C)
    acc = torch.float32 if ACCUMULATE == "fp32" else src.dtype
    g = g.to(acc) * valid.to(acc)[..., None]
    s = g.sum(dim=-2)
    if reduce == "mean":
        s = s / counts.clamp(min=1).to(s.dtype)[:, None]
    return s.to(src.dtype)


def foundry_scatter_mean(zeros: Tensor, dim: int, index: Tensor, source: Tensor) -> Tensor:
    """Compute foundry.utils.torch.scatter_mean in fixed order when dim is -2 and the index is 1-D."""
    STATS["calls"] += 1
    ndim = source.dim()
    d = dim + ndim if dim < 0 else dim
    if d != ndim - 2 or index.dim() != 1 or zeros.shape[-1] != source.shape[-1]:
        STATS["fallbacks"] += 1
        return zeros.index_reduce(dim, index, source, "mean", include_self=False)
    out = segment_reduce_rows(source, index, zeros.shape[-2], "mean")
    if zeros.shape[:-2] != out.shape[:-2]:
        out = out.expand(zeros.shape) if out.dim() == zeros.dim() else out.reshape(zeros.shape)
    # Assumes `zeros` is all zero. Its values are used only when it requires grad.
    return (zeros + out) if zeros.requires_grad else out.to(zeros.dtype)

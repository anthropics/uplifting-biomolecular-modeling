"""Deterministic scatter-add and scatter-mean that replace CUDA atomics.

Sums use a fixed order and, by default, fp32 accumulation, so results may differ slightly from upstream's.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Callable, Optional

from . import PrecisionError, require_torch

MAX_TABLES = 64
_TABLES = OrderedDict()
_STATS = {"calls": 0, "served": 0, "fallbacks": 0, "table_builds": 0}
_FALLBACK_REASONS: dict = {}


class LayoutUnsupported(PrecisionError):
    event = "det_scatter_layout"


def census() -> dict:
    """Return usage and fallback counters."""
    out = dict(_STATS)
    out["fallback_reasons"] = dict(_FALLBACK_REASONS) or None
    out["tables"] = len(_TABLES)
    return out


def reset() -> None:
    _TABLES.clear()
    _FACTS.clear()
    _FALLBACK_REASONS.clear()
    for k in _STATS:
        _STATS[k] = 0


def _fallback(reason: str, fallback: Optional[Callable], *args):
    _STATS["fallbacks"] += 1
    _FALLBACK_REASONS[reason] = _FALLBACK_REASONS.get(reason, 0) + 1
    if fallback is None:
        raise LayoutUnsupported(
            "deterministic scatter does not support this layout (%s) and no fallback was given" % reason, layout=reason
        )
    return fallback(*args)


def _table(index, dim_size: int, torch):
    """Return the cached (table, valid, counts) for a 1-D index, building it if needed.

    Cache entries keep `index` alive so its id is not reused.
    """
    key = (id(index), index.data_ptr(), index.numel(), index._version, index.dtype, str(index.device), int(dim_size))
    ent = _TABLES.get(key)
    if ent is not None and ent[0] is index:
        _TABLES.move_to_end(key)
        return ent[1]
    _STATS["table_builds"] += 1
    idx = index.reshape(-1).long()
    n = idx.numel()
    # A stable sort keeps each segment's original row order, so sums stay deterministic.
    sorted_idx, order = torch.sort(idx, stable=True)
    if n > 0:  # These host syncs happen only when a table is built.
        lo, hi = int(sorted_idx[0].item()), int(sorted_idx[-1].item())
        if lo < 0 or hi >= dim_size:
            raise LayoutUnsupported(
                "index values must be in [0, %d), got min %d, max %d" % (dim_size, lo, hi), layout="index_out_of_range"
            )
    counts = torch.bincount(sorted_idx, minlength=dim_size)[:dim_size]
    max_per = max(int(counts.max().item()) if n > 0 else 1, 1)
    starts = torch.cumsum(counts, 0) - counts
    ar = torch.arange(max_per, device=idx.device)
    pos = starts[:, None] + ar[None, :]
    valid = ar[None, :] < counts[:, None]
    pos = torch.where(valid, pos, torch.zeros_like(pos)).clamp_(max=max(n - 1, 0))
    table = order[pos] if n > 0 else pos
    built = (table, valid, counts)
    _TABLES[key] = (index, built)
    while len(_TABLES) > MAX_TABLES:
        _TABLES.popitem(last=False)
    return built


def segment_reduce_rows(src, index, dim_size: int, reduce: str = "mean", accumulate: str = "fp32", torch=None):
    """Reduce src [..., N, C] by index [N] into [..., dim_size, C]."""
    torch = require_torch(torch)
    if reduce not in ("mean", "sum"):
        raise ValueError("reduce must be 'mean' or 'sum', not %r" % (reduce,))
    if accumulate not in ("fp32", "src"):
        raise ValueError("accumulate must be 'fp32' or 'src', not %r" % (accumulate,))
    if index.dim() != 1 or index.numel() != src.shape[-2]:
        raise LayoutUnsupported(
            "segment_reduce_rows needs a 1-D index of length N=src.shape[-2] (got index %s, src %s)"
            % (tuple(index.shape), tuple(src.shape)),
            layout="index_shape",
        )
    lead = src.shape[:-2]
    c = src.shape[-1]
    if index.numel() == 0:
        return src.new_zeros(tuple(lead) + (int(dim_size), c))
    table, valid, counts = _table(index, int(dim_size), torch)
    g = src[..., table.reshape(-1), :].reshape(*(tuple(lead) + (table.shape[0], table.shape[1], c)))
    acc = torch.float32 if accumulate == "fp32" else src.dtype
    g = g.to(acc) * valid.to(acc)[..., None]
    s = g.sum(dim=-2)
    if reduce == "mean":
        s = s / counts.clamp(min=1).to(s.dtype)[:, None]
    return s.to(src.dtype)


_FACTS = OrderedDict()


def _facts(index, torch):
    key = (
        id(index),
        index.data_ptr(),
        index.numel(),
        index._version,
        index.dtype,
        str(index.device),
        tuple(index.shape),
    )
    ent = _FACTS.get(key)
    if ent is not None and ent[0] is index:
        _FACTS.move_to_end(key)
        return ent[1]
    if index.dim() == 1:
        same = True
    else:
        flat = index.reshape(-1, index.shape[-1])
        same = bool((flat == flat[:1]).all().item()) if flat.shape[0] > 1 else True
    size = (int(index.max().item()) + 1) if index.numel() else 0
    facts = (same, size)
    _FACTS[key] = (index, facts)
    while len(_FACTS) > MAX_TABLES:
        _FACTS.popitem(last=False)
    return facts


def scatter_mean_into(
    zeros, dim: int, index, source, fallback: Optional[Callable] = None, accumulate: str = "fp32", torch=None
):
    """Deterministic `zeros.index_reduce(dim, index, source, "mean", include_self=False)`.

    `zeros` must be all zero.
    """
    torch = require_torch(torch)
    _STATS["calls"] += 1
    nd = source.dim()
    d = dim + nd if dim < 0 else dim
    if d != nd - 2:
        return _fallback("dim", fallback, zeros, dim, index, source)
    if index.dim() != 1:
        return _fallback("index_rank", fallback, zeros, dim, index, source)
    if zeros.shape[-1] != source.shape[-1]:
        return _fallback("channels", fallback, zeros, dim, index, source)
    lead_z, lead_s = tuple(zeros.shape[:-2]), tuple(source.shape[:-2])
    if lead_s != lead_z and len(lead_s) != 0:
        return _fallback("lead_shape", fallback, zeros, dim, index, source)
    out = segment_reduce_rows(source, index, zeros.shape[-2], "mean", accumulate, torch)
    _STATS["served"] += 1
    if lead_s != lead_z:
        out = out.expand(lead_z + tuple(out.shape))
    return out.to(zeros.dtype)


def scatter_reduce(
    src,
    index,
    dim: int = -1,
    out=None,
    dim_size: Optional[int] = None,
    reduce: str = "sum",
    fallback: Optional[Callable] = None,
    accumulate: str = "fp32",
    torch=None,
):
    """Deterministic torch_scatter-style sum or mean along dim -2.

    With a 1-D index, host syncs are paid once per index tensor, so later calls can be
    CUDA-graph captured.
    """
    torch = require_torch(torch)
    _STATS["calls"] += 1
    d = dim + src.dim() if dim < 0 else dim
    if reduce not in ("sum", "add", "mean"):
        return _fallback("reduce_" + str(reduce), fallback, src, index, dim, out, dim_size, reduce)
    if out is not None:
        return _fallback("out_given", fallback, src, index, dim, out, dim_size, reduce)
    if d != src.dim() - 2:
        return _fallback("dim", fallback, src, index, dim, out, dim_size, reduce)
    if index.shape[-1] != src.shape[-2]:
        return _fallback("index_length", fallback, src, index, dim, out, dim_size, reduce)
    same_rows, size = _facts(index, torch)
    if not same_rows:
        return _fallback("index_rows_differ", fallback, src, index, dim, out, dim_size, reduce)
    idx1 = index if index.dim() == 1 else index.reshape(-1, index.shape[-1])[0]
    if dim_size is None:
        dim_size = size
    res = segment_reduce_rows(src, idx1, int(dim_size), "mean" if reduce == "mean" else "sum", accumulate, torch)
    _STATS["served"] += 1
    return res

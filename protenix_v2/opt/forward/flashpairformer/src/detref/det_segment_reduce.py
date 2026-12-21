"""Deterministic, CUDA-graph-safe scatter-mean and scatter-add over an atom-to-token index.

Replacement for Protenix `scatter_utils.scatter` and Foundry `scatter_mean`.

The per-token gather table is rebuilt on device each call, with static shapes and no host sync. Sums
use pairwise adds in a fixed order, unlike upstream's atomics.

Licensed under Apache-2.0.
"""

from __future__ import annotations
import os
import torch
from torch import Tensor

__version__ = "1.1"
ACCUMULATE = os.environ.get("DET_SCATTER_ACCUMULATE", "fp32")
MAX_PER = int(os.environ.get("DET_SCATTER_MAX_PER", "32"))
if MAX_PER % 8:
    MAX_PER += 8 - MAX_PER % 8
STRICT = os.environ.get("DET_SCATTER_STRICT", "1") == "1"
CHUNK = 8  # Must be 8 to match the unrolled sum in segment_reduce_rows.
STATS = dict(calls=0, fallbacks=0, table_builds=0, strict_checks=0, captured_calls=0)
_FLAGS: dict = {}
_FLAG_NAMES = (
    "slot_overflow(token with more atoms than DET_SCATTER_MAX_PER=%d -> raise DET_SCATTER_MAX_PER, multiple of 8)"
    % MAX_PER,
    "index_rows_differ(across leading dims; only row 0 was used — unsupported layout under capture)",
    "index_out_of_range(index < 0 or >= dim_size; those atoms were dropped)",
)


def _capturing() -> bool:
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def init(device) -> Tensor:
    """Allocate the error flags for `device`.

    Call once in eager mode before any CUDA graph capture.
    """
    device = torch.device(device)
    t = _FLAGS.get(device)
    if t is None:
        # Create a non-inference tensor so it can be updated in place outside inference mode.
        with torch.inference_mode(False):
            t = torch.zeros(3, dtype=torch.int32, device=device)
        _FLAGS[device] = t
    return t


def health(reset: bool = False) -> dict:
    out = {}
    for dev, t in _FLAGS.items():
        v = t.tolist()
        out[str(dev)] = {n.split("(")[0]: int(x) for n, x in zip(_FLAG_NAMES, v)}
        if reset:
            t.zero_()
    return out


def assert_healthy(reset: bool = True) -> dict:
    """Raise if any error flag is set.

    Use after graph replays, where per-call checks cannot run.
    """
    h = health(reset=reset)
    bad = {d: {k: v for k, v in f.items() if v} for d, f in h.items() if any(f.values())}
    if bad:
        raise RuntimeError(
            f"det_segment_reduce v{__version__}: health flags fired {bad}. Meaning: " + " | ".join(_FLAG_NAMES)
        )
    return h


def build_table(index: Tensor, dim_size: int, max_per: int | None = None):
    max_per = MAX_PER if max_per is None else int(max_per)
    idx = index.reshape(-1)
    if idx.dtype != torch.int64:
        idx = idx.long()
    N = idx.numel()
    dev = idx.device
    # Stable sort keeps each token's atoms in order, which fixes the summation order.
    sorted_idx, order = torch.sort(idx, stable=True)
    tok = torch.arange(dim_size, device=dev, dtype=torch.int64)
    starts = torch.searchsorted(sorted_idx, tok, right=False)
    counts = torch.searchsorted(sorted_idx, tok, right=True) - starts
    ar = torch.arange(max_per, device=dev, dtype=torch.int64)
    valid = ar[None, :] < counts[:, None]
    pos = starts[:, None] + ar[None, :]
    pos = torch.where(valid, pos, torch.zeros_like(pos)).clamp_(min=0, max=max(N - 1, 0))
    table = order[pos]
    overflow = (counts > max_per).any()
    oor = (sorted_idx[:1] < 0).any() | (sorted_idx[-1:] >= dim_size).any()
    return table, valid, counts, overflow, oor


def segment_reduce_rows(
    src: Tensor, index: Tensor, dim_size: int, reduce: str = "mean", max_per: int | None = None
) -> Tensor:
    """Reduce src [..., N, C] by index [N] into [..., dim_size, C] in a fixed order."""
    max_per = MAX_PER if max_per is None else int(max_per)
    assert max_per % CHUNK == 0, "max_per must be a multiple of 8"
    lead = tuple(src.shape[:-2])
    N, C = int(src.shape[-2]), int(src.shape[-1])
    dim_size = int(dim_size)
    acc_dtype = torch.float32 if ACCUMULATE == "fp32" else src.dtype
    if N == 0 or dim_size == 0:
        return torch.zeros(*lead, dim_size, C, dtype=src.dtype, device=src.device)
    table, valid, counts, overflow, oor = build_table(index, dim_size, max_per)
    STATS["table_builds"] += 1
    fl = init(src.device)
    fl[0] |= overflow.to(torch.int32)
    fl[2] |= oor.to(torch.int32)
    d = src.dim() - 2
    vshape = (1,) * len(lead) + (dim_size, CHUNK, 1)
    acc = None
    for k0 in range(0, max_per, CHUNK):
        tix = table[:, k0 : k0 + CHUNK].reshape(-1)
        g = src.index_select(d, tix).reshape(*lead, dim_size, CHUNK, C)
        if g.dtype != acc_dtype:
            g = g.to(acc_dtype)
        # Use `torch.where`, not a mask multiply, so NaN in padded slots does not propagate.
        g = torch.where(valid[:, k0 : k0 + CHUNK].reshape(vshape), g, g.new_zeros(()))
        g = g[..., 0::2, :] + g[..., 1::2, :]
        g = g[..., 0::2, :] + g[..., 1::2, :]
        g = g[..., 0, :] + g[..., 1, :]
        acc = g if acc is None else acc + g
    if reduce == "mean":
        acc = acc / counts.clamp(min=1).to(acc.dtype)[:, None]
    elif reduce not in ("sum", "add"):
        raise ValueError(f"unsupported reduce={reduce!r}")
    return acc.to(src.dtype)


def _strict_check(device) -> None:
    if not STRICT or _capturing():
        return
    STATS["strict_checks"] += 1
    t = _FLAGS.get(torch.device(device))
    if t is None:
        return
    v = t.tolist()
    if any(v):
        t.zero_()
        fired = [n for n, x in zip(_FLAG_NAMES, v) if x]
        raise RuntimeError(f"det_segment_reduce v{__version__}: " + " | ".join(fired))


def foundry_scatter_mean(zeros: Tensor, dim: int, index: Tensor, source: Tensor) -> Tensor:
    """Drop-in replacement for foundry.utils.torch.scatter_mean."""
    STATS["calls"] += 1
    ndim = source.dim()
    d = dim + ndim if dim < 0 else dim
    if d != ndim - 2 or index.dim() != 1 or zeros.shape[-1] != source.shape[-1] or not source.is_floating_point():
        STATS["fallbacks"] += 1
        return zeros.index_reduce(dim, index, source, "mean", include_self=False)
    if _capturing():
        STATS["captured_calls"] += 1
    out = segment_reduce_rows(source, index, zeros.shape[-2], "mean")
    _strict_check(source.device)
    if zeros.shape[:-2] != out.shape[:-2]:
        out = out.expand(zeros.shape) if out.dim() == zeros.dim() else out.reshape(zeros.shape)
    return (zeros + out) if zeros.requires_grad else out.to(zeros.dtype)


def protenix_scatter(
    src: Tensor,
    index: Tensor,
    dim: int = -1,
    out: Tensor | None = None,
    dim_size: int | None = None,
    reduce: str = "sum",
    _stock=None,
) -> Tensor:
    """Drop-in replacement for protenix.utils.scatter_utils.scatter (sum, add or mean) on dim -2.

    Under CUDA graph capture, `dim_size` is required and all rows of `index` must be identical.
    """
    STATS["calls"] += 1
    d = dim + src.dim() if dim < 0 else dim
    ok = (
        reduce in ("sum", "add", "mean")
        and out is None
        and d == src.dim() - 2
        and index.shape[-1] == src.shape[-2]
        and src.is_floating_point()
    )
    capturing = _capturing()
    idx1 = None
    if ok:
        if index.dim() == 1:
            idx1 = index
        else:
            flat = index.reshape(-1, index.shape[-1])
            idx1 = flat[0]
            if flat.shape[0] > 1:
                differ = (flat != flat[:1]).any()
                if capturing:
                    init(src.device)[1] |= differ.to(torch.int32)
                elif bool(differ.item()):  # Fall back to upstream in eager mode.
                    ok = False
    if not ok:
        STATS["fallbacks"] += 1
        assert _stock is not None, "unsupported layout for the deterministic path and no stock fallback given"
        return _stock(src, index, dim, out, dim_size, reduce)
    if dim_size is None:
        if capturing:
            raise RuntimeError(
                "det_segment_reduce v%s: dim_size (n_token) must be passed explicitly inside a CUDA-graph capture — "
                "no host sync is possible there. Protenix's aggregate_atom_to_token passes n_token; check the call "
                "site. (Slot bound: DET_SCATTER_MAX_PER=%d.)" % (__version__, MAX_PER)
            )
        dim_size = int(idx1.max().item()) + 1  # Infer dim_size as torch_scatter does.
    if capturing:
        STATS["captured_calls"] += 1
    res = segment_reduce_rows(src, idx1, int(dim_size), "mean" if reduce == "mean" else "sum")
    _strict_check(src.device)
    return res


def enabled(env: str = "DET_SCATTER") -> bool:
    return os.environ.get(env, "1") == "1"

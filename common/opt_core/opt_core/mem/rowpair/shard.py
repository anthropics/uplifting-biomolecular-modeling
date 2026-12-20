"""Helpers for sharding tensors by rows across ranks."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

from . import RowpairRefused
from ._torch import torch
from .dist import (
    Layout,
    all_gather_rows,
    allreduce_,
    chunk_align,
    comm,
    ctx,
    default_ctx,
    env_float,
    gather_rows_to_rank0,
    is_dist,
    ring_blocks,
    row_parts,
)
from .ring import ring_pass, transpose_band, transpose_shard, transpose_shard_inplace_, transpose_shard_streamed

__all__ = [
    "shard_rows", "unshard_rows", "gather_rows", "unshard_rows_to_rank0", "gather_rows_to", "local_rows", "local_rows_",
    "shard_mask", "choose_block_rows", "row_block_size", "row_blocks", "iter_row_blocks", "produce_rows_",
    "PRODUCE_OPS", "BLOCK_SOURCES", "bcast_small", "ln_rows_guarded", "owns_whole_storage", "storage_resizable",
    "release_storage_", "regrow_storage_", "ctx", "default_ctx", "chunk_align", "row_parts", "Layout",
    "transpose_shard", "transpose_shard_streamed", "transpose_shard_inplace_", "transpose_band", "ring_pass",
    "ring_blocks", "allreduce_", "ROWBLK_MB", "LN_GUARD_ELEMS",
]

ROWBLK_MB = 512.0
PRODUCE_OPS = ("set", "add")
BLOCK_SOURCES = ("given", "budget", "env", "default")
LN_GUARD_ELEMS = 2**31


def shard_rows(x_full, layout: Layout, dim: int = 0):
    """Return this rank's rows of `x_full` along `dim`, as a view."""
    d = dim % x_full.dim()
    if int(x_full.shape[d]) != layout.N:
        raise RowpairRefused(f"shard_rows: dim {dim} has {int(x_full.shape[d])} rows, layout.N={layout.N}")
    if layout.replicated or layout.P == 1:
        return x_full
    return x_full.narrow(d, layout.r0, layout.R)


def unshard_rows(x_shard, layout: Layout, dim: int = 0):
    if layout.replicated or layout.P == 1 or not is_dist():
        return x_shard
    d = dim % x_shard.dim()
    if d == 0:
        return all_gather_rows(x_shard.contiguous(), layout)
    return all_gather_rows(x_shard.movedim(d, 0).contiguous(), layout).movedim(0, d)


gather_rows = unshard_rows


def unshard_rows_to_rank0(x_shard, layout: Layout, dim: int = 0):
    """Gather the full tensor on rank 0, or return None elsewhere."""
    if layout.replicated or layout.P == 1 or not is_dist():
        return x_shard if layout.rank == 0 else None
    d = dim % x_shard.dim()
    out = gather_rows_to_rank0(x_shard.movedim(d, 0).contiguous() if d else x_shard.contiguous(), layout)
    if out is None:
        return None
    return out.movedim(0, d) if d else out


def gather_rows_to(x_shard, layout: Layout, dim: int = 0, dst: int = 0):
    if int(dst) != 0:
        raise RowpairRefused(f"gather_rows_to: dst={dst} is not supported, expected 0 (the output rank)")
    return unshard_rows_to_rank0(x_shard, layout, dim)


def local_rows(
    fn: Callable,
    x_shard,
    rows: Optional[int] = None,
    *,
    row_dim: int = 0,
    out=None,
    out_dtype=None,
    ledger=None,
    key: Optional[str] = None,
    lever: str = "rowpair",
):
    """Apply row-local `fn` to the shard, in blocks of `rows` if given."""
    if rows is None or int(rows) >= int(x_shard.shape[row_dim]):
        y = fn(x_shard)
        if ledger is not None and key:
            ledger.count(key)
        return y if out is None else out.copy_(y)
    from ..torch_rowchunk import rowchunk_tensor

    rd = row_dim % x_shard.dim()
    return rowchunk_tensor(
        fn,
        x_shard,
        int(rows),
        row_dim=rd - x_shard.dim(),
        out=out,
        out_dtype=out_dtype,
        ledger=ledger,
        key=key,
        lever=lever,
    )


def local_rows_(
    fn: Callable, z_shard, rows: Optional[int] = None, *, add: bool = False, ledger=None, key: Optional[str] = None
):
    """Apply row-local `fn` in place over blocks of `z_shard`."""
    from .dist import zadd, zblocks, zlen, zrows, zwrite

    R = zlen(z_shard)
    step = R if rows is None else max(1, int(rows))
    for i0, i1 in zblocks(R, step):
        y = fn(zrows(z_shard, i0, i1))
        if add:
            zadd(z_shard, i0, i1, y)
        else:
            zwrite(z_shard, i0, i1, y)
        del y
    if ledger is not None and key:
        ledger.count(key)
    return z_shard


def shard_mask(mask_full, layout: Layout):
    return shard_rows(mask_full, layout, dim=-2)


def choose_block_rows(
    N: Optional[int] = None,
    C: Optional[int] = None,
    elem_bytes: int = 4,
    *,
    rows: Optional[int] = None,
    budget_bytes: Optional[int] = None,
    env: Optional[str] = "ROWPAIR_ROWBLK_MB",
    default_mb: float = ROWBLK_MB,
    cap_elems: Optional[int] = 2**31 - 1,
    align: int = 1,
    n_max: Optional[int] = None,
    bytes_per_row: Optional[int] = None,
    elems_per_row: Optional[int] = None,
) -> Tuple[int, str]:
    """Return the row block size and how it was chosen.

    Pass the same `budget_bytes` on every rank so ranks enter the same collectives.
    """
    if elems_per_row is None:
        if N is None or C is None:
            if bytes_per_row is None:
                raise RowpairRefused(
                    "choose_block_rows: requires N and C, or bytes_per_row (and elems_per_row for the int32 cap)"
                )
            elems_per_row = max(1, int(bytes_per_row) // max(1, int(elem_bytes)))
        else:
            elems_per_row = max(1, int(N) * int(C))
    if bytes_per_row is None:
        bytes_per_row = int(elems_per_row) * max(1, int(elem_bytes))
    bytes_per_row = max(1, int(bytes_per_row))
    if rows is not None:
        b, source = max(1, int(rows)), "given"
    elif budget_bytes is not None:
        b, source = max(1, int(budget_bytes) // bytes_per_row), "budget"
    elif env and str(__import__("os").environ.get(env, "")).strip():
        b, source = max(1, int(env_float(env, default_mb) * 2**20) // bytes_per_row), f"env:{env}"
    else:
        b, source = max(1, int(float(default_mb) * 2**20) // bytes_per_row), "default"
    if cap_elems is not None:
        capped = max(1, int(cap_elems) // max(1, int(elems_per_row)))
        if capped < b:
            b, source = capped, source + "+cap"
    a = max(1, int(align))
    if a > 1:
        nb = max(a, (b // a) * a)
        if nb != b:
            b, source = nb, source + "+align"
    if n_max is not None and int(n_max) >= 1 and b > int(n_max):
        b, source = int(n_max), source + "+n_max"
    return int(b), source


def row_block_size(
    N: int, C: int, elem_bytes: int = 4, target_bytes: Optional[int] = None, cap_elems: int = 2**31 - 1
) -> int:
    return choose_block_rows(N, C, elem_bytes, budget_bytes=target_bytes, cap_elems=cap_elems)[0]


def row_blocks(n: int, bs: int) -> List[Tuple[int, int]]:
    bs = max(1, int(bs))
    return [(b0, min(int(n), b0 + bs)) for b0 in range(0, int(n), bs)]


def iter_row_blocks(
    layout: Layout, block_rows: Optional[int] = None, unit: Optional[int] = None
) -> List[Tuple[int, int, int, int]]:
    """Return this rank's row blocks as local and global bounds `(b0, b1, g0, g1)`.

    Each block starts at a multiple of the chunk size `unit`.
    """
    u = int(unit) if unit is not None else int(layout.align or chunk_align())
    u = max(1, u)
    if layout.r0 % u:
        raise RowpairRefused(
            f"iter_row_blocks: this rank's rows start at {layout.r0}, which is not a multiple of the chunk unit {u}. "
            f"Build the Layout with align={u}."
        )
    R = layout.n_loc
    if block_rows is None or int(block_rows) >= R:
        bs = max(1, R)
    else:
        bs = max(u, (max(1, int(block_rows)) // u) * u)
    return [(b0, b1, layout.r0 + b0, layout.r0 + b1) for b0, b1 in row_blocks(R, bs)]


def produce_rows_(
    out_loc,
    layout: Layout,
    fn: Callable[[int, int], object],
    *,
    op: str = "set",
    block_rows: Optional[int] = None,
    row_dim: int = -3,
    unit: Optional[int] = None,
    ledger=None,
    key: Optional[str] = None,
):
    """For each row block with global rows `g0:g1`, copy or add `fn(g0, g1)` into `out_loc`."""
    if op not in PRODUCE_OPS:
        raise RowpairRefused(f"produce_rows_: op {op!r} not in {PRODUCE_OPS}")
    rd = row_dim % out_loc.dim()
    if int(out_loc.shape[rd]) != layout.n_loc:
        raise RowpairRefused(
            f"produce_rows_: out_loc has {int(out_loc.shape[rd])} rows on dim {row_dim}, layout.n_loc={layout.n_loc}"
        )
    per_row = max(1, out_loc.numel() // max(1, layout.n_loc))
    u = int(unit) if unit is not None else int(layout.align or chunk_align())
    block_rows, source = choose_block_rows(
        elems_per_row=per_row, elem_bytes=out_loc.element_size(), rows=block_rows, align=u, n_max=layout.n_max
    )
    blocks = iter_row_blocks(layout, block_rows, u)
    from .evidence import record_schedule

    record_schedule(produce_block_rows=block_rows, produce_block_source=source)
    for b0, b1, g0, g1 in blocks:
        y = fn(g0, g1)
        dst = out_loc.narrow(rd, b0, b1 - b0)
        if tuple(y.shape) != tuple(dst.shape):
            raise RowpairRefused(
                f"produce_rows_: fn({g0}, {g1}) returned {tuple(y.shape)}, expected {tuple(dst.shape)}"
            )
        if op == "set":
            dst.copy_(y)
        else:
            dst.add_(y)
        del y
    if ledger is not None and key:
        ledger.count(key)
    return out_loc


def bcast_small(t, src: int = 0):
    comm().bcast_(t, src)
    return t


def ln_rows_guarded(ln: Callable, x, rows_dim: int = -3, block: Optional[int] = None, limit: Optional[int] = None):
    """Apply LayerNorm `ln` to `x`, in row blocks once `x` reaches `limit` elements.

    Works around wrong `F.layer_norm` results on very large CUDA tensors.
    """
    lim = int(env_float("ROWPAIR_LN_GUARD_ELEMS", float(LN_GUARD_ELEMS))) if limit is None else int(limit)
    if lim <= 0 or x.numel() < lim or x.dim() < 3:
        return ln(x)
    n = x.shape[rows_dim]
    per_row = x.numel() // max(n, 1)
    if block is None:
        block = max(1, (lim // 2) // max(per_row, 1))
    out = torch.empty_like(x)
    idx = [slice(None)] * x.dim()
    for i0 in range(0, n, block):
        idx[rows_dim] = slice(i0, min(n, i0 + block))
        out[tuple(idx)] = ln(x[tuple(idx)])
    return out


def owns_whole_storage(t) -> bool:
    return (
        t.is_contiguous() and t.storage_offset() == 0 and t.untyped_storage().nbytes() == t.numel() * t.element_size()
    )


def storage_resizable(t) -> bool:
    """Return True if torch owns `t`'s storage and can resize it."""
    st = t.untyped_storage()
    if not hasattr(st, "resizable"):
        raise RowpairRefused(
            f"storage_resizable: torch {getattr(torch, '__version__', '?')} is missing UntypedStorage.resizable(), so "
            "the storage-release and in-place optimizations are unavailable"
        )
    return bool(st.resizable())


def release_storage_(t) -> int:
    """Free `t`'s storage and return the freed bytes.

    Synchronizes first so pending kernels and collectives finish reading it.
    """
    if not owns_whole_storage(t):
        raise RowpairRefused(
            "release_storage_: tensor must own its whole storage (contiguous, offset 0, no larger base)"
        )
    if not storage_resizable(t):
        raise RowpairRefused(
            "release_storage_: the tensor's storage is not resizable (foreign memory: a DLPack / numpy view)"
        )
    if t.is_cuda:
        torch.cuda.synchronize()
    nbytes = t.untyped_storage().nbytes()
    t.untyped_storage().resize_(0)
    return int(nbytes)


def regrow_storage_(t, nbytes: Optional[int] = None):
    """Reallocate storage freed by `release_storage_` and return `t`.

    The new memory is uninitialized until the caller writes it.
    """
    if nbytes is None:
        nbytes = t.numel() * t.element_size()
    t.untyped_storage().resize_(int(nbytes))
    return t

"""Key-mask tables for the triangle attention kernels.

The OR pattern, orpat[b, k], marks keys that any row keeps. Rows matching it can skip the per-key
mask select, so callers must also mask the other keys in the bias.

rowinfo[b, i] is (n_tiles, sel): the key tiles the row visits (through its last kept key, or ALL
tiles for a row that keeps nothing, which yields the uniform average of v over the real keys like
cuEquivariance), and the first tile from which the per-key select must run (the tile of the first
key where the row differs from the OR pattern).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .launch import launch

_LAUNCHES = {}


@triton.jit
def _orpat_kernel(Mask, OrPat, smb, smi, N, SK, KB: tl.constexpr, RB: tl.constexpr):
    """OR mask rows into OrPat with atomic max. OrPat must be zero-initialized."""
    pid_k = tl.program_id(0)
    pid_r = tl.program_id(1)
    b = tl.program_id(2).to(tl.int64)
    cols = pid_k * KB + tl.arange(0, KB)
    rows = pid_r * RB + tl.arange(0, RB)
    c_ok = cols < SK
    m = tl.load(
        Mask + b * smb + rows.to(tl.int64)[:, None] * smi + cols[None, :],
        mask=(rows < N)[:, None] & c_ok[None, :],
        other=0,
    )
    anyk = tl.max((m != 0).to(tl.int32), 0)
    tl.atomic_max(OrPat + b * SK + cols, anyk, mask=c_ok & (anyk != 0), sem="relaxed")


@triton.jit
def _rowinfo_kernel(
    Mask, OrPat, RowInfo, smb, smi, N, SK, n_all,
    BN: tl.constexpr,
    RB: tl.constexpr,
    KB: tl.constexpr,
    FOLD: tl.constexpr,
):
    pid_r = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rows = pid_r * RB + tl.arange(0, RB)
    r_ok = rows < N
    last_kept = tl.full([RB], -1, tl.int32)
    first_diff = tl.full([RB], 2147483647, tl.int32)
    mrow = Mask + b * smb + rows.to(tl.int64)[:, None] * smi
    for k0 in range(0, SK, KB):
        cols = k0 + tl.arange(0, KB)
        c_ok = cols < SK
        if FOLD:
            orp = tl.load(OrPat + b * SK + cols, mask=c_ok, other=0) != 0
        else:
            orp = c_ok
        kept = tl.load(mrow + cols[None, :], mask=r_ok[:, None] & c_ok[None, :], other=0) != 0
        last_kept = tl.maximum(last_kept, tl.max(tl.where(kept, cols[None, :], -1), 1))
        diff = (kept != orp[None, :]) & c_ok[None, :]
        first_diff = tl.minimum(first_diff, tl.min(tl.where(diff, cols[None, :], 2147483647), 1))
    empty = last_kept < 0
    n_t = tl.where(empty, n_all, (last_kept + BN) // BN)
    same = first_diff == 2147483647
    sel = tl.where(empty, 0, tl.where(same, n_all, first_diff // BN))
    dst = RowInfo + (b * N + rows.to(tl.int64)) * 2
    tl.store(dst, n_t, mask=r_ok)
    tl.store(dst + 1, sel, mask=r_ok)


def mask_tables(mask_u8: torch.Tensor, bn: int, fold: bool = True):
    """Return orpat (None unless `fold`), rowinfo and the key tile count for a [B, N, S] mask."""
    B, N, SK = mask_u8.shape
    assert mask_u8.stride(2) == 1
    dev = mask_u8.device
    n_all = triton.cdiv(SK, bn)
    rowinfo = torch.empty((B, N, 2), dtype=torch.int32, device=dev)
    if fold:
        orpat = torch.zeros((B, SK), dtype=torch.int32, device=dev)
        KB, RB = 128, 64
        launch(
            _LAUNCHES,
            _orpat_kernel,
            (triton.cdiv(SK, KB), triton.cdiv(N, RB), B),
            (mask_u8, orpat, mask_u8.stride(0), mask_u8.stride(1), N, SK),
            dict(KB=KB, RB=RB),
            num_warps=4,
        )
    else:
        orpat = None
    launch(
        _LAUNCHES,
        _rowinfo_kernel,
        (triton.cdiv(N, 16), B),
        (mask_u8, orpat if fold else mask_u8, rowinfo, mask_u8.stride(0), mask_u8.stride(1), N, SK, n_all),
        dict(BN=bn, RB=16, KB=256, FOLD=fold),
        num_warps=4,
    )
    return orpat, rowinfo, n_all


def census(rowinfo: torch.Tensor, n_all: int) -> torch.Tensor:
    """Count rows that skip the per-key select and rows that need it."""
    sel = rowinfo[..., 1]
    return torch.stack([(sel >= n_all).sum(), (sel < n_all).sum()])

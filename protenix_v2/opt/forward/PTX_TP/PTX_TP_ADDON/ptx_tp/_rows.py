"""Helpers to broadcast a tensor and to access the sharded pair tensor z by row block."""

from __future__ import annotations

import torch
import torch.distributed as dist


def broadcast_tensor(t: torch.Tensor, src: int = 0) -> torch.Tensor:
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        dist.broadcast(t, src=src)
    return t


# Default number of rows per block of z.
ZBLK = 128


def zrows(z, i0: int, i1: int) -> torch.Tensor:
    return z[i0:i1]


def zwrite(z, i0: int, i1: int, x: torch.Tensor) -> None:
    dst = z[i0:i1]
    if x.data_ptr() == dst.data_ptr() and x.shape == dst.shape and x.stride() == dst.stride():
        return
    dst.copy_(x)


def zadd(z, i0: int, i1: int, delta: torch.Tensor) -> None:
    z[i0:i1] += delta


def zblocks(R: int, blk: int = ZBLK):
    return [(i0, min(R, i0 + blk)) for i0 in range(0, R, blk)]

"""Distributed contractions over a row-sharded pair tensor.

Many fused kernels index with int32, so elementwise launches stay below 2**31 elements.

GEMM operand layouts are chosen to reproduce the cuBLAS call of upstream's single-device
`torch.matmul(a[c,i,k], b[c,k,j])`:
    A block : [C, rows_i, N]  contiguous   (gemm_a)
    B block : [C, N, rows_j]  contiguous   (gemm_b)
    T tile  : [C, rows_i, rows_j] = torch.matmul(A, B)

A kernel's shape and element coverage may depend on the world size P only through the row count (M)
of row-local GEMMs and the tile sizes. Each output element is summed over all k in one matmul on one
rank. There is no split-K across ranks and no partial-sum all-reduce.
"""

from __future__ import annotations

import math
import os
from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch

from .dist import Layout, all_gather_rows, alltoall_window, is_dist, ring_blocks

__all__ = [
    "gemm_a_layout", "gemm_b_layout", "max_rows_per_launch",
    "default_rows_a", "default_rows_b",
    "rowshard_outer_contract", "colshard_inner_contract", "rowsplit_attention",
    "ContractStats",
]

INT32_MAX = 2**31 - 1


def gemm_a_layout(x_rows: torch.Tensor) -> torch.Tensor:
    """Permute [rows, N, C] to the A layout [C, rows, N]."""
    return x_rows.permute(2, 0, 1).contiguous()


def gemm_b_layout(x_rows: torch.Tensor) -> torch.Tensor:
    """Permute [rows, N, C] to the B layout [C, N, rows]."""
    return x_rows.permute(2, 1, 0).contiguous()


def max_rows_per_launch(N: int, C: int) -> int:
    """Return the most rows r that keep an [r, N, C] launch below 2**31 elements."""
    env = os.environ.get("PTX_TP_ELEM_ROWS")
    if env:
        return max(1, int(env))
    return max(1, INT32_MAX // (int(N) * int(C)))


def _gb(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def default_rows_a(N: int, C: int, elt_bytes: int = 2, Rmax: Optional[int] = None) -> int:
    env = os.environ.get("PTX_TP_TRIMUL_ROWS_A")
    if env:
        ra = int(env)
    else:
        ra = int(_gb("PTX_TP_TRIMUL_ABUF_GB", 24.0) * 1e9 // (N * C * elt_bytes))
        ra = max(128, (ra // 128) * 128)
    if Rmax is not None:
        ra = min(ra, Rmax)
    return max(1, ra)


def default_rows_b(N: int, C: int, elt_bytes: int = 2, Rmax: Optional[int] = None) -> int:
    env = os.environ.get("PTX_TP_TRIMUL_ROWS_B")
    if env:
        rb = int(env)
    else:
        rb = int(_gb("PTX_TP_TRIMUL_BBUF_GB", 16.0) * 1e9 // (2 * N * C * elt_bytes))
        rb = max(128, (rb // 128) * 128)
    if Rmax is not None:
        rb = min(rb, Rmax)
    return max(1, rb)


class ContractStats:
    def __init__(self):
        self.passes = 0
        self.slabs = 0
        self.ring_steps = 0
        self.tiles = 0
        self.matmul_flops = 0.0
        self.bytes_streamed = 0
        self.mode = ""

    def __repr__(self):
        return (
            f"ContractStats(mode={self.mode!r}, passes={self.passes}, slabs={self.slabs}, "
            f"ring_steps={self.ring_steps}, tiles={self.tiles}, matmul_TFLOP={self.matmul_flops / 1e12:.3f}, "
            f"GB_streamed={self.bytes_streamed / 1e9:.3f})"
        )


BSource = Union[torch.Tensor, Sequence[torch.Tensor], Callable[[int, int], torch.Tensor]]


def _b_slab(b_source: BSource, jb: int, j0: int, j1: int, C: int, N: int, dtype, device) -> torch.Tensor:
    if j1 <= j0:
        return torch.empty((C, N, 0), dtype=dtype, device=device)
    if callable(b_source):
        s = b_source(j0, j1)
    elif torch.is_tensor(b_source):
        s = b_source[:, :, j0:j1]
    else:
        s = b_source[jb]
    assert s.shape == (C, N, j1 - j0), (tuple(s.shape), (C, N, j1 - j0))
    return s.contiguous()


def rowshard_outer_contract(
    a_provider: Callable[[int, int], Optional[torch.Tensor]],
    b_source: BSource,
    layout: Layout,
    epilogue_fn: Callable[[torch.Tensor, Tuple[int, int], Tuple[int, int]], None],
    *,
    N: int,
    C: int,
    dtype: torch.dtype,
    device,
    RA: Optional[int] = None,
    RB: Optional[int] = None,
    stats: Optional[ContractStats] = None,
) -> ContractStats:
    """Compute this rank's rows of A @ B in tiles, passing B blocks around a ring of ranks.

    Loop counts come from Rmax so that every rank, even one with no rows, relays the blocks.
    """
    st = stats or ContractStats()
    R, Rmax, P = layout.R, layout.Rmax, layout.P
    elt = torch.empty((), dtype=dtype).element_size()
    RA = int(RA or default_rows_a(N, C, elt, Rmax))
    RB = int(RB or default_rows_b(N, C, elt, Rmax))
    npass = -(-Rmax // RA)
    nslab = -(-Rmax // RB)
    for p in range(npass):
        i0, i1 = min(R, p * RA), min(R, (p + 1) * RA)
        A = a_provider(i0, i1) if i1 > i0 else None
        if A is not None:
            assert A.shape == (C, i1 - i0, N) and A.is_contiguous(), (tuple(A.shape), (C, i1 - i0, N))
        st.passes += 1
        for jb in range(nslab):
            j0, j1 = min(R, jb * RB), min(R, (jb + 1) * RB)
            slab = _b_slab(b_source, jb, j0, j1, C, N, dtype, device)
            st.slabs += 1
            for q, Bq in ring_blocks(slab, layout, rows=(jb * RB, RB), dim=2):
                st.ring_steps += 1
                if q != layout.rank:
                    st.bytes_streamed += C * N * RB * elt
                v = Bq.shape[2]
                if A is None or v == 0:
                    continue
                assert C * (i1 - i0) * v <= INT32_MAX, ("tile too large", C, i1 - i0, v)
                T = torch.matmul(A, Bq)
                st.tiles += 1
                st.matmul_flops += 2.0 * C * (i1 - i0) * v * N
                c0 = layout.bounds[q][0] + jb * RB
                epilogue_fn(T, (i0, i1), (c0, c0 + v))
                del T
            del slab
        del A
    st.mode = st.mode or (
        "b:tensor" if torch.is_tensor(b_source) else ("b:provider" if callable(b_source) else "b:slabs")
    )
    return st


def colshard_inner_contract(
    pa_window: Callable[[int, int], torch.Tensor],
    pb_window: Callable[[int, int], torch.Tensor],
    layout: Layout,
    epilogue_fn: Callable[[torch.Tensor, Tuple[int, int], Tuple[int, int]], None],
    *,
    N: int,
    C: int,
    dtype: torch.dtype,
    device,
    RA: Optional[int] = None,
    RB: Optional[int] = None,
    cache_b: bool = True,
    b_slabs: Optional[List[torch.Tensor]] = None,
    a2a_chunks: Optional[int] = None,
    stats: Optional[ContractStats] = None,
) -> ContractStats:
    """Compute T[c,i,j] = sum_k a[k,i,c] * b[k,j,c] for k-sharded a and b.

    `pa_window` and `pb_window` must read data that `epilogue_fn` does not modify during the call.
    """
    st = stats or ContractStats()
    R, Rmax = layout.R, layout.Rmax
    elt = torch.empty((), dtype=dtype).element_size()
    RA = int(RA or default_rows_a(N, C, elt, Rmax))
    RB = int(RB or default_rows_b(N, C, elt, Rmax))
    nslab = -(-Rmax // RB)

    def make_slab(jb):
        return alltoall_window(
            pb_window, layout, jb * RB, RB, C=C, dtype=dtype, device=device, out_layout="gemm_b", chunks=a2a_chunks
        )

    if b_slabs is None and cache_b:
        b_slabs = [make_slab(jb) for jb in range(nslab)]
        st.mode = "colshard:b-cached"
    elif b_slabs is not None:
        st.mode = "colshard:b-given"
    else:
        st.mode = "colshard:b-per-pass"

    def a_provider(i0, i1):
        return None

    npass = -(-Rmax // RA)
    for p in range(npass):
        A = alltoall_window(
            pa_window, layout, p * RA, RA, C=C, dtype=dtype, device=device, out_layout="gemm_a", chunks=a2a_chunks
        )
        i0, i1 = min(R, p * RA), min(R, (p + 1) * RA)
        assert A.shape == (C, i1 - i0, N), (tuple(A.shape), (C, i1 - i0, N))
        st.passes += 1
        for jb in range(nslab):
            slab = b_slabs[jb] if b_slabs is not None else make_slab(jb)
            st.slabs += 1
            for q, Bq in ring_blocks(slab, layout, rows=(jb * RB, RB), dim=2):
                st.ring_steps += 1
                if q != layout.rank:
                    st.bytes_streamed += C * N * RB * elt
                v = Bq.shape[2]
                if i1 <= i0 or v == 0:
                    continue
                assert C * (i1 - i0) * v <= INT32_MAX, ("tile too large", C, i1 - i0, v)
                T = torch.matmul(A, Bq)
                st.tiles += 1
                st.matmul_flops += 2.0 * C * (i1 - i0) * v * N
                c0 = layout.bounds[q][0] + jb * RB
                epilogue_fn(T, (i0, i1), (c0, c0 + v))
                del T
            if b_slabs is None:
                del slab
        del A
    return st


def rowsplit_attention(
    kernel_fn: Callable[..., torch.Tensor],
    q_shard: torch.Tensor,
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    layout: Layout,
    *,
    bias_shard: Optional[torch.Tensor] = None,
    gather: bool = True,
    **kw,
) -> torch.Tensor:
    """Run attention for this rank's query rows against all keys and values.

    Output is exact only if `kernel_fn` gives per-row results that do not depend on the query row count.
    """
    out = kernel_fn(q_shard, k_full, v_full, bias_shard, **kw)
    if gather:
        lead = out.shape[0]
        assert lead == layout.R, (tuple(out.shape), layout.R)
        return all_gather_rows(out.contiguous(), layout)
    return out

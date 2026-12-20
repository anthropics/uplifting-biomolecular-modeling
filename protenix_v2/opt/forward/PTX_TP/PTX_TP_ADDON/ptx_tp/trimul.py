# Portions derived from Protenix v2.0.0 (https://github.com/bytedance/Protenix), Copyright 2024
# ByteDance and/or its affiliates, used under the Apache License, Version 2.0.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): splits triangle
# multiplication across several GPUs.
"""Tensor-parallel version of `TriangleMultiplicativeUpdate._inference_forward` for Protenix v2.

In the outgoing update (x_ij = sum_k a_ik b_jk), each rank computes layer norms, projections and
gates on its own rows, and blocks of b rows pass around the ring. Each rank then computes a tile of
x over all k in one matmul, batched over hidden channels. This repeats upstream's
`torch.matmul(a, b_chunk)` cuBLAS call exactly, except for the (m, n) sizes and b's memory layout.
Each tile then goes through the same in-place epilogue as upstream's `_inference_forward`.

The incoming update (x_ij = sum_k a_ki b_kj) sends projections to the row owners with an all-to-all,
then runs the same ring and tile loop. Projections read each row's pre-update values, from a copy of
the shard when needed.

Only upstream's 'torch' triangle_multiplicative code is reproduced. The fused cuEquivariance kernel
cannot be sharded bit-exactly. The mask is None (trunk) or a row shard of the [N, N] pair mask.
"""

from __future__ import annotations

import math
import os
import time
from typing import List, Optional, Tuple

import torch

from .dist import Layout, allreduce_, is_dist, zrows
from .contract import (
    ContractStats,
    colshard_inner_contract,
    default_rows_a,
    default_rows_b,
    max_rows_per_launch,
    rowshard_outer_contract,
    INT32_MAX,
)

__all__ = ["tp_trimul", "agreed_rows", "reserve_pinned_pool", "stock_column_grid", "SUPPORTED_TRIANGLE_MULTIPLICATIVE"]

SUPPORTED_TRIANGLE_MULTIPLICATIVE = ("torch",)


def agreed_rows(
    N: int, C: int, elt_bytes: int, layout: Layout, RA: Optional[int] = None, RB: Optional[int] = None, device=None
) -> Tuple[int, int]:
    """Return the (RA, RB) block sizes, identical on every rank.

    Sizes not given by the caller are reduced to the minimum over ranks. Callers that pass RA or RB
    must pass the same value on every rank.
    """
    ra = int(RA) if RA else int(default_rows_a(N, C, elt_bytes, layout.Rmax))
    rb = int(RB) if RB else int(default_rows_b(N, C, elt_bytes, layout.Rmax))
    if ra < 1 or rb < 1:
        raise ValueError(f"agreed_rows: RA={ra} RB={rb} must be >= 1")
    if (RA and RB) or not is_dist() or layout.P == 1 or layout.replicated:
        return ra, rb
    dev = (
        device
        if device is not None
        else (torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu"))
    )
    t = torch.tensor([ra, rb], dtype=torch.int64, device=dev)
    allreduce_(t, "min")
    ra_min, rb_min = (int(v) for v in t.tolist())
    return (ra if RA else ra_min), (rb if RB else rb_min)


def _verbose() -> int:
    return int(os.environ.get("PTX_TP_VERBOSE", "1"))


def _log(layout: Layout, msg: str):
    if _verbose() and layout.rank == 0:
        print(f"[ptx_tp.trimul] {msg}", flush=True)


def _proj_rows(mod, pair_rows: torch.Tensor, mask_rows: torch.Tensor, which: str) -> torch.Tensor:
    """Project a or b as in upstream's `compute_projection_helper`, without its final permute."""
    if which == "a":
        linear_g, linear_p = mod.linear_a_g, mod.linear_a_p
    else:
        linear_g, linear_p = mod.linear_b_g, mod.linear_b_p
    pair = mod.layer_norm_in(pair_rows)
    p = linear_g(pair)
    p.sigmoid_()
    p *= linear_p(pair)
    p *= mask_rows
    return p


def _epilogue_factory(mod, z_shard, mask3, with_add: bool):
    """Build upstream's `_inference_forward` per-chunk epilogue for a [C, rows, cols] tile."""
    c_z = mod.c_z

    def epilogue(T: torch.Tensor, rows, cols):
        i0, i1 = rows
        c0, c1 = cols
        assert (i1 - i0) * (c1 - c0) * max(c_z, T.shape[0]) <= INT32_MAX
        x = T.permute(1, 2, 0)
        x = mod.layer_norm_out(x)
        x = mod.linear_z(x)
        z_tile = zrows(z_shard, i0, i1)[:, c0:c1]
        g = mod.linear_g(mod.layer_norm_in(z_tile))
        g.sigmoid_()
        x *= g
        del g
        if with_add:
            z_tile += x
        else:
            z_tile.copy_(x)
        del x

    return epilogue


class _PinnedPool:
    """Pinned host buffer reused across calls, because pinning is slow."""

    buf: Optional[torch.Tensor] = None

    @classmethod
    def reserve(cls, nbytes: int, pin: bool):
        if cls.buf is None or cls.buf.numel() < nbytes or (pin and not cls.buf.is_pinned()):
            env_min = int(float(os.environ.get("PTX_TP_PINNED_POOL_GB", "0")) * 1e9)
            cls.buf = None
            cls.buf = torch.empty(max(nbytes, env_min, 1), dtype=torch.uint8, device="cpu", pin_memory=pin)
        cls.off = 0

    @classmethod
    def take(cls, shape, dtype) -> torch.Tensor:
        n = 1
        for d in shape:
            n *= int(d)
        nb = n * torch.empty((), dtype=dtype).element_size()
        nb_al = (nb + 511) // 512 * 512
        assert cls.buf is not None and cls.off + nb_al <= cls.buf.numel(), "pinned pool too small (reserve first)"
        t = cls.buf[cls.off : cls.off + nb].view(dtype).view(*shape) if n > 0 else torch.empty(shape, dtype=dtype)
        cls.off += nb_al
        return t


def reserve_pinned_pool(nbytes: Optional[int] = None) -> int:
    """Preallocate the pinned host pool and return its size in bytes."""
    if nbytes is None:
        nbytes = int(float(os.environ.get("PTX_TP_PINNED_POOL_GB", "0")) * 1e9)
    if nbytes > 0 and (_PinnedPool.buf is None or _PinnedPool.buf.numel() < nbytes):
        _PinnedPool.reserve(nbytes, pin=torch.cuda.is_available())
    return 0 if _PinnedPool.buf is None else int(_PinnedPool.buf.numel())


class _HostSlabs:
    """Projected b slabs held in pinned host memory and prefetched on a side stream."""

    def __init__(self, nslab: int, make_fn, device, expected_gets: int, stats):
        self.n, self.device, self.left, self.st = nslab, device, expected_gets, stats
        self.cuda = torch.device(device).type == "cuda"
        self.host, self.pending = [], {}
        for jb in range(nslab):
            d = make_fn(jb)
            if self.cuda:
                h = _PinnedPool.take(d.shape, d.dtype)
                h.copy_(d, non_blocking=True)
            else:
                h = d.clone()
            self.host.append(h)
            del d
        self.side = torch.cuda.Stream(device=device) if self.cuda else None

    def _prefetch(self, jb):
        h = self.host[jb]
        if not self.cuda:
            self.pending[jb] = (h, None)
            return
        cur = torch.cuda.current_stream(self.device)
        buf = torch.empty(h.shape, dtype=h.dtype, device=self.device)
        self.side.wait_stream(cur)  # Wait for the D2H copies and any earlier use of this memory.
        with torch.cuda.stream(self.side):
            buf.copy_(h, non_blocking=True)
            ev = torch.cuda.Event()
            ev.record(self.side)
        self.st.h2d_bytes = getattr(self.st, "h2d_bytes", 0) + h.numel() * h.element_size()
        self.pending[jb] = (buf, ev)

    def close(self):
        self.pending = {}
        self.host = []
        self.left = 0

    def get(self, jb) -> torch.Tensor:
        if jb not in self.pending:
            self._prefetch(jb)
        buf, ev = self.pending.pop(jb)
        if ev is not None:
            torch.cuda.current_stream(self.device).wait_event(ev)
        self.left -= 1
        nxt = (jb + 1) % self.n
        if self.left > 0 and nxt not in self.pending:
            self._prefetch(nxt)
        return buf


class _ZSource:
    """Rows of the shard as they were before the triangle update.

    In 'lazy' mode, call mark_pass at the start of every pass. Mode 'none' keeps no copy, so do not
    read rows after updating them.
    """

    def __init__(self, z_shard: torch.Tensor, mode: str, capacity_rows: int = 0):
        self.mode, self.z, self.upto = mode, z_shard, 0
        self.cuda = z_shard.is_cuda
        if mode == "device":
            self.src = z_shard.clone()
        elif mode == "host":
            if self.cuda:
                self.src = _PinnedPool.take(z_shard.shape, z_shard.dtype)
                self.src.copy_(z_shard)
                self.side = torch.cuda.Stream(device=z_shard.device)
            else:
                self.src = z_shard.clone()
                self.side = None
        elif mode == "lazy":
            self.cap = max(0, min(int(capacity_rows), z_shard.shape[0]))
            self.stash = torch.empty((self.cap,) + tuple(z_shard.shape[1:]), dtype=z_shard.dtype, device=z_shard.device)
        else:
            self.src = z_shard

    def close(self):
        for name in ("stash", "src", "bufs", "pending", "full"):
            if hasattr(self, name):
                setattr(self, name, None)

    def mark_pass(self, i0: int, i1: int):
        """Stash rows [i0, i1), if needed, before the current pass overwrites them."""
        if self.mode != "lazy":
            return
        j1 = min(i1, self.cap)
        if j1 > i0:
            self.stash[i0:j1].copy_(self.z[i0:j1])
        self.upto = max(self.upto, min(i1, self.cap))

    def _dev_rows(self, i0, i1):
        if self.mode == "lazy":
            if i1 <= self.upto:
                return self.stash[i0:i1]
            if i0 >= self.upto:
                return self.z[i0:i1]
            return torch.cat([self.stash[i0 : self.upto], self.z[self.upto : i1]], dim=0)
        return self.src[i0:i1]

    def rows(self, i0: int, i1: int) -> torch.Tensor:
        if self.mode != "host" or not self.cuda:
            return self._dev_rows(i0, i1) if self.mode != "host" else self.src[i0:i1].to(self.z.device)
        out = torch.empty((i1 - i0,) + tuple(self.src.shape[1:]), dtype=self.src.dtype, device=self.z.device)
        cur = torch.cuda.current_stream(self.z.device)
        self.side.wait_stream(cur)
        with torch.cuda.stream(self.side):
            out.copy_(self.src[i0:i1], non_blocking=True)
        cur.wait_stream(self.side)
        return out

    def row_blocks(self, R: int, er: int):
        """Yield (i0, i1, rows) row blocks, double-buffered in host mode."""
        blocks = [(i0, min(R, i0 + er)) for i0 in range(0, R, er)]
        if self.mode != "host" or not self.cuda:
            for i0, i1 in blocks:
                yield i0, i1, (self._dev_rows(i0, i1) if self.mode != "host" else self.src[i0:i1].clone())
            return
        cur = torch.cuda.current_stream(self.z.device)

        def prefetch(i0, i1):
            buf = torch.empty((i1 - i0,) + tuple(self.src.shape[1:]), dtype=self.src.dtype, device=self.z.device)
            self.side.wait_stream(cur)
            with torch.cuda.stream(self.side):
                buf.copy_(self.src[i0:i1], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(self.side)
            return buf, ev

        pend = prefetch(*blocks[0]) if blocks else None
        for k, (i0, i1) in enumerate(blocks):
            buf, ev = pend
            pend = prefetch(*blocks[k + 1]) if k + 1 < len(blocks) else None
            cur.wait_event(ev)
            yield i0, i1, buf


class _ColumnSweep:
    """Compute a or b projections for several column windows in one pass over this rank's rows."""

    def __init__(
        self, which: str, use_copy: bool, mod, mask3, R: int, C: int, er: int, dtype, device, z_shard, zsrc_ref
    ):
        self.which, self.use_copy = which, use_copy
        self.mod, self.mask3, self.R, self.C, self.er, self.dtype, self.device = mod, mask3, R, C, er, dtype, device
        self.z_shard, self.zsrc_ref = z_shard, zsrc_ref
        self.cache, self.pending = {}, []

    def get(self, c0, c1):
        key = (c0, c1)
        if key not in self.cache:
            self.cache = self.compute(self.pending)
        return self.cache.pop(key)

    def compute(self, windows):
        outs = {w: torch.empty((self.R, w[1] - w[0], self.C), dtype=self.dtype, device=self.device) for w in windows}
        src = self.zsrc_ref[0] if self.use_copy else _ZSource(self.z_shard, "none")
        for i0, i1, blk in src.row_blocks(self.R, self.er):
            for (c0, c1), o in outs.items():
                if c1 > c0:
                    o[i0:i1].copy_(_proj_rows(self.mod, blk[:, c0:c1], self.mask3[i0:i1, c0:c1], self.which))
            del blk
        return outs

    def close(self):
        self.cache = {}
        self.pending = []
        self.mod = self.mask3 = self.z_shard = self.zsrc_ref = None


def stock_column_grid(n: int, inplace_chunk_size: int = 256):
    """Return upstream's `_inference_forward` column chunks in global coordinates."""
    half_n = n // 2 + n % 2
    i_range = list(range(0, half_n, inplace_chunk_size))
    offs = [i2 - i1 for i1, i2 in zip(i_range, i_range[1:] + [half_n])]
    after = list(range(half_n, n, inplace_chunk_size))
    return [(i, i + o) for i, o in zip(i_range, offs)] + [(i, min(n, i + inplace_chunk_size)) for i in after]


class _GridAssembler:
    """Re-cuts streamed b blocks (arbitrary global column ranges, arriving in ring/slab order)
    into the STOCK global column chunks, so that every tile GEMM has exactly stock's (n, k) and
    operand layout (cuBLAS bf16 GEMM output bits depend on the column partition at some N, e.g.
    2104; they do not depend on m = the row count).  kind 'bT': blocks/chunks are [C, cols, N]
    (outgoing; GEMM uses chunk.transpose(-1,-2) like stock); kind 'kw': [C, N, cols] (incoming)."""

    def __init__(self, grid, C: int, N: int, kind: str, dtype, device):
        import bisect

        self.grid, self.C, self.N, self.kind = grid, C, N, kind
        self.starts = [g[0] for g in grid]
        self.dtype, self.device = dtype, device
        self.pending = {}
        self._bisect = bisect.bisect_right

    def feed(self, c0: int, blk: torch.Tensor):
        v = blk.shape[1] if self.kind == "bT" else blk.shape[2]
        c1 = c0 + v
        out = []
        idx = max(0, self._bisect(self.starts, c0) - 1)
        while idx < len(self.grid) and self.grid[idx][0] < c1:
            s, e = self.grid[idx]
            idx += 1
            if e <= c0:
                continue
            a, b = max(s, c0), min(e, c1)
            piece = blk[:, a - c0 : b - c0, :] if self.kind == "bT" else blk[:, :, a - c0 : b - c0]
            if a == s and b == e:
                out.append((s, e, piece.contiguous()))
                continue
            ent = self.pending.get((s, e))
            if ent is None:
                shape = (self.C, e - s, self.N) if self.kind == "bT" else (self.C, self.N, e - s)
                ent = self.pending[(s, e)] = [torch.empty(shape, dtype=self.dtype, device=self.device), 0]
            if self.kind == "bT":
                ent[0][:, a - s : b - s, :].copy_(piece)
            else:
                ent[0][:, :, a - s : b - s].copy_(piece)
            ent[1] += b - a
            if ent[1] == e - s:
                out.append((s, e, ent[0]))
                del self.pending[(s, e)]
        return out

    def finish(self):
        assert not self.pending, f"unassembled column chunks left: {sorted(self.pending)}"


def _resolve_modes(outgoing, npass, RA, R, N, C, CZ, elt, Rmax, cache_b, bcache, zcopy, is_cuda):
    """Choose how to store the b projections and the pre-update rows."""
    env_b = os.environ.get("PTX_TP_TRIMUL_BCACHE")
    if bcache is None:
        if cache_b is not None:
            bcache = "device" if cache_b else (env_b if env_b in ("host", "none") else "host")
        elif env_b in ("device", "host", "none"):
            bcache = env_b
        else:
            env = os.environ.get("PTX_TP_TRIMUL_CACHE_B")
            if env is not None:
                bcache = "device" if int(env) else "host"
            else:
                fits = Rmax * N * C * elt <= float(os.environ.get("PTX_TP_TRIMUL_CACHE_GB", "24")) * 1e9
                bcache = "device" if fits else "host"
    assert bcache in ("device", "host", "none"), bcache
    reread_own = bcache == "none"
    need_copy = reread_own or ((not outgoing) and npass > 1)
    if zcopy is None:
        zcopy = os.environ.get("PTX_TP_TRIMUL_ZCOPY", "auto")
    if not need_copy:
        zmode = "none"
    elif zcopy in ("device", "host", "lazy"):
        zmode = zcopy
    else:
        zmode = "lazy"
    cap = R if reread_own else min(R, (npass - 1) * RA)
    return bcache, zmode, cap


def tp_trimul(
    mod,
    z_shard: torch.Tensor,
    layout: Layout,
    *,
    outgoing: bool,
    with_add: bool = True,
    mask_shard: Optional[torch.Tensor] = None,
    RA: Optional[int] = None,
    RB: Optional[int] = None,
    cache_b: Optional[bool] = None,
    bcache: Optional[str] = None,
    zcopy: Optional[str] = None,
    inplace_chunk_size: int = 256,
    grid: Optional[str] = None,
    stats: Optional[ContractStats] = None,
) -> torch.Tensor:
    """Run `mod._inference_forward` tensor-parallel on a row shard, updating it in place.

    z_shard is [R, N, c_z]. mask_shard holds its rows of the [N, N] pair mask, or None for all ones.

    Tile GEMMs are issued per STOCK column chunk (`stock_column_grid(N, inplace_chunk_size)`,
    grid='stock', default; PTX_TP_TRIMUL_GRID=slab restores per-slab tiles) because the bf16 cuBLAS
    GEMM is bitwise invariant to the row count but NOT to the column partition at some N.
    """
    assert bool(mod._outgoing) == bool(outgoing), "module direction does not match `outgoing`"
    if layout.replicated or not is_dist() or layout.P == 1:
        mask = None if mask_shard is None else mask_shard
        return mod(z_shard, mask=mask, inplace_safe=True, _add_with_inplace=with_add, triangle_multiplicative="torch")
    R, N, CZ = z_shard.shape
    assert R == layout.R and N == layout.N, (tuple(z_shard.shape), repr(layout))
    C = mod.c_hidden
    dtype, device = z_shard.dtype, z_shard.device
    elt = z_shard.element_size()
    if mask_shard is None:
        mask3 = z_shard.new_ones((R, N, 1))
    else:
        mask3 = mask_shard.to(dtype=dtype).reshape(R, N, 1)
    # All ranks need the same RA and RB to issue the same collectives.
    RA, RB = agreed_rows(N, C, elt, layout, RA, RB, device)
    npass = -(-layout.Rmax // RA)
    nslab = -(-layout.Rmax // RB)
    er = min(max_rows_per_launch(N, max(C, CZ)), int(os.environ.get("PTX_TP_TRIMUL_PROJ_ROWS", "256")))
    bmode, zmode, cap = _resolve_modes(
        outgoing, npass, RA, R, N, C, CZ, elt, layout.Rmax, cache_b, bcache, zcopy, z_shard.is_cuda
    )
    host_bytes = (R * N * C * elt if bmode == "host" else 0) + (R * N * CZ * elt if zmode == "host" else 0)
    if host_bytes and z_shard.is_cuda:
        _PinnedPool.reserve(host_bytes + 512 * (nslab + 2), pin=True)
    zsrc = _ZSource(z_shard, zmode, cap)
    st = stats if stats is not None else ContractStats()
    st.h2d_bytes = 0
    gmode = grid or os.environ.get("PTX_TP_TRIMUL_GRID", "stock")
    assert gmode in ("stock", "slab"), gmode
    sgrid = stock_column_grid(N, int(inplace_chunk_size)) if gmode == "stock" else None
    st.mode = (
        f"{'outgoing' if outgoing else 'incoming'} P={layout.P} N={N} R={R} RA={RA} RB={RB} passes={npass} "
        f"slabs={nslab} bcache={bmode} zcopy={zmode}{'(cap=%d)' % cap if zmode == 'lazy' else ''} proj_rows={er} "
        f"grid={gmode}{'(%d chunks, ics=%d)' % (len(sgrid), inplace_chunk_size) if sgrid else ''}"
    )
    _log(layout, st.mode)
    epilogue = _epilogue_factory(mod, z_shard, mask3, with_add)
    expected_gets = npass * nslab
    from .dist import alltoall_window, ring_blocks

    scratch = []  # Objects holding device buffers, closed on exit even after errors.
    try:
        _HS = _HostSlabs

        if outgoing:
            # Rows [i0, i1) are not updated yet, so read them from z_shard.
            def a_provider(i0, i1):
                zsrc.mark_pass(i0, i1)
                A = torch.empty((C, i1 - i0, N), dtype=dtype, device=device)
                for s0 in range(i0, i1, er):
                    s1 = min(i1, s0 + er)
                    p = _proj_rows(mod, zrows(z_shard, s0, s1), mask3[s0:s1], "a")  # [rows, N, C]
                    A[:, s0 - i0 : s1 - i0, :].copy_(p.permute(2, 0, 1))
                    del p
                return A

            def b_slab_from(src_rows_fn, j0, j1):
                # upstream's helper layout: [c, rows(j), N(k)], but contiguous (its
                # .transpose(-1,-2) is upstream's GEMM operand)
                Bs = torch.empty((C, j1 - j0, N), dtype=dtype, device=device)
                for s0 in range(j0, j1, er):
                    s1 = min(j1, s0 + er)
                    p = _proj_rows(mod, src_rows_fn(s0, s1), mask3[s0:s1], "b")
                    Bs[:, s0 - j0 : s1 - j0, :].copy_(p.permute(2, 0, 1))
                    del p
                return Bs

            def make_slab(jb, src_rows_fn):
                j0, j1 = min(R, jb * RB), min(R, (jb + 1) * RB)
                if j1 <= j0:
                    return torch.empty((C, 0, N), dtype=dtype, device=device)
                return b_slab_from(src_rows_fn, j0, j1)

            live_rows = lambda a, b: zrows(z_shard, a, b)  # noqa: E731
            if bmode == "device":
                slabs = [make_slab(jb, live_rows) for jb in range(nslab)]
                get_slab = lambda jb: slabs[jb]  # noqa: E731
            elif bmode == "host":
                hs = _HostSlabs(nslab, lambda jb: make_slab(jb, live_rows), device, expected_gets, st)
                scratch.append(hs)
                get_slab = hs.get
            else:
                get_slab = lambda jb: make_slab(jb, zsrc.rows)  # noqa: E731

            for p in range(npass):
                i0, i1 = min(R, p * RA), min(R, (p + 1) * RA)
                A = a_provider(i0, i1)  # [C, i1 - i0, N]
                asm = _GridAssembler(sgrid, C, N, "bT", dtype, device) if sgrid else None
                st.passes += 1
                for jb in range(nslab):
                    slab = get_slab(jb)
                    st.slabs += 1
                    for q, Bq in ring_blocks(slab, layout, rows=(jb * RB, RB), dim=1):  # Bq is [C, rows, N].
                        st.ring_steps += 1
                        if q != layout.rank:
                            st.bytes_streamed += C * N * RB * elt
                        v = Bq.shape[1]
                        if v == 0:
                            continue
                        c0 = layout.bounds[q][0] + jb * RB
                        pieces = asm.feed(c0, Bq) if asm is not None else [(c0, c0 + v, Bq)]
                        for s_, e_, Bc in pieces:
                            if i1 <= i0:
                                continue
                            assert C * (i1 - i0) * (e_ - s_) <= INT32_MAX
                            T = torch.matmul(A, Bc.transpose(-1, -2))  # upstream: matmul(a, b_chunk^T-view)
                            st.tiles += 1
                            st.matmul_flops += 2.0 * C * (i1 - i0) * (e_ - s_) * N
                            epilogue(T, (i0, i1), (s_, e_))
                            del T
                        del pieces
                    del slab
                if asm is not None:
                    asm.finish()
                del A, asm
            del get_slab
        else:
            # Incoming update: project one column window per destination rank.
            def windows_for(off, width):
                ws = []
                for d in range(layout.P):
                    d0, d1 = layout.bounds[d]
                    a, b = min(d1, d0 + off), min(d1, d0 + off + width)
                    if b > a:
                        ws.append((a, b))
                return ws

            zsrc_ref = [zsrc]
            # Later passes read pre-update rows.
            sweep_a = _ColumnSweep("a", npass > 1, mod, mask3, R, C, er, dtype, device, z_shard, zsrc_ref)
            # If b is not cached, recompute it from the pre-update rows.
            sweep_b = _ColumnSweep("b", bmode == "none", mod, mask3, R, C, er, dtype, device, z_shard, zsrc_ref)
            scratch.extend([sweep_a, sweep_b])

            def make_A(p):
                sweep_a.pending = windows_for(p * RA, RA)
                A = alltoall_window(
                    sweep_a.get, layout, p * RA, RA, C=C, dtype=dtype, device=device, out_layout="gemm_a"
                )
                sweep_a.cache.clear()
                return A  # [C, rows of pass p, N]

            def make_slab(jb):
                sweep_b.pending = windows_for(jb * RB, RB)
                S = alltoall_window(
                    sweep_b.get, layout, jb * RB, RB, C=C, dtype=dtype, device=device, out_layout="gemm_b"
                )
                sweep_b.cache.clear()
                return S  # [C, N, columns of slab jb]

            if bmode == "device":
                b_slabs = [make_slab(jb) for jb in range(nslab)]
                get_slab = lambda jb: b_slabs[jb]  # noqa: E731
            elif bmode == "host":
                hs = _HostSlabs(nslab, make_slab, device, expected_gets, st)
                scratch.append(hs)
                get_slab = hs.get
            else:
                get_slab = make_slab
            for p in range(npass):
                i0, i1 = min(R, p * RA), min(R, (p + 1) * RA)
                zsrc.mark_pass(i0, i1)
                A = make_A(p)
                assert A.shape == (C, i1 - i0, N), (tuple(A.shape), (C, i1 - i0, N))
                asm = _GridAssembler(sgrid, C, N, "kw", dtype, device) if sgrid else None
                st.passes += 1
                for jb in range(nslab):
                    slab = get_slab(jb)
                    st.slabs += 1
                    for q, Bq in ring_blocks(slab, layout, rows=(jb * RB, RB), dim=2):
                        st.ring_steps += 1
                        if q != layout.rank:
                            st.bytes_streamed += C * N * RB * elt
                        v = Bq.shape[2]
                        if v == 0:
                            continue
                        c0 = layout.bounds[q][0] + jb * RB
                        pieces = asm.feed(c0, Bq) if asm is not None else [(c0, c0 + v, Bq)]
                        for s_, e_, Bc in pieces:
                            if i1 <= i0:
                                continue
                            assert C * (i1 - i0) * (e_ - s_) <= INT32_MAX
                            T = torch.matmul(A, Bc)  # upstream: matmul(a, b_chunk [c,k,w])
                            st.tiles += 1
                            st.matmul_flops += 2.0 * C * (i1 - i0) * (e_ - s_) * N
                            epilogue(T, (i0, i1), (s_, e_))
                            del T
                        del pieces
                    del slab
                if asm is not None:
                    asm.finish()
                del A, asm
            del get_slab
    finally:
        for obj in scratch:
            try:
                obj.close()
            except Exception:
                pass
        scratch.clear()
        try:
            zsrc.close()
        except Exception:
            pass
    del zsrc
    return z_shard

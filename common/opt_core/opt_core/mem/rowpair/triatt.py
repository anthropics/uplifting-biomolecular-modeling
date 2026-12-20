"""Triangle attention on row-sharded pair tensors.

Each query row's softmax over all keys runs on one rank, so no partial sums cross ranks. Ending-node
attention runs the starting-node code on transposed shards.
"""

from __future__ import annotations

import contextlib
import os
from typing import Callable, List, Optional, Sequence, Tuple

from . import RowpairRefused
from ._torch import torch
from .dist import (
    Layout,
    all_gather_rows,
    env_int,
    require_sharded,
    transpose_shards,
    zadd,
    zblocks,
    zlen,
    zrows,
    zwrite,
)
from .evidence import record_schedule

__all__ = [
    "gather_triangle_bias", "triatt_starting", "triatt_ending", "triatt_dense", "q_row_block", "blocks4", "lever_rows",
    "attend_query_blocks", "TriAttFns", "triangle_bias_shard", "triangle_bias_rows", "triatt_update_",
    "ENV_TRIATT_BIAS", "BIAS_WORDS", "ENV_TRIATT_JIT_QBLOCK", "JIT_QBLOCK_DEFAULT", "ENV_TRIATT_JIT_GROUP",
    "JIT_GROUP_DEFAULT", "ENV_TRIATT_JIT_PREFETCH", "ENV_TRIATT_JIT_PREP", "JIT_PREP_WORDS", "JIT_PREP_DEFAULT",
    "JIT_FIELDS", "triatt_bias_word", "jit_fields_missing", "jit_qblock", "jit_group", "jit_prefetch", "jit_prep_word",
    "jit_qblocks", "BiasBlockExchange", "triatt_update_jit_", "CORE_KERNELS", "ENV_TRIATT_CORE",
    "ENV_TRIATT_INT32_GUARD", "ENV_TRIATT_FLASH_QBLOCK", "FLASH_QBLOCK_DEFAULT", "int32_guard", "flash_qblock",
    "CORE_LEDGER", "core_ledger", "attention_core", "bias_hnn", "emit_core_line", "describe_core", "ENV_TRIATT_STAGE",
    "STAGE_WORDS", "stage_word", "ENV_TRIATT_BIG", "BIG_WORDS", "big_word", "StagedBias", "StageSlot", "STAGE",
    "stage_bias_once", "stage_slot", "native_staged_bytes", "native_stage_member", "NATIVE_STAGED_MEMBERS",
    "ENV_TRIATT_STAGE_ROOM", "stage_need_bytes", "stage_room_guard", "stage_room_margin",
]


def q_row_block(R: int, q_rows: Optional[int]) -> int:
    """Return the query-row block size from `q_rows` or ROWPAIR_TRIATT_QROWS."""
    if q_rows is None:
        q_rows = env_int("ROWPAIR_TRIATT_QROWS", 0)
    q_rows = int(q_rows)
    return int(R) if q_rows <= 0 else max(1, min(int(R), q_rows))


def gather_triangle_bias(tb_shard, layout: Layout):
    """All-gather this rank's bias rows [R, N, H] into [N, N, H]."""
    require_sharded(layout, "gather_triangle_bias")
    if int(tb_shard.shape[0]) != layout.R or int(tb_shard.shape[1]) != layout.N:
        raise RowpairRefused(
            f"gather_triangle_bias: shard shape {tuple(tb_shard.shape)} does not match layout R={layout.R} N={layout.N}"
        )
    return all_gather_rows(tb_shard.contiguous(), layout)


def triatt_starting(
    attn_rows: Callable[[object, object, Tuple[int, int]], object],
    z_shard,
    tb_full,
    layout: Layout,
    *,
    q_rows: Optional[int] = None,
    out=None,
    inplace_add: bool = False,
):
    """Run starting-node triangle attention on this rank's rows in blocks.

    `attn_rows(z_rows, tb_full, (g0, g1))` receives global row indices.
    """
    require_sharded(layout, "triatt_starting")
    R = zlen(z_shard)
    if R != layout.R:
        raise RowpairRefused(f"triatt_starting: shard has {R} rows, expected layout.R={layout.R}")
    step = q_row_block(R, q_rows)
    record_schedule(triatt_qrows=step)
    for i0, i1 in zblocks(R, step):
        rows = zrows(z_shard, i0, i1)
        y = attn_rows(rows, tb_full, (layout.r0 + i0, layout.r0 + i1))
        if inplace_add:
            from .dist import zadd

            zadd(z_shard, i0, i1, y)
        else:
            if out is None:
                shape = (R,) + tuple(int(s) for s in y.shape[1:])
                out = y.new_empty(shape)
            out[i0:i1].copy_(y)
        del y
    return z_shard if inplace_add else out


def triatt_ending(
    attn_rows: Callable[[object, object, Tuple[int, int]], object],
    z_shard,
    tb_of: Callable[[object], object],
    layout: Layout,
    *,
    q_rows: Optional[int] = None,
    inplace_add: bool = False,
    a2a_chunks: Optional[int] = None,
):
    """Run ending-node triangle attention by transposing the input and output shards."""
    require_sharded(layout, "triatt_ending")
    zT = transpose_shards(zrows(z_shard, 0, zlen(z_shard)), layout, chunks=a2a_chunks)
    tb_full = gather_triangle_bias(tb_of(zT), layout)
    yT = triatt_starting(attn_rows, zT, tb_full, layout, q_rows=q_rows, out=None, inplace_add=False)
    del zT, tb_full
    y = transpose_shards(yT, layout, chunks=a2a_chunks)
    del yT
    if inplace_add:
        from .dist import zadd

        zadd(z_shard, 0, zlen(z_shard), y)
        return z_shard
    return y


def triatt_dense(attn_rows: Callable[[object, object, Tuple[int, int]], object], z, tb_full):
    return attn_rows(z, tb_full, (0, int(z.shape[0])))


def blocks4(n: int, size: Optional[int]) -> List[Tuple[int, int]]:
    """Split range(n) into `size`-row blocks, merging the ragged tail into the last."""
    n = int(n)
    if not size or int(size) <= 0 or n <= int(size):
        return [(0, n)]
    size = int(size)
    if size % 4:
        raise RowpairRefused(f"row/query block size must be a positive multiple of 4, got {size}")
    k = n // size
    return [(i * size, (i + 1) * size if i < k - 1 else n) for i in range(k)]


def lever_rows(name: str) -> Optional[int]:
    """Return ROWPAIR_<name> as a block size, or None if unset or 0."""
    v = os.environ.get("ROWPAIR_" + name, "").strip()
    if not v or int(v) == 0:
        return None
    r = int(v)
    if r < 0 or r % 4:
        raise RowpairRefused(f"ROWPAIR_{name} must be a positive multiple of 4, got {v!r}")
    return r


def attend_query_blocks(
    core_fn: Callable[[object, object, object, Sequence[object]], object],
    q,
    k,
    v,
    biases: Sequence[object],
    qblock: Optional[int],
):
    """Run `core_fn` over query sub-blocks, with each softmax over all keys."""
    Q = int(q.shape[-2])
    if not qblock or int(qblock) >= Q:
        return core_fn(q, k, v, list(biases))
    o = None
    for j0, j1 in blocks4(Q, int(qblock)):
        ob = core_fn(q[..., j0:j1, :], k, v, [b if int(b.shape[-2]) == 1 else b[..., j0:j1, :] for b in biases])
        if o is None:
            o = ob.new_empty(tuple(ob.shape[:-2]) + (Q,) + tuple(ob.shape[-1:]))
        o[..., j0:j1, :] = ob
        del ob
    return o


class TriAttFns(object):
    """Callables for a model's starting-node triangle attention.

    `proj`, `mask_bias`, `wrap` and `core` are needed only by `triatt_update_jit_`. `attend`
    receives local row indices, unlike the global ones that `triatt_starting` passes to `attn_rows`.
    """

    def __init__(
        self,
        ln: Callable,
        bias: Callable,
        attend: Callable,
        *,
        proj: Optional[Callable] = None,
        mask_bias: Optional[Callable] = None,
        wrap: Optional[Callable] = None,
        core: Optional[Callable] = None,
        bias_transposed: bool = False,
    ):
        self.ln, self.bias, self.attend = ln, bias, attend
        self.proj, self.mask_bias, self.wrap, self.core, self.bias_transposed = (
            proj,
            mask_bias,
            wrap,
            core,
            bool(bias_transposed),
        )


def triangle_bias_shard(fns: TriAttFns, z_shard, tb_rows: Optional[int] = None, x_shard=None):
    """Compute this rank's rows of the triangle bias, [R, N, H]."""
    R = zlen(z_shard if x_shard is None else x_shard)
    tb_shard = None
    for i0, i1 in blocks4(R, tb_rows):
        x = fns.ln(zrows(z_shard, i0, i1)) if x_shard is None else zrows(x_shard, i0, i1)
        tb = fns.bias(x)
        if tb_shard is None:
            tb_shard = tb.new_empty((R,) + tuple(tb.shape[1:]))
        tb_shard[i0:i1] = tb
        del x, tb
    return tb_shard.contiguous()


def triangle_bias_rows(fns: TriAttFns, z_shard, layout: Layout, tb_rows: Optional[int] = None, x_shard=None):
    tb_shard = triangle_bias_shard(fns, z_shard, tb_rows, x_shard=x_shard)
    tb_full = gather_triangle_bias(tb_shard, layout)
    del tb_shard
    return tb_full


def triatt_update_(
    fns: TriAttFns,
    z_shard,
    mask_shard,
    layout: Layout,
    *,
    rows: int,
    stream: bool = True,
    tb_rows: Optional[int] = None,
    add: bool = True,
    stage: Optional[str] = None,
):
    """Apply starting-node triangle attention to this rank's pair rows in place.

    Run it on rows of z^T for the ending node.
    """
    require_sharded(layout, "triatt_update_")
    R = zlen(z_shard)
    N = int(z_shard.shape[1])
    if R != layout.R or N != layout.N:
        raise RowpairRefused(
            f"triatt_update_: z_shard shape {tuple(z_shard.shape)} does not match layout R={layout.R} N={layout.N}"
        )
    if mask_shard is None:
        mask_shard = z_shard.new_ones((R, N))
    tb_rows = tb_rows if tb_rows else lever_rows("TRIATT_ROWBLOCK")
    rows = max(1, int(rows))
    record_schedule(triatt_rows=rows, triatt_stream=bool(stream), triatt_tb_rows=int(tb_rows or 0))
    x_shard = None
    if not stream:  # LayerNorm the whole shard once, as upstream does.
        x_shard = torch.empty_like(z_shard)
        for i0, i1 in blocks4(R, tb_rows):
            x_shard[i0:i1] = fns.ln(z_shard[i0:i1])
    tb_full = triangle_bias_rows(fns, z_shard, layout, tb_rows, x_shard=x_shard)
    with stage_slot().plane(stage_word(stage), mask=mask_shard, rows=rows) as _slot:
        for w, (i0, i1) in enumerate(zblocks(R, rows)):
            _slot.window(w)
            x = fns.ln(z_shard[i0:i1]) if x_shard is None else x_shard[i0:i1]
            o = fns.attend(x, mask_shard[i0:i1], tb_full, (i0, i1))
            del x
            if add:
                zadd(z_shard, i0, i1, o)
            else:
                zwrite(z_shard, i0, i1, o)
            del o
    del tb_full, x_shard
    return z_shard


ENV_TRIATT_BIAS = "ROWPAIR_TRIATT_BIAS"  # `gather` replicates the [N, N, H] bias, `jit` keeps it sharded.
BIAS_WORDS = ("gather", "jit")
ENV_TRIATT_JIT_QBLOCK = "ROWPAIR_TRIATT_JIT_QBLOCK"
JIT_QBLOCK_DEFAULT = 2048
ENV_TRIATT_JIT_GROUP = "ROWPAIR_TRIATT_JIT_GROUP"
JIT_GROUP_DEFAULT = 4
ENV_TRIATT_JIT_PREFETCH = "ROWPAIR_TRIATT_JIT_PREFETCH"
ENV_TRIATT_JIT_PREP = "ROWPAIR_TRIATT_JIT_PREP"
JIT_PREP_WORDS = ("tile", "launch")
JIT_PREP_DEFAULT = "tile"
JIT_FIELDS = ("proj", "mask_bias", "wrap", "core")  # TriAttFns fields required by the jit schedule.


def triatt_bias_word(word: Optional[str] = None) -> str:
    """Return the bias schedule, `gather` or `jit`."""
    w = (os.environ.get(ENV_TRIATT_BIAS, "") if word is None else str(word)).strip().lower() or "gather"
    if w not in BIAS_WORDS:
        raise RowpairRefused(f"invalid {ENV_TRIATT_BIAS} value {w!r}, expected one of {BIAS_WORDS}")
    return w


def jit_fields_missing(fns) -> List[str]:
    return [f for f in JIT_FIELDS if getattr(fns, f, None) is None]


def _env_pos_int(name: str, default: int, multiple: int = 1) -> int:
    v = os.environ.get(name, "").strip()
    if not v:
        return int(default)
    try:
        n = int(v)
    except ValueError:
        n = 0
    if n <= 0 or n % int(multiple):
        raise RowpairRefused(
            f"{name}={v!r}: a positive integer" + (f" multiple of {multiple}" if multiple > 1 else "") + " expected"
        )
    return n


def jit_qblock(qblock: Optional[int] = None) -> int:
    if qblock is not None:
        q = int(qblock)
        if q <= 0 or q % 16:
            raise RowpairRefused(f"triatt jit: qblock must be a positive multiple of 16, got {qblock!r}")
        return q
    return _env_pos_int(ENV_TRIATT_JIT_QBLOCK, JIT_QBLOCK_DEFAULT, 16)


def jit_group(group: Optional[int] = None) -> int:
    if group is not None:
        g = int(group)
        if g <= 0:
            raise RowpairRefused(f"triatt jit: group must be a positive integer, got {group!r}")
        return g
    return _env_pos_int(ENV_TRIATT_JIT_GROUP, JIT_GROUP_DEFAULT)


def jit_prefetch(prefetch: Optional[bool] = None) -> bool:
    from .dist import env_flag

    return bool(prefetch) if prefetch is not None else env_flag(ENV_TRIATT_JIT_PREFETCH, True)


def jit_prep_word(prep: Optional[str] = None) -> str:
    w = (os.environ.get(ENV_TRIATT_JIT_PREP, "") if prep is None else str(prep)).strip().lower() or JIT_PREP_DEFAULT
    if w not in JIT_PREP_WORDS:
        raise RowpairRefused(f"invalid {ENV_TRIATT_JIT_PREP} value {w!r}, expected one of {JIT_PREP_WORDS}")
    return w


def jit_qblocks(N: int, qblock: int) -> List[Tuple[int, int]]:
    """Split range(N) into query blocks.

    Every rank must use the same blocks to keep the collectives in lockstep.
    """
    N, qblock = int(N), int(qblock)
    if qblock <= 0 or qblock >= N:
        return [(0, N)]
    return [(j0, min(N, j0 + qblock)) for j0 in range(0, N, qblock)]


class BiasBlockExchange(object):
    """Exchange query blocks of a row-sharded triangle bias just in time.

    Every rank must construct it with the same N, `qblock`, `transposed` and `layout`, and fetch in
    order 0, 1, ..., since each fetch issues collectives.
    """

    def __init__(
        self, tb_shard, layout: Layout, qblock: int, *, total: int, transposed: bool = False, prefetch: bool = True
    ):
        from .dist import comm, is_dist

        if tb_shard.dim() != 3 or int(tb_shard.shape[0]) != layout.R or int(tb_shard.shape[1]) != layout.N:
            raise RowpairRefused(
                f"BiasBlockExchange: tb_shard shape {tuple(tb_shard.shape)} does not match layout R={layout.R} "
                f"N={layout.N} (expected [R, N, H])"
            )
        require_sharded(layout, "BiasBlockExchange")
        self.tb = tb_shard.contiguous()
        self.lay = layout
        self.N, self.H = int(tb_shard.shape[1]), int(tb_shard.shape[2])
        self.qb = max(1, min(int(qblock), self.N))
        self.blocks = jit_qblocks(self.N, self.qb)
        self.nb = len(self.blocks)
        self.total = int(total)
        self.transposed = bool(transposed)
        self.cm = comm()
        self.dist = bool(is_dist())
        self.cuda = bool(tb_shard.is_cuda)
        self.prefetch = bool(prefetch) and self.cuda
        self.nbuf = 2 if self.prefetch else 1
        P, Rmax, N, H, qb = layout.P, layout.Rmax, self.N, self.H, self.qb
        self.padded = bool(layout.padded_is_global)
        if self.transposed:
            self.rows_out = P * Rmax if self.padded else N
            self.send = tb_shard.new_empty((Rmax, qb, H)) if self.padded else None
            self.bufs = [tb_shard.new_empty((self.rows_out, qb, H)) for _ in range(self.nbuf)]
        else:
            self.rows_out = qb
            self.send = None
            self.bufs = [tb_shard.new_empty((qb, N, H)) for _ in range(self.nbuf)]
        self.side = None
        self.ready = [None] * self.nbuf
        self.free = [None] * self.nbuf
        if self.prefetch:
            dev = tb_shard.device
            self.side = torch.cuda.Stream(device=dev)
            # The shard must be complete before side-stream copies read it.
            self.side.wait_stream(torch.cuda.current_stream(dev))
            self.ready = [torch.cuda.Event() for _ in range(self.nbuf)]
        self.issued = set()
        self.cursor = -1
        self.stats = {
            "fetches": 0,
            "collectives": 0,
            "wire_bytes": 0,
            "resident_bytes": int(
                sum(b.numel() * b.element_size() for b in self.bufs)
                + (self.send.numel() * self.send.element_size() if self.send is not None else 0)
            ),
        }

    # A ragged last block uses a contiguous prefix of the buffer, not a strided slice.
    def _buf(self, slot: int, w: int):
        b = self.bufs[slot]
        if self.transposed:
            return b.view(-1)[: self.rows_out * w * self.H].view(self.rows_out, w, self.H)
        return b[:w]

    def _snd(self, w: int):
        R = int(self.send.shape[0])
        return self.send.view(-1)[: R * w * self.H].view(R, w, self.H)

    def _collect(self, slot: int, j0: int, j1: int) -> None:
        """Gather bias query block [j0, j1) into buffer `slot` on the current stream."""
        lay, cm, tb = self.lay, self.cm, self.tb
        w = j1 - j0
        buf = self._buf(slot, w)
        esz = tb.element_size()
        if not self.transposed:
            for q, (q0, q1) in enumerate(lay.bounds):
                a0, a1 = max(q0, j0), min(q1, j1)
                if a1 <= a0:
                    continue
                reg = buf[a0 - j0 : a1 - j0]
                if q == lay.rank:
                    reg.copy_(tb[a0 - q0 : a1 - q0])
                if self.dist:
                    cm.bcast_(reg, src=q)
                    self.stats["collectives"] += 1
                    if q != lay.rank:
                        self.stats["wire_bytes"] += int(reg.numel()) * esz
        elif self.padded:
            snd = self._snd(w)
            R = lay.R
            if R > 0:
                snd[:R].copy_(tb[:, j0:j1])
            if int(snd.shape[0]) > R:
                snd[R:].zero_()
            cm.all_gather_into(buf, snd)
            self.stats["collectives"] += 1
            self.stats["wire_bytes"] += int(buf.numel() - snd.numel()) * esz
        else:
            for q, (q0, q1) in enumerate(lay.bounds):
                if q1 <= q0:
                    continue
                reg = buf[q0:q1]
                if q == lay.rank:
                    reg.copy_(tb[:, j0:j1])
                if self.dist:
                    cm.bcast_(reg, src=q)
                    self.stats["collectives"] += 1
                    if q != lay.rank:
                        self.stats["wire_bytes"] += int(reg.numel()) * esz
        self.stats["fetches"] += 1

    def _issue(self, f: int) -> None:
        slot = f % self.nbuf
        j0, j1 = self.blocks[f % self.nb]
        if self.prefetch:
            if self.free[slot] is not None:  # Wait until launches reading this buffer's previous block have finished.
                self.side.wait_event(self.free[slot])
            with torch.cuda.stream(self.side):
                self._collect(slot, j0, j1)
                self.ready[slot].record(self.side)
        else:
            self._collect(slot, j0, j1)
        self.issued.add(f)

    def view_of(self, slot: int, b: int):
        """Return block `b` as a [1, H, j1-j0, N] view, without copying."""
        j0, j1 = self.blocks[b]
        buf = self._buf(slot, j1 - j0)
        if self.transposed:
            return buf[: self.N].permute(2, 1, 0).unsqueeze(0)
        return buf.permute(2, 0, 1).unsqueeze(0)

    def get(self, f: int):
        """Return the query range and bias view for fetch `f`."""
        f = int(f)
        if f != self.cursor + 1 or f >= self.total:
            raise RowpairRefused(
                f"BiasBlockExchange.get({f}): fetches must be sequential in 0..{self.total - 1} "
                f"(last was {self.cursor})"
            )
        slot = f % self.nbuf
        if f not in self.issued:
            self._issue(f)
        if self.prefetch:
            torch.cuda.current_stream(self.tb.device).wait_event(self.ready[slot])
            if f + 1 < self.total:
                self._issue(f + 1)
        self.cursor = f
        return self.blocks[f % self.nb], self.view_of(slot, f % self.nb)

    def done(self, f: int) -> None:
        """Mark the buffer for fetch `f` as reusable once the kernels enqueued so far finish."""
        if self.prefetch:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.tb.device))
            self.free[int(f) % self.nbuf] = ev

    def close(self) -> dict:
        """Wait for the side stream, free the buffers and return the stats."""
        if self.prefetch and self.side is not None:
            torch.cuda.current_stream(self.tb.device).wait_stream(self.side)
        self.bufs = []
        self.send = None
        self.tb = None
        return dict(self.stats)


def _jit_agree(facts: tuple, what: str) -> None:
    """Check that all ranks agree on the jit schedule.

    A mismatch could hang the bias exchange.
    """
    from .dist import comm

    allf = comm().allgather_obj(tuple(facts))
    if any(tuple(f) != tuple(allf[0]) for f in allf):
        raise RowpairRefused(
            f"{what}: ranks disagree on the jit schedule settings (rows, qblock, group, transposed, N, Rmax, H) = "
            f"{allf}. Every rank must use the same {ENV_TRIATT_JIT_QBLOCK}, {ENV_TRIATT_JIT_GROUP} and chunk size."
        )


def triatt_update_jit_(
    fns: TriAttFns,
    z_shard,
    mask_shard,
    layout: Layout,
    *,
    rows: int,
    stream: bool = True,
    tb_rows: Optional[int] = None,
    add: bool = True,
    stage: Optional[str] = None,
    qblock: Optional[int] = None,
    group: Optional[int] = None,
    prefetch: Optional[bool] = None,
    prep: Optional[str] = None,
):
    """Apply starting-node triangle attention in place, keeping the triangle bias sharded.

    All ranks must use the same `rows`, `qblock` and `group`.
    """
    require_sharded(layout, "triatt_update_jit_")
    missing = jit_fields_missing(fns)
    if missing:
        raise RowpairRefused(f"triatt_update_jit_: TriAttFns is missing {missing}, required for {ENV_TRIATT_BIAS}=jit")
    R = zlen(z_shard)
    N = int(z_shard.shape[1])
    if R != layout.R or N != layout.N:
        raise RowpairRefused(
            f"triatt_update_jit_: z_shard shape {tuple(z_shard.shape)} does not match layout R={layout.R} N={layout.N}"
        )
    if mask_shard is None:
        mask_shard = z_shard.new_ones((R, N))
    tb_rows = tb_rows if tb_rows else lever_rows("TRIATT_ROWBLOCK")
    rows = max(1, int(rows))
    qb = min(jit_qblock(qblock), N)
    G = jit_group(group)
    pf = jit_prefetch(prefetch)
    transposed = bool(getattr(fns, "bias_transposed", False))
    x_shard = None
    if not stream:
        x_shard = torch.empty_like(z_shard)
        for i0, i1 in blocks4(R, tb_rows):
            x_shard[i0:i1] = fns.ln(z_shard[i0:i1])
    tb_shard = triangle_bias_shard(fns, z_shard, tb_rows, x_shard=x_shard)  # [R, N, H], this rank's rows only.
    H = int(tb_shard.shape[2])
    _jit_agree((rows, qb, G, int(transposed), N, int(layout.Rmax), H), "triatt_update_jit_")
    windows = list(zblocks(R, rows))  # Row windows of this rank. The group count uses `Rmax` to keep ranks in lockstep.
    n_win_global = -(-int(layout.Rmax) // rows)
    n_groups = -(-n_win_global // G)
    blocks = jit_qblocks(N, qb)
    nb = len(blocks)
    ex = BiasBlockExchange(tb_shard, layout, qb, total=n_groups * nb, transposed=transposed, prefetch=pf)
    record_schedule(
        triatt_rows=rows,
        triatt_stream=bool(stream),
        triatt_tb_rows=int(tb_rows or 0),
        triatt_bias=f"jit:qb{qb}:{nb}",
        triatt_jit_group=G,
        triatt_jit_prefetch=int(ex.prefetch),
    )
    tile_bytes = 0
    f = 0
    want_stage = stage_word(stage)
    pw = jit_prep_word(prep)
    sl = stage_slot()
    span = sl.tiles() if pw == "tile" else sl.plane("per_call")
    with span:
        if pw == "launch":
            record_schedule(triatt_jit_prep="launch")
        if want_stage != "per_call":
            record_schedule(triatt_stage="per_call:jit")
        for g in range(n_groups):
            wins = windows[g * G : (g + 1) * G]  # May be empty on ranks with fewer rows, which still join every fetch.
            xs, qkv, mbs, outs = [], [], [], []
            for i0, i1 in wins:
                x = fns.ln(z_shard[i0:i1]) if x_shard is None else x_shard[i0:i1]
                xs.append(x)
                qkv.append(tuple(fns.proj(x)))
                mbs.append(fns.mask_bias(mask_shard[i0:i1]))
                outs.append(None)
            if g == 0 and wins:
                q0_, k0_, v0_ = qkv[0]
                tile_bytes = G * (
                    xs[0].numel() * xs[0].element_size()
                    + sum(t.numel() * t.element_size() for t in (q0_, k0_, v0_))
                    + q0_.numel() * q0_.element_size()
                )
            for b in range(nb):
                (j0, j1), view = ex.get(f)
                sl.release()  # Buffers are refilled in place, so drop the bias cached from the previous block.
                for t, (i0, i1) in enumerate(wins):
                    q, k, v = qkv[t]
                    ob = fns.core(q[..., j0:j1, :], k, v, [mbs[t], view])  # [rows, H, j1-j0, D]
                    if outs[t] is None:
                        outs[t] = ob.new_empty(tuple(ob.shape[:-2]) + (N,) + tuple(ob.shape[-1:]))
                    outs[t][..., j0:j1, :] = ob
                    del ob
                ex.done(f)
                sl.release()
                f += 1
                del view
            for t, (i0, i1) in enumerate(wins):
                o = fns.wrap(outs[t], xs[t])
                if add:
                    zadd(z_shard, i0, i1, o)
                else:
                    zwrite(z_shard, i0, i1, o)
                outs[t] = None
                del o
            del xs, qkv, mbs, outs
    stats = ex.close()
    record_schedule(
        triatt_jit_fetches=int(stats["fetches"]),
        triatt_jit_gib=round((stats["resident_bytes"] + tile_bytes) / 2**30, 3),
        triatt_jit_wire_gib=round(stats["wire_bytes"] / 2**30, 3),
    )
    del ex, tb_shard, x_shard
    return z_shard


# Attention core settings.
CORE_KERNELS = ("flash_triattn", "cueq", "torch")
TIER_PREFIX = "tier:"
ENV_TRIATT_CORE = "ROWPAIR_TRIATT_CORE"  # Overrides the kit's `kernel=` choice for the attention core.
INT32_MAX = 2**31 - 1
# If 1, biases over 2**31-1 elements fall back to the model's own attention.
ENV_TRIATT_INT32_GUARD = "ROWPAIR_TRIATT_INT32_GUARD"
# Queries per flash launch when the bias exceeds int32 indexing.
ENV_TRIATT_FLASH_QBLOCK = "ROWPAIR_TRIATT_FLASH_QBLOCK"
FLASH_QBLOCK_DEFAULT = 2048

ENV_TRIATT_STAGE = "ROWPAIR_TRIATT_STAGE"
STAGE_WORDS = ("per_call", "once")
STAGE_DEFAULT = "per_call"
ENV_TRIATT_BIG = "ROWPAIR_TRIATT_BIG"
BIG_WORDS = ("qblocks", "native", "auto")
BIG_DEFAULT = "qblocks"
BIG_MARGIN_BYTES = 2 << 30  # GPU memory headroom beyond the staged bias that `auto` needs to choose `native`.
NATIVE_STAGED_PKGS = ("v11",)  # triattn_native versions with the bias-staging interface used here.
# Maps triattn_native kernel variants to modules that can stage the bias once.
NATIVE_STAGED_MEMBERS = {"cuda_b": "triattn_m1", "cuda_c": "triattn_mw", "cuda_80": "triattn_sm80"}
_NATIVE_EXT_MEMBER = {"triattn_m1_ext": "cuda_b", "triattn_mw_ext_g3x4": "cuda_c", "triattn_sm80_ext": "cuda_80"}


def stage_word(stage: Optional[str] = None) -> str:
    """Return the validated bias staging mode, `per_call` or `once`."""
    w = (os.environ.get(ENV_TRIATT_STAGE, "") if stage is None else str(stage)).strip().lower() or STAGE_DEFAULT
    if w not in STAGE_WORDS:
        raise RowpairRefused(f"{ENV_TRIATT_STAGE} / stage= must be one of {STAGE_WORDS}, got {w!r}")
    return w


def big_word(big: Optional[str] = None) -> str:
    """Return the validated strategy for biases too large for int32 indexing."""
    w = (os.environ.get(ENV_TRIATT_BIG, "") if big is None else str(big)).strip().lower() or BIG_DEFAULT
    if w not in BIG_WORDS:
        raise RowpairRefused(f"{ENV_TRIATT_BIG} / big= must be one of {BIG_WORDS}, got {w!r}")
    return w


def native_stage_member(cc, dtype: str = "bf16", head_dim: int = 32, S: int = 0, strided: bool = True) -> Optional[str]:
    """Return the selected triattn_native variant if it can stage the bias once, else None.

    `cc` is the compute capability, such as (8, 0), "9.0" or 9.0.
    """
    from ...kernels.triattn import triattn_native as CC

    if isinstance(cc, (tuple, list)):
        ccp = (int(cc[0]), int(cc[1]))
    else:
        w = str(cc).strip()
        major, _, minor = w.partition(".") if "." in w else (w[:-1], ".", w[-1:])
        ccp = (int(major), int(minor or 0))
    return _NATIVE_EXT_MEMBER.get(CC.route_extension(str(dtype), int(head_dim), int(S), bool(strided), ccp))


ENV_TRIATT_STAGE_ROOM = "ROWPAIR_TRIATT_STAGE_ROOM"


def stage_room_guard() -> bool:
    return os.environ.get(ENV_TRIATT_STAGE_ROOM, "1").strip().lower() not in ("0", "off", "false", "no")


def stage_need_bytes(
    kind: str, H: int, S: int, *, member: Optional[str] = None, qblock: Optional[int] = None, B: int = 1
) -> int:
    """Return the bytes of GPU memory needed to stage a bias, including temporaries."""
    B, H, S = int(B), int(H), int(S)
    c16 = -(-S // 16) * 16
    if kind == "triattn_native":
        if member in ("cuda_c", "cuda_80"):
            need = 4 * B * H * (-(-S // 128) * 128) * (-(-S // 64) * 64)
        else:
            need = native_staged_bytes(H, S, B)
        return need + 2 * B * H * S * S
    if kind == "flash_triattn":
        return 6 * B * H * S * c16 + 4 * B * H * (-(-S // 32)) + 4 * B * H * S * S
    if kind == "flash_qblocks":
        qb = int(qblock) if qblock else 2048
        return 6 * B * H * S * c16 + 4 * B * H * (-(-S // 32)) + 4 * B * H * min(qb, S) * S
    if kind == "flash_tile":
        qb = min(int(qblock) if qblock else 2048, S)
        return 6 * B * H * qb * c16 + 4 * B * H * (-(-qb // 32)) + 4 * B * H * qb * S
    return 0


def stage_room_margin(need: int) -> int:
    return max(1 << 30, int(need) // 20)


def _free_device_bytes(device) -> Optional[int]:
    if getattr(device, "type", None) != "cuda" or not torch.cuda.is_available():
        return None
    free, _total = torch.cuda.mem_get_info(device)
    try:
        st = torch.cuda.memory_stats(device)
        free += int(st.get("reserved_bytes.all.current", 0)) - int(st.get("allocated_bytes.all.current", 0))
    except Exception as e:  # noqa: BLE001
        from ...oom import is_oom

        if is_oom(e):
            raise
    return int(free)


def native_staged_bytes(H: int, S: int, B: int = 1) -> int:
    nq = nk = -(-int(S) // 128)
    return int(B) * int(H) * nq * 4 * (nk + 1) * 4096 * 4


def _plane_key(tb) -> tuple:
    """Return the staging cache key for a bias tensor view.

    The key includes the version counter to detect in-place writes.
    """
    try:  # Inference-mode tensors have no version counter.
        ver = int(tb._version)
    except RuntimeError:
        ver = -1
    return (
        int(tb.data_ptr()),
        tuple(int(s) for s in tb.shape),
        tuple(int(s) for s in tb.stride()),
        str(tb.dtype),
        str(tb.device),
        ver,
    )


class StagedBias(object):
    """A triangle bias converted to the kernel's layout and reused across row windows."""

    __slots__ = (
        "kernel", "key", "S", "H", "ops", "keyany", "scale", "member", "nbytes", "n_staged", "n_served", "sig_idx",
    )

    def __init__(self, kernel: str, key: tuple, S: int, H: int):
        self.kernel, self.key, self.S, self.H = str(kernel), key, int(S), int(H)
        self.ops = None
        self.keyany = None
        self.scale = None
        self.member = None
        self.nbytes = 0
        self.n_staged = 0
        self.n_served = 0
        self.sig_idx = None

    def drop(self) -> None:
        self.ops = None
        self.keyany = None
        self.nbytes = 0

    def same_keys(self, keyany) -> bool:
        """Return whether `keyany` matches the key mask baked into the staged bias."""
        a, b = self.keyany, keyany
        if a is None and b is None:
            return True
        if (a is None) != (b is None) or tuple(a.shape) != tuple(b.shape):
            return False
        return bool((a == b).all().item())


def _room_or_aside(
    slot, sb, kind: str, H: int, S: int, device, *, member: Optional[str] = None, qblock: Optional[int] = None
) -> None:
    if not stage_room_guard():
        return
    free = _free_device_bytes(device)
    if free is None:
        return
    need = stage_need_bytes(kind, H, S, member=member, qblock=qblock)
    margin = stage_room_margin(need)
    if int(free) >= need + margin:
        return
    slot.no_room = sb.key
    pre = "triatt_jit_prep" if kind == "flash_tile" else "triatt_stage"
    record_schedule(**{pre + "_need_gib": round(need / 2.0**30, 2), pre + "_free_gib": round(int(free) / 2.0**30, 2)})
    _log_core_once(
        "stage:no_room:%s:%d" % (kind, S),
        "%s: no room in GPU memory to stage the %s%s operand for the S=%d H=%d %s (need %.2f GiB + %.2f GiB "
        "margin, free %.2f GiB), so %s per call. Set %s=0 to skip this check."
        % (
            "jit prep=tile" if kind == "flash_tile" else "stage=once",
            kind,
            (":" + member) if member else "",
            S,
            H,
            "tile" if kind == "flash_tile" else "plane",
            need / 2.0**30,
            margin / 2.0**30,
            int(free) / 2.0**30,
            "each window of this tile prepares it" if kind == "flash_tile" else "this plane is staged",
            ENV_TRIATT_STAGE_ROOM,
        ),
    )
    raise _NoRoom("no_room")


def _host_bools(t) -> list:
    return [bool(x) for x in t.tolist()]


def _window_sigs(mask, blocks):
    m = mask if mask.dtype == torch.bool else (mask != 0)
    R, N = int(m.shape[0]), int(m.shape[-1])
    m = m.reshape(R, N)
    n = len(blocks)
    rows = int(blocks[0][1] - blocks[0][0]) if n else 0
    uniform = (
        n > 0
        and all(int(i0) == w * rows and int(i1) == min(R, (w + 1) * rows) for w, (i0, i1) in enumerate(blocks))
        and n * rows >= R > (n - 1) * rows
    )
    if uniform:
        if n * rows != R:
            m = torch.cat([m, torch.zeros(n * rows - R, N, dtype=torch.bool, device=m.device)], dim=0)
        return m.reshape(n, rows, N).any(dim=1)
    return (
        torch.stack([m[int(i0) : int(i1)].any(dim=0) for i0, i1 in blocks], dim=0)
        if n
        else torch.zeros(0, N, dtype=torch.bool, device=m.device)
    )


def _key_decision(slot, sb, sc: float, mask5, S: int):
    """Return whether this window needs the bias restaged, or None if unknown."""
    w = slot.cur_window
    plan = slot._plan(sb, mask5, S) if (w is not None and mask5 is not None) else None
    if sb.ops is None or sb.scale != float(sc):
        return True
    if mask5 is None:
        return sb.keyany is not None
    if plan is None:
        return None
    eq0, eqprev = plan
    if w >= len(eq0):
        return None
    st = sb.sig_idx
    if st is None:
        return True
    if st == w:
        return False
    if eq0[w] and eq0[st]:
        return False
    if eq0[w] != eq0[st]:
        return True
    return not (st == w - 1 and eqprev[w])


class StageSlot(object):
    """Holds the staged bias that a fused attention core reuses across row windows."""

    def __init__(self):
        self.mode = STAGE_DEFAULT
        self.armed = False
        self.staged = None
        self.planes = 0
        self.served = 0
        self.staged_n = 0
        self.restaged = 0
        self.aside_n = 0
        self.peak_bytes = 0
        self.kernels = set()
        self.asides = {}
        self.plane_mask = None
        self.plane_blocks = None
        self.cur_window = None
        self.keyplan = None
        self.keyplan_word = None
        self.keysyncs = 0
        self.no_room = None
        self.tile_on = False

    @contextlib.contextmanager
    def plane(self, mode: str = "once", *, mask=None, rows: Optional[int] = None, blocks=None):
        """Set the bias staging `mode` for the enclosed row loop."""
        mode = stage_word(mode)
        prev = (self.mode, self.armed, self.tile_on)
        self.release()
        self.mode, self.armed, self.tile_on = mode, True, False
        self.planes = 0
        self.served = 0
        self.staged_n = 0
        self.restaged = 0
        self.aside_n = 0
        self.peak_bytes = 0
        self.kernels = set()
        self.asides = {}
        self.cur_window = None
        self.keyplan = None
        self.keyplan_word = None
        self.keysyncs = 0
        self.no_room = None
        self.plane_mask, self.plane_blocks = (None, None)
        if mode == "once" and mask is not None and getattr(mask, "dim", lambda: 0)() == 2 and (rows or blocks):
            self.plane_mask = mask
            self.plane_blocks = (
                [(int(a), int(b)) for a, b in blocks]
                if blocks is not None
                else list(zblocks(int(mask.shape[0]), int(rows)))
            )
        record_schedule(triatt_stage=mode)
        try:
            yield self
        finally:
            self.release()
            self.mode, self.armed, self.tile_on = prev
            self.plane_mask = None
            self.plane_blocks = None
            self.cur_window = None
            self.keyplan = None

    @contextlib.contextmanager
    def tiles(self):
        """Stage each bias tile once per group of row windows within this context."""
        prev = (self.mode, self.armed, self.tile_on)
        self.release()
        self.mode, self.armed, self.tile_on = STAGE_DEFAULT, True, True
        self.planes = 0
        self.served = 0
        self.staged_n = 0
        self.restaged = 0
        self.aside_n = 0
        self.peak_bytes = 0
        self.kernels = set()
        self.asides = {}
        self.cur_window = None
        self.keyplan = None
        self.keyplan_word = None
        self.keysyncs = 0
        self.no_room = None
        self.plane_mask, self.plane_blocks = (None, None)
        record_schedule(triatt_stage=STAGE_DEFAULT, triatt_jit_prep="tile", triatt_jit_prep_tiles=0)
        try:
            yield self
        finally:
            self.release()
            words = dict(triatt_jit_prep_tiles=self.staged_n, triatt_jit_prep_served=self.served)
            if self.aside_n and self.staged_n:
                words.update(triatt_jit_prep="tile", triatt_jit_prep_asides=self.aside_n)
            elif not self.aside_n:
                words.update(triatt_jit_prep="tile")
            record_schedule(**words)
            self.mode, self.armed, self.tile_on = prev
            self.cur_window = None
            self.keyplan = None

    def tile(self) -> bool:
        return bool(self.armed and self.tile_on)

    def window(self, w: Optional[int]) -> None:
        """Set the row window that the next attention calls use."""
        self.cur_window = None if w is None else int(w)

    def _plan(self, sb: "StagedBias", mask5, S: int):
        """Precompute which windows have the same key mask as the first or the previous window."""
        if self.keyplan is not None:
            return self.keyplan if self.keyplan != "off" else None
        if self.plane_mask is None or not self.plane_blocks or mask5 is None:
            return None
        try:
            pm = self.plane_mask
            if int(pm.shape[-1]) != int(S) or pm.device != mask5.device:
                raise ValueError("plane_mask_shape")
            sig = _window_sigs(pm, self.plane_blocks)
            w = int(self.cur_window)
            if not 0 <= w < int(sig.shape[0]):
                raise ValueError("window_index")
            m5 = mask5 if mask5.dtype == torch.bool else (mask5 != 0)
            actual = m5.reshape(-1, int(S)).any(dim=0)
            eq0 = (sig == sig[0:1]).all(dim=1)
            eqprev = torch.cat(
                [torch.ones(1, dtype=torch.bool, device=sig.device), (sig[1:] == sig[:-1]).all(dim=1)], dim=0
            )
            ok = (sig[w] == actual).all().reshape(1)
            host = _host_bools(torch.cat([eq0, eqprev, ok], dim=0).to(torch.uint8))
            self.keysyncs += 1
            n = int(sig.shape[0])
            if not host[-1]:
                raise ValueError("mismatch")
            self.keyplan = (host[:n], host[n : 2 * n])
            self.keyplan_word = "plan"
        except Exception as e:  # noqa: BLE001
            from ...oom import is_oom

            if is_oom(e):
                raise
            self.keyplan = "off"
            self.keyplan_word = "mismatch" if str(e) == "mismatch" else "percall:%s" % type(e).__name__
        record_schedule(triatt_stage_keyplan=self.keyplan_word, triatt_stage_keysyncs=self.keysyncs)
        return self.keyplan if self.keyplan != "off" else None

    def note_keysync(self) -> None:
        self.keysyncs += 1
        if self.keyplan_word is None:
            self.keyplan_word = "percall"
        record_schedule(triatt_stage_keyplan=self.keyplan_word, triatt_stage_keysyncs=self.keysyncs)

    def once(self) -> bool:
        return bool(self.armed and self.mode == "once")

    def get(self, kernel: str, tb, S: int, H: int) -> "StagedBias":
        key = _plane_key(tb)
        sb = self.staged
        if sb is not None and sb.kernel == kernel and sb.key == key:
            return sb
        if sb is not None:
            self.restaged += 1
            sb.drop()
        self.staged = StagedBias(kernel, key, S, H)
        self.planes += 1
        return self.staged

    def note_staged(self, sb: "StagedBias") -> None:
        self.staged_n += 1
        self.kernels.add(sb.kernel)
        self.peak_bytes = max(self.peak_bytes, int(sb.nbytes))
        if sb.kernel == "flash_tile":
            if self.staged_n == 1 or self.staged_n % 64 == 0:
                record_schedule(
                    triatt_jit_prep="tile",
                    triatt_jit_prep_gib=round(self.peak_bytes / 2.0**30, 2),
                    triatt_jit_prep_tiles=self.staged_n,
                )
            return
        record_schedule(
            triatt_stage="once:" + "+".join(sorted(self.kernels)),
            triatt_stage_gib=round(self.peak_bytes / 2.0**30, 2),
            triatt_stage_planes=self.planes,
            triatt_stage_n=self.staged_n,
            triatt_stage_restaged=self.restaged,
        )

    def note_served(self, sb: "StagedBias") -> None:
        sb.n_served += 1
        self.served += 1
        if self.served == 1 or self.served % 64 == 0:
            record_schedule(
                **{("triatt_jit_prep_served" if sb.kernel == "flash_tile" else "triatt_stage_served"): self.served}
            )

    def aside(self, reason: str) -> None:
        self.aside_n += 1
        self.asides[reason] = self.asides.get(reason, 0) + 1
        from .trunk import census_token

        if self.tile_on:
            record_schedule(triatt_jit_prep="launch:%s" % census_token(reason), triatt_jit_prep_asides=self.aside_n)
            return
        record_schedule(triatt_stage_aside="%s=%d" % (census_token(reason), self.asides[reason]))

    def release(self) -> None:
        if self.staged is not None:
            self.staged.drop()
            self.staged = None
        if self.tile_on:
            self.no_room = None
        if self.served:
            record_schedule(**{("triatt_jit_prep_served" if self.tile_on else "triatt_stage_served"): self.served})


STAGE = StageSlot()  # Slot for the main thread. Other threads get their own from stage_slot().
_TL = __import__("threading").local()


def stage_slot() -> StageSlot:
    """Return the calling thread's StageSlot."""
    import threading

    if threading.current_thread() is threading.main_thread():
        return STAGE
    sl = getattr(_TL, "slot", None)
    if sl is None:
        sl = _TL.slot = StageSlot()
    return sl


def stage_bias_once(
    tb, kernel_word: str, S: Optional[int] = None, H: Optional[int] = None, *, slot: Optional[StageSlot] = None
) -> StagedBias:
    """Return the StagedBias for `tb` and `kernel_word`, or a new empty one."""
    sl = slot if slot is not None else stage_slot()
    S_ = int(tb.shape[-1]) if S is None else int(S)
    H_ = int(tb.shape[-3]) if H is None and tb.dim() >= 3 else int(H or 1)
    return sl.get(str(kernel_word), tb, S_, H_)


class _StageAside(Exception):
    """Raised when a call cannot use the staged bias and falls back to per-call staging."""

    sticky = True


class _NoRoom(_StageAside):
    """Raised when free device memory is too low to stage the bias."""

    sticky = False


def _native_member(q5, k5, v5, tb5, mask5):
    """Return `(name, module, ext)` for the native kernel selected for this call.

    Raises _StageAside if that kernel has no staged-bias entry point.
    """
    from ...kernels.triattn import triattn_native as CC

    if str(CC.ACTIVE_PKG) not in NATIVE_STAGED_PKGS:
        raise _StageAside("native_pkg:%s" % CC.ACTIVE_PKG)
    try:
        if "install" not in CC._STATE:
            CC.install(check=True)
        pkg = CC._module()
        name = pkg.route(q5, k5, v5, tb5, mask5)
    except Exception as e:  # noqa: BLE001
        from ...oom import is_oom

        if is_oom(e):
            raise
        raise _StageAside("native_route:%s" % type(e).__name__) from None
    modname = NATIVE_STAGED_MEMBERS.get(name)
    if modname is None:
        raise _StageAside("native_route:%s" % name)
    try:
        import importlib

        face = importlib.import_module(pkg.__name__ + "._face")
        face._resolve(name)
        M = importlib.import_module(modname)
        if name == "cuda_b":
            ext = M._EXT if getattr(M, "_EXT", None) is not None else M._build()
        else:
            ext = M._build()
    except Exception as e:  # noqa: BLE001
        from ...oom import is_oom

        if is_oom(e):
            raise
        raise _StageAside("native_member:%s:%s" % (type(e).__name__, str(e)[:60])) from None
    if name == "cuda_b":
        missing = [n for n in ("stage_mask", "stage_bias", "fwd") if not hasattr(ext, n)] + [
            n for n in ("_tma_ok", "FALLBACKS") if not hasattr(M, n)
        ]
    else:
        import inspect

        entry = getattr(M, "triangle_attention" if name == "cuda_c" else "triangle_attention_sm80", None)
        missing = [
            n
            for n in (("stage_mask", "stage_bias") + (("geometry",) if name == "cuda_80" else ()))
            if not callable(getattr(M, n, None))
        ]
        try:
            if entry is None or "bias_staged" not in inspect.signature(entry).parameters:
                missing.append("bias_staged")
        except (TypeError, ValueError):
            missing.append("bias_staged")
    if missing:
        raise _StageAside("native_contract:%s:%s" % (name, ",".join(missing)))
    return name, M, ext


def _native_staged_call(sb: StagedBias, q5, k5, v5, tb5, mask5, sc: float, slot: StageSlot):
    """Run the native kernel on one row window, using the staged bias."""
    name = sb.member[0]
    record_schedule(triatt_stage_member=name)
    if name == "cuda_b":
        return _native_staged_call_m1(sb, q5, k5, v5, tb5, mask5, sc, slot)
    return _native_staged_call_entry(sb, q5, k5, v5, tb5, mask5, sc, slot)


def _key_signature(mask5, B: int, N: int, S: int):
    """Return a `[B, S]` mask of keys that any row attends to, or None if unmasked."""
    if mask5 is None:
        return None
    m = mask5.reshape(B, N, S)
    return (m if m.dtype == torch.bool else (m != 0)).any(dim=1)


def _native_staged_call_entry(sb: StagedBias, q5, k5, v5, tb5, mask5, sc: float, slot: StageSlot):
    """Run the `cuda_c` or `cuda_80` kernel, reusing the staged bias when possible."""
    name, M, ext = sb.member
    B, N, H, S, D = (int(x) for x in q5.shape)
    if q5.dtype != torch.bfloat16 or k5.dtype != torch.bfloat16 or v5.dtype != torch.bfloat16:
        raise _StageAside("native_%s:dtype" % name)
    if (name == "cuda_c" and (D != 32 or S > 4096)) or (name == "cuda_80" and D not in (16, 32, 64)):
        raise _StageAside("native_%s:class_D%d_S%d" % (name, D, S))
    if tuple(k5.shape) != (B, N, H, S, D) or tuple(v5.shape) != (B, N, H, S, D):
        raise _StageAside("native_%s:kv_shape" % name)
    bias5 = tb5 if tb5.dim() == 5 else tb5.unsqueeze(0)
    if tuple(bias5.shape) != (B, 1, H, S, S):
        raise _StageAside("native_%s:bias_shape" % name)
    if mask5 is not None and tuple(mask5.shape) != (B, N, 1, 1, S):
        raise _StageAside("native_%s:mask_shape" % name)
    keysig = _key_signature(mask5, B, N, S)
    need = _key_decision(slot, sb, sc, mask5, S)
    if need is None:
        need = sb.ops is None or sb.scale != float(sc) or not sb.same_keys(keysig)
        if sb.ops is not None:
            slot.note_keysync()
    if need:
        restage = sb.ops is not None
        sb.drop()
        keyany = None
        if mask5 is not None:
            if name == "cuda_c":
                keyany = M.stage_mask(mask5, B, N, S, ext)[1]
            else:
                g = M.geometry(D, False)
                dense = all(int(t.stride(3)) <= 512 for t in (q5, k5, v5))
                small = S <= int(g["small_max"]) or (dense and S <= int(g["small_max_rows"]))
                R = int(M.geometry(D, True)["R"]) if small else int(g["R"])
                keyany = M.stage_mask(mask5, B, N, S, R, q5.device)[0]
        src = bias5 if bias5.is_contiguous() else bias5.contiguous()
        sb.ops = M.stage_bias(src, float(sc), keyany)
        del src
        sb.keyany, sb.scale, sb.sig_idx = keysig, float(sc), slot.cur_window
        sb.nbytes = int(sb.ops.numel()) * int(sb.ops.element_size())
        sb.n_staged += 1
        if restage:
            slot.restaged += 1
        slot.note_staged(sb)
    entry = M.triangle_attention if name == "cuda_c" else M.triangle_attention_sm80
    return entry(q5, k5, v5, bias5, mask5, float(sc), bias_staged=sb.ops)


def _native_staged_call_m1(sb: StagedBias, q5, k5, v5, tb5, mask5, sc: float, slot: StageSlot):
    """Run the `cuda_b` kernel, reusing the staged bias when possible."""
    _name, M1, ext = sb.member
    B, N, H, S, D = (int(x) for x in q5.shape)
    if not (q5.is_cuda and k5.is_cuda and v5.is_cuda and tb5.is_cuda and (mask5 is None or mask5.is_cuda)):
        raise _StageAside("native_m1:not_cuda")
    if D != 32 or q5.dtype != torch.bfloat16 or k5.dtype != torch.bfloat16 or v5.dtype != torch.bfloat16:
        raise _StageAside("native_m1:dtype_or_head_dim")
    if tuple(k5.shape) != (B, N, H, S, D) or tuple(v5.shape) != (B, N, H, S, D):
        raise _StageAside("native_m1:kv_shape")
    bias5 = tb5 if tb5.dim() == 5 else tb5.unsqueeze(0)
    if tuple(bias5.shape) != (B, 1, H, S, S):
        raise _StageAside("native_m1:bias_shape")
    qkv = []
    for t in (q5, k5, v5):
        if M1._tma_ok(t):
            qkv.append(t)
        else:
            M1.FALLBACKS["qkv_copy"] += 1
            qkv.append(t.contiguous())
    maskw = rowkind = kcend = kcstart = keyany = rowkc0 = rowkc1 = None
    mask = mask5
    if mask is not None:
        if tuple(mask.shape) != (B, N, 1, 1, S):
            raise _StageAside("native_m1:mask_shape")
        if mask.dtype != torch.bool:
            M1.FALLBACKS["mask_copy"] += 1
            mask = mask != 0
        if M1._MASK_COUNTS is None or M1._MASK_COUNTS.device != q5.device:
            M1._MASK_COUNTS = torch.zeros(2, dtype=torch.int32, device=q5.device)
        maskw, keyany, rowkind, kcend, kcstart, rowkc0, rowkc1 = ext.stage_mask(mask, M1._MASK_COUNTS)
    n_ctas = ((S + 127) // 128) * ((N + 2) // 3 + 1) * B * H
    fix = torch.empty(1 + 3 * n_ctas, dtype=torch.int32, device=q5.device)
    need = _key_decision(slot, sb, sc, mask, S)
    if need is None:
        need = sb.ops is None or sb.scale != float(sc) or not sb.same_keys(keyany)
        if sb.ops is not None:
            slot.note_keysync()
    if need:
        restage = sb.ops is not None
        sb.drop()
        sb.ops = ext.stage_bias(bias5, float(sc), keyany, fix)  # Also zeroes fix[0].
        sb.keyany, sb.scale, sb.sig_idx = keyany, float(sc), slot.cur_window
        sb.nbytes = int(sb.ops.numel()) * int(sb.ops.element_size())
        sb.n_staged += 1
        if restage:
            slot.restaged += 1
        slot.note_staged(sb)
    else:
        fix[0:1].zero_()  # The kernel expects this counter to start at 0.
    out = torch.empty(B, N, H, S, D, dtype=q5.dtype, device=q5.device)
    if M1._FIX_TOTAL is None or M1._FIX_TOTAL.device != q5.device:
        M1._FIX_TOTAL = torch.zeros(2, dtype=torch.int32, device=q5.device)
    ext.fwd(
        qkv[0], qkv[1], qkv[2], sb.ops, float(sc), out, fix, M1._FIX_TOTAL, maskw, rowkind, kcend, kcstart,
        rowkc0, rowkc1, 0, None,
    )
    return out


def int32_guard() -> bool:
    """Return whether biases over 2**31 - 1 elements fall back to upstream attention."""
    return os.environ.get(ENV_TRIATT_INT32_GUARD, "").strip() not in ("", "0")


def flash_qblock() -> int:
    """Return the flash kernel's query block size for biases too large for int32 indexing."""
    v = os.environ.get(ENV_TRIATT_FLASH_QBLOCK, "").strip()
    if not v:
        return FLASH_QBLOCK_DEFAULT
    try:
        n = int(v)
    except ValueError:
        n = 0
    if n <= 0:
        raise RowpairRefused(
            f"{ENV_TRIATT_FLASH_QBLOCK} must be a positive integer (queries per flash launch), got {v!r}"
        )
    return n


CORE_LEDGER = None
_CORE_STATE = {"served": 0, "fallback": 0, "kernel": None, "printed": set()}
# Counter updates are read-modify-write, so guard them across threads.
_CORE_STATE_LOCK = __import__("threading").Lock()
_BIAS_MEMO: dict = {}


def _log_core_once(key: str, msg: str) -> None:
    import sys

    if key not in _CORE_STATE["printed"]:
        _CORE_STATE["printed"].add(key)
        sys.stderr.write("[opt_core.rowpair] triatt core %s\n" % msg)
        sys.stderr.flush()


def core_ledger(min_tokens: int = 0, expected: Sequence[str] = ("below_gate",)):
    """Return the process-wide counters for attention_core, creating them on first use."""
    global CORE_LEDGER
    if CORE_LEDGER is None:
        from ...kernels import flash_triattn_serve as F1

        CORE_LEDGER = F1.ledger(min_tokens=int(min_tokens), expected=tuple(expected), origin="core")
        CORE_LEDGER.set("rowpair", 1)
    return CORE_LEDGER


def bias_hnn(tb_full, dtype=None):
    """Return the bias as contiguous `[1, 1, H, N, N]`, caching the most recent result.

    The cache compares tensors by identity and keeps `tb_full` alive.
    """
    dt = dtype if dtype is not None else tb_full.dtype
    if _BIAS_MEMO.get("src") is tb_full and _BIAS_MEMO.get("dtype") == dt:
        return _BIAS_MEMO["v"]
    _BIAS_MEMO.clear()
    v = tb_full.permute(2, 0, 1).to(dtype=dt).contiguous()[None, None]
    _BIAS_MEMO.update(src=tb_full, dtype=dt, v=v)
    return v


def _pick(biases: Sequence[object], which):
    if callable(which):
        return which(biases)
    if which in (None, "none"):
        return None
    idx = {"bias0": 0, "bias1": 1, "bias2": 2}[which]
    return biases[idx] if idx < len(biases) else None


_BUILD_FAILED = set()  # Calls whose kernel failed to build. Kept here, as some kits make a new core for each layer.


def attention_core(
    stock: Callable[[object, object, object, Sequence[object]], object],
    *,
    kernel: str = "flash_triattn",
    min_tokens: int = 0,
    ledger=None,
    scale: Optional[float] = None,
    layout: str = "bnhsd",
    mask_from="bias0",
    tri_bias="bias1",
    serve_dtypes: Sequence[str] = ("bfloat16", "float16"),
    stock_qblock: Optional[int] = None,
    expected: Sequence[str] = ("below_gate",),
    staged: Optional[StageSlot] = None,
    **kernel_kwargs,
) -> Callable:
    """Return a `core(q, k, v, biases)` that runs a fused triangle-attention kernel.

    Unsupported shapes and dtypes fall back to `stock`. Fused-kernel results may not be bitwise
    equal to upstream's.
    """
    from ...kernels import flash_triattn_serve as F1

    word = (os.environ.get(ENV_TRIATT_CORE, "") or kernel).strip().lower()
    src = "env" if os.environ.get(ENV_TRIATT_CORE, "") else "kit"
    tier = word[len(TIER_PREFIX) :] if word.startswith(TIER_PREFIX) and len(word) > len(TIER_PREFIX) else None
    if word not in CORE_KERNELS and tier is None:
        raise RowpairRefused(
            f"attention_core: invalid kernel {word!r}, expected one of {CORE_KERNELS} or 'tier:<name>'"
        )
    if layout not in ("bnhsd", "bhnsd"):
        raise RowpairRefused(f"attention_core: invalid layout {layout!r}, expected bnhsd or bhnsd")
    L = ledger if ledger is not None else core_ledger(min_tokens, expected)
    cueq_fn = None
    if word == "cueq":
        try:
            from cuequivariance_torch import triangle_attention as cueq_fn  # noqa: N813
        except Exception as e:  # noqa: BLE001
            raise RowpairRefused(f"attention_core: cueq_missing ({type(e).__name__}: {str(e)[:120]})") from None
        try:
            import cuequivariance_torch as _cq

            L.impl = "cueq@%s" % getattr(_cq, "__version__", "?")
        except Exception:  # noqa: BLE001
            L.impl = "cueq"
    elif word == "torch":
        L.impl = "torch"
    elif tier is not None:
        L.impl = "kernels.triattn:" + word
    L.set("kernel", word)
    L.set("rowpair", 1)
    _CORE_STATE["kernel"] = word
    record_schedule(triatt_core=word, triatt_core_src=src)
    serve_dt = tuple(serve_dtypes)
    guard_big = int32_guard()  # These environment settings are read once, when `attention_core` is called.
    qblock_big = flash_qblock()
    big_pref = big_word()
    slot_pinned = staged

    def _count(served: bool):
        key = "served" if served else "fallback"
        with _CORE_STATE_LOCK:
            _CORE_STATE[key] += 1
            record_schedule(triatt_core_served=_CORE_STATE["served"], triatt_core_fallback=_CORE_STATE["fallback"])

    def _stock_call(q, k, v, biases):
        if stock_qblock:
            return attend_query_blocks(stock, q, k, v, biases, int(stock_qblock))
        return stock(q, k, v, list(biases))

    rows_dim = -4 if layout == "bnhsd" else -3  # Row-batch axis of q in the caller's layout.

    def _win(t, r0, r1, rows):
        """Slice rows r0:r1 of t, leaving None and broadcast tensors unchanged."""
        if t is None or t.dim() < -rows_dim or int(t.shape[rows_dim]) != rows or (r0 == 0 and r1 == rows):
            return t
        idx = [slice(None)] * t.dim()
        idx[rows_dim] = slice(r0, r1)
        return t[tuple(idx)]

    def _to5(t):
        while t.dim() < 5:
            t = t.unsqueeze(0)
        return t

    def _bn(t):
        t5 = _to5(t)
        return t5.transpose(1, 2) if layout == "bhnsd" else t5

    def _fallback(reason, q, k, v, biases):
        L.fallback(reason)
        _count(False)
        return _stock_call(q, k, v, biases)

    ready = {"ok": False}
    tier_state = {"off": None, "big": None, "rect": None}

    def _slot() -> StageSlot:
        return slot_pinned if slot_pinned is not None else stage_slot()

    def _tier_sel(qs, ks, ms):
        from ...attn import pair_fused as _PF

        cc, dtype, D_, H_, S_ = _PF._call_class(qs, ks)
        form = "mask_bias" if ms is not None else "bias_only"
        key = ("sel", cc, dtype, D_, H_, S_, form)
        if key not in tier_state:
            try:
                sel = _PF.resolve_tier_core(tier, cc, dtype, D_, H_, S_, form=form)
                tier_state[key] = sel
                record_schedule(
                    triatt_cells=("measured:" if getattr(sel, "measured", False) else "nearest:")
                    + str(getattr(sel, "cell", None)),
                    triatt_tier_row=str(getattr(sel, "row", None)),
                )
            except Exception as e:  # noqa: BLE001
                from ...oom import is_oom

                if is_oom(e):
                    raise
                tier_state[key] = None
                record_schedule(triatt_cells="refused:%s" % getattr(e, "kind", type(e).__name__))
        return tier_state[key]

    def _big_policy(qs, ks, ms, H_, S_):
        key = ("big", S_)
        if key in tier_state:
            return tier_state[key]
        pol, why = "qblocks", ("default" if not os.environ.get(ENV_TRIATT_BIG, "").strip() else "env")
        if big_pref in ("native", "auto"):
            sel = _tier_sel(qs, ks, ms)
            row = getattr(sel, "row", None)
            if row != "triattn_native":
                pol, why = "qblocks", "tier_row=%s" % (row or "refused")
            elif big_pref == "native":
                pol, why = "native", "env"
            else:
                need = native_staged_bytes(H_, S_) + BIG_MARGIN_BYTES
                try:
                    free = int(torch.cuda.mem_get_info(qs.device)[0])
                except Exception as e:  # noqa: BLE001
                    from ...oom import is_oom

                    if is_oom(e):
                        raise
                    free = 0
                if free >= need:
                    pol, why = "native", "auto:free_%.1fGiB>=need_%.1fGiB" % (free / 2.0**30, need / 2.0**30)
                else:
                    pol, why = "qblocks", "auto:free_%.1fGiB<need_%.1fGiB" % (free / 2.0**30, need / 2.0**30)
        tier_state[key] = pol
        record_schedule(triatt_big="%s:%s" % (pol, why))
        _log_core_once(
            "big:%s" % S_,
            "kernel=%s: bias plane at S=%d exceeds the int32 index limit, using %s (%s)" % (word, S_, pol, why),
        )
        return pol

    def _staged_window(kind, qs, ks, vs, tb_src, ms, sc, stock5, S_, H_, D_):
        """Run one row window using the staged bias.

        Returns the output and whether the fused kernel ran, or raises _StageAside.
        """
        off = tier_state.get(("stage_off", kind, S_, D_))
        if off is not None:
            raise _StageAside(off)
        slot = _slot()
        sb = slot.get(kind, tb_src, S_, H_)
        # Don't retry staging a bias that already failed to fit in memory.
        if sb.ops is None and slot.no_room is not None and slot.no_room == sb.key:
            raise _NoRoom("no_room")
        if kind == "triattn_native":
            if sb.member is None:
                sb.member = _native_member(qs, ks, vs, tb_src, ms)
            if sb.ops is None:
                _room_or_aside(slot, sb, kind, H_, S_, qs.device, member=sb.member[0])
            o = _native_staged_call(sb, qs, ks, vs, tb_src, ms, sc, slot)
            L.serve(F1.shape_key(qs))
            slot.note_served(sb)
            return o, True
        before = L.served
        try:
            if kind in ("flash_triattn", "flash_tile"):
                if sb.ops is None:
                    if kind == "flash_tile":
                        _room_or_aside(slot, sb, kind, H_, int(ks.shape[3]), qs.device, qblock=S_)
                    else:
                        _room_or_aside(slot, sb, kind, H_, S_, qs.device)
                    sb.ops = F1.prep_bias(tb_src, head_dim=D_, dtype=qs.dtype)
                    sb.nbytes = int(sb.ops.nbytes)
                    sb.n_staged += 1
                    slot.note_staged(sb)
                o = F1.triangle_attention_prepped(
                    qs,
                    ks,
                    vs,
                    tb_src,
                    sb.ops,
                    mask=ms,
                    scale=sc,
                    ledger=L,
                    stock=stock5,
                    serve_dtypes=serve_dt,
                    **kernel_kwargs,
                )
            else:
                if sb.ops is None:
                    _room_or_aside(slot, sb, kind, H_, S_, qs.device, qblock=qblock_big)
                    sb.ops = F1.prep_bias_qblocks(tb_src, qblock=qblock_big, head_dim=D_, dtype=qs.dtype)
                    sb.nbytes = int(sum(p.nbytes for _, _, p in sb.ops))
                    sb.n_staged += 1
                    slot.note_staged(sb)
                o = F1.triangle_attention_prepped_qblocks(
                    qs,
                    ks,
                    vs,
                    tb_src,
                    sb.ops,
                    mask=ms,
                    scale=sc,
                    ledger=L,
                    stock=stock5,
                    serve_dtypes=serve_dt,
                    **kernel_kwargs,
                )
        except F1.Refusal as r:
            if r.kind == "prepped_unavailable":
                raise _StageAside("flash:%s" % r.kind) from None
            raise RowpairRefused(
                "%s (kernel=flash_triattn) cannot run in this process: %s. Run the kit with `--mode off`, or disable "
                "this optimization with kernel='torch' or %s=torch."
                % (getattr(F1, "LEVER", "F1.flash_triattn"), str(r)[:200], ENV_TRIATT_CORE)
            ) from r
        except ValueError as e:
            raise _StageAside("flash:%s" % str(e)[:40]) from None
        if L.served > before:
            slot.note_served(sb)
        return o, L.served > before

    def core(q, k, v, biases):
        biases = list(biases)
        if word == "torch":
            return _fallback("kernel_torch", q, k, v, biases)
        if not ready["ok"]:
            _lever_ready(F1, "flash_triattn" if tier is not None else word, q)
            ready["ok"] = bool(q.is_cuda)
        q5 = _bn(q)
        B, rows, H, S, D = (int(x) for x in q5.shape)
        SK = int(_bn(k).shape[3])  # Key count, which differs from S for query-block calls.
        rect = SK != S
        tb = _pick(biases, tri_bias)
        if tb is None:
            return _fallback("unsupported:no_triangle_bias", q, k, v, biases)
        tb5 = _to5(tb)
        if layout == "bhnsd" and int(tb5.shape[2]) != 1:
            tb5 = tb5.transpose(1, 2)
        if int(tb5.shape[1]) != 1 or int(tb5.shape[-1]) != SK or int(tb5.shape[-2]) != S:
            return _fallback("unsupported:triangle_bias_shape", q, k, v, biases)
        big = int(tb5.shape[-3]) * S * SK > INT32_MAX  # Bias has more elements than int32 indexing allows.
        if big and (guard_big or word == "cueq"):
            return _fallback("unsupported:bias_elems>int32", q, k, v, biases)
        mb = _pick(biases, mask_from)
        mask5 = None
        if mb is not None:
            m5 = _bn(mb) if not callable(mask_from) else _to5(mb)
            if m5.dtype != torch.bool:
                m5 = m5 == 0  # Additive mask bias is 0 at kept keys.
            if int(m5.shape[-2]) != 1 or int(m5.shape[-1]) != SK:
                return _fallback("unsupported:mask_shape", q, k, v, biases)
            mask5 = m5
        bigpol = "qblocks"
        if big and tier is not None and not rect:
            bigpol = _big_policy(q5, _bn(k), mask5, int(tb5.shape[-3]), S)
            if bigpol == "qblocks" and tier_state["big"] is None:
                tier_state["big"] = "flash_triattn:bias_elems>int32"
                record_schedule(triatt_core_tier_big=tier_state["big"])
                _log_core_once(
                    "tier:big",
                    "kernel=%s: pair bias has %d elements (above the int32 limit), using the "
                    "flash_triattn kernel per query block" % (word, int(tb5.shape[-3]) * S * S),
                )
            elif bigpol == "native" and tier_state["big"] is None:
                tier_state["big"] = "triattn_native:whole_window"
                record_schedule(triatt_core_tier_big=tier_state["big"])
        if rect and tier is not None and tier_state["rect"] is None:
            tier_state["rect"] = "flash_triattn:qblock"
            record_schedule(triatt_core_tier_rect=tier_state["rect"])
            _log_core_once(
                "tier:rect",
                "kernel=%s: tier kernels do not support query-block calls (S_q=%d, S_k=%d, ROWPAIR_TRIATT_BIAS=jit), "
                "using the flash_triattn kernel" % (word, S, SK),
            )
        slot = _slot()
        once = slot.once() and word != "cueq"
        tiled = rect and slot.tile() and word != "cueq"
        tb_src = tb5
        pc = {}

        def tb_percall():
            if "v" not in pc:
                t = tb_src
                if not big:  # Skip the copy for biases beyond int32 indexing, to save memory.
                    if word == "flash_triattn" and t.dtype != torch.float32:
                        t = t.float()
                    t = t.contiguous()
                pc["v"] = t
            return pc["v"]

        if not big:
            if not once and not tiled:
                tb5 = tb_percall()
        else:
            record_schedule(triatt_flash_qblock=qblock_big)
        sc = float(scale) if scale is not None else float(D) ** -0.5
        per = max(1, INT32_MAX // max(1, H * SK * D))  # Rows per launch so that kernel offsets fit in int32.
        outs = []
        for r0 in range(0, rows, per):
            r1 = min(rows, r0 + per)
            qs, ks, vs = (_bn(_win(t, r0, r1, rows)) for t in (q, k, v))
            ms = None
            if mask5 is not None:
                ms = mask5[:, r0:r1] if int(mask5.shape[1]) == rows else mask5
                ms = ms.expand(B, r1 - r0, 1, 1, SK).contiguous()

            def stock5(q_, k_, v_, b_, m_, s_, r0=r0, r1=r1):
                ob = _stock_call(
                    _win(q, r0, r1, rows),
                    _win(k, r0, r1, rows),
                    _win(v, r0, r1, rows),
                    [_win(bb, r0, r1, rows) for bb in biases],
                )
                return _bn(ob)

            dt_ok = str(qs.dtype).replace("torch.", "") in serve_dt
            kind = None
            if tier is not None and dt_ok and tier_state["off"] is None and not rect:
                if big:
                    kind = "triattn_native" if bigpol == "native" else ("flash_qblocks" if once else None)
                elif once:
                    kind = "triattn_native" if getattr(_tier_sel(qs, ks, ms), "row", None) == "triattn_native" else None
                    if kind is None:
                        slot.aside("unstaged_row:%s" % getattr(_tier_sel(qs, ks, ms), "row", None))
            elif word == "flash_triattn" and once and dt_ok and not rect:
                kind = "flash_qblocks" if big else "flash_triattn"
            if kind is None and tiled and dt_ok and not big and (word == "flash_triattn" or tier is not None):
                kind = "flash_tile"
            if kind == "triattn_native" and not once:
                try:
                    from ...attn import pair_fused as _PF

                    _tier_sel(qs, ks, ms)
                    o = _PF.core_attention(qs, ks, vs, tb_src, ms, core=word, scale=sc)
                except Exception as e:  # noqa: BLE001
                    from ...oom import is_oom

                    if is_oom(e):
                        raise
                    tier_state["off"] = "%s:%s" % (type(e).__name__, str(e)[:80])
                    record_schedule(triatt_core_tier_off=tier_state["off"], triatt_big="qblocks:native_refused")
                    _log_core_once(
                        "tier:%s" % type(e).__name__,
                        "kernel=%s is unavailable for a bias above the int32 index limit (%s: %s), falling back to "
                        "the flash_triattn kernel per query block" % (word, type(e).__name__, str(e)[:160]),
                    )
                else:
                    L.serve(F1.shape_key(qs))
                    _count(True)
                    outs.append(o)
                    continue
            elif kind is not None:
                try:
                    o, served = _staged_window(kind, qs, ks, vs, tb_src, ms, sc, stock5, S, H, D)
                except _StageAside as a:
                    if a.sticky:
                        tier_state[("stage_off", kind, S, D)] = str(a)
                    slot.aside(str(a)[:60])
                    _log_core_once(
                        "stage:%s:%s" % (kind, str(a)[:20]),
                        "kernel=%s %s is unavailable for %s (%s), falling back to preparing the bias on every call"
                        % (word, "jit prep=tile" if kind == "flash_tile" else "stage=once", kind, str(a)[:120]),
                    )
                except Exception as e:  # noqa: BLE001
                    from ...oom import is_oom

                    if is_oom(e):
                        raise
                    tier_state[("stage_off", kind, S, D)] = "%s:%s" % (type(e).__name__, str(e)[:60])
                    slot.aside("%s:%s" % (kind, type(e).__name__))
                    _log_core_once(
                        "stage:%s:%s" % (kind, type(e).__name__),
                        "kernel=%s %s is unavailable for %s (%s: %s), falling back to preparing the bias on every call"
                        % (
                            word,
                            "jit prep=tile" if kind == "flash_tile" else "stage=once",
                            kind,
                            type(e).__name__,
                            str(e)[:160],
                        ),
                    )
                else:
                    _count(served)
                    outs.append(o)
                    continue
            unbuilt = _BUILD_FAILED and (word, qs.dtype, S, H, D) in _BUILD_FAILED
            if tier is not None and not big and not rect and tier_state["off"] is None and dt_ok and not unbuilt:
                try:
                    from ...attn import pair_fused as _PF

                    _tier_sel(qs, ks, ms)
                    o = _PF.core_attention(qs, ks, vs, tb_percall(), ms, core=word, scale=sc)
                except Exception as e:  # noqa: BLE001
                    from ...oom import is_oom

                    if is_oom(e):
                        raise
                    tier_state["off"] = "%s:%s" % (type(e).__name__, str(e)[:80])
                    record_schedule(triatt_core_tier_off=tier_state["off"])
                    from ...kernels.safe_settings import is_build_failure

                    if "build_failed" in str(e) or is_build_failure(e):
                        _BUILD_FAILED.add((word, qs.dtype, S, H, D))
                    _log_core_once(
                        "tier:%s" % type(e).__name__,
                        "kernel=%s is unavailable (%s: %s), falling back to the flash_triattn kernel"
                        % (word, type(e).__name__, str(e)[:160]),
                    )
                else:
                    L.serve(F1.shape_key(qs))
                    _count(True)
                    outs.append(o)
                    continue
            if word == "cueq":
                try:
                    o = cueq_fn(qs, ks, vs, tb_percall(), mask=ms, scale=sc)
                except Exception as e:  # noqa: BLE001
                    from ...oom import is_oom

                    if is_oom(e):
                        raise
                    L.fallback("cueq_unsupported:%s" % type(e).__name__)
                    _log_core_once(
                        "cueq:%s" % type(e).__name__,
                        "cueq does not support this call (%s: %s), falling back to the original attention"
                        % (type(e).__name__, str(e)[:160]),
                    )
                    _count(False)
                    outs.append(stock5(qs, ks, vs, tb5, ms, sc))
                    continue
                L.serve(F1.shape_key(qs))
                _count(True)
            else:
                before = L.served
                try:
                    if big:
                        o = F1.triangle_attention_qblocks(
                            qs,
                            ks,
                            vs,
                            tb_percall(),
                            mask=ms,
                            scale=sc,
                            qblock=qblock_big,
                            ledger=L,
                            stock=stock5,
                            serve_dtypes=serve_dt,
                            **kernel_kwargs,
                        )
                    else:
                        o = F1.triangle_attention(
                            qs,
                            ks,
                            vs,
                            tb_percall(),
                            mask=ms,
                            scale=sc,
                            ledger=L,
                            stock=stock5,
                            serve_dtypes=serve_dt,
                            **kernel_kwargs,
                        )
                except F1.Refusal as r:
                    raise RowpairRefused(
                        "%s (kernel=flash_triattn) cannot run in this process: %s. Run the kit with `--mode off`, or "
                        "disable this optimization with kernel='torch' or %s=torch."
                        % (getattr(F1, "LEVER", "F1.flash_triattn"), str(r)[:200], ENV_TRIATT_CORE)
                    ) from r
                _count(L.served > before)
            outs.append(o)
        o5 = outs[0] if len(outs) == 1 else torch.cat(outs, dim=1)  # [B, rows, H, S, D]
        if layout == "bhnsd":
            o5 = o5.transpose(1, 2)
        return o5.reshape(tuple(q.shape[:-1]) + (int(o5.shape[-1]),))

    core.kernel = word
    core.ledger = L
    return core


def _lever_ready(F1, word: str, q) -> None:
    """Raise RowpairRefused unless the fused kernel can run in this process."""
    lever = getattr(F1, "LEVER", "F1.flash_triattn")
    if not q.is_cuda:
        raise RowpairRefused(
            "%s (kernel=%s) cannot run in this process: q is on %s, not a CUDA device. Run the kit with "
            "`--mode off`, or disable this optimization with kernel='torch' or %s=torch."
            % (lever, word, q.device.type, ENV_TRIATT_CORE)
        )
    if word == "flash_triattn":
        try:
            F1.require()
        except F1.Refusal as r:
            raise RowpairRefused(
                "%s (kernel=flash_triattn) cannot run in this process: %s. Run the kit with `--mode off`, or disable "
                "this optimization with kernel='torch' or %s=torch." % (lever, str(r)[:200], ENV_TRIATT_CORE)
            ) from None


def emit_core_line(tag: str, ledger=None, **evidence) -> str:
    """Emit the log line for the triangle-attention kernel."""
    from ...kernels import flash_triattn_serve as F1
    from ...report import emit

    L = ledger if ledger is not None else core_ledger()
    if _CORE_STATE["kernel"] in (None, "flash_triattn"):
        return F1.emit_line(L, tag, **evidence)
    if L.origin is None:
        L.origin = "core"
    return emit(L.line(tag, **evidence))


def describe_core(ledger=None) -> dict:
    """Return triangle-attention kernel statistics and call counts as a dict."""
    L = ledger if ledger is not None else core_ledger()
    d = dict(L.fields())
    d.update(kernel=_CORE_STATE["kernel"], core_served=_CORE_STATE["served"], core_fallback=_CORE_STATE["fallback"])
    return d

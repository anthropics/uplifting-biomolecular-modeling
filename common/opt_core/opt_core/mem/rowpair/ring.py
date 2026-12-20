"""Peer-to-peer transposes and ring passes for a row-sharded pair tensor.

Each rank holds `z_loc[*, n_loc, N, C]`, rows `r0:r1` of `z[*, N, N, C]`. Every rank must call each
function the same number of times, even if its block is empty.
"""

from __future__ import annotations

from typing import Iterator, List, Optional, Sequence, Tuple

from . import RowpairRefused
from ._torch import torch
from .dist import Layout, comm, env_float, env_int, require_schedule_dtype

__all__ = [
    "transpose_shard", "transpose_shard_streamed", "transpose_shard_inplace_", "transpose_band", "ring_pass",
    "transpose_budget_exceeded", "transpose_send_bytes", "TRANSPOSE_BUDGET_GB",
]

TRANSPOSE_BUDGET_GB = 24.0


def _numel(shape) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def _lead_C(z_loc) -> Tuple[List[int], int]:
    if z_loc.dim() < 3:
        raise RowpairRefused(f"ring: a [*, n_loc, N, C] shard is required, got shape {tuple(z_loc.shape)}")
    return list(z_loc.shape[:-3]), int(z_loc.shape[-1])


def _check_shard(z_loc, layout: Layout, what: str) -> None:
    if int(z_loc.shape[-3]) != layout.n_loc or int(z_loc.shape[-2]) != layout.N:
        raise RowpairRefused(
            f"{what}: shard shape {tuple(z_loc.shape)} does not match layout rows "
            f"{layout.r0}:{layout.r1} of N={layout.N}"
        )


def _transpose_out(z_loc, layout: Layout, out):
    """Allocate or validate the `[*, n_loc, N, C]` output buffer."""
    lead, C = _lead_C(z_loc)
    want = lead + [layout.n_loc, layout.N, C]
    if out is None:
        return torch.empty(want, dtype=z_loc.dtype, device=z_loc.device)
    if list(out.shape) != want or out.dtype != z_loc.dtype or not out.is_contiguous():
        raise RowpairRefused(
            f"transpose out= must be a contiguous {want} {z_loc.dtype} tensor, got {tuple(out.shape)} {out.dtype}"
        )
    if out.untyped_storage().data_ptr() == z_loc.untyped_storage().data_ptr():
        raise RowpairRefused("transpose out= must not alias the input shard")
    return out


def transpose_send_bytes(z_loc, layout: Layout) -> int:
    lead, C = _lead_C(z_loc)
    n_lead = 1
    for d in lead:
        n_lead *= int(d)
    return int(n_lead * layout.n_loc * (layout.N - layout.n_loc) * C * z_loc.element_size())


def transpose_budget_exceeded(z_loc, layout: Layout, budget_gb: Optional[float] = None) -> bool:
    """Return True if the send buffers for the whole transpose would exceed the budget.

    Uses `n_max` so that every rank makes the same choice.
    """
    if layout.P <= 1:
        return False
    lead, C = _lead_C(z_loc)
    n_lead = 1
    for d in lead:
        n_lead *= int(d)
    worst = n_lead * layout.n_max * (layout.N - min(q1 - q0 for q0, q1 in layout.parts)) * C * z_loc.element_size()
    budget = env_float("ROWPAIR_TRANSPOSE_BUDGET_GB", TRANSPOSE_BUDGET_GB) if budget_gb is None else float(budget_gb)
    return worst > budget * 1e9


def _record(form: str) -> None:
    from .evidence import record_schedule

    record_schedule(transpose_form=form)


def transpose_shard(
    z_loc, layout: Layout, out=None, *, budget_gb: Optional[float] = None, peers_in_flight: Optional[int] = None
):
    """Return rows r0:r1 of `z^T`, streaming when the send buffers would exceed the budget."""
    _check_shard(z_loc, layout, "transpose_shard")
    if transpose_budget_exceeded(z_loc, layout, budget_gb):
        k = env_int("ROWPAIR_TRANSPOSE_PEERS", 1) if peers_in_flight is None else int(peers_in_flight)
        return transpose_shard_streamed(z_loc, layout, peers_in_flight=k, out=out)
    cm = comm()
    lead, C = _lead_C(z_loc)
    out = _transpose_out(z_loc, layout, out)
    st, site = None, None
    if layout.P > 1:
        _record("all")
        st = cm.staging
        site = st.enter("transpose_shard")
    send, recv = {}, {}
    try:
        for s, (c0, c1) in enumerate(layout.parts):
            if c1 <= c0:
                continue
            blk = z_loc[..., :, c0:c1, :]
            if s == layout.rank:
                out[..., :, layout.r0 : layout.r1, :].copy_(blk.transpose(-2, -3))
            else:
                if layout.n_loc > 0:
                    sb = st.buffer(site, f"send{s}", lead + [c1 - c0, layout.n_loc, C], z_loc.dtype, z_loc.device)
                    sb.copy_(blk.transpose(-2, -3))
                    send[s] = sb
                    recv[s] = st.buffer(site, f"recv{s}", lead + [layout.n_loc, c1 - c0, C], z_loc.dtype, z_loc.device)
        if layout.P > 1:
            cm.p2p(send, recv, "transpose_shard")
        for s, t in recv.items():
            c0, c1 = layout.parts[s]
            out[..., :, c0:c1, :].copy_(t)
    finally:
        if st is not None:
            st.exit(site)
    del send, recv
    return out


def transpose_shard_streamed(z_loc, layout: Layout, peers_in_flight: int = 1, out=None):
    """Transpose like `transpose_shard`, exchanging with `peers_in_flight` peers per step."""
    _check_shard(z_loc, layout, "transpose_shard_streamed")
    P = layout.P
    lead, C = _lead_C(z_loc)
    out = _transpose_out(z_loc, layout, out)
    out[..., :, layout.r0 : layout.r1, :].copy_(z_loc[..., :, layout.r0 : layout.r1, :].transpose(-2, -3))
    if P == 1:
        return out
    cm = comm()
    k = max(1, int(peers_in_flight))
    _record(f"streamed:{k}")
    st = cm.staging
    site = st.enter("transpose_shard_streamed")
    steps = list(range(1, P))
    cap = [_numel(lead) * layout.n_loc * layout.Rmax * C]
    try:
        for i in range(min(k, len(steps))):
            st.buffer(site, f"send#{i}", cap, z_loc.dtype, z_loc.device)
            st.buffer(site, f"recv#{i}", cap, z_loc.dtype, z_loc.device)
        for g in range(0, len(steps), k):
            send, recv = {}, {}
            for i, d in enumerate(steps[g : g + k]):
                dst = (layout.rank + d) % P
                src = (layout.rank - d) % P
                d0, d1 = layout.parts[dst]
                s0, s1 = layout.parts[src]
                if layout.n_loc > 0 and d1 > d0:
                    sb = st.buffer(site, f"send#{i}", lead + [d1 - d0, layout.n_loc, C], z_loc.dtype, z_loc.device)
                    sb.copy_(z_loc[..., :, d0:d1, :].transpose(-2, -3))
                    send[dst] = sb
                if layout.n_loc > 0 and s1 > s0:
                    recv[src] = st.buffer(
                        site, f"recv#{i}", lead + [layout.n_loc, s1 - s0, C], z_loc.dtype, z_loc.device
                    )
            cm.p2p(send, recv, "transpose_shard_streamed")
            for src, t in recv.items():
                s0, s1 = layout.parts[src]
                out[..., :, s0:s1, :].copy_(t)
            del send, recv
    finally:
        st.exit(site)
    return out


def transpose_shard_inplace_(z_loc, layout: Layout, peers_in_flight: int = 1):
    """Overwrite `z_loc` with rows r0:r1 of `z^T` by pairwise block swaps."""
    _check_shard(z_loc, layout, "transpose_shard_inplace_")
    if not z_loc.is_contiguous():
        raise RowpairRefused("transpose_shard_inplace_ needs a contiguous shard")
    P = layout.P
    lead, C = _lead_C(z_loc)
    diag = z_loc[..., :, layout.r0 : layout.r1, :]
    # Clone explicitly: with n_loc == 1, `.contiguous()` returns the block itself and `copy_` rejects the alias.
    tmp = diag.transpose(-2, -3).clone(memory_format=torch.contiguous_format)
    diag.copy_(tmp)
    del tmp, diag
    if P == 1:
        return z_loc
    cm = comm()
    P2 = 1
    while P2 < P:
        P2 *= 2
    steps = list(range(1, P2))
    k = max(1, int(peers_in_flight))
    _record(f"inplace:{k}")
    st = cm.staging
    site = st.enter("transpose_shard_inplace_")
    cap = [_numel(lead) * layout.n_loc * layout.Rmax * C]
    try:
        for i in range(min(k, len(steps))):
            st.buffer(site, f"send#{i}", cap, z_loc.dtype, z_loc.device)
            st.buffer(site, f"recv#{i}", cap, z_loc.dtype, z_loc.device)
        for g in range(0, len(steps), k):
            send, recv = {}, {}
            for i, d in enumerate(steps[g : g + k]):
                peer = layout.rank ^ d
                if peer >= P:
                    continue
                p0, p1 = layout.parts[peer]
                if layout.n_loc > 0 and p1 > p0:
                    sb = st.buffer(site, f"send#{i}", lead + [p1 - p0, layout.n_loc, C], z_loc.dtype, z_loc.device)
                    sb.copy_(z_loc[..., :, p0:p1, :].transpose(-2, -3))
                    send[peer] = sb
                    recv[peer] = st.buffer(
                        site, f"recv#{i}", lead + [layout.n_loc, p1 - p0, C], z_loc.dtype, z_loc.device
                    )
            cm.p2p(send, recv, "transpose_shard_inplace_")  # Every rank enters every round, even with no peer.
            for peer, t in recv.items():
                p0, p1 = layout.parts[peer]
                z_loc[..., :, p0:p1, :].copy_(t)
            del send, recv
    finally:
        st.exit(site)
    return z_loc


def transpose_band(z_loc, layout: Layout, windows: Sequence[Tuple[int, int]]):
    """Return this rank's band of `z^T` rows, or None if its window is empty.

    `windows[q]` is the range `(w0, w1)` of `z^T` rows that rank q wants.
    """
    _check_shard(z_loc, layout, "transpose_band")
    lead, C = _lead_C(z_loc)
    if len(windows) != layout.P:
        raise RowpairRefused(f"transpose_band: expected {layout.P} windows, got {len(windows)}")
    if layout.P > 1:
        comm().check_replicated_arg([(int(a), int(b)) for a, b in windows], "transpose_band: windows")
    w0m, w1m = windows[layout.rank]
    wm = max(0, int(w1m) - int(w0m))
    out = torch.empty(lead + [wm, layout.N, C], dtype=z_loc.dtype, device=z_loc.device) if wm > 0 else None
    send, recv = {}, {}
    st, site = None, None
    if layout.P > 1:
        st = comm().staging
        site = st.enter("transpose_band")
    try:
        for q, (w0, w1) in enumerate(windows):
            w0, w1 = int(w0), int(w1)
            w = max(0, w1 - w0)
            if q == layout.rank:
                if w > 0 and layout.n_loc > 0:
                    out[..., :, layout.r0 : layout.r1, :].copy_(z_loc[..., :, w0:w1, :].transpose(-2, -3))
                continue
            if w > 0:
                if not (0 <= w0 and w1 <= layout.N):
                    raise RowpairRefused(f"transpose_band: window {(w0, w1)} of rank {q} outside [0, {layout.N}]")
                if layout.n_loc > 0:
                    sb = st.buffer(site, f"send{q}", lead + [w, layout.n_loc, C], z_loc.dtype, z_loc.device)
                    sb.copy_(z_loc[..., :, w0:w1, :].transpose(-2, -3))
                    send[q] = sb
            q0, q1 = layout.parts[q]
            if wm > 0 and q1 > q0:
                recv[q] = st.buffer(site, f"recv{q}", lead + [wm, q1 - q0, C], z_loc.dtype, z_loc.device)
        if layout.P > 1:
            comm().p2p(send, recv, "transpose_band")
        for q, t in recv.items():
            q0, q1 = layout.parts[q]
            out[..., :, q0:q1, :].copy_(t)
    finally:
        if st is not None:
            st.exit(site)
    del send, recv
    return out


def ring_pass(
    own, layout: Layout, shapes: Sequence[Optional[Sequence[int]]], dtype=None, device=None
) -> Iterator[Tuple[int, object]]:
    """Yield `(src, block)` around the ring, starting the next transfer before yielding.

    A yielded block is valid until `next()` and must not be modified.
    """
    P, r = layout.P, layout.rank
    if len(shapes) != P or (own is None) != (shapes[r] is None):
        raise RowpairRefused(
            f"ring_pass: shapes has {len(shapes)} entries for P={P}, own is {'None' if own is None else 'given'} "
            f"while shapes[rank] is {'None' if shapes[r] is None else 'given'}"
        )
    if own is not None:
        require_schedule_dtype(own, dtype, device, "ring_pass: own block")
        dtype, device = own.dtype, own.device
        if tuple(own.shape) != tuple(shapes[r]) or not own.is_contiguous():
            raise RowpairRefused(
                f"ring_pass: own block has shape {tuple(own.shape)} (contiguous={own.is_contiguous()}), expected a "
                f"contiguous block with shape {tuple(shapes[r])}"
            )
    if P == 1:
        if own is not None:
            yield r, own
        return
    if dtype is None or device is None:
        raise RowpairRefused("ring_pass: dtype and device are required on a rank that has no block of its own")
    cm = comm()
    cm.check_replicated_arg([None if s is None else [int(x) for x in s] for s in shapes], "ring_pass: shapes")
    st = cm.staging
    site = st.enter("ring_pass")
    nmax = max([_numel(s) for s in shapes if s is not None] + [1])
    nxt, prv = (r + 1) % P, (r - 1) % P
    cur, cur_src = None, r
    try:
        if own is not None:  # Send a copy instead of the caller's tensor.
            cur = st.buffer(site, "own", [nmax], dtype, device)[: _numel(shapes[r])].view([int(x) for x in shapes[r]])
            cur.copy_(own)
        for step in range(P):
            nsrc = (r - step - 1) % P
            h, incoming = None, None
            if step < P - 1:
                if shapes[nsrc] is not None:
                    flat = st.buffer(site, "AB"[step % 2], [nmax], dtype, device)
                    incoming = flat[: _numel(shapes[nsrc])].view([int(x) for x in shapes[nsrc]])
                h = cm.p2p_start(
                    {nxt: cur} if cur is not None else {}, {prv: incoming} if incoming is not None else {}, "ring_pass"
                )
            if cur is not None:
                yield cur_src, cur
            if step < P - 1:
                h.wait()
            cur, cur_src = incoming, nsrc
    finally:
        st.exit(site)

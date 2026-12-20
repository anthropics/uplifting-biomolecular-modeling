"""Row-sharded recycling trunk for pair-representation models.

Each rank holds only its row shard `z_loc = z[..., r0:r1, :, :]` of shape [*, R, N, C], from pair
init through every recycling iteration. The single representations `s` and `s_input` are replicated
on all ranks.

Every statement below equals the dense statement element for element; a GEMM inside an engine
callable runs at `M = rows` instead of `M = N` (bit-exact iff the kernel is M-invariant: CPU fp32 at
one thread is).
"""

from __future__ import annotations

import os
import re
import threading
import time
from typing import Callable, Dict, Optional, Sequence, Tuple

from . import RowpairRefused
from ._torch import torch
from .dist import (
    checksum,
    comm,
    is_dist,
    RowpairRefused,
    Layout,
    allreduce_checksum,
    env_int,
    require_sharded,
    env_flag,
)
from .evidence import record_schedule
from .shard import (
    choose_block_rows,
    iter_row_blocks,
    owns_whole_storage,
    produce_rows_,
    release_storage_,
    storage_resizable,
    unshard_rows,
    unshard_rows_to_rank0,
)

__all__ = [
    "same_rows", "reloffset_rows", "relpos_onehot_rows", "outer_sum_rows", "feature_rows", "pair_mask_rows",
    "init_pair_shard", "recycle_shard_", "ShardPark", "park_pool", "park_strict", "host_alloc", "guard_replicated",
    "guard_replicated_params", "guard_rng_replicated", "run_trunk_sharded", "TrunkOut", "INIT_TRANSIENT_CHANNELS",
    "GATHERS", "GUARDS", "REPLICATED", "ENV_PARK_ZINIT", "ENV_PARK_STRICT", "ENV_PARK_PIN_MAX_GB", "ENV_HOST_SLAB",
    "ENV_HOST_SLAB_STRICT", "HOST_SLAB_MODES", "host_slab_mode", "HostSlabLease", "LeasedHost", "park_host",
    "host_slab_lease", "host_slab_leases", "host_slab_bytes", "release_host_slabs", "release_free_host_slabs",
    "ZINIT_RECOMPUTE", "ZINIT_PARK_MODES", "zinit_park_mode", "init_grid", "census_token", "store_rows",
    "ENV_HOST_TRIM", "HOST_TRIM_MODES", "host_trim_mode", "host_trim", "HOST_TRIM_STATS", "DevicePeak",
    "ENV_TEMPL_ORDER_NAME",
]

LEVER = "rowpair.trunk"
# Set to 1 to offload z_init to host memory, or `recompute` to rebuild it on demand.
ENV_PARK_ZINIT = "ROWPAIR_PARK_ZINIT"
ENV_PARK_STRICT = "ROWPAIR_PARK_STRICT"  # 1: raise if memory can't be pinned, instead of using pageable memory.
ENV_PARK_PIN_MAX_GB = "ROWPAIR_PARK_PIN_MAX_GB"  # Pinned host memory cap per offload pool, in GiB.
ENV_PARK_CHUNK_GIB = "ROWPAIR_PARK_CHUNK_GIB"  # GiB per host chunk (default 8, 0 for one allocation).
ENV_PARK_ZINIT_HOLD = "ROWPAIR_PARK_ZINIT_HOLD"  # 1: keep offloaded z_init until trunk exit.
ENV_HOST_SLAB = "ROWPAIR_HOST_SLAB"  # With `lease`, each rank reuses one host buffer (the slab) for offloaded tensors.
ENV_HOST_SLAB_STRICT = "ROWPAIR_HOST_SLAB_STRICT"  # 1: raise if the host slab is requested while already held.
HOST_SLAB_MODES = ("private", "lease")
ENV_HOST_TRIM = "ROWPAIR_HOST_TRIM"  # Free torch's cached pinned host blocks after the template stage.
HOST_TRIM_MODES = ("auto", "0", "1")  # `auto` trims only with ROWPAIR_HOST_SLAB=lease.
ENV_TEMPL_ORDER_NAME = "ROWPAIR_TEMPL_ORDER"  # Used here only to enable peak memory logging for the template stage.
ZINIT_RECOMPUTE = "recompute"
ZINIT_PARK_MODES = ("resident", "parked", ZINIT_RECOMPUTE)
INIT_TRANSIENT_CHANNELS = 3  # By default, init_pair_shard budgets memory for three [rows, N, C] tensors per row block.
GATHERS = ("none", "all", "rank0")
GUARDS = ("rng", "off")
REPLICATED = "s,s_input,m"


def _env_flag(name: str, default: str = "0") -> bool:
    return env_flag(name, str(default).strip().lower() not in ("", "0", "false", "no", "off"))


_TOKEN_OPEN = re.compile(r"\s*\(\s*")
_TOKEN_WS = re.compile(r"\s+")


def census_token(text) -> str:
    """Format `text` as a `record_schedule` value, which can't contain whitespace."""
    t = str(text).strip()
    t = _TOKEN_OPEN.sub(":", t, count=1)
    t = _TOKEN_OPEN.sub(".", t).replace(")", "")
    t = _TOKEN_WS.sub("_", t)
    return t or "-"


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def host_slab_mode() -> str:
    """Return the host slab mode from ROWPAIR_HOST_SLAB: `private` or `lease`."""
    v = os.environ.get(ENV_HOST_SLAB, "").strip().lower()
    if v in ("", "0", "private", "off", "no", "false"):
        return "private"
    if v in ("lease", "1", "on", "yes", "true"):
        return "lease"
    raise RowpairRefused(f"invalid {ENV_HOST_SLAB} value {v!r}, expected one of {HOST_SLAB_MODES}", LEVER)


def zinit_park_mode(park=None) -> str:
    """Return the z_init placement: `resident`, `parked` or `recompute`."""
    if park is None:
        if os.environ.get(ENV_PARK_ZINIT, "").strip().lower() == ZINIT_RECOMPUTE:
            return ZINIT_RECOMPUTE
        return "parked" if _env_flag(ENV_PARK_ZINIT) else "resident"
    if isinstance(park, str):
        w = park.strip().lower()
        if w == ZINIT_RECOMPUTE:
            return ZINIT_RECOMPUTE
        if w in ("1", "true", "yes", "on", "parked"):
            return "parked"
        if w in ("", "0", "false", "no", "off", "resident"):
            return "resident"
        raise RowpairRefused(f"invalid z_init park value {park!r}, expected one of {ZINIT_PARK_MODES} (or 0/1)", LEVER)
    return "parked" if bool(park) else "resident"


# Helpers that compute global rows [g0, g1) of pair features.
def _check_rows(x, g0: int, g1: int, what: str, dim: int = -1) -> None:
    n = int(x.shape[dim])
    if not (0 <= int(g0) <= int(g1) <= n):
        raise RowpairRefused(f"{what}: rows [{g0}, {g1}) outside [0, {n}] of shape {tuple(x.shape)}", LEVER)


def same_rows(x, g0: int, g1: int):
    """Return pairwise equality of per-token ids x [*, N] for rows [g0, g1)."""
    _check_rows(x, g0, g1, "same_rows")
    return x[..., g0:g1, None] == x[..., None, :]


def reloffset_rows(pos, g0: int, g1: int, clip: int, condition=None):
    """Return relative-offset bins [*, rows, N] for rows [g0, g1).

    Bins are clamp(pos[i] - pos[j] + clip, 0, 2 * clip), or 2 * clip + 1 where `condition` is False.
    """
    _check_rows(pos, g0, g1, "reloffset_rows")
    clip = int(clip)
    offset = pos[..., g0:g1, None] - pos[..., None, :]
    d = torch.clamp(offset + clip, min=0, max=2 * clip)
    if condition is not None:
        d = torch.where(condition, d, (2 * clip + 1) * torch.ones_like(d))
    return d.to(torch.int64)


def relpos_onehot_rows(
    pos, g0: int, g1: int, clip: int, condition=None, dtype=None, one_hot: Optional[Callable] = None
):
    """Return one-hot relative-position features [*, rows, N, 2 * clip + 2]."""
    d = reloffset_rows(pos, g0, g1, clip, condition)
    n = 2 * int(clip) + 2
    oh = torch.nn.functional.one_hot(d, n) if one_hot is None else one_hot(d, n)
    return oh.to(dtype=dtype or torch.float32)


def outer_sum_rows(a, b, g0: int, g1: int):
    _check_rows(a, g0, g1, "outer_sum_rows", dim=-2)
    return a[..., g0:g1, :].unsqueeze(-2) + b.unsqueeze(-3)


def feature_rows(x, g0: int, g1: int, device=None, *, row_dim: int = -2, non_blocking: bool = False):
    """Return rows [g0, g1) of a replicated pair feature, moved to `device` if needed."""
    _check_rows(x, g0, g1, "feature_rows", dim=row_dim)
    slab = x.narrow(row_dim % x.dim(), int(g0), int(g1) - int(g0))
    if device is None or slab.device == torch.device(device):
        return slab
    return slab.to(device, non_blocking=non_blocking)


def pair_mask_rows(token_mask, g0: int, g1: int):
    _check_rows(token_mask, g0, g1, "pair_mask_rows")
    return token_mask[..., g0:g1, None] * token_mask[..., None, :]


def _rows_for(
    what: str, N: int, channels: int, elem_bytes: int, rows: Optional[int], rows_env: str, n_max: Optional[int] = None
) -> int:
    """Choose the number of rows per block and record the choice."""
    source_env = None
    if rows is None and env_int(rows_env, 0) > 0:
        rows, source_env = env_int(rows_env, 0), f"env:{rows_env}"
    n, source = choose_block_rows(int(N), int(channels), int(elem_bytes), rows=rows, n_max=n_max)
    if source_env is not None:
        source = source.replace("given", source_env, 1)
    record_schedule(**{what: n, what + "_source": source})
    return n


def init_pair_shard(
    layout: Layout,
    rows_fn: Callable[[int, int], object],
    like,
    rows: Optional[int] = None,
    *,
    channels: Optional[int] = None,
    out=None,
):
    """Build this rank's pair shard [*, R, N, C] block by block.

    `rows_fn(g0, g1)` returns global rows [g0, g1) as [*, g1 - g0, N, C].
    """
    require_sharded(layout, "init_pair_shard", LEVER)
    R, N = layout.R, layout.N
    if like.dim() < 2 or int(like.shape[-2]) != N:
        raise RowpairRefused(f"init_pair_shard: like {tuple(like.shape)} must be [*, {N}, C]", LEVER)
    C = int(like.shape[-1])
    shape = tuple(like.shape[:-2]) + (R, N, C)
    if out is None:
        z_loc = like.new_empty(shape)
    else:
        if tuple(out.shape) != shape or out.dtype != like.dtype:
            raise RowpairRefused(
                f"init_pair_shard: expected out with this rank's shard shape {shape} and dtype {like.dtype}, got "
                f"{tuple(out.shape)} {out.dtype}",
                LEVER,
            )
        z_loc = out
    rows = _rows_for(
        "trunk_init_rows",
        N,
        channels or INIT_TRANSIENT_CHANNELS * C,
        like.element_size(),
        rows,
        "ROWPAIR_INIT_ROWS",
        n_max=layout.Rmax,
    )
    return produce_rows_(z_loc, layout, rows_fn, op="set", block_rows=rows)


def init_grid(layout: Layout, like, rows: Optional[int] = None, *, channels: Optional[int] = None):
    """Return the shard shape and row blocks that init_pair_shard would use.

    Keep in sync with init_pair_shard so that recomputed z_init blocks have the same shapes.
    """
    from .dist import chunk_align

    require_sharded(layout, "init_grid", LEVER)
    R, N = layout.R, layout.N
    if like.dim() < 2 or int(like.shape[-2]) != N:
        raise RowpairRefused(f"init_grid: like {tuple(like.shape)} must be [*, {N}, C]", LEVER)
    C = int(like.shape[-1])
    shape = tuple(int(d) for d in like.shape[:-2]) + (R, N, C)
    rows = _rows_for(
        "trunk_init_rows",
        N,
        channels or INIT_TRANSIENT_CHANNELS * C,
        like.element_size(),
        rows,
        "ROWPAIR_INIT_ROWS",
        n_max=layout.Rmax,
    )
    lead = 1
    for d in shape[:-3]:
        lead *= int(d)
    u = int(layout.align or chunk_align())
    block_rows, source = choose_block_rows(
        elems_per_row=max(1, lead * N * C), elem_bytes=like.element_size(), rows=rows, align=u, n_max=layout.n_max
    )
    record_schedule(produce_block_rows=block_rows, produce_block_source=source)
    return shape, iter_row_blocks(layout, block_rows, u)


def recycle_shard_(z_loc, zinit, update_fn: Callable[[object], object], layout: Layout, rows: Optional[int] = None):
    """Compute z = z_init + update_fn(z_prev) in place on the shard, block by block.

    In-place writes assume row i of the update depends only on row i of z_prev, and are not
    autograd-safe. `z_loc=None` means z_prev is zero.
    """
    require_sharded(layout, "recycle_shard_", LEVER)
    park = zinit if isinstance(zinit, ShardPark) else ShardPark(zinit, park=False, name="z_init")
    shape = tuple(park.shape)
    R, N, C = shape[-3], shape[-2], shape[-1]
    if (R, N) != (layout.R, layout.N):
        raise RowpairRefused(
            f"recycle_shard_: z_init shard {shape} does not match layout R={layout.R} N={layout.N}", LEVER
        )
    first = z_loc is None
    if not first and tuple(z_loc.shape) != shape:
        raise RowpairRefused(
            f"recycle_shard_: z_loc shape {tuple(z_loc.shape)} does not match z_init shard {shape}", LEVER
        )
    rows = _rows_for(
        "trunk_recycle_rows",
        N,
        C,
        torch.empty((), dtype=park.dtype).element_size(),
        rows,
        "ROWPAIR_RECYCLE_ROWS",
        n_max=layout.Rmax,
    )
    if first:
        z_loc = torch.empty(shape, dtype=park.dtype, device=park.device)
        nz = max([b1 - b0 for b0, b1, _g0, _g1 in iter_row_blocks(layout, rows)] or [0])
        zeros_blk = torch.zeros(shape[:-3] + (nz, N, C), dtype=park.dtype, device=park.device)
    r0 = layout.r0

    def recycled_rows(g0: int, g1: int):  # Reads z_prev rows before they are overwritten in place.
        b0, b1 = g0 - r0, g1 - r0
        src = zeros_blk[..., : b1 - b0, :, :] if first else z_loc[..., b0:b1, :, :]
        upd = update_fn(src)
        return park.block(b0, b1) + upd

    produce_rows_(z_loc, layout, recycled_rows, op="set", block_rows=rows)
    if first:
        del zeros_blk
    return z_loc


def park_strict(strict: Optional[bool] = None) -> bool:
    """Return whether a failed page-lock raises instead of using pageable memory."""
    return _env_flag(ENV_PARK_STRICT) if strict is None else bool(strict)


def park_pool(*, pin: bool = True, strict: Optional[bool] = None, pin_max_bytes: Optional[int] = None):
    """Build a private host-memory pool for offloaded tensors."""
    from ..torch_hostpair import GiB, PinPool

    if pin_max_bytes is None:
        g = os.environ.get(ENV_PARK_PIN_MAX_GB, "").strip()
        pin_max_bytes = int(float(g) * GiB) if g else None
    return PinPool(pin_max_bytes, pin=bool(pin), pageable=not park_strict(strict), lever=LEVER)


def host_alloc(pool, t, what: str, say: Optional[Callable[[str], None]] = None, chunk: Optional[int] = None):
    """Allocate a chunked host buffer for `t` from `pool`.

    Returns:
        (host, where, fallback, pinned), with `host` not yet filled.
    """
    from ..torch_hostpair import HostChunks, PinRefused
    from .. import MemLeverRefused

    if isinstance(pool, HostSlabLease):
        host = pool.acquire_for(t, what, say=say, chunk=chunk)
        return host, host.where, host.fallback, bool(host.pinned)
    want_pin = bool(t.is_cuda)
    nbytes = int(t.numel() * t.element_size())
    try:
        host = HostChunks(nbytes, pool, pin=want_pin, chunk=chunk, tag=what, lever=LEVER)
    except PinRefused as r:
        raise RowpairRefused(
            f"{what}: failed to page-lock {nbytes / 2**30:.2f} GiB of host memory ({r.kind}: {r.detail}). "
            "ROWPAIR_PARK_STRICT=1 does not allow a pageable buffer.",
            LEVER,
        ) from None
    except MemLeverRefused as r:
        raise RowpairRefused(f"{what}: {r.reason}", LEVER) from None
    if host.fallback is not None and say is not None:
        say(
            f"[park] {what}: failed to page-lock {nbytes / 2**30:.2f} GiB ({host.fallback}), using a "
            "pageable host buffer instead"
        )
    return host, host.where, host.fallback, bool(host.pinned)


def park_host(t, *, strict: Optional[bool] = None, pin_max_bytes: Optional[int] = None):
    """Return the pool for offloading `t`: a new private pool or this rank's HostSlabLease."""
    mode = host_slab_mode()
    record_schedule(host_slab=mode)
    if mode == "lease":
        return host_slab_lease(t.device, pin=bool(t.is_cuda), strict=strict, pin_max_bytes=pin_max_bytes)
    return park_pool(pin=bool(t.is_cuda), strict=strict, pin_max_bytes=pin_max_bytes)


class LeasedHost(object):
    """One holder's handle on the leased host slab, with the HostChunks copy API.

    Copies are rejected after release().
    """

    __slots__ = ("lease", "holder", "nbytes", "slab", "device", "_live", "leased")

    def __init__(self, lease: "HostSlabLease", holder: str, nbytes: int, slab, device):
        self.lease, self.holder, self.nbytes, self.slab, self.device, self._live, self.leased = (
            lease,
            str(holder),
            int(nbytes),
            slab,
            device,
            True,
            True,
        )

    @property
    def where(self) -> str:
        return self.slab.where

    @property
    def fallback(self):
        return self.slab.fallback

    @property
    def pinned(self) -> bool:
        return bool(self.slab.pinned)

    @property
    def n_chunks(self) -> int:
        return int(self.slab.n_chunks) if self._live else 0

    @property
    def pinned_bytes(self) -> int:
        return int(self.slab.pinned_bytes) if self._live else 0

    @property
    def alloc_bytes(self) -> int:
        return int(self.slab.alloc_bytes) if self._live else 0

    @property
    def sizes(self):
        return list(self.slab.sizes)

    @property
    def released(self) -> bool:
        return not self._live

    def _check(self, what: str, offset: int, n: int) -> None:
        if not self._live:
            raise RowpairRefused(f"host slab lease: {self.holder} called {what} after releasing the slab", LEVER)
        if int(offset) < 0 or int(n) < 0 or int(offset) + int(n) > self.nbytes:
            raise RowpairRefused(
                f"host slab lease: {self.holder} {what} byte range [{offset}, {int(offset) + int(n)}) outside its "
                f"lease [0, {self.nbytes})",
                LEVER,
            )

    def store_range(self, src, offset: int = 0, non_blocking: bool = True) -> None:
        self._check("store_range", offset, int(src.numel()) * int(src.element_size()))
        self.slab.store_range(src, offset, non_blocking)

    def load_range(self, dst, offset: int = 0, non_blocking: bool = True):
        self._check("load_range", offset, int(dst.numel()) * int(dst.element_size()))
        return self.slab.load_range(dst, offset, non_blocking)

    def store(self, t, non_blocking: bool = True) -> None:
        n = int(t.numel()) * int(t.element_size())
        if n != self.nbytes:
            raise RowpairRefused(
                f"host slab lease: size mismatch, {self.holder} cannot store {n} bytes in a "
                f"lease of {self.nbytes} bytes",
                LEVER,
            )
        self.store_range(t, 0, non_blocking)

    def load(self, t, non_blocking: bool = True):
        n = int(t.numel()) * int(t.element_size())
        if n != self.nbytes:
            raise RowpairRefused(
                f"host slab lease: size mismatch, {self.holder} cannot load a lease of {self.nbytes} bytes "
                f"into a tensor of {n} bytes",
                LEVER,
            )
        return self.load_range(t, 0, non_blocking)

    def release(self) -> None:
        """Release the slab for the next holder (idempotent)."""
        if self._live:
            self._live = False
            self.lease._release(self)


def _cuda_event_factory(device):
    """Return a function that records an event on the current CUDA stream, or None without CUDA."""
    if device is None or torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return None

    class _Ev(object):
        __slots__ = ("ev", "dev")

        def __init__(self, dev):
            self.dev = torch.device(dev)
            self.ev = torch.cuda.Event()
            self.ev.record(torch.cuda.current_stream(self.dev))

        def wait(self):
            self.ev.synchronize()

    return lambda: _Ev(device)


class HostSlabLease(object):
    """Host slab leased to one holder at a time.

    A request while the slab is held gets a private buffer, or an error under
    ROWPAIR_HOST_SLAB_STRICT=1. A new lease first waits for the previous holder's pending copies.
    """

    def __init__(
        self,
        *,
        pin: bool = True,
        pool=None,
        strict: Optional[bool] = None,
        pin_max_bytes: Optional[int] = None,
        strict_second: Optional[bool] = None,
        event_factory=None,
        device=None,
        name: str = "host_slab",
    ):
        self.name, self.pin, self.device = str(name), bool(pin), device
        self._pool, self._pool_args = pool, dict(strict=strict, pin_max_bytes=pin_max_bytes)
        self._private_pool = None
        self.strict_second = _env_flag(ENV_HOST_SLAB_STRICT) if strict_second is None else bool(strict_second)
        self._event_factory = event_factory if event_factory is not None else _cuda_event_factory(device)
        self._pending = None  # Event for the last holder's pending copies.
        self.slab, self.holder, self.handle = None, None, None
        self.n_leases, self.n_second, self.n_grow, self.n_waits = 0, 0, 0, 0
        self._said_second = set()
        self.second_peak_bytes, self.slab_peak_bytes = 0, 0
        self.events: list = []
        self._lock = threading.Lock()

    @property
    def nbytes(self) -> int:
        return int(self.slab.nbytes) if self.slab is not None else 0

    @property
    def pinned_bytes(self) -> int:
        if self.slab is None:
            return 0
        return int(self.slab.pinned_bytes if self.slab.pinned else self.slab.alloc_bytes)

    @property
    def free(self) -> bool:
        return self.holder is None

    def record(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "slab_gib": round(self.nbytes / 2**30, 4),
            "pinned_gib": round(self.pinned_bytes / 2**30, 4),
            "holder": self.holder,
            "leases": self.n_leases,
            "seconds": self.n_second,
            "grows": self.n_grow,
            "waits": self.n_waits,
            "second_peak_gib": round(self.second_peak_bytes / 2**30, 4),
            "where": (self.slab.where if self.slab is not None else None),
        }

    def _pool_for_slab(self):
        if self._pool is None:
            self._pool = park_pool(pin=self.pin, **self._pool_args)
        return self._pool

    def acquire_for(self, t, holder: str, *, say: Optional[Callable[[str], None]] = None, chunk: Optional[int] = None):
        """Lease the slab to `holder`, or return a private buffer if it is held."""
        from ..torch_hostpair import HostChunks, PinRefused
        from .. import MemLeverRefused

        nbytes = int(t.numel()) * int(t.element_size())
        holder = str(holder)
        with self._lock:
            if self.holder is not None:
                if self.strict_second:
                    raise RowpairRefused(
                        f"host_slab_second: {holder} requested the host slab ({nbytes / 2**30:.2f} GiB) while "
                        f"{self.holder} is using it. A second pinned buffer is not allowed with "
                        f"{ENV_HOST_SLAB_STRICT}=1. Unset this variable to allow one.",
                        LEVER,
                    )
                if self._private_pool is None:
                    self._private_pool = park_pool(pin=bool(t.is_cuda), **self._pool_args)
                try:
                    host = HostChunks(
                        nbytes, self._private_pool, pin=bool(t.is_cuda), chunk=chunk, tag=holder, lever=LEVER
                    )
                except PinRefused as r:
                    raise RowpairRefused(
                        f"{holder}: failed to page-lock {nbytes / 2**30:.2f} GiB of host memory ({r.kind}: "
                        f"{r.detail}). ROWPAIR_PARK_STRICT=1 does not allow a pageable buffer.",
                        LEVER,
                    ) from None
                except MemLeverRefused as r:
                    raise RowpairRefused(f"{holder}: {r.reason}", LEVER) from None
                self.n_second += 1
                self.second_peak_bytes = max(self.second_peak_bytes, nbytes)
                self.events.append(("second", f"{self.holder}+{holder}", nbytes))
                record_schedule(
                    host_slab_second=f"{census_token(self.holder)}+{census_token(holder)}",
                    host_slab_second_gib=round(nbytes / 2**30, 3),
                    host_slab_seconds=self.n_second,
                )
                pair = (str(self.holder), holder)
                first_pair = pair not in self._said_second
                self._said_second.add(pair)
                if say is not None and first_pair:
                    say(
                        f"[park] host slab: {holder} needs {nbytes / 2**30:.2f} GiB while {self.holder} is using the "
                        f"slab, allocating a separate {host.where} buffer ({host.n_chunks} chunks) "
                        f"(host_slab_second={self.holder}+{holder}, count {self.n_second})"
                    )
                if host.fallback is not None and say is not None:
                    say(
                        f"[park] {holder}: failed to page-lock {nbytes / 2**30:.2f} GiB ({host.fallback}), using a "
                        "pageable host buffer instead"
                    )
                return host
            if self._pending is not None:  # Wait for the previous holder's copies to finish before reusing the slab.
                pending, self._pending = self._pending, None
                self.n_waits += 1
                self.events.append(("wait", holder, 0))
                pending.wait()
            if self.slab is None or self.slab.nbytes < nbytes or self.slab.released:
                old = self.slab
                if old is not None and not old.released:
                    old.release()  # Release the old slab before allocating the larger one.
                    self.n_grow += 1
                    self.events.append(("grow", holder, nbytes))
                try:
                    self.slab = HostChunks(
                        nbytes,
                        self._pool_for_slab(),
                        pin=self.pin and bool(t.is_cuda),
                        chunk=chunk,
                        tag=self.name,
                        lever=LEVER,
                    )
                except PinRefused as r:
                    self.slab = None
                    raise RowpairRefused(
                        f"{holder}: failed to page-lock {nbytes / 2**30:.2f} GiB for the host slab ({r.kind}: "
                        f"{r.detail}). ROWPAIR_PARK_STRICT=1 does not allow a pageable buffer.",
                        LEVER,
                    ) from None
                except MemLeverRefused as r:
                    self.slab = None
                    raise RowpairRefused(f"{holder}: {r.reason}", LEVER) from None
                self.slab_peak_bytes = max(self.slab_peak_bytes, int(self.slab.nbytes))
                if self.slab.fallback is not None and say is not None:
                    say(
                        f"[park] {self.name}: failed to page-lock {nbytes / 2**30:.2f} GiB ({self.slab.fallback}), "
                        "using a pageable host slab instead"
                    )
                if say is not None:
                    say(
                        f"[park] host slab: allocated {nbytes / 2**30:.2f} GiB ({self.slab.where}) in "
                        f"{self.slab.n_chunks} chunks "
                        f"(pinned_gib={self.slab.pinned_bytes / 2**30:.2f}), first used by {holder}"
                    )
            self.holder = holder
            self.handle = LeasedHost(self, holder, nbytes, self.slab, t.device)
            self.n_leases += 1
            self.events.append(("lease", holder, nbytes))
            record_schedule(
                host_slab="lease",
                host_slab_gib=round(self.slab.nbytes / 2**30, 3),
                host_slab_pinned_gib=round(self.pinned_bytes / 2**30, 3),
                host_slab_holder=census_token(holder),
                host_slab_leases=self.n_leases,
            )
            return self.handle

    def _release(self, handle: LeasedHost) -> None:
        with self._lock:
            if self.handle is not handle:
                return
            self.events.append(("release", handle.holder, handle.nbytes))
            self.holder, self.handle = None, None
            if self._event_factory is not None:
                self._pending = self._event_factory()

    def drop(self) -> int:
        """Free a slab that has no holder and return the bytes dropped."""
        with self._lock:
            if self.holder is not None or self.slab is None or self.slab.released:
                return 0
            if self._pending is not None:
                pending, self._pending = self._pending, None
                pending.wait()
            n = self.pinned_bytes
            self.slab.release()
            self.slab = None
            self.events.append(("drop", "-", n))
            return int(n)


_LEASES: Dict[Tuple[str, int], HostSlabLease] = {}
_LEASE_LOCK = threading.Lock()


def host_slab_lease(
    device=None, *, pin: bool = True, strict: Optional[bool] = None, pin_max_bytes: Optional[int] = None
) -> HostSlabLease:
    key = (str(device), int(comm().rank))
    with _LEASE_LOCK:
        lease = _LEASES.get(key)
        if lease is None:
            lease = _LEASES[key] = HostSlabLease(
                pin=pin, strict=strict, pin_max_bytes=pin_max_bytes, device=device, name="host_slab"
            )
        return lease


def host_slab_leases() -> Dict[Tuple[str, int], HostSlabLease]:
    with _LEASE_LOCK:
        return dict(_LEASES)


def host_slab_bytes() -> Tuple[int, int, int]:
    """Return (n_leases_with_slab, n_held, pinned_bytes) over all leases."""
    with _LEASE_LOCK:
        live = [l for l in _LEASES.values() if l.slab is not None]
        return len(live), sum(1 for l in live if not l.free), sum(int(l.pinned_bytes) for l in live)


def release_free_host_slabs() -> int:
    """Free all idle slabs and return the number of bytes released."""
    with _LEASE_LOCK:
        leases = list(_LEASES.values())
    return sum(l.drop() for l in leases)


def release_host_slabs() -> int:
    """Clear the lease registry, drop free slabs, and return the lease count."""
    with _LEASE_LOCK:
        leases = list(_LEASES.values())
        _LEASES.clear()
    for l in leases:
        l.drop()
    return len(leases)


HOST_TRIM_STATS = {"calls": 0, "returned_bytes": 0, "seconds": 0.0, "skipped": 0}


def host_trim_mode() -> str:
    """Return the host trim mode from ROWPAIR_HOST_TRIM: `auto`, `0` or `1`."""
    v = os.environ.get(ENV_HOST_TRIM, "").strip().lower()
    if v in ("", "auto"):
        return "auto"
    if v in ("0", "off", "no", "false"):
        return "0"
    if v in ("1", "on", "yes", "true"):
        return "1"
    raise RowpairRefused(f"invalid {ENV_HOST_TRIM} value {v!r}, expected one of {HOST_TRIM_MODES}", LEVER)


def host_trim(
    where: str, log: Optional[Callable[[str], None]] = None, *, force: Optional[bool] = None
) -> Optional[Dict[str, object]]:
    """Release torch's cached free pinned host blocks to the OS.

    Live pinned tensors are untouched. Returns the trim record, or None if trimming is off.
    """
    if force is None:
        mode = host_trim_mode()
        run = (mode == "1") or (mode == "auto" and host_slab_mode() == "lease")
    else:
        run = bool(force)
    if not run:
        HOST_TRIM_STATS["skipped"] += 1
        return None
    from ..torch_hostpair import GiB, host_cache_trim

    t0 = time.time()
    rec = dict(host_cache_trim())
    dt = time.time() - t0
    rb, ra = rec.get("reserved_before"), rec.get("reserved_after")
    returned = (int(rb) - int(ra)) if isinstance(rb, int) and isinstance(ra, int) and rb >= 0 and ra >= 0 else None
    HOST_TRIM_STATS["calls"] += 1
    HOST_TRIM_STATS["seconds"] += dt
    if returned is not None:
        HOST_TRIM_STATS["returned_bytes"] += max(0, returned)
    if not rec.get("available", False):
        word = f"{where}:unavailable"
    elif returned is None:
        # No allocator statistics, so report the VmRSS drop, which includes pinned pages.
        rss_b, rss_a = rec.get("rss_before"), rec.get("rss_after")
        drop = (
            (float(rss_b) - float(rss_a))
            if isinstance(rss_b, (int, float)) and isinstance(rss_a, (int, float))
            else None
        )
        word = f"{where}:rss-{drop:.3f}" if drop is not None else f"{where}:done"
    else:
        word = f"{where}:{returned / GiB:.3f}"
    rec.update({"where": str(where), "word": word, "seconds": round(dt, 3), "returned_bytes": returned})
    record_schedule(
        host_trim=word, host_trim_s=round(HOST_TRIM_STATS["seconds"], 3), host_trim_calls=HOST_TRIM_STATS["calls"]
    )
    if log is not None:
        rss_b, rss_a = rec.get("rss_before"), rec.get("rss_after")
        log(
            f"[park] host trim at {where}: cached pinned host memory released: "
            f"{('%.2f GiB' % (returned / GiB)) if returned is not None else 'n/a'} (reserved went from "
            f"{('%.2f' % (rb / GiB)) if isinstance(rb, int) and rb >= 0 else 'n/a'} to "
            f"{('%.2f' % (ra / GiB)) if isinstance(ra, int) and ra >= 0 else 'n/a'} GiB, VmRSS from {rss_b} to "
            f"{rss_a} GiB) in {dt:.2f}s call={rec.get('call')} ok={rec.get('ok')}"
            + (f" error={rec.get('error')}" if rec.get("error") else "")
        )
    return rec


class DevicePeak(object):
    """Track one stage's peak device memory without resetting torch's peak counters."""

    __slots__ = (
        "device", "cuda", "entry", "hw0", "best", "at", "marks", "samples", "_stop", "_thread",
        "_lock", "cur", "phases",
    )

    def __init__(self, device, sample_hz: float = 20.0):
        import threading

        self.device = device
        self.cuda = bool(getattr(device, "type", None) == "cuda" and torch.cuda.is_available())
        self.entry = self._alloc()
        self.hw0 = int(torch.cuda.max_memory_allocated(self.device)) if self.cuda else 0
        self.best, self.at, self.marks, self.samples = self.entry, "entry", 0, 0
        self.cur, self.phases = "entry", {}
        self._lock = threading.Lock()
        self._stop, self._thread = None, None
        if self.cuda and sample_hz and float(sample_hz) > 0:
            self._stop = threading.Event()
            period = 1.0 / float(sample_hz)

            def run():
                while not self._stop.wait(period):
                    v = self._alloc()
                    with self._lock:
                        self.samples += 1
                        if v > self.best:
                            self.best, self.at = v, f"sampler@{self.cur}"
                        if v > self.phases.get(self.cur, -1):
                            self.phases[self.cur] = v

            self._thread = threading.Thread(target=run, name="rowpair-devicepeak", daemon=True)
            self._thread.start()

    def _alloc(self) -> int:
        return int(torch.cuda.memory_allocated(self.device)) if self.cuda else 0

    def mark(self, name: str, extra_bytes: int = 0) -> int:
        v = self._alloc() + int(extra_bytes)
        with self._lock:
            self.marks += 1
            if v > self.best:
                self.best, self.at = v, str(name)
            if v > self.phases.get(self.cur, -1):
                self.phases[self.cur] = v
        return v

    def phase(self, name: str) -> None:
        v = self._alloc()
        with self._lock:
            self.cur = str(name)
            if v > self.phases.get(self.cur, -1):
                self.phases[self.cur] = v

    def close(self, name: str = "exit") -> Dict[str, object]:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
        now = self.mark(name)
        hw1 = int(torch.cuda.max_memory_allocated(self.device)) if self.cuda else 0
        g = float(2**30)
        if not self.cuda:
            return {
                "peak_gib": 0.0,
                "kind": "cpu",
                "at": self.at,
                "entry_gib": 0.0,
                "exit_gib": 0.0,
                "marks": self.marks,
                "samples": 0,
            }
        base = {
            "entry_gib": round(self.entry / g, 3),
            "exit_gib": round(now / g, 3),
            "marks": self.marks,
            "samples": self.samples,
            "process_high_water_gib": round(hw1 / g, 3),
            "sampled_peak_gib": round(self.best / g, 3),
            "sampled_at": self.at,
            "phases": {k: round(v / g, 3) for k, v in self.phases.items()},
        }
        if hw1 > self.hw0:
            return dict(base, peak_gib=round(hw1 / g, 3), kind="exact", at="allocator_high_water")
        return dict(base, peak_gib=round(self.best / g, 3), kind="sampled", at=self.at)


def park_rows_offset(shape: Sequence[int], lead_index: int, i0: int) -> int:
    """Return the element offset of row `i0` at leading index `lead_index` in `[*, R, N, C]`."""
    R, N, C = int(shape[-3]), int(shape[-2]), int(shape[-1])
    return (int(lead_index) * R + int(i0)) * N * C


def load_rows(host, shape: Sequence[int], elem_size: int, i0: int, i1: int, stage, non_blocking: bool = False):
    """Copy rows `i0:i1` of a host-held `[*, R, N, C]` tensor into `stage`."""
    lead = 1
    for d in tuple(shape)[:-3]:
        lead *= int(d)
    rows = int(i1) - int(i0)
    flat = stage.reshape((lead, rows) + tuple(int(d) for d in tuple(shape)[-2:])) if lead != 1 else None
    for li in range(lead):
        dst = stage if lead == 1 else flat[li]
        host.load_range(dst, park_rows_offset(shape, li, i0) * int(elem_size), non_blocking=non_blocking)
    return stage


def store_rows(host, shape: Sequence[int], elem_size: int, i0: int, i1: int, src, non_blocking: bool = False):
    """Write `src` into rows `i0:i1` of a host-held `[*, R, N, C]` tensor.

    Unless `non_blocking` is set, this waits for the copy, so the caller may free `src` immediately.
    """
    lead = 1
    for d in tuple(shape)[:-3]:
        lead *= int(d)
    rows = int(i1) - int(i0)
    if int(src.shape[-3]) != rows or tuple(int(d) for d in tuple(src.shape)[-2:]) != tuple(
        int(d) for d in tuple(shape)[-2:]
    ):
        raise RowpairRefused(
            f"store_rows: src {tuple(src.shape)} is not rows {i0}:{i1} of a {tuple(shape)} tensor", LEVER
        )
    flat = src.reshape((lead, rows) + tuple(int(d) for d in tuple(shape)[-2:])) if lead != 1 else None
    for li in range(lead):
        blk = src if lead == 1 else flat[li]
        host.store_range(blk, park_rows_offset(shape, li, i0) * int(elem_size), non_blocking=bool(non_blocking))
    if not non_blocking and getattr(src, "is_cuda", False):
        torch.cuda.synchronize()
    return src


class ShardPark(object):
    """Hold a row shard on its device or in host memory, and return row blocks.

    Offloading a CUDA tensor may free its device storage, which empties any views the caller still holds.
    """

    __slots__ = (
        "name", "park", "shape", "dtype", "device", "host", "dev", "where", "fallback", "device_release", "pinned",
        "nbytes", "park_s", "_pool", "_own_pool", "_log", "mode", "_rows_fn", "_grid", "recompute_s", "n_recompute",
    )

    def __init__(
        self,
        t,
        park: Optional[bool] = None,
        *,
        name: str = "z_init",
        pool=None,
        force_host: bool = False,
        release_device: bool = True,
        strict: Optional[bool] = None,
        pin_max_bytes: Optional[int] = None,
        log: Optional[Callable[[str], None]] = None,
    ):
        self.name = str(name)
        self.park = _env_flag(ENV_PARK_ZINIT) if park is None else bool(park)
        self.shape, self.dtype, self.device = tuple(t.shape), t.dtype, t.device
        self.nbytes = int(t.numel()) * int(t.element_size())
        self.host, self.dev = None, None
        self.where, self.fallback, self.device_release, self.pinned, self.park_s = "device", None, None, False, 0.0
        self._pool, self._own_pool, self._log = None, False, log
        self.mode, self._rows_fn, self._grid, self.recompute_s, self.n_recompute = "resident", None, None, 0.0, 0
        if t.dim() < 3:
            raise RowpairRefused(
                f"ShardPark({self.name}): a shard [*, R, N, C] is required, got shape {self.shape}", LEVER
            )
        if not (self.park and (t.is_cuda or force_host)):
            self.park = False
            self.dev = t
            return
        self.mode = "parked"
        if not t.is_contiguous():
            raise RowpairRefused(
                f"ShardPark({self.name}): the shard must be contiguous to be parked, got strides {tuple(t.stride())}",
                LEVER,
            )
        strict = park_strict(strict)
        t0 = time.time()
        self.host = self._host_buffer(t, pool, strict, pin_max_bytes)
        self.host.store(t)
        if t.is_cuda:
            torch.cuda.synchronize(t.device)
        self.park_s = round(time.time() - t0, 3)
        self._say(
            f"[park] {self.name} {self.shape} {self.nbytes / 2**30:.2f} GiB copied to host memory ({self.where}) in "
            f"{self.park_s:.1f}s chunks={self.host.n_chunks} pinned_gib={self.host.pinned_bytes / 2**30:.2f}"
        )
        if t.is_cuda and release_device:
            self._release_device(t)
        elif t.is_cuda:
            self.device_release = "kept"

    @classmethod
    def recompute(
        cls,
        layout: Layout,
        rows_fn: Callable[[int, int], object],
        like,
        *,
        rows: Optional[int] = None,
        channels: Optional[int] = None,
        name: str = "z_init",
        log: Optional[Callable[[str], None]] = None,
    ) -> "ShardPark":
        """Build an instance that keeps no copy of z_init and recomputes row blocks on demand.

        Recomputed rows match a stored z_init bitwise if `rows_fn` is deterministic.
        """
        self = cls.__new__(cls)
        self.name = str(name)
        shape, grid = init_grid(layout, like, rows, channels=channels)
        self.park, self.mode = False, ZINIT_RECOMPUTE
        self.shape, self.dtype, self.device = tuple(shape), like.dtype, like.device
        self.nbytes = 1
        for d in self.shape:
            self.nbytes *= int(d)
        self.nbytes *= int(like.element_size())
        self.host, self.dev = None, None
        self.where, self.fallback, self.device_release, self.pinned, self.park_s = (
            ZINIT_RECOMPUTE,
            None,
            "not_materialized",
            False,
            0.0,
        )
        self._pool, self._own_pool, self._log = None, False, log
        self._rows_fn, self._grid, self.recompute_s, self.n_recompute = rows_fn, list(grid), 0.0, 0
        self._say(
            f"[park] {self.name} {self.shape} {self.nbytes / 2**30:.2f} GiB not stored, recomputing it in "
            f"{len(self._grid)} blocks of {self._grid[0][1] - self._grid[0][0] if self._grid else 0} rows when needed"
        )
        return self

    def _say(self, msg: str) -> None:
        if self._log is not None:
            self._log(msg)

    def _host_buffer(self, t, pool, strict: bool, pin_max_bytes: Optional[int]):
        if pool is None:
            pool = park_host(t, strict=strict, pin_max_bytes=pin_max_bytes)
            self._own_pool = True
        self._pool = pool
        host, self.where, self.fallback, self.pinned = host_alloc(pool, t, f"ShardPark({self.name})", self._say)
        return host

    def _recomputed(self, i0: int, i1: int):
        if self._rows_fn is None:
            raise RowpairRefused(f"ShardPark({self.name}).block: called after release", LEVER)
        t0 = time.time()
        R, N, C = int(self.shape[-3]), int(self.shape[-2]), int(self.shape[-1])
        lead = tuple(self.shape[:-3])
        pieces = []
        for b0, b1, g0, g1 in self._grid:
            if b1 <= i0 or b0 >= i1:
                continue
            y = self._rows_fn(g0, g1)
            if tuple(int(d) for d in y.shape[-3:]) != (b1 - b0, N, C) or int(y.numel()) != (b1 - b0) * N * C * max(
                1, _numel(lead)
            ):
                raise RowpairRefused(
                    f"ShardPark({self.name}).block: rows_fn({g0}, {g1}) returned {tuple(y.shape)}, expected "
                    f"[*{lead}, {b1 - b0}, {N}, {C}]",
                    LEVER,
                )
            y = y.reshape(lead + (b1 - b0, N, C))
            if y.dtype != self.dtype:
                y = y.to(self.dtype)
            lo, hi = max(int(i0), b0) - b0, min(int(i1), b1) - b0
            pieces.append(y if (lo, hi) == (0, b1 - b0) else y[..., lo:hi, :, :])
            del y
        if not pieces:
            raise RowpairRefused(
                f"ShardPark({self.name}).block({i0}, {i1}): no init-grid block covers it (grid of "
                f"{len(self._grid)} blocks over {R} rows)",
                LEVER,
            )
        out = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=-3)
        self.n_recompute += 1
        self.recompute_s += time.time() - t0
        return out

    def _release_device(self, t) -> None:
        before = int(torch.cuda.memory_allocated(t.device))
        if not owns_whole_storage(t):
            self.device_release = "not_released:shared_storage"
        elif not storage_resizable(t):
            self.device_release = "not_released:storage_not_resizable"
        else:
            release_storage_(t)
            self.device_release = "storage_resized_to_0"
        torch.cuda.empty_cache()
        after = int(torch.cuda.memory_allocated(t.device))
        self._say(
            f"[park] {self.name} device copy {self.device_release}: memory_allocated {before / 2**30:.2f} to "
            f"{after / 2**30:.2f} GiB (change {(after - before) / 2**30:+.2f} GiB), reserved "
            f"{torch.cuda.memory_reserved(t.device) / 2**30:.2f} GiB"
        )

    def block(self, i0: int, i1: int):
        """Return local rows `[i0, i1)` on the compute device."""
        if not (0 <= int(i0) <= int(i1) <= int(self.shape[-3])):
            raise RowpairRefused(f"ShardPark({self.name}).block({i0}, {i1}): outside [0, {self.shape[-3]}]", LEVER)
        if self.mode == ZINIT_RECOMPUTE:
            return self._recomputed(int(i0), int(i1))
        if not self.park:
            if self.dev is None:
                raise RowpairRefused(f"ShardPark({self.name}).block: called after release", LEVER)
            return self.dev[..., i0:i1, :, :]
        if self.host is None:
            raise RowpairRefused(f"ShardPark({self.name}).block: called after release", LEVER)
        stage = torch.empty(
            self.shape[:-3] + (int(i1) - int(i0),) + self.shape[-2:], dtype=self.dtype, device=self.device
        )
        return load_rows(self.host, self.shape, stage.element_size(), int(i0), int(i1), stage, non_blocking=False)

    def full(self):
        if self.mode == ZINIT_RECOMPUTE:
            return self._recomputed(0, int(self.shape[-3]))
        if not self.park:
            if self.dev is None:
                raise RowpairRefused(f"ShardPark({self.name}).full: called after release", LEVER)
            return self.dev
        if self.host is None:
            raise RowpairRefused(f"ShardPark({self.name}).full: called after release", LEVER)
        out = torch.empty(self.shape, dtype=self.dtype, device=self.device)
        return self.host.load(out, non_blocking=False)

    def release(self) -> None:
        if self.host is not None:
            self.host.release()
        self.host, self.dev = None, None
        if self.mode == ZINIT_RECOMPUTE and self._rows_fn is not None:
            self._say(
                f"[park] {self.name} released: recomputed {self.n_recompute} row blocks of the pair init "
                f"in {self.recompute_s:.2f}s"
            )
            record_schedule(zinit_recompute_calls=self.n_recompute, zinit_recompute_s=round(self.recompute_s, 3))
        self._rows_fn = None

    def record(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "parked": bool(self.park),
            "where": self.where,
            "fallback": self.fallback,
            "pinned": bool(self.pinned),
            "gib": round(self.nbytes / 2**30, 4),
            "park_s": self.park_s,
            "device_release": self.device_release,
            "chunks": self.chunks,
            "pinned_gib": self.pinned_gib,
        }

    @property
    def chunks(self) -> int:
        return int(self.host.n_chunks) if self.host is not None else 0

    @property
    def pinned_gib(self) -> float:
        return round(self.host.pinned_bytes / 2**30, 3) if self.host is not None else 0.0

    def census_words(self, key: str) -> Dict[str, object]:
        release = self.device_release if self.device_release is not None else ("kept" if self.park else "resident")
        words = {key: self.where, key + "_gib": round(self.nbytes / 2**30, 3), key + "_release": release}
        if self.park:
            words.update({key + "_chunks": self.chunks, key + "_pinned_gib": self.pinned_gib})
        return words


def guard_replicated(t, name: str):
    """Check that a replicated tensor is bit-identical on every rank."""
    return allreduce_checksum(t, name=name, raise_on_mismatch=True)


def guard_replicated_params(named_tensors, name: str) -> int:
    """Check that the given tensors are bit-identical on every rank and return their count.

    Ranks with different weights would mix rows from different models.
    """
    items = list(named_tensors.items()) if hasattr(named_tensors, "items") else [(str(k), v) for k, v in named_tensors]
    local = [(k, checksum(v.detach())) for k, v in items]
    if not is_dist():
        return len(local)
    allv = comm().allgather_obj(local)
    names0 = [k for k, _ in allv[0]]
    for q, lst in enumerate(allv):
        if [k for k, _ in lst] != names0:
            raise RowpairRefused(
                f"replicated parameters {name!r}: rank {q} lists different tensor names ({len(lst)} vs {len(names0)})"
            )
    bad = [names0[i] for i in range(len(names0)) if any(lst[i][1] != allv[0][i][1] for lst in allv)]
    if bad:
        raise RowpairRefused(
            f"replicated parameters {name!r} differ across ranks: {bad[:12]}{' …' if len(bad) > 12 else ''} "
            f"({len(bad)} of {len(names0)} tensors)"
        )
    return len(names0)


def guard_rng_replicated(name: str = "trunk.rng", device=None) -> Dict[str, object]:
    """Check that torch's RNG state matches on every rank."""
    out: Dict[str, object] = {"cpu": guard_replicated(torch.get_rng_state(), f"{name}.cpu"), "cuda": None}
    dev = None
    if device is not None and torch.device(device).type == "cuda":
        dev = torch.device(device)
    elif device is None and torch.cuda.is_available() and torch.cuda.is_initialized():
        dev = torch.device("cuda", torch.cuda.current_device())
    if dev is not None:
        out["cuda"] = guard_replicated(torch.cuda.get_rng_state(dev), f"{name}.cuda")
    return out


class TrunkOut(object):
    """Result of `run_trunk_sharded`, where `z` is this rank's shard unless it was gathered."""

    __slots__ = ("s", "z", "layout", "sharded", "start_cycle", "resumed", "record")

    def __init__(self, s, z, layout, sharded, start_cycle, resumed, record):
        self.s, self.z, self.layout, self.sharded, self.start_cycle, self.resumed, self.record = (
            s,
            z,
            layout,
            sharded,
            start_cycle,
            resumed,
            record,
        )

    def __iter__(self):
        return iter((self.s, self.z, self))


def run_trunk_sharded(
    layout: Layout,
    *,
    n_cycles: int,
    init_rows_fn: Callable[[int, int], object],
    init_like,
    recycle_update_fn: Callable[[object], object],
    s_init=None,
    single_recycle_fn: Optional[Callable[[object, int], object]] = None,
    template_fn: Optional[Callable[[object, int], object]] = None,
    msa_fn: Optional[Callable[[object, int], object]] = None,
    pairstack_fn: Optional[Callable[[object, object, int], Tuple[object, object]]] = None,
    s_input=None,
    init_rows: Optional[int] = None,
    init_channels: Optional[int] = None,
    recycle_rows: Optional[int] = None,
    park_zinit: Optional[bool] = None,
    pool=None,
    guard: Optional[str] = None,
    gather: str = "none",
    ckpt=None,
    on_cycle_start: Optional[Callable[[int, bool], None]] = None,
    census_fn: Optional[Callable[[str], None]] = None,
    log: Optional[Callable[[str], None]] = None,
) -> TrunkOut:
    """Run the recycling trunk with the pair representation row-sharded throughout.

    On resume, `ckpt` must restore the RNG state, because this function does not.
    """
    require_sharded(layout, "run_trunk_sharded", LEVER)
    if gather not in GATHERS:
        raise RowpairRefused(f"run_trunk_sharded: invalid gather {gather!r}, expected one of {GATHERS}", LEVER)
    guard = (os.environ.get("ROWPAIR_TRUNK_GUARD", "rng").strip().lower() or "rng") if guard is None else str(guard)
    if guard not in GUARDS:
        raise RowpairRefused(
            f"run_trunk_sharded: invalid guard {guard!r} (ROWPAIR_TRUNK_GUARD), expected one of {GUARDS}", LEVER
        )
    n_cycles = int(n_cycles)
    if n_cycles < 1:
        raise RowpairRefused(f"run_trunk_sharded: n_cycles={n_cycles} < 1", LEVER)
    say = log if log is not None else (lambda _m: None)
    census = census_fn if census_fn is not None else (lambda _t: None)
    rec: Dict[str, object] = {
        "P": layout.P,
        "rank": layout.rank,
        "rows": f"{layout.r0}:{layout.r1}",
        "n_cycles": n_cycles,
        "guard": guard,
        "gather": gather,
        "replicated": REPLICATED,
        "timings_s": {},
    }
    record_schedule(trunk_guard=guard, trunk_gather=gather, trunk_replicated=REPLICATED)

    # A `trunk_final` checkpoint skips the trunk. A checkpoint from cycle k resumes at k + 1.
    res = None
    if ckpt is not None:
        res = ckpt.try_resume(layout=layout, num_cycles=n_cycles, device=None if s_init is None else s_init.device)
        if res is not None and res.get("tag") == "trunk_final":
            say("trunk skipped: resumed from trunk_final")
            rec["resumed"] = "trunk_final"
            return _finish(res.get("s"), res.get("z_loc"), layout, gather, n_cycles, True, rec)

    t0 = time.time()
    if zinit_park_mode(park_zinit) == ZINIT_RECOMPUTE:
        zinit = ShardPark.recompute(
            layout, init_rows_fn, init_like, rows=init_rows, channels=init_channels, name="z_init", log=say
        )
        rec["timings_s"]["init"] = round(time.time() - t0, 3)
        census("trunk.after_init")
    else:
        z_init_loc = init_pair_shard(layout, init_rows_fn, init_like, init_rows, channels=init_channels)
        rec["timings_s"]["init"] = round(time.time() - t0, 3)
        census("trunk.after_init")
        zinit = ShardPark(z_init_loc, park=park_zinit, name="z_init", pool=pool, log=say)
        del z_init_loc
    rec["park"] = zinit.record()
    record_schedule(**zinit.census_words("park_z_init"), zinit_park=zinit.mode)
    census("trunk.after_park")

    s = torch.zeros_like(s_init) if s_init is not None else None
    z_loc = None  # `recycle_shard_` treats None as all zeros.
    start_cycle = 0
    if res is not None:
        start_cycle = int(res["cycle"]) + 1
        s, z_loc = res.get("s", s), res["z_loc"]
        rec["resumed"] = f"cycle{res['cycle']}"
        say(f"trunk resumed after cycle {res['cycle']}, continuing at cycle {start_cycle}/{n_cycles}")

    for cycle in range(start_cycle, n_cycles):
        is_final = cycle == n_cycles - 1
        first = cycle == start_cycle
        tc = time.time()
        if on_cycle_start is not None:
            on_cycle_start(cycle, is_final)

        z_loc = recycle_shard_(z_loc, zinit, recycle_update_fn, layout, recycle_rows)
        if is_final and not _env_flag(ENV_PARK_ZINIT_HOLD):
            zinit.release()  # z_init is not read after the final recycle.
            record_schedule(park_z_init_freed=f"after_cycle{cycle}_recycle")
            say(f"[park] z_init released after the final recycling step (cycle {cycle})")
        _phase(ckpt, f"cycle{cycle}.recycle")
        census(f"cycle{cycle}.recycle") if first else None

        if template_fn is not None:
            tprobe = DevicePeak(z_loc.device) if os.environ.get(ENV_TEMPL_ORDER_NAME, "").strip() else None
            z_loc = template_fn(z_loc, cycle)
            if tprobe is not None:
                tp = tprobe.close()
                record_schedule(
                    templ_stage_peak_gib=tp["peak_gib"],
                    templ_stage_peak_kind=tp["kind"],
                    templ_stage_peak_at=tp["at"],
                    templ_stage_entry_gib=tp["entry_gib"],
                    templ_stage_exit_gib=tp["exit_gib"],
                )
                say(
                    f"[templ] cycle {cycle} template stage: peak GPU memory {tp['peak_gib']:.2f} GiB ({tp['kind']} at "
                    f"{tp['at']}), sampled max {tp.get('sampled_peak_gib', 0.0):.2f} GiB ({tp.get('samples', 0)} "
                    f"samples, {tp['marks']} marks), process peak {tp.get('process_high_water_gib', 0.0):.2f} GiB, "
                    f"entry {tp['entry_gib']:.2f} GiB, exit {tp['exit_gib']:.2f} GiB"
                )
            host_trim(f"templ.cycle{cycle}", say)
            _phase(ckpt, f"cycle{cycle}.template")
            census(f"cycle{cycle}.template") if first else None

        if msa_fn is not None:
            if guard == "rng":
                # Every rank must draw the same MSA subsample.
                guard_rng_replicated(f"trunk.cycle{cycle}.rng", device=zinit.device)
            z_loc = msa_fn(z_loc, cycle)
            _phase(ckpt, f"cycle{cycle}.msa")
            census(f"cycle{cycle}.msa") if first else None

        if single_recycle_fn is not None:
            s = single_recycle_fn(s, cycle)
        if pairstack_fn is not None:
            s, z_loc = pairstack_fn(s, z_loc, cycle)
            _phase(ckpt, f"cycle{cycle}.pairformer")
            census(f"cycle{cycle}.pairformer") if first else None

        if ckpt is not None:
            if is_final:
                ckpt.save_trunk_final(layout=layout, s_input=s_input, s=s, z_loc=z_loc, cycle=cycle)
            else:
                ckpt.maybe_save_cycle(cycle, layout=layout, s=s, z_loc=z_loc)
        rec["timings_s"][f"cycle{cycle}"] = round(time.time() - tc, 3)

    if zinit.host is not None or zinit.dev is not None:
        zinit.release()
        record_schedule(park_z_init_freed="trunk_exit")
    return _finish(s, z_loc, layout, gather, start_cycle, res is not None, rec)


def _phase(ckpt, name: str) -> None:
    if ckpt is not None and hasattr(ckpt, "phase"):
        ckpt.phase(name)


def _finish(s, z_loc, layout: Layout, gather: str, start_cycle: int, resumed: bool, rec: Dict[str, object]) -> TrunkOut:
    if gather == "none" or z_loc is None:
        return TrunkOut(s, z_loc, layout, True, start_cycle, resumed, rec)
    if gather == "all":
        return TrunkOut(s, unshard_rows(z_loc, layout, dim=-3), layout, False, start_cycle, resumed, rec)
    return TrunkOut(s, unshard_rows_to_rank0(z_loc, layout, dim=-3), layout, False, start_cycle, resumed, rec)

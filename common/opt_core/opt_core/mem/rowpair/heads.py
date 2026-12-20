"""Pair-conditioned heads evaluated one row block at a time on a row-sharded pair tensor.

Head callables must act on each (i, j) pair independently, so that any row block or column slice
matches the dense result. Rows are on dim -3, as in z[..., R, N, C].
"""

from __future__ import annotations
import time
import os

from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from . import RowpairRefused
from ._torch import torch
from .dist import Layout, alltoall_window, env_flag, env_int, is_dist, require_sharded
from .shard import iter_row_blocks, owns_whole_storage, produce_rows_, storage_resizable

__all__ = [
    "ENV_CONF_ROWS", "ENV_FREE_ZTRUNK", "ENV_CONF_PARK_ZTRUNK", "CONF_ROWS_DEFAULT", "conf_rows", "logit_rows",
    "sym_logit_rows", "embed_rows", "ZTrunkPlan", "ZTRUNK_FORMS",
]

ENV_CONF_ROWS = "ROWPAIR_CONF_ROWS"
ENV_FREE_ZTRUNK = "ROWPAIR_FREE_ZTRUNK"  # Set to 1 to let the last confidence pass overwrite the trunk shard.
# Set to 1 to offload the trunk shard to host memory during confidence passes.
ENV_CONF_PARK_ZTRUNK = "ROWPAIR_CONF_PARK_ZTRUNK"
ZTRUNK_FORMS = ("inplace", "parked", "resident")
LEVER = "rowpair.heads"


CONF_ROWS_DEFAULT = 128


def conf_rows(N: int, bins: int, rows: Optional[int] = None, lead: int = 1, *, record: bool = True) -> Tuple[int, str]:
    """Return the row block size for the heads and where it came from.

    The result depends only on arguments and environment, so all ranks agree, as
    `sym_logit_rows` requires.
    """
    from .shard import choose_block_rows

    epr = max(1, int(N) * max(1, int(bins)) * max(1, int(lead)))
    env_rows = env_int(ENV_CONF_ROWS, 0)
    given = int(rows) if (rows is not None and int(rows) > 0) else (env_rows if env_rows > 0 else None)
    r, src = choose_block_rows(
        rows=given,
        env=None,
        elems_per_row=epr,
        elem_bytes=4,
        default_mb=CONF_ROWS_DEFAULT * epr * 4 / 2**20,
        cap_elems=2**31 - 1,
    )
    if given is not None and not (rows is not None and int(rows) > 0):
        src = src.replace("given", "env:" + ENV_CONF_ROWS, 1)
    if record:
        from .evidence import record_schedule

        record_schedule(conf_rows=r, conf_rows_source=src)
    return r, src


def _rows_dim_checks(what: str, z_shard, layout: Layout, allow_unsharded: bool) -> int:
    if not allow_unsharded:
        require_sharded(layout, what)
    if len(tuple(z_shard.shape)) < 3:
        raise RowpairRefused(
            f"{what}: z_shard must be [..., R, N, C] (rows on dim -3); got shape {tuple(z_shard.shape)}"
        )
    R = int(z_shard.shape[-3])
    if R != layout.R or int(z_shard.shape[-2]) != layout.N:
        raise RowpairRefused(
            f"{what}: z_shard has shape {tuple(z_shard.shape)}, expected R={layout.R} local rows and N={layout.N}"
        )
    return R


def _refuse_parked(what: str, z_shard) -> None:
    """Raise if `z_shard` is offloaded to host memory, since the heads also read column slices."""
    if hasattr(z_shard, "zrows") and not torch.is_tensor(z_shard):
        raise RowpairRefused(
            f"{what}: a parked shard provides rows only. Compute the distogram, PAE and contact rows before "
            "ZTrunkPlan.begin or park_now releases the device shard"
        )


def _lead_numel(shape: Sequence[int]) -> int:
    n = 1
    for s in shape:
        n *= int(s)
    return n


def logit_rows(
    fn: Callable, z_shard, layout: Layout, rows: Optional[int] = None, *, bins: int = 64, allow_unsharded: bool = False
):
    """Yield (i0, i1, fn(block)) for each local row block."""
    _refuse_parked("logit_rows", z_shard)
    R = _rows_dim_checks("logit_rows", z_shard, layout, allow_unsharded)
    lead = _lead_numel(z_shard.shape[:-3])
    rb, _ = conf_rows(layout.N, bins, rows, lead)
    for i0, i1, _g0, _g1 in iter_row_blocks(layout, rb, unit=1):
        yield i0, i1, fn(z_shard[..., i0:i1, :, :])


def sym_logit_rows(
    fn: Callable,
    z_shard,
    layout: Layout,
    rows: Optional[int] = None,
    *,
    bins: int = 64,
    chunks: Optional[int] = None,
    allow_unsharded: bool = False,
):
    """Yield row blocks of the symmetrized logits `fn(z) + fn(z).transpose(-2, -3)`.

    Every rank must exhaust the generator, since each step of the sharded path runs an all-to-all.
    """
    _refuse_parked("sym_logit_rows", z_shard)
    R = _rows_dim_checks("sym_logit_rows", z_shard, layout, allow_unsharded)
    lead_shape = tuple(int(s) for s in z_shard.shape[:-3])
    L = _lead_numel(lead_shape)
    rb, _ = conf_rows(layout.N, bins, rows, L)
    sharded = not (layout.P == 1 or layout.replicated or not is_dist())
    if not sharded:
        for i0, i1, _g0, _g1 in iter_row_blocks(layout, rb, unit=1):
            local = fn(z_shard[..., i0:i1, :, :])
            colT = fn(z_shard[..., :, i0:i1, :]).transpose(-2, -3)
            yield i0, i1, local + colT
        return
    nd = len(lead_shape)
    probe = fn(z_shard[..., 0 : min(R, 1), 0:1, :])
    F, dtype = int(probe.shape[-1]), probe.dtype
    del probe
    perm_fold = [nd, nd + 1] + list(range(nd)) + [nd + 2]  # [*lead, R, W, F] -> [R, W, *lead, F]

    def provider(c0: int, c1: int):
        t = fn(z_shard[..., :, c0:c1, :])
        return t.permute(*perm_fold).reshape(R, c1 - c0, L * F).contiguous()

    for off in range(0, layout.Rmax, rb):  # Use Rmax so every rank runs the same number of all-to-alls.
        i0, i1 = min(R, off), min(R, off + rb)
        local = fn(z_shard[..., i0:i1, :, :]) if i1 > i0 else None
        colT = alltoall_window(
            provider, layout, off, rb, C=L * F, dtype=dtype, device=z_shard.device, out_layout="rows", chunks=chunks
        )
        Wv = int(colT.shape[0])
        if Wv != i1 - i0:
            raise RowpairRefused(
                f"sym_logit_rows: window rows {Wv} != local block {i1 - i0} (off={off}, R={R}, layout={layout!r})"
            )
        if Wv == 0:
            del colT
            continue
        colT = colT.view((Wv, layout.N) + lead_shape + (F,))
        perm = list(range(2, 2 + nd)) + [0, 1, 2 + nd]
        colT = colT.permute(*perm)
        yield i0, i1, local + colT
        del colT, local


def embed_rows(
    fn: Callable,
    z_shard,
    layout: Layout,
    rows: Optional[int] = None,
    *,
    lead_out: Optional[Sequence[int]] = None,
    inplace: bool = False,
    out=None,
    out_dtype=None,
    bins: int = 0,
    allow_unsharded: bool = False,
):
    """Build the confidence head's pair input from the trunk shard, one row block at a time.

    `fn(z_blk, g0, g1)` returns [*lead_out, g1 - g0, N, C] for global rows g0:g1. With
    `inplace=True`, the output overwrites the shard.
    """
    R = _rows_dim_checks("embed_rows", z_shard, layout, allow_unsharded)
    lead_in = tuple(int(s) for s in z_shard.shape[:-3])
    lead_out = lead_in if lead_out is None else tuple(int(s) for s in lead_out)
    N, C = int(z_shard.shape[-2]), int(z_shard.shape[-1])
    rb, _ = conf_rows(layout.N, C * 3 + int(bins), rows, max(1, _lead_numel(lead_out)))
    out_dtype = z_shard.dtype if out_dtype is None else out_dtype
    if inplace:
        if hasattr(z_shard, "zrows"):
            raise RowpairRefused("embed_rows: inplace requires the shard tensor, not a parked source")
        if _lead_numel(lead_out) != _lead_numel(lead_in):
            raise RowpairRefused(
                f"embed_rows: inplace requires numel(lead_out) == numel(lead_in), got {_lead_numel(lead_out)} and "
                f"{_lead_numel(lead_in)}"
            )
        if not z_shard.is_contiguous():
            raise RowpairRefused("embed_rows: inplace requires a contiguous shard")
        if out_dtype != z_shard.dtype:
            raise RowpairRefused(
                f"embed_rows: inplace requires out_dtype to match the shard dtype, got {out_dtype} and {z_shard.dtype}"
            )
        if not storage_resizable(z_shard):
            raise RowpairRefused(
                "embed_rows: inplace is not supported for a shard over foreign storage (DLPack or numpy view)"
            )
        out = z_shard.view(lead_out + (R, N, C))
    elif out is None:
        out = torch.empty(lead_out + (R, N, C), dtype=out_dtype, device=z_shard.device)
    elif tuple(out.shape) != lead_out + (R, N, C) or out.dtype != out_dtype:
        raise RowpairRefused(
            f"embed_rows: out is {tuple(out.shape)} {out.dtype}, expected {lead_out + (R, N, C)} {out_dtype}"
        )
    r0 = layout.r0
    blk = (
        (lambda g0, g1: z_shard.zrows(g0 - r0, g1 - r0))
        if hasattr(z_shard, "zrows")
        else (lambda g0, g1: z_shard[..., g0 - r0 : g1 - r0, :, :])
    )

    def rows(g0: int, g1: int):
        y = fn(blk(g0, g1), g0, g1)
        if y.dtype != out.dtype:
            # Reject narrowing casts, which would lose precision.
            if torch.promote_types(y.dtype, out.dtype) != out.dtype:
                raise RowpairRefused(
                    f"embed_rows: fn returned {y.dtype} rows for a {out.dtype} pair input (rows {g0}:{g1}), and "
                    f"casting would round them. Pass out_dtype={y.dtype}"
                )
            _note_widening(y.dtype, out.dtype)  # Widening casts are exact, so just record them.
        return y

    return produce_rows_(out, layout, rows, op="set", block_rows=rb, unit=1)


def _note_widening(src, dst) -> None:
    from .evidence import record_schedule

    record_schedule(conf_embed_dtype=f"{src}->{dst}".replace("torch.", ""))


ENV_POOL_SHRINK = "ROWPAIR_POOL_SHRINK"  # Set to 0 to skip releasing pinned host memory before the confidence heads.


def pinned_shrink(
    say: Optional[Callable[[str], None]] = None,
    *,
    plan: Optional["ZTrunkPlan"] = None,
    where: str = "confidence pairformer to heads",
) -> Dict[str, object]:
    """Release unused pinned host memory, including the triangle multiplication buffer.

    A trunk shard offloaded to host memory is kept.
    """
    from .evidence import record_schedule
    from .trimul import host_mirror_bytes, release_host_mirror
    from .trunk import release_free_host_slabs
    from ..torch_hostpair import GiB, host_cache_trim, proc_mem

    say = say or (lambda m: None)
    kept_chunks, kept_bytes, kept_what = 0, 0, "nothing parked"
    parked = plan.parked if plan is not None else None
    host = getattr(parked, "host", None)
    if host is not None:
        kept_chunks, kept_bytes = int(host.n_chunks), int(host.pinned_bytes if host.pinned else host.alloc_bytes)
        kept_what = f"z_trunk host copy, {getattr(parked, 'where', '?')}"
    if os.environ.get(ENV_POOL_SHRINK, "1").strip() == "0":
        rec = {"pool_shrink": "off", "kept_gib": round(kept_bytes / GiB, 3), "kept_chunks": kept_chunks}
        say(
            f"[pool] pinned shrink: off ({ENV_POOL_SHRINK}=0) at the {where} boundary. Kept {kept_bytes / GiB:.2f} "
            f"GiB in {kept_chunks} chunks ({kept_what}), the A-block row mirror and the unused pinned blocks cached "
            f"by torch (VmRSS {proc_mem().get('VmRSS', float('nan')):.2f} GiB)"
        )
        record_schedule(pool_shrink="off")
        return rec
    m0 = proc_mem()
    n_mir, mir_chunks, mir_bytes = host_mirror_bytes()
    t0 = time.time()
    release_host_mirror()
    slab_bytes = release_free_host_slabs()
    trim = host_cache_trim()
    dt = time.time() - t0
    m1 = proc_mem()
    rss0, rss1 = m0.get("VmRSS"), m1.get("VmRSS")
    returned = (rss0 - rss1) if (rss0 is not None and rss1 is not None) else None
    cached = None
    if trim.get("reserved_before") not in (None, -1) and trim.get("reserved_after") not in (None, -1):
        cached = (int(trim["reserved_before"]) - int(trim["reserved_after"])) / GiB - mir_bytes / GiB - slab_bytes / GiB
    word = "on" if trim.get("ok") else "unavailable"
    call = trim.get("call") or "none"
    stamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "Z"
    say(
        f"[pool] pinned shrink: kept {kept_bytes / GiB:.2f} GiB in {kept_chunks} chunks ({kept_what}), returned "
        f"{(returned if returned is not None else float('nan')):.2f} GiB (row mirror {mir_bytes / GiB:.2f} GiB in "
        f"{mir_chunks} chunks"
        f"{' + cached-free n/a (no host_memory_stats in this torch)' if cached is None else f' + cached-free {max(cached, 0.0):.2f} GiB'}) "
        f"via {call}{'' if trim.get('ok') else ' with host cache trim unavailable: ' + str(trim.get('error'))} at "
        f"the {where} boundary in {dt:.1f}s; VmRSS {rss0 if rss0 is not None else '?'} to "
        f"{rss1 if rss1 is not None else '?'} GiB, VmLck {m0.get('VmLck', '?')} to {m1.get('VmLck', '?')} GiB at "
        f"{stamp}" + (f"; leased host slab (free) returned {slab_bytes / GiB:.2f} GiB" if slab_bytes else "")
    )
    rec = {
        "pool_shrink": word,
        "call": call,
        "kept_gib": round(kept_bytes / GiB, 3),
        "kept_chunks": kept_chunks,
        "mirror_gib": round(mir_bytes / GiB, 3),
        "returned_gib": None if returned is None else round(returned, 3),
        "rss_before_gib": rss0,
        "rss_after_gib": rss1,
        "seconds": round(dt, 2),
        "error": trim.get("error"),
    }
    rec["cached_free_gib"] = None if cached is None else round(max(cached, 0.0), 3)
    if slab_bytes:
        rec["slab_gib"] = round(slab_bytes / GiB, 3)
        record_schedule(pool_shrink_slab_gib=rec["slab_gib"])
    record_schedule(
        pool_shrink=word,
        pool_shrink_call=call,
        pool_shrink_kept_gib=rec["kept_gib"],
        pool_shrink_mirror_gib=rec["mirror_gib"],
        pool_shrink_returned_gib=rec["returned_gib"],
        pool_shrink_cached_free_gib=("n/a" if cached is None else rec["cached_free_gib"]),
        pool_shrink_stats=("host_memory_stats" if cached is not None else "none"),
    )
    return rec


class ZTrunkPlan(object):
    """Decide per confidence pass whether to overwrite, offload or keep the trunk pair shard.

    Nothing else may write to the shard between `begin(0)` and the last `end`. Every rank must run
    the same passes.
    """

    __slots__ = (
        "z", "name", "passes", "free", "park", "strict", "words", "consumed", "host_bytes", "closed", "_pool",
        "_own_pool", "_parked", "_lead_in", "_log", "_forms", "retired",
    )

    def __init__(
        self,
        z_shard,
        *,
        passes: int = 1,
        free: Optional[bool] = None,
        park: Optional[bool] = None,
        pool=None,
        strict: Optional[bool] = None,
        name: str = "z_trunk",
        log: Optional[Callable[[str], None]] = None,
    ):
        self.name = str(name)
        if not torch.is_tensor(z_shard) or z_shard.dim() < 3:
            raise RowpairRefused(
                f"ZTrunkPlan({self.name}): expected the trunk shard as a tensor [..., R, N, C], got "
                f"{type(z_shard).__name__}{'' if not torch.is_tensor(z_shard) else ' ' + str(tuple(z_shard.shape))}",
                LEVER,
            )
        self.passes = int(passes)
        if self.passes < 1:
            raise RowpairRefused(f"ZTrunkPlan({self.name}): passes={passes} < 1", LEVER)
        self.z = z_shard
        self.free = env_flag(ENV_FREE_ZTRUNK) if free is None else bool(free)
        self.park = env_flag(ENV_CONF_PARK_ZTRUNK) if park is None else bool(park)
        self.strict = strict
        self.words: List[Optional[str]] = [None] * self.passes
        self._forms: List[Optional[str]] = [None] * self.passes
        self.consumed, self.host_bytes, self.closed = False, 0, False
        self._pool, self._own_pool, self._parked, self._log = pool, pool is None, None, log
        self.retired: List[Optional[str]] = [None] * self.passes
        self._lead_in = _lead_numel(tuple(z_shard.shape[:-3]))
        self._record()

    def _say(self, msg: str) -> None:
        if self._log is not None:
            self._log(msg)

    def _index(self, i: int, what: str) -> int:
        i = int(i)
        if not 0 <= i < self.passes:
            raise RowpairRefused(f"ZTrunkPlan({self.name}).{what}({i}): pass index outside [0, {self.passes})", LEVER)
        if self.closed:
            raise RowpairRefused(f"ZTrunkPlan({self.name}).{what}({i}): the plan is closed", LEVER)
        return i

    def _record(self) -> None:
        from .evidence import record_schedule

        record_schedule(
            conf_ztrunk=",".join(w if w is not None else "-" for w in self.words),
            conf_ztrunk_free=int(self.free),
            conf_ztrunk_park=int(self.park),
            conf_ztrunk_passes=self.passes,
            conf_ztrunk_host_gib=round(self.host_gib, 3),
        )

    @property
    def host_gib(self) -> float:
        return self.host_bytes / 2**30

    def decide(
        self, i: int, lead_out: Optional[Sequence[int]] = None, last_use: Optional[bool] = None, out_dtype=None
    ) -> str:
        """Return how `begin(i)` would handle the shard, without side effects."""
        i = self._index(i, "decide")
        if self._parked is not None:
            return "parked"
        lead = self._lead_in if lead_out is None else _lead_numel(tuple(int(v) for v in lead_out))
        last = (i == self.passes - 1) if last_use is None else bool(last_use)
        reasons = []
        if self.free:
            if lead != self._lead_in:
                reasons.append("free_declined:samples")
            elif out_dtype is not None and out_dtype != self.z.dtype:
                reasons.append("free_declined:dtype")
            elif not last:
                reasons.append("free_declined:not_last")
            elif not self.z.is_contiguous():
                reasons.append("free_declined:not_contiguous")
            elif not storage_resizable(self.z):
                reasons.append("free_declined:foreign_storage")
            else:
                return "inplace"
        if self.park:
            if not owns_whole_storage(self.z):
                reasons.append("not_parked:shared_storage")
            elif not storage_resizable(self.z):
                reasons.append("not_parked:storage_not_resizable")
            else:
                return "parked"
        return "resident" + (":" + "+".join(reasons) if reasons else "")

    def begin(self, i: int, lead_out: Optional[Sequence[int]] = None, last_use: Optional[bool] = None, out_dtype=None):
        """Start pass `i` and return the `(src, inplace)` arguments for `embed_rows`."""
        i = self._index(i, "begin")
        if self.words[i] is not None:
            raise RowpairRefused(f"ZTrunkPlan({self.name}).begin({i}): pass already started ({self.words[i]})", LEVER)
        form = self.decide(i, lead_out, last_use, out_dtype)
        if form == "inplace":
            src, inplace, word = self.z, True, "inplace"
            self.consumed = True
        elif form == "parked":
            if self._parked is None:
                self._park_now(f"begin({i})")
            src, inplace, word = self._parked, False, "parked:" + self._parked.where
            self.consumed = True
        else:
            src, inplace, word = self.z, False, form
        self._forms[i], self.words[i] = form.split(":", 1)[0], word
        self._record()
        self._say(
            f"[conf] {self.name} pass {i + 1}/{self.passes}: {word} (free={int(self.free)} park={int(self.park)} "
            f"lead_out={tuple(lead_out) if lead_out is not None else None} out_dtype={out_dtype})"
        )
        return src, inplace

    def _park_now(self, what: str) -> None:
        from .template import ParkedStorage

        if self._pool is None:
            from .trunk import park_host

            self._pool = park_host(self.z, strict=self.strict)
        parked = ParkedStorage(self.z, name=f"{self.name} (confidence)", log=self._log, pool=self._pool)
        if not parked.ok:
            raise RowpairRefused(f"ZTrunkPlan({self.name}).{what}: {parked.how}", LEVER)
        self._parked = parked
        self.host_bytes = max(self.host_bytes, int(parked.nbytes))
        self.consumed = True

    def park_now(self) -> str:
        """Offload the shard to host memory now if enabled and possible, and return its state."""
        if self.closed:
            raise RowpairRefused(f"ZTrunkPlan({self.name}).park_now: the plan is closed", LEVER)
        if self._parked is not None:
            word = "parked:" + self._parked.where
        elif not self.park:
            word = "resident"
        elif not owns_whole_storage(self.z):
            word = "resident:not_parked:shared_storage"
        elif not storage_resizable(self.z):
            word = "resident:not_parked:storage_not_resizable"
        else:
            self._park_now("park_now")
            word = "parked:" + self._parked.where
        from .evidence import record_schedule

        record_schedule(conf_ztrunk_entry=word)
        self._record()
        self._say(f"[conf] {self.name} at sampling start: {word}")
        return word

    def retire(self, i: int, *, where: str = "embed") -> str:
        """Free the shard's host copy once the last pass has built its pair input."""
        from .evidence import record_schedule

        i = self._index(i, "retire")
        if self.words[i] is None:
            raise RowpairRefused(f"ZTrunkPlan({self.name}).retire({i}): pass was not started", LEVER)
        if self.retired[i] is not None:
            return self.retired[i]
        if i != self.passes - 1:
            word = "kept:not_last"
        elif self._parked is None:
            word = "nothing_parked"
        else:
            gib = self._parked.nbytes / 2**30
            self._parked.drop()
            self._parked = None
            self.consumed = True
            word = f"pass{i}@{where}"
            self._say(f"[conf] {self.name} pass {i + 1}/{self.passes}: host copy released at {where} ({gib:.2f} GiB)")
        self.retired[i] = word
        record_schedule(ztrunk_retired=word, conf_ztrunk_retired=word)
        self._record()
        return word

    def source(self):
        if self._parked is not None:
            return self._parked
        if self.consumed:
            raise RowpairRefused(
                f"ZTrunkPlan({self.name}).source: the device tensor no longer contains the trunk rows "
                "(embedded in place or dropped)",
                LEVER,
            )
        return self.z

    def end(self, i: int, *, device_needed_next: bool = False) -> None:
        """End pass `i` once its pair input has been freed.

        If `device_needed_next`, a shard offloaded to host memory is copied back to the device.
        """
        i = self._index(i, "end")
        if self.words[i] is None:
            raise RowpairRefused(f"ZTrunkPlan({self.name}).end({i}): pass was not started", LEVER)
        last = i == self.passes - 1
        if self._forms[i] == "inplace" and device_needed_next:
            raise RowpairRefused(
                f"ZTrunkPlan({self.name}).end({i}, device_needed_next=True): pass {i} overwrote the trunk shard in "
                "place. Use begin(i, last_use=False) to keep its rows",
                LEVER,
            )
        if device_needed_next and self.retired[i] is not None and self.retired[i].startswith("pass"):
            raise RowpairRefused(
                f"ZTrunkPlan({self.name}).end({i}, device_needed_next=True): the host copy for pass {i} was "
                f"released ({self.retired[i]}), so the trunk rows are gone. Do not call retire on a pass whose "
                "device shard is read again",
                LEVER,
            )
        if self._parked is not None:
            if device_needed_next:
                self._parked.restore()
                self._parked = None
                self.consumed = False
                self._say(
                    f"[conf] {self.name} pass {i + 1}/{self.passes}: restored to {self.z.device} (device_needed_next)"
                )
            elif last:
                self._parked.drop()
                self._parked = None
        if last:
            self.close()
        self._record()

    def close(self) -> None:
        if self._parked is not None:
            self._parked.drop()
            self._parked = None
            self.consumed = True
        self.closed = True

    @property
    def parked(self):
        return self._parked

    def record(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "passes": self.passes,
            "free": bool(self.free),
            "park": bool(self.park),
            "words": list(self.words),
            "forms": list(self._forms),
            "consumed": bool(self.consumed),
            "host_bytes": int(self.host_bytes),
            "host_gib": round(self.host_gib, 4),
        }

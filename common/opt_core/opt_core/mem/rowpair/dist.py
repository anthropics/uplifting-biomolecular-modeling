"""Communication, row layout and bit-preserving data movement for row-sharded pair tensors.

A pair tensor `X[N, N, C]` is row-sharded: rank q holds `X[q0:q1]`, where
`(q0, q1) = Layout.bounds[q]`. Collectives go through the object that `comm()` returns.
"""

from __future__ import annotations

import bisect
import contextlib
import os
import sys
import threading
import time
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from . import RowpairRefused
from ._torch import dist, torch

__all__ = [
    "Comm", "ThreadHub", "comm", "get", "register_thread_comm", "unregister_thread_comm", "host_signal", "host_wait",
    "host_wait_refusal", "HOST_KEY_PREFIX", "init_from_env", "destroy", "exit_code", "failure", "arm_exit_guard",
    "rankleave_line", "rankstuck_line", "ABORT_TIMEOUT_S", "EXIT_GRACE_S", "EXIT_TEARDOWN_STUCK", "ENV_ABORT_TIMEOUT",
    "ENV_EXIT_GRACE", "Layout", "row_parts", "layout_here", "ctx", "default_ctx", "chunk_align", "clear_layout_cache",
    "require_sharded", "B_CANDIDATES", "is_dist", "barrier", "world", "all_gather_rows", "gather_rows_to_rank0",
    "gather_rows_to_rank0_host", "gather_cat_to_rank0_host", "host_gather_cols", "gather_cat_to_rank0",
    "transpose_shards", "transpose_blocks", "alltoall_window", "ring_blocks", "allreduce_", "allreduce_checksum",
    "checksum", "broadcast_obj", "agreed_free_bytes", "zrows", "zwrite", "zadd", "zmeta", "zlen", "zblocks", "zclone",
    "zalloc_like", "ZBLOCK", "env_int", "env_float", "env_flag", "POLICIES", "Staging", "release_staging",
    "ENV_RANK_THREADS", "RANK_THREAD_VARS", "visible_cpus", "resolve_cpu_threads", "rank_thread_env",
    "apply_rank_threads", "cpu_threads",
]

ZBLOCK = 128
B_CANDIDATES = (128, 64, 32, 16)
POLICIES = ("grid", "aligned")
BACKENDS = ("nccl", "gloo", "threaded", "solo")
_REDUCE_OPS = ("sum", "max", "min")
HOST_KEY_PREFIX = "rowpair/host/"
HOST_WAIT_S = 1800.0
ENV_P2P_CHECK = "ROWPAIR_P2P_CHECK"
ENV_P2P_SYNC = "ROWPAIR_P2P_SYNC"  # If set, synchronize the CUDA stream after each NCCL point-to-point wait.


def env_int(name: str, default: int) -> int:
    v = os.environ.get(name, "")
    if not str(v).strip():
        return int(default)
    try:
        return int(str(v).strip())
    except ValueError:
        raise ValueError(f"{name}={v!r}: an integer is required") from None


def env_flag(name: str, default: bool = False) -> bool:
    v = os.environ.get(name, "").strip().lower()
    if not v:
        return bool(default)
    return v not in ("0", "false", "no", "off")


def env_float(name: str, default: float) -> float:
    v = os.environ.get(name, "")
    if not str(v).strip():
        return float(default)
    try:
        return float(str(v).strip())
    except ValueError:
        raise ValueError(f"{name}={v!r}: a number is required") from None


ENV_RANK_THREADS = "ROWPAIR_RANK_THREADS"  # CPU threads per rank process: `inherit`, `auto` or a count.
RANK_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def visible_cpus() -> int:
    """Return the number of CPUs this process may run on."""
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, int(os.cpu_count() or 1))


def resolve_cpu_threads(
    spec, local_world: Optional[int] = None, cpus: Optional[int] = None
) -> Tuple[Optional[int], str]:
    """Resolve a thread-count spec to `(n, source)`, where `n` is None to inherit.

    Without a cap, ranks that inherit OMP_NUM_THREADS can oversubscribe the cores.
    """
    if spec is None:
        return None, "inherit"
    if isinstance(spec, bool):
        raise ValueError(f"{ENV_RANK_THREADS}={spec!r}: must be inherit, auto or an integer >= 1")
    if isinstance(spec, int):
        if spec < 0:
            raise ValueError(f"{ENV_RANK_THREADS}={spec!r}: must be inherit, auto or an integer >= 1")
        return (None, "inherit") if spec == 0 else (int(spec), "given")
    word = str(spec).strip().lower()
    if word in ("", "inherit", "0"):
        return None, "inherit"
    if word == "auto":
        n_cpu = int(cpus) if cpus is not None else visible_cpus()
        if local_world is None:
            from .launch import world_size

            local_world = world_size()
        return max(1, n_cpu // max(1, int(local_world))), "auto"
    try:
        n = int(word)
    except ValueError:
        raise ValueError(f"{ENV_RANK_THREADS}={spec!r}: must be inherit, auto or an integer >= 1") from None
    if n < 1:
        raise ValueError(f"{ENV_RANK_THREADS}={spec!r}: must be inherit, auto or an integer >= 1")
    return n, "given"


def rank_thread_env(spec, local_world: int, cpus: Optional[int] = None) -> Dict[str, str]:
    """Return the thread-count environment variables for one rank process.

    Set them before the interpreter starts, since OpenMP reads OMP_NUM_THREADS once.
    """
    n, _src = resolve_cpu_threads(spec, local_world=local_world, cpus=cpus)
    if n is None:
        return {}
    out = {k: str(n) for k in RANK_THREAD_VARS}
    out[ENV_RANK_THREADS] = str(n)
    return out


def apply_rank_threads(spec=None, local_world: Optional[int] = None) -> Tuple[Optional[int], str]:
    """Apply the rank's CPU thread cap to torch and the environment."""
    if spec is None:
        spec = os.environ.get(ENV_RANK_THREADS)
    n, src = resolve_cpu_threads(spec, local_world=local_world)
    if n is None:
        return None, src
    for k in RANK_THREAD_VARS:
        os.environ[k] = str(n)
    os.environ[ENV_RANK_THREADS] = str(n)
    torch.set_num_threads(int(n))
    from .evidence import record_schedule

    record_schedule(rank_threads=int(n), rank_threads_source=src)
    return int(n), src


@contextlib.contextmanager
def cpu_threads(n=None, local_world: Optional[int] = None):
    """Set torch's intra-op thread count for the duration of the scope."""
    k, _src = resolve_cpu_threads(n, local_world=local_world)
    if k is None:
        yield None
        return
    prev = int(torch.get_num_threads())
    torch.set_num_threads(int(k))
    try:
        yield int(k)
    finally:
        torch.set_num_threads(prev)


def record_p2p_check() -> None:
    from .evidence import record_schedule  # noqa: WPS433

    record_schedule(p2p_check="on")


class Staging(object):
    """Reusable send and receive buffers, scoped by call site.

    On NCCL, exit() synchronizes the current stream before freeing a scope's buffers.
    """

    def __init__(self, comm_obj=None):
        self._bufs: Dict[tuple, object] = {}
        self._live: Dict[str, int] = {}
        self._comm = comm_obj
        self.allocs = 0
        self.syncs = 0
        self.peak_bytes = 0

    def enter(self, site: str) -> str:
        """Return a scope token for `site`, to be passed to exit() when done.

        Nested scopes of one site get distinct tokens so they don't share buffers.
        """
        depth = self._live.get(site, 0)
        self._live[site] = depth + 1
        return site if depth == 0 else f"{site}#{depth}"

    def buffer(self, token: str, slot: str, shape, dtype, device):
        shape = [int(s) for s in shape]
        numel = 1
        for s in shape:
            numel *= s
        dev = torch.device(device)
        key = (token, slot, dtype, str(dev))
        t = self._bufs.get(key)
        if t is None or t.numel() < numel:
            t = torch.empty(max(1, numel), dtype=dtype, device=dev)
            self._bufs[key] = t
            self.allocs += 1
            nb = self.nbytes()
            if nb > self.peak_bytes:
                self.peak_bytes = nb
            self._record()
        return t[:numel].view(shape)

    def exit(self, token: str) -> None:
        mine = [k for k in self._bufs if k[0] == token]
        if mine:
            if getattr(self._comm, "backend", "") == "nccl":
                torch.cuda.current_stream().synchronize()
                self.syncs += 1
            for k in mine:
                del self._bufs[k]
            self._record()
        base = token.split("#", 1)[0]
        n = self._live.get(base, 0) - 1
        if n <= 0:
            self._live.pop(base, None)
        else:
            self._live[base] = n

    def nbytes(self) -> int:
        return int(sum(int(t.numel()) * int(t.element_size()) for t in self._bufs.values()))

    def stats(self) -> Dict[str, int]:
        return {
            "bufs": len(self._bufs),
            "bytes": self.nbytes(),
            "allocs": int(self.allocs),
            "syncs": int(self.syncs),
            "peak_bytes": int(self.peak_bytes),
        }

    def release(self, reason: str = "explicit") -> int:
        n = self.nbytes()
        if self._bufs:
            self._bufs.clear()
            self._record()
        return n

    def _record(self) -> None:
        from .evidence import record_schedule  # noqa: WPS433

        record_schedule(
            staging_peak_mb=-(-int(self.peak_bytes) // (1 << 20)),
            staging_allocs=int(self.allocs),
            staging_syncs=int(self.syncs),
        )


def release_staging(reason: str = "explicit") -> int:
    if not is_dist():
        return 0
    return comm().staging.release(reason)


def _p2p_sync(cm) -> None:
    if getattr(cm, "backend", "") == "nccl" and env_flag(ENV_P2P_SYNC, False):
        torch.cuda.current_stream().synchronize()
        from .evidence import record_schedule  # noqa: WPS433

        record_schedule(p2p_sync="on")


class _Handle(object):
    """Handle for an asynchronous p2p exchange."""

    __slots__ = ("_works", "_comm", "_nbytes", "_t0", "_done")

    def __init__(self, works, comm_obj, nbytes: int):
        self._works, self._comm, self._nbytes, self._t0 = works, comm_obj, int(nbytes), time.perf_counter()
        self._done = works is None

    def wait(self) -> None:
        if self._done:
            return
        for w in self._works:
            w.wait()
        _p2p_sync(self._comm)
        self._comm._acct(self._nbytes, self._t0)
        self._done = True


def _nbytes_of(tensors) -> int:
    return int(sum(int(t.numel()) * int(t.element_size()) for t in tensors))


def _check_contiguous(*groups) -> None:
    for g in groups:
        for t in g:
            if not t.is_contiguous():
                raise RowpairRefused(f"comm: a {tuple(t.shape)} tensor handed to a collective is not contiguous")


HOST_WAIT_SLACK_S = 2.0  # A failed wait within this many seconds of its timeout counts as a timeout.


def host_wait_refusal(key: str, timeout_s: float, waited_s: float, exc: BaseException) -> str:
    """Return the error message for a host_wait timeout or store failure."""
    name = type(exc).__name__
    text = " ".join(str(exc).split())
    timed_out = (
        "timeout" in name.lower()
        or "timeout" in text.lower()
        or "timed out" in text.lower()
        or waited_s >= float(timeout_s) - HOST_WAIT_SLACK_S
    )
    if timed_out:
        return f"host_wait({key!r}): no rank signalled it within {float(timeout_s):.1f}s ({name})"
    return (
        f"host_wait({key!r}): the store became unreachable after {waited_s:.1f}s, before the {float(timeout_s):.1f}s "
        f"timeout. With a tcp:// rendezvous, this means the rank hosting the store exited ({name}: {text[:200]})"
    )


class Comm(object):
    """Communicator for one rank.

    This base class handles a world size of 1. Every rank must issue the same sequence of collectives.
    """

    backend = "solo"

    def __init__(self, rank: int = 0, world: int = 1):
        self.rank, self.world = int(rank), int(world)
        self._local_depth = 0
        self.verbose = env_int("ROWPAIR_VERBOSE", 1) != 0
        self.stats: Dict[str, object] = {"comm_calls": 0, "comm_bytes": 0, "comm_s": 0.0}
        self._signals: Dict[str, str] = {}
        self.staging = Staging(self)

    @property
    def P(self) -> int:
        return self.world

    @property
    def active(self) -> bool:
        return self.world > 1 and self._local_depth == 0

    @contextlib.contextmanager
    def local(self):
        """Temporarily make `active` False."""
        self._local_depth += 1
        try:
            yield self
        finally:
            self._local_depth -= 1

    @property
    def device(self):
        return torch.device("cpu")

    @property
    def has_all_to_all(self) -> bool:
        return True

    def _acct(self, nbytes: int, t0: float) -> None:
        s = self.stats
        s["comm_calls"] = int(s["comm_calls"]) + 1
        s["comm_bytes"] = int(s["comm_bytes"]) + int(nbytes)
        s["comm_s"] = float(s["comm_s"]) + (time.perf_counter() - t0)

    def count(self, key: str, n: int = 1) -> None:
        self.stats[key] = int(self.stats.get(key, 0)) + int(n)

    def log(self, msg: str) -> None:
        if self.verbose:
            sys.stderr.write(f"[rowpair r{self.rank}] {msg}\n")
            sys.stderr.flush()

    def split_counts(self, n_items: int) -> List[Tuple[int, int]]:
        P, n = self.world, int(n_items)
        return [((r * n) // P, ((r + 1) * n) // P) for r in range(P)]

    def bcast_(self, t, src: int):
        _check_contiguous((t,))
        return t

    def check_p2p(self, sends: dict, recvs: dict, what: str = "") -> None:
        """If ROWPAIR_P2P_CHECK is set, check that point-to-point transfers match across ranks.

        An unmatched transfer would otherwise hang. Every rank must reach this call.
        """
        if self.world <= 1 or not env_flag(ENV_P2P_CHECK, False):
            return
        mine = {
            "rank": int(self.rank),
            "what": str(what),
            "send": sorted((int(q), int(t.numel()), str(t.dtype)) for q, t in sends.items()),
            "recv": sorted((int(q), int(t.numel()), str(t.dtype)) for q, t in recvs.items()),
        }
        allv = self.allgather_obj(mine)
        record_p2p_check()
        bad = []
        for e in allv:
            r = int(e["rank"])
            for q, n, dt in e["send"]:
                peer = allv[q] if 0 <= q < len(allv) else None
                if peer is None or (r, n, dt) not in {tuple(x) for x in peer["recv"]}:
                    bad.append(
                        f"rank {r} sends {n} x {dt} to rank {q} [{e['what']}] but rank {q} posts no matching receive"
                        + (
                            f" (its receives: {peer['recv']} [{peer['what']}])"
                            if peer is not None
                            else " (no such rank)"
                        )
                    )
            for q, n, dt in e["recv"]:
                peer = allv[q] if 0 <= q < len(allv) else None
                if peer is None or (r, n, dt) not in {tuple(x) for x in peer["send"]}:
                    bad.append(
                        f"rank {r} expects {n} x {dt} from rank {q} [{e['what']}] but rank {q} posts no matching send"
                        + (f" (its sends: {peer['send']} [{peer['what']}])" if peer is not None else " (no such rank)")
                    )
        sites = sorted({str(e["what"]) for e in allv})
        if len(sites) > 1:
            bad.append(
                f"ranks are at different p2p sites in the same step: {[(int(e['rank']), e['what']) for e in allv]}"
            )
        if bad:
            import traceback

            where = "".join(traceback.format_stack(limit=8)[:-1])
            raise RowpairRefused(
                f"p2p[{what}] (ROWPAIR_P2P_CHECK): unmatched point-to-point transfers: "
                + "; ".join(bad[:6])
                + (f" (+{len(bad) - 6} more)" if len(bad) > 6 else "")
                + f"\ncall site (rank {self.rank}):\n{where}"
            )

    def check_replicated_arg(self, value, what: str) -> None:
        if self.world <= 1 or not env_flag(ENV_P2P_CHECK, False):
            return
        allv = self.allgather_obj(value)
        record_p2p_check()
        if any(v != allv[0] for v in allv):
            raise RowpairRefused(
                f"{what} (ROWPAIR_P2P_CHECK): the schedule argument differs across ranks (must be "
                "identical on every rank): " + "; ".join(f"rank {q}: {v}" for q, v in enumerate(allv))[:2000]
            )

    def p2p(self, sends: dict, recvs: dict, what: str = "") -> None:
        """Run the point-to-point sends and receives, each `{peer: tensor}`, and wait for them.

        Every rank must call this, even with nothing to send or receive.
        """
        if sends or recvs:
            raise RowpairRefused(f"comm(solo): p2p with peers {sorted(set(sends) | set(recvs))} at world size 1")

    def p2p_start(self, sends: dict, recvs: dict, what: str = "") -> _Handle:
        """Start p2p() asynchronously and return a handle.

        Keep the buffers alive and unmodified until the handle's wait() returns.
        """
        self.p2p(sends, recvs, what)
        return _Handle(None, self, 0)

    def allreduce_(self, t, op: str = "sum"):
        if op not in _REDUCE_OPS:
            raise RowpairRefused(f"comm: allreduce op {op!r} not in {_REDUCE_OPS}")
        return t

    def barrier(self) -> None:
        return None

    def allgather_obj(self, obj) -> list:
        return [obj]

    def broadcast_obj(self, obj, src: int = 0):
        return obj

    def all_gather_into(self, out, buf) -> None:
        _check_contiguous((out, buf))
        out.copy_(buf)

    def gather(self, buf, slots: Optional[list], dst: int = 0) -> None:
        _check_contiguous((buf,))
        slots[0].copy_(buf)

    def all_to_all_single(
        self, out, inp, out_sizes: Optional[Sequence[int]] = None, in_sizes: Optional[Sequence[int]] = None
    ) -> None:
        _check_contiguous((out, inp))
        out.copy_(inp)

    def checksum(self, t, tag: str = "") -> bool:
        """Return whether a replicated tensor's sum and max abs agree across ranks."""
        if self.world <= 1:
            return True
        with torch.no_grad():
            s = torch.stack([t.double().sum(), t.double().abs().max()]).to(t.device)
            mn = self.allreduce_(s.clone(), "min")
            mx = self.allreduce_(s.clone(), "max")
            same = bool(torch.equal(mn, mx))
            if self.rank == 0 or not same:
                self.log(
                    f"checksum[{tag}] identical_across_ranks={same} sum={s[0].item():.10e} "
                    f"maxabs={s[1].item():.6e} shape={tuple(t.shape)}"
                )
            return same

    def report(self) -> str:
        s = self.stats
        line = (
            f"comm stats: backend={self.backend} world={self.world} calls={s['comm_calls']} "
            f"bytes={int(s['comm_bytes']) / 2**30:.2f} GiB host_wait={float(s['comm_s']):.2f} s "
            + " ".join(f"{k}={v}" for k, v in sorted(s.items()) if k not in ("comm_calls", "comm_bytes", "comm_s"))
        )
        self.log(line)
        return line

    def host_signal(self, key: str, value: str = "1") -> None:
        self._signals[str(key)] = str(value)

    def host_wait(self, key: str, timeout_s: float = HOST_WAIT_S) -> str:
        """Block on the host until some rank signals `key`, and return its value.

        With a single rank, return "" at once if `key` was never signaled.
        """
        return self._signals.get(str(key), "")

    def _all_gather_into_p2p(self, out, buf) -> None:
        u, me = int(buf.shape[0]), self.rank
        out[me * u : (me + 1) * u].copy_(buf)
        self.p2p(
            {q: buf for q in range(self.world) if q != me},
            {q: out[q * u : (q + 1) * u] for q in range(self.world) if q != me},
            "all_gather_into(p2p)",
        )

    def _gather_p2p(self, buf, slots, dst: int) -> None:
        me = self.rank
        if me == dst:
            slots[me].copy_(buf)
            self.p2p({}, {q: slots[q] for q in range(self.world) if q != me}, "gather(p2p)")
        else:
            self.p2p({dst: buf}, {}, "gather(p2p)")

    def _all_to_all_p2p(self, out, inp, out_sizes, in_sizes) -> None:
        P, me = self.world, self.rank
        if in_sizes is None:
            in_sizes = [int(inp.shape[0]) // P] * P
        if out_sizes is None:
            out_sizes = [int(out.shape[0]) // P] * P
        io = [0]
        for n in in_sizes:
            io.append(io[-1] + int(n))
        oo = [0]
        for n in out_sizes:
            oo.append(oo[-1] + int(n))
        out[oo[me] : oo[me + 1]].copy_(inp[io[me] : io[me + 1]])
        sends = {q: inp[io[q] : io[q + 1]] for q in range(P) if q != me and io[q + 1] > io[q]}
        recvs = {q: out[oo[q] : oo[q + 1]] for q in range(P) if q != me and oo[q + 1] > oo[q]}
        self.p2p(sends, recvs, "all_to_all_single(p2p)")

    def __repr__(self) -> str:
        return f"Comm(backend={self.backend}, rank={self.rank}, world={self.world}, active={self.active})"


class _GroupComm(Comm):
    """Communicator for the default torch.distributed process group (nccl or gloo).

    Pick each collective's implementation by backend, never by catching errors, so every rank runs
    the same collectives.
    """

    def __init__(self):
        super().__init__(int(dist.get_rank()), int(dist.get_world_size()))
        self.backend = str(dist.get_backend())

    @property
    def device(self):
        if self.backend == "nccl":
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    @property
    def has_all_to_all(self) -> bool:
        return self.backend == "nccl"

    def _op(self, op: str):
        if op not in _REDUCE_OPS:
            raise RowpairRefused(f"comm: allreduce op {op!r} not in {_REDUCE_OPS}")
        return {"sum": dist.ReduceOp.SUM, "max": dist.ReduceOp.MAX, "min": dist.ReduceOp.MIN}[op]

    def bcast_(self, t, src: int):
        _check_contiguous((t,))
        t0 = time.perf_counter()
        if t.dtype == torch.bool:  # NCCL has no bool type, so broadcast as uint8.
            dist.broadcast(t.view(torch.uint8), src=int(src))
        else:
            dist.broadcast(t, src=int(src))
        self._acct(_nbytes_of((t,)), t0)
        return t

    def _ops(self, sends: dict, recvs: dict) -> list:
        _check_contiguous(sends.values(), recvs.values())
        return [dist.P2POp(dist.isend, t, int(peer)) for peer, t in sends.items()] + [
            dist.P2POp(dist.irecv, t, int(peer)) for peer, t in recvs.items()
        ]

    def p2p(self, sends: dict, recvs: dict, what: str = "") -> None:
        t0 = time.perf_counter()
        self.check_p2p(sends, recvs, what)
        ops = self._ops(sends, recvs)
        if ops:
            for w in dist.batch_isend_irecv(ops):
                w.wait()
            _p2p_sync(self)
        self._acct(_nbytes_of(sends.values()), t0)

    def p2p_start(self, sends: dict, recvs: dict, what: str = "") -> _Handle:
        self.check_p2p(sends, recvs, what)
        ops = self._ops(sends, recvs)
        if not ops:
            return _Handle(None, self, 0)
        return _Handle(dist.batch_isend_irecv(ops), self, _nbytes_of(sends.values()))

    def allreduce_(self, t, op: str = "sum"):
        t0 = time.perf_counter()
        dist.all_reduce(t, op=self._op(op))
        self._acct(_nbytes_of((t,)), t0)
        return t

    def barrier(self) -> None:
        dist.barrier()

    def allgather_obj(self, obj) -> list:
        allv = [None] * self.world
        dist.all_gather_object(allv, obj)
        return allv

    def broadcast_obj(self, obj, src: int = 0):
        box = [obj if self.rank == int(src) else None]
        dist.broadcast_object_list(box, src=int(src))
        return box[0]

    def all_gather_into(self, out, buf) -> None:
        _check_contiguous((out, buf))
        t0 = time.perf_counter()
        if self.backend == "nccl":
            dist.all_gather_into_tensor(out, buf)
        else:  # Use the list-based all_gather on gloo.
            u = int(buf.shape[0])
            dist.all_gather([out[q * u : (q + 1) * u] for q in range(self.world)], buf)
        self._acct(_nbytes_of((buf,)), t0)

    def gather(self, buf, slots: Optional[list], dst: int = 0) -> None:
        _check_contiguous((buf,))
        t0 = time.perf_counter()
        dist.gather(buf, gather_list=slots if self.rank == int(dst) else None, dst=int(dst))
        self._acct(_nbytes_of((buf,)), t0)

    def _store(self):
        st = dist.distributed_c10d._get_default_store()
        if st is None:
            raise RowpairRefused("host_signal/host_wait: the process group has no c10d store")
        return st

    def host_signal(self, key: str, value: str = "1") -> None:
        self._store().set(HOST_KEY_PREFIX + str(key), str(value))

    def host_wait(self, key: str, timeout_s: float = HOST_WAIT_S) -> str:
        import datetime

        st = self._store()
        k = HOST_KEY_PREFIX + str(key)
        t0 = time.monotonic()
        try:
            st.wait([k], datetime.timedelta(seconds=float(timeout_s)))
        except Exception as exc:  # noqa: BLE001  # The store's timeout and connection errors vary by torch version.
            raise RowpairRefused(host_wait_refusal(key, float(timeout_s), time.monotonic() - t0, exc)) from None
        v = st.get(k)
        return v.decode() if isinstance(v, (bytes, bytearray)) else str(v)

    def all_to_all_single(self, out, inp, out_sizes=None, in_sizes=None) -> None:
        _check_contiguous((out, inp))
        t0 = time.perf_counter()
        if self.backend == "nccl":
            dist.all_to_all_single(
                out,
                inp,
                output_split_sizes=None if out_sizes is None else list(out_sizes),
                input_split_sizes=None if in_sizes is None else list(in_sizes),
            )
            self._acct(_nbytes_of((inp,)), t0)
        else:
            self._all_to_all_p2p(out, inp, out_sizes, in_sizes)


class ThreadHub(object):
    """Rendezvous point for ranks that run as threads of one process."""

    def __init__(self, P: int):
        self.P = int(P)
        self.bar = threading.Barrier(self.P)
        self.slots: Dict[tuple, object] = {}
        self.lock = threading.Lock()
        self.seq = [0] * self.P
        self.signals: Dict[str, str] = {}
        self.cond = threading.Condition()

    def _next(self, rank: int) -> int:
        self.seq[rank] += 1
        return self.seq[rank]

    def barrier(self) -> None:
        self.bar.wait()

    def bcast_(self, t, src: int, rank: int) -> None:
        k = self._next(rank)
        if rank == src:
            with self.lock:
                self.slots[("b", k)] = t
        self.bar.wait()
        if rank != src:
            s = self.slots[("b", k)]
            if tuple(s.shape) != tuple(t.shape) or s.dtype != t.dtype:
                self.bar.abort()
                raise RowpairRefused(
                    f"threaded bcast step {k}: rank {src} broadcasts {tuple(s.shape)} {s.dtype}, but rank {rank} has "
                    f"{tuple(t.shape)} {t.dtype}"
                )
            t.copy_(s)
        self.bar.wait()
        if rank == src:
            with self.lock:
                del self.slots[("b", k)]

    def p2p(self, sends: dict, recvs: dict, rank: int) -> None:
        k = self._next(rank)
        with self.lock:
            for peer, t in sends.items():
                self.slots[("p", k, rank, int(peer))] = t
        self.bar.wait()
        for peer, t in recvs.items():
            key = ("p", k, int(peer), rank)
            if key not in self.slots:
                self.bar.abort()
                raise RowpairRefused(
                    f"threaded p2p step {k}: rank {rank} expects a block from rank {peer} that was never sent"
                )
            src = self.slots[key]
            if tuple(src.shape) != tuple(t.shape) or src.dtype != t.dtype:
                self.bar.abort()
                raise RowpairRefused(
                    f"threaded p2p step {k}: rank {peer} sends {tuple(src.shape)} {src.dtype} to rank {rank}, which "
                    f"expects {tuple(t.shape)} {t.dtype}"
                )
            t.copy_(src)
        self.bar.wait()
        with self.lock:
            for peer in sends:
                del self.slots[("p", k, rank, int(peer))]

    def allreduce_(self, t, op: str, rank: int) -> None:
        k = self._next(rank)
        with self.lock:
            self.slots[("a", k, rank)] = t.clone()
        self.bar.wait()
        vals = [self.slots[("a", k, r)] for r in range(self.P)]  # Fixed rank order gives the same result on every rank.
        acc = vals[0].clone().to(t.device)
        for v in vals[1:]:
            v = v.to(acc.device)
            acc = acc + v if op == "sum" else (torch.maximum(acc, v) if op == "max" else torch.minimum(acc, v))
        t.copy_(acc)
        self.bar.wait()
        with self.lock:
            del self.slots[("a", k, rank)]

    def host_signal(self, key: str, value: str) -> None:
        with self.cond:
            self.signals[key] = value
            self.cond.notify_all()

    def host_wait(self, key: str, timeout_s: float) -> str:
        deadline = time.monotonic() + float(timeout_s)
        with self.cond:
            while key not in self.signals:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise RowpairRefused(f"host_wait({key!r}): no rank signalled it within {float(timeout_s):.1f}s")
                self.cond.wait(min(left, 0.05))
            return self.signals[key]

    def allgather_obj(self, obj, rank: int) -> list:
        k = self._next(rank)
        with self.lock:
            self.slots[("o", k, rank)] = obj
        self.bar.wait()
        out = [self.slots[("o", k, r)] for r in range(self.P)]
        self.bar.wait()
        with self.lock:
            del self.slots[("o", k, rank)]
        return out


class _ThreadComm(Comm):
    backend = "threaded"

    def __init__(self, rank: int, world: int, hub: ThreadHub):
        super().__init__(rank, world)
        self._hub = hub

    def bcast_(self, t, src: int):
        _check_contiguous((t,))
        t0 = time.perf_counter()
        self._hub.bcast_(t, int(src), self.rank)
        self._acct(_nbytes_of((t,)), t0)
        return t

    def p2p(self, sends: dict, recvs: dict, what: str = "") -> None:
        _check_contiguous(sends.values(), recvs.values())
        t0 = time.perf_counter()
        self.check_p2p(sends, recvs, what)
        self._hub.p2p(sends, recvs, self.rank)  # Every rank joins the rendezvous, even with nothing to move.
        self._acct(_nbytes_of(sends.values()), t0)

    def p2p_start(self, sends: dict, recvs: dict, what: str = "") -> _Handle:
        self.p2p(sends, recvs, what)
        return _Handle(None, self, 0)

    def allreduce_(self, t, op: str = "sum"):
        if op not in _REDUCE_OPS:
            raise RowpairRefused(f"comm: allreduce op {op!r} not in {_REDUCE_OPS}")
        t0 = time.perf_counter()
        self._hub.allreduce_(t, op, self.rank)
        self._acct(_nbytes_of((t,)), t0)
        return t

    def barrier(self) -> None:
        self._hub.barrier()

    def allgather_obj(self, obj) -> list:
        return self._hub.allgather_obj(obj, self.rank)

    def broadcast_obj(self, obj, src: int = 0):
        return self._hub.allgather_obj(obj, self.rank)[int(src)]

    def all_gather_into(self, out, buf) -> None:
        _check_contiguous((out, buf))
        self._all_gather_into_p2p(out, buf)

    def gather(self, buf, slots, dst: int = 0) -> None:
        _check_contiguous((buf,))
        self._gather_p2p(buf, slots, int(dst))

    def host_signal(self, key: str, value: str = "1") -> None:
        self._hub.host_signal(str(key), str(value))

    def host_wait(self, key: str, timeout_s: float = HOST_WAIT_S) -> str:
        return self._hub.host_wait(str(key), float(timeout_s))

    def all_to_all_single(self, out, inp, out_sizes=None, in_sizes=None) -> None:
        _check_contiguous((out, inp))
        self._all_to_all_p2p(out, inp, out_sizes, in_sizes)


_TLS = threading.local()
_SOLO = None
_GROUP = None
_LOCK = threading.Lock()


def register_thread_comm(rank: int, world: int, hub: ThreadHub) -> Comm:
    _TLS.comm = _ThreadComm(int(rank), int(world), hub)
    return _TLS.comm


def unregister_thread_comm() -> None:
    if hasattr(_TLS, "comm"):
        _TLS.comm.staging.release("unregister")
        del _TLS.comm


def _group_live() -> bool:
    try:
        return bool(dist.is_available() and dist.is_initialized())
    except RowpairRefused:  # Raised when torch is not installed, which means there is no process group.
        return False


def comm() -> Comm:
    """Return the calling rank's communicator."""
    global _SOLO, _GROUP
    c = getattr(_TLS, "comm", None)
    if c is not None:
        return c
    if _group_live() and int(dist.get_world_size()) > 1:
        g = _GROUP
        if g is None or g.world != int(dist.get_world_size()) or g.rank != int(dist.get_rank()):
            with _LOCK:
                g = _GROUP = _GroupComm()
        return g
    if _SOLO is None:
        with _LOCK:
            if _SOLO is None:
                _SOLO = Comm(0, 1)
    return _SOLO


get = comm


def init_from_env(
    backend: Optional[str] = None,
    timeout_s: float = 1800.0,
    device_index: Optional[int] = None,
    force_cpu: bool = False,
):
    """Initialize torch.distributed from the environment, using NCCL on CUDA and gloo otherwise.

    This sets the CUDA device before creating the group so that NCCL binds to it.
    """
    global _GROUP
    from .launch import ENV_NCCL_TIMEOUT, init_method, local_rank, rank as env_rank, world_size

    rank_ = env_rank()
    P = world_size()
    if os.environ.get(ENV_NCCL_TIMEOUT, "").strip():
        timeout_s = float(os.environ[ENV_NCCL_TIMEOUT])
    local = local_rank() if device_index is None else int(device_index)
    use_cuda = (not force_cpu) and backend != "gloo" and bool(torch.cuda.is_available())
    if backend is None:
        backend = "nccl" if use_cuda else "gloo"
    if use_cuda:
        n = int(torch.cuda.device_count())
        if local >= n:
            raise RowpairRefused(f"rank {rank_}: device index {local} is out of range, only {n} CUDA device(s) visible")
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
    else:
        device = torch.device("cpu")
    if P > 1 and not dist.is_initialized():
        import datetime

        kw = dict(
            backend=backend,
            timeout=datetime.timedelta(seconds=float(timeout_s)),
            rank=rank_,
            world_size=P,
            init_method=init_method(),
        )
        if backend == "nccl":
            try:
                dist.init_process_group(device_id=device, **kw)
            except TypeError:  # Older torch versions lack the `device_id` argument.
                dist.init_process_group(**kw)
        else:
            dist.init_process_group(**kw)
        with _LOCK:
            _GROUP = None
        arm_exit_guard()
        _register_leave_at_exit()  # At exit, a failed rank destroys the group with a timeout.
    return P, rank_, device


ABORT_TIMEOUT_S = 60.0  # Timeout in seconds for `destroy` on failure paths.
EXIT_GRACE_S = 90.0
EXIT_TEARDOWN_STUCK = 70  # Exit status when a failed rank's teardown hangs and no status was registered.
ENV_ABORT_TIMEOUT = "ROWPAIR_ABORT_TIMEOUT_S"
ENV_EXIT_GRACE = "ROWPAIR_EXIT_GRACE_S"
_EXIT = {"code": None, "failure": False, "armed": False, "leave_registered": False}


def exit_code(code: Optional[int]) -> None:
    """Register the status to use if a failed rank's exit must be forced."""
    if code is None:
        _EXIT["code"] = None
        return
    c = int(code) & 0xFF
    _EXIT["code"] = c if (c != 0 or int(code) == 0) else 1


def failure(flag: bool = True) -> None:
    """Mark this process as failed, so that its teardown has a timeout."""
    _EXIT["failure"] = bool(flag)


def _failure_known(in_caller: bool = True) -> bool:
    """Return whether this process is on a failure path."""
    if _EXIT["failure"] or _EXIT["code"] not in (None, 0):
        return True
    if _EXIT["code"] == 0:
        return False
    if in_caller:
        e = sys.exc_info()[1]
        if e is not None and not (isinstance(e, SystemExit) and e.code in (None, 0)):
            return True
    return getattr(sys, "last_exc", None) is not None or getattr(sys, "last_value", None) is not None


def _exit_status() -> int:
    return EXIT_TEARDOWN_STUCK if _EXIT["code"] is None else int(_EXIT["code"])


def rankleave_line(tag: str, rank: int, destroy_word: str, verdict: str, code) -> str:
    return f"[{tag}] RANKLEAVE rank={int(rank)} destroy={destroy_word} verdict={verdict} exit={code}"


def rankstuck_line(tag: str, rank: int, alive_s: float, code: int, reason: str) -> str:
    return f"[{tag}] RANKSTUCK rank={int(rank)} reason={reason} alive_s={float(alive_s):g} exit={int(code)}"


def _env_seconds(name: str, default: float) -> float:
    v = os.environ.get(name, "").strip()
    try:
        return float(v) if v else float(default)
    except ValueError:
        return float(default)


def _who():
    try:
        from .launch import _tag, rank as env_rank

        return _tag(), int(env_rank())
    except BaseException:  # noqa: BLE001
        try:
            return os.environ.get("ROWPAIR_TAG", "rowpair"), int(
                os.environ.get("RANK", os.environ.get("ROWPAIR_RANK", "0")) or 0
            )
        except BaseException:  # noqa: BLE001
            return "rowpair", 0


def _run_bounded(fn, bound_s: float, name: str):
    """Run `fn()` in a daemon thread, wait up to `bound_s`, and return `(finished, exc)`."""
    box = {}

    def call():
        try:
            fn()
        except BaseException as e:  # noqa: BLE001
            box["exc"] = e

    t = threading.Thread(target=call, name=name, daemon=True)
    try:
        t.start()
    except RuntimeError:  # Threads can't be started during interpreter shutdown, so run inline.
        call()
        return True, box.get("exc")
    t.join(max(0.0, float(bound_s)))
    return (not t.is_alive()), box.get("exc")


def _hard_exit(line: str) -> None:
    """Print `line` and end a failed process with `os._exit`.

    A normal shutdown is unsafe while the process group is still being destroyed.
    """
    from ...report import forced_exit

    code = _exit_status()
    try:
        e = sys.exc_info()[1]
        if e is not None and not isinstance(e, SystemExit):
            import traceback

            traceback.print_exception(type(e), e, e.__traceback__)
        sys.stderr.write(line + "\n")
        sys.stderr.flush()
    except BaseException:  # noqa: BLE001
        pass
    forced_exit(code)


def _leave_at_exit() -> None:
    if not _failure_known(in_caller=False):
        return
    try:
        destroy(failure=True)
    except Exception as e:  # noqa: BLE001
        tag, r = _who()
        sys.stderr.write(rankleave_line(tag, r, f"raised:{type(e).__name__}", "none", "-") + "\n")
        sys.stderr.flush()


def _register_leave_at_exit() -> bool:
    if _EXIT["leave_registered"]:
        return False
    import atexit

    atexit.register(_leave_at_exit)
    _EXIT["leave_registered"] = True
    return True


def arm_exit_guard(grace_s: Optional[float] = None) -> bool:
    """Start a watchdog that force-exits a failed process stuck after its main thread ends."""
    if _EXIT["armed"]:
        return False
    _EXIT["armed"] = True
    import faulthandler
    from ...report import forced_exit  # Import now, because the guard runs late in interpreter shutdown.

    grace = _env_seconds(ENV_EXIT_GRACE, EXIT_GRACE_S if grace_s is None else grace_s)
    if grace_s is None and not os.environ.get(ENV_EXIT_GRACE, "").strip():
        grace = max(grace, _env_seconds(ENV_ABORT_TIMEOUT, ABORT_TIMEOUT_S) + 15.0)
    main = threading.main_thread()

    def watch():
        main.join()
        t0 = time.monotonic()
        while time.monotonic() - t0 < grace:
            time.sleep(0.5)
        if not _failure_known(in_caller=False):
            return
        code = _exit_status()
        try:
            tag, r = _who()
            sys.stderr.write(rankstuck_line(tag, r, time.monotonic() - t0, code, "teardown_stuck") + "\n")
            sys.stderr.flush()
            faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        except BaseException:  # noqa: BLE001
            pass
        finally:
            forced_exit(code)

    try:
        threading.Thread(target=watch, name="rowpair-exit-guard", daemon=True).start()
    except RuntimeError:
        _EXIT["armed"] = False
        return False
    return True


def destroy(timeout_s: Optional[float] = None, failure: Optional[bool] = None) -> str:
    """Leave the default process group and return the outcome.

    On failure paths, the process exits if the teardown times out. Calling this while handling an
    exception counts as a failure, unless `failure=False` is passed or `exit_code(0)` was called.
    """
    global _GROUP
    if _GROUP is not None:
        _GROUP.staging.release("destroy")
    verdict = "none"
    if _group_live():
        failed = _failure_known() if failure is None else bool(failure)
        if not failed:
            # No timeout on success, since a rank may wait here while peers finish writing outputs.
            dist.destroy_process_group()
        else:
            bound = _env_seconds(ENV_ABORT_TIMEOUT, ABORT_TIMEOUT_S if timeout_s is None else timeout_s)
            done, exc = _run_bounded(dist.destroy_process_group, bound, "rowpair-destroy")
            if not done:
                tag, r = _who()
                _hard_exit(rankleave_line(tag, r, f"timeout:{bound:g}s", "abandoned", _exit_status()))
                with _LOCK:
                    _GROUP = None
                return "abandoned"
            if exc is not None:
                with _LOCK:
                    _GROUP = None
                raise exc
        verdict = "destroyed"
    with _LOCK:
        _GROUP = None
    return verdict


def is_dist() -> bool:
    return comm().world > 1


def barrier() -> None:
    comm().barrier()


def world() -> Tuple[int, int]:
    c = comm()
    if c.world > 1:
        return c.world, c.rank
    from .launch import rank as env_rank, world_size

    return world_size(), env_rank()


def allreduce_(t, op: str = "sum"):
    return comm().allreduce_(t, op)


def host_signal(key: str, value: str = "1") -> None:
    comm().host_signal(key, value)


def host_wait(key: str, timeout_s: float = HOST_WAIT_S) -> str:
    return comm().host_wait(key, timeout_s)


def row_parts(N: int, P: int, align: int = 1) -> List[Tuple[int, int]]:
    """Split N rows over P ranks into balanced ranges aligned to `align`."""
    N, P, align = int(N), int(P), max(1, int(align))
    n_chunks = -(-N // align)
    base, extra = divmod(n_chunks, P)
    parts, s = [], 0
    for r in range(P):
        k = base + (1 if r < extra else 0)
        e = min(N, s + k * align)
        parts.append((s, e))
        s = e
    return parts


class Layout(object):
    """Row partition of N pair rows over P ranks, as seen from `rank`."""

    def __init__(self, N: int, P: int, rank: int, B: int = ZBLOCK, align: Optional[int] = None):
        if not (
            int(N) >= 1
            and int(P) >= 1
            and 0 <= int(rank) < int(P)
            and int(B) >= 1
            and (align is None or int(align) >= 1)
        ):
            raise ValueError(
                f"Layout(N={N}, P={P}, rank={rank}, B={B}, align={align}): need N>=1, P>=1, 0<=rank<P, B>=1, align>=1"
            )
        self.N, self.P, self.rank = int(N), int(P), int(rank)
        self.align = None if align is None else int(align)
        if self.align is None:
            self.policy = "grid"
            self.B = int(B)
            self.nb = -(-self.N // self.B)
            self.bpr = -(-self.nb // self.P)
            self.Rmax = self.bpr * self.B
            self.bounds: List[Tuple[int, int]] = [
                (min(self.N, q * self.Rmax), min(self.N, (q + 1) * self.Rmax)) for q in range(self.P)
            ]
            self.replicated = self.N < self.P * self.B
            if self.replicated:
                self.bounds = [(0, self.N) for _ in range(self.P)]
                self.Rmax = self.N
        else:
            self.policy = "aligned"
            self.B = self.align
            self.nb = -(-self.N // self.B)
            self.bpr = -(-self.nb // self.P)
            self.bounds = row_parts(self.N, self.P, self.align)
            self.Rmax = max(q1 - q0 for q0, q1 in self.bounds)
            self.replicated = False
        self.r0, self.r1 = self.bounds[self.rank]
        self.R = self.r1 - self.r0
        self._starts = [q0 for q0, _ in self.bounds]

    @property
    def parts(self) -> List[Tuple[int, int]]:
        return self.bounds

    @property
    def n_loc(self) -> int:
        return self.R

    @property
    def n_max(self) -> int:
        return self.Rmax

    def rows_of(self, q: int) -> Tuple[int, int]:
        return self.bounds[int(q)]

    @property
    def padded_is_global(self) -> bool:
        return all(q0 == min(self.N, q * self.Rmax) for q, (q0, _) in enumerate(self.bounds)) and not self.replicated

    @classmethod
    def auto(
        cls,
        N: int,
        P: int,
        rank: int,
        candidates: Sequence[int] = B_CANDIDATES,
        chunk: Optional[int] = None,
        lever: str = "rowpair",
        align: Optional[int] = None,
    ) -> "Layout":
        """Return a layout with the first block size in `candidates` that shards over all ranks."""
        if align is not None:
            return cls.checked(N, P, rank, B=int(align), lever=lever, align=int(align))
        cands = [int(b) for b in candidates if chunk is None or int(b) % int(chunk) == 0]
        if not cands:
            raise RowpairRefused(
                f"Layout.auto: no block size in {tuple(candidates)} is a multiple of chunk={chunk}", lever
            )
        if int(P) == 1:
            return cls(N, 1, 0, cands[0])
        tried = []
        for B in cands:
            lay = cls(N, P, rank, B)
            if not lay.replicated and all(lay.nrows(q) > 0 for q in range(lay.P)):
                return lay
            tried.append(f"B={B}:{'replicated' if lay.replicated else 'empty_rank'}")
        raise RowpairRefused(
            f"N={int(N)} P={int(P)}: no valid row grid among {','.join(tried)} (choose a smaller n_gpu)", lever
        )

    @classmethod
    def checked(
        cls, N: int, P: int, rank: int, B: int = ZBLOCK, lever: str = "rowpair", align: Optional[int] = None
    ) -> "Layout":
        lay = cls(N, P, rank, B, align)
        if lay.P > 1:
            if lay.replicated:
                raise RowpairRefused(
                    f"N={lay.N} < P*B={lay.P}*{lay.B}: the row grid cannot shard (choose a smaller B or n_gpu)", lever
                )
            empty = [q for q in range(lay.P) if lay.nrows(q) == 0]
            if empty:
                raise RowpairRefused(
                    f"N={lay.N} P={lay.P} B={lay.B} align={lay.align}: ranks {empty} own zero rows (choose a smaller "
                    f"{'align' if lay.align else 'B'} or n_gpu)",
                    lever,
                )
        return lay

    def rows(self, q: Optional[int] = None) -> slice:
        q0, q1 = self.bounds[self.rank if q is None else q]
        return slice(q0, q1)

    def nrows(self, q: Optional[int] = None) -> int:
        q0, q1 = self.bounds[self.rank if q is None else q]
        return q1 - q0

    def chunks(self, chunk: int, q: Optional[int] = None) -> Iterator[Tuple[int, int]]:
        q0, q1 = self.bounds[self.rank if q is None else q]
        c = (q0 // chunk) * chunk
        while c < q1:
            c0, c1 = max(c, q0), min(c + chunk, q1)
            if c1 > c0:
                yield (c0, c1)
            c += chunk

    def local_blocks(self, rows_per_block: int, q: Optional[int] = None) -> Iterator[Tuple[int, int]]:
        R = self.nrows(q)
        i = 0
        rows_per_block = max(1, int(rows_per_block))
        while i < R:
            yield (i, min(R, i + rows_per_block))
            i += rows_per_block

    def owner(self, i: int) -> int:
        if self.replicated:
            return self.rank
        if self.policy == "grid":
            return min(self.P - 1, int(i) // self.Rmax)
        q = bisect.bisect_right(self._starts, int(i)) - 1
        while q + 1 < self.P and self.bounds[q][1] <= int(i):
            q += 1
        return max(0, q)

    def facts(self) -> dict:
        return {
            "N": self.N,
            "P": self.P,
            "rank": self.rank,
            "B": self.B,
            "align": self.align,
            "policy": self.policy,
            "r0": self.r0,
            "r1": self.r1,
            "R": self.R,
            "Rmax": self.Rmax,
        }

    def __repr__(self) -> str:
        return (
            f"Layout(N={self.N}, P={self.P}, rank={self.rank}, B={self.B}, align={self.align}, policy={self.policy}, "
            f"r0={self.r0}, r1={self.r1}, R={self.R}, Rmax={self.Rmax}, replicated={self.replicated})"
        )


def require_sharded(layout: "Layout", what: str, lever: str = "rowpair") -> "Layout":
    """Return `layout`, raising if it is not sharded across several ranks."""
    if layout.P == 1 or layout.replicated or not is_dist():
        raise RowpairRefused(
            f"{what}: requires n_gpu > 1 (P={layout.P} replicated={layout.replicated} "
            f"group={'yes' if is_dist() else 'no'})",
            lever,
        )
    return layout


def layout_here(
    N: int, B: int = ZBLOCK, checked: bool = True, lever: str = "rowpair", align: Optional[int] = None
) -> Layout:
    P, r = world() if is_dist() else (1, 0)
    return Layout.checked(N, P, r, B, lever, align) if checked else Layout(N, P, r, B, align)


def chunk_align() -> int:
    """Return the default row alignment from `ROWPAIR_CHUNK_ALIGN`, or 1."""
    return max(1, env_int("ROWPAIR_CHUNK_ALIGN", 1))


_CTX: Dict[tuple, Layout] = {}


def ctx(N: int, align: int = 1, lever: str = "rowpair") -> Layout:
    """Return this rank's cached Layout of `N` rows, split at multiples of `align`."""
    P, r = world() if is_dist() else (1, 0)
    k = (int(N), int(align), r, P)
    lay = _CTX.get(k)
    if lay is None:
        lay = _CTX[k] = Layout.checked(int(N), P, r, B=int(align), lever=lever, align=int(align))
    return lay


def default_ctx(N: int) -> Layout:
    return ctx(N, chunk_align())


def clear_layout_cache() -> None:
    _CTX.clear()


def zrows(z, i0: int, i1: int):
    return z.zrows(i0, i1) if hasattr(z, "zrows") else z[i0:i1]


def zwrite(z, i0: int, i1: int, x) -> None:
    if hasattr(z, "zwrite"):
        return z.zwrite(i0, i1, x)
    dst = z[i0:i1]
    if x.data_ptr() == dst.data_ptr() and x.shape == dst.shape and x.stride() == dst.stride():
        return None
    dst.copy_(x)
    return None


def zadd(z, i0: int, i1: int, delta) -> None:
    if hasattr(z, "zadd"):
        return z.zadd(i0, i1, delta)
    z[i0:i1] += delta
    return None


def zmeta(z):
    if hasattr(z, "zmeta"):
        return z.zmeta()
    return z.shape[0], z.shape[1], z.shape[2], z.dtype, z.device


def zlen(z) -> int:
    return int(z.shape[0]) if hasattr(z, "shape") else int(getattr(z, "R", None) or len(z))


def zclone(z):
    return z.clone()


def zalloc_like(z, dtype=None, rows: Optional[int] = None):
    shape = list(z.shape)
    if rows is not None:
        shape[0] = int(rows)
    return torch.empty(shape, dtype=dtype or z.dtype, device=z.device)


def zblocks(R: int, step: int = ZBLOCK) -> Iterator[Tuple[int, int]]:
    for i0 in range(0, int(R), int(step)):
        yield i0, min(int(R), i0 + int(step))


def _pad_rows(x, rows: int, dim: int = 0):
    n = x.shape[dim]
    if n == rows and x.is_contiguous():
        return x
    shape = list(x.shape)
    shape[dim] = rows
    buf = x.new_empty(shape)
    if n > 0:
        buf.narrow(dim, 0, n).copy_(x)
    if rows > n:
        buf.narrow(dim, n, rows - n).zero_()
    return buf


def require_schedule_dtype(t, dtype, device, what: str) -> None:
    """Raise unless a tensor to be sent has the expected dtype and device.

    Peers size their receive buffers by dtype, so a mismatch can hang the transfer.
    """
    bad_dtype = dtype is not None and t.dtype != dtype
    bad_device = device is not None and t.device != torch.device(device)
    if bad_dtype or bad_device:
        want_dev = torch.device(device) if device is not None else t.device
        raise RowpairRefused(f"{what} is {t.dtype} on {t.device}, expected {dtype if dtype is not None else t.dtype} on {want_dev}. proj must return the "
                             "dtype and device of z (with autocast, cast the projection to z.dtype).")


def _p2p_exchange(
    sends: Sequence[Tuple[object, int]], recvs: Sequence[Tuple[object, int]], what: str = "p2p_exchange"
) -> None:
    s = {int(d): t for t, d in sends}
    r = {int(q): t for t, q in recvs}
    if len(s) != len(sends) or len(r) != len(recvs):
        raise RowpairRefused("comm: _p2p_exchange takes at most one tensor per peer and direction")
    comm().p2p(s, r, what)


def _all_to_all_single(out, inp) -> None:
    comm().all_to_all_single(out, inp)


def all_gather_rows(x_shard, layout: Layout):
    """Gather a row shard `[R, ...]` into the full `[N, ...]` on every rank."""
    if layout.replicated or not is_dist() or layout.P == 1:
        return x_shard
    if int(x_shard.shape[0]) != layout.R:
        raise RowpairRefused(f"all_gather_rows: shard has {int(x_shard.shape[0])} rows, layout.R={layout.R}")
    rest = list(x_shard.shape[1:])
    c = comm()
    x_shard = x_shard.contiguous()
    if layout.padded_is_global:
        buf = _pad_rows(x_shard, layout.Rmax, 0)
        out = x_shard.new_empty([layout.P * layout.Rmax] + rest)
        c.all_gather_into(out, buf)
        return out[: layout.N]
    out = x_shard.new_empty([layout.N] + rest)
    for q, (q0, q1) in enumerate(layout.bounds):
        if q1 <= q0:
            continue
        reg = out[q0:q1]
        if q == layout.rank:
            reg.copy_(x_shard)
        c.bcast_(reg, src=q)
    return out


def gather_rows_to_rank0(x_shard, layout: Layout):
    """Gather row shards into the full `[N, ...]` tensor on rank 0, returning None elsewhere.

    Every rank must call it.
    """
    if layout.replicated or not is_dist() or layout.P == 1:
        return x_shard if layout.rank == 0 else None
    if not (x_shard.shape[0] == layout.R):
        raise RowpairRefused("rowpair.dist: check failed: x_shard.shape[0] == layout.R")
    return gather_cat_to_rank0(x_shard, [r1 - r0 for r0, r1 in layout.bounds])


def host_gather_cols(shape: Sequence[int], elem_bytes: int, block_bytes: int) -> int:
    shape = [int(s) for s in shape]
    if len(shape) < 2:
        return 0
    N, K = shape[0], shape[1]
    inner = 1
    for s in shape[2:]:
        inner *= s
    per_col = max(1, N * inner * int(elem_bytes))
    return max(1, min(K, int(block_bytes) // per_col))


def _host_out(x, full_shape, out, pin: bool, what: str):
    if out is None:
        return torch.empty(full_shape, dtype=x.dtype, device="cpu", pin_memory=bool(pin) and torch.cuda.is_available())
    if [int(s) for s in out.shape] != list(full_shape) or out.dtype != x.dtype or out.device.type != "cpu":
        raise RowpairRefused(
            f"rowpair.dist: {what}: out must be a host {list(full_shape)} {x.dtype} tensor; got {tuple(out.shape)} "
            f"{out.dtype} {out.device}"
        )
    return out


def _host_copy_blocks(x, *, block_bytes: int, out=None, pin: bool = True, what: str = "host_copy"):
    from .evidence import record_schedule

    shape = [int(s) for s in x.shape]
    out = _host_out(x, shape, out, pin, what)
    w = host_gather_cols(shape, x.element_size(), int(block_bytes))
    grouped = is_dist()
    if w == 0:
        if grouped:
            record_schedule(host_gather_cols=0, host_gather_blocks=1)
        out.copy_(x)
        return out
    K = shape[1]
    if grouped:
        record_schedule(host_gather_cols=int(w), host_gather_blocks=int((K + w - 1) // w))
    for c0 in range(0, K, w):
        c1 = min(K, c0 + w)
        out[:, c0:c1].copy_(x[:, c0:c1])
    return out


def gather_cat_to_rank0_host(piece, counts: Sequence[int], *, block_bytes: int = 64 << 20, out=None, pin: bool = True):
    """Concatenate per-rank rows into a host tensor on rank 0, by column blocks.

    Every rank must call it.
    """
    from .evidence import record_schedule

    P_, rank_ = world() if is_dist() else (1, 0)
    piece = piece.contiguous()
    shape = [int(s) for s in piece.shape]
    if P_ == 1:
        return _host_copy_blocks(piece, block_bytes=block_bytes, out=out, pin=pin, what="gather_cat_to_rank0_host")
    counts = [int(c) for c in counts]
    if len(counts) != P_ or shape[0] != counts[rank_]:
        raise RowpairRefused(
            f"rowpair.dist: gather_cat_to_rank0_host: piece rows {shape[0]} vs counts {counts} (P={P_}, rank={rank_})"
        )
    full_shape = [sum(counts)] + shape[1:]
    rank0 = rank_ == 0
    if rank0:
        out = _host_out(piece, full_shape, out, pin, "gather_cat_to_rank0_host")
    # Use the full shape so every rank gets the same block count.
    w = host_gather_cols(full_shape, piece.element_size(), int(block_bytes))
    if w == 0:
        full = gather_cat_to_rank0(piece, counts)
        record_schedule(host_gather_cols=0, host_gather_blocks=1)
        if rank0:
            out.copy_(full)
            return out
        return None
    K = shape[1]
    record_schedule(host_gather_cols=int(w), host_gather_blocks=int((K + w - 1) // w))
    for c0 in range(0, K, w):
        c1 = min(K, c0 + w)
        full = gather_cat_to_rank0(piece[:, c0:c1].contiguous(), counts)
        if rank0:
            out[:, c0:c1].copy_(full)
        del full
    return out if rank0 else None


def gather_rows_to_rank0_host(x_shard, layout: Layout, *, block_bytes: int = 64 << 20, out=None, pin: bool = True):
    """Gather a row-sharded tensor into host memory on rank 0."""
    shape = [int(s) for s in x_shard.shape]
    if layout.replicated or not is_dist() or layout.P == 1:
        if shape[0] != layout.N:
            raise RowpairRefused(
                f"rowpair.dist: gather_rows_to_rank0_host: whole tensor expected ({layout.facts()}), got "
                f"rows={shape[0]} != N={layout.N}"
            )
        if layout.rank != 0:
            return None
        return _host_copy_blocks(
            x_shard.contiguous(), block_bytes=block_bytes, out=out, pin=pin, what="gather_rows_to_rank0_host"
        )
    if shape[0] != layout.R:
        raise RowpairRefused(
            f"rowpair.dist: gather_rows_to_rank0_host: x_shard.shape[0]={shape[0]} != layout.R={layout.R}"
        )
    return gather_cat_to_rank0_host(
        x_shard, [r1 - r0 for r0, r1 in layout.bounds], block_bytes=block_bytes, out=out, pin=pin
    )


def gather_cat_to_rank0(piece, counts: Sequence[int], device=None):
    """Concatenate per-rank rows of varying length on rank 0, returning None elsewhere.

    Every rank must call it, including ranks with zero rows.
    """
    if device is not None:
        piece = piece.to(device)
    P, rank_ = world() if is_dist() else (1, 0)
    piece = piece.contiguous()
    if not (piece.shape[0] == counts[rank_]):
        raise RowpairRefused("rowpair.dist: check failed: " + repr(((piece.shape, counts, rank_))))
    if P == 1:
        return piece
    if len(counts) != P:
        raise RowpairRefused(f"rowpair.dist: gather_cat_to_rank0: len(counts)={len(counts)} != P={P}")
    maxc = max(int(c) for c in counts)
    rest = tuple(piece.shape[1:])
    if maxc == 0:
        return piece.new_empty((0,) + rest) if rank_ == 0 else None
    buf = _pad_rows(piece, maxc, 0).contiguous()
    c = comm()
    if rank_ == 0:
        slots = [piece.new_empty((maxc,) + rest) for _ in range(P)]
        c.gather(buf, slots, dst=0)
        total = int(sum(int(n) for n in counts))
        full = piece.new_empty((total,) + rest)
        o = 0
        for q in range(P):
            n = int(counts[q])
            if n > 0:
                full[o : o + n].copy_(slots[q][:n])
            o += n
        return full
    c.gather(buf, None, dst=0)
    return None


def alltoall_window(
    provider: Callable[[int, int], object],
    layout: Layout,
    off: int = 0,
    width: Optional[int] = None,
    *,
    C: int,
    dtype,
    device,
    out_layout: str = "rows",
    chunks: Optional[int] = None,
    out=None,
):
    """Transpose a window of a row-sharded `X[N, N, C]` across ranks, bit for bit.

    `provider(c0, c1)` must return this rank's block `X[r0:r1, c0:c1, :]`. This rank receives up to
    `width` columns of `X`, starting at `r0 + off`.
    """
    P, rank_, N = layout.P, layout.rank, layout.N
    if width is None:
        if not (off == 0):
            raise RowpairRefused("rowpair.dist: check failed: off == 0")
        width = layout.Rmax
    W = int(width)

    def win(q):
        q0, q1 = layout.bounds[q]
        return min(q1, q0 + off), min(q1, q0 + off + W)

    my_a, my_b = win(rank_)
    Wv = my_b - my_a
    if out is None:
        shape = {"rows": (Wv, N, C), "gemm_a": (C, Wv, N), "gemm_b": (C, N, Wv)}[out_layout]
        out = torch.empty(shape, dtype=dtype, device=device)

    def place(src_q: int, blk, c0: int, c1: int):
        j0, j1 = layout.bounds[src_q]
        if j1 <= j0 or Wv == 0:
            return
        if out_layout == "rows":
            out[:, j0:j1, c0:c1].copy_(blk.transpose(0, 1))
        elif out_layout == "gemm_a":
            out[c0:c1, :, j0:j1].copy_(blk.permute(2, 1, 0))
        else:
            out[c0:c1, j0:j1, :].copy_(blk.permute(2, 0, 1))

    if layout.replicated or not is_dist() or P == 1:
        if Wv > 0:
            place(rank_, provider(my_a, my_b), 0, C)
        return out

    blocks = []
    for d in range(P):
        a, b = win(d)
        blocks.append(provider(a, b) if b > a else None)
    nch = int(chunks if chunks is not None else env_int("ROWPAIR_A2A_CHUNKS", 4))
    nch = max(1, min(nch, C))
    cs = -(-C // nch)
    Rmax = layout.Rmax
    st = comm().staging
    site = st.enter("alltoall_window")
    for c0 in range(0, C, cs):
        c1 = min(C, c0 + cs)
        send = st.buffer(site, "send", (P, Rmax, W, c1 - c0), dtype, device).zero_()
        for d in range(P):
            blk = blocks[d]
            if blk is not None and blk.shape[0] > 0 and blk.shape[1] > 0:
                require_schedule_dtype(blk, dtype, send.device, "alltoall_window: the window producer's block")
                send[d, : blk.shape[0], : blk.shape[1], :].copy_(blk[..., c0:c1])
        recv = st.buffer(site, "recv", (P, Rmax, W, c1 - c0), dtype, device)
        _all_to_all_single(recv, send)
        del send
        for s in range(P):
            Rs = layout.nrows(s)
            if Rs > 0:
                place(s, recv[s, :Rs, :Wv, :], c0, c1)
        del recv
    st.exit(site)
    del blocks
    return out


def transpose_shards(
    z_shard, layout: Layout, chunks: Optional[int] = None, *, block_rows: Optional[int] = None, out=None
):
    """Return this rank's rows of the transposed pair tensor.

    `block_rows` limits memory use by exchanging that many output rows at a time.
    """
    R, N, C, dtype, device = zmeta(z_shard)
    if layout.replicated or not is_dist() or layout.P == 1:
        zt = zrows(z_shard, 0, R).transpose(0, 1).contiguous()
        if out is None:
            return zt
        zwrite(out, 0, zt.shape[0], zt)
        return out
    if not (R == layout.R and N == layout.N):
        raise RowpairRefused("rowpair.dist: check failed: " + repr((((R, N, C), repr(layout)))))
    if block_rows is None:
        block_rows = env_int("ROWPAIR_TRANSPOSE_BLOCK_ROWS", 0)
    rb = env_int("ROWPAIR_ZROWS_BLOCK", 128)  # Rows fetched per `zrows()` call.
    from .evidence import record_schedule

    record_schedule(
        a2a_chunks=int(chunks) if chunks else env_int("ROWPAIR_A2A_CHUNKS", 4), transpose_block_rows=int(block_rows)
    )

    def provider(c0, c1):
        if c1 <= c0:
            return torch.empty((R, 0, C), dtype=dtype, device=device)
        if not hasattr(z_shard, "zrows") and torch.is_tensor(z_shard):
            return z_shard[:, c0:c1, :]
        blk = torch.empty((R, c1 - c0, C), dtype=dtype, device=device)
        for i0 in range(0, R, rb):
            i1 = min(R, i0 + rb)
            blk[i0:i1].copy_(zrows(z_shard, i0, i1)[:, c0:c1, :])
        return blk

    if not block_rows or block_rows >= layout.Rmax:
        res = alltoall_window(
            provider, layout, 0, None, C=C, dtype=dtype, device=device, out_layout="rows", chunks=chunks
        )
        if out is None:
            return res
        zwrite(out, 0, res.shape[0], res)
        return out
    if out is None:
        out = torch.empty((R, N, C), dtype=dtype, device=device)
    for w0 in range(0, layout.Rmax, block_rows):  # Loop to `Rmax` so every rank runs the same collectives.
        w1 = min(layout.Rmax, w0 + block_rows)
        res = alltoall_window(
            provider, layout, w0, w1 - w0, C=C, dtype=dtype, device=device, out_layout="rows", chunks=chunks
        )
        if res.shape[0] > 0:
            zwrite(out, w0, w0 + res.shape[0], res)
        del res
    return out


def transpose_blocks(z_shard, layout: Layout, step: int = ZBLOCK):
    """Yield `(i0, i1, zT_blk)` for local row blocks of the transposed shard.

    Every rank must exhaust the generator, since it runs collectives.
    """
    P, R, N, r0 = layout.P, layout.R, layout.N, layout.r0
    if layout.replicated or not is_dist() or P == 1:
        full = zrows(z_shard, 0, R)
        for i0, i1 in zblocks(R, step):
            yield i0, i1, full[:, i0:i1].transpose(0, 1)
        return
    probe = zrows(z_shard, 0, min(1, R))
    C = tuple(probe.shape[2:])
    Cn = 1
    for c in C:
        Cn *= int(c)
    n_rounds = max(-(-layout.nrows(q) // step) for q in range(P))
    cm = comm()
    if not cm.has_all_to_all:
        mine = zrows(z_shard, 0, R)
        full = all_gather_rows(mine.contiguous(), layout)
        for i0, i1 in zblocks(R, step):
            yield i0, i1, full[:, r0 + i0 : r0 + i1].transpose(0, 1)
        return
    zr = zrows(z_shard, 0, R)

    def _blk(q, t):
        q0, q1 = layout.bounds[q]
        g0 = q0 + t * step
        g1 = min(q1, g0 + step)
        return g0, max(0, g1 - g0)

    for t in range(n_rounds):
        in_pieces, in_sizes, out_sizes = [], [], []
        _, my_b = _blk(layout.rank, t)
        for q in range(P):
            g0, b_q = _blk(q, t)
            if b_q > 0 and R > 0:
                in_pieces.append(zr[:, g0 : g0 + b_q].reshape(R * b_q, Cn))
            in_sizes.append(R * b_q)
            out_sizes.append(layout.nrows(q) * my_b)
        inp = torch.cat(in_pieces, 0) if in_pieces else probe.new_zeros((0, Cn))
        out = probe.new_empty((N * my_b, Cn))
        cm.all_to_all_single(out, inp.contiguous(), out_sizes=out_sizes, in_sizes=in_sizes)
        del inp, in_pieces
        if my_b > 0:
            i0 = t * step
            colblock = out.view((N, my_b) + C)
            yield i0, i0 + my_b, colblock.transpose(0, 1)
        del out


def ring_blocks(
    x_shard, layout: Layout, *, rows: Optional[Tuple[int, int]] = None, dim: int = 0
) -> Iterator[Tuple[int, object]]:
    """Yield `(q, x_q)` once for each rank's block as it passes around the ring.

    The generator must be exhausted on every rank. Finish reading `x_q` before calling next(), and
    don't modify it.
    """
    P, rank_ = layout.P, layout.rank
    dim = dim % x_shard.dim()
    if rows is None:
        unit = layout.Rmax
        valid = lambda q: layout.nrows(q)  # noqa: E731
    else:
        j0, RB = int(rows[0]), int(rows[1])
        unit = RB
        valid = lambda q: max(0, min(layout.nrows(q) - j0, RB))  # noqa: E731
    if layout.replicated or not is_dist() or P == 1:
        yield rank_, x_shard
        return
    if not (x_shard.shape[dim] == valid(rank_)):
        raise RowpairRefused("rowpair.dist: check failed: " + repr(((tuple(x_shard.shape), dim, valid(rank_), rows))))
    cm = comm()
    st = cm.staging
    site = st.enter("ring_blocks")
    try:
        pshape = list(x_shard.shape)
        pshape[dim] = unit
        # Copy this rank's rows into a padded buffer and zero the padding.
        own = st.buffer(site, "own", pshape, x_shard.dtype, x_shard.device)
        n = int(x_shard.shape[dim])
        if n > 0:
            own.narrow(dim, 0, n).copy_(x_shard)
        if unit > n:
            own.narrow(dim, n, unit - n).zero_()
        cur = own
        bufs = [st.buffer(site, "A", pshape, x_shard.dtype, x_shard.device), None]
        nxt_rank, prv_rank = (rank_ + 1) % P, (rank_ - 1) % P
        for t in range(P):
            q = (rank_ - t) % P
            h = None
            if t < P - 1:
                if bufs[t % 2] is None:
                    bufs[1] = own
                tgt = bufs[t % 2]
                if not (tgt.data_ptr() != cur.data_ptr()):
                    raise RowpairRefused("rowpair.dist: check failed: tgt.data_ptr() != cur.data_ptr()")
                h = cm.p2p_start({nxt_rank: cur}, {prv_rank: tgt}, "ring_blocks")
            yield q, cur.narrow(dim, 0, valid(q))
            if h is not None:
                h.wait()
                cur = bufs[t % 2]
    finally:
        st.exit(site)


def _int_view(t):
    t = t.detach().contiguous()
    if t.dtype == torch.bool:
        return t.to(torch.int64).reshape(-1)
    nb = t.element_size()
    if nb == 1:
        return t.view(torch.uint8).to(torch.int64).reshape(-1)
    if nb == 2:
        return t.view(torch.int16).to(torch.int64).reshape(-1)
    if nb == 4:
        return t.view(torch.int32).to(torch.int64).reshape(-1)
    return t.view(torch.int64).reshape(-1)


def _xor_fold(v) -> int:
    v = v.reshape(-1)
    while v.numel() > 1:
        n = v.numel()
        if n % 2:
            v = torch.cat([v, v.new_zeros(1)])
            n += 1
        v = torch.bitwise_xor(v[: n // 2], v[n // 2 :])
    return int(v.item()) if v.numel() else 0


CHECKSUM_BLOCK_ELEMS = 1 << 24
_MIX1 = -7046029254386353131
_MIX2 = -4658895280553007687


def _position_weights(i0: int, i1: int, device):
    """Return int64 weights for flat indices `[i0, i1)`.

    Nonlinear weights let the checksum distinguish tensors with the same row and column sums.
    """
    w = torch.arange(i0, i1, dtype=torch.int64, device=device)
    w.mul_(_MIX1)
    w.bitwise_xor_(w >> 29)
    w.mul_(_MIX2)
    w.bitwise_xor_(w >> 32)
    return w


def _position_weighted_sum(iv) -> int:
    n = int(iv.numel())
    acc = 0
    for i0 in range(0, n, CHECKSUM_BLOCK_ELEMS):
        i1 = min(n, i0 + CHECKSUM_BLOCK_ELEMS)
        w = _position_weights(i0, i1, iv.device)
        acc = (acc + int((iv[i0:i1] * w).sum().item())) & 0xFFFFFFFFFFFFFFFF
        del w
    return acc


def checksum(t) -> Tuple[int, int, int, int]:
    """Return `(numel, sum, xor-fold, position-weighted sum)` of a tensor's bits."""
    iv = _int_view(t)
    if iv.numel() == 0:
        return 0, 0, 0, 0
    return int(t.numel()), int(iv.sum().item()), _xor_fold(iv), _position_weighted_sum(iv)


def allreduce_checksum(t, name: str = "tensor", raise_on_mismatch: bool = True):
    """Raise if a replicated tensor differs across ranks, and return the checksums."""
    local = checksum(t)
    if not is_dist():
        return [local]
    allv = comm().allgather_obj(local)
    if raise_on_mismatch and not all(x == allv[0] for x in allv):
        raise RowpairRefused(f"replicated tensor {name!r} differs across ranks: checksums {allv}")
    return allv


def agreed_free_bytes(device=None) -> Optional[int]:
    """Return the minimum free GPU memory across ranks, in bytes.

    Every rank must call this. Using the minimum lets all ranks choose the same block sizes and so
    run matching collectives.
    """
    from ..budget import device_free_bytes

    free = device_free_bytes(device)
    if not is_dist():
        return free
    unbounded = 2**62
    c = comm()
    t = torch.tensor([unbounded if free is None else int(free)], dtype=torch.int64, device=c.device)
    c.allreduce_(t, "min")
    v = int(t.item())
    return None if v >= unbounded else v


def broadcast_obj(obj, src: int = 0):
    if not is_dist():
        return obj
    return comm().broadcast_obj(obj, src)

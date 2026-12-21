"""Chunked, threaded host post-processing for Borzoi variant scoring.

Untransform, strand transform and write_snp_len statistics run per column chunk on a thread pool.
Follows borzoi_sad.py:273-297, write_snp_len :408-523 and baskerville dataset.py untransform_preds /
untransform_preds1.

Each chunk's strand-transform multiply runs the same scipy kernel as upstream. With the sequence
length divisible by 16, each per-position transcendental runs on a buffer whose length is a multiple
of every vector width, so it never uses a scalar tail loop. Column sums are numpy's pairwise_sum
over the same n with the same data. Transcendental functions depend on the CPU, but results equal
upstream's on the same host.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

try:
    from . import writer as _writer
except ImportError:  # Fallback when loaded as a standalone module.
    import importlib.util as _ilu

    _spec = _ilu.spec_from_file_location(
        "kitlib_writer_v16", os.path.join(os.path.dirname(os.path.abspath(__file__)), "writer.py")
    )
    _writer = _ilu.module_from_spec(_spec)
    _spec.loader.exec_module(_writer)

PER_COLUMN_STATS = (
    "SAD", "SADlog", "logSAD", "sqrtSAD", "SAX", "D1", "logD1", "sqrtD1", "D2", "logD2", "sqrtD2", "JS", "logJS",
)


def cgroup_cpu_quota() -> dict:
    """Return the CPU quota from cgroup v2, cgroup v1, affinity or cpu_count."""
    n_host = os.cpu_count() or 1
    try:
        v = open("/sys/fs/cgroup/cpu.max").read().split()
        if v and v[0] != "max":
            return {"cpus": max(1, -(-int(v[0]) // int(v[1]))), "source": "cgroup v2 cpu.max", "cpu_count": n_host}
    except (OSError, ValueError, IndexError):
        pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        per = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0 and per > 0:
            return {"cpus": max(1, -(-q // per)), "source": "cgroup v1 cfs quota", "cpu_count": n_host}
    except (OSError, ValueError):
        pass
    try:
        return {"cpus": len(os.sched_getaffinity(0)), "source": "sched_getaffinity", "cpu_count": n_host}
    except (AttributeError, OSError):
        return {"cpus": n_host, "source": "os.cpu_count", "cpu_count": n_host}


TEMP_BUDGET_BYTES = 6 << 20  # Keeps temporaries under glibc's maximum mmap threshold to reduce page faults.


def deliverable_cores() -> dict:
    """Return usable cores: CPU affinity capped by the cgroup quota."""
    q = cgroup_cpu_quota()
    try:
        aff = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        aff = os.cpu_count() or 1
    return {
        "cores": max(1, min(aff, q["cpus"])),
        "affinity": aff,
        "quota": q["cpus"],
        "quota_source": q["source"],
        "cpu_count": q["cpu_count"],
    }


def pool_size(margin: int = 2, floor: int = 2) -> dict:
    """Size the thread pool to the usable core count minus `margin`."""
    d = deliverable_cores()
    reserved = d["quota_source"].startswith("cgroup") and d["affinity"] == d["quota"]
    # Other jobs may share the machine. A quota limits only CPU time, so it needs no margin.
    cores = d["cores"] if reserved else min(d["affinity"], d["quota"] + margin, 16)
    return {"threads": max(floor, cores - margin), **d}


def chunk_count(n_out: int, seq_len, threads: int, temp_budget_bytes: int = None) -> int:
    if not seq_len:
        return max(1, int(threads))
    if temp_budget_bytes is None:
        temp_budget_bytes = TEMP_BUDGET_BYTES
    w_max = max(32, int(temp_budget_bytes) // (8 * int(seq_len)))
    return max(int(threads), -(-int(n_out) // w_max))


def applies(options, sum_strand: bool, sum_length: bool) -> bool:
    """Return whether chunked post-processing supports these options."""
    stats = options.sad_stats if isinstance(options.sad_stats, (list, tuple)) else str(options.sad_stats).split(",")
    return bool(
        options.targets_file is not None and sum_strand and not sum_length and all(s in PER_COLUMN_STATS for s in stats)
    )


def edited(untransform) -> bool:
    """Return whether `untransform` differs from the pinned source.

    An edited untransform may mix tracks, so it must see all columns at once.
    """
    from . import forward, pinned

    if untransform is None or pinned.has_source(untransform):
        return False
    forward.lost("the untransform function has been edited")
    forward.routed(
        "post=one_thread — pipelined_chunked_post: the untransform function differs from the pinned version, so "
        "post-processing uses one thread"
    )
    return True


def report_fallback(stamp: dict) -> None:
    """Report any use of the original post-processing in runs not started by `borzoi-opt sad`."""
    from . import forward

    if stamp.get("post_applies") is False:
        forward.routed(
            "post=original:options — pipelined_chunked_post, post_writer: using the original "
            "post-processing. The parallel version needs a targets file (-t) with a strand_pair column, and only "
            "per-track statistics in --stats, not REF or ALT"
        )
    elif count := stamp.get("post", {}).get("n_fallback_stock_path"):
        forward.routed(
            f"post=original:shape — pipelined_chunked_post: {count} variants used the original post-processing, "
            "because their predictions have an unsupported shape"
        )


def chunk_plan(strand_transform, n_chunks: int) -> list:
    """Split output columns into chunks with contiguous input column ranges."""
    csr = strand_transform.tocsr()
    n_in, n_out = csr.shape
    col_of_row = np.full(n_in, -1, dtype=np.int64)
    for r in range(n_in):
        s, e = csr.indptr[r], csr.indptr[r + 1]
        if e - s != 1:
            raise ValueError(f"strand_transform row {r} has {e - s} entries (expected exactly 1)")
        col_of_row[r] = csr.indices[s]
    if np.any(np.diff(col_of_row) < 0):
        raise ValueError("cannot post-process in parallel: strand_transform does not keep the tracks in order")
    n_chunks = max(1, min(int(n_chunks), n_out))
    bounds = np.linspace(0, n_out, n_chunks + 1).astype(int)
    plan = []
    for c in range(n_chunks):
        lo, hi = int(bounds[c]), int(bounds[c + 1])
        if hi <= lo:
            continue
        rows = np.nonzero((col_of_row >= lo) & (col_of_row < hi))[0]
        ilo, ihi = int(rows[0]), int(rows[-1]) + 1
        if ihi - ilo != len(rows):
            raise ValueError("cannot post-process in parallel: the tracks in a chunk are not adjacent")
        plan.append((ilo, ihi, lo, hi))
    assert plan[0][0] == 0 and plan[-1][1] == n_in and plan[0][2] == 0 and plan[-1][3] == n_out
    return plan


class ChunkedPost:
    """Compute one variant's statistics in column chunks on a thread pool."""

    def __init__(
        self,
        targets_df,
        strand_transform,
        sad_stats,
        untransform,
        write_snp_len,
        threads: int,
        seq_len=None,
        whole: bool = False,
    ):
        self.targets_df = targets_df
        self.csr = strand_transform.tocsr()
        self.sad_stats = list(sad_stats)
        self.untransform = untransform
        self.write_snp_len = _writer.make_writer(write_snp_len)
        if os.environ.get("MODEL_OPT_VERBOSE") == "1":
            print("KIT_POST " + _writer.line(self.write_snp_len.stamp), flush=True)
        self.threads = int(threads)
        self.seq_len = seq_len
        if not self.csr.getnnz(axis=0).all():  # Columns with no track could leave a chunk empty.
            from . import forward

            forward.routed(
                "post=one_thread — pipelined_chunked_post: some output columns have no track, so post-processing "
                "uses one thread. Check that the identifiers of stranded targets end in + and -"
            )
            whole = True
        self.n_chunks = 1 if whole else chunk_count(self.csr.shape[1], seq_len, self.threads)
        self.plan = chunk_plan(self.csr, self.n_chunks)
        self.subs = [self.csr[ilo:ihi, lo:hi] for (ilo, ihi, lo, hi) in self.plan]
        self.tdf = [targets_df.iloc[ilo:ihi] for (ilo, ihi, lo, hi) in self.plan]
        self.pool = ThreadPoolExecutor(self.threads)
        self.t_worker = 0.0
        self._t_lock = __import__('threading').Lock()
        self.n_out = self.csr.shape[1]
        self.n_variants = 0
        self.n_fallback = 0

    def _chunk(self, c, ref_preds, alt_preds):
        _t0 = time.perf_counter()
        try:
            return self._chunk_body(c, ref_preds, alt_preds)
        finally:
            with self._t_lock:
                self.t_worker += time.perf_counter() - _t0

    def _chunk_body(self, c, ref_preds, alt_preds):
        ilo, ihi, lo, hi = self.plan[c]
        r = ref_preds[:, ilo:ihi]
        a = alt_preds[:, ilo:ihi]
        if self.untransform is not None:
            r = self.untransform(r, self.tdf[c])
            a = self.untransform(a, self.tdf[c])
        r = r * self.subs[c]
        a = a * self.subs[c]
        out = {s: np.empty((1, hi - lo), dtype="float16") for s in self.sad_stats}
        self.write_snp_len(r, a, out, 0, self.sad_stats)
        return c, out

    def write_variant(self, ref_preds, alt_preds, sad_out, si) -> bool:
        """Write one variant's statistics, or return False if its shape is unsupported."""
        L = ref_preds.shape[0]
        if (
            ref_preds.ndim != 2
            or alt_preds.shape != ref_preds.shape
            or L % 16 != 0
            or ref_preds.shape[1] != self.csr.shape[0]
        ):
            self.n_fallback += 1
            return False
        rows = {s: np.empty(self.n_out, dtype="float16") for s in self.sad_stats}
        for c, out in self.pool.map(lambda c: self._chunk(c, ref_preds, alt_preds), range(len(self.plan))):
            lo, hi = self.plan[c][2], self.plan[c][3]
            for s in self.sad_stats:
                rows[s][lo:hi] = out[s][0]
        for s in self.sad_stats:
            sad_out[s][si] = rows[s]
        self.n_variants += 1
        return True

    def submit(self, ref_preds, alt_preds, sad_out, si) -> bool:
        return self.write_variant(ref_preds, alt_preds, sad_out, si)

    def flush(self):
        return None

    @staticmethod
    def mmap_facts(seq_len, max_width, n_cols_in) -> dict:
        L = int(seq_len or 0)
        return {
            "glibc_mmap_threshold_rule": (
                "dynamic: 128 KiB initial, raised by frees up to DEFAULT_MMAP_THRESHOLD_MAX = 32 "
                "MiB (64-bit); no read API"
            ),
            "env_MALLOC_MMAP_THRESHOLD_": os.environ.get("MALLOC_MMAP_THRESHOLD_"),
            "env_MALLOC_ARENA_MAX": os.environ.get("MALLOC_ARENA_MAX"),
            "stock_temporary_bytes_f64": 8 * L * int(n_cols_in),
            "kit_max_chunk_temporary_bytes_f64": 8 * L * int(max_width),
            "kit_chunk_temporaries_under_32MiB": (8 * L * int(max_width)) <= (32 << 20),
            "stock_temporary_over_32MiB": (8 * L * int(n_cols_in)) > (32 << 20),
        }

    def stamp(self) -> dict:
        return {
            "kit_post": "column_chunked_threaded",
            "writer": self.write_snp_len.stamp,
            "threads": self.threads,
            "n_chunks": len(self.plan),
            "plan": self.plan,
            "worker_post_cpu_s": self.t_worker,
            "mmap": self.mmap_facts(self.seq_len, max(hi - lo for (_, _, lo, hi) in self.plan), self.csr.shape[0]),
            "seq_len": self.seq_len,
            "temp_budget_bytes": TEMP_BUDGET_BYTES,
            "max_chunk_width": max(hi - lo for (_, _, lo, hi) in self.plan),
            "stats": self.sad_stats,
            "untransform": getattr(self.untransform, "__name__", str(self.untransform)),
            "n_variants": self.n_variants,
            "n_fallback_stock_path": self.n_fallback,
            "host_pin_env": os.environ.get("NPY_DISABLE_CPU_FEATURES"),
        }


class PipelinedChunkedPost(ChunkedPost):
    """Post-process variant k on the pool while the forward pass for variant k+1 runs.

    HDF5 rows are written only from the main thread.
    """

    def __init__(
        self,
        targets_df,
        strand_transform,
        sad_stats,
        untransform,
        write_snp_len,
        threads: int,
        seq_len=None,
        max_in_flight: int = 1,
        whole: bool = False,
    ):
        super().__init__(
            targets_df, strand_transform, sad_stats, untransform, write_snp_len, threads, seq_len=seq_len, whole=whole
        )
        self.max_in_flight = max(1, int(max_in_flight))
        self.pending = []
        self.t_wait = 0.0

    def _write(self, si, sad_out, futs):
        rows = {s: np.empty(self.n_out, dtype="float16") for s in self.sad_stats}
        for f in futs:
            c, out = f.result()
            lo, hi = self.plan[c][2], self.plan[c][3]
            for s in self.sad_stats:
                rows[s][lo:hi] = out[s][0]
        for s in self.sad_stats:
            sad_out[s][si] = rows[s]
        self.n_variants += 1

    def _drain(self, keep: int):
        while len(self.pending) > keep:
            si, sad_out, futs = self.pending.pop(0)
            t0 = time.perf_counter()
            self._write(si, sad_out, futs)
            self.t_wait += time.perf_counter() - t0

    def submit(self, ref_preds, alt_preds, sad_out, si) -> bool:
        """Queue post-processing for a variant, or return False if its shape is unsupported."""
        L = ref_preds.shape[0]
        if (
            ref_preds.ndim != 2
            or alt_preds.shape != ref_preds.shape
            or L % 16 != 0
            or ref_preds.shape[1] != self.csr.shape[0]
        ):
            self.n_fallback += 1
            return False
        self._drain(keep=self.max_in_flight - 1)
        futs = [self.pool.submit(self._chunk, c, ref_preds, alt_preds) for c in range(len(self.plan))]
        self.pending.append((si, sad_out, futs))
        return True

    def flush(self):
        self._drain(keep=0)

    def stamp(self) -> dict:
        d = super().stamp()
        d.update(
            {
                "kit_post": "column_chunked_threaded_pipelined",
                "max_in_flight": self.max_in_flight,
                "pending_at_stamp": len(self.pending),
                "main_thread_wait_s": self.t_wait,
            }
        )
        return d

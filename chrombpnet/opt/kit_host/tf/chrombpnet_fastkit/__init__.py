"""Host-side optimizations for ChromBPNet `pred_bw` (chrombpnet 1.0.1, TF 2.8.0).

The forward pass runs upstream's Keras model unless a forward callable is given. The package one-hot
encodes windows with upstream's get_seq window rule, and writes bigWigs with the sort order and
overlap rule of bigwig_helper.write_bigwig. Featurization, inference and writing can run
concurrently.
"""

import os, json, hashlib, sys, time, json, hashlib, threading, multiprocessing as mp

# On an uncaught exception, registered writers are stopped, partial outputs deleted, and the process
# exits with status 1.
_LIVE_WRITERS = []
_PARTIAL_OUTPUTS = []
ABORT_SENTINEL = "__chrombpnet_fastkit_abort__"  # Tells the writer to stop and delete its partial file.
_FINAL_OUTPUTS_NEW = []


def _register_partial(final_path, partial=None):
    """Register a writer's outputs for deletion on an uncaught exception.

    The final path is registered only if this job would create it.
    """
    _PARTIAL_OUTPUTS.append(partial or final_path + ".partial")
    if not os.path.exists(final_path):
        _FINAL_OUTPUTS_NEW.append(final_path)


_FAIL_FAST = {"installed": False, "orig": None}


def _release_writers(reason):
    n = 0
    for q, wp in list(_LIVE_WRITERS):
        try:
            q.put(ABORT_SENTINEL)  # Never send None here, as it makes the writer publish its partial file.
        except Exception:
            pass
        try:
            if hasattr(wp, "join"):
                wp.join(5)
            if getattr(wp, "is_alive", lambda: False)() and hasattr(wp, "terminate"):
                wp.terminate()
                wp.join(5)
        except Exception:
            pass
        n += 1
    for p in list(_PARTIAL_OUTPUTS) + list(_FINAL_OUTPUTS_NEW):
        try:
            if os.path.exists(p):
                os.unlink(p)
        except Exception:
            pass
    _PARTIAL_OUTPUTS.clear()
    _FINAL_OUTPUTS_NEW.clear()
    _LIVE_WRITERS.clear()
    return n


def _install_fail_fast():
    if _FAIL_FAST["installed"]:
        return
    _FAIL_FAST["orig"] = sys.excepthook

    def hook(exc_type, exc, tb):
        n = _release_writers("uncaught " + exc_type.__name__)
        try:
            (_FAIL_FAST["orig"] or sys.__excepthook__)(exc_type, exc, tb)
        except Exception:
            pass
        print(
            "[chrombpnet_fastkit] ERROR: %s: %s (stopped %d bigWig writer(s))" % (exc_type.__name__, str(exc)[:200], n),
            file=sys.stderr,
            flush=True,
        )
        try:
            sys.stdout.flush()
        except Exception:
            pass
        os._exit(1)

    sys.excepthook = hook
    _FAIL_FAST["installed"] = True


import numpy as np, pandas as pd
from ._oom import is_oom


def softmax(x, temp=1):  # Follows chrombpnet.evaluation.make_bigwigs.predict_to_bigwig.softmax, verbatim.
    norm_x = x - np.mean(x, axis=1, keepdims=True)
    return np.exp(temp * norm_x) / np.sum(np.exp(temp * norm_x), axis=1, keepdims=True)


__version__ = "0.12.73+ho2"
KIT_LEVERS = [
    "L2_memmap_lut_featurise", "L1_numpy_bigwig_writer", "L3_batch", "L4_tf_function_forward",
    "L7_sorted_overlapped_writer", "L10_numpy_bigwig_backend", "L8_maxzooms", "L9_pad_to_batch",
    "F2_native_dilated_conv", "L7c_featurise_prefetch",
]
NARROWPEAK_SCHEMA = ["chr", "start", "end", "1", "2", "3", "4", "5", "6", "summit"]


class UnusableRegions(ValueError):
    """Raised before any output is written."""


def warn(text):
    print(f"[chrombpnet-opt] WARNING: {text}", file=sys.stderr, flush=True)


def md5_array(a):
    return hashlib.md5(np.ascontiguousarray(a).tobytes()).hexdigest()


INDEX_MEMBERS = ("index",)
MARKER_PREFIX = ".chrombpnet_fastkit_cache_installed_"


def cache_content_witness(cache_dir, members):
    """Compare the SHA-256 hashes of files under `cache_dir` with those in `members`."""
    if not cache_dir or not os.path.isdir(cache_dir):
        return {"witness": "content", "verdict": "n/a (no cache dir)", "rewritten": None, "new": None, "missing": None}
    now = {}
    markers = 0
    index_rewritten = []
    for r, _, fs in os.walk(cache_dir):
        for f in fs:
            if f.startswith(MARKER_PREFIX):
                markers += 1
                continue
            try:
                p = os.path.join(r, f)
                now[os.path.relpath(p, cache_dir)] = hashlib.sha256(open(p, "rb").read()).hexdigest()
            except OSError: pass  # Another process may delete its temporary file while we walk the cache.
    members = members or {}
    rewritten = sorted(k for k in now if k in members and now[k] != members[k])
    new = sorted(k for k in now if k not in members)
    missing = sorted(k for k in members if k not in now)
    # Do not count changes to files named `index`.
    index_rewritten = [k for k in rewritten if os.path.basename(k) in INDEX_MEMBERS]
    rewritten = [k for k in rewritten if k not in index_rewritten]
    verdict = (
        "HIT"
        if (members and not rewritten and not new)
        else (
            "MISS (%d rewritten, %d new, %d missing of %d shipped)"
            % (len(rewritten), len(new), len(missing), len(members))
            if members
            else "MISS (no list of expected files; %d files in the folder)" % len(now)
        )
    )
    return {
        "witness": "content",
        "verdict": verdict,
        "rewritten": rewritten[:20],
        "new": new[:20],
        "missing": missing[:20],
        "entries_now": len(now),
        "shipped": len(members),
        "markers": markers,
        "index_rewritten": index_rewritten[:5],
    }


_LUT = np.full(256, 4, dtype=np.uint8)
for _ch, _v in (("A", 0), ("C", 1), ("G", 2), ("T", 3)):
    _LUT[ord(_ch)] = _v
    _LUT[ord(_ch.lower())] = _v
_EYE = np.identity(5, dtype=np.int8)[:, :4]


class Genome:
    """Random access to a FASTA file through its .fai index and a memmap."""

    def __init__(self, fasta):
        if not os.path.exists(fasta + ".fai"):
            raise FileNotFoundError(f"{fasta}.fai is missing. Create it with pyfaidx.Faidx(fasta).")
        self.fai = pd.read_csv(
            fasta + ".fai",
            sep="\t",
            header=None,
            names=["name", "length", "offset", "linebases", "linewidth"],
            usecols=[0, 1, 2, 3, 4],
        ).set_index("name")
        self.mm = np.memmap(fasta, dtype=np.uint8, mode="r")
        if bytes(self.mm[:2]) == b"\x1f\x8b":
            raise ValueError(
                f"{fasta} is compressed, and only plain FASTA is supported. Unpack it with gunzip, then run again."
            )

    def windows_ok(self, chroms, starts, width):
        ok = np.zeros(len(chroms), dtype=bool)
        for chrom in pd.unique(chroms):
            sel = np.where(chroms == chrom)[0]
            if chrom not in self.fai.index:
                if not isinstance(chrom, str):
                    raise UnusableRegions(
                        f"A chromosome in the regions file was read as the number {chrom}. "
                        "Check that the file has exactly 10 columns, and use names such as chr1 in every input."
                    )
                raise UnusableRegions(
                    f"The chromosome {chrom!r} in the regions file is not in the FASTA. Remove its "
                    "regions or use the matching FASTA."
                )
            L = int(self.fai.loc[chrom, "length"])
            st = starts[sel]
            ok[sel] = (st >= 0) & (st + width <= L)
        return ok

    def one_hot(self, chroms, starts, width):
        """Return int8 one-hot [n, width, 4], byte-identical to upstream's dna_to_one_hot."""
        out = np.empty((len(chroms), width, 4), dtype=np.int8)
        ar = np.arange(width, dtype=np.int64)
        for chrom in pd.unique(chroms):
            sel = np.where(chroms == chrom)[0]
            off, lb, lw = (int(self.fai.loc[chrom, c]) for c in ("offset", "linebases", "linewidth"))
            pos = starts[sel][:, None] + ar[None, :]
            bases = self.mm[off + (pos // lb) * lw + (pos % lb)]
            if ((bases == ord("\n")) | (bases == ord("\r"))).any():
                raise ValueError(
                    f"The lines of {chrom} in the FASTA do not match its index. Delete the .fai file, then run again."
                )
            out[sel] = _EYE[_LUT[bases]]
        return out


def featurize(regions_df, fasta, inputlen):
    """One-hot encode region windows as upstream's get_seq does.

    Windows outside the chromosome are dropped. Returns (one_hot, used): int8
    [used.sum(), inputlen, 4] and a mask over regions_df rows.
    """
    g = Genome(fasta)
    centers = (regions_df["start"].values + regions_df["summit"].values).astype(np.int64)
    starts = centers - inputlen // 2
    chroms = regions_df["chr"].values
    used = g.windows_ok(chroms, starts, inputlen)
    return g.one_hot(chroms[used], starts[used], inputlen), used


def read_chrom_sizes(fname):
    with open(fname) as f:
        gs = [x.strip().split("\t") for x in f]
    return [(x[0], int(x[1])) for x in gs if len(x) == 2]


def _write_regions(bw, regions, prof, i0, state, N, entries=None):
    """Write sorted regions with the overlap rule of bigwig_helper.write_bigwig.

    Overlapping regions are split at the midpoint of their summits.
    """
    cur_chr, cur_end = state
    for k in range(prof.shape[0]):
        i = i0 + k
        i_chr, i_start, i_end, i_mid = regions[i]
        if i_chr != cur_chr:
            cur_chr, cur_end = i_chr, 0
        if cur_end < i_start:
            cur_end = i_start
        next_end = i_end
        if i + 1 != N:
            next_chr, next_start, _, next_mid = regions[i + 1]
            if next_chr == i_chr and next_start < i_end:
                next_end = (i_mid + next_mid) // 2
        vals = prof[k][cur_end - i_start : next_end - i_start]
        if entries is not None:
            entries.append(vals)
        if len(vals):
            bw.addEntries(i_chr, int(cur_end), values=vals, span=1, step=1)
        cur_end = next_end
    return (cur_chr, cur_end)


def _regions_arrays(regions):
    chr_ids = {}
    cid = np.fromiter((chr_ids.setdefault(r[0], len(chr_ids)) for r in regions), dtype=np.int64, count=len(regions))
    st = np.fromiter((r[1] for r in regions), dtype=np.int64, count=len(regions))
    en = np.fromiter((r[2] for r in regions), dtype=np.int64, count=len(regions))
    md = np.fromiter((r[3] for r in regions), dtype=np.int64, count=len(regions))
    names = [None] * len(chr_ids)
    for k, v in chr_ids.items():
        names[v] = k
    return {"cid": cid, "start": st, "end": en, "mid": md, "names": names}


def _write_regions_vec(bw, R, regions, prof, i0, state, N, entries=None):
    """Vectorized _write_regions with the same output, one write per chromosome segment."""
    n = prof.shape[0]
    L = prof.shape[1]
    i1 = i0 + n
    cid = R["cid"][i0:i1]
    st = R["start"][i0:i1]
    en = R["end"][i0:i1]
    md = R["mid"][i0:i1]
    nxt_end = en.copy()
    if i1 < N:
        ncid = R["cid"][i0 + 1 : i1 + 1]
        nst = R["start"][i0 + 1 : i1 + 1]
        nmd = R["mid"][i0 + 1 : i1 + 1]
    else:
        ncid = np.append(R["cid"][i0 + 1 : i1], -1)
        nst = np.append(R["start"][i0 + 1 : i1], 0)
        nmd = np.append(R["mid"][i0 + 1 : i1], 0)
    ov = (ncid == cid) & (nst < en)
    nxt_end[ov] = (md[ov] + nmd[ov]) // 2
    cur_chr, cur_end = state
    prev_end = np.concatenate(([cur_end if (n and R["names"][cid[0]] == cur_chr) else 0], nxt_end[:-1]))
    same_prev = np.concatenate(([n > 0 and R["names"][cid[0]] == cur_chr], cid[1:] == cid[:-1]))
    prev_end = np.where(same_prev, prev_end, 0)
    cur = np.maximum(prev_end, st)
    lo = cur - st
    hi = nxt_end - st
    lo = np.minimum(np.maximum(lo, 0), L)
    hi = np.minimum(np.maximum(hi, lo), L)
    cnt = hi - lo
    if entries is not None:
        for k in range(n):
            entries.append(prof[k][lo[k] : hi[k]])
    col = np.arange(L)
    mask = (col[None, :] >= lo[:, None]) & (col[None, :] < hi[:, None])
    vals = prof[mask]
    starts = np.repeat(cur, cnt) + (np.arange(int(cnt.sum()), dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    row_cid = np.repeat(cid, cnt)
    if len(vals):
        bounds = np.flatnonzero(np.diff(row_cid) != 0) + 1
        segs = np.split(np.arange(len(vals)), bounds)
        for seg in segs:
            if len(seg) == 0:
                continue
            a, b = int(seg[0]), int(seg[-1]) + 1
            bw.w.add_intervals(R["names"][int(row_cid[a])], starts[a:b], starts[a:b] + 1, vals[a:b])
    return (R["names"][int(cid[-1])], int(nxt_end[-1])) if n else state


class _NumpyBW:
    """Wrap NumpyBigWig in a pyBigWig-style interface, using upstream's file layout by default."""

    def __init__(self, gs, max_zooms, layout="stock", compress_workers=3):
        from .bigwig_numpy import NumpyBigWig

        self.w = NumpyBigWig(gs, max_zooms, compress_workers=compress_workers)
        self.layout = layout

    def addEntries(self, chrom, start, values, span=1, step=1):
        assert span == 1 and step == 1
        if self.layout == "stock":
            n = len(values)
            self.w.add_intervals(chrom, np.arange(start, start + n), np.arange(start + 1, start + n + 1), values)
        else:
            self.w.add_entries(chrom, start, values)


def _writer_proc(
    q, bw_path, gs, regions, max_zooms, N, statfile, backend="numpy", layout="stock", stats_file=None, partial=None
):
    """Write bigWig chunks from `q` to a .partial file and rename it on success.

    None ends the stream. ABORT_SENTINEL closes without renaming and deletes the partial.
    """
    t_zoom = 0.0
    t_ready = time.time()

    def _proc_witness():
        try:
            st = open("/proc/self/stat").read().split(")")[-1].split()
            status = open("/proc/self/status").read()
            g = lambda k: int(status.split(k + ":")[1].split()[0]) if (k + ":") in status else None
            return {
                "minflt": int(st[7]),
                "majflt": int(st[9]),
                "vm_rss_kb": g("VmRSS"),
                "vm_size_kb": g("VmSize"),
                "vm_hwm_kb": g("VmHWM"),
                "threads": g("Threads"),
                "pid": os.getpid(),
                "ppid": os.getppid(),
            }
        except Exception as e:
            return {"error": repr(e)[:80]}

    partial = partial or bw_path + ".partial"
    w_start = _proc_witness()
    if backend == "numpy":
        from .hostres import effective_cpus, cgroup_cpu_quota

        _cq = cgroup_cpu_quota()
        eff = effective_cpus()
        cw_rec = {
            "value": int(min(max(1, eff - 2), 8)),
            "rule": "min(max(1, quota - 2), 8)",
            "quota": eff,
            "quota_source": ("cgroup quota" if _cq else "CPU affinity or CPU count"),
        }
        bw = _NumpyBW(gs, max_zooms, layout=layout, compress_workers=cw_rec["value"])
    else:
        import pyBigWig

        _bw = pyBigWig.open(partial, "w")
        _bw.addHeader(gs, maxZooms=max_zooms)

        class _PyBW:
            def __init__(self, b):
                self.b = b

            def addEntries(self, chrom, start, values, span=1, step=1):
                n = len(values)
                if layout == "stock":
                    self.b.addEntries(
                        [chrom] * n,
                        list(range(start, start + n)),
                        ends=list(range(start + 1, start + n + 1)),
                        values=values,
                    )
                else:
                    self.b.addEntries(chrom, start, values=values, span=1, step=1)

            def close(self):
                self.b.close()

        bw = _PyBW(_bw)
    _VEC = backend == "numpy" and layout == "stock"
    R_arr = _regions_arrays(regions) if _VEC else None
    state = ("", 0)
    nreg = 0
    t_write = 0.0
    entries = [] if stats_file else None
    while True:
        item = q.get()
        if item is None:
            break
        if isinstance(item, str) and item == ABORT_SENTINEL:
            try:
                if backend == "numpy":
                    bw.w.close(partial)
                else:
                    bw.close()
            except Exception:
                pass
            try:
                os.unlink(partial)
            except Exception:
                pass
            return
        i0, prof = item
        tw = time.time()
        if _VEC:
            state = _write_regions_vec(bw, R_arr, regions, prof, i0, state, N, entries)
        else:
            state = _write_regions(bw, regions, prof, i0, state, N, entries)
        nreg += prof.shape[0]
        t_write += time.time() - tw
        if backend == "numpy":
            tz = time.time()
            bw.w.feed_zooms()
            t_zoom += time.time() - tz
    tc = time.time()
    if backend == "numpy":
        bw.w.close(partial)
    else:
        bw.close()
    os.replace(partial, bw_path)
    if stats_file:  # Write the stats file as in bigwig_helper.write_bigwig's stats block.
        all_entries = np.hstack(entries)
        from .jobwall_post import write_stats_fast

        write_stats_fast(all_entries, stats_file)
    json.dump(
        {
            "regions": nreg,
            "t_write": t_write,
            "t_zoom": t_zoom,
            "t_close": time.time() - tc,
            "backend": backend,
            "layout": layout,
            "stats_file": stats_file,
            "writer_vec": bool(_VEC),
            "t_ready_epoch": t_ready,
            "witness_at_start": w_start,
            "witness_at_close": _proc_witness(),
            "compress_workers": (cw_rec if backend == "numpy" else None),
        },
        open(statfile, "w"),
    )


def write_bigwig(
    profile, regions_df_used, chrom_sizes, bw_path, outputlen=1000, max_zooms=10, backend="numpy", layout="stock"
):
    """Write a bigWig from `profile`, whose rows match those of `regions_df_used`."""
    gs = read_chrom_sizes(chrom_sizes)
    chr_to_idx = {x[0]: i for i, x in enumerate(gs)}
    centers = (regions_df_used["start"].values + regions_df_used["summit"].values).astype(np.int64)
    key_chr = np.array([chr_to_idx.get(c, 10**6) for c in regions_df_used["chr"].values])
    order = np.lexsort((centers, key_chr))
    regions = [
        (
            regions_df_used["chr"].values[i],
            int(centers[i] - outputlen // 2),
            int(centers[i] + outputlen // 2),
            int(centers[i]),
        )
        for i in order
    ]
    P = np.ascontiguousarray(profile[order], dtype=np.float32)
    if backend == "numpy":
        bw = _NumpyBW(gs, max_zooms, layout=layout)
        _write_regions(bw, regions, P, 0, ("", 0), len(regions))
        bw.w.feed_zooms()
        bw.w.close(bw_path)
    else:
        import pyBigWig

        class _StockCalls:  # With the `stock` layout, calls addEntries as bigwig_helper.write_bigwig does.
            def __init__(self, bw):
                self.bw = bw

            def addEntries(self, chrom, start, values, span=1, step=1):
                n = len(values)
                if layout == "stock":
                    self.bw.addEntries(
                        [chrom] * n,
                        list(range(start, start + n)),
                        ends=list(range(start + 1, start + n + 1)),
                        values=values,
                    )
                else:
                    self.bw.addEntries(chrom, start, values=values, span=1, step=1)

        bw = pyBigWig.open(bw_path, "w")
        bw.addHeader(gs, maxZooms=max_zooms)
        _write_regions(_StockCalls(bw), regions, P, 0, ("", 0), len(regions))
        bw.close()


def write_bigwig_with_stats(data, regions, gs, bw_path, max_zooms=10, stats_file=None):
    """Write a bigWig and stats file as in bigwig_helper.write_bigwig, using the numpy writer.

    `regions` and `data` [n, outputlen] are both in regions-file order.
    """
    chr_to_idx = {x[0]: i for i, x in enumerate(gs)}
    order = sorted(range(len(regions)), key=lambda x: (chr_to_idx[regions[x][0]], regions[x][1]))
    regs = [regions[i] for i in order]
    P = np.ascontiguousarray(np.asarray(data, dtype=np.float32)[order])
    bw = _NumpyBW(gs, max_zooms, layout="stock")
    entries = [] if stats_file else None
    _write_regions(bw, regs, P, 0, ("", 0), len(regs), entries)
    bw.w.feed_zooms()
    bw.w.close(bw_path)
    if stats_file:
        all_entries = np.hstack(entries)
        with open(stats_file, 'w') as f:
            f.write("Min\t{:.6f}\n".format(np.min(all_entries)))
            f.write(".1%\t{:.6f}\n".format(np.quantile(all_entries, 0.001)))
            f.write("1%\t{:.6f}\n".format(np.quantile(all_entries, 0.01)))
            f.write("50%\t{:.6f}\n".format(np.quantile(all_entries, 0.5)))
            f.write("99%\t{:.6f}\n".format(np.quantile(all_entries, 0.99)))
            f.write("99.9%\t{:.6f}\n".format(np.quantile(all_entries, 0.999)))
            f.write("99.95%\t{:.6f}\n".format(np.quantile(all_entries, 0.9995)))
            f.write("99.99%\t{:.6f}\n".format(np.quantile(all_entries, 0.9999)))
            f.write("Max\t{:.6f}\n".format(np.max(all_entries)))


def install_native_dilation():
    """Patch Keras Conv so dilated Conv1D uses tf.nn.conv2d's native dilation.

    Call before the model is loaded. Idempotent.
    """
    import tensorflow as tf

    try:
        from keras.layers.convolutional import Conv as _KConv
    except Exception:
        from keras.src.layers.convolutional.base_conv import Conv as _KConv
    if getattr(_KConv, "_fastkit_native_dilation", False):
        return _KConv.__module__
    _orig = _KConv.convolution_op

    def _native_conv_op(self, inputs, kernel):
        if (
            self.rank == 1
            and self.dilation_rate[0] > 1
            and tuple(self.strides) == (1,)
            and self.data_format == "channels_last"
        ):
            d = int(self.dilation_rate[0])
            y = tf.nn.conv2d(
                tf.expand_dims(inputs, 1),
                tf.expand_dims(kernel, 0),
                strides=[1, 1, 1, 1],
                padding=self.padding.upper(),
                dilations=[1, 1, d, 1],
            )
            return tf.squeeze(y, 1)
        return _orig(self, inputs, kernel)

    _KConv.convolution_op = _native_conv_op
    _KConv._fastkit_native_dilation = True
    _KConv._fastkit_orig_convolution_op = _orig
    return _KConv.__module__


def uninstall_native_dilation():
    try:
        from keras.layers.convolutional import Conv as _KConv
    except Exception:
        try:
            from keras.src.layers.convolutional.base_conv import Conv as _KConv
        except Exception:
            return False
    if getattr(_KConv, "_fastkit_native_dilation", False) and hasattr(_KConv, "_fastkit_orig_convolution_op"):
        _KConv.convolution_op = _KConv._fastkit_orig_convolution_op
        _KConv._fastkit_native_dilation = False
        return True
    return False


def stock_tail_plan(N, batch, chunk, pos_in_file_order):
    """Split sorted row indices into upstream's final partial batch and chunks of full batches."""
    assert chunk % batch == 0, (chunk, batch)
    r = int(N % batch)
    tail_sorted = np.sort(np.asarray(pos_in_file_order[N - r :], dtype=np.int64)) if r else np.zeros(0, dtype=np.int64)
    keep = np.ones(N, dtype=bool)
    keep[tail_sorted] = False
    nontail = np.nonzero(keep)[0]
    assert len(nontail) % batch == 0
    chunks = [nontail[c0 : c0 + chunk] for c0 in range(0, len(nontail), chunk)]
    assert all(len(c) % batch == 0 for c in chunks)
    return tail_sorted, chunks


class _PipeQueue:
    """Queue of length-prefixed pickle frames read from a raw stdin fd.

    Stdin is read unbuffered because a buffered reader's lock held at fork time deadlocks the
    compression pool workers.
    """

    def __init__(self, raw):
        import pickle, struct, queue as _queue

        self.q = _queue.Queue(maxsize=32)
        self.raw = raw

        def _readn(n):
            buf = bytearray(n)
            mv = memoryview(buf)
            got = 0
            while got < n:
                k = raw.readinto(mv[got:])
                if not k:
                    raise EOFError
                got += k
            return bytes(buf)

        def _reader():
            try:
                while True:
                    try:
                        (n,) = struct.unpack("<Q", _readn(8))
                        obj = pickle.loads(_readn(n))
                    except EOFError:
                        self.q.put(RuntimeError("The bigWig writer's input ended unexpectedly."))
                        return
                    self.q.put(obj)
                    if obj is None:
                        return
            except BaseException as e:
                self.q.put(e)

        self.t = threading.Thread(target=_reader, daemon=True)
        self.t.start()

    def get(self):
        obj = self.q.get()
        if isinstance(obj, BaseException):
            raise obj
        return obj


_PRESPAWNED = {"writer": None}


def _writer_child_main_resident(fd_rep):
    """Run the writer subprocess loop, one bigWig per config frame."""
    import io, sys, struct, pickle

    raw = io.FileIO(os.dup(0), "rb")
    sys.stdin.close()
    sys.stdin = open(os.devnull, "r")

    def reply(obj):
        data = pickle.dumps(obj, protocol=4)
        view = memoryview(struct.pack("<Q", len(data)) + data)
        n = 0
        while n < len(view):
            n += os.write(fd_rep, view[n:])

    reply(("ready", os.getpid()))
    while True:
        pq = _PipeQueue(raw)
        cfg = pq.get()
        if cfg is None or (isinstance(cfg, str) and cfg == ABORT_SENTINEL):
            break
        try:
            os.nice(-5)  # Undo the startup nice(5). Raising priority needs root.
        except Exception:
            pass
        _writer_proc(pq, *cfg)
        reply(("done" if os.path.exists(cfg[0]) else "aborted", cfg[0]))
    sys.stderr.flush()
    os._exit(0)


class _PrespawnedWriter:
    """Parent-side handle for a writer subprocess reused across jobs."""

    def __init__(self):
        import pickle, struct, subprocess, sys, select

        self._pickle, self._struct, self._select = pickle, struct, select
        env = dict(os.environ)
        pkg_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = pkg_root + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        r_rep, w_rep = os.pipe()
        # The writer subprocess inherits open fds, so `-os` can be a process substitution such as >(command).
        os.set_inheritable(w_rep, True)
        # Lower the child's priority so its imports do not slow the model load.
        self.proc = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import sys; sys.path[:] = filter(None, sys.path); import os; os.nice(5); import chrombpnet_fastkit "
                "as _k; _k._writer_child_main_resident(%d)" % w_rep,
            ],
            stdin=subprocess.PIPE,
            env=env,
            close_fds=False,
        )
        os.close(w_rep)
        self.fd_rep = r_rep
        self.t_spawn = time.time()
        self.ready = None
        self.bound = None
        self.items_done = 0

    def _recv(self, timeout):
        if not self._select.select([self.fd_rep], [], [], timeout)[0]:
            raise RuntimeError(
                f"The bigWig writer did not respond within {timeout} s (still running: {self.is_alive()})."
            )

        def readn(n):
            chunks = []
            got = 0
            while got < n:
                b = os.read(self.fd_rep, n - got)
                if not b:
                    raise RuntimeError(f"The bigWig writer stopped unexpectedly (exit code {self.proc.poll()}).")
                chunks.append(b)
                got += len(b)
            return b"".join(chunks)

        (n,) = self._struct.unpack("<Q", readn(8))
        return self._pickle.loads(readn(n))

    def wait_ready(self, timeout=600):
        if self.ready is None:
            status, payload = self._recv(timeout)
            if status != "ready":
                raise RuntimeError(f"The bigWig writer did not start (status {status!r}).")
            self.ready = {"pid": payload, "ready_after_s": round(time.time() - self.t_spawn, 3)}
        return self.ready

    def bind(self, *cfg):
        if self.bound is not None:
            raise RuntimeError("The bigWig writer is still writing another file.")
        self.wait_ready()
        self.bound = cfg[0]
        self.put(cfg)
        return self, self

    def put(self, obj):
        data = self._pickle.dumps(obj, protocol=4)
        try:
            self.proc.stdin.write(self._struct.pack("<Q", len(data)))
            self.proc.stdin.write(data)
            self.proc.stdin.flush()
        except BrokenPipeError:
            raise RuntimeError(
                f"The bigWig writer stopped before it received all predictions (exit code {self.proc.poll()})."
            )

    def join(self, timeout=1800):
        if self.bound is None:
            return
        status, payload = self._recv(timeout)
        if status != "done" or payload != self.bound:
            raise RuntimeError(
                f"The bigWig writer did not finish {self.bound} (status {status!r}, {str(payload)[:80]!r})."
            )
        self.bound = None
        self.items_done += 1

    def is_alive(self):
        return self.proc.poll() is None

    def terminate(self):
        try:
            self.proc.kill()
        except Exception:
            pass

    def stop(self, timeout=10):
        try:
            if self.bound is None:
                self.put(None)
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout)
        except Exception:
            self.terminate()
        try:
            os.close(self.fd_rep)
        except Exception:
            pass


def prespawn_writer(restart=False):
    """Return the writer subprocess, starting it if needed."""
    if _PRESPAWNED["writer"] is None or (restart and not _PRESPAWNED["writer"].is_alive()):
        _PRESPAWNED["writer"] = _PrespawnedWriter()
    return _PRESPAWNED["writer"]


def stop_prespawned_writer():
    w = _PRESPAWNED["writer"]
    if w is not None:
        w.stop()
        _PRESPAWNED["writer"] = None


def predict_pipelined(
    model_h5,
    regions_bed,
    genome_fa,
    chrom_sizes,
    bw_path,
    batch=64,
    chunk=4096,
    max_zooms=10,
    writer="process",
    save_heads=None,
    log=print,
    pad_to_batch=True,
    native_dilation=False,
    prefetch=True,
    writer_backend="numpy",
    bigwig_layout="stock",
    stats_file=None,
    forward="tf_function",
    forward_fn=None,
    overlap=None,
    warmup=True,
    fastdefault=None,
    caches=None,
    model=None,
):
    """Run the pred_bw job: featurize, predict and write the bigWig.

    Returns (stamp, logits, logcounts, used_mask), with rows in regions-file order.
    """
    chunk = batch * max(1, chunk // batch)  # Round chunk to whole batches so that batch shapes match upstream's.
    if forward_fn is not None:
        forward = "callable"  # `forward_fn` maps int8 [n, L, 4] to (logits, logcounts).
    if forward not in ("tf_function", "keras_predict", "keras_predict_fileorder", "callable"):
        raise ValueError(
            f"forward must be 'tf_function', 'keras_predict' or 'keras_predict_fileorder', got {forward!r}"
        )
    if forward in ("keras_predict", "keras_predict_fileorder"):
        pad_to_batch = False  # Upstream does not pad the final batch of N % batch rows.
    T0 = time.time()
    stamp = {
        "kit": "chrombpnet_fastkit",
        "version": __version__,
        "levers": KIT_LEVERS,
        "batch": batch,
        "chunk": chunk,
        "max_zooms": max_zooms,
        "writer": writer,
        "pad_to": batch if pad_to_batch else None,
        "native_dilation": bool(native_dilation),
        "prefetch": bool(prefetch),
        "writer_backend": writer_backend,
        "bigwig_layout": bigwig_layout,
        "forward": forward,
    }
    import h5py

    with h5py.File(model_h5, "r") as h:
        cfg = json.loads(h.attrs["model_config"])
    inputlen = int(cfg["config"]["layers"][0]["config"]["batch_input_shape"][1])
    outputlen = model.output_shape[0][1] if model else 1000
    gs = read_chrom_sizes(chrom_sizes)
    chr_to_idx = {x[0]: i for i, x in enumerate(gs)}
    df = pd.read_csv(regions_bed, sep="\t", names=NARROWPEAK_SCHEMA)
    N0 = len(df)
    center = (df["start"].values + df["summit"].values).astype(np.int64)
    if not isinstance(df.index, pd.RangeIndex):  # pandas makes any columns before the last ten the index.
        warn(
            f"{regions_bed} has more than 10 columns, and only the last 10 are used, so the outputs can be misplaced. "
            "Keep only the 10 narrowPeak columns."
        )
    if (outside := (center < df["start"]) | (center > pd.to_numeric(df["end"], errors="coerce"))).any():
        warn(
            f"the summit is outside its region in {outside.sum()} lines of {regions_bed}. Column 10 must be an offset "
            "from column 2, and not -1 or a position."
        )
    key_chr = np.array([chr_to_idx.get(c, 10**6) for c in df["chr"].values])
    order = np.lexsort((center, key_chr))
    dfs = df.iloc[order].reset_index(drop=True)
    cen_s = center[order]
    g = Genome(genome_fa)
    starts = cen_s - inputlen // 2
    chroms = dfs["chr"].values
    used_sorted = g.windows_ok(chroms, starts, inputlen)
    if not used_sorted.any():
        raise UnusableRegions(
            f"{regions_bed} has no region whose input window of {inputlen} bases lies inside its chromosome."
        )
    if lacking := set(chroms[used_sorted]) - chr_to_idx.keys():
        raise UnusableRegions(
            f"The chromosome {min(lacking)!r} in the regions file is not in the -c file. Remove its "
            "regions or add its size."
        )
    dropped = [
        (str(dfs["chr"].values[i]), int(dfs["start"].values[i]), int(dfs["summit"].values[i]))
        for i in np.where(~used_sorted)[0]
    ]
    order = order[used_sorted]
    cen_s = cen_s[used_sorted]
    chroms = chroms[used_sorted]
    starts = starts[used_sorted]
    N = len(order)
    # Each region's row among the predicted regions in file order, not its file row.
    file_row = np.argsort(np.argsort(order))
    stamp.update({"units_in": int(N0), "units_dropped_named": int(N0 - N), "dropped_units": dropped[:1000]})
    regions = [(c, int(m - outputlen // 2), int(m + outputlen // 2), int(m)) for c, m in zip(chroms, cen_s)]
    partial = f"{bw_path}.partial.{os.urandom(4).hex()}"  # Another job may be writing to the same bw_path.
    statfile = partial + ".writer_stats.json"
    if writer == "process":
        # Never fork here: forking a threaded process can leave locks held in the child.
        w = _PRESPAWNED["writer"]
        if w is None or not w.is_alive():
            w = prespawn_writer(restart=True)
        stamp["writer_start_method"] = "spawn"
        stamp["writer"] = "prespawned"
        t_wstart = time.time()
        stamp["writer_start_epoch"] = t_wstart
        q, wp = w.bind(bw_path, gs, regions, max_zooms, N, statfile, writer_backend, bigwig_layout, stats_file, partial)
        stamp["writer_ready"] = w.wait_ready()
        stamp["writer_items_before"] = w.items_done
        _LIVE_WRITERS.append((q, wp))
        _PARTIAL_OUTPUTS.append(partial)
        _install_fail_fast()
    else:
        import queue as _queue

        q = _queue.Queue(maxsize=64)
        wp = threading.Thread(
            target=_writer_proc,
            args=(q, bw_path, gs, regions, max_zooms, N, statfile, writer_backend, bigwig_layout, None, partial),
            daemon=True,
        )
        wp.start()
        _LIVE_WRITERS.append((q, wp))
        _PARTIAL_OUTPUTS.append(partial)
        _install_fail_fast()
    warm_stamp = None
    if forward_fn is None:
        import tensorflow as tf
        import chrombpnet.evaluation.make_bigwigs.predict_to_bigwig as p2b

        if native_dilation:
            stamp["native_dilation_patched_module"] = install_native_dilation()
        t0 = time.time()
        model = model or p2b.load_model_wrapper(model_h5)
        t_load = time.time() - t0
        assert inputlen == int(model.input_shape[1]) and outputlen == int(model.output_shape[0][1])

        @tf.function(input_signature=[tf.TensorSpec([None, inputlen, 4], tf.int8)])
        def fwd(x):
            return model(tf.cast(x, tf.float32), training=False)
    else:
        t_load = 0.0
        pad_to_batch = False

    logits_all = np.empty((N, outputlen), dtype=np.float32)
    logcts_all = np.empty((N, 1), dtype=np.float32)
    t_feat = t_fwd = t_post = 0.0
    forward_calls = 0
    units_forwarded = 0
    padded_rows = 0
    tail_form = (
        os.environ.get("CHROMBPNET_FASTKIT_TAIL", "stock")
        if (forward == "tf_function" and forward_fn is None)
        else "n/a"
    )
    # Do not pad a 1-row final batch, since that changes TensorFlow's floating-point rounding.
    if tail_form == "padded" and N % batch == 1:
        tail_form = "stock"
    computed = np.zeros(N, dtype=bool)
    emitted = 0

    def _feat(idx):
        return g.one_hot(chroms[idx], starts[idx], inputlen)

    if forward == "keras_predict_fileorder":
        pos_in_file_order = np.argsort(order, kind="stable")
        chunks = [pos_in_file_order[c0 : c0 + chunk] for c0 in range(0, N, chunk)]
        stamp["fastdefault"] = fastdefault
        stamp["caches"] = caches
    elif tail_form == "stock":
        # Run upstream's final partial batch, the last N % batch rows in file order, through
        # model.predict without padding.
        pos_in_file_order = np.argsort(order, kind="stable")
        tail_sorted, chunks = stock_tail_plan(N, batch, chunk, pos_in_file_order)
        pad_to_batch = False
        if warmup:
            _tw = time.time()
            _shapes = ([int(batch)] if len(chunks) else []) + ([int(len(tail_sorted))] if len(tail_sorted) else [])
            _per = {}
            for _s in _shapes:
                _t1 = time.time()
                if _s == int(batch) and len(chunks):
                    fwd(tf.zeros([_s, inputlen, 4], tf.int8))
                else:
                    model.predict([np.zeros((_s, inputlen, 4), dtype=np.int8)], batch_size=_s, verbose=0)
                _per[str(_s)] = round(time.time() - _t1, 3)
            warm_stamp = {
                "shapes": _shapes,
                "inputlen": int(inputlen),
                "s": round(time.time() - _tw, 3),
                "per_shape_s": _per,
                "deferred": "none",
            }
            stamp["warmup"] = warm_stamp
        stamp["fastdefault"] = fastdefault
        stamp["caches"] = caches
        t1 = time.time()
        if len(tail_sorted):
            Xt = _feat(tail_sorted)
            t_feat += time.time() - t1
            t1 = time.time()
            lgt, lct = model.predict([Xt], batch_size=int(len(tail_sorted)), verbose=0)
            logits_all[tail_sorted] = np.asarray(lgt, dtype=np.float32)
            logcts_all[tail_sorted] = np.asarray(lct, dtype=np.float32)
            computed[tail_sorted] = True
            if overlap is not None:
                overlap.add(file_row[tail_sorted], logits_all[tail_sorted])
            forward_calls += 1
            units_forwarded += int(len(tail_sorted))
        t_tail = time.time() - t1
        stamp["tail"] = {
            "tail_form": "stock",
            "tail_rows": int(len(tail_sorted)),
            "tail_file_positions": [int(N - len(tail_sorted)), int(N)],
            "tail_predict": f"model.predict([X], batch_size={int(len(tail_sorted))})"
            if len(tail_sorted)
            else "none (N % batch == 0)",
            "full_batches": {
                "batch": int(batch),
                "chunks": len(chunks),
                "rows": int(N - len(tail_sorted)),
                "path": "tf.function (full batches, no padding)",
            },
            "t_tail_s": round(t_tail, 3),
        }
    else:
        chunks = [np.arange(c0, min(c0 + chunk, N)) for c0 in range(0, N, chunk)]
        stamp["tail"] = {
            "tail_form": tail_form,
            "tail_form_source": os.environ.get("CHROMBPNET_FASTKIT_TAIL_SOURCE", "set by CHROMBPNET_FASTKIT_TAIL"),
            "pad_to_batch": bool(pad_to_batch),
        }
        stamp["fastdefault"] = fastdefault
        stamp["caches"] = caches
        if fastdefault is not None:
            stamp["warmup"] = {
                "shapes": [int(batch)],
                "inputlen": int(locals().get("inputlen") or 0) or None,
                "s": 0.0,
                "per_shape_s": {},
                "deferred": "the first batch of %d is the warm-up" % int(batch),
            }
    try:
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(max_workers=1) if prefetch else None
        nxt = pool.submit(_feat, chunks[0]) if (prefetch and chunks) else None
        for ci, idx in enumerate(chunks):
            t1 = time.time()
            if prefetch:
                X = nxt.result()
                nxt = pool.submit(_feat, chunks[ci + 1]) if ci + 1 < len(chunks) else None
            else:
                X = _feat(idx)
            t_feat += time.time() - t1
            t1 = time.time()
            outs = []
            if forward in ("keras_predict", "keras_predict_fileorder"):
                # Use model.predict, since a tf.function call can differ from upstream on a 1-row final batch.
                lg, lc = model.predict([X], batch_size=batch, verbose=0)
                lg = np.asarray(lg, dtype=np.float32)
                lc = np.asarray(lc, dtype=np.float32)
                n_calls = -(-len(idx) // batch)
            elif forward_fn is not None:
                lg, lc = forward_fn(X)
                lg = np.asarray(lg, dtype=np.float32)
                lc = np.asarray(lc, dtype=np.float32).reshape(len(idx), -1)
                n_calls = -(-len(idx) // batch)
            else:
                for b in range(0, len(idx), batch):
                    xb = X[b : b + batch]
                    if pad_to_batch and xb.shape[0] < batch:  # Pad so cuDNN autotuning sees only the full batch shape.
                        padded_rows += batch - xb.shape[0]
                        xb = np.concatenate([xb, np.zeros((batch - xb.shape[0],) + xb.shape[1:], dtype=xb.dtype)])
                    if not (outs or forward_calls or "CHROMBPNET_DET_SEED" in os.environ):
                        fwd(xb)[0].numpy()  # Discard the first output.
                    outs.append(fwd(xb))
                lg = np.concatenate([o[0].numpy() for o in outs])[: len(idx)]
                lc = np.concatenate([o[1].numpy() for o in outs])[: len(idx)]
                n_calls = len(outs)
            t_fwd += time.time() - t1
            forward_calls += n_calls
            units_forwarded += len(idx)
            logits_all[idx] = lg
            logcts_all[idx] = lc
            if overlap is not None:
                overlap.add(file_row[idx], lg)
            if forward == "keras_predict_fileorder" or tail_form == "stock":
                computed[idx] = True  # Track finished rows so the writer receives them in sorted order.
                p1 = emitted
                while p1 < N and computed[p1]:
                    p1 += 1
                for e0 in range(emitted, p1, chunk):
                    e1 = min(e0 + chunk, p1)
                    t1 = time.time()
                    prof = np.ascontiguousarray(
                        softmax(logits_all[e0:e1]) * np.expand_dims(np.exp(logcts_all[e0:e1])[:, 0], axis=1),
                        dtype=np.float32,
                    )
                    t_post += time.time() - t1
                    q.put((int(e0), prof))
                emitted = p1
            else:
                t1 = time.time()
                prof = np.ascontiguousarray(softmax(lg) * np.expand_dims(np.exp(lc)[:, 0], axis=1), dtype=np.float32)
                t_post += time.time() - t1
                q.put((int(idx[0]), prof))
        if (forward == "keras_predict_fileorder" or tail_form == "stock") and emitted < N:
            # When N < batch, `stock_tail_plan` returns no chunks, so emit the tail rows here.
            p1 = emitted
            while p1 < N and computed[p1]:
                p1 += 1
            for e0 in range(emitted, p1, chunk):
                e1 = min(e0 + chunk, p1)
                t1 = time.time()
                prof = np.ascontiguousarray(
                    softmax(logits_all[e0:e1]) * np.expand_dims(np.exp(logcts_all[e0:e1])[:, 0], axis=1),
                    dtype=np.float32,
                )
                t_post += time.time() - t1
                q.put((int(e0), prof))
            emitted = p1
        if (forward == "keras_predict_fileorder" or tail_form == "stock") and emitted != N:
            raise RuntimeError(f"Only {emitted} of {N} regions reached the bigWig writer.")
        _FINAL_OUTPUTS_NEW.clear()  # Keep the finished bigWig if later steps fail.
        q.put(None)
        wp.join()
        try:
            _LIVE_WRITERS.remove((q, wp))
        except ValueError:
            pass
        try:
            _PARTIAL_OUTPUTS.remove(partial)
        except ValueError:
            pass
    except BaseException as _exc:
        # Abort the writer to avoid a hang.
        try:
            q.put(ABORT_SENTINEL)
        except Exception:
            pass
        try:
            if hasattr(wp, 'terminate'):
                wp.join(5)
                (wp.terminate() if getattr(wp, 'is_alive', lambda: False)() else None)
        except Exception:
            pass
        try:
            _LIVE_WRITERS.remove((q, wp))
        except ValueError:
            pass
        try:
            if os.path.exists(partial):
                os.unlink(partial)
            _PARTIAL_OUTPUTS.remove(partial)
        except Exception:
            pass
        raise
    if pool:
        pool.shutdown()
    ws = json.load(open(statfile))
    try:
        os.unlink(statfile)
    except OSError: pass
    stamp.update(
        {
            "units_forwarded": int(units_forwarded),
            "forward_calls": int(forward_calls),
            "writer_regions": int(ws["regions"]),
            "padded_rows": int(padded_rows),
            "timings_s": {
                "load_model": round(t_load, 3),
                "featurise": round(t_feat, 3),
                "forward": round(t_fwd, 3),
                "postprocess": round(t_post, 3),
                "writer_cpu": round(ws["t_write"], 3),
                "writer_zoom_cpu": round(ws.get("t_zoom", 0.0), 3),
                "bigwig_close": round(ws["t_close"], 3),
                "writer_start_to_ready_s": (
                    round(ws["t_ready_epoch"] - stamp["writer_start_epoch"], 3)
                    if ws.get("t_ready_epoch") and stamp.get("writer_start_epoch")
                    else None
                ),
                "writer_witness": {"at_start": ws.get("witness_at_start"), "at_close": ws.get("witness_at_close")},
                "writer_compress_workers": ws.get("compress_workers"),
                "writer_vec": ws.get("writer_vec"),
                "job_wall": round(time.time() - T0, 3),
            },
        }
    )
    if not (units_forwarded == N and ws["regions"] == N):
        raise RuntimeError(f"Some regions were not predicted or written. Run details: {stamp}")
    inv = np.full(N0, -1, dtype=np.int64)
    inv[order] = np.arange(N)
    file_pos = inv[inv >= 0]
    lg_file = logits_all[file_pos]
    lc_file = logcts_all[file_pos]
    used_mask = inv >= 0
    stamp.update({"md5_logits_fileorder": md5_array(lg_file), "md5_logcts_fileorder": md5_array(lc_file)})
    if save_heads:
        np.save(save_heads + "_logits.npy", lg_file)
        np.save(save_heads + "_logcts.npy", lc_file)
    log(f"[chrombpnet_fastkit] Predicted {N} of {N0} regions in {stamp['timings_s']['job_wall']:.1f} s.")
    stamp["native_dilation_restored_after_job"] = uninstall_native_dilation() if native_dilation else None
    return stamp, lg_file, lc_file, used_mask


def write_outputs_from_heads(
    regions_bed,
    genome_fa,
    chrom_sizes,
    bw_path,
    logits,
    logcts,
    max_zooms=10,
    writer_backend="numpy",
    bigwig_layout="stock",
    stats_file=None,
    save_heads=None,
):
    """Write preds.bed, the bigWig and stats from precomputed logits and logcounts."""
    import time, pandas as pd
    import chrombpnet.evaluation.make_bigwigs.bigwig_helper as bigwig_helper

    t0 = time.time()
    logits = np.asarray(logits, dtype=np.float32)
    logcts = np.asarray(logcts, dtype=np.float32)
    if logcts.ndim == 1:
        logcts = logcts[:, None]
    regions_df = pd.read_csv(regions_bed, sep="\t", names=NARROWPEAK_SCHEMA)
    N0 = len(regions_df)
    used = np.ones(N0, dtype=bool)
    assert logits.shape[0] == N0, (logits.shape, N0)
    outputlen = int(logits.shape[1])
    prefix = bw_path[:-3] if bw_path.endswith(".bw") else bw_path
    regions_df[used].to_csv(prefix + "_preds.bed", sep="\t", header=False, index=False)
    gs = bigwig_helper.read_chrom_sizes(chrom_sizes)
    regions = bigwig_helper.get_regions(regions_bed, outputlen, used)
    prof = softmax(logits) * (np.expand_dims(np.exp(logcts)[:, 0], axis=1))
    if writer_backend == "stock":
        bigwig_helper.write_bigwig(prof, regions, gs, bw_path, outstats_file=stats_file, debug_chr=None, use_tqdm=False)
    else:
        assert bigwig_layout == "stock", "bigwig_layout must be 'stock'"
        write_bigwig_with_stats(prof, regions, gs, bw_path, max_zooms=max_zooms, stats_file=stats_file)
    if save_heads:
        np.save(save_heads + "_logits.npy", logits)
        np.save(save_heads + "_logcts.npy", logcts)
    return {
        "stage2_from_heads_s": round(time.time() - t0, 3),
        "writer_backend": writer_backend,
        "bigwig_layout": bigwig_layout,
        "units": int(N0),
        "md5_logits": md5_array(logits),
        "md5_logcts": md5_array(logcts),
        "outputlen": outputlen,
    }

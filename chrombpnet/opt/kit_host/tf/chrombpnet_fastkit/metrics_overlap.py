"""Compute ChromBPNet prediction metrics on a worker thread during the forward pass.

The worker reads observed counts and computes the shuffled baseline in file order. It computes JSD
and compresses HDF5 chunks as logits arrive.

Results are bit-identical to computing the metrics serially.
"""

import os, time, json, threading, queue, numpy as np
from concurrent.futures import ThreadPoolExecutor


def jensenshannon(*a, **k):
    """Import scipy's jensenshannon on first use and rebind this name to it."""
    global jensenshannon
    from scipy.spatial.distance import jensenshannon as _js

    jensenshannon = _js
    return _js(*a, **k)


from chrombpnet_fastkit import softmax
from . import h5_fast, png_workers, bigwig_reader


def _counts_png_worker(labels, preds, output_prefix, title, out_npy):
    """Run upstream's counts_metrics and save (spearman, pearson, mse) to `out_npy`."""
    import numpy as _np, os as _os
    import chrombpnet.training.metrics as _metrics

    sp, pe, mse = _metrics.counts_metrics(labels, preds, output_prefix, title)
    _np.save(out_npy + ".tmp.npy", _np.array([sp, pe, mse], dtype=_np.float64))
    _os.replace(out_npy + ".tmp.npy", out_npy)


class MetricsOverlap:
    def __init__(
        self, bigwig, regions_df, outputlen, output_prefix, h5_workers=8, block=4096, pseudocount=0.001, timings=None
    ):
        from .hostres import cap, pool_form

        self.T = {} if timings is None else timings
        self.df = regions_df
        self.N = len(regions_df)
        self.L = int(outputlen)
        self.prefix = output_prefix
        self.block = int(block)
        self.pc = pseudocount
        self.h5_workers = cap(h5_workers)
        self.T["pool_form"] = pool_form(self.h5_workers)
        self.T["form"] = "overlap (metrics_overlap.MetricsOverlap)"
        self.rd = bigwig_reader.NumpyBigWigReader(bigwig)
        N, L = self.N, self.L
        self.obs = np.empty((N, L), dtype=np.float64)
        self.P = np.empty((N, L), dtype=np.float64)
        self.max_jsd = np.empty(N)
        self.jsd_rnd = np.empty(N)
        self.jsd_pw = np.full(N, np.nan)
        self.probs = np.empty((N, L), dtype=np.float32)
        self.prof64 = np.empty((N, L), dtype=np.float64)
        self.ch = h5_fast._guess_chunks((N, L), np.float64)
        self.ncol = -(-L // self.ch[1])
        self.nrow = -(-N // self.ch[0])
        self.rows_done = np.zeros(self.nrow, dtype=np.int64)
        self.chunk_rows = np.array([min(self.ch[0], N - r * self.ch[0]) for r in range(self.nrow)])
        self.blobs = {}
        self.futs = {}
        self.pool = ThreadPoolExecutor(self.h5_workers)
        self.q = queue.Queue()
        self.err = None
        self.phaseA_done = threading.Event()
        self.a_done = 0
        self._pending_pw = []
        self.t = {"obs_phase": 0.0, "arrivals": 0.0, "arrival_rows": 0, "chunks_deflated_during_forward": 0}
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.t0 = time.time()
        self.thread.start()

    # Queue file row indices and their logits, in any order.
    def add(self, file_rows, logits):
        self.q.put((np.asarray(file_rows, dtype=np.int64), np.ascontiguousarray(logits, dtype=np.float32)))

    def _run(self):
        try:
            t0 = time.time()
            uniform = np.ones(self.L) * (1.0 / self.L)
            for a in range(0, self.N, self.block):
                b = min(a + self.block, self.N)
                obs = bigwig_reader.get_cts_reader(self.df.iloc[a:b], self.rd, self.L)
                self.obs[a:b] = obs
                denom = self.pc + np.nansum(obs, axis=1, keepdims=True)
                P = obs / denom
                self.P[a:b] = P
                profile_prob = obs / np.sum(obs, axis=1, keepdims=True)
                self.max_jsd[a:b] = jensenshannon(profile_prob, np.broadcast_to(uniform, profile_prob.shape), axis=1)
                shuffled = np.empty_like(obs)
                # Permute in file order to consume the RNG as upstream does.
                for i in range(b - a):
                    shuffled[i] = np.random.permutation(obs[i, :])
                S = shuffled / (self.pc + np.nansum(shuffled, axis=1, keepdims=True))
                self.jsd_rnd[a:b] = jensenshannon(P, S, axis=1)
                self.a_done = b
                self._drain(block=False)
            self.t["obs_phase"] = time.time() - t0
            self.phaseA_done.set()
            pend = self._pending_pw
            self._pending_pw = []
            # Compute JSD for rows whose logits arrived before their observed counts.
            for rows in pend:
                self.jsd_pw[rows] = jensenshannon(self.P[rows], self.probs[rows], axis=1)
            while True:
                item = self.q.get()
                if item is None:
                    break
                self._arrival(*item)
        except Exception as e:
            self.err = e

    def _drain(self, block):
        while True:
            try:
                item = self.q.get(block=False)
            except queue.Empty:
                return
            if item is None:
                self.q.put(None)
                return
            self._arrival(*item)

    def _arrival(self, rows, lg):
        t1 = time.time()
        pr = softmax(lg)
        self.probs[rows] = pr
        self.prof64[rows] = pr.astype(np.float64)
        ready = rows < self.a_done  # Observed profiles exist for rows before `a_done`.
        if ready.all():
            self.jsd_pw[rows] = jensenshannon(self.P[rows], pr, axis=1)
        else:
            if ready.any():
                self.jsd_pw[rows[ready]] = jensenshannon(self.P[rows[ready]], pr[ready], axis=1)
            self._pending_pw.append(rows[~ready])
        r_idx = rows // self.ch[0]
        cnt = np.bincount(r_idx, minlength=self.nrow)
        self.rows_done += cnt
        for r in np.unique(r_idx):
            if self.rows_done[r] == self.chunk_rows[r]:
                for c in range(self.ncol):
                    idx = r * self.ncol + c
                    self.futs[idx] = self.pool.submit(h5_fast._chunk_blob, self.prof64, self.ch, r, c, 4)
                self.t["chunks_deflated_during_forward"] += self.ncol
        self.t["arrivals"] += time.time() - t1
        self.t["arrival_rows"] += int(len(rows))

    def finish(self, pred_logcts_file, coordinates, used_mask=None):
        _t_entry = time.time()
        import chrombpnet.training.metrics as metrics

        t = time.time()
        self.q.put(None)
        self.thread.join()
        if self.err is not None:
            raise RuntimeError(f"Computing the metrics failed: {self.err!r}")
        if used_mask is not None and not bool(np.all(used_mask)):
            raise RuntimeError("Cannot compute the metrics: some regions have no prediction.")
        for rows in self._pending_pw:
            self.jsd_pw[rows] = jensenshannon(self.P[rows], self.probs[rows], axis=1)
        # Count rows instead of checking for NaN, since regions with zero observed counts have NaN JSD.
        if int(self.rows_done.sum()) != self.N:
            raise RuntimeError(
                f"Cannot compute the metrics: only {int(self.rows_done.sum())} of {self.N} regions were predicted."
            )
        for idx, f in self.futs.items():
            self.blobs[idx] = f.result()
        self.pool.shutdown()
        self.T["join_wait_s"] = round(time.time() - t, 3)
        self.T["worker"] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.t.items()}
        t = time.time()
        counts_sum_predictions = np.squeeze(np.asarray(pred_logcts_file, dtype=np.float32))
        true_counts_sum = np.log(np.sum(self.obs, axis=-1) + 1)
        _n1 = int(np.size(counts_sum_predictions)) < 2
        png_proc = jsd_proc = None
        _png_npy = self.prefix + "_counts_metrics.fork.npy"
        t_png0 = time.time()
        if _n1:
            spearman_cor = pearson_cor = mse = None
            self.T["counts_metrics_png"] = 0.0
            self.T["n1_form"] = "one region has no correlations and no plots"
        else:
            # Draw both PNGs in helper processes while this process writes the HDF5 file.
            _W = png_workers.require()
            _W["counts"].submit((true_counts_sum, counts_sum_predictions, self.prefix, "All regions provided"))
            _W["jsd"].submit((self.jsd_pw, self.jsd_rnd, self.prefix, "All regions provided"))
            png_proc = _W["counts"]
            jsd_proc = _W["jsd"]
            self.T["counts_png_forked"] = "separate process"
            self.T["jsd_png_forked"] = "separate process"
            spearman_cor = pearson_cor = mse = None
        h5_fast.write_predictions_h5py_fast(self.prefix, self.probs, counts_sum_predictions, coordinates, workers=self.h5_workers, profs_blobs=self.blobs)
        self.T["h5_form"] = h5_fast.LAST_FORM.get("form")
        self.T["h5_assemble"] = round(time.time() - t, 3)
        t = time.time()
        min_jsd = 0.0

        def norm(val):
            ret = (val - self.max_jsd) / (min_jsd - self.max_jsd)
            return np.where(ret < 0, 0.0, np.where(ret > 1, 1.0, ret))

        jsd_norm = norm(self.jsd_pw)
        metrics_dictionary = {
            "counts_metrics": {"regions": {"spearmanr": spearman_cor, "pearsonr": pearson_cor, "mse": mse}},
            "profile_metrics": {
                "regions": {"median_jsd": np.nanmedian(self.jsd_pw), "median_norm_jsd": np.nanmedian(jsd_norm)}
            },
        }
        if _n1:
            metrics_dictionary["n1_form"] = self.T["n1_form"]
        if jsd_proc is not None:
            jsd_proc.result(900)
            if not os.path.exists(self.prefix + ".profile_jsd.png"):
                raise RuntimeError("The profile JSD plot was not written.")
        self.T["jsd_histogram_png"] = round(time.time() - t, 3)
        t = time.time()
        if png_proc is not None:
            spearman_cor, pearson_cor, mse = [float(x) for x in png_proc.result(900)]
            if not os.path.exists(self.prefix + ".counts_pearsonr.png"):
                raise RuntimeError("The counts plot was not written.")
            metrics_dictionary["counts_metrics"]["regions"] = {
                "spearmanr": spearman_cor,
                "pearsonr": pearson_cor,
                "mse": mse,
            }
            self.T["counts_metrics_png"] = 0.0
            self.T["counts_png_join_wait"] = round(time.time() - t, 3)
            self.T["counts_png_worker_wall"] = round(time.time() - t_png0, 3)
            t = time.time()
        with open(self.prefix + '_metrics.json', 'w') as fp:
            json.dump(metrics_dictionary, fp, indent=4)
        self.T["json"] = round(time.time() - t, 3)
        self.T.update(_finish_stage_stamp(self.T, _t_entry, self.t0))
        return self.T


def _finish_stage_stamp(T, t_entry, t0):
    """Return elapsed times since finish() began and since MetricsOverlap was created."""
    now = time.time()
    return {
        "finish_stage_s": round(now - t_entry, 3),
        "overlap_lifetime_s": round(now - t0, 3),
        "finish_stage_note": (
            "finish_stage_s = finish() entry -> return (= the named sub-stages); overlap_lifetime_s = "
            "construction -> the end of finish"
        ),
    }

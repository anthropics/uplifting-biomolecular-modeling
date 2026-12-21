"""Faster replacements for host-side stages of `chrombpnet pred_bw`.

Output values are identical to upstream's on the same host. The h5 writer deflates chunks in
parallel and writes them in the order HDF5's chunk cache would, as in H5D__chunk_cache_prune.

`write_predictions_h5py_fast` follows predict_to_bigwig.write_predictions_h5py (l.18-50).
`profile_metrics_fast` follows training/metrics.profile_metrics (l.43-93).
`get_cts_fast` follows training/utils/data_utils.get_cts (l.21-35).
`write_stats_fast` follows bigwig_helper.write_bigwig's -os block (l.115-126).
"""

import os
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def hdf5_chunk_cache_order(shape, chunks, itemsize, nbytes_max=1024 * 1024, w0=0.75):
    """Return (evicted, at_close) lists of chunk indices for one full H5Dwrite.

    Emulates HDF5 1.14's H5D__chunk_cache_prune with the default 1 MiB cache and w0 = 0.75. Assumes
    no chunk cache slot collisions.
    """
    n0, n1 = shape
    cr, cc = chunks
    nrow = (n0 + cr - 1) // cr
    ncol = (n1 + cc - 1) // cc
    csize = cr * cc * itemsize
    lru = []
    evicted = []

    def wr_count(idx):
        i, j = divmod(idx, ncol)
        return min(cr, n0 - i * cr) * min(cc, n1 - j * cc) * itemsize

    for idx in range(nrow * ncol):
        nused = len(lru)
        if nused * csize + csize > nbytes_max:
            w = [int(nused * w0)]
            p = [0 if lru else None, None]
            while (p[0] is not None or p[1] is not None) and (len(lru) * csize + csize) > nbytes_max:
                if w[0] == 0:
                    p[1] = 0 if lru else None
                nxt = [(p[i] + 1 if (p[i] is not None and p[i] + 1 < len(lru)) else None) for i in range(2)]
                for i in range(2):
                    if (len(lru) * csize + csize) <= nbytes_max:
                        break
                    cur = None
                    if i == 0 and p[0] is not None and lru[p[0]][1] == csize:
                        cur = p[0]
                    elif i == 1 and p[1] is not None:
                        cur = p[1]
                    if cur is not None:
                        ent = lru.pop(cur)
                        evicted.append(ent[0])
                        for j in range(2):
                            if p[j] == cur:
                                p[j] = None
                            elif p[j] is not None and p[j] > cur:
                                p[j] -= 1
                            if nxt[j] == cur:
                                nxt[j] = cur if cur < len(lru) else None
                            elif nxt[j] is not None and nxt[j] > cur:
                                nxt[j] -= 1
                p = nxt
                w[0] -= 1
        lru.append([idx, wr_count(idx)])
    return evicted, [e[0] for e in lru]


def write_predictions_h5py_fast(output_prefix, profile, logcts, coords, nthreads=None):
    """Write the same datasets as predict_to_bigwig.write_predictions_h5py, with parallel deflate."""
    import h5py
    from h5py._hl.filters import guess_chunk

    output_h5_fname = "{}_predictions.h5".format(output_prefix)
    h5_file = h5py.File(output_h5_fname, "w")
    coord_group = h5_file.create_group("coords")
    pred_group = h5_file.create_group("predictions")
    num_examples = len(coords)
    coords_chrom_dset = [str(coords[i][0]) for i in range(num_examples)]
    coords_center_dset = [int(coords[i][1]) for i in range(num_examples)]
    dt = h5py.special_dtype(vlen=str)
    # Keep these datasets open so their chunks flush at close, as upstream does.
    coords_chrom_dset = coord_group.create_dataset(
        "coords_chrom", data=np.array(coords_chrom_dset, dtype=dt), dtype=dt, compression="gzip"
    )
    coords_start_dset = coord_group.create_dataset(
        "coords_center", data=coords_center_dset, dtype=int, compression="gzip"
    )
    prof = np.asarray(profile)
    shape = prof.shape
    # Use the chunk shape that h5py picks automatically in upstream's writer.
    chunks = guess_chunk(shape, None, np.dtype(float).itemsize)
    profs_dset = pred_group.create_dataset("profs", shape=shape, dtype=float, compression="gzip", chunks=chunks)
    level = profs_dset.compression_opts
    cr, cc = chunks
    n0, n1 = shape
    ncol = (n1 + cc - 1) // cc
    fill = np.zeros((cr, cc), dtype="<f8")

    def one(idx):
        i, j = divmod(idx, ncol)
        i0, j0 = i * cr, j * cc
        blk = fill.copy()
        a = prof[i0 : i0 + cr, j0 : j0 + cc]
        blk[: a.shape[0], : a.shape[1]] = a
        return idx, zlib.compress(blk.tobytes(), level)

    evicted, at_close = hdf5_chunk_cache_order(shape, chunks, 8)
    with ThreadPoolExecutor(max_workers=nthreads or os.cpu_count()) as ex:
        comp = dict(ex.map(one, range(len(evicted) + len(at_close))))
    for idx in evicted:
        i, j = divmod(idx, ncol)
        profs_dset.id.write_direct_chunk((i * cr, j * cc), comp[idx], filter_mask=0)
    logcounts_dset = pred_group.create_dataset("logcounts", data=logcts, dtype=float, compression="gzip")
    # Close datasets in upstream's order so the file layout matches.
    del coords_chrom_dset
    del coords_start_dset
    for idx in at_close:
        i, j = divmod(idx, ncol)
        profs_dset.id.write_direct_chunk((i * cr, j * cc), comp[idx], filter_mask=0)
    del profs_dset
    del logcounts_dset
    h5_file.close()


def profile_metrics_fast(true_counts, pred_probs, pseudocount=0.001):
    """Compute the JSD outputs of training/metrics.profile_metrics with vectorized calls.

    Here the min/max bounds and the normalisation are vectorised from
    metrics_utils.jsd_min_max_bounds / get_min_max_normalized_value.
    """
    from scipy.spatial.distance import jensenshannon

    tc = np.asarray(true_counts)
    pp = np.asarray(pred_probs)
    n, L = tc.shape
    p_true = tc / (pseudocount + np.nansum(tc, axis=1, keepdims=True))
    jsd_pw = jensenshannon(p_true, pp, axis=1)
    uniform_profile = np.ones(L) * (1.0 / L)
    profile_prob = tc / np.sum(tc, axis=1, keepdims=True)
    max_jsd = jensenshannon(profile_prob, np.broadcast_to(uniform_profile, tc.shape), axis=1)
    min_jsd = 0.0

    def norm(val):
        r = (val - max_jsd) / (min_jsd - max_jsd)
        r = np.where(r < 0, 0.0, r)
        return np.where(r > 1, 1.0, r)

    jsd_norm = norm(jsd_pw)
    shuffled = np.empty_like(tc)
    for i in range(n):  # Same RNG calls in the same order as upstream.
        shuffled[i, :] = np.random.permutation(tc[i, :])
    shuffled_prob = shuffled / (pseudocount + np.nansum(shuffled, axis=1, keepdims=True))
    jsd_rnd = jensenshannon(p_true, shuffled_prob, axis=1)
    jsd_rnd_norm = norm(jsd_rnd)
    empty = np.array([])
    return empty, empty, jsd_pw, jsd_norm, jsd_rnd, jsd_rnd_norm, empty, empty


def get_cts_fast(peaks_df, bw, width):
    """Return per-base counts around each peak summit, as data_utils.get_cts does."""
    ch = peaks_df["chr"].values
    st = peaks_df["start"].values + peaks_df["summit"].values - width // 2
    out = np.empty((len(peaks_df), width), dtype=np.float64)
    for i in range(len(peaks_df)):
        out[i] = np.nan_to_num(bw.values(str(ch[i]), int(st[i]), int(st[i]) + width, numpy=True))
    return out


STATS_LABELS = ("Min", ".1%", "1%", "50%", "99%", "99.9%", "99.95%", "99.99%", "Max")
STATS_Q = (0.001, 0.01, 0.5, 0.99, 0.999, 0.9995, 0.9999)


def write_stats_fast(all_entries, outstats_file):
    """Write the same quantile stats as bigwig_helper.write_bigwig's -os block (l.116-126)."""
    q = np.quantile(all_entries, STATS_Q)
    vals = [np.min(all_entries)] + list(q) + [np.max(all_entries)]
    with open(outstats_file, "w") as f:
        for lab, v in zip(STATS_LABELS, vals):
            f.write("{}\t{:.6f}\n".format(lab, v))

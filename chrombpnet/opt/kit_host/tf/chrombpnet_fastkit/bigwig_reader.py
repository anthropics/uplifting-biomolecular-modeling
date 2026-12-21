"""Numpy bigWig reader for a faster data_utils.get_cts.

Each base takes the float32 value of the interval covering it, and uncovered bases are NaN. A later
overlapping interval wins. Semantics follow libBigWig's bwGetValues.
"""

import struct, zlib, numpy as np

_HDR = struct.Struct("<IHHQQQHHQQIQ")  # Fixed 64-byte bigWig header.
_BIGWIG_MAGIC = 0x888FFC26
_CHROM_MAGIC = 0x78CA8C91
_RTREE_MAGIC = 0x2468ACE0
_RLEAF = np.dtype(
    [("schrom", "<u4"), ("sbase", "<u4"), ("echrom", "<u4"), ("ebase", "<u4"), ("offset", "<u8"), ("size", "<u8")]
)
_RNODE = np.dtype([("schrom", "<u4"), ("sbase", "<u4"), ("echrom", "<u4"), ("ebase", "<u4"), ("child", "<u8")])
_BEDGRAPH = np.dtype([("start", "<u4"), ("end", "<u4"), ("value", "<f4")])
_VARSTEP = np.dtype([("start", "<u4"), ("value", "<f4")])


class NumpyBigWigReader:
    def __init__(self, path, inflate_workers=1, fill="pairs"):
        import threading

        self.f = open(path, "rb")
        self._lock = threading.Lock()
        self.inflate_workers = int(inflate_workers)
        self.fill = fill
        h = _HDR.unpack(self.f.read(_HDR.size))
        if h[0] != _BIGWIG_MAGIC:
            raise ValueError("%s is not a bigWig file, or is big-endian, which is not supported." % path)
        self.compressed = h[10] > 0
        self.chrom_id = {}
        self.chrom_len = {}
        self._read_chrom_tree(h[3])
        self.leaves = self._read_rtree(h[5])
        self._blocks = {}  # chromId -> (leaves sorted by offset, parsed block cache)

    def _read_chrom_tree(self, off):
        self.f.seek(off)
        magic, block_size, key_size, val_size, item_count, _ = struct.unpack("<IIIIQQ", self.f.read(32))
        if magic != _CHROM_MAGIC:
            raise ValueError("The -bw file has a damaged chromosome list.")

        def node(pos):
            self.f.seek(pos)
            is_leaf, _, count = struct.unpack("<BBH", self.f.read(4))
            if is_leaf:
                raw = self.f.read(count * (key_size + 8))
                for i in range(count):
                    rec = raw[i * (key_size + 8) : (i + 1) * (key_size + 8)]
                    name = rec[:key_size].split(b"\0", 1)[0].decode()
                    cid, clen = struct.unpack("<II", rec[key_size:])
                    self.chrom_id[name] = cid
                    self.chrom_len[name] = clen
            else:
                raw = self.f.read(count * (key_size + 8))
                children = [
                    struct.unpack("<Q", raw[i * (key_size + 8) + key_size : (i + 1) * (key_size + 8)])[0]
                    for i in range(count)
                ]
                for c in children:
                    node(c)

        node(off + 32)

    def _read_rtree(self, off):
        self.f.seek(off)
        magic, block_size, item_count, *_ = struct.unpack("<IIQIIIIQII", self.f.read(48))
        if magic != _RTREE_MAGIC:
            raise ValueError("The -bw file has a damaged index.")
        leaves = []

        def node(pos):
            self.f.seek(pos)
            is_leaf, _, count = struct.unpack("<BBH", self.f.read(4))
            if is_leaf:
                leaves.append(np.frombuffer(self.f.read(count * _RLEAF.itemsize), dtype=_RLEAF))
            else:
                kids = np.frombuffer(self.f.read(count * _RNODE.itemsize), dtype=_RNODE)["child"].copy()
                for c in kids:
                    node(int(c))

        node(off + 48)
        return np.concatenate(leaves) if leaves else np.zeros(0, dtype=_RLEAF)

    def _chrom_blocks(self, cid):
        if cid not in self._blocks:
            m = (self.leaves["schrom"] == cid) | (self.leaves["echrom"] == cid)
            L = self.leaves[m]
            L = L[np.argsort(L["offset"], kind="stable")]
            self._blocks[cid] = (L, [None] * len(L))
        return self._blocks[cid]

    def _parse_block(self, cid, L, k, cache):
        if cache[k] is None:
            with self._lock:
                self.f.seek(int(L["offset"][k]))
                raw = self.f.read(int(L["size"][k]))
            if self.compressed:
                raw = zlib.decompress(raw)
            bchrom, bstart, bend, step, span, btype, _, n = struct.unpack("<IIIIIBBH", raw[:24])
            body = raw[24:]
            if bchrom != cid:
                s = e = np.zeros(0, np.int64)
                v = np.zeros(0, np.float32)
            elif btype == 1:
                it = np.frombuffer(body, dtype=_BEDGRAPH, count=n)
                s, e, v = it["start"].astype(np.int64), it["end"].astype(np.int64), it["value"]
            elif btype == 2:
                it = np.frombuffer(body, dtype=_VARSTEP, count=n)
                s = it["start"].astype(np.int64)
                e = s + span
                v = it["value"]
            elif btype == 3:
                v = np.frombuffer(body, dtype="<f4", count=n)
                s = bstart + np.arange(n, dtype=np.int64) * step
                e = s + span
            else:
                raise ValueError("The -bw file has a block of unknown type %d." % btype)
            cache[k] = (s, e, v)
        return cache[k]

    def _values_as_stock(self, chrom, starts, width):
        """Read values with pyBigWig, for unsorted blocks or overlapping intervals."""
        import pyBigWig

        with pyBigWig.open(self.f.name) as bw:
            return np.array([bw.values(chrom, s, s + width) for s in starts.tolist()]).reshape(-1, width)

    def values_many(self, chrom, starts, width):
        """Return float64 [len(starts), width] values, NaN where uncovered."""
        cid = self.chrom_id[chrom]
        L, cache = self._chrom_blocks(cid)
        starts = np.asarray(starts, dtype=np.int64)
        ends = starts + width
        if starts.size and (starts.min() < 0 or ends.max() > self.chrom_len[chrom]):
            raise ValueError("A region extends past an end of %s in the -bw file." % chrom)
        bs = L["sbase"].astype(np.int64)
        be = L["ebase"].astype(np.int64)
        bs = np.where(L["schrom"] < cid, 0, bs)
        be = np.where(L["echrom"] > cid, self.chrom_len[chrom], be)
        need = np.zeros(len(L), dtype=bool)
        # searchsorted needs block start positions in ascending order.
        if (np.diff(bs) < 0).any():
            return self._values_as_stock(chrom, starts, width)
        # Mark blocks that overlap any [start, end) region.
        lo = np.searchsorted(np.maximum.accumulate(be), starts, side="right")
        hi = np.searchsorted(bs, ends, side="left")
        for a, b in zip(lo, hi):
            need[a:b] = True
        ks = np.where(need)[0]
        if self.inflate_workers > 1 and len(ks) > 64:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(self.inflate_workers) as ex:
                parts = list(ex.map(lambda k: self._parse_block(cid, L, int(k), cache), ks))
        else:
            parts = [self._parse_block(cid, L, int(k), cache) for k in ks]
        out = np.full((len(starts), width), np.nan)
        if not parts:
            return out
        S = np.concatenate([p[0] for p in parts])
        E = np.concatenate([p[1] for p in parts])
        V = np.concatenate([p[2] for p in parts]).astype(np.float64)
        if (S[1:] < E[:-1]).any():
            return self._values_as_stock(chrom, starts, width)
        if self.fill == "pairs":
            # Expand each region into the intervals it overlaps.
            lo = np.searchsorted(E, starts, side="right")
            hi = np.searchsorted(S, ends, side="left")
            cnt = np.maximum(hi - lo, 0)
            P = int(cnt.sum())
            if P == 0:
                return out
            reg = np.repeat(np.arange(len(starts)), cnt)
            first = np.repeat(np.cumsum(cnt) - cnt, cnt)
            k = np.repeat(lo, cnt) + (np.arange(P) - first)
            cs = np.maximum(S[k], starts[reg])
            ce = np.minimum(E[k], ends[reg])
            ln = ce - cs
            keep = ln > 0
            reg, k, cs, ln = reg[keep], k[keep], cs[keep], ln[keep]
            T = int(ln.sum())
            if T == 0:
                return out
            off = reg * width + (cs - starts[reg])  # Flat output offset of each clipped interval.
            idx = np.repeat(off, ln) + (np.arange(T) - np.repeat(np.cumsum(ln) - ln, ln))
            flat = out.reshape(-1)
            flat[idx] = np.repeat(V[k], ln)
            return out
        pos = (starts[:, None] + np.arange(width, dtype=np.int64)[None, :]).ravel()
        k = np.searchsorted(S, pos, side="right") - 1
        ok = k >= 0
        kk = np.where(ok, k, 0)
        ok &= E[kk] > pos
        vals = np.where(ok, V[kk], np.nan)
        return vals.reshape(len(starts), width)

    def values(self, chrom, start, end):
        return self.values_many(chrom, [start], end - start)[0]


def get_cts_reader(peaks_df, reader, width):
    """Compute data_utils.get_cts with the numpy reader, one pass per chromosome.

    Rows keep the input order, and NaN becomes zero.
    """
    chrs = peaks_df["chr"].values.astype(str)
    starts = peaks_df["start"].values.astype(np.int64) + peaks_df["summit"].values.astype(np.int64) - width // 2
    out = np.empty((len(chrs), width), dtype=np.float64)
    for c in np.unique(chrs):
        idx = np.where(chrs == c)[0]
        out[idx] = reader.values_many(c, starts[idx], width)
    return np.nan_to_num(out)

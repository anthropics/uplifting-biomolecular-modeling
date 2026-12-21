"""Vectorized MSA featurization for ESMFold2, with outputs identical to upstream's.

enable() replaces paired_msa.msa_to_res_type_and_deletions(msa, letter_to_res_type) and
paired_msa.construct_paired_msa with vectorized versions, and disable() restores them. For the
paired MSA (M rows by T tokens), the per-chain gather into the [M, T] arrays is upstream's own.
"""

import collections
import time

import numpy as np

STATS = collections.Counter()
_ORIG = {}

_INS = np.zeros(256, dtype=bool)
_INS[ord("a") : ord("z") + 1] = True
_INS[ord(".")] = True  # Same rule as upstream's is_a3m_insertion.
_NL = 10


def _paired_msa():
    import esm.models.esmfold2.paired_msa as P

    return P


def _res_lut(letter_to_res_type, gap_id, unk_id):
    """Map every byte value to a res_type id, as upstream's loop does."""
    lut = np.empty(256, dtype=np.int64)
    for c in range(256):
        lut[c] = letter_to_res_type.get(chr(c).upper(), unk_id)
    lut[ord("-")] = gap_id
    return lut


_DELETE = bytes(range(ord("a"), ord("z") + 1)) + b"."


def _rows_general(seqs, L, lut, gap_id, stored_deletions):
    """Compute res_type and deletions for ragged rows, truncated to L columns."""
    M = len(seqs)
    b = np.frombuffer(("\n" + "\n".join(seqs)).encode("ascii"), dtype=np.uint8)
    nl = b == _NL
    ins = _INS[b]
    match = ~(ins | nl)
    res_type = np.full((M, L), gap_id, dtype=np.int64)
    nl_pos = np.flatnonzero(nl)
    row_of = np.cumsum(nl, dtype=np.int32) - 1
    cm = np.cumsum(match, dtype=np.int32)
    mp = np.flatnonzero(match)
    rows = row_of[mp]
    cols = cm[mp] - cm[nl_pos[rows]] - 1
    keep = cols < L
    rk, ck = rows[keep], cols[keep]
    res_type[rk, ck] = lut[b[mp[keep]]]
    if stored_deletions is not None:
        deletions = stored_deletions.astype(np.float32)
    else:
        deletions = np.zeros((M, L), dtype=np.float32)
        cins = np.cumsum(ins, dtype=np.int32)
        bpos = np.flatnonzero(match | nl)
        d = cins[bpos[1:]] - cins[bpos[:-1]]
        dmatch = d[match[bpos[1:]]]
        deletions[rk, ck] = dmatch[keep].astype(np.float32)
    return res_type, deletions


def msa_to_res_type_and_deletions_vec(msa, letter_to_res_type):
    """Drop-in for paired_msa.msa_to_res_type_and_deletions with identical outputs."""
    P = _paired_msa()
    t0 = time.perf_counter()
    entries = msa.entries
    M = len(entries)
    if M == 0:
        return _ORIG["fn"](msa, letter_to_res_type)  # Let upstream raise its own error on an empty MSA.
    seqs = [e.sequence for e in entries]
    try:
        raw = "".join(seqs).encode("ascii")
    except UnicodeEncodeError:  # Non-ASCII rows use upstream's per-character rules.
        STATS["fallback_non_ascii"] += 1
        return _ORIG["fn"](msa, letter_to_res_type)
    q = np.frombuffer(seqs[0].encode("ascii"), dtype=np.uint8)
    L = int(q.size - np.count_nonzero(_INS[q]))
    if msa.deletions is not None:
        msg = f"expected stored deletions of shape {(M, L)}, got {msa.deletions.shape}"
        assert msa.deletions.shape == (M, L), msg
    lut = _res_lut(letter_to_res_type, P.MSA_GAP_TOKEN_ID, P.PROTEIN_UNK_RES_TYPE)
    lens = np.fromiter((len(x) for x in seqs), dtype=np.int64, count=M)
    flat = np.frombuffer(raw, dtype=np.uint8)
    insf = _INS[flat]
    n_ins = int(np.count_nonzero(insf))
    fast = bool((lens > 0).all())
    if fast and n_ins:
        starts = np.zeros(M, dtype=np.int64)
        np.cumsum(lens[:-1], out=starts[1:])
        match_cnt = lens - np.add.reduceat(insf, starts)
        fast = bool((match_cnt == L).all())
    elif fast:
        fast = bool((lens == L).all())
    if not fast:
        STATS["general_path"] += 1
        res_type, deletions = _rows_general(seqs, L, lut, P.MSA_GAP_TOKEN_ID, msa.deletions)
    else:
        codes = (
            np.frombuffer(raw.translate(None, _DELETE), dtype=np.uint8).reshape(M, L) if n_ins else flat.reshape(M, L)
        )
        res_type = lut[codes]
        if msa.deletions is not None:
            deletions = msa.deletions.astype(np.float32)
        elif n_ins == 0:
            deletions = np.zeros((M, L), dtype=np.float32)
        else:
            cins = np.cumsum(insf, dtype=np.int32)
            c = cins[~insf].reshape(M, L)
            before_row = np.zeros(M, dtype=np.int32)
            before_row[1:] = cins[starts[1:] - 1]
            deletions = np.diff(c, axis=1, prepend=before_row[:, None]).astype(np.float32)
    STATS["calls"] += 1
    STATS["rows"] += M
    STATS["chars"] += int(flat.size)
    STATS["seconds_x1000"] += int(1000 * (time.perf_counter() - t0))
    return res_type, deletions


_PAIR = {"checked": False, "off": False}  # `off` is set if the first pairing result differs from upstream's.


def _pairing_tables(taxs, max_pairs, max_total, max_seqs):
    """Compute construct_paired_msa's row table from per-chain taxonomy arrays.

    pairings[c][r] is chain c's MSA row for output row r, or -1 for a gap.
    """
    nC = len(taxs)
    n_c = [int(t.size) for t in taxs]
    e_ci, e_seq, e_tax = [], [], []
    for ci, t in enumerate(taxs):
        if t.size > 1:
            s = np.flatnonzero(t[1:] != -1) + 1
            if s.size:
                e_ci.append(np.full(s.size, ci, dtype=np.int64))
                e_seq.append(s.astype(np.int64))
                e_tax.append(t[s])
    K = 0
    if e_ci:
        E_ci, E_seq, E_tax = np.concatenate(e_ci), np.concatenate(e_seq), np.concatenate(e_tax)
        u_tax, first_idx, inv, cnt = np.unique(E_tax, return_index=True, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1).astype(np.int64)
        # Like upstream, keep taxa with more than one entry, even when all are in one chain.
        kept_ids = np.flatnonzero(cnt > 1)
        K = int(kept_ids.size)
    if K:
        uk = np.unique(inv * nC + E_ci)
        n_distinct = np.bincount(uk // nC, minlength=u_tax.size)
        order = kept_ids[np.lexsort((first_idx[kept_ids], -n_distinct[kept_ids]))]
        rank = np.full(u_tax.size, -1, dtype=np.int64)
        rank[order] = np.arange(K, dtype=np.int64)
        e_rank = rank[inv]
        sel = np.flatnonzero(e_rank >= 0)
        o = sel[np.argsort(e_rank[sel], kind="stable")]
        S_k, S_ci, S_seq = e_rank[o], E_ci[o], E_seq[o]
        n_kc = np.zeros((K, nC), dtype=np.int64)
        np.add.at(n_kc, (S_k, S_ci), 1)
        off_kc = (np.cumsum(n_kc.ravel()) - n_kc.ravel()).reshape(K, nC)
        max_occ = n_kc.max(axis=1)
        R = int(max_occ.sum())
        P_rows = min(R, max(1, int(max_pairs) - 1))  # The query row counts toward `max_pairs`.
        row_k = np.repeat(np.arange(K, dtype=np.int64), max_occ)[:P_rows]
        start_k = np.cumsum(max_occ) - max_occ
        row_j = np.arange(P_rows, dtype=np.int64) - start_k[row_k]
        visited = [S_seq[S_ci == ci] for ci in range(nC)]
    else:
        P_rows = 0
        row_k = row_j = np.zeros(0, dtype=np.int64)
        visited = [np.zeros(0, dtype=np.int64) for _ in range(nC)]
    avail = [np.setdiff1d(np.arange(1, n_c[ci], dtype=np.int64), visited[ci]) for ci in range(nC)]
    vals, flags, consumed = [], [], []
    for ci in range(nC):
        val = np.full(P_rows, -1, dtype=np.int64)
        member = np.zeros(P_rows, dtype=bool)
        if K:
            n_r = n_kc[row_k, ci]
            member = n_r > 0
            if member.any():
                val[member] = S_seq[off_kc[row_k[member], ci] + (row_j[member] % n_r[member])]
        nm = np.flatnonzero(~member)
        A = avail[ci]
        take = min(int(nm.size), int(A.size))
        val[nm[:take]] = A[:take]
        vals.append(val)
        flags.append(member.astype(np.float32))
        consumed.append(take)
    len_after = 1 + P_rows
    max_left = max((int(avail[ci].size) - consumed[ci] for ci in range(nC)), default=0)
    n_left = max(0, min(int(max_total) - len_after, max_left))
    M = min(len_after + n_left, int(max_seqs)) if int(max_seqs) >= 0 else max(0, len_after + n_left + int(max_seqs))
    pairings, paireds = [], []
    for ci in range(nC):
        A = avail[ci]
        pos = consumed[ci] + np.arange(n_left, dtype=np.int64)
        left = (
            np.where(pos < A.size, A[np.minimum(pos, A.size - 1)], -1)
            if (n_left and A.size)
            else np.full(n_left, -1, dtype=np.int64)
        )
        pairings.append(np.concatenate([np.zeros(1, dtype=np.int64), vals[ci], left])[:M])
        paireds.append(
            np.concatenate([np.ones(1, dtype=np.float32), flags[ci], np.zeros(n_left, dtype=np.float32)])[:M]
        )
    return M, pairings, paireds


def _construct_paired_msa_arrays(
    P, chain_msas, chain_query_res_types, token_asym_ids, token_res_ids, letter_to_res_type,
    max_pairs, max_total, max_seqs,
):
    chain_ids = sorted(chain_msas.keys())
    rts, dls, taxs = [], [], []
    for c in chain_ids:
        m = chain_msas.get(c)
        if m is None or m.depth == 0:
            qres = chain_query_res_types[c]
            rts.append(qres[None, :])
            dls.append(np.zeros((1, qres.shape[0]), dtype=np.float32))
            taxs.append(np.full(1, -1, dtype=np.int64))
            continue
        rt, dl = P.msa_to_res_type_and_deletions(m, letter_to_res_type)
        rts.append(rt)
        dls.append(dl)
        taxs.append(
            np.fromiter((P._taxonomy_from_header(e.header) for e in m.entries), dtype=np.int64, count=len(m.entries))
        )
    M, pairings, paireds = _pairing_tables(taxs, max_pairs, max_total, max_seqs)
    T = len(token_asym_ids)
    msa_residues = np.full((M, T), P.MSA_GAP_TOKEN_ID, dtype=np.int64)
    deletion_value = np.zeros((M, T), dtype=np.float32)
    paired_mask = np.zeros((M, T), dtype=np.float32)
    # Fill each chain's token columns with the same values as upstream's per-chain gather.
    for ci, c in enumerate(chain_ids):
        rt, dl = rts[ci], dls[ci]
        Lc = rt.shape[1]
        chain_pairing, chain_paired = pairings[ci], paireds[ci]
        token_mask = token_asym_ids == c
        if not token_mask.any():
            continue
        token_idx = np.flatnonzero(token_mask)
        t0, t1 = int(token_idx[0]), int(token_idx[-1]) + 1
        block = int(token_idx.size) == t1 - t0
        # Modified-residue tokens past the query length read the last column.
        cols = np.minimum(token_res_ids[token_mask], Lc - 1)
        valid_rows = chain_pairing >= 0
        if valid_rows.any():
            if block and int(cols.size) == Lc and np.array_equal(cols, np.arange(Lc)):
                take = np.maximum(chain_pairing, 0)  # Gap rows (index -1) read row 0 and are overwritten below.
                g_rt = rt[take]
                g_dl = dl[take]
                if not valid_rows.all():
                    inv = ~valid_rows
                    g_rt[inv] = P.MSA_GAP_TOKEN_ID
                    g_dl[inv] = 0.0
                msa_residues[:, t0:t1] = g_rt
                deletion_value[:, t0:t1] = g_dl
            else:
                rows = chain_pairing[valid_rows]
                valid_idx = np.flatnonzero(valid_rows)
                msa_residues[np.ix_(valid_idx, token_idx)] = rt[np.ix_(rows, cols)]
                deletion_value[np.ix_(valid_idx, token_idx)] = dl[np.ix_(rows, cols)]
        if block:
            paired_mask[:, t0:t1] = chain_paired[:, None]
        else:
            paired_mask[:, token_mask] = chain_paired[:, None]
    return msa_residues, deletion_value, paired_mask


def construct_paired_msa_vec(
    chain_msas,
    chain_query_res_types,
    token_asym_ids,
    token_res_ids,
    letter_to_res_type=None,
    *,
    max_pairs=8192,
    max_total=16384,
    max_seqs=16384,
):
    """Vectorized drop-in for `paired_msa.construct_paired_msa`.

    The first call is checked against upstream.
    """
    P = _paired_msa()
    if _PAIR["off"]:
        return _ORIG["pair"](
            chain_msas,
            chain_query_res_types,
            token_asym_ids,
            token_res_ids,
            letter_to_res_type,
            max_pairs=max_pairs,
            max_total=max_total,
            max_seqs=max_seqs,
        )
    t0 = time.perf_counter()
    if letter_to_res_type is None:
        letter_to_res_type = P.protein_letter_to_res_type()
    try:
        out = _construct_paired_msa_arrays(
            P, chain_msas, chain_query_res_types, token_asym_ids, token_res_ids, letter_to_res_type,
            max_pairs, max_total, max_seqs,
        )
    except OverflowError:  # Taxonomy ids beyond int64 fall back to upstream, which uses Python ints.
        STATS["pair_fallback"] += 1
        return _ORIG["pair"](
            chain_msas,
            chain_query_res_types,
            token_asym_ids,
            token_res_ids,
            letter_to_res_type,
            max_pairs=max_pairs,
            max_total=max_total,
            max_seqs=max_seqs,
        )
    STATS["pair_calls"] += 1
    STATS["pair_rows"] += int(out[0].shape[0])
    STATS["pair_seconds_x1000"] += int(1000 * (time.perf_counter() - t0))
    if not _PAIR["checked"]:
        _PAIR["checked"] = True
        ref = _ORIG["pair"](
            chain_msas,
            chain_query_res_types,
            token_asym_ids,
            token_res_ids,
            letter_to_res_type,
            max_pairs=max_pairs,
            max_total=max_total,
            max_seqs=max_seqs,
        )
        same = all(a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b) for a, b in zip(out, ref))
        if same:
            STATS["pair_selfcheck_identical"] += 1
        else:
            STATS["pair_selfcheck_mismatch"] += 1
            _PAIR["off"] = True
            return ref
    return out


def enable():
    """Patch both paired_msa functions with the vectorized versions. Idempotent."""
    import ef2_srcguard  # Raise if upstream's source has changed, since both functions reproduce upstream's statements.

    ef2_srcguard.check("fz")
    P = _paired_msa()
    if "fn" not in _ORIG:
        _ORIG["fn"] = P.msa_to_res_type_and_deletions
    if "pair" not in _ORIG:
        _ORIG["pair"] = P.construct_paired_msa
    P.msa_to_res_type_and_deletions = msa_to_res_type_and_deletions_vec
    P.construct_paired_msa = construct_paired_msa_vec
    return describe()


def disable():
    P = _paired_msa()
    if "fn" in _ORIG:
        P.msa_to_res_type_and_deletions = _ORIG["fn"]
    if "pair" in _ORIG:
        P.construct_paired_msa = _ORIG["pair"]
    return True


def active():
    P = _paired_msa()
    return (
        "fn" in _ORIG
        and P.msa_to_res_type_and_deletions is msa_to_res_type_and_deletions_vec
        and "pair" in _ORIG
        and P.construct_paired_msa is construct_paired_msa_vec
    )


def pairing_state():
    if "pair" not in _ORIG or _paired_msa().construct_paired_msa is not construct_paired_msa_vec:
        return "off"
    return "aside" if _PAIR["off"] else "on"


def describe():
    on = "fn" in _ORIG and _paired_msa().msa_to_res_type_and_deletions is msa_to_res_type_and_deletions_vec
    return (
        f"ef2_feats: msa_to_res_type_and_deletions vectorised={'on' if on else 'off'} construct_paired_msa "
        f"vectorised={pairing_state()}"
    )


def stats():
    d = dict(STATS)
    d["seconds"] = d.pop("seconds_x1000", 0) / 1000.0
    d["pair_seconds"] = d.pop("pair_seconds_x1000", 0) / 1000.0
    return d

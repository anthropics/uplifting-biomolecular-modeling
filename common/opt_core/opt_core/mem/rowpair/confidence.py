# The finishing statements below reproduce the Protenix confidence head's single-device statements (Protenix: Copyright ByteDance and
# affiliates, Apache License 2.0, http://www.apache.org/licenses/LICENSE-2.0); this module is a derived work under those terms, and the
# licence text is carried beside it as confidence.PROTENIX_LICENSE.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): the confidence summaries are
# computed from blocks of rows that are split across GPUs.
"""Row-sharded reductions for AF3-style confidence summaries.

PAE and PDE logits [N, N, bins] are processed in row blocks and never held in full. A context is the
token subset that one TM summary covers, such as all tokens, one chain, or a chain pair.

With `finish="exact"`, each context's TM matrix is gathered so that rank 0 can finish with the
single-device code, verbatim, on tensors of the same shapes. With `finish="rowsum"`, rank 0 gathers
per-row sums instead, so the summation order differs from upstream.

`expected_value_rows` and `gpde_from_full` also copy the single-device code.
"""

from __future__ import annotations

import functools
import math  # noqa: F401
from dataclasses import dataclass, field  # noqa: F401
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from . import RowpairRefused
from ._torch import dist, torch
from .dist import (
    Layout,
    all_gather_rows,
    gather_cat_to_rank0,
    gather_cat_to_rank0_host,
    gather_rows_to_rank0,
    is_dist,
    world,
)

__all__ = [
    "FULL", "CHAIN", "PAIR", "FINISHES", "AF3_SUMMARIES", "tm_bin_centers", "tm_d0", "tm_bin_weight",
    "expected_value_rows", "Context", "ChainIndex", "ContextReducer", "RowBlockReducer", "gpde_from_full",
    "max_row_chunk", "per_row_outputs_to_rank0", "gather_single_rows", "gather_cat_to_rank0", "FastContextReducer",
    "BothContextReducer", "context_reducer_for_layout", "conf_reducer_word", "context_labels",
    "ptm_contexts_from_labels", "CONF_REDUCERS", "ENV_CONF_REDUCER", "ENV_CONF_GATHER_MB",
]

FINISHES = ("exact", "rowsum")
# AF3-style summary names. OpenFold3 uses only some of them.
AF3_SUMMARIES = (
    "ptm", "iptm", "chain_ptm", "chain_pair_iptm", "chain_iptm", "chain_pair_iptm_global", "gpde",
    "chain_gpde", "chain_pair_gpde",
)


def _no_grad(fn):
    """Apply torch.no_grad() at call time, since torch is imported lazily."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.no_grad():
            return fn(*args, **kwargs)

    return wrapper


FULL, CHAIN, PAIR = "full", "chain", "pair"


def tm_bin_centers(min_bin: float, max_bin: float, no_bins: int) -> torch.Tensor:
    """Return bin centers as the AF3-style head computes them."""
    bin_width = (max_bin - min_bin) / no_bins
    boundaries = torch.linspace(start=min_bin, end=max_bin - bin_width, steps=no_bins)
    return boundaries + 0.5 * bin_width


def tm_d0(N: int) -> float:
    """Return the TM-score normalization d0(N)."""
    return 1.24 * (max(N, 19) - 15) ** (1 / 3) - 1.8


def tm_bin_weight(N_d: int, centers_cpu: torch.Tensor, device) -> torch.Tensor:
    """Return TM bin weights 1 / (1 + (center / d0(N_d))^2), computed on CPU in fp32."""
    return (1 / (1 + (centers_cpu / tm_d0(N_d)) ** 2)).to(device)


def expected_value_rows(logits_rows: torch.Tensor, centers_dev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return probabilities and expected values for logits [rows, N, bins], adding a batch dim."""
    prob = torch.nn.functional.softmax(logits_rows.unsqueeze(0), dim=-1)
    return prob, prob @ centers_dev


@dataclass
class Context:
    kind: str
    a: int = -1
    b: int = -1
    mask: Optional[torch.Tensor] = None  # bool [N], None for the full context
    N_d: int = 0
    w: Optional[torch.Tensor] = None  # TM bin weights [bins] on device


class ChainIndex:
    """Per-chain masks, sizes and flags, with chain ids remapped to be contiguous."""

    def __init__(self, asym_id: torch.Tensor, has_frame: torch.Tensor, token_is_ligand: Optional[torch.Tensor] = None):
        asym_raw = asym_id.long()
        uniq = torch.unique(asym_raw)
        if len(uniq) != int(asym_raw.max().item()) + 1:
            remap = {old.item(): new for new, old in enumerate(uniq)}
            asym = torch.tensor([remap[x.item()] for x in asym_raw], dtype=torch.long, device=asym_raw.device)
        else:
            asym = asym_raw
        self.N = int(asym.shape[0])
        self.asym_raw = asym_raw
        self.asym = asym
        self.C = int(len(torch.unique(asym)))
        self.masks = [asym == a for a in range(self.C)]
        self.sizes = [int(m.sum().item()) for m in self.masks]
        self.has_frame = has_frame.bool()
        self.chain_has_frame = [bool((self.masks[a] & self.has_frame).any().item()) for a in range(self.C)]
        if token_is_ligand is None:
            token_is_ligand = torch.zeros_like(asym, dtype=torch.bool)
        self.token_is_ligand = token_is_ligand.bool()
        self.chain_is_ligand = [
            bool((self.token_is_ligand[self.masks[a]].sum() >= self.masks[a].sum() // 2).item()) for a in range(self.C)
        ]

    def contexts(self, centers_cpu: torch.Tensor, device) -> List[Context]:
        ctxs = [Context(FULL, N_d=self.N, w=tm_bin_weight(self.N, centers_cpu, device))]
        for a in range(self.C):
            ctxs.append(
                Context(
                    CHAIN,
                    a=a,
                    mask=self.masks[a],
                    N_d=self.sizes[a],
                    w=tm_bin_weight(self.sizes[a], centers_cpu, device),
                )
            )
        for a in range(self.C):
            for b in range(a + 1, self.C):
                n = self.sizes[a] + self.sizes[b]
                ctxs.append(
                    Context(
                        PAIR,
                        a=a,
                        b=b,
                        mask=self.masks[a] | self.masks[b],
                        N_d=n,
                        w=tm_bin_weight(n, centers_cpu, device),
                    )
                )
        return ctxs

    def contexts_lite(self, centers_cpu: torch.Tensor, device) -> List[Context]:
        """Return the same contexts as `contexts`, without masks and with weights shared by size.

        Use them only with `FastContextReducer`, which takes `self.asym` as its labels.
        """
        w_by_n: Dict[int, object] = {}

        def w(n: int):
            t = w_by_n.get(int(n))
            if t is None:
                t = w_by_n[int(n)] = tm_bin_weight(int(n), centers_cpu, device)
            return t

        ctxs = [Context(FULL, N_d=self.N, w=w(self.N))]
        for a in range(self.C):
            ctxs.append(Context(CHAIN, a=a, mask=None, N_d=self.sizes[a], w=w(self.sizes[a])))
        for a in range(self.C):
            for b in range(a + 1, self.C):
                ctxs.append(
                    Context(
                        PAIR, a=a, b=b, mask=None, N_d=self.sizes[a] + self.sizes[b], w=w(self.sizes[a] + self.sizes[b])
                    )
                )
        return ctxs


ENV_CONF_REDUCER = "ROWPAIR_CONF_REDUCER"  # `classic` (default), `fast` or `both`.
# Rank-0 buffer budget per batched gather in `FastContextReducer.finalize`, in MiB (default 512).
ENV_CONF_GATHER_MB = "ROWPAIR_CONF_GATHER_MB"
CONF_REDUCERS = ("classic", "fast", "both")


def context_labels(asym_id, token_mask=None):
    """Return per-token chain labels [N], with -1 for masked-out tokens."""
    asym_l = asym_id.reshape(-1).long()
    if token_mask is None:
        return asym_l.clone()
    tm = token_mask.reshape(-1).to(device=asym_l.device).bool()
    return torch.where(tm, asym_l, torch.full_like(asym_l, -1))


def conf_reducer_word(reducer: Optional[str] = None) -> str:
    """Return the context reducer name from the argument or ROWPAIR_CONF_REDUCER."""
    import os

    word = (reducer if reducer is not None else os.environ.get(ENV_CONF_REDUCER, "")).strip().lower() or "classic"
    if word not in CONF_REDUCERS:
        raise RowpairRefused(f"invalid {ENV_CONF_REDUCER} value {word!r}, expected one of {CONF_REDUCERS}")
    return word


def ptm_contexts_from_labels(
    asym_id,
    token_mask,
    make: Callable,
    *,
    want_full: bool = True,
    want_chain_ptm: bool = True,
    want_chain_pair: bool = True,
    masks: Optional[bool] = None,
    reducer: Optional[str] = None,
):
    """Build TM contexts from one chain-label vector, avoiding per-context host syncs.

    `make(key, n, chains, mask)` builds one context. Chain ids must be non-negative integers.
    Returns (contexts, unique_chains, labels, n_by_chain).
    """
    if masks is None:
        masks = conf_reducer_word(reducer) != "fast"
    asym_flat = asym_id.reshape(-1)
    asym_l = asym_flat.long()
    tm = (
        torch.ones_like(asym_l, dtype=torch.bool)
        if token_mask is None
        else token_mask.reshape(-1).to(device=asym_l.device).bool()
    )
    labels = torch.where(tm, asym_l, torch.full_like(asym_l, -1))
    chain_keys = torch.unique(asym_flat).tolist()  # Keys stay floats if asym_id is a float tensor.
    unique_chains = [int(v) for v in torch.unique(asym_l).tolist()]
    if len(chain_keys) != len(unique_chains):
        raise RowpairRefused(
            f"ptm_contexts_from_labels: asym_id contains non-integer chain ids ({len(chain_keys)} distinct values, "
            f"{len(unique_chains)} as integers)"
        )
    if unique_chains and unique_chains[0] < 0:
        raise RowpairRefused(f"ptm_contexts_from_labels: chain ids must be non-negative, got {unique_chains[0]}")
    cnt = torch.bincount(asym_l[tm], minlength=(unique_chains[-1] + 1) if unique_chains else 1).tolist()
    n_by_chain = {a: (int(cnt[a]) if a < len(cnt) else 0) for a in unique_chains}
    n_full = int(sum(n_by_chain.values()))
    chain_masks = [(asym_l == a) & tm for a in unique_chains] if masks else None
    ctxs = []
    if want_full:
        ctxs.append(make("full", n_full, None, (tm.clone() if masks else None)))
    if want_chain_ptm:
        for ci, (key_a, a) in enumerate(zip(chain_keys, unique_chains)):
            ctxs.append(make(("chain", key_a), n_by_chain[a], (a,), (chain_masks[ci] if masks else None)))
    if want_chain_pair:
        C = len(unique_chains)
        for i in range(C):
            ni = n_by_chain[unique_chains[i]]
            for j in range(i + 1, C):
                ctxs.append(
                    make(
                        ("pair", i, j),
                        ni + n_by_chain[unique_chains[j]],
                        (unique_chains[i], unique_chains[j]),
                        ((chain_masks[i] | chain_masks[j]) if masks else None),
                    )
                )
    return ctxs, unique_chains, labels, n_by_chain


class ContextReducer:
    """Accumulate per-context TM matrices from row blocks and gather them to rank 0.

    `gather` returns a context's matrix on rank 0 as [*lead, n, n] in token order. `form="block"`
    follows OpenFold3's code, except that it reduces the whole block once per weight group, then
    selects rows and columns. `form="sub"` selects them before the weighted sum, in
    OpenFold3's order.
    """

    FORMS = ("auto", "block", "sub")

    def __init__(
        self,
        contexts: Sequence[object],
        r0: int,
        r1: int,
        *,
        bounds: Optional[Sequence[Tuple[int, int]]] = None,
        form: str = "auto",
        allow_unsharded: bool = False,
    ):
        if form not in self.FORMS:
            raise RowpairRefused(f"ContextReducer: form={form!r} not in {self.FORMS}")
        if not allow_unsharded and not is_dist():
            raise RowpairRefused(
                "ContextReducer: requires n_gpu > 1 (no process group found). Pass "
                "allow_unsharded=True to run on a single GPU."
            )
        self.ctxs = list(contexts)
        self.r0, self.r1, self.R = int(r0), int(r1), int(r1) - int(r0)
        self.bounds = [tuple(map(int, b)) for b in bounds] if bounds is not None else None
        self.form = form
        self._next = 0
        self._lead: Optional[Tuple[int, ...]] = None
        self._meta = []  # Per context: token index, size, local rows and weight group.
        self._idx_dev: Dict[Tuple[int, str], object] = {}
        self._pieces: Dict[int, List[object]] = {k: [] for k in range(len(self.ctxs))}
        groups: Dict[object, int] = {}
        for k, ctx in enumerate(self.ctxs):
            mask = getattr(ctx, "mask", None)
            if mask is None:
                N = self._N_of(ctx)
                idx_cpu = torch.arange(N, dtype=torch.long)
            else:
                idx_cpu = mask.detach().to("cpu").bool().nonzero(as_tuple=False).flatten().to(torch.long)
            loc = idx_cpu[(idx_cpu >= self.r0) & (idx_cpu < self.r1)] - self.r0
            gkey = getattr(ctx, "group", None)
            gkey = ("group", gkey) if gkey is not None else ("w", id(ctx.w))
            groups.setdefault(gkey, len(groups))
            self._meta.append(
                dict(idx_cpu=idx_cpu, n=int(idx_cpu.numel()), loc=[int(x) for x in loc.tolist()], group=groups[gkey])
            )

    @classmethod
    def for_layout(cls, contexts: Sequence[object], layout: Layout, **kw) -> "ContextReducer":
        return cls(contexts, layout.r0, layout.r1, bounds=layout.bounds, **kw)

    def _N_of(self, ctx) -> int:
        N = getattr(ctx, "N_d", None) or getattr(ctx, "N", None)
        if not N:
            raise RowpairRefused("ContextReducer: a context with mask=None must carry N_d (the token count)")
        return int(N)

    def n(self, k: int) -> int:
        return self._meta[k]["n"]

    def local_rows(self, k: int) -> List[int]:
        return self._meta[k]["loc"]

    def counts(self, k: int, bounds: Optional[Sequence[Tuple[int, int]]] = None) -> List[int]:
        b = self._bounds(bounds)
        idx = self._meta[k]["idx_cpu"]
        return [int(((idx >= int(q0)) & (idx < int(q1))).sum()) for (q0, q1) in b]

    def _bounds(self, bounds):
        b = bounds if bounds is not None else self.bounds
        if b is None:
            if not is_dist():
                return [(self.r0, self.r1)]
            raise RowpairRefused(
                "ContextReducer: per-rank row bounds are required for a gather (bounds= at construction or at the call)"
            )
        return b

    def _idx_on(self, k: int, device):
        key = (k, str(device))
        t = self._idx_dev.get(key)
        if t is None:
            t = self._meta[k]["idx_cpu"].to(device)
            self._idx_dev[key] = t
        return t

    @staticmethod
    def _rows_t(rows: List[int], i0: int, device):
        return torch.tensor([x - i0 for x in rows], dtype=torch.long, device=device)

    @_no_grad
    def pieces(self, i0: int, i1: int, probs):
        """Yield (k, rows, TM values) for each context k that overlaps local rows [i0, i1)."""
        import bisect

        i0, i1 = int(i0), int(i1)
        w_rows = i1 - i0
        if int(probs.shape[-3]) != w_rows:
            raise RowpairRefused(f"ContextReducer: probs has {int(probs.shape[-3])} rows for block [{i0},{i1})")
        N = int(probs.shape[-2])
        dev = probs.device
        by_group: Dict[int, List[Tuple[int, List[int]]]] = {}
        for k, m in enumerate(self._meta):
            loc = m["loc"]
            lo, hi = bisect.bisect_left(loc, i0), bisect.bisect_left(loc, i1)
            if hi <= lo:
                continue
            by_group.setdefault(m["group"], []).append((k, loc[lo:hi]))
        for g, items in by_group.items():
            w = self.ctxs[items[0][0]].w
            form = self.form
            if form == "auto":
                work = sum(len(rows) * self._meta[k]["n"] for k, rows in items)
                form = "block" if 2 * work >= w_rows * N else "sub"
            if form == "block":
                T = (probs * w).sum(dim=-1)  # [*lead, w_rows, N], computed once per weight group
                for k, rows in items:
                    piece = T if len(rows) == w_rows else T.index_select(-2, self._rows_t(rows, i0, dev))
                    if self._meta[k]["n"] != N:
                        piece = piece.index_select(-1, self._idx_on(k, dev))
                    yield k, rows, piece
                del T
            else:
                for k, rows in items:
                    sub = probs if len(rows) == w_rows else probs.index_select(-3, self._rows_t(rows, i0, dev))
                    if self._meta[k]["n"] != N:
                        sub = sub.index_select(-2, self._idx_on(k, dev))  # [*lead, len(rows), n(k), bins]
                    yield k, rows, (sub * w).sum(dim=-1)
                    del sub

    @_no_grad
    def consume(self, i0: int, i1: int, probs) -> None:
        i0, i1 = int(i0), int(i1)
        if not (i0 == self._next and 0 <= i0 < i1 <= self.R):
            raise RowpairRefused(
                f"ContextReducer.consume: rows [{i0},{i1}) out of order (next expected {self._next}, R={self.R})"
            )
        lead = tuple(int(s) for s in probs.shape[:-3])
        if self._lead is None:
            self._lead = lead
        elif self._lead != lead:
            raise RowpairRefused(
                f"ContextReducer.consume: leading dims {lead} differ from the first block's {self._lead}"
            )
        self._dtype, self._device = probs.dtype, probs.device
        for k, rows, T in self.pieces(i0, i1, probs):
            self._pieces[k].append(T)
        self._next = i1

    @_no_grad
    def gather(self, k: int, bounds: Optional[Sequence[Tuple[int, int]]] = None):
        """Gather context k's [*lead, n(k), n(k)] matrix to rank 0, returning None elsewhere.

        Collective: every rank must call it for the same k in the same order.
        """
        if self._next != self.R:
            raise RowpairRefused(f"ContextReducer.gather: local rows [{self._next},{self.R}) were never consumed")
        counts = self.counts(k, bounds)
        n = self._meta[k]["n"]
        if sum(counts) != n:
            raise RowpairRefused(
                f"ContextReducer.gather: per-rank bounds cover {sum(counts)} of context {k}'s {n} rows (bounds "
                "must partition [0, N) once)"
            )
        lst = self._pieces[k]
        self._pieces[k] = []
        if lst:
            mine = torch.cat(lst, dim=-2)
        else:
            lead = self._lead if self._lead is not None else ()
            dt = getattr(self, "_dtype", None) or torch.float32
            dev = getattr(self, "_device", None) or self.ctxs[k].w.device
            mine = torch.zeros(tuple(lead) + (0, n), dtype=dt, device=dev)
        del lst
        piece = mine.movedim(-2, 0).contiguous()  # [local rows, *lead, n]
        del mine
        full = gather_cat_to_rank0(piece, counts)
        del piece
        if full is None:
            return None
        return full.movedim(0, -2)  # [*lead, n, n]

    @_no_grad
    def finalize(self, finish: Optional[Callable] = None, bounds: Optional[Sequence[Tuple[int, int]]] = None):
        """Gather each context's matrix to rank 0 and apply `finish` if given.

        Collective. Returns {k: result} on rank 0 and None elsewhere.
        """
        P, rank_ = world() if is_dist() else (1, 0)
        out = {} if rank_ == 0 else None
        for k, ctx in enumerate(self.ctxs):
            T = self.gather(k, bounds)
            if rank_ == 0:
                out[k] = finish(k, ctx, T) if finish is not None else T
            del T
        return out

    def index(self, k: int, device=None):
        """Return context k's ascending token indices on `device` (default CPU)."""
        return self._idx_on(k, device if device is not None else "cpu")


_FULL_LABELS = None  # Sentinel for a context that covers all labeled tokens.


class FastContextReducer:
    """ContextReducer variant for contexts that are unions of whole chains.

    Avoids per-context masks and host syncs, and aims to match ContextReducer's values. Tokens
    labeled -1 belong to no context.
    """

    FORMS = ("auto", "block", "sub")

    def __init__(
        self,
        contexts: Sequence[object],
        r0: int,
        r1: int,
        *,
        bounds: Optional[Sequence[Tuple[int, int]]] = None,
        form: str = "auto",
        allow_unsharded: bool = False,
        labels=None,
        gather_bytes: int = 512 << 20,
        cpu_threads=None,
    ):
        import time

        if form not in self.FORMS:
            raise RowpairRefused(f"FastContextReducer: form={form!r} not in {self.FORMS}")
        if not allow_unsharded and not is_dist():
            raise RowpairRefused(
                "FastContextReducer: requires n_gpu > 1 (no process group found). Pass "
                "allow_unsharded=True to run on a single GPU."
            )
        self.ctxs = list(contexts)
        self.r0, self.r1, self.R = int(r0), int(r1), int(r1) - int(r0)
        self.bounds = [tuple(map(int, b)) for b in bounds] if bounds is not None else None
        self.form, self.gather_bytes, self.cpu_threads = form, int(gather_bytes), cpu_threads
        self._next, self._lead, self._dtype, self._device = 0, None, None, None
        self.stats = {
            "index_s": 0.0,
            "consume_s": 0.0,
            "finalize_s": 0.0,
            "gathers": 0,
            "packed_selects": 0,
            "group_passes": 0,
            "context_selects": 0,
        }
        from .dist import cpu_threads as _cpu_threads

        t0 = time.perf_counter()
        with _cpu_threads(cpu_threads):
            self._build(labels)
        self.stats["index_s"] = time.perf_counter() - t0

    @classmethod
    def for_layout(cls, contexts: Sequence[object], layout: Layout, **kw) -> "FastContextReducer":
        return cls(contexts, layout.r0, layout.r1, bounds=layout.bounds, **kw)

    @staticmethod
    def context_labels_of(ctx):
        """Return the context's sorted chain labels, or None for all tokens."""
        ch = getattr(ctx, "chains", None)
        if ch is not None:
            return tuple(sorted(set(int(v) for v in ch)))
        kind = getattr(ctx, "kind", None)
        if kind is not None:
            if kind == CHAIN:
                return (int(ctx.a),)
            if kind == PAIR:
                return tuple(sorted((int(ctx.a), int(ctx.b))))
            if kind == FULL or getattr(ctx, "mask", None) is None:
                return _FULL_LABELS
            raise RowpairRefused(
                f"FastContextReducer: context kind={kind!r} has a mask but no chain structure. Use the classic "
                "ContextReducer for arbitrary token subsets."
            )
        key = getattr(ctx, "key", None)
        if (isinstance(key, str) and key == FULL) or getattr(ctx, "mask", None) is None:
            return _FULL_LABELS
        if isinstance(key, tuple) and len(key) >= 2 and key[0] == CHAIN:
            return (int(key[1]),)
        raise RowpairRefused(
            f"FastContextReducer: context {key!r} has a mask but no chain structure (`chains=`). Build the contexts "
            "with confidence.ptm_contexts_from_labels, or set ROWPAIR_CONF_REDUCER=classic."
        )

    def _build(self, labels) -> None:
        ctxs = self.ctxs
        if labels is not None:
            if hasattr(labels, "detach"):
                lab_list = [int(v) for v in labels.detach().reshape(-1).to("cpu").tolist()]
            else:
                lab_list = [int(v) for v in labels]
            self.N = len(lab_list)
        else:
            N = None
            for ctx in ctxs:
                m = getattr(ctx, "mask", None)
                N = int(m.numel()) if m is not None else (getattr(ctx, "N_d", None) or getattr(ctx, "N", None))
                if N:
                    break
            if not N:
                raise RowpairRefused("FastContextReducer: labels=None and no context sets N (mask or N_d)")
            self.N = int(N)
            lab_list = None
        pos: Dict[int, List[int]] = {}
        if lab_list is None:
            pos[0] = list(range(self.N))
            self._all_valid = True
        else:
            for i, v in enumerate(lab_list):
                if v >= 0:
                    lst = pos.get(v)
                    if lst is None:
                        pos[v] = [i]
                    else:
                        lst.append(i)
            self._all_valid = all(v >= 0 for v in lab_list)
        self._pos = pos
        self._nlab = {v: len(p) for v, p in pos.items()}
        self._n_valid = sum(self._nlab.values())
        # Group contexts that share weights, as ContextReducer does.
        groups: Dict[object, int] = {}
        self._labs, self._n, self._g = [], [], []
        by_label: Dict[int, List[int]] = {}
        fulls: List[int] = []
        for k, ctx in enumerate(ctxs):
            labs = self.context_labels_of(ctx)
            if labs is not _FULL_LABELS and lab_list is None:
                raise RowpairRefused(
                    f"FastContextReducer: context {k} refers to chains {labs} but labels= was not given"
                )
            if labs is _FULL_LABELS:
                n = self._n_valid
                fulls.append(k)
            else:
                n = sum(self._nlab.get(v, 0) for v in labs)
                for v in labs:
                    by_label.setdefault(v, []).append(k)
            gkey = getattr(ctx, "group", None)
            gkey = ("group", gkey) if gkey is not None else ("w", id(ctx.w))
            groups.setdefault(gkey, len(groups))
            self._labs.append(labs)
            self._n.append(int(n))
            self._g.append(groups[gkey])
        self._fulls, self._by_label = fulls, by_label
        self._w_of_group: Dict[int, object] = {}
        for k in range(len(ctxs)):
            self._w_of_group.setdefault(self._g[k], ctxs[k].w)
        # Split this rank's rows into runs of one label, skipping unlabeled rows.
        if lab_list is None:
            self._runs = [(0, self.R, 0)] if self.R > 0 else []
        else:
            loc = lab_list[self.r0 : self.r1]
            runs, i = [], 0
            while i < len(loc):
                j, v = i + 1, loc[i]
                while j < len(loc) and loc[j] == v:
                    j += 1
                if v >= 0:
                    runs.append((i, j, int(v)))
                i = j
            self._runs = runs
        self._run_starts = [r[0] for r in self._runs]
        self._labels_here = sorted(set(v for (_lo, _hi, v) in self._runs))
        self._members: Dict[Tuple[int, int], List[int]] = {}
        self._off: Dict[Tuple[int, int], Dict[int, int]] = {}
        self._L: Dict[Tuple[int, int], int] = {}
        self._refs: Dict[Tuple[int, int], int] = {}
        self._cols_dev: Dict[Tuple[int, int, str], object] = {}
        self._lab_dev: Dict[Tuple[int, str], object] = {}
        self._kidx_dev: Dict[Tuple[int, str], object] = {}
        self._idx_cpu: Dict[int, Optional[List[int]]] = {}
        self._counts_cache: Dict[tuple, Dict[int, List[int]]] = {}
        self._groups_of_label: Dict[int, List[int]] = {}
        self._devs = set()
        self._store: Dict[Tuple[int, int], List[Tuple[int, int, object]]] = {}
        self._kstore: Dict[int, List[Tuple[int, object]]] = {}

    def labels_of(self, k: int):
        return self._labs[k]

    def n(self, k: int) -> int:
        return self._n[k]

    def _groups_for(self, v: int) -> List[int]:
        gs = self._groups_of_label.get(v)
        if gs is None:
            seen, gs = set(), []
            for k in sorted(self._fulls + self._by_label.get(v, [])):
                g = self._g[k]
                if g not in seen:
                    seen.add(g)
                    gs.append(g)
            self._groups_of_label[v] = gs
        return gs

    def _members_of(self, v: int, g: int) -> List[int]:
        key = (v, g)
        m = self._members.get(key)
        if m is None:
            m = sorted(
                [k for k in self._fulls if self._g[k] == g] + [k for k in self._by_label.get(v, []) if self._g[k] == g]
            )
            self._members[key] = m
            off, o = {}, 0
            for k in m:
                off[k] = o
                o += self._n[k]
            self._off[key], self._L[key] = off, o
            self._refs[key] = len(m)
        return m

    def _idx_list(self, k: int) -> Optional[List[int]]:
        """Return context k's ascending token indices, or None for all of [0, N)."""
        if k in self._idx_cpu:
            return self._idx_cpu[k]
        labs = self._labs[k]
        if labs is _FULL_LABELS:
            lst = None if self._all_valid else sorted(x for p in self._pos.values() for x in p)
        elif len(labs) == 1:
            lst = self._pos.get(labs[0], [])
        else:
            ps = sorted((p for p in (self._pos.get(v, []) for v in labs) if p), key=lambda p: p[0])
            if all(ps[i][-1] < ps[i + 1][0] for i in range(len(ps) - 1)):
                lst = [x for p in ps for x in p]  # Disjoint ascending ranges, so the concatenation is sorted.
            else:
                lst = sorted(x for p in ps for x in p)
        self._idx_cpu[k] = lst
        return lst

    def index(self, k: int, device=None):
        """Return context k's ascending token indices on `device`."""
        dev = device if device is not None else (self._device or "cpu")
        t = self._context_index_dev(k, dev, cache=False)
        return torch.arange(self.N, dtype=torch.long, device=dev) if t is None else t

    def _label_index_dev(self, v: int, device):
        key = (v, str(device))
        t = self._lab_dev.get(key)
        if t is None:
            t = torch.tensor(self._pos.get(v, []), dtype=torch.long, device=device)
            self._lab_dev[key] = t
            self._devs.add(str(device))
        return t

    def _context_index_dev(self, k: int, device, cache: bool = True):
        """Return context k's column index on `device`, or None for all tokens."""
        key = (k, str(device))
        if key in self._kidx_dev:
            return self._kidx_dev[key]
        labs = self._labs[k]
        if labs is _FULL_LABELS:
            if self._all_valid:
                t = None
            else:
                fkey = ("full", str(device))
                t = self._lab_dev.get(fkey)
                if t is None:
                    t = torch.tensor(self._idx_list(k), dtype=torch.long, device=device)
                    self._lab_dev[fkey] = t
                    self._devs.add(str(device))
        elif len(labs) == 1:
            t = self._label_index_dev(labs[0], device)
        else:
            ps = sorted(((v, self._pos.get(v, [])) for v in labs if self._pos.get(v)), key=lambda vp: vp[1][0])
            parts = [self._label_index_dev(v, device) for v, _p in ps]
            if not parts:
                t = torch.zeros((0,), dtype=torch.long, device=device)
            else:
                t = torch.cat(parts) if len(parts) > 1 else parts[0]
                if not all(ps[i][1][-1] < ps[i + 1][1][0] for i in range(len(ps) - 1)):
                    t = torch.sort(t).values  # Interleaved chains need sorting to restore token order.
        if cache:
            self._kidx_dev[key] = t
            self._devs.add(str(device))
        return t

    def _cols(self, v: int, g: int, device):
        """Return the concatenated column indices of group g's contexts that include label v.

        A result of False means no column selection is needed.
        """
        key = (v, g, str(device))
        t = self._cols_dev.get(key)
        if t is None:
            m = self._members_of(v, g)
            if len(m) == 1 and self._idx_list(m[0]) is None:
                t = False
            else:
                parts = []
                for k in m:
                    lst = self._idx_list(k)
                    parts.append(
                        torch.arange(self.N, dtype=torch.long) if lst is None else torch.tensor(lst, dtype=torch.long)
                    )
                t = (torch.cat(parts) if len(parts) > 1 else parts[0]).to(device)
            self._cols_dev[key] = t
            self._devs.add(str(device))
        return t

    def counts(self, k: int, bounds: Optional[Sequence[Tuple[int, int]]] = None) -> List[int]:
        import bisect

        b = self._bounds(bounds)
        key = tuple(b)
        tab = self._counts_cache.get(key)
        if tab is None:
            tab = {
                v: [bisect.bisect_left(p, q1) - bisect.bisect_left(p, q0) for (q0, q1) in b]
                for v, p in self._pos.items()
            }
            self._counts_cache[key] = tab
        labs = self._labs[k]
        out = [0] * len(b)
        for v in self._pos.keys() if labs is _FULL_LABELS else labs:
            c = tab.get(v)
            if c is not None:
                for q in range(len(b)):
                    out[q] += c[q]
        return out

    def _bounds(self, bounds):
        b = bounds if bounds is not None else self.bounds
        if b is None:
            if not is_dist():
                return [(self.r0, self.r1)]
            raise RowpairRefused(
                "FastContextReducer: per-rank row bounds are required for a gather (bounds= at "
                "construction or at the call)"
            )
        return [tuple(map(int, x)) for x in b]

    def local_rows(self, k: int) -> List[int]:
        labs = self._labs[k]
        rows: List[int] = []
        for lo, hi, v in self._runs:
            if labs is _FULL_LABELS or v in labs:
                rows.extend(range(lo, hi))
        return rows

    def _block_runs(self, i0: int, i1: int) -> List[Tuple[int, int, int]]:
        """Return the label runs [(lo, hi, label)] of local block [i0, i1)."""
        import bisect

        out = []
        j = max(0, bisect.bisect_right(self._run_starts, i0) - 1)
        while j < len(self._runs):
            lo, hi, v = self._runs[j]
            if lo >= i1:
                break
            a, b = max(lo, i0), min(hi, i1)
            if b > a:
                out.append((a, b, v))
            j += 1
        return out

    def _active(self, runs) -> List[Tuple[int, List[Tuple[int, int]]]]:
        """Return [(k, row ranges)] for contexts with rows in the block, sorted by k."""
        per_k: Dict[int, List[Tuple[int, int]]] = {}
        if runs:
            for k in self._fulls:
                per_k[k] = [(lo, hi) for (lo, hi, _v) in runs]
        for lo, hi, v in runs:
            for k in self._by_label.get(v, []):
                per_k.setdefault(k, []).append((lo, hi))
        return sorted(per_k.items())

    def _plan(self, i0: int, i1: int, probs):
        """Choose the `block` or `sub` form for each weight group in rows [i0, i1)."""
        w_rows, N = i1 - i0, int(probs.shape[-2])
        runs = self._block_runs(i0, i1)
        active = self._active(runs)
        by_group: Dict[int, List[Tuple[int, List[Tuple[int, int]]]]] = {}
        for k, rk in active:
            by_group.setdefault(self._g[k], []).append((k, rk))
        plan = []
        for g, items in by_group.items():
            form = self.form
            # Same rule as ContextReducer: `block` when the contexts cover at least half of w_rows * N.
            if form == "auto":
                work = sum(sum(hi - lo for lo, hi in rk) * self._n[k] for k, rk in items)
                form = "block" if 2 * work >= w_rows * N else "sub"
            plan.append((g, form, items))
        return runs, plan

    def _rows_view(self, probs, i0: int, i1: int, rk: List[Tuple[int, int]], dim: int):
        """Select the row ranges `rk` along `dim`, copying only if they are not adjacent."""
        merged: List[List[int]] = []
        for lo, hi in rk:  # Adjacent runs merge into one slice.
            if merged and merged[-1][1] == lo:
                merged[-1][1] = hi
            else:
                merged.append([lo, hi])
        if len(merged) == 1 and merged[0][0] == i0 and merged[0][1] == i1:
            return probs
        if len(merged) == 1:
            return probs.narrow(dim, merged[0][0] - i0, merged[0][1] - merged[0][0])
        return torch.cat([probs.narrow(dim, lo - i0, hi - lo) for lo, hi in merged], dim=dim)

    def _sub_piece(self, k: int, rk, i0: int, i1: int, probs, w):
        sub = self._rows_view(probs, i0, i1, rk, -3)
        idx = self._context_index_dev(k, probs.device)
        if idx is not None:
            sub = sub.index_select(-2, idx)
            self.stats["context_selects"] += 1
        return (sub * w).sum(dim=-1)

    def _packed(self, g: int, items, runs, i0: int, i1: int, probs, w):
        T = (probs * w).sum(dim=-1)
        self.stats["group_passes"] += 1
        full_in_g = any(self._g[k] == g for k in self._fulls)
        out = []
        for lo, hi, v in runs:
            if not full_in_g and not any(self._g[k] == g for k in self._by_label.get(v, [])):
                continue
            cols = self._cols(v, g, probs.device)
            rows = T if (lo == i0 and hi == i1) else T.narrow(-2, lo - i0, hi - lo)
            if cols is False:
                piece = rows
            else:
                piece = rows.index_select(-1, cols)
                self.stats["packed_selects"] += 1
            out.append((lo, hi, v, piece))
        del T
        return out

    @_no_grad
    def pieces(self, i0: int, i1: int, probs):
        """Yield the same tuples as ContextReducer.pieces."""
        i0, i1 = int(i0), int(i1)
        if int(probs.shape[-3]) != i1 - i0:
            raise RowpairRefused(f"FastContextReducer: probs has {int(probs.shape[-3])} rows for block [{i0},{i1})")
        runs, plan = self._plan(i0, i1, probs)
        for g, form, items in plan:
            w = self._w_of_group[g]
            if form == "block":
                packs = {(lo, v): piece for (lo, hi, v, piece) in self._packed(g, items, runs, i0, i1, probs, w)}
                labels_at = {lo: v for (lo, hi, v) in runs}
                for k, rk in items:
                    parts = []
                    for lo, hi in rk:
                        v = labels_at[lo]
                        parts.append(packs[(lo, v)].narrow(-1, self._off[(v, g)][k], self._n[k]))
                    rows = [r for lo, hi in rk for r in range(lo, hi)]
                    yield k, rows, (parts[0] if len(parts) == 1 else torch.cat(parts, dim=-2))
                del packs
            else:
                for k, rk in items:
                    yield k, [r for lo, hi in rk for r in range(lo, hi)], self._sub_piece(k, rk, i0, i1, probs, w)

    @_no_grad
    def consume(self, i0: int, i1: int, probs) -> None:
        import time

        t0 = time.perf_counter()
        i0, i1 = int(i0), int(i1)
        if not (i0 == self._next and 0 <= i0 < i1 <= self.R):
            raise RowpairRefused(
                f"FastContextReducer.consume: rows [{i0},{i1}) out of order (next expected {self._next}, R={self.R})"
            )
        if int(probs.shape[-3]) != i1 - i0:
            raise RowpairRefused(f"FastContextReducer: probs has {int(probs.shape[-3])} rows for block [{i0},{i1})")
        lead = tuple(int(s) for s in probs.shape[:-3])
        if self._lead is None:
            self._lead = lead
        elif self._lead != lead:
            raise RowpairRefused(
                f"FastContextReducer.consume: leading dims {lead} differ from the first block's {self._lead}"
            )
        self._dtype, self._device = probs.dtype, probs.device
        runs, plan = self._plan(i0, i1, probs)
        for g, form, items in plan:
            w = self._w_of_group[g]
            if form == "block":
                for lo, hi, v, piece in self._packed(g, items, runs, i0, i1, probs, w):
                    self._members_of(v, g)
                    self._store.setdefault((v, g), []).append((lo, hi, piece))
            else:
                for k, rk in items:
                    self._kstore.setdefault(k, []).append((rk[0][0], self._sub_piece(k, rk, i0, i1, probs, w)))
        self._next = i1
        self.stats["consume_s"] += time.perf_counter() - t0

    def _mine(self, k: int):
        labs, g, n = self._labs[k], self._g[k], self._n[k]
        segs = list(self._kstore.get(k, []))
        for v in self._labels_here if labs is _FULL_LABELS else labs:
            lst = self._store.get((v, g))
            if not lst:
                continue
            off = self._off[(v, g)][k]
            for lo, hi, piece in lst:
                segs.append((lo, piece.narrow(-1, off, n)))
        segs.sort(key=lambda s: s[0])
        if not segs:
            lead = self._lead if self._lead is not None else ()
            dt = self._dtype or torch.float32
            dev = self._device or self.ctxs[k].w.device
            return torch.zeros(tuple(lead) + (0, n), dtype=dt, device=dev)
        return segs[0][1] if len(segs) == 1 else torch.cat([p for _lo, p in segs], dim=-2)

    def _release(self, k: int) -> None:
        self._kstore.pop(k, None)
        for d in list(self._devs):
            self._kidx_dev.pop((k, d), None)
        labs, g = self._labs[k], self._g[k]
        for v in self._labels_here if labs is _FULL_LABELS else labs:
            key = (v, g)
            if key in self._refs:
                self._refs[key] -= 1
                if self._refs[key] <= 0:
                    self._store.pop(key, None)
                    self._refs.pop(key, None)
                    for d in list(self._devs):
                        self._cols_dev.pop((v, g, d), None)

    @_no_grad
    def gather(self, k: int, bounds: Optional[Sequence[Tuple[int, int]]] = None):
        """Gather context k's [*lead, n_k, n_k] matrix to rank 0. Collective."""
        if self._next != self.R:
            raise RowpairRefused(f"FastContextReducer.gather: local rows [{self._next},{self.R}) were never consumed")
        counts = self.counts(k, bounds)
        n = self._n[k]
        if sum(counts) != n:
            raise RowpairRefused(
                f"FastContextReducer.gather: per-rank bounds cover {sum(counts)} of context {k}'s {n} rows (bounds "
                "must partition [0, N) once)"
            )
        mine = self._mine(k)
        piece = mine.movedim(-2, 0).contiguous()
        del mine
        self._release(k)
        full = gather_cat_to_rank0(piece, counts)
        self.stats["gathers"] += 1
        del piece
        if full is None:
            return None
        return full.movedim(0, -2)

    @_no_grad
    def finalize(self, finish: Optional[Callable] = None, bounds: Optional[Sequence[Tuple[int, int]]] = None):
        """Gather every context to rank 0 in batches and apply `finish`. Collective."""
        import time

        t0 = time.perf_counter()
        if self._next != self.R:
            raise RowpairRefused(f"FastContextReducer.finalize: local rows [{self._next},{self.R}) were never consumed")
        P, rank_ = world() if is_dist() else (1, 0)
        b = self._bounds(bounds)
        if len(b) != P:
            if P == 1:
                b = [(self.r0, self.r1)]
            else:
                raise RowpairRefused(f"FastContextReducer.finalize: expected {P} bounds (one per rank), got {len(b)}")
        out = {} if rank_ == 0 else None
        K = len(self.ctxs)
        lead = tuple(self._lead) if self._lead is not None else ()
        L = 1
        for s in lead:
            L *= int(s)
        esz = torch.empty((), dtype=self._dtype or torch.float32).element_size()
        from .dist import cpu_threads as _cpu_threads

        with _cpu_threads(self.cpu_threads):
            k = 0
            while k < K:
                batch, byt = [], 0
                while k < K:
                    bk = self._n[k] * self._n[k] * L * esz
                    if batch and byt + bk > self.gather_bytes:
                        break
                    batch.append(k)
                    byt += bk
                    k += 1
                    if byt >= self.gather_bytes:
                        break
                cnts = {kk: self.counts(kk, b) for kk in batch}
                for kk in batch:
                    if sum(cnts[kk]) != self._n[kk]:
                        raise RowpairRefused(
                            f"FastContextReducer.finalize: bounds cover {sum(cnts[kk])} of context {kk}'s "
                            f"{self._n[kk]} rows (bounds must partition [0, N) once)"
                        )
                parts = []
                for kk in batch:
                    mine = self._mine(kk)
                    parts.append(mine.movedim(-2, 0).contiguous().reshape(-1))
                    del mine
                    self._release(kk)
                if parts:
                    flat = parts[0] if len(parts) == 1 else torch.cat(parts)
                else:
                    flat = torch.zeros((0,), dtype=self._dtype or torch.float32, device=self._device or "cpu")
                del parts
                lens = [sum(cnts[kk][q] * L * self._n[kk] for kk in batch) for q in range(P)]
                if int(flat.numel()) != lens[rank_]:
                    raise RowpairRefused(
                        f"FastContextReducer.finalize: rank {rank_} packed {int(flat.numel())} elements "
                        f"!= expected {lens[rank_]}"
                    )
                full = gather_cat_to_rank0(flat, lens)
                self.stats["gathers"] += 1
                del flat
                if rank_ == 0:
                    seg = [0] * P
                    for q in range(1, P):
                        seg[q] = seg[q - 1] + lens[q - 1]
                    o_in = [0] * P
                    for kk in batch:
                        nk = self._n[kk]
                        rows = []
                        for q in range(P):
                            c = cnts[kk][q]
                            if c > 0:
                                s0 = seg[q] + o_in[q]
                                rows.append(full[s0 : s0 + c * L * nk].view((c,) + lead + (nk,)))
                            o_in[q] += c * L * nk
                        if not rows:
                            Tk = full.new_zeros((0,) + lead + (nk,))
                        else:
                            Tk = rows[0] if len(rows) == 1 else torch.cat(rows, dim=0)
                        T = Tk.movedim(0, -2)  # [*lead, n_k, n_k], with ContextReducer.gather's strides.
                        out[kk] = finish(kk, self.ctxs[kk], T) if finish is not None else T
                        del T, Tk, rows
                del full
        self.stats["finalize_s"] = time.perf_counter() - t0
        if is_dist():
            from .evidence import record_schedule

            record_schedule(
                conf_gathers=int(self.stats["gathers"]), conf_finalize_s=round(float(self.stats["finalize_s"]), 3)
            )
        return out


class BothContextReducer:
    """Run the classic and fast context reducers together and report any mismatch.

    Callers get the classic results. `finalize` completes its collectives before raising on a mismatch.
    """

    def __init__(self, classic: ContextReducer, fast: FastContextReducer):
        self.classic, self.fast = classic, fast
        self.ctxs = classic.ctxs
        self.r0, self.r1, self.R, self.bounds = classic.r0, classic.r1, classic.R, classic.bounds
        self.mismatch = {"n": 0, "counts": 0, "local_rows": 0, "pieces": 0, "T": 0, "strides": 0}
        self._notes: List[str] = []
        for k in range(len(self.ctxs)):
            if classic.n(k) != fast.n(k):
                self._miss("n", f"context {k}: n classic={classic.n(k)} fast={fast.n(k)}")
            if classic.local_rows(k) != fast.local_rows(k):
                self._miss("local_rows", f"context {k}: local rows differ")

    def _miss(self, kind: str, note: str) -> None:
        self.mismatch[kind] += 1
        if len(self._notes) < 20:
            self._notes.append(note)
        from .dist import comm

        comm().log(f"[confidence] ROWPAIR_CONF_REDUCER=both MISMATCH {kind}: {note}")

    @property
    def stats(self):
        return self.fast.stats

    def n(self, k: int) -> int:
        return self.classic.n(k)

    def local_rows(self, k: int) -> List[int]:
        return self.classic.local_rows(k)

    def labels_of(self, k: int):
        return self.fast.labels_of(k)

    def index(self, k: int, device=None):
        return self.fast.index(k, device)

    def counts(self, k: int, bounds=None) -> List[int]:
        a, b = self.classic.counts(k, bounds), self.fast.counts(k, bounds)
        if a != b:
            self._miss("counts", f"context {k}: counts classic={a} fast={b}")
        return a

    def _compare_pieces(self, i0: int, i1: int, probs) -> list:
        pa = [(k, rows, T) for k, rows, T in self.classic.pieces(i0, i1, probs)]
        pb = {k: (rows, T) for k, rows, T in self.fast.pieces(i0, i1, probs)}
        ka = [k for k, _r, _t in pa]
        if set(ka) != set(pb):
            self._miss(
                "pieces", f"block [{i0},{i1}): active contexts classic={sorted(ka)[:8]}... fast={sorted(pb)[:8]}..."
            )
        for k, rows, T in pa:
            got = pb.get(k)
            if got is None or got[0] != rows or tuple(got[1].shape) != tuple(T.shape) or not torch.equal(got[1], T):
                self._miss("pieces", f"block [{i0},{i1}) context {k}: piece differs")
        return pa

    @_no_grad
    def pieces(self, i0: int, i1: int, probs):
        for k, rows, T in self._compare_pieces(int(i0), int(i1), probs):
            yield k, rows, T

    @_no_grad
    def consume(self, i0: int, i1: int, probs) -> None:
        self._compare_pieces(int(i0), int(i1), probs)
        self.classic.consume(i0, i1, probs)
        self.fast.consume(i0, i1, probs)

    @_no_grad
    def gather(self, k: int, bounds=None):
        Ta = self.classic.gather(k, bounds)
        Tb = self.fast.gather(k, bounds)
        if Ta is not None:
            if Tb is None or tuple(Ta.shape) != tuple(Tb.shape) or not torch.equal(Ta, Tb):
                self._miss("T", f"context {k}: gathered matrix differs")
            elif tuple(Ta.stride()) != tuple(Tb.stride()):
                self._miss("strides", f"context {k}: strides classic={tuple(Ta.stride())} fast={tuple(Tb.stride())}")
        del Tb
        return Ta

    def total_mismatches(self) -> int:
        return int(sum(self.mismatch.values()))

    @_no_grad
    def finalize(self, finish: Optional[Callable] = None, bounds=None):
        import time

        t0 = time.perf_counter()
        P, rank_ = world() if is_dist() else (1, 0)
        out = {} if rank_ == 0 else None
        for k, ctx in enumerate(self.ctxs):
            T = self.gather(k, bounds)
            if rank_ == 0:
                out[k] = finish(k, ctx, T) if finish is not None else T
            del T
        n_bad = self.total_mismatches()
        if is_dist():
            from .evidence import record_schedule

            record_schedule(
                conf_reducer_mismatch=n_bad,
                conf_gathers=2 * len(self.ctxs),
                conf_finalize_s=round(time.perf_counter() - t0, 3),
            )
        if n_bad:
            raise RowpairRefused(
                "ROWPAIR_CONF_REDUCER=both: FastContextReducer and ContextReducer results differ on this rank. "
                f"Mismatches: {dict(self.mismatch)}. First: {self._notes[:3]}"
            )
        return out


def context_reducer_for_layout(
    contexts: Sequence[object],
    layout: Layout,
    *,
    form: str = "auto",
    labels=None,
    reducer: Optional[str] = None,
    gather_bytes: Optional[int] = None,
    cpu_threads=None,
    allow_unsharded: bool = False,
):
    """Build the TM-context reducer named by `reducer` or ROWPAIR_CONF_REDUCER.

    `classic` (default) is ContextReducer, `fast` is FastContextReducer, and `both` runs the two and
    reports mismatches.
    """
    import time

    word = conf_reducer_word(reducer)
    if gather_bytes is None:
        from .dist import env_float

        gather_bytes = int(env_float(ENV_CONF_GATHER_MB, 512.0) * (1 << 20))
    t0 = time.perf_counter()
    if word == "classic":
        red = ContextReducer.for_layout(contexts, layout, form=form, allow_unsharded=allow_unsharded)
    elif word == "fast":
        red = FastContextReducer.for_layout(
            contexts,
            layout,
            form=form,
            allow_unsharded=allow_unsharded,
            labels=labels,
            gather_bytes=gather_bytes,
            cpu_threads=cpu_threads,
        )
    else:
        red = BothContextReducer(
            ContextReducer.for_layout(contexts, layout, form=form, allow_unsharded=allow_unsharded),
            FastContextReducer.for_layout(
                contexts,
                layout,
                form=form,
                allow_unsharded=allow_unsharded,
                labels=labels,
                gather_bytes=gather_bytes,
                cpu_threads=cpu_threads,
            ),
        )
    index_s = time.perf_counter() - t0
    if is_dist():
        from .evidence import record_schedule, schedule

        facts = {"conf_reducer": word, "conf_ctx": len(red.ctxs), "conf_index_s": round(index_s, 3)}
        if "rank_threads" not in schedule():
            facts["rank_threads"] = int(torch.get_num_threads())
        record_schedule(**facts)
    return red


class RowBlockReducer:
    """Accumulate AF3-style confidence summaries from one sample's global rows [r0, r1)."""

    def __init__(
        self,
        chains: ChainIndex,
        r0: int,
        r1: int,
        device,
        *,
        pae_bins=(0.0, 32.0, 64),
        pde_bins=(0.0, 32.0, 64),
        finish: str = "exact",
        eps: float = 1e-8,
        keep_value_rows: bool = True,
        stats: Optional[Sequence[str]] = None,
        allow_unsharded: bool = False,
        host_block_bytes: int = 64 << 20,
    ):
        if finish not in FINISHES:
            raise RowpairRefused(f"RowBlockReducer: finish={finish!r} not in {FINISHES}")
        if not allow_unsharded and not is_dist():
            raise RowpairRefused(
                "RowBlockReducer: requires n_gpu > 1 (no process group found). Pass "
                "allow_unsharded=True to run on a single GPU."
            )
        self.stats = tuple(AF3_SUMMARIES if stats is None else stats)
        bad = [s for s in self.stats if s not in AF3_SUMMARIES]
        if bad:
            raise RowpairRefused(f"RowBlockReducer: stats {bad} are not in the AF3-family summary set {AF3_SUMMARIES}")
        from .evidence import record_schedule

        record_schedule(conf_finish=finish)
        self.chains, self.r0, self.r1, self.R = chains, int(r0), int(r1), int(r1 - r0)
        self.N, self.finish, self.eps = chains.N, finish, eps
        self.device = torch.device(device)
        self.pae_bins, self.pde_bins = tuple(pae_bins), tuple(pde_bins)
        self.centers_pae_cpu = tm_bin_centers(*self.pae_bins)
        self.centers_pde_cpu = tm_bin_centers(*self.pde_bins)
        self.centers_pae = self.centers_pae_cpu.to(self.device)
        self.centers_pde = self.centers_pde_cpu.to(self.device)
        self.ctxs = chains.contexts(self.centers_pae_cpu, self.device)
        self.keep_value_rows = keep_value_rows
        self.host_block_bytes = int(host_block_bytes)
        N, R = self.N, self.R
        if keep_value_rows:
            self.pae_rows_f16 = torch.empty((R, N), dtype=torch.float16, device=self.device)
            self.pde_rows_f16 = torch.empty((R, N), dtype=torch.float16, device=self.device)
            self.contact_rows_f16 = torch.empty((R, N), dtype=torch.float16, device=self.device)
        # The `sub` form follows the single-device head's order of operations.
        self._tm = ContextReducer(self.ctxs, self.r0, self.r1, form="sub", allow_unsharded=True)
        if finish == "exact":
            self.pde_rows_f32 = torch.empty((R, N), dtype=torch.float32, device=self.device)
            self.contact_rows_f32 = torch.empty((R, N), dtype=torch.float32, device=self.device)
        else:
            C = chains.C
            self.rs_num: Dict[int, List[torch.Tensor]] = {k: [] for k in range(len(self.ctxs))}
            self.rs_full_mean_num: List[torch.Tensor] = []
            self.gp_num = torch.zeros((R, C), dtype=torch.float32, device=self.device)
            self.gp_den = torch.zeros((R, C), dtype=torch.float32, device=self.device)
        self._next = self.r0

    @_no_grad
    def consume(
        self, c0: int, c1: int, pae_logits_rows: torch.Tensor, pde_logits_rows: torch.Tensor, contact_rows: torch.Tensor
    ) -> None:
        """Process PAE/PDE logits [c, N, bins] and contacts [c, N] for global rows [c0, c1)."""
        if not (c0 == self._next and self.r0 <= c0 < c1 <= self.r1):
            raise RowpairRefused("rowpair.confidence: check failed: " + repr(((c0, c1, self._next, self.r0, self.r1))))
        c = c1 - c0
        if not (pae_logits_rows.shape[0] == c and pae_logits_rows.shape[1] == self.N):
            raise RowpairRefused("rowpair.confidence: check failed: pae_logits_rows must have shape [c1 - c0, N, bins]")
        if not (pae_logits_rows.numel() < 2**31):
            raise RowpairRefused(
                "rowpair.confidence: check failed: "
                + repr(("row block too large for int32 indexing (c * N * bins must be < 2**31)"))
            )
        lo, hi = c0 - self.r0, c1 - self.r0
        dev_type = "cuda" if pae_logits_rows.is_cuda else "cpu"
        with torch.autocast(device_type=dev_type, enabled=False):
            pae_logits_rows = pae_logits_rows.to(torch.float32)
            pde_logits_rows = pde_logits_rows.to(torch.float32)
            contact_rows = contact_rows.to(torch.float32)
            pde_prob, pde_val = expected_value_rows(pde_logits_rows, self.centers_pde)
            del pde_prob
            pae_prob, pae_val = expected_value_rows(pae_logits_rows, self.centers_pae)
            if self.keep_value_rows:
                self.pae_rows_f16[lo:hi] = pae_val[0].to(torch.float16)
                self.pde_rows_f16[lo:hi] = pde_val[0].to(torch.float16)
                self.contact_rows_f16[lo:hi] = contact_rows.to(torch.float16)
            if self.finish == "exact":
                self.pde_rows_f32[lo:hi] = pde_val[0]
                self.contact_rows_f32[lo:hi] = contact_rows
            else:
                pc = pde_val[0] * contact_rows
                for x in range(self.chains.C):
                    m = self.chains.masks[x]
                    self.gp_num[lo:hi, x] = pc[:, m].sum(dim=-1)
                    self.gp_den[lo:hi, x] = contact_rows[:, m].sum(dim=-1)
            if self.finish == "exact":
                self._tm.consume(lo, hi, pae_prob)
            else:
                for k, rows, T in self._tm.pieces(lo, hi, pae_prob):
                    ctx = self.ctxs[k]
                    grow = torch.tensor(rows, dtype=torch.long, device=self.chains.asym.device) + self.r0
                    if ctx.kind == FULL:
                        rows_asym, cols_asym = self.chains.asym_raw[grow], self.chains.asym_raw
                    else:
                        rows_asym, cols_asym = self.chains.asym[grow], self.chains.asym[ctx.mask]
                    if ctx.kind == FULL:
                        self.rs_full_mean_num.append(T[0].sum(dim=-1))
                    if ctx.kind == CHAIN:
                        self.rs_num[k].append(T[0].sum(dim=-1))
                    else:
                        is_diff = cols_asym[None, :] != rows_asym[:, None]
                        self.rs_num[k].append((T[0] * is_diff).sum(dim=-1))
                    del T
            del pae_prob, pae_val, pde_val
        self._next = c1

    def _cat_or_empty(self, lst: List[torch.Tensor], tail_shape: Tuple[int, ...]) -> torch.Tensor:
        if len(lst):
            return torch.cat(lst, dim=0)
        return torch.empty((0,) + tuple(tail_shape), dtype=torch.float32, device=self.device)

    # The next two methods reproduce Protenix's single-device finishing statements.
    def _finish_ptm_T(self, T: torch.Tensor, has_frame: torch.Tensor) -> torch.Tensor:
        """Reduce T [1, N_d, N_d] -> ptm (T.mean(-1)[..., has_frame].max(-1))."""
        if int(has_frame.sum()) == 0:
            return torch.zeros(size=T.shape[:-2], device=T.device)
        return T.mean(dim=-1)[..., has_frame].max(dim=-1).values

    def _finish_iptm_T(self, T: torch.Tensor, has_frame: torch.Tensor, asym: torch.Tensor) -> torch.Tensor:
        if int(has_frame.sum()) == 0:
            return torch.zeros(size=T.shape[:-2], device=T.device)
        is_diff_chain = asym[None, :] != asym[:, None]
        iptm = (T * is_diff_chain).sum(dim=-1) / (self.eps + is_diff_chain.sum(dim=-1))
        return iptm[..., has_frame].max(dim=-1).values

    def _finish_rowsum(self, num: torch.Tensor, den, has_frame: torch.Tensor) -> torch.Tensor:
        if int(has_frame.sum()) == 0 or num.numel() == 0:
            return torch.zeros((1,), device=self.device)
        v = (num / den).unsqueeze(0)
        return v[..., has_frame].max(dim=-1).values

    @_no_grad
    def _selected(self, out: dict) -> dict:
        return {k: v for k, v in out.items() if k not in AF3_SUMMARIES or k in self.stats}

    def finalize(self, bounds: Sequence[Tuple[int, int]], *, collect_full: bool = True) -> Optional[dict]:
        """Finish the summaries on rank 0 and return None elsewhere. Collective.

        `bounds` lists each rank's (q0, q1) global rows in rank order, contiguous and ascending.
        """
        if not (self._next == self.r1):
            raise RowpairRefused(
                "rowpair.confidence: check failed: " + repr((f"rows [{self._next},{self.r1}) were never consumed"))
            )
        P, rank = world() if is_dist() else (1, 0)
        ch, dev = self.chains, self.device
        C = ch.C
        is0 = rank == 0
        out = {}
        batch = (1,)
        chain_pair_iptm = torch.zeros(size=batch + (C, C)).to(dev)
        chain_ptm = torch.zeros(size=batch + (C,)).to(dev)
        full_counts = [q1 - q0 for (q0, q1) in bounds]
        if sum(full_counts) != self.N or (P > 1 and len(full_counts) != P):
            raise RowpairRefused(
                f"RowBlockReducer.finalize: bounds {list(bounds)} do not cover N={self.N} once over P={P} ranks"
            )

        for k, ctx in enumerate(self.ctxs):
            counts = self._tm.counts(k, bounds)
            if ctx.kind == FULL:
                hf, asym_sub = ch.has_frame, ch.asym_raw
            else:
                hf, asym_sub = ch.has_frame[ctx.mask], ch.asym[ctx.mask]
            if self.finish == "exact":
                Tm = self._tm.gather(k, bounds)
                if is0:
                    if ctx.kind == FULL:
                        out["ptm"] = self._finish_ptm_T(Tm, hf)
                        out["iptm"] = self._finish_iptm_T(Tm, hf, asym_sub)
                    elif ctx.kind == CHAIN:
                        chain_ptm[:, ctx.a] = self._finish_ptm_T(Tm, hf)
                    else:
                        chain_pair_iptm[:, ctx.a, ctx.b] = self._finish_iptm_T(Tm, hf, asym_sub)
                del Tm
            else:
                num = gather_cat_to_rank0(self._cat_or_empty(self.rs_num[k], ()), counts)
                if ctx.kind == FULL:
                    mnum = gather_cat_to_rank0(self._cat_or_empty(self.rs_full_mean_num, ()), counts)
                if is0:
                    if ctx.kind == FULL:
                        out["ptm"] = self._finish_rowsum(mnum, float(ctx.N_d), hf)
                        sizes = torch.tensor(ch.sizes, device=dev)
                        nd = ctx.N_d - sizes[ch.asym]
                        out["iptm"] = self._finish_rowsum(num, self.eps + nd, hf)
                    elif ctx.kind == CHAIN:
                        chain_ptm[:, ctx.a] = self._finish_rowsum(num, float(ctx.N_d), hf)
                    else:
                        sizes = torch.tensor(ch.sizes, device=dev)
                        nd = ctx.N_d - sizes[asym_sub]
                        chain_pair_iptm[:, ctx.a, ctx.b] = self._finish_rowsum(num, self.eps + nd, hf)
        if is0:
            # The loops below follow the single-device loops verbatim.
            for a1 in range(C):
                for a2 in range(C):
                    if a1 > a2:
                        chain_pair_iptm[:, a1, a2] = chain_pair_iptm[:, a2, a1]
            chain_iptm = torch.zeros(size=batch + (C,)).to(dev)
            for aid in range(C):
                pairs = [
                    (i, j)
                    for i in range(C)
                    for j in range(C)
                    if (i == aid or j == aid) and (i != j) and ch.chain_has_frame[i]
                ]
                vals = [chain_pair_iptm[:, i, j] for (i, j) in pairs]
                if len(vals) > 0:
                    chain_iptm[:, aid] = torch.stack(vals, dim=-1).mean(dim=-1)
            chain_pair_iptm_global = torch.zeros(size=batch + (C, C)).to(dev)
            for a1 in range(C):
                for a2 in range(C):
                    if a1 == a2:
                        continue
                    if ch.chain_is_ligand[a1]:
                        chain_pair_iptm_global[:, a1, a2] = chain_iptm[:, a1]
                    elif ch.chain_is_ligand[a2]:
                        chain_pair_iptm_global[:, a1, a2] = chain_iptm[:, a2]
                    else:
                        chain_pair_iptm_global[:, a1, a2] = (chain_iptm[:, a1] + chain_iptm[:, a2]) * 0.5
            out.update(
                {
                    "chain_ptm": chain_ptm,
                    "chain_iptm": chain_iptm,
                    "chain_pair_iptm": chain_pair_iptm,
                    "chain_pair_iptm_global": chain_pair_iptm_global,
                }
            )

        if self.finish == "exact":
            pde_full = gather_cat_to_rank0(self.pde_rows_f32, full_counts)
            contact_full = gather_cat_to_rank0(self.contact_rows_f32, full_counts)
            if is0:
                pde_full = pde_full.unsqueeze(0)
                out["token_pair_pde_f32"] = pde_full
                out["contact_probs_f32"] = contact_full
                out.update(gpde_from_full(pde_full, contact_full, ch, self.eps))
        else:
            num = gather_cat_to_rank0(self.gp_num, full_counts)
            den = gather_cat_to_rank0(self.gp_den, full_counts)
            if is0:
                out["gpde"] = (num.sum() / den.sum()).reshape(1)
                chain_gpde = torch.zeros(size=batch + (C,), device=dev)
                chain_pair_gpde = torch.zeros(size=batch + (C, C), device=dev)
                for a in range(C):
                    ra = ch.masks[a]
                    chain_gpde[:, a] = num[ra, a].sum() / (den[ra, a].sum() + self.eps)
                    for b in range(C):
                        if a == b:
                            continue
                        if b < a:
                            chain_pair_gpde[:, a, b] = chain_pair_gpde[:, b, a]
                            continue
                        chain_pair_gpde[:, a, b] = num[ra, b].sum() / (den[ra, b].sum() + self.eps)
                out["chain_gpde"], out["chain_pair_gpde"] = chain_gpde, chain_pair_gpde

        if collect_full and self.keep_value_rows:
            for name, rows in (
                ("token_pair_pae_f16", self.pae_rows_f16),
                ("token_pair_pde_f16", self.pde_rows_f16),
                ("contact_probs_f16", self.contact_rows_f16),
            ):
                g = gather_cat_to_rank0_host(rows, full_counts, block_bytes=self.host_block_bytes)
                if is0:
                    out[name] = g
                del g
        return self._selected(out) if is0 else None


def gpde_from_full(
    token_pair_pde: torch.Tensor, contact_probs: torch.Tensor, ch: ChainIndex, eps: float = 1e-8
) -> dict:
    """Single-device gpde statements applied to full matrices.

    `token_pair_pde` is [1, N, N] and `contact_probs` is [N, N].
    """
    out = {"gpde": (token_pair_pde * contact_probs).sum(dim=[-1, -2]) / contact_probs.sum(dim=[-1, -2])}
    C = ch.C
    batch_shape = token_pair_pde.shape[:-2]
    device = token_pair_pde.device

    def _cal(m1, m2):
        mc = contact_probs[..., m1, :][..., m2]
        mp = token_pair_pde[..., m1, :][..., m2]
        return (mp * mc).sum(dim=(-1, -2)) / (mc.sum(dim=(-1, -2)) + eps)

    chain_gpde = torch.zeros(size=batch_shape + (C,), device=device)
    for a in range(C):
        chain_gpde[..., a] = _cal(ch.masks[a], ch.masks[a])
    chain_pair_gpde = torch.zeros(size=batch_shape + (C, C), device=device)
    for a in range(C):
        for b in range(C):
            if a == b:
                continue
            if b < a:
                chain_pair_gpde[..., a, b] = chain_pair_gpde[..., b, a]
                continue
            chain_pair_gpde[..., a, b] = _cal(ch.masks[a], ch.masks[b])
    out["chain_gpde"], out["chain_pair_gpde"] = chain_gpde, chain_pair_gpde
    return out


def max_row_chunk(N: int, bins: int = 64, cap: int = 128) -> int:
    """Return the largest power-of-two row block c <= min(cap, 128) with c * N * bins < 2**31."""
    c = min(cap, max(1, (2**31 - 1) // (N * bins)))
    for d in (128, 64, 32, 16, 8, 4, 2, 1):
        if d <= c:
            return d
    return 1


def per_row_outputs_to_rank0(rows_shard, layout: Layout):
    """Gather per-row head outputs [R, ...] to [N, ...] on rank 0."""
    return gather_rows_to_rank0(rows_shard.contiguous(), layout)


def gather_single_rows(s_shard, layout: Layout):
    """All-gather a row-sharded single representation [R, c] to [N, c] on every rank."""
    if s_shard.dim() == 2:
        return all_gather_rows(s_shard.contiguous(), layout)
    return all_gather_rows(s_shard.movedim(-2, 0).contiguous(), layout).movedim(0, -2)

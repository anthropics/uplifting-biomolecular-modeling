"""Template embedder that keeps the pair tensor z sharded by rows.

Each rank computes only its own rows of each template pair tensor. Model submodules are passed in
as callables.
"""

from __future__ import annotations

import os
import time
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import RowpairRefused
from ._torch import torch
from .dist import (
    Layout,
    allreduce_checksum,
    broadcast_obj,
    chunk_align,
    gather_cat_to_rank0,
    is_dist,
    require_sharded,
    world,
)
from .evidence import record_schedule
from .shard import (
    choose_block_rows,
    iter_row_blocks,
    owns_whole_storage,
    produce_rows_,
    regrow_storage_,
    release_storage_,
    shard_rows,
    storage_resizable,
)
from .trunk import DevicePeak, host_alloc, load_rows, pair_mask_rows, park_host, same_rows, store_rows

__all__ = [
    "slice_template_inputs_to_rows", "SlotCensus", "slot_census", "note_all_dummy", "ALL_DUMMY_EVENT",
    "zero_template_rows", "TemplatePairRows", "distogram_rows", "unit_vector_rows", "real_template_rows", "feat_device",
    "same_chain_rows", "same_or_group_rows", "same_or_group_dense", "pairs_unmasked", "template_slot_groups",
    "groups_word", "templ_block_rows", "ParkedStorage", "template_embed_rows", "template_embed_dense",
    "ENV_TEMPL_NODEDUPE", "ENV_TEMPL_PARK_Z", "ENV_TEMPL_PARK_U", "ENV_TEMPL_FEAT_DEVICE", "REAL_PAIR_KEYS",
    "COMPUTED_TRANSIENT_CHANNELS", "ENV_TEMPL_ORDER", "TEMPL_ORDERS", "templ_order", "template_embed_rows_zparked",
]

ENV_TEMPL_NODEDUPE = "ROWPAIR_TEMPL_NODEDUPE"  # Set to 1 to disable de-duplication of identical template slots.
ENV_TEMPL_PARK_Z = "ROWPAIR_TEMPL_PARK_Z"  # Set to 1 to offload z to host while the pair stacks run.
ENV_TEMPL_ORDER = "ROWPAIR_TEMPL_ORDER"  # `classic` (default) or `zparked`, which offloads z to host first.
TEMPL_ORDERS = ("classic", "zparked")
# Set to 1 to offload finished pair-stack outputs to host, unless there is only one.
ENV_TEMPL_PARK_U = "ROWPAIR_TEMPL_PARK_U"
# `cpu` (default) or `cuda`: where template pair features are computed.
ENV_TEMPL_FEAT_DEVICE = "ROWPAIR_TEMPL_FEAT_DEVICE"
ALL_DUMMY_EVENT = "all_slots_dummy"
ROW_DIM = -3  # Row dim of pair-shaped tensors [..., rows, N, C].
REAL_PAIR_KEYS = ("template_distogram", "template_unit_vector")
# Scratch space per token pair, in fp32 elements, for computing features on the pair tensor's device.
COMPUTED_TRANSIENT_CHANNELS = 42 + 2 * 46


def _flag(name: str) -> bool:
    return os.environ.get(name, "0").strip() == "1"


def slice_template_inputs_to_rows(
    feats: Mapping[str, object], layout: Layout, pair_keys: Iterable[str], *, missing: str = "refuse"
) -> Dict[str, object]:
    """Return a copy of `feats` with `pair_keys` replaced by views of this rank's rows."""
    if missing not in ("refuse", "skip"):
        raise RowpairRefused(f"slice_template_inputs_to_rows: missing={missing!r} (refuse|skip)")
    out = dict(feats)
    done = []
    for k in pair_keys:
        if k not in feats:
            if missing == "refuse":
                raise RowpairRefused(
                    f"slice_template_inputs_to_rows: template pair key {k!r} not found in the features. Pass "
                    "missing='skip' to ignore missing keys."
                )
            continue
        t = feats[k]
        if not hasattr(t, "dim") or t.dim() < 3 or int(t.shape[-3]) != layout.N or int(t.shape[-2]) != layout.N:
            raise RowpairRefused(
                f"slice_template_inputs_to_rows: {k!r} has shape {tuple(getattr(t, 'shape', ()))}, expected [..., T, "
                f"N, N, F] with N={layout.N}"
            )
        out[k] = shard_rows(t, layout, dim=ROW_DIM)
        done.append(str(k))
    record_schedule(templ_pair_keys=",".join(done) if done else "none", templ_pair_rows=layout.R)
    return out


class SlotCensus(object):
    """Real and dummy template slots, with per-slot token and chain counts."""

    __slots__ = ("n_slots", "real", "dummy", "tokens", "n_tokens", "chains", "n_chains")

    def __init__(
        self,
        n_slots: int,
        real: Sequence[int],
        tokens: Sequence[int] = (),
        n_tokens: int = 0,
        chains: Sequence[int] = (),
        n_chains: int = 0,
    ):
        self.n_slots = int(n_slots)
        self.real = tuple(sorted(int(t) for t in real))
        self.dummy = tuple(t for t in range(self.n_slots) if t not in self.real)
        self.tokens = tuple(int(x) for x in tokens)
        self.n_tokens = int(n_tokens)
        self.chains = tuple(int(x) for x in chains)
        self.n_chains = int(n_chains)

    @property
    def all_dummy(self) -> bool:
        return self.n_slots > 0 and not self.real

    def is_dummy(self, t: int) -> bool:
        return int(t) not in self.real

    def words(self) -> Dict[str, object]:
        w: Dict[str, object] = {
            "templ_slots": self.n_slots,
            "templ_real": len(self.real),
            "templ_dummy": len(self.dummy),
        }
        if self.chains:
            w["templ_tokens"] = "+".join(str(self.tokens[t]) for t in self.real) or "none"
            w["templ_chains"] = "+".join(str(self.chains[t]) for t in self.real) or "none"
            w["templ_n_chains"] = self.n_chains
        return w

    def line(self, tag: str = "") -> str:
        head = "[templ]" + (f" {tag}" if tag else "")
        if self.all_dummy or self.n_slots == 0:
            return f"{head} templates: all {self.n_slots} slots dummy"
        per = []
        for t in self.real:
            tok = f"tokens {self.tokens[t]}/{self.n_tokens}" if self.tokens else "tokens ?"
            ch = f" chains {self.chains[t]}/{self.n_chains}" if self.chains else ""
            per.append(f"t{t}: {tok}{ch}")
        return (
            f"{head} templates: {len(self.real)}/{self.n_slots} slots are real ({'; '.join(per)}) "
            f"dummy={list(self.dummy)}"
        )

    def __repr__(self) -> str:
        return f"SlotCensus(n_slots={self.n_slots}, real={list(self.real)}, dummy={list(self.dummy)})"


def slot_census(*token_masks, slot_dim: int = -2, asym_id=None) -> SlotCensus:
    if not token_masks:
        raise RowpairRefused("slot_census: at least one per-token template mask [..., T, N] is required")
    T = int(token_masks[0].shape[slot_dim])
    N = int(token_masks[0].shape[-1])
    hit = None
    for m in token_masks:
        if int(m.shape[slot_dim]) != T:
            raise RowpairRefused(
                f"slot_census: masks disagree on the slot count ({tuple(m.shape)} vs T={T} on dim {slot_dim})"
            )
        mm = m.movedim(slot_dim, -2) != 0
        mm = mm.reshape(-1, T, int(mm.shape[-1])).any(dim=0)
        if int(mm.shape[-1]) != N:
            raise RowpairRefused(f"slot_census: masks disagree on the token count ({tuple(m.shape)} vs N={N})")
        hit = mm if hit is None else (hit | mm)
    real = [t for t in range(T) if bool(hit[t].any())]
    tokens = [int(hit[t].sum()) for t in range(T)]
    chains, n_chains = (), 0
    if asym_id is not None:
        aid = asym_id.reshape(-1, int(asym_id.shape[-1]))[0].to(hit.device)
        if int(aid.shape[-1]) != N:
            raise RowpairRefused(f"slot_census: asym_id has shape {tuple(asym_id.shape)}, expected last dim N={N}")
        chains = tuple(int(torch.unique(aid[hit[t]]).numel()) for t in range(T))
        nz = aid[aid != 0]
        n_chains = int(torch.unique(nz).numel()) if nz.numel() else int(torch.unique(aid).numel())
    c = SlotCensus(T, real, tokens, N, chains, n_chains)
    record_schedule(**c.words())
    return c


def note_all_dummy(
    census: SlotCensus, *, templated: bool, refuse: bool = False, tag: str = "template embedder", lever: str = "rowpair"
) -> Optional[str]:
    """Return a warning, or raise, if templates were requested but all slots are dummies."""
    if not templated or not census.all_dummy:
        return None
    record_schedule(templ_event=ALL_DUMMY_EVENT)
    text = (
        f"{tag}: templates were requested, but all {census.n_slots} template slots are dummies "
        f"(event={ALL_DUMMY_EVENT}), so the template embedder adds only the dummy-slot term"
    )
    if refuse:
        raise RowpairRefused("refused: " + text, lever)
    return "NOTE " + text


def zero_template_rows(lead: Sequence[int], n_slots: int, rows: int, N: int, F: int, *, dtype, device):
    return torch.zeros(
        tuple(int(x) for x in lead) + (int(n_slots), int(rows), int(N), int(F)), dtype=dtype, device=device
    )


class TemplatePairRows(object):
    """Row accessor for template pair features that are precomputed, all zero or computed on demand."""

    def __init__(
        self,
        layout: Layout,
        n_slots: int,
        *,
        rows: Optional[Mapping[str, object]] = None,
        lazy_dummy: Optional[SlotCensus] = None,
        computed: Optional[Mapping[str, Callable]] = None,
        feature_dims: Optional[Mapping[str, int]] = None,
        lead: Sequence[int] = (),
        dtype=None,
        device=None,
    ):
        given = [
            name for name, v in (("rows", rows), ("lazy_dummy", lazy_dummy), ("computed", computed)) if v is not None
        ]
        if len(given) != 1:
            raise RowpairRefused(
                "TemplatePairRows: exactly one source of rows= / lazy_dummy= / computed= is "
                f"required (got {given or 'none'})"
            )
        self.layout, self.n_slots, self.mode = layout, int(n_slots), given[0]
        self.N, self.R, self.r0 = layout.N, layout.R, layout.r0
        self.lead = tuple(int(x) for x in lead)
        self._rows, self._fns, self._dims, self.dtype, self.device = None, None, None, dtype, device
        self._transient_channels = None
        self.feat_device = None
        if rows is not None:
            self._rows = dict(rows)
            for k, t in self._rows.items():
                if (
                    t.dim() < 4
                    or int(t.shape[-4]) != self.n_slots
                    or int(t.shape[-3]) != self.R
                    or int(t.shape[-2]) != self.N
                ):
                    raise RowpairRefused(
                        f"TemplatePairRows(rows=): {k!r} has shape {tuple(t.shape)}, expected [..., "
                        f"T={self.n_slots}, R={self.R}, N={self.N}, F]. Slice the dense features with "
                        "slice_template_inputs_to_rows first."
                    )
        elif lazy_dummy is not None:
            if not lazy_dummy.all_dummy:
                raise RowpairRefused(
                    f"TemplatePairRows(lazy_dummy=): slots {list(lazy_dummy.real)} are real templates, and zero rows "
                    "can only replace dummy slots. Featurize the pair rows of real slots with rows= or computed="
                )
            if lazy_dummy.n_slots != self.n_slots or not feature_dims or dtype is None or device is None:
                raise RowpairRefused(
                    "TemplatePairRows(lazy_dummy=): feature_dims={key: F}, dtype, device and a SlotCensus with "
                    "n_slots slots are required"
                )
            self._dims = {str(k): int(v) for k, v in feature_dims.items()}
        else:
            self._fns = dict(computed)
        record_schedule(templ_mode=self.mode)

    def keys(self) -> List[str]:
        src = self._rows if self._rows is not None else (self._dims if self._dims is not None else self._fns)
        return list(src.keys())

    def rows(self, key: str, slots: Sequence[int], i0: int, i1: int):
        i0, i1 = int(i0), int(i1)
        if not (0 <= i0 <= i1 <= self.R):
            raise RowpairRefused(f"TemplatePairRows.rows: local rows {i0}:{i1} outside 0:{self.R}")
        slots = [int(s) for s in slots]
        if self._rows is not None:
            t = self._rows[key]
            return t[..., slots, i0:i1, :, :]
        if self._dims is not None:
            return zero_template_rows(
                self.lead, len(slots), i1 - i0, self.N, self._dims[key], dtype=self.dtype, device=self.device
            )
        y = self._fns[key](slots, self.r0 + i0, self.r0 + i1)
        if int(y.shape[-4]) != len(slots) or int(y.shape[-3]) != i1 - i0 or int(y.shape[-2]) != self.N:
            raise RowpairRefused(
                f"TemplatePairRows(computed=): {key!r} returned {tuple(y.shape)} for slots {slots} rows {i0}:{i1}; "
                f"expected [..., {len(slots)}, {i1 - i0}, {self.N}, F]"
            )
        return y

    @property
    def transient_channels(self) -> int:
        if self._transient_channels is not None:
            return int(self._transient_channels)
        if self._rows is not None:
            return sum(int(t.shape[-1]) for t in self._rows.values())
        if self._dims is not None:
            return sum(self._dims.values())
        return 64

    @transient_channels.setter
    def transient_channels(self, v: int) -> None:
        self._transient_channels = int(v)

    def describe(self) -> str:
        extra = ""
        if self.mode == "computed" and self.feat_device is not None:
            extra = (
                f" feat_device={self.feat_device} transient_channels={self.transient_channels} (per row block: rows x "
                f"N x {self.transient_channels} x 4 B)"
            )
        return f"[templ] slots={self.n_slots} mode={self.mode} rows={self.r0}:{self.r0 + self.R} of N={self.N}{extra}"


def same_chain_rows(asym_id, g0: int, g1: int):
    """Return the same-chain mask [..., 1, g1-g0, N, 1] for global rows g0:g1."""
    return same_rows(asym_id, g0, g1)[..., None, :, :, None]


def same_or_group_rows(asym_id, grp, slots: Sequence[int], g0: int, g1: int):
    """Return the same-chain or same-group mask [..., S, g1-g0, N, 1].

    `grp` [..., T, N] holds per-slot chain-group ids, with -1 for none.
    """
    same = same_rows(asym_id, g0, g1)[..., None, :, :]
    g = grp[..., list(slots), :]
    gi = g[..., g0:g1, None]
    gj = g[..., None, :]
    grpm = (gi == gj) & (gi >= 0)
    return (same | grpm)[..., None]


def same_or_group_dense(asym_id, grp):
    return same_or_group_rows(asym_id, grp, list(range(int(grp.shape[-2]))), 0, int(asym_id.shape[-1]))


def pairs_unmasked(asym_id, grp) -> List[int]:
    """Count, per slot, the ordered token pairs that share a group but not a chain."""
    aid = asym_id.reshape(-1, asym_id.shape[-1])[0].long().cpu()
    g = grp.reshape(-1, *grp.shape[-2:])[0].long().cpu()
    out = []
    for t in range(int(g.shape[0])):
        total = 0
        for gid in torch.unique(g[t]).tolist():
            if gid < 0:
                continue
            sel = g[t] == gid
            n_g = int(sel.sum())
            _chains, counts = torch.unique(aid[sel], return_counts=True)
            total += n_g * n_g - int((counts * counts).sum())
        out.append(total)
    return out


def distogram_rows(x, lower, upper, slots: Sequence[int], g0: int, g1: int, *, out_dtype=None):
    """Return one-hot distogram rows [..., S, g1-g0, N, n_bins] for global rows g0:g1.

    `lower` and `upper` are squared bin edges. Squared coordinate differences are summed in NumPy's order.
    """
    xs = x[..., list(slots), :, :]
    diff = xs[..., g0:g1, None, :] - xs[..., None, :, :]
    sq = diff**2
    d2 = ((sq[..., 0] + sq[..., 1]) + sq[..., 2])[..., None]
    onehot = ((d2 > lower) * (d2 < upper)).to(d2.dtype)
    return onehot if out_dtype is None else onehot.to(out_dtype)


def _norm3(x, y, z, eps: float):
    """Normalize like Vec3Array.normalized(eps), clamping the squared norm at eps**2."""
    n2 = x * x + y * y + z * z
    n2 = torch.clamp(n2, min=eps**2)
    n = torch.sqrt(n2)
    return x / n, y / n, z / n


def unit_vector_rows(frames, slots: Sequence[int], g0: int, g1: int, *, eps: float = 1e-6, out_dtype=None):
    """Return template unit-vector rows [..., S, g1-g0, N, 3] for global rows g0:g1.

    `frames` is [..., T, N, 3, 3] finite backbone coordinates of atoms N, CA, C. Token frames follow
    make_transform_from_reference(N, CA, C).

    The code is upstream's own vector geometry, component by component in its operation order.
    """
    if frames.dim() < 4 or int(frames.shape[-1]) != 3 or int(frames.shape[-2]) != 3:
        raise RowpairRefused(
            f"unit_vector_rows: frames {tuple(frames.shape)} must be [..., T, N, 3 (N, CA, C), 3 (xyz)]"
        )
    T, N = int(frames.shape[-4]), int(frames.shape[-3])
    slots = [int(t) for t in slots]
    if any(not (0 <= t < T) for t in slots):
        raise RowpairRefused(f"unit_vector_rows: slots {slots} outside [0, {T})")
    g0, g1 = int(g0), int(g1)
    if not (0 <= g0 <= g1 <= N):
        raise RowpairRefused(f"unit_vector_rows: rows [{g0}, {g1}) outside [0, {N}]")
    f = frames[..., slots, :, :, :]
    a, b, c = f[..., 0, :], f[..., 1, :], f[..., 2, :]
    e0x, e0y, e0z = _norm3(c[..., 0] - b[..., 0], c[..., 1] - b[..., 1], c[..., 2] - b[..., 2], eps)
    vx, vy, vz = a[..., 0] - b[..., 0], a[..., 1] - b[..., 1], a[..., 2] - b[..., 2]
    cc = vx * e0x + vy * e0y + vz * e0z
    e1x, e1y, e1z = _norm3(vx - cc * e0x, vy - cc * e0y, vz - cc * e0z, eps)
    e2x = e0y * e1z - e0z * e1y
    e2y = e0z * e1x - e0x * e1z
    e2z = e0x * e1y - e0y * e1x
    tx, ty, tz = b[..., 0], b[..., 1], b[..., 2]
    ntx, nty, ntz = tx * -1, ty * -1, tz * -1
    tix = e0x * ntx + e0y * nty + e0z * ntz
    tiy = e1x * ntx + e1y * nty + e1z * ntz
    tiz = e2x * ntx + e2y * nty + e2z * ntz
    r = slice(g0, g1)

    def rows_of(q):
        return q[..., r, None]

    pjx, pjy, pjz = tx[..., None, :], ty[..., None, :], tz[..., None, :]
    ux = rows_of(e0x) * pjx + rows_of(e0y) * pjy + rows_of(e0z) * pjz + rows_of(tix)
    uy = rows_of(e1x) * pjx + rows_of(e1y) * pjy + rows_of(e1z) * pjz + rows_of(tiy)
    uz = rows_of(e2x) * pjx + rows_of(e2y) * pjy + rows_of(e2z) * pjz + rows_of(tiz)
    ux, uy, uz = _norm3(ux, uy, uz, eps)
    out = torch.stack([ux, uy, uz], dim=-1)
    return out if out_dtype is None else out.to(out_dtype)


def feat_device(value: Optional[str] = None) -> str:
    """Return where template features are computed: cpu (default) or cuda."""
    v = (os.environ.get(ENV_TEMPL_FEAT_DEVICE, "") if value is None else str(value)).strip().lower() or "cpu"
    if v not in ("cpu", "cuda"):
        raise RowpairRefused(f"invalid {ENV_TEMPL_FEAT_DEVICE} value {v!r}, expected cpu or cuda")
    return v


def real_template_rows(
    layout: Layout,
    n_slots: int,
    *,
    pb_coords,
    pb_mask,
    frames,
    frame_mask,
    asym_id,
    edges,
    grp=None,
    feature_dtype=None,
    device=None,
    out_device=None,
    lead: Sequence[int] = (),
    keys: Sequence[str] = REAL_PAIR_KEYS,
    unit_vector_fn: Optional[Callable] = None,
    distogram_fn: Optional[Callable] = None,
) -> "TemplatePairRows":
    """Return a row accessor that computes template pair features from per-token inputs.

    `pb_coords` must be float64. The [T, N, N, F] features are never materialized. `asym_id` must
    hold the featurizer's chain ids, which define the chain mask.
    """
    if pb_coords.dtype != torch.float64:
        raise RowpairRefused(
            f"real_template_rows: template pseudo-beta coordinates must be float64, got {pb_coords.dtype}"
        )
    T, N = int(n_slots), int(layout.N)
    for name, t, tail in (
        ("pb_coords", pb_coords, (T, N, 3)),
        ("pb_mask", pb_mask, (T, N)),
        ("frames", frames, (T, N, 3, 3)),
        ("frame_mask", frame_mask, (T, N)),
        ("asym_id", asym_id, (N,)),
    ):
        if tuple(int(v) for v in t.shape[-len(tail) :]) != tail:
            raise RowpairRefused(
                f"real_template_rows: {name} {tuple(t.shape)} must end in {tail} (T={T} slots, N={N} tokens)"
            )
    if grp is not None and tuple(int(v) for v in grp.shape[-2:]) != (T, N):
        raise RowpairRefused(f"real_template_rows: grp {tuple(grp.shape)} must end in {(T, N)}")
    if edges.dim() != 2 or int(edges.shape[0]) != 2:
        raise RowpairRefused(
            f"real_template_rows: edges {tuple(edges.shape)} must be [2, n_bins] (lower, upper squared bin edges)"
        )
    out_dev = torch.device(out_device) if out_device is not None else pb_mask.device
    where = feat_device(device)
    dev = out_dev if where == "cuda" else torch.device("cpu")
    if where == "cuda" and out_dev.type != "cuda":
        raise RowpairRefused(
            f"real_template_rows: {ENV_TEMPL_FEAT_DEVICE}=cuda requires a CUDA pair device, got {out_dev}"
        )
    fd = torch.float32 if feature_dtype is None else feature_dtype
    pbD, pbmD, frD, frmD, aidD = (x.to(dev) for x in (pb_coords, pb_mask, frames, frame_mask, asym_id))
    frD = torch.nan_to_num(frD, nan=0.0)  # Absent residues have NaN coordinates. Zero them as the featurizer does.
    grpD = grp.to(dev) if grp is not None else None
    lower, upper = edges[0].to(device=dev, dtype=torch.float64), edges[1].to(device=dev, dtype=torch.float64)
    uv_fn = unit_vector_rows if unit_vector_fn is None else unit_vector_fn
    dg_fn = distogram_rows if distogram_fn is None else distogram_fn

    def chain_rows(slots, g0, g1):
        if grpD is not None:
            return same_or_group_rows(aidD, grpD, slots, g0, g1)
        return same_chain_rows(aidD, g0, g1)

    def distogram(slots, g0, g1):
        slots = [int(t) for t in slots]
        feat = dg_fn(pbD, lower, upper, slots, g0, g1, out_dtype=fd)
        pm = pair_mask_rows(pbmD[..., slots, :], g0, g1)[..., None].to(fd)
        return (feat * pm * chain_rows(slots, g0, g1).to(fd)).to(out_dev)

    def unit_vector(slots, g0, g1):
        slots = [int(t) for t in slots]
        feat = uv_fn(frD, slots, g0, g1, out_dtype=fd)
        pm = pair_mask_rows(frmD[..., slots, :], g0, g1)[..., None].to(fd)
        return (feat * pm * chain_rows(slots, g0, g1).to(fd)).to(out_dev)

    fns = {"template_distogram": distogram, "template_unit_vector": unit_vector}
    unknown = [k for k in keys if k not in fns]
    if unknown:
        raise RowpairRefused(
            f"real_template_rows: computed features not supported for keys {unknown} (supported: {sorted(fns)})"
        )
    acc = TemplatePairRows(layout, T, computed={k: fns[k] for k in keys}, lead=lead, dtype=fd, device=out_dev)
    acc.feat_device = where
    acc.transient_channels = (
        COMPUTED_TRANSIENT_CHANNELS
        if dev == out_dev
        else sum((int(edges.shape[1]) if k == "template_distogram" else 3) for k in keys)
    )
    record_schedule(templ_feat_device=where, templ_feat_keys="+".join(keys), templ_interchain_grp=int(grp is not None))
    return acc


def _nan_equal(a, b) -> bool:
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    if a.is_floating_point():
        return bool(torch.equal(torch.isnan(a), torch.isnan(b))) and bool(
            torch.equal(torch.nan_to_num(a), torch.nan_to_num(b))
        )
    return bool(torch.equal(a, b))


def _agree_all(flags: Sequence[bool], layout: Optional[Layout], device) -> List[bool]:
    """AND each flag across ranks via rank 0."""
    if layout is None or layout.P == 1 or not is_dist():
        return [bool(f) for f in flags]
    P, _rank = world()
    piece = torch.tensor([[1 if f else 0 for f in flags]], dtype=torch.int32, device=device)  # [1, K]
    allv = gather_cat_to_rank0(piece, [1] * P)  # [P, K] on rank 0
    agreed = None
    if allv is not None:
        agreed = [bool(v) for v in (allv.min(dim=0).values > 0).tolist()]
    return list(broadcast_obj(agreed, src=0))


def groups_word(groups: Sequence[Tuple[int, Sequence[int]]]) -> str:
    """Format slot groups as e.g. '0+2/1+3'."""
    return "/".join("+".join(str(int(m)) for m in members) for _rep, members in groups) or "none"


def template_slot_groups(
    keys: Sequence[object], n_slots: int, layout: Optional[Layout] = None, *, dedupe: Optional[bool] = None, device=None
) -> List[Tuple[int, List[int]]]:
    """Group template slots whose key tensors are equal on every rank.

    Each key has the slot on dim 0.
    """
    T = int(n_slots)
    if dedupe is None:
        dedupe = not _flag(ENV_TEMPL_NODEDUPE)
    for k in keys:
        if int(k.shape[0]) != T:
            raise RowpairRefused(
                f"template_slot_groups: a key has shape {tuple(k.shape)}; the slot dim (size T={T}) must be dim 0"
            )
    pairs = [(a, b) for a in range(T) for b in range(a + 1, T)]
    if dedupe and pairs:
        local = [all(_nan_equal(k[a], k[b]) for k in keys) for (a, b) in pairs]
    else:
        local = [False] * len(pairs)
    if device is None:  # With NCCL, the collectives below need `device` to be this rank's GPU.
        device = keys[0].device if keys else torch.device("cpu")
    # Call even when all flags are False so every rank issues the same collectives.
    eq = dict(zip(pairs, _agree_all(local, layout, device)))
    groups: List[Tuple[int, List[int]]] = []
    for t in range(T):
        for rep, members in groups:
            if eq.get((rep, t), False):
                members.append(t)
                break
        else:
            groups.append((t, [t]))
    record_schedule(templ_slots=T, templ_groups=groups_word(groups), templ_dedupe="on" if dedupe else "off")
    return groups


def _guard_groups(groups: Sequence[Tuple[int, Sequence[int]]], n_templ: int, layout: Layout, device) -> None:
    """Check that slot groups cover each slot once and are identical on all ranks.

    Diverging groups would desynchronize the pair-stack collectives.
    """
    covered = sorted(int(m) for _rep, members in groups for m in members)
    if covered != list(range(int(n_templ))):
        raise RowpairRefused(
            f"template_embed_rows: slot_groups {groups_word(groups)} do not cover slots "
            f"0..{int(n_templ) - 1} exactly once"
        )
    enc = []
    for rep, members in groups:
        enc += [int(rep), -1] + [int(m) for m in members] + [-2]
    allreduce_checksum(
        torch.tensor(enc, dtype=torch.int64, device=device),
        name=f"template slot_groups {groups_word(groups)}",
        raise_on_mismatch=True,
    )


def templ_block_rows(
    N: int,
    c_t: int,
    n_templ: int,
    C_z: int,
    *,
    rows: Optional[int] = None,
    elem_bytes: int = 4,
    feat_dims: int = 64,
    n_max: Optional[int] = None,
) -> Tuple[int, str]:
    """Return the row block size and how it was chosen."""
    channels = int(c_t) * (2 + int(n_templ)) + int(C_z) + int(feat_dims)
    n, source = choose_block_rows(int(N), channels, int(elem_bytes), rows=rows, n_max=n_max)
    record_schedule(templ_rows=n, templ_rows_source=source)
    return n, source


class ParkedStorage(object):
    """Offload a tensor to host memory and free its device storage in place.

    Some tensors, such as views into a larger storage, are not offloaded, and then `ok` stays False.
    """

    STATS = {"parked": 0, "restored": 0, "bytes": 0}

    def __init__(self, t, name: str = "z_shard", log: Optional[Callable[[str], None]] = None, *, pool=None):
        self.t, self.name, self.ok, self.host, self.how, self._log = t, str(name), False, None, "not parked", log
        self.where, self.fallback, self.pinned, self.dropped, self.why, self._pool = (
            "device",
            None,
            False,
            False,
            None,
            pool,
        )
        st = t.untyped_storage()
        self.nbytes = int(t.numel() * t.element_size())
        if not owns_whole_storage(t):
            self.why = "shared_storage"
            self.how = (
                f"not parked ({self.name} does not own a contiguous whole storage: "
                f"{int(st.nbytes())} B vs {self.nbytes} B)"
            )
            self._say(self.how)
            return
        if not storage_resizable(t):
            self.why = "storage_not_resizable"
            self.how = (
                f"not parked ({self.name}: storage is not resizable, for example a DLPack view of "
                "another framework's buffer)"
            )
            self._say(self.how)
            return
        t0 = time.time()
        if pool is None:
            pool = park_host(t)
            self._pool = pool
        self.host, self.where, self.fallback, pinned = host_alloc(pool, t, f"ParkedStorage({self.name})", self._say)
        self.pinned = pinned
        self.host.store(t)
        release_storage_(t)
        if t.is_cuda:
            torch.cuda.empty_cache()
        self.ok = True
        self.how = f"parked {'pinned' if pinned else 'pageable'}"
        ParkedStorage.STATS["parked"] += 1
        ParkedStorage.STATS["bytes"] += self.nbytes
        self._say(
            f"[park] {self.name} {tuple(t.shape)} {self.nbytes / 2**30:.2f} GiB moved to host ({self.how}) in "
            f"{time.time() - t0:.1f}s, device storage released chunks={self.host.n_chunks} "
            f"pinned_gib={self.host.pinned_bytes / 2**30:.2f}"
        )

    def _say(self, msg: str) -> None:
        if self._log is not None:
            self._log(msg)

    @property
    def shape(self):
        return self.t.shape

    @property
    def dtype(self):
        return self.t.dtype

    @property
    def device(self):
        return self.t.device

    def dim(self) -> int:
        return int(self.t.dim())

    def _release_host(self) -> None:
        if self.host is not None:
            self.host.release()
        self.host = None

    @property
    def chunks(self) -> int:
        return int(self.host.n_chunks) if self.host is not None else 0

    @property
    def pinned_gib(self) -> float:
        return round(self.host.pinned_bytes / 2**30, 3) if self.host is not None else 0.0

    def block(self, i0: int, i1: int):
        """Return rows i0:i1 on device, copied from host if offloaded."""
        if self.dropped:
            raise RowpairRefused(f"ParkedStorage({self.name}).block: the host copy was already dropped")
        if not self.ok or self.host is None:
            return self.t[..., i0:i1, :, :]
        stage = torch.empty(
            tuple(self.t.shape[:-3]) + (int(i1) - int(i0),) + tuple(self.t.shape[-2:]),
            dtype=self.t.dtype,
            device=self.t.device,
        )
        return load_rows(
            self.host, tuple(self.t.shape), stage.element_size(), int(i0), int(i1), stage, non_blocking=False
        )

    zrows = block
    read_block = block

    def write_block(self, i0: int, i1: int, src) -> None:
        """Write `src` into rows i0:i1 of the host copy, or of the tensor if it was never offloaded.

        The copy to host is synchronous, so callers may free `src` immediately.
        """
        if self.dropped:
            raise RowpairRefused(f"ParkedStorage({self.name}).write_block: the host copy was already dropped")
        i0, i1 = int(i0), int(i1)
        R = int(self.t.shape[-3])
        if i0 < 0 or i1 > R or i1 < i0:
            raise RowpairRefused(f"ParkedStorage({self.name}).write_block: rows {i0}:{i1} outside [0, {R})")
        want = tuple(int(v) for v in self.t.shape[:-3]) + (i1 - i0,) + tuple(int(v) for v in self.t.shape[-2:])
        if tuple(int(v) for v in src.shape) != want or src.dtype != self.t.dtype:
            raise RowpairRefused(
                f"ParkedStorage({self.name}).write_block: src {tuple(src.shape)} {src.dtype} for rows {i0}:{i1}; "
                f"expected {want} {self.t.dtype}"
            )
        if not self.ok:
            self.t[..., i0:i1, :, :].copy_(src)
            return
        if self.host is None:
            raise RowpairRefused(
                f"ParkedStorage({self.name}).write_block: the tensor was already restored. Write to "
                "the live tensor instead."
            )
        store_rows(
            self.host, tuple(self.t.shape), int(self.t.element_size()), i0, i1, src.contiguous(), non_blocking=False
        )

    def restore(self):
        """Reallocate the tensor's storage and copy the offloaded data back."""
        if self.dropped:
            raise RowpairRefused(f"ParkedStorage({self.name}).restore: the host copy was already dropped")
        if not self.ok or self.host is None:
            return self.t
        t0 = time.time()
        regrow_storage_(self.t, self.nbytes)
        self.host.load(self.t)
        if self.t.is_cuda:
            torch.cuda.synchronize()
        self._release_host()
        self.where = "device"
        ParkedStorage.STATS["restored"] += 1
        self._say(f"[park] {self.name} restored to {self.t.device} in {time.time() - t0:.1f}s")
        return self.t

    def drop(self) -> None:
        """Free the host copy without restoring, leaving the tensor with no storage."""
        if not self.ok or self.dropped:
            return
        self._release_host()
        self.dropped = True
        self.where = "dropped"
        self._say(f"[park] {self.name} host copy dropped; device storage stays released")


def template_embed_rows(
    z_shard,
    layout: Layout,
    *,
    n_templ: int,
    c_t: int,
    unit_rows_fn: Callable[[object, int, Tuple[int, int]], object],
    pair_stack_fn: Callable[[object, object], object],
    finish_fn: Callable[[object], object],
    mask_loc=None,
    slot_groups: Optional[Sequence[Tuple[int, Sequence[int]]]] = None,
    rows: Optional[int] = None,
    add: bool = True,
    out=None,
    park_z: Optional[bool] = None,
    park_u: Optional[bool] = None,
    log: Optional[Callable[[str], None]] = None,
    feat_channels: Optional[int] = None,
    order: Optional[str] = None,
):
    """Add the template embedding to this rank's rows of z, in row blocks.

    z_shard is [..., R, N, C_z]. finish_fn receives [..., T, rows, N, c_t] with slots in their
    original order.
    """
    if templ_order(order) == "zparked":
        return template_embed_rows_zparked(
            z_shard,
            layout,
            n_templ=n_templ,
            c_t=c_t,
            unit_rows_fn=unit_rows_fn,
            pair_stack_fn=pair_stack_fn,
            finish_fn=finish_fn,
            mask_loc=mask_loc,
            slot_groups=slot_groups,
            rows=rows,
            add=add,
            out=out,
            park_u=park_u,
            log=log,
            feat_channels=feat_channels,
        )
    require_sharded(layout, "template_embed_rows")
    R, N = layout.R, layout.N
    if z_shard.dim() < 3 or int(z_shard.shape[-3]) != R or int(z_shard.shape[-2]) != N:
        raise RowpairRefused(
            f"template_embed_rows: z shard shape {tuple(z_shard.shape)} does not match the layout "
            f"(R={R}, N={N}, row dim -3)"
        )
    n_templ, c_t = int(n_templ), int(c_t)
    if n_templ < 1 or c_t < 1:
        raise RowpairRefused(
            f"template_embed_rows: n_templ={n_templ} c_t={c_t}: at least one template slot and one channel are "
            "required (a model without templates skips the embedder)"
        )
    if out is not None and (tuple(out.shape) != tuple(z_shard.shape) or out.dtype != z_shard.dtype):
        raise RowpairRefused(
            f"template_embed_rows: out {tuple(out.shape)} {out.dtype} must match the z shard "
            f"{tuple(z_shard.shape)} {z_shard.dtype}"
        )
    lead = tuple(int(v) for v in z_shard.shape[:-3])
    C_z = int(z_shard.shape[-1])
    dev = z_shard.device
    groups = (
        [(t, [t]) for t in range(n_templ)]
        if slot_groups is None
        else [(int(rep), [int(m) for m in members]) for rep, members in slot_groups]
    )
    _guard_groups(groups, n_templ, layout, dev)
    fch = 64 if feat_channels is None else int(feat_channels)
    step, _source = templ_block_rows(
        N, c_t, n_templ, C_z, rows=rows, elem_bytes=int(z_shard.element_size()), feat_dims=fch, n_max=layout.Rmax
    )
    record_schedule(
        templ_slots=n_templ, templ_groups=groups_word(groups), templ_replicated="token_feats", templ_feat_channels=fch
    )
    park_z = _flag(ENV_TEMPL_PARK_Z) if park_z is None else bool(park_z)
    park_u = (_flag(ENV_TEMPL_PARK_U) if park_u is None else bool(park_u)) and len(groups) > 1
    r0 = layout.r0
    us: List[object] = []
    for rep, _members in groups:
        u = z_shard.new_empty(lead + (1, R, N, c_t))

        def unit_block(g0, g1, rep=rep):
            y = unit_rows_fn(z_shard[..., g0 - r0 : g1 - r0, :, :], rep, (g0, g1))
            if y.dim() != len(lead) + 4 or int(y.shape[-4]) != 1:
                raise RowpairRefused(
                    f"template_embed_rows: unit_rows_fn returned {tuple(y.shape)} for slot {rep} rows {g0}:{g1}; "
                    f"expected [..., 1, {g1 - g0}, {N}, {c_t}]"
                )
            return y

        us.append(produce_rows_(u, layout, unit_block, op="set", block_rows=step))
        del u
    parked = ParkedStorage(z_shard, name="z_shard (template pair stack)", log=log) if park_z else None
    for gi in range(len(us)):
        y = pair_stack_fn(us[gi], mask_loc)
        if tuple(int(v) for v in y.shape) != tuple(int(v) for v in us[gi].shape):
            raise RowpairRefused(
                f"template_embed_rows: pair_stack_fn returned {tuple(y.shape)} for a slab of shape "
                f"{tuple(us[gi].shape)}, expected the same shape"
            )
        us[gi] = y
        del y
        if park_u:
            us[gi] = ParkedStorage(us[gi].contiguous(), name=f"template slab u (slot group {gi})", log=log)
    slot_to_group = {}
    for gi, (_rep, members) in enumerate(groups):
        for m in members:
            slot_to_group[int(m)] = gi
    n_u_parked = sum(1 for ug in us if isinstance(ug, ParkedStorage) and ug.ok)
    record_schedule(
        templ_park_z=("off" if parked is None else ("parked" if parked.ok else "not_parked")),
        templ_park_u=("off" if not park_u else f"{n_u_parked}of{len(us)}"),
    )
    if parked is not None and parked.ok:
        record_schedule(
            templ_park_z_where=parked.where,
            templ_park_z_gib=round(parked.nbytes / 2**30, 3),
            templ_park_z_chunks=parked.chunks,
            templ_park_z_pinned_gib=parked.pinned_gib,
        )
    if parked is not None:
        parked.restore()
        parked = None

    def close_block(g0, g1):
        i0, i1 = g0 - r0, g1 - r0
        blk = {}
        for gi in set(slot_to_group.values()):
            ug = us[gi]
            blk[gi] = ug.block(i0, i1)[..., 0, :, :, :] if isinstance(ug, ParkedStorage) else ug[..., 0, i0:i1, :, :]
        t = torch.stack([blk[slot_to_group[ti]] for ti in range(n_templ)], dim=-4)
        del blk
        y = finish_fn(t)
        del t
        if y.dim() != len(lead) + 3 or int(y.shape[-1]) != C_z:
            raise RowpairRefused(
                f"template_embed_rows: finish_fn returned {tuple(y.shape)} for rows {g0}:{g1}; expected "
                f"[..., {g1 - g0}, {N}, {C_z}]"
            )
        return y if add else z_shard[..., i0:i1, :, :] + y

    if add:
        result = produce_rows_(z_shard, layout, close_block, op="add", block_rows=step)
    else:
        result = produce_rows_(
            out if out is not None else torch.empty_like(z_shard), layout, close_block, op="set", block_rows=step
        )
    return result


def _like_rows_view(stage, z_shard):
    """Give a copied block of z the strides of `z_shard` when all leading dims are 1.

    With other strides, torch.matmul could round differently than in the `classic` order.
    """
    lead = tuple(int(v) for v in stage.shape[:-3])
    if not lead or any(d != 1 for d in lead) or stage.dim() != z_shard.dim():
        return stage
    want = tuple(int(v) for v in z_shard.stride())
    if tuple(int(v) for v in stage.stride()[-3:]) != want[-3:]:
        return stage
    return stage.as_strided(tuple(int(v) for v in stage.shape), want)


def templ_order(order: Optional[str] = None) -> str:
    """Return the template stage order, `classic` or `zparked`."""
    w = (os.environ.get(ENV_TEMPL_ORDER, "") if order is None else str(order)).strip().lower()
    if w == "":
        return "classic"
    if w not in TEMPL_ORDERS:
        raise RowpairRefused(
            f"invalid {ENV_TEMPL_ORDER if order is None else 'template order'} value {w!r}, "
            f"expected one of {TEMPL_ORDERS}"
        )
    return w


def template_embed_rows_zparked(
    z_shard,
    layout: Layout,
    *,
    n_templ: int,
    c_t: int,
    unit_rows_fn: Callable[[object, int, Tuple[int, int]], object],
    pair_stack_fn: Callable[[object, object], object],
    finish_fn: Callable[[object], object],
    mask_loc=None,
    slot_groups: Optional[Sequence[Tuple[int, Sequence[int]]]] = None,
    rows: Optional[int] = None,
    add: bool = True,
    out=None,
    park_u: Optional[bool] = None,
    log: Optional[Callable[[str], None]] = None,
    feat_channels: Optional[int] = None,
):
    """Run template_embed_rows with z offloaded to host first, lowering peak memory.

    At batch size 1, results match the `classic` order bitwise. Falls back to `classic` if z cannot
    be offloaded.
    """
    require_sharded(layout, "template_embed_rows_zparked")
    R, N = layout.R, layout.N
    if z_shard.dim() < 3 or int(z_shard.shape[-3]) != R or int(z_shard.shape[-2]) != N:
        raise RowpairRefused(
            f"template_embed_rows_zparked: z shard shape {tuple(z_shard.shape)} does not match the layout "
            f"(R={R}, N={N}, row dim -3)"
        )
    n_templ, c_t = int(n_templ), int(c_t)
    if n_templ < 1 or c_t < 1:
        raise RowpairRefused(
            f"template_embed_rows_zparked: n_templ={n_templ} c_t={c_t}: at least one template slot and one channel "
            "are required (a model without templates skips the embedder)"
        )
    if out is not None and (tuple(out.shape) != tuple(z_shard.shape) or out.dtype != z_shard.dtype):
        raise RowpairRefused(
            f"template_embed_rows_zparked: out {tuple(out.shape)} {out.dtype} must match the z shard "
            f"{tuple(z_shard.shape)} {z_shard.dtype}"
        )
    say = log if log is not None else (lambda _m: None)
    lead = tuple(int(v) for v in z_shard.shape[:-3])
    C_z = int(z_shard.shape[-1])
    dev = z_shard.device
    groups = (
        [(t, [t]) for t in range(n_templ)]
        if slot_groups is None
        else [(int(rep), [int(m) for m in members]) for rep, members in slot_groups]
    )
    _guard_groups(groups, n_templ, layout, dev)
    fch = 64 if feat_channels is None else int(feat_channels)
    step, _source = templ_block_rows(
        N, c_t, n_templ, C_z, rows=rows, elem_bytes=int(z_shard.element_size()), feat_dims=fch, n_max=layout.Rmax
    )
    record_schedule(
        templ_slots=n_templ, templ_groups=groups_word(groups), templ_replicated="token_feats", templ_feat_channels=fch
    )
    if park_u is None:  # By default, offload every pair-stack output except the last.
        pu_env = os.environ.get(ENV_TEMPL_PARK_U, "").strip()
        park_u = True if pu_env == "" else _flag(ENV_TEMPL_PARK_U)
    park_u = bool(park_u) and len(groups) > 1
    r0 = layout.r0
    t_stage = time.time()
    peak = DevicePeak(dev)
    gib = float(2**30)
    moved = {"h2d": 0, "d2h": 0}
    peak.phase("park")
    zpark = ParkedStorage(z_shard, name="z_shard (template pair stack)", log=log)
    if not zpark.ok:
        record_schedule(templ_order=f"zparked:not_parked({zpark.why})")
        say(
            f"[templ] order=zparked: z shard could not be parked ({zpark.why}), falling back to the classic "
            "order (z stays on the device)"
        )
        return template_embed_rows(
            z_shard,
            layout,
            n_templ=n_templ,
            c_t=c_t,
            unit_rows_fn=unit_rows_fn,
            pair_stack_fn=pair_stack_fn,
            finish_fn=finish_fn,
            mask_loc=mask_loc,
            slot_groups=slot_groups,
            rows=rows,
            add=add,
            out=out,
            park_z=False,
            park_u=park_u,
            log=log,
            feat_channels=feat_channels,
            order="classic",
        )
    moved["d2h"] += zpark.nbytes
    record_schedule(
        templ_order="zparked",
        templ_park_z="parked",
        templ_park_z_where=zpark.where,
        templ_park_z_gib=round(zpark.nbytes / gib, 3),
        templ_park_z_chunks=zpark.chunks,
        templ_park_z_pinned_gib=zpark.pinned_gib,
    )
    peak.mark("z_parked")
    us: List[object] = []
    for gi, (rep, _members) in enumerate(groups):
        peak.phase(f"build{gi}")
        u = z_shard.new_empty(lead + (1, R, N, c_t))

        def unit_block(g0, g1, rep=rep):
            zr = _like_rows_view(zpark.block(g0 - r0, g1 - r0), z_shard)
            moved["h2d"] += int(zr.numel()) * int(zr.element_size())
            y = unit_rows_fn(zr, rep, (g0, g1))
            peak.mark(f"build{gi}", 0)
            del zr
            if y.dim() != len(lead) + 4 or int(y.shape[-4]) != 1:
                raise RowpairRefused(
                    f"template_embed_rows_zparked: unit_rows_fn returned {tuple(y.shape)} for slot {rep} rows "
                    f"{g0}:{g1}; expected [..., 1, {g1 - g0}, {N}, {c_t}]"
                )
            return y

        u = produce_rows_(u, layout, unit_block, op="set", block_rows=step)
        peak.mark(f"built{gi}")
        peak.phase(f"stack{gi}")
        y = pair_stack_fn(u, mask_loc)
        if tuple(int(v) for v in y.shape) != tuple(int(v) for v in u.shape):
            raise RowpairRefused(
                f"template_embed_rows_zparked: pair_stack_fn returned {tuple(y.shape)} for a slab of shape "
                f"{tuple(u.shape)}, expected the same shape"
            )
        del u
        peak.mark(f"stack{gi}")
        if park_u and gi < len(groups) - 1:
            y = ParkedStorage(y.contiguous(), name=f"template slab u (slot group {gi})", log=log)
            if y.ok:
                moved["d2h"] += y.nbytes
        us.append(y)
        del y
    slot_to_group = {}
    for gi, (_rep, members) in enumerate(groups):
        for m in members:
            slot_to_group[int(m)] = gi
    n_u_parked = sum(1 for ug in us if isinstance(ug, ParkedStorage) and ug.ok)
    record_schedule(templ_park_u=("off" if not park_u else f"{n_u_parked}of{len(us)}"))
    # Run finish_fn while z stays on host, using the same row blocks as the `classic` order.
    peak.phase("close")
    n_loc = int(layout.n_loc)
    rd = z_shard.dim() - 3
    tgt = None
    if not add:
        tgt = (
            out
            if out is not None
            else torch.empty(tuple(int(v) for v in z_shard.shape), dtype=z_shard.dtype, device=dev)
        )
    if n_loc > 0:
        unit = int(layout.align or chunk_align())
        per_row = max(1, int(z_shard.numel()) // max(1, n_loc))
        block_rows, source = choose_block_rows(
            elems_per_row=per_row, elem_bytes=int(z_shard.element_size()), rows=step, align=unit, n_max=layout.n_max
        )
        blocks = iter_row_blocks(layout, block_rows, unit)
        record_schedule(produce_block_rows=block_rows, produce_block_source=source)
        for b0, b1, g0, g1 in blocks:
            blk = {}
            for gi in set(slot_to_group.values()):
                ug = us[gi]
                blk[gi] = (
                    ug.block(b0, b1)[..., 0, :, :, :] if isinstance(ug, ParkedStorage) else ug[..., 0, b0:b1, :, :]
                )
            t = torch.stack([blk[slot_to_group[ti]] for ti in range(n_templ)], dim=-4)
            del blk
            y = finish_fn(t)
            del t
            if y.dim() != len(lead) + 3 or int(y.shape[-1]) != C_z:
                raise RowpairRefused(
                    f"template_embed_rows_zparked: finish_fn returned {tuple(y.shape)} for rows {g0}:{g1}; expected "
                    f"[..., {g1 - g0}, {N}, {C_z}]"
                )
            zr = _like_rows_view(zpark.block(b0, b1), z_shard)
            moved["h2d"] += int(zr.numel()) * int(zr.element_size())
            peak.mark("close", 0)
            if add:
                if tuple(y.shape) != tuple(zr.shape):
                    raise RowpairRefused(
                        f"template_embed_rows_zparked: fn returned {tuple(y.shape)} for global rows {g0}:{g1}; "
                        f"expected {tuple(zr.shape)}"
                    )
                zr.add_(y)
                zpark.write_block(b0, b1, zr)
                moved["d2h"] += int(zr.numel()) * int(zr.element_size())
            else:
                val = zr + y
                dst = tgt.narrow(rd, b0, b1 - b0)
                if tuple(val.shape) != tuple(dst.shape):
                    raise RowpairRefused(
                        f"template_embed_rows_zparked: fn returned {tuple(val.shape)} for global rows {g0}:{g1}; "
                        f"expected {tuple(dst.shape)}"
                    )
                dst.copy_(val)
                del val
            del y, zr
    for ug in us:
        if isinstance(ug, ParkedStorage):
            ug.drop()
    ug = None  # Drop the loop variable so its tensor is freed before z is restored.
    del us, ug
    peak.phase("restore")
    peak.mark("before_restore")
    zpark.restore()
    moved["h2d"] += zpark.nbytes
    pk = peak.close("restored")
    phases_word = ",".join(f"{k}:{v:.2f}" for k, v in (pk.get("phases") or {}).items())
    record_schedule(templ_zparked_phases_gib=phases_word)
    record_schedule(
        templ_zparked_h2d_gib=round(moved["h2d"] / gib, 3),
        templ_zparked_d2h_gib=round(moved["d2h"] / gib, 3),
        templ_zparked_peak_gib=pk.get("sampled_peak_gib", pk["peak_gib"]),
        templ_zparked_peak_at=pk.get("sampled_at", pk["at"]),
        templ_zparked_s=round(time.time() - t_stage, 3),
    )
    say(
        f"[templ] order=zparked: {len(groups)} slot group(s), row block {step}; z parked first "
        f"({zpark.nbytes / gib:.2f} GiB {zpark.where}), slabs parked {n_u_parked if park_u else 'off'}; moved h2d "
        f"{moved['h2d'] / gib:.2f} GiB d2h {moved['d2h'] / gib:.2f} GiB; sampled device residency max "
        f"{pk.get('sampled_peak_gib', pk['peak_gib']):.2f} GiB at {pk.get('sampled_at', pk['at'])}; per phase "
        f"[{phases_word}] GiB (entry {pk['entry_gib']:.2f}, exit {pk['exit_gib']:.2f} GiB); "
        f"{time.time() - t_stage:.1f}s"
    )
    return z_shard if add else tgt


def template_embed_dense(
    z,
    *,
    n_templ: int,
    unit_fn: Callable[[object, int, Tuple[int, int]], object],
    pair_stack_fn: Callable[[object, object], object],
    finish_fn: Callable[[object], object],
    mask=None,
):
    """Compute the dense reference on one device, without slot de-duplication."""
    N = int(z.shape[-2])
    us = [pair_stack_fn(unit_fn(z, t, (0, N)), mask) for t in range(int(n_templ))]
    t = torch.cat(us, dim=-4)
    del us
    return z + finish_fn(t)

"""Tensor-parallel Protenix-v2 `TemplateEmbedder` (pairformer.py, AF3 Algorithm 16).

Runs on opt_core's row-sharded template driver. Each rank holds only its rows [T, R, N, *] of the
template pair features.

What is Protenix's here is the code for the template feature, the input projections, the pair stack,
the template average and the final projection; the schedule is opt_core's. Templates are summed one
at a time in slot order, as upstream does.
"""

from typing import Any, Callable, Dict, Mapping, Optional

import torch
import torch.nn.functional as F

from opt_core.mem.rowpair import RowpairRefused
from opt_core.mem.rowpair import template as core_template
from opt_core.mem.rowpair.dist import Layout, require_sharded
from opt_core.mem.rowpair.evidence import record_schedule
from opt_core.mem.rowpair.shard import ln_rows_guarded
from opt_core.mem.rowpair.trunk import same_rows

DENSE_KEYS = ("template_distogram", "template_pseudo_beta_mask", "template_unit_vector", "template_backbone_frame_mask")
# A compacted feature dict has these [T, N] masks instead of DENSE_KEYS.
PB1D, BB1D = "template_pseudo_beta_mask_1d", "template_backbone_frame_mask_1d"
DENSE_FREE_MARKER = "template_pair_dense_free"
REAL_MARKER = "template_real_rows"
FEATURE_DIMS = {"dgram": 39, "pb2d": 1, "uv": 3, "bb2d": 1}
REAL_KEYS = ("template_pb_pos", "template_pb_mask_1d", "template_ca_pos", "template_frame_R", "template_bb_mask_1d")
ROUTE_ROWS = {
    "ptx_tp.template": ("protenix_opt.tp_bind.template", ("tp_template_embedder", "template_embedder_is_active"))
}
N_AATYPE = 32  # Size of protenix STD_RESIDUES_WITH_GAP.
BLOCK_ROWS = 128


def template_embedder_is_active(te, feats: Mapping[str, Any]) -> bool:
    """Return whether upstream's TemplateEmbedder.forward does any work."""
    return "template_aatype" in feats and int(getattr(te, "n_blocks", 0)) >= 1


def n_slots(feats: Mapping[str, Any]) -> int:
    return int(feats["template_aatype"].shape[-2])


def slice_template_inputs_to_rows(feats: Mapping[str, Any], layout: Layout) -> Dict[str, Any]:
    """Slice dense template pair features to this rank's rows [T, R, N, F]."""
    if not any(k in feats for k in DENSE_KEYS):
        return dict(feats)
    d = dict(feats)
    for k in ("template_pseudo_beta_mask", "template_backbone_frame_mask"):
        if k in d and d[k].dim() == 3:
            d[k] = d[k].unsqueeze(-1)
    return core_template.slice_template_inputs_to_rows(d, layout, DENSE_KEYS, missing="refuse")


def slot_census(feats: Mapping[str, Any]) -> core_template.SlotCensus:
    """Count real and dummy template slots from the available masks."""
    masks = [feats[k] for k in (PB1D, BB1D, "template_pb_mask_1d", "template_bb_mask_1d") if k in feats]
    if not masks:
        T = n_slots(feats)
        masks = [
            feats[k].reshape(T, -1) for k in ("template_pseudo_beta_mask", "template_backbone_frame_mask") if k in feats
        ]
    if not masks:
        raise RowpairRefused(
            "protenix template binding: the feature dict contains template_aatype but no template mask (expected "
            f"one of {PB1D}, {BB1D}, template_pseudo_beta_mask, template_backbone_frame_mask)"
        )
    return core_template.slot_census(*masks)


def _outer_rows(m, slots, g0: int, g1: int):
    x = m[list(slots)]
    return (x[:, g0:g1, None] * x[:, None, :]).to(torch.float32).unsqueeze(-1)


def pair_rows_source(
    feats: Mapping[str, Any], layout: Layout, *, real_rows_fn: Optional[Callable] = None
) -> core_template.TemplatePairRows:
    """Return a `TemplatePairRows` for dense, compacted or per-token template features."""
    T = n_slots(feats)
    if "template_distogram" in feats:
        t = feats["template_distogram"]
        if t.dim() < 4 or int(t.shape[-3]) != layout.R or int(t.shape[-2]) != layout.N:
            raise RowpairRefused(
                f"protenix template binding: dense template pair features with shape {tuple(t.shape)} must be sliced "
                f"to R={layout.R} of N={layout.N} rows at trunk entry (slice_template_inputs_to_rows)"
            )
        rows = {
            "dgram": feats["template_distogram"],
            "pb2d": feats["template_pseudo_beta_mask"],
            "uv": feats["template_unit_vector"],
            "bb2d": feats["template_backbone_frame_mask"],
        }
        rows = {k: (v if v.dim() == 4 else v.unsqueeze(-1)) for k, v in rows.items()}
        return core_template.TemplatePairRows(layout, T, rows=rows)
    pb_key = PB1D if PB1D in feats else ("template_pb_mask_1d" if "template_pb_mask_1d" in feats else None)
    bb_key = BB1D if BB1D in feats else ("template_bb_mask_1d" if "template_bb_mask_1d" in feats else None)
    if pb_key is None or bb_key is None:
        raise RowpairRefused(
            f"protenix template binding: template feature format not supported, expected dense ({DENSE_KEYS[0]}), "
            f"compacted ({PB1D} and {BB1D}) or per-token ({REAL_MARKER}) features"
        )
    pb1d, bb1d = feats[pb_key], feats[bb_key]
    dev = pb1d.device
    real = REAL_MARKER in feats
    if real and real_rows_fn is None:
        raise RowpairRefused(
            f"protenix template binding: real_rows_fn is required when the features contain {REAL_MARKER}"
        )
    cache: Dict[Any, Any] = {}

    def slot_rows(t: int, g0: int, g1: int):
        key = (t, g0, g1)
        if key not in cache:
            cache.clear()
            is_real = real and (float(pb1d[t].sum()) != 0.0 or float(bb1d[t].sum()) != 0.0)
            if is_real:
                dg, pb2d, uv, bb2d = real_rows_fn(feats, t, g0, g1, dev)
                cache[key] = (dg, pb2d.unsqueeze(-1), uv, bb2d.unsqueeze(-1))
            else:
                n = g1 - g0
                cache[key] = (
                    torch.zeros((n, layout.N, 39), dtype=torch.float32, device=dev),
                    _outer_rows(pb1d, [t], g0, g1)[0],
                    torch.zeros((n, layout.N, 3), dtype=torch.float32, device=dev),
                    _outer_rows(bb1d, [t], g0, g1)[0],
                )
        return cache[key]

    idx = {"dgram": 0, "pb2d": 1, "uv": 2, "bb2d": 3}

    def provider(k):
        return lambda slots, g0, g1: torch.stack([slot_rows(int(t), g0, g1)[idx[k]] for t in slots], dim=0)

    return core_template.TemplatePairRows(layout, T, computed={k: provider(k) for k in FEATURE_DIMS})


def at_rows(
    feats: Mapping[str, Any], acc: core_template.TemplatePairRows, slot: int, g0: int, g1: int, z_dtype
) -> torch.Tensor:
    """Return one template's 108-channel feature for global rows [g0, g1) as [rows, N, 108].

    Follows `TemplateEmbedder.forward`'s per-template block.
    """
    n, N, r0 = g1 - g0, acc.N, acc.r0
    asym_id = feats["asym_id"]
    multichain_mask = same_rows(asym_id, g0, g1).to(z_dtype)
    pair_mask = torch.ones((n, N), dtype=z_dtype, device=asym_id.device)
    i0, i1 = g0 - r0, g1 - r0
    dgram = acc.rows("dgram", [slot], i0, i1)[0]
    pseudo_beta_mask_2d = acc.rows("pb2d", [slot], i0, i1)[0][..., 0]
    unit_vector = acc.rows("uv", [slot], i0, i1)[0]
    backbone_mask_2d = acc.rows("bb2d", [slot], i0, i1)[0][..., 0]
    to_concat = []
    dgram = dgram * multichain_mask[..., None] * pair_mask[..., None]
    pseudo_beta_mask_2d = pseudo_beta_mask_2d * multichain_mask * pair_mask
    to_concat.append(dgram)
    to_concat.append(pseudo_beta_mask_2d.unsqueeze(-1))
    aatype = F.one_hot(feats["template_aatype"][slot], num_classes=N_AATYPE)
    to_concat.append(aatype.unsqueeze(-3).expand(n, -1, -1))  # [i, j] = aatype[j]
    to_concat.append(aatype[g0:g1].unsqueeze(-2).expand(-1, N, -1))  # [i, j] = aatype[i]
    unit_vector = unit_vector * multichain_mask[..., None] * pair_mask[..., None]
    to_concat.append(unit_vector)
    backbone_mask_2d = backbone_mask_2d * multichain_mask * pair_mask
    to_concat.append(backbone_mask_2d.unsqueeze(-1))
    return torch.concat(to_concat, dim=-1)


def template_update_(
    te,
    feats: Mapping[str, Any],
    z_shard,
    layout: Layout,
    *,
    pair_block: Callable,
    add: bool = True,
    rows: int = BLOCK_ROWS,
    real_rows_fn: Optional[Callable] = None,
    log: Optional[Callable[[str], None]] = None,
    triangle_multiplicative: str = "torch",
    triangle_attention: str = "torch",
    inplace_safe: bool = True,
    chunk_size: Optional[int] = None,
):
    """Add the template embedding to the rows of z_shard [R, N, c_z].

    With add=False, return the sum and leave z_shard unchanged.
    """
    if not template_embedder_is_active(te, feats):
        return z_shard
    require_sharded(layout, "protenix template binding")
    say = log if log is not None else (lambda _m: None)
    T = n_slots(feats)
    census = slot_census(feats)
    note = core_template.note_all_dummy(census, templated=REAL_MARKER in feats, tag="protenix template embedder")
    if note and layout.rank == 0:
        say(note)
    acc = pair_rows_source(feats, layout, real_rows_fn=real_rows_fn)
    keys = [feats["template_aatype"]] + [feats[k] for k in (PB1D, BB1D) + REAL_KEYS + DENSE_KEYS if k in feats]
    groups = core_template.template_slot_groups(keys, T, layout, device=z_shard.device)
    z_dtype = z_shard.dtype
    kw = dict(
        triangle_multiplicative=triangle_multiplicative,
        triangle_attention=triangle_attention,
        inplace_safe=inplace_safe,
        chunk_size=chunk_size,
    )

    def unit_rows_fn(z_rows, slot: int, g: tuple):
        g0, g1 = g
        w = te.linear_no_bias_z(te.layernorm_z(z_rows))
        v = w + te.linear_no_bias_a(at_rows(feats, acc, slot, g0, g1, z_dtype))
        return v.unsqueeze(-4)

    def pair_stack_fn(u, mask_loc):
        v = u[0]
        for blk in te.pairformer_stack.blocks:
            v = pair_block(blk, v, layout, **kw)
        return ln_rows_guarded(te.layernorm_v, v, rows_dim=-3, block=BLOCK_ROWS).unsqueeze(0)

    def finish_fn(t):
        u = 0
        for k in range(T):
            u = u + t[k]
        u = u / (1e-7 + T)
        return te.linear_no_bias_u(te.relu(u))

    c_t = int(te.linear_no_bias_z.weight.shape[0]) if hasattr(te.linear_no_bias_z, "weight") else int(te.c)
    record_schedule(
        templ_bind="protenix_v2",
        templ_replicated="template_aatype,template 1-D masks,per-token template coordinates,asym_id",
    )
    form = "dense_sliced" if DENSE_KEYS[0] in feats else "row_born"
    say(f"{acc.describe()} real={census.real} form={form} groups={core_template.groups_word(groups)} block_rows={rows}")
    out = core_template.template_embed_rows(
        z_shard,
        layout,
        n_templ=T,
        c_t=c_t,
        unit_rows_fn=unit_rows_fn,
        pair_stack_fn=pair_stack_fn,
        finish_fn=finish_fn,
        mask_loc=None,
        slot_groups=groups,
        rows=rows,
        add=add,
        log=say,
    )
    return out


def tp_template_embedder(
    te,
    input_feature_dict: Mapping[str, Any],
    z_shard,
    layout: Layout,
    *,
    pair_block: Optional[Callable] = None,
    pair_mask=None,
    triangle_attention: str = "torch",
    triangle_multiplicative: str = "torch",
    inplace_safe: bool = False,
    chunk_size: Optional[int] = None,
    add_to_z: bool = False,
    real_rows_fn: Optional[Callable] = None,
    log=None,
):
    """Run the template embedder on a row shard, adding its output to z_shard in place.

    Return the int 0 when the embedder is inactive, as upstream does.
    """
    if not add_to_z:
        raise RowpairRefused(
            "protenix template binding: tp_template_embedder only supports in-place updates (add_to_z=True)"
        )
    if pair_mask is not None:
        raise RowpairRefused("protenix template binding: pair_mask is not supported and must be None")
    if pair_block is None:
        raise RowpairRefused(
            "protenix template binding: tp_template_embedder requires the pair_block argument (the tensor-parallel "
            "function for a PairformerBlock with c_s=0)"
        )
    if not template_embedder_is_active(te, input_feature_dict):
        return 0
    return template_update_(
        te,
        input_feature_dict,
        z_shard,
        layout,
        pair_block=pair_block,
        add=True,
        real_rows_fn=real_rows_fn,
        log=log,
        triangle_multiplicative=triangle_multiplicative,
        triangle_attention=triangle_attention,
        inplace_safe=inplace_safe,
        chunk_size=chunk_size,
    )

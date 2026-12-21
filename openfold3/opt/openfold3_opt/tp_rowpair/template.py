"""OpenFold3's template embedder on row shards: `TemplateEmbedderAllAtom` (`latent/template_module.py`).

Adds this rank's rows of the template embedding to z. Slots with identical features are embedded once.

Features follow `TemplatePairEmbedderAllAtom`, `feature_embedders/template_embedders.py`. Each
slot's pair stack follows `TemplatePairStack` of `TemplatePairBlock`. Feature rows are OpenFold3's
`_embed_feats` code restricted to global rows `g0:g1`.
"""

from __future__ import annotations


import torch

from . import core as C
from . import pairstack as PS
from .data import LAZY_FLAG, REAL_FLAG, PB_COORDS_KEY, FRAMES_KEY, ASYM_KEY, EDGES_KEY

# Shapes when dense: [1, n_templ, N, N, n_bins] and [1, n_templ, N, N, 3].
TEMPLATE_PAIR_KEYS = ("template_distogram", "template_unit_vector")
TEMPLATE_TOKEN_KEYS = ("template_restype", "template_pseudo_beta_mask", "template_backbone_frame_mask")

C.register(
    "template",
    (
        "template_embed_rows",
        "TemplatePairRows",
        "slot_census",
        "template_slot_groups",
        "same_chain_rows",
        "real_template_rows",
    ),
)


class TemplateRefused(RuntimeError):
    pass


def is_lazy(batch) -> bool:
    """Return True if the batch holds lazy template placeholders, not dense pair features."""
    flag = batch.get(LAZY_FLAG)
    if bool(flag.any()) if torch.is_tensor(flag) else bool(flag):
        return True
    dg = batch.get("template_distogram")
    return dg is not None and int(dg.shape[-2]) == 1 and int(batch["template_restype"].shape[-2]) != 1


def has_real_precursors(batch) -> bool:
    flag = batch.get(REAL_FLAG)
    return flag is not None and (bool(flag.any()) if torch.is_tensor(flag) else bool(flag))


def computed_template_rows(batch, lay, n_templ, lead, uv):
    """Return a row accessor that computes template pair features from per-token template inputs."""
    T = C.seam("template")
    missing = [k for k in (PB_COORDS_KEY, FRAMES_KEY, ASYM_KEY, EDGES_KEY) if k not in batch]
    if missing:
        raise TemplateRefused(f"the batch has real template slots ({REAL_FLAG}) but is missing their inputs {missing}")
    pb = batch[PB_COORDS_KEY]
    if pb.dtype != torch.int64:
        raise TemplateRefused(
            f"{PB_COORDS_KEY} has dtype {pb.dtype}, expected int64 (float64 coordinates stored as int64 bit patterns)"
        )
    n_bins = int(batch["template_distogram"].shape[-1])
    e = batch[EDGES_KEY]
    if e.dtype != torch.int64 or int(e.shape[-1]) != n_bins or int(e.shape[-2]) != 2 or e.numel() != 2 * n_bins:
        raise TemplateRefused(
            f"{EDGES_KEY} has shape {tuple(e.shape)} and dtype {e.dtype}, expected [.., 2, n_bins={n_bins}] "
            "int64 (one query per batch)"
        )
    edges = e.reshape(2, n_bins).view(torch.float64)
    return T.real_template_rows(
        lay,
        n_templ,
        pb_coords=pb.view(torch.float64),
        pb_mask=batch["template_pseudo_beta_mask"],
        frames=batch[FRAMES_KEY],
        frame_mask=batch["template_backbone_frame_mask"],
        asym_id=batch[ASYM_KEY],
        edges=edges,
        feature_dtype=uv.dtype,
        out_device=uv.device,
        lead=lead,
    )


def template_rows(batch, lay):
    """Return a row accessor for this rank's template pair features."""
    T = C.seam("template")
    n_templ = int(batch["template_restype"].shape[-3])
    lead = tuple(int(v) for v in batch["template_restype"].shape[:-3])
    uv = batch["template_unit_vector"]
    if is_lazy(batch):
        if has_real_precursors(batch):
            return computed_template_rows(batch, lay, n_templ, lead, uv)
        census = T.slot_census(batch["template_pseudo_beta_mask"], batch["template_backbone_frame_mask"], slot_dim=-2)
        dims = {
            "template_distogram": int(batch["template_distogram"].shape[-1]),
            "template_unit_vector": int(uv.shape[-1]),
        }
        return T.TemplatePairRows(
            lay, n_templ, lazy_dummy=census, feature_dims=dims, lead=lead, dtype=uv.dtype, device=uv.device
        )
    rows = {}
    for k in TEMPLATE_PAIR_KEYS:
        t = batch[k]
        if int(t.shape[-3]) == lay.N and int(t.shape[-2]) == lay.N:
            rows[k] = C.fn("shard", "shard_rows")(t, lay, dim=-3)
        elif int(t.shape[-3]) == lay.R and int(t.shape[-2]) == lay.N:
            rows[k] = t
        else:
            raise TemplateRefused(
                f"{k} has shape {tuple(t.shape)}, expected dense [.., T, N={lay.N}, N, F], this rank's rows [.., T, "
                f"R={lay.R}, N, F], or the lazy placeholders [.., T, 1, 1, F] with {LAZY_FLAG}"
            )
    return T.TemplatePairRows(lay, n_templ, rows=rows, lead=lead)


def embed_feats_rows(tpe, batch, acc, slot: int, g0: int, g1: int, lay):
    """Compute `TemplatePairEmbedderAllAtom._embed_feats` for one slot and global rows `g0:g1`.

    Returns [.., 1, g1 - g0, N, c_t]. Terms are added in upstream's order.
    """
    same = C.fn("template", "same_chain_rows")(batch["asym_id"], g0, g1)
    dtype = batch["template_unit_vector"].dtype
    i0, i1 = g0 - lay.r0, g1 - lay.r0
    pb = batch["template_pseudo_beta_mask"][..., [slot], :]
    bb = batch["template_backbone_frame_mask"][..., [slot], :]
    pseudo_beta_pair_mask = (pb[..., g0:g1, None] * pb[..., None, :])[..., None] * same
    backbone_frame_pair_mask = (bb[..., g0:g1, None] * bb[..., None, :])[..., None] * same
    template_distogram = acc.rows("template_distogram", [slot], i0, i1)
    x, y, z = acc.rows("template_unit_vector", [slot], i0, i1).unbind(dim=-1)
    rt = batch["template_restype"][..., [slot], :, :]
    n_token = int(rt.shape[-2])
    template_restype_ti = rt[..., g0:g1, None, :].expand(*rt.shape[:-2], g1 - g0, n_token, -1)
    template_restype_tj = rt[..., None, :, :].expand(*rt.shape[:-2], g1 - g0, n_token, -1)
    a = tpe.dgram_linear(template_distogram)
    a = a + tpe.pseudo_beta_mask_linear(pseudo_beta_pair_mask)
    a = a + tpe.aatype_linear_1(template_restype_ti.to(dtype=dtype))
    a = a + tpe.aatype_linear_2(template_restype_tj.to(dtype=dtype))
    a = a + tpe.x_linear(x[..., None])
    a = a + tpe.y_linear(y[..., None])
    a = a + tpe.z_linear(z[..., None])
    a = a + tpe.backbone_mask_linear(backbone_frame_pair_mask)
    return a


def slot_groups(batch, acc, lay, device):
    """Group template slots with identical features so they are embedded once."""
    n_templ = int(batch["template_restype"].shape[-3])
    keys = [
        batch["template_restype"].movedim(-3, 0),
        batch["template_pseudo_beta_mask"].movedim(-2, 0),
        batch["template_backbone_frame_mask"].movedim(-2, 0),
    ]
    if acc.mode == "rows":
        keys += [acc.rows(k, list(range(n_templ)), 0, lay.R).movedim(-4, 0) for k in acc.keys()]
    elif acc.mode == "computed":
        keys += [batch[PB_COORDS_KEY].movedim(-3, 0), batch[FRAMES_KEY].movedim(-4, 0)]
    return C.fn("template", "template_slot_groups")(keys, n_templ, lay, device=device)


def template_embedder_add_rows_(
    te, batch, z_loc, pair_mask_loc, lay, census_tag=None, chunk_size=None, _mask_trans=True, inplace_safe=True, **flags
):
    """Add this rank's rows of the template embedding to `z_loc` in place and return it."""
    PS.refuse_kernel_flags("TemplateEmbedder", **flags)
    T = C.seam("template")
    tpe, stack = te.template_pair_embedder, te.template_pair_stack
    if getattr(stack, "chunk_size_tuner", None) is not None:
        raise TemplateRefused(
            "tune_chunk_size=true is not supported in multi-GPU runs. Set tune_chunk_size=false in the runner yaml."
        )
    if getattr(stack, "training", False) or torch.is_grad_enabled():
        raise TemplateRefused("the template embedder on row shards supports inference only (eval mode, no grad)")
    if not inplace_safe:
        raise TemplateRefused("the template embedder on row shards requires inplace_safe=True")
    comm = C.comm()
    log = comm.log if comm.verbose else None
    n_templ = int(batch["template_restype"].shape[-3])
    c_t = int(tpe.linear_z.out_features) if hasattr(tpe.linear_z, "out_features") else int(tpe.linear_z.weight.shape[0])
    acc = template_rows(batch, lay)
    if log is not None:
        log(acc.describe() + (f" {census_tag}" if census_tag else ""))
    groups = slot_groups(batch, acc, lay, device=z_loc.device)
    mask_t = pair_mask_loc.to(dtype=z_loc.dtype)  # Pair mask rows [1, n_loc, N], cast to z's dtype as upstream does.

    def unit_rows_fn(z_rows, slot, rows):
        g0, g1 = rows
        zr = tpe.linear_z(tpe.layer_norm_z(z_rows))
        return zr[..., None, :, :, :] + embed_feats_rows(tpe, batch, acc, int(slot), int(g0), int(g1), lay)

    def pair_stack_fn(u, _mask_loc):  # Run one slot's pair stack and final LayerNorm.
        u4 = PS.pair_stack_rows(
            stack.blocks,
            u[..., 0, :, :, :],
            mask_t,
            lay,
            chunk_size=chunk_size,
            inplace_safe=inplace_safe,
            _mask_trans=_mask_trans,
        )
        return C.fn("shard", "ln_rows_guarded")(stack.layer_norm, u4, rows_dim=-3)[..., None, :, :, :]

    def finish_fn(t):
        t = torch.sum(t, dim=-4) / n_templ
        t = torch.nn.functional.relu(t)
        return te.linear_t(t)

    budget = {"feat_channels": acc.transient_channels} if acc.mode == "computed" else {}
    return T.template_embed_rows(
        z_loc,
        lay,
        n_templ=n_templ,
        c_t=c_t,
        unit_rows_fn=unit_rows_fn,
        pair_stack_fn=pair_stack_fn,
        finish_fn=finish_fn,
        mask_loc=pair_mask_loc,
        slot_groups=groups,
        add=True,
        log=log,
        **budget,
    )

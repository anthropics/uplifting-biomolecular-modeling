# Parts are from OpenFold3's atomize_utils.py and the files named below.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): computes the confidence heads and
# scores from each GPU's rows.
"""Computes OpenFold3's auxiliary heads + confidence scores with the pair representation row-sharded
(`heads/head_modules.py` `AuxiliaryHeadsAllAtom.forward`, `heads/prediction_heads.py`
`PairformerEmbedding` / `PredictedAlignedErrorHead` / `PredictedDistanceErrorHead` /
`DistogramHead`, `core/metrics/{confidence,sample_ranking,aggregate_confidence_ranking}.py`,
`runner.py` `_compute_confidence_scores`).

PAE, PDE and distogram logits are softmaxed and reduced one row block at a time, with pTM terms
reduced in OpenFold3's `compute_ptm` order. Rank 0 assembles the pTM matrix of one token subset at a
time, and `finish_context_idx` runs `compute_ptm`'s closing statements on it verbatim. The
chain-pair / bespoke tables are `compute_chain_pair_iptm`'s closing statements, vectorized, with
OpenFold3 0.5.0's per-sample frame masks. Token frames are computed from the start-atom rows of
`get_token_frame_atoms`' all-pairs search, then its per-token statements. The clash check keeps
`compute_has_clash`'s loop, and `embed_zij_rows` is `PairformerEmbedding.embed_zij` on global rows.
"""

from __future__ import annotations

import math
from typing import Dict

import torch

from opt_core.clashes import without_tf32

from . import core as C
from . import pairstack as PS

C.register("heads", ("embed_rows", "logit_rows", "sym_logit_rows", "conf_rows", "ZTrunkPlan"))
C.register("confidence", ("ContextReducer",))
C.register("dist", ("gather_rows_to_rank0_host",))
C.register("frames", ("nearest_atoms_rows", "count_pairs_within", "frame_rows"))


class ConfidenceRefused(RuntimeError):
    pass


def check_trunk_shard(z_loc, lay) -> None:
    """Raise unless `z_loc` holds this rank's trunk pair rows at batch size 1."""
    N, C_z = lay.N, int(z_loc.shape[-1])
    if (
        z_loc.dim() < 3
        or int(z_loc.shape[-3]) != lay.R
        or int(z_loc.shape[-2]) != N
        or z_loc.numel() != lay.R * N * C_z
    ):
        raise ConfidenceRefused(
            f"zij_trunk has shape {tuple(z_loc.shape)}, expected [1, (1,) {lay.R}, {N}, C] (batch size 1)"
        )


def rows4(z_rows):
    """View [..., w, N, C] rows with unit leading dims as [1, w, N, C] without copying."""
    return z_rows.reshape((1,) + tuple(z_rows.shape[-3:]))


def ztrunk_plan(z_loc, lay, passes: int = 1, log=None):
    check_trunk_shard(z_loc, lay)
    return C.seam("heads").ZTrunkPlan(z_loc.detach(), passes=int(passes), name="z_trunk", log=log)


def trunk_contact_rows(ah, zsrc, lay, config, S: int = 1):
    """Return distogram contact-probability rows [1, n_loc, N] for this rank.

    Must be called before the trunk shard is offloaded or overwritten.
    """
    dist_cfg = config.confidence.distogram
    ends = torch.linspace(dist_cfg["bin_min"], dist_cfg["bin_max"], dist_cfg["no_bins"] + 1, device=zsrc.device)[1:]
    rows, _ = C.seam("heads").conf_rows(lay.N, 64, None, int(S))
    return distogram_contact_rows(ah, rows4(zsrc) if torch.is_tensor(zsrc) else zsrc, lay, ends <= 8.0, rows=rows)


def embed_zij_rows(pe, si_input, z_rows, x_pred, g0: int, g1: int):
    """Compute `PairformerEmbedding.embed_zij` for global pair rows `g0:g1`.

    Shapes: si_input [N, c], z_rows [w, N, C], x_pred [S, N, 3] -> [S, w, N, C].
    """
    zij = z_rows
    orig_dtype = zij.dtype
    with torch.amp.autocast(device_type="cuda", dtype=torch.float32):
        zij = zij + pe.linear_i(si_input.unsqueeze(-2))[g0:g1, :, :] + pe.linear_j(si_input.unsqueeze(-3))
        bins = torch.linspace(pe.min_bin, pe.max_bin, pe.no_bin, device=zij.device, dtype=zij.dtype)
        squared_bins = bins**2
        upper = torch.cat([squared_bins[1:], squared_bins.new_tensor([pe.inf])], dim=-1)
        dij = torch.sum((x_pred[..., g0:g1, None, :] - x_pred[..., None, :, :]) ** 2, dim=-1, keepdims=True)
        dij = ((dij > squared_bins) * (dij < upper)).type(x_pred.dtype)
        zij = zij + pe.linear_distance(dij)
    return zij.to(dtype=orig_dtype)


def pairformer_embedding_rows(
    pe, si_input, si, z2, x_pred, single_mask, pair_mask_loc, lay,
    chunk_size=None,
    inplace_safe=False,
    _mask_trans=True,
    inplace=False,
    after_embed=None,
    **flags,
):
    """Run `PairformerEmbedding.pairformer_emb` with the pair representation sharded by rows.

    Returns (si [S, N, c_s], zij [S, n_loc, N, C]). With `inplace`, zij reuses the trunk shard's storage.
    """
    HD = C.seam("heads")
    S = int(x_pred.shape[0])
    zc = HD.embed_rows(
        lambda z_blk, g0, g1: embed_zij_rows(pe, si_input, rows4(z_blk)[0], x_pred, g0, g1),
        z2,
        lay,
        lead_out=(S,),
        inplace=bool(inplace),
        out_dtype=z2.dtype,
        bins=int(pe.no_bin),
    )
    if after_embed is not None:
        after_embed()
    si = si.unsqueeze(0).expand(S, *si.shape[-2:]).clone()
    use_kernels = any(
        bool(flags.get(k))
        for k in ("use_deepspeed_evo_attention", "use_cueq_triangle_kernels", "use_triton_triangle_kernels")
    )
    if use_kernels and S > 1:
        chunk_size = None
    s_out = []
    for s in range(S):
        si_s, z_s = PS.pairformer_stack_rows(
            pe.pairformer_stack,
            si[s : s + 1],
            zc[s : s + 1],
            single_mask[s : s + 1],
            pair_mask_loc.unsqueeze(0),
            lay,
            chunk_size=chunk_size,
            inplace_safe=inplace_safe,
            _mask_trans=_mask_trans,
            **flags,
        )
        s_out.append(si_s)
        copied = z_s.data_ptr() != zc[s : s + 1].data_ptr()
        if copied:
            zc[s : s + 1].copy_(z_s)
        C.fn("evidence", "record_schedule")(conf_pairstack=("copy" if copied else "inplace"))
        del z_s
    return torch.cat(s_out, dim=0), zc


def token_frame_atoms_rows(
    batch: dict,
    x: torch.Tensor,
    atom_mask: torch.Tensor,
    angle_threshold: float = 25.0,
    eps: float = 1e-8,
    inf: float = 1e9,
):
    """Compute `get_token_frame_atoms(batch, x, atom_mask, ...)` with a row-wise atom search.

    The nearest-atom search covers token start atoms, and everything after is upstream's per-token code.
    """
    from openfold3.core.utils.atomize_utils import broadcast_token_feat_to_atoms, get_token_atom_index_offset

    atom_asym_id = broadcast_token_feat_to_atoms(
        token_mask=batch["token_mask"], num_atoms_per_token=batch["num_atoms_per_token"], token_feat=batch["asym_id"]
    )
    start_atom_index = batch["start_atom_index"].long()
    start_atom_index = start_atom_index.expand(*x.shape[:-2], start_atom_index.shape[-1])
    closest = C.fn("frames", "nearest_atoms_rows")(
        x,
        start_atom_index,
        atom_mask.expand(*x.shape[:-2], atom_mask.shape[-1]),
        atom_asym_id.expand(*x.shape[:-2], atom_asym_id.shape[-1]),
        k=3,
        eps=eps,
        inf=inf,
    )
    a_index, c_index = closest[..., 1], closest[..., 2]
    is_standard_protein = batch["is_protein"] * (1 - batch["is_atomized"])
    is_standard_nucleotide = (batch["is_dna"] + batch["is_rna"]) * (1 - batch["is_atomized"])
    restype = batch["restype"]
    off, msk = {}, {}
    for name in ("N", "CA", "C", "C3'", "C1'", "C4'"):
        off[name], msk[name] = get_token_atom_index_offset(atom_name=name, restype=restype)
    frame_atoms = {
        "a": {
            "index": a_index * batch["is_atomized"]
            + (start_atom_index + off["N"]) * is_standard_protein
            + (start_atom_index + off["C3'"]) * is_standard_nucleotide,
            "token_atom_mask": batch["is_atomized"]
            + msk["N"] * is_standard_protein
            + msk["C3'"] * is_standard_nucleotide,
        },
        "b": {
            "index": start_atom_index * batch["is_atomized"]
            + (start_atom_index + off["CA"]) * is_standard_protein
            + (start_atom_index + off["C1'"]) * is_standard_nucleotide,
            "token_atom_mask": batch["is_atomized"]
            + msk["CA"] * is_standard_protein
            + msk["C1'"] * is_standard_nucleotide,
        },
        "c": {
            "index": c_index * batch["is_atomized"]
            + (start_atom_index + off["C"]) * is_standard_protein
            + (start_atom_index + off["C4'"]) * is_standard_nucleotide,
            "token_atom_mask": batch["is_atomized"]
            + msk["C"] * is_standard_protein
            + msk["C4'"] * is_standard_nucleotide,
        },
    }
    for key in frame_atoms:
        idx = frame_atoms[key]["index"].long()
        frame_atoms[key].update(
            {
                "atom_positions": torch.gather(
                    x, dim=-2, index=idx.unsqueeze(-1).expand(*(x.shape[:-2] + (idx.shape[-1], 3)))
                ),
                "asym_id": torch.gather(atom_asym_id.expand(*x.shape[:-2], atom_asym_id.shape[-1]), dim=-1, index=idx),
                "atom_mask": torch.gather(atom_mask.expand(*x.shape[:-2], atom_mask.shape[-1]), dim=-1, index=idx)
                * batch["token_mask"]
                * frame_atoms[key]["token_atom_mask"],
            }
        )
    u = frame_atoms["a"]["atom_positions"] - frame_atoms["b"]["atom_positions"]
    v = frame_atoms["c"]["atom_positions"] - frame_atoms["b"]["atom_positions"]
    uv = torch.einsum("...i,...i->...", u, v)
    u_norm = (eps + torch.sum(u**2, dim=-1)) ** 0.5
    v_norm = (eps + torch.sum(v**2, dim=-1)) ** 0.5
    cos_angle = uv / (u_norm * v_norm)
    cos_angle_min_bound = math.cos((180 - angle_threshold) * math.pi / 180)
    cos_angle_max_bound = math.cos(angle_threshold * math.pi / 180)
    valid_frame_mask_angle = (cos_angle < cos_angle_max_bound) * (cos_angle > cos_angle_min_bound)
    valid_frame_mask_angle = (
        valid_frame_mask_angle * batch["is_atomized"]
        + torch.ones_like(valid_frame_mask_angle) * (1 - batch["is_atomized"])
    ) * batch["token_mask"]
    valid_frame_mask_atom = (
        frame_atoms["a"]["atom_mask"] * frame_atoms["b"]["atom_mask"] * frame_atoms["c"]["atom_mask"]
    )
    valid_frame_mask_asym_id = (frame_atoms["a"]["asym_id"] == frame_atoms["b"]["asym_id"]) * (
        frame_atoms["b"]["asym_id"] == frame_atoms["c"]["asym_id"]
    )
    valid_frame_mask = valid_frame_mask_angle * valid_frame_mask_atom * valid_frame_mask_asym_id
    phi = (frame_atoms["a"]["atom_positions"], frame_atoms["b"]["atom_positions"], frame_atoms["c"]["atom_positions"])
    return phi, valid_frame_mask


@without_tf32
def has_clash_rows(
    asym_id, atom_positions_predicted, atom_mask, is_polymer, threshold=1.1, violation_abs=100, violation_frac=0.5
):
    """Compute `compute_has_clash` with pair counts from `frames.count_pairs_within`."""
    count = C.fn("frames", "count_pairs_within")
    device, dtype = atom_positions_predicted.device, atom_positions_predicted.dtype
    unique_chains = torch.unique(asym_id).tolist()
    num_samples = atom_positions_predicted.size(0)
    polymer_chains = list(filter(lambda aid: ((asym_id != aid) | is_polymer).all(), unique_chains))
    chain_masks = [(asym_id == aid) & atom_mask for aid in polymer_chains]
    has_clash = torch.zeros(num_samples, dtype=dtype, device=device)
    for s in range(num_samples):
        clashing = False
        for i in range(len(chain_masks)):
            ni = chain_masks[i].sum()
            if ni == 0:
                continue
            for j in range(i + 1, len(chain_masks)):
                nj = chain_masks[j].sum()
                if nj == 0:
                    continue
                num_clashes = count(
                    atom_positions_predicted[s, chain_masks[i], :],
                    atom_positions_predicted[s, chain_masks[j], :],
                    threshold,
                )
                if (num_clashes > violation_abs) or ((num_clashes / min(ni, nj)) > violation_frac):
                    has_clash[s] = 1.0
                    clashing = True
                    break
            if clashing:
                break
    return has_clash


class PTMContext(object):
    """Token subset and bin weights for one `compute_ptm` call."""

    def __init__(self, key, mask, w, num, asym, chains=None):
        self.key, self.mask, self.w, self.num, self.asym = key, mask, w, num, asym
        self.chains = chains  # Chain labels `(a,)` or `(a_i, a_j)`, or None for the full complex.


def ptm_contexts(batch_b: dict, cfg_ptm, device, dtype, want_chain_ptm: bool, want_chain_pair: bool):
    """Build the token contexts on which `compute_ptm` is evaluated.

    Returns `(contexts, unique_chains, chain_masks, labels)`.

    The `bin_weight` per context is computed by `compute_ptm`'s own code, restated here.
    """
    from openfold3.core.metrics.confidence import get_bin_centers

    token_mask = batch_b["token_mask"]
    asym_id = batch_b["asym_id"]
    asym_l = asym_id.long()
    w_by_n: Dict[int, torch.Tensor] = {}

    def make(key, n, chains, mask):
        num_tokens_considered = torch.tensor(int(n), dtype=torch.int64, device=device).clamp_min(1).to(dtype)
        n = int(n)
        if n not in w_by_n:
            clipped = torch.maximum(num_tokens_considered, torch.tensor(19.0, device=device, dtype=dtype))
            d0 = 1.24 * (clipped - 15.0).clamp_min(0).pow(1.0 / 3.0) - 1.8
            bin_centers = get_bin_centers(cfg_ptm["bin_min"], cfg_ptm["bin_max"], cfg_ptm["no_bins"], device, dtype)
            w_by_n[n] = 1.0 / (1.0 + (bin_centers / d0) ** 2)
        if mask is not None:
            mask = mask.to(device=device, dtype=torch.bool)
        asym = asym_id if key == "full" else (asym_l if chains is not None and len(chains) == 2 else None)
        return PTMContext(key, mask, w_by_n[n], num_tokens_considered, asym, chains=chains)

    ctxs, unique_chains, labels, _n_by_chain = C.fn("confidence", "ptm_contexts_from_labels")(
        asym_id, token_mask, make, want_chain_ptm=want_chain_ptm, want_chain_pair=want_chain_pair
    )
    chain_masks = [(asym_l == aid) & token_mask.bool() for aid in unique_chains] if want_chain_pair else None
    return ctxs, (unique_chains if want_chain_pair else None), chain_masks, labels


def finish_context(ctx: PTMContext, ptm_ij: torch.Tensor, has_frame: torch.Tensor, interface: bool, eps: float = 1e-8):
    """Reduce one context's pTM matrix to per-sample scores.

    This is the part of `compute_ptm` after `ptm_ij` (`[S, n_D, n_D]`, rows / columns = `mask_i` in
    token order), verbatim.
    """
    has_frame = has_frame[:, ctx.mask.to(has_frame.device)].bool()
    if interface:
        asym_id = ctx.asym.to(ptm_ij.device)[ctx.mask.to(ptm_ij.device)]
        pair_mask = asym_id.unsqueeze(-1) != asym_id.unsqueeze(-2)
        tm_i = (ptm_ij * pair_mask).sum(dim=-1) / pair_mask.sum(dim=-1).clamp_min(eps)
    else:
        tm_i = ptm_ij.sum(dim=-1) / ctx.num
    tm_i = tm_i.masked_fill(~has_frame.to(tm_i.device), 0.0)
    return tm_i.max(dim=-1).values


def finish_context_idx(
    ctx: PTMContext,
    ptm_ij: torch.Tensor,
    has_frame: torch.Tensor,
    interface: bool,
    idx: torch.Tensor,
    asym_full: torch.Tensor,
    eps: float = 1e-8,
):
    """Same as `finish_context`, but select tokens by ascending index instead of a mask.

    Works for contexts that have no mask.
    """
    idx = idx.to(device=ptm_ij.device, dtype=torch.long)
    has_frame = has_frame.to(ptm_ij.device).index_select(1, idx).bool()
    if interface:
        asym_id = asym_full.to(ptm_ij.device).index_select(0, idx)
        pair_mask = asym_id.unsqueeze(-1) != asym_id.unsqueeze(-2)
        tm_i = (ptm_ij * pair_mask).sum(dim=-1) / pair_mask.sum(dim=-1).clamp_min(eps)
    else:
        tm_i = ptm_ij.sum(dim=-1) / ctx.num
    tm_i = tm_i.masked_fill(~has_frame.to(tm_i.device), 0.0)
    return tm_i.max(dim=-1).values


def chain_pair_tables(pair_vals: dict, unique_chains, chain_masks, has_frame, is_ligand, device, dtype):
    """Build the chain-pair ipTM and bespoke ipTM tables.

    This vectorizes the part of `compute_chain_pair_iptm` after the per-pair ipTM values
    (`sample_ranking.py:253-310`).
    """
    num_chains, num_samples = len(unique_chains), int(has_frame.shape[0])
    C, S = num_chains, num_samples
    chain_pair_iptm = torch.zeros((S, C, C), device=device, dtype=dtype)
    if C > 1:
        iu = [(i, j) for i in range(C) for j in range(i + 1, C)]  # Pairs i < j in upstream's loop order.
        ii = torch.tensor([p[0] for p in iu], device=device)
        jj = torch.tensor([p[1] for p in iu], device=device)
        vals = torch.stack([pair_vals[p] for p in iu], dim=-1).to(device=device, dtype=dtype)  # [S, C(C-1)/2]
        chain_pair_iptm[:, ii, jj] = vals
        chain_pair_iptm[:, jj, ii] = vals
    is_ligand = is_ligand.to(device).bool()
    has_frame = has_frame.bool().to(device)  # [S, N]
    # [C, N]
    cm = (
        torch.stack([m.to(device).bool() for m in chain_masks], dim=0)
        if C
        else torch.zeros((0, int(has_frame.shape[-1])), dtype=torch.bool, device=device)
    )
    chain_has_frame = (cm.unsqueeze(0) & has_frame.unsqueeze(1)).any(dim=-1)  # [S, C]
    chain_is_ligand = (cm & is_ligand.unsqueeze(0)).sum(dim=-1) * 2 >= cm.sum(dim=-1)  # [C] bool
    chain_mean_iptm = torch.zeros((S, C), device=device, dtype=dtype)
    if C > 1:  # Per-sample mean ipTM over partner chains, masked by `chain_has_frame`.
        # [C, C-1], ascending j != i
        js = torch.tensor([[j for j in range(C) if j != i] for i in range(C)], device=device)
        iis = torch.arange(C, device=device).unsqueeze(-1).expand(C, C - 1)
        v_ij = chain_pair_iptm[:, iis, js]
        v_ji = chain_pair_iptm[:, js, iis]
        # Interleave the (i, j) and (j, i) entries.
        vals_t = torch.stack((v_ij, v_ji), dim=-1).reshape(S, C, 2 * (C - 1))
        hf = chain_has_frame.to(dtype)
        m_i = hf.unsqueeze(-1).expand(S, C, C - 1)
        m_j = hf[:, js]
        masks_t = torch.stack((m_i, m_j), dim=-1).reshape(S, C, 2 * (C - 1))
        for i in range(C):  # Reduce one chain at a time, as upstream does.
            v_i, k_i = vals_t[:, i].contiguous(), masks_t[:, i].contiguous()
            denom = k_i.sum(dim=-1).clamp(min=1)
            chain_mean_iptm[:, i] = (v_i * k_i).sum(dim=-1) / denom
    mi_i = chain_mean_iptm.unsqueeze(-1).expand(S, C, C)
    mi_j = chain_mean_iptm.unsqueeze(-2).expand(S, C, C)
    lig_i = chain_is_ligand.view(1, C, 1)
    lig_j = chain_is_ligand.view(1, 1, C)
    bespoke_iptm = torch.where(lig_i, mi_i, torch.where(lig_j, mi_j, 0.5 * (mi_i + mi_j)))
    if C:
        eye = torch.eye(C, dtype=torch.bool, device=device).unsqueeze(0)
        bespoke_iptm = bespoke_iptm.masked_fill(eye, 0.0)
    cp_host, bs_host = chain_pair_iptm.detach().to("cpu"), bespoke_iptm.detach().to("cpu")
    cp_map, bs_map = {}, {}
    for i in range(C):
        for j in range(i + 1, C):
            key = f"({unique_chains[i]},{unique_chains[j]})"
            cp_map[key], bs_map[key] = cp_host[:, i, j], bs_host[:, i, j]
    return cp_map, bs_map


def rows_to_rank0_host(rows_loc: torch.Tensor, lay):
    """Gather [S, n_loc, N] rows to [S, N, N] on rank 0's host, [S, 0, 0] elsewhere."""
    S = int(rows_loc.shape[0])
    full = C.fn("dist", "gather_rows_to_rank0_host")(rows_loc.permute(1, 2, 0).contiguous(), lay)
    # Keep [S, N, N] contiguous to match upstream's memory layout.
    return rows_loc.new_zeros((S, 0, 0), device="cpu") if full is None else full.permute(2, 0, 1).contiguous()


def confidence_scores_rows(ah, batch, zc, zt2, plddt_logits, atom_positions_predicted, lay, config, contact_loc=None):
    """Run the `_compute_confidence_scores` -> `get_confidence_scores` call chain on row shards.

    Rank 0 returns real scores, with `pae` and `pde` on the CPU. Other ranks return placeholders.
    """
    from openfold3.core.metrics.confidence import probs_to_expected_error
    from openfold3.core.utils.atomize_utils import broadcast_token_feat_to_atoms
    from openfold3.core.utils.tensor_utils import dict_multimap, tensor_tree_map

    HD, CF = C.seam("heads"), C.seam("confidence")
    comm = C.comm()
    if int(atom_positions_predicted.shape[0]) != 1:
        raise ConfidenceRefused(
            f"confidence scores on row shards require batch size 1, got {int(atom_positions_predicted.shape[0])}"
        )
    S, N = int(atom_positions_predicted.shape[1]), lay.N
    num_atoms = int(atom_positions_predicted.shape[-2])
    mem = config.settings.memory.eval
    if S > 1 and mem.get("per_sample_atom_cutoff", None) is not None and num_atoms > mem.per_sample_atom_cutoff:
        raise ConfidenceRefused(
            "per-sample confidence (more than 1 sample and more atoms than "
            "settings.memory.eval.per_sample_atom_cutoff) is not supported in the tp configuration. Set "
            "per_sample_atom_cutoff: null, as in the yaml used by `pred --mode big --n_gpu P`."
        )
    cconf = config.confidence
    device, dtype = zc.device, zc.dtype

    def slice_batch(t, i):
        return t[i] if isinstance(t, torch.Tensor) and t.ndim >= 1 else t

    batch_b = tensor_tree_map(lambda x: slice_batch(x, 0).squeeze(0), batch, strict_type=False)
    atom_array = batch_b.get("atom_array") if batch_b.get("atom_array") is not None else batch.get("atom_array")
    batch_b["atom_array"] = atom_array[0] if atom_array is not None else None
    x_b = atom_positions_predicted[0]  # [S, N_atom, 3]
    scores = {"plddt": probs_to_expected_error(torch.softmax(plddt_logits[0], dim=-1), **cconf.plddt) * 100.0}
    pae_enabled = bool(config.architecture.heads.pae.enabled)
    rows, rows_src = HD.conf_rows(N, 64, None, S)
    comm.log(
        f"[confidence] N={N} S={S} rows/rank={lay.R} conf_rows={rows} ({rows_src}) pae={'on' if pae_enabled else 'off'}"
    ) if comm.verbose else None

    dist_cfg = cconf.distogram
    ends = torch.linspace(dist_cfg["bin_min"], dist_cfg["bin_max"], dist_cfg["no_bins"] + 1, device=device)[1:]
    bins_8A = ends <= 8.0
    if contact_loc is None:
        if zt2 is None:
            raise ConfidenceRefused("no trunk rows and no precomputed contact rows for the distogram head")
        contact_loc = distogram_contact_rows(ah, zt2, lay, bins_8A, rows=rows)

    pde_loc = torch.empty(S, lay.R, N, device=device, dtype=dtype)
    for i0, i1, logits in HD.sym_logit_rows(lambda z: ah.pde.linear(ah.pde.layer_norm(z)), zc, lay, rows=rows, bins=64):
        pde_loc[:, i0:i1] = probs_to_expected_error(torch.softmax(logits, dim=-1), **cconf.pde)
        del logits

    if pae_enabled:
        _, has_frame = token_frame_atoms_rows(batch_b, x_b, batch_b["atom_mask"])
        has_frame = has_frame.bool()
        ctxs, unique_chains, chain_masks, ctx_labels = ptm_contexts(
            batch_b,
            cconf.ptm,
            device,
            dtype,
            want_chain_ptm=bool(cconf.sample_ranking.chain_ptm.enabled),
            want_chain_pair=bool(cconf.sample_ranking.chain_pair_iptm.enabled),
        )
        red = C.fn("confidence", "context_reducer_for_layout")(ctxs, lay, form="block", labels=ctx_labels)
        asym_long = batch_b["asym_id"].long()
        pae_loc = torch.empty(S, lay.R, N, device=device, dtype=dtype)
        for i0, i1, logits in HD.logit_rows(lambda z: ah.pae.linear(ah.pae.layer_norm(z)), zc, lay, rows=rows, bins=64):
            probs = torch.softmax(logits, dim=-1)
            del logits
            pae_loc[:, i0:i1] = probs_to_expected_error(probs, **cconf.pae)
            red.consume(i0, i1, probs)
            del probs

    pde_full = rows_to_rank0_host(pde_loc, lay)
    del pde_loc
    contact_full = rows_to_rank0_host(contact_loc, lay)
    del contact_loc
    rank0 = comm.rank == 0
    if rank0:
        scores["pde"] = pde_full
        scores["gpde"] = (
            torch.sum(contact_full * pde_full, dim=[-2, -1]) / (torch.sum(contact_full, dim=[-2, -1]) + 1e-8)
        ).to(device)
        if dist_cfg.get("return_contact_probs", False):
            scores["contact_probs"] = contact_full
    del contact_full
    if pae_enabled:
        pae_full = rows_to_rank0_host(pae_loc, lay)
        del pae_loc
        pair_vals = {}
        results = {}

        def finish(k, ctx, T):  # Run compute_ptm's close (its final reduction) for context `k` on rank 0.
            idx = red.index(k, T.device)
            if ctx.key == "full":
                results["iptm"] = finish_context_idx(ctx, T, has_frame, True, idx, asym_long)
                results["ptm"] = finish_context_idx(ctx, T, has_frame, False, idx, asym_long)
            elif ctx.key[0] == "chain":
                results.setdefault("chain_ptm", {})[ctx.key[1]] = (
                    finish_context_idx(ctx, T, has_frame, False, idx, asym_long).detach().clone()
                )
            else:
                pair_vals[(ctx.key[1], ctx.key[2])] = finish_context_idx(ctx, T, has_frame, True, idx, asym_long)
            return None

        red.finalize(finish=finish)  # Collective, so every rank must call it.
        if rank0:
            scores["pae"] = pae_full
            frc = cconf.sample_ranking.full_complex
            iptm, ptm = results["iptm"], results["ptm"]
            token_mask, asym_id, num_atoms_per_token = (
                batch_b["token_mask"],
                batch_b["asym_id"],
                batch_b["num_atoms_per_token"],
            )
            atom_mask = batch_b["atom_mask"].bool()
            is_polymer = batch_b["is_protein"] | batch_b["is_rna"] | batch_b["is_dna"]
            is_polymer_atomized = broadcast_token_feat_to_atoms(token_mask, num_atoms_per_token, is_polymer).bool()
            asym_id_atomized = broadcast_token_feat_to_atoms(token_mask, num_atoms_per_token, asym_id)
            has_clash = has_clash_rows(
                asym_id=asym_id_atomized,
                atom_positions_predicted=x_b,
                atom_mask=atom_mask,
                is_polymer=is_polymer_atomized,
            )
            if torch.any(batch_b["is_protein"].bool()) and batch_b.get("atom_array", None) is not None:
                from openfold3.core.metrics.sample_ranking import compute_disorder

                disorder = compute_disorder(
                    batch=batch_b,
                    outputs={"atom_positions_predicted": x_b},
                    disorder_threshold=frc.get("disorder_threshold", 0.581),
                )
            else:
                if torch.any(batch_b["is_protein"].bool()):
                    comm.log("[confidence] disorder=skipped:no_atom_array (ranking score without the disorder term)")
                disorder = torch.zeros(x_b.shape[:-2], device=x_b.device, dtype=x_b.dtype)
            scores["iptm"], scores["ptm"] = iptm.detach().clone(), ptm.detach().clone()
            scores["disorder"], scores["has_clash"] = disorder, has_clash
            scores["sample_ranking_score"] = (
                (
                    frc.get("iptm_weight", 0.8) * iptm
                    + frc.get("ptm_weight", 0.2) * ptm
                    + frc.get("disorder_weight", 0.5) * disorder
                    - frc.get("has_clash_weight", 100.0) * has_clash
                )
                .detach()
                .clone()
            )
            if cconf.sample_ranking.chain_pair_iptm.enabled:
                scores["chain_pair_iptm"], scores["bespoke_iptm"] = chain_pair_tables(
                    pair_vals, unique_chains, chain_masks, has_frame, batch_b["is_ligand"].bool(), device, dtype
                )
            if cconf.sample_ranking.chain_ptm.enabled:
                scores["chain_ptm"] = results.get("chain_ptm", {})
    if not rank0:
        z0 = torch.zeros(S, device=device, dtype=dtype)
        scores.update(
            {
                "pde": pde_full,
                "gpde": z0.clone(),
                "iptm": z0.clone(),
                "ptm": z0.clone(),
                "disorder": z0.clone(),
                "has_clash": z0.clone(),
                "sample_ranking_score": z0.clone(),
                "chain_pair_iptm": {},
                "bespoke_iptm": {},
                "chain_ptm": {},
            }
        )
        if pae_enabled:
            scores["pae"] = pae_full
    return dict_multimap(torch.stack, [scores])


def distogram_contact_rows(ah, zt2, lay, bins_8A, rows=None):
    """Return this rank's [1, n_loc, N] distogram contact probabilities (8 angstrom cutoff)."""
    out = torch.empty(int(zt2.shape[0]), lay.R, lay.N, device=zt2.device, dtype=zt2.dtype)
    for i0, i1, logits in C.seam("heads").sym_logit_rows(
        lambda z: ah.distogram.linear(z), zt2, lay, rows=rows, bins=64
    ):
        out[:, i0:i1] = torch.sum(torch.softmax(logits, dim=-1)[..., bins_8A], dim=-1)
        del logits
    return out


def aux_heads_rows(
    ah,
    batch,
    si_input,
    output,
    lay,
    config,
    use_zij_trunk_embedding=True,
    chunk_size=None,
    inplace_safe=False,
    offload_inference=False,
    _mask_trans=True,
    reuse_ztrunk=None,
    ztrunk=None,
    contact_loc=None,
    on_pair=None,
    **flags,
):
    """Run `AuxiliaryHeadsAllAtom.forward` on this rank's trunk pair rows [1, n_loc, N, C].

    Returns the pLDDT and experimentally resolved logits, plus `_tp_confidence` with real scores on
    rank 0 and placeholders elsewhere.
    """
    from openfold3.core.model.heads import head_modules as _hm

    PS.refuse_kernel_flags("AuxiliaryHeads", **flags)
    if offload_inference:
        raise ConfidenceRefused(
            "offload_inference.confidence_heads=true is not supported in the tp configuration. Set it to false, as "
            "the launcher's yaml does."
        )
    comm = C.comm()
    aux_out = {}
    out_dtype = output["atom_positions_predicted"].dtype
    si = output["si_trunk"]
    z_loc = output["zij_trunk"]
    N = lay.N
    check_trunk_shard(z_loc, lay)
    if si_input.numel() != N * int(si_input.shape[-1]) or si.numel() != N * int(si.shape[-1]):
        raise ConfidenceRefused(
            f"si_input {tuple(si_input.shape)} / si_trunk {tuple(si.shape)} have a batch size larger than 1"
        )
    atom_positions_predicted = output["atom_positions_predicted"].to(dtype=si.dtype)
    si_input = si_input.detach().reshape(N, -1).clone()
    si = si.detach().reshape(N, -1).clone()
    S = int(atom_positions_predicted.shape[1])
    if ztrunk is None:  # `reuse_ztrunk=False` means the caller still needs the trunk shard.
        last_use = reuse_ztrunk is None or bool(reuse_ztrunk)
        zplan, zi, device_needed_after = (
            ztrunk_plan(z_loc, lay, passes=1, log=comm.log if comm.verbose else None),
            0,
            not last_use,
        )
    else:
        zplan, zi, last_use, device_needed_after = ztrunk
    if contact_loc is None:  # Compute distogram contacts from the trunk shard before `zplan` frees or overwrites it.
        contact_loc = trunk_contact_rows(ah, zplan.source(), lay, config, S)
    if not use_zij_trunk_embedding:
        raise ConfidenceRefused(
            "use_zij_trunk_embedding=False is not supported in the tp configuration. Inference embeds the "
            "trunk pair representation."
        )
    ztrunk_after = z_loc[..., :0, :, :]  # Zero-row view, valid even after the shard's storage is released.
    z2, embed_inplace = zplan.begin(zi, lead_out=(S,), last_use=last_use, out_dtype=z_loc.dtype)
    C.fn("evidence", "record_schedule")(conf_samples=S)
    atom_positions_predicted = atom_positions_predicted.detach().clone()
    token_mask = batch["token_mask"]
    tm = token_mask.reshape(N).to(dtype=z2.dtype)
    pair_mask_loc = tm[lay.r0 : lay.r1, None] * tm[None, :]  # [n_loc, N]
    repr_x_pred, repr_x_mask = _hm.get_token_representative_atoms(
        batch=batch, x=atom_positions_predicted, atom_mask=batch["atom_mask"]
    )
    num_samples = int(repr_x_pred.shape[-3])
    if (
        not torch.is_grad_enabled()
        and num_samples > 1
        and ah.per_sample_token_cutoff is not None
        and int(repr_x_pred.shape[-2]) > ah.per_sample_token_cutoff
    ):
        raise ConfidenceRefused(
            "apply_per_sample (more than 1 sample and more tokens than per_sample_token_cutoff) is not supported in "
            "the tp configuration. Set per_sample_token_cutoff: null, as the launcher's yaml does."
        )
    S = num_samples
    # Expand and flatten to [S, N], as in upstream's `reshape_inputs`.
    single_mask = repr_x_mask.expand(*repr_x_pred.shape[:-1]).reshape(S, N).to(dtype=z2.dtype)
    si, zc = pairformer_embedding_rows(
        ah.pairformer_embedding, si_input, si, z2, repr_x_pred.reshape(S, N, 3), single_mask, pair_mask_loc, lay,
        chunk_size=chunk_size,
        inplace_safe=inplace_safe,
        _mask_trans=_mask_trans,
        inplace=embed_inplace,
        after_embed=lambda: zplan.retire(zi),
        **flags,
    )
    si = si.reshape(*atom_positions_predicted.shape[:-2], N, si.shape[-1])
    # Free idle pinned host memory before allocating the PDE and PAE buffers.
    C.fn("heads", "pinned_shrink")(comm.log, plan=zplan)
    C.mark("confidence")
    max_atom_per_token_mask = _hm.broadcast_token_feat_to_atoms(
        token_mask=token_mask,
        num_atoms_per_token=batch["num_atoms_per_token"],
        token_feat=token_mask,
        max_num_atoms_per_token=ah.max_atoms_per_token,
    )
    max_atom_per_token_mask = max_atom_per_token_mask.expand((*atom_positions_predicted.shape[:-2], -1))
    aux_out["plddt_logits"] = ah.plddt(s=si, max_atom_per_token_mask=max_atom_per_token_mask)
    aux_out["experimentally_resolved_logits"] = ah.experimentally_resolved(si, max_atom_per_token_mask)
    if on_pair is not None:  # Hook for the caller to read the pair representation before scoring.
        on_pair(zc)
    conf = confidence_scores_rows(
        ah, batch, zc, None, aux_out["plddt_logits"].to(dtype=out_dtype),
        output["atom_positions_predicted"], lay, config,
        contact_loc=contact_loc,
    )
    del zc, z2
    zplan.end(zi, device_needed_next=bool(device_needed_after))
    if zplan.consumed:  # The plan consumed the shard, so `zij_trunk` no longer holds trunk rows.
        output["zij_trunk"] = ztrunk_after
    aux_out = {k: v.to(dtype=out_dtype) for k, v in aux_out.items()}
    aux_out["_tp_confidence"] = conf
    comm.log(
        f"[confidence] done: ptm={float(conf['ptm'].flatten()[0]) if comm.rank == 0 and 'ptm' in conf else 'n/a'}"
    ) if comm.verbose else None
    return aux_out

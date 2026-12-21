"""Row-sharded RF3 confidence head for multi-GPU `big` mode.

Restates `rf3.model.layers.af3_auxiliary_heads.ConfidenceHead.forward` on this rank's rows of the
trunk pair shard, with RF3's pLDDT and experimentally-resolved code unchanged. The TM scores of
`rf3.metrics.predicted_error.compute_ptm` / `ComputeIPTM` are maxima of per-row masked means, so
ranks compute row means and rank 0 takes the max. `tm_bin_weight`, `tm_row_means` and `tm_max`
repeat lines of `compute_ptm`, and `tm_mask_rows` builds rows of RF3's five masks. Expected PAE and
PDE are gathered to host memory on rank 0.
"""

from __future__ import annotations

from collections import namedtuple
from typing import Callable, Optional, Sequence, Tuple

from . import _core

__all__ = [
    "RF3Fns", "TM_KEYS", "run_confidence_sharded", "tm_bin_weight", "tm_mask_rows", "tm_row_means", "tm_max",
    "compile_on_expected", "metrics_from_tm", "DIST_BINS", "CENSUS",
]

RF3Fns = namedtuple("RF3Fns", ["find_bin_midpoints", "unbin_logits", "discretize_distance_matrix"])
TM_KEYS = ("ptm", "iptm", "iptm_protein_protein", "iptm_protein_ligand", "iptm_ligand_ligand")
# Distance bins of the AF3-style branch (af3_auxiliary_heads.py:145-150).
DIST_BINS = dict(min_distance=3.25, max_distance=50.75, num_bins=39, num_classes=40)
CENSUS = {
    "conf": "rows",
    "conf_finish": "rowstats",
    "conf_ln": "global",
    "conf_collect": "host",
    "conf_gathers": 0,
    "conf_row_gathers": 1,
    "conf_host_matrices": 2,
}


def _rp(name: str = ""):
    return _core.load("mem.rowpair" + ("." + name if name else ""))


def _torch():
    import torch

    return torch


def _refused(msg: str):
    return _rp().RowpairRefused("tp_conf: " + msg)


def tm_bin_weight(find_bin_midpoints: Callable, I: int, device, max_distance: float = 32.0, bin_count: int = 64):
    """Return compute_ptm's TM-score weight per PAE bin for I tokens."""
    bin_centers = find_bin_midpoints(max_distance, bin_count, device=device)
    normalization_factor = 1.24 * (max(int(I), 19) - 15.0) ** (1 / 3) - 1.8
    denominator = 1 / (1 + (bin_centers / (normalization_factor)) ** 2)
    return denominator


def tm_mask_rows(asym_id, is_ligand, g0: int, g1: int) -> list:
    """Return rows [g0, g1) of RF3's five TM masks, in `TM_KEYS` order.

    Operator precedence is as written in RF3.
    """
    torch = _torch()
    I = int(asym_id.shape[0])
    dev = asym_id.device
    ones = torch.ones((int(g1) - int(g0), I), dtype=torch.bool, device=dev)
    to_calculate = asym_id[None, :] != asym_id[g0:g1, None]
    protein_mask = is_ligand == 0
    ligand_mask = is_ligand == 1
    protein_protein_mask = protein_mask[None, :] & protein_mask[g0:g1, None] * to_calculate
    protein_ligand_mask = (
        (protein_mask[None, :] & ligand_mask[g0:g1, None]) | (ligand_mask[None, :] & protein_mask[g0:g1, None])
    ) * to_calculate
    ligand_ligand_mask = ligand_mask[None, :] & ligand_mask[g0:g1, None] * to_calculate
    return [ones, to_calculate, protein_protein_mask, protein_ligand_mask, ligand_ligand_mask]


def tm_row_means(T_rows, mask_rows: Sequence) -> object:
    """Return compute_ptm's masked row means, with shape [samples, rows, masks]."""
    torch = _torch()
    cols = []
    for to_calculate in mask_rows:
        pae = (T_rows * to_calculate[None]).sum(dim=-1) / (to_calculate.sum(dim=-1) + 1e-6)
        cols.append(pae)
    return torch.stack(cols, dim=-1)


def tm_max(V) -> dict:
    out = {}
    for k, key in enumerate(TM_KEYS):
        ptm = V[..., k].max(dim=-1).values
        assert ptm.shape == (int(V.shape[0]),)
        out[key] = ptm
    return out


RETIRE_KEPT_PROBE = "kept:probe"


def retire_after_embed(plan, pass_index: int, last_use: Optional[bool]) -> Optional[str]:
    """Ask the plan to free the trunk shard's host copy.

    Pass `last_use=False` to keep it when later recycles still need the shard.
    """
    if not hasattr(plan, "retire"):
        return None
    if last_use is False:
        return RETIRE_KEPT_PROBE
    return plan.retire(int(pass_index))


def run_confidence_sharded(
    head,
    *,
    z_trunk_shard,
    layout,
    S_inputs_I,
    S_trunk_I,
    X_pred_L,
    rep_atoms,
    pair_stack_fn: Callable,
    asym_id,
    is_ligand,
    rf3: RF3Fns,
    pae: Tuple[float, int] = (32.0, 64),
    pde: Tuple[float, int] = (32.0, 64),
    tm: Tuple[float, int] = (32.0, 64),
    rows: Optional[int] = None,
    form: str = "block",
    plan,
    pass_index: int = 0,
    last_use: Optional[bool] = None,
    moments=None,
) -> dict:
    """Run ConfidenceHead.forward for one sample on this rank's rows.

    All ranks must call this for each sample in the same order, with identical replicated inputs.
    Callers must end the pass with `plan.end`.
    """
    torch = _torch()
    F = torch.nn.functional
    RP = _rp()
    D = _rp("dist")
    heads = _rp("heads")
    conf = _rp("confidence")
    trunk = _rp("trunk")
    evidence = _rp("evidence")
    lay = D.require_sharded(layout, "tp_conf.run_confidence_sharded")
    gather_host = getattr(D, "gather_rows_to_rank0_host", None)
    if gather_host is None:
        raise _refused("opt_core.mem.rowpair.dist.gather_rows_to_rank0_host not found (requires a newer opt_core)")
    if not getattr(head, "use_af3_style_binning_and_final_layer_norms", False):
        raise _refused(
            "ConfidenceHead.use_af3_style_binning_and_final_layer_norms=False is not supported with n_gpu > 1 (the "
            "default config sets it to True)"
        )
    if getattr(head, "use_Cb_distances", False):
        raise _refused(
            "ConfidenceHead.use_Cb_distances=True is not supported with n_gpu > 1 (the default config sets it to False)"
        )
    if getattr(head, "training", False):
        raise _refused("ConfidenceHead in training mode is not supported with n_gpu > 1 (inference only)")
    probe = X_pred_L is None
    if form not in ("block", "sub"):
        raise _refused(f"form={form!r} not in ('block', 'sub')")
    zs = tuple(int(x) for x in z_trunk_shard.shape)  # Shape only: the shard's storage may already be released.
    if len(zs) not in (3, 4) or (len(zs) == 4 and zs[0] != 1) or zs[-3] != lay.R or zs[-2] != lay.N:
        raise _refused(
            f"z_trunk_shard {zs} is not this rank's rows [R={lay.R}, I={lay.N}, c_z] (or [1, R, "
            f"I, c_z]) of layout {lay!r}"
        )
    P, rank = D.world()
    I, R, C = lay.N, lay.R, zs[-1]
    dev = z_trunk_shard.device
    if getattr(head, "layer_norm_along_feature_dimension", False):
        raise _refused(
            "ConfidenceHead.layer_norm_along_feature_dimension=True is not supported with n_gpu > 1 (the original "
            "code also raises an exception for it)"
        )

    with torch.no_grad():
        # Follows af3_auxiliary_heads.py:97-118 (stop gradients and cast to fp32). The single-track
        # global LayerNorms are copied verbatim, and run on every rank.
        S_trunk_I = S_trunk_I.detach().float()
        X_pred_L = X_pred_L.detach().float() if not probe else None
        S_inputs_I = S_inputs_I.detach().float()
        S_trunk_I = F.layer_norm(S_trunk_I, normalized_shape=tuple(S_trunk_I.shape))
        S_inputs_I = F.layer_norm(S_inputs_I, normalized_shape=tuple(S_inputs_I.shape))
        if moments is None:  # Compute the global LayerNorm moments first, since `plan.begin` may release the shard.
            mean, rstd = _global_ln_moments(plan.source(), lay, eps=1e-5)
        else:
            mean, rstd = moments

        def ln_rows(x):
            return (x - mean) * rstd

        right = head.process_s_inputs_right(S_inputs_I)
        left = head.process_s_inputs_left(S_inputs_I)
        # `cmode` matches what torch.cdist would pick for the full [I, I] matrix.
        X_rep = X_pred_L.index_select(1, rep_atoms) if not probe else None
        cmode = "use_mm_for_euclid_dist" if I > 25 else "donot_use_mm_for_euclid_dist"
        ppd = head.process_pred_distances
        discretize = rf3.discretize_distance_matrix

        def embed_fn(blk, g0, g1):
            if blk.dim() == 3:
                blk = blk.unsqueeze(0)
            z = ln_rows(blk.float())
            z = z + trunk.outer_sum_rows(right, left, g0, g1)
            if probe:
                return z
            dist = torch.cdist(X_rep[:, g0:g1], X_rep, compute_mode=cmode)
            dist_one_hot = F.one_hot(
                discretize(
                    dist,
                    min_distance=DIST_BINS["min_distance"],
                    max_distance=DIST_BINS["max_distance"],
                    num_bins=DIST_BINS["num_bins"],
                ),
                num_classes=DIST_BINS["num_classes"],
            )
            return z + ppd(dist_one_hot.float())

        src, inplace = plan.begin(int(pass_index), lead_out=(1,), last_use=last_use, out_dtype=torch.float32)
        ztrunk_word = plan.words[int(pass_index)]
        if inplace:
            z_conf = heads.embed_rows(
                embed_fn,
                src,
                lay,
                rows=rows,
                lead_out=(1,),
                inplace=True,
                bins=DIST_BINS["num_classes"],
                out_dtype=torch.float32,
            )
        else:
            z_conf = torch.empty((1, R, I, C), dtype=torch.float32, device=dev)
            heads.embed_rows(
                embed_fn,
                src,
                lay,
                rows=rows,
                lead_out=(1,),
                out=z_conf,
                bins=DIST_BINS["num_classes"],
                out_dtype=torch.float32,
            )
        del src
        word = retire_after_embed(plan, int(pass_index), last_use)
        if word is not None:
            evidence.record_schedule(conf_ztrunk_retire=f"{int(pass_index)}:{word}")
        # Run the head's pairformer blocks in place.
        zc0 = z_conf[0]
        z_rows, S_trunk_I = pair_stack_fn(zc0, S_trunk_I)
        if z_rows is not zc0:  # A new tensor would need a second shard-sized buffer.
            raise _refused(
                "conf_pairstack=copy: the confidence pair stack returned a new tensor instead of "
                "updating the pair input in place"
            )
        evidence.record_schedule(conf_pairstack="inplace", conf_ztrunk_pass=f"{int(pass_index)}:{ztrunk_word}")
        del z_conf, zc0
        z4 = z_rows.unsqueeze(0) if z_rows.dim() == 3 else z_rows  # [1, R, I, c_z]
        # Follows af3_auxiliary_heads.py lines 208-211 — pLDDT / experimentally-resolved on the
        # replicated single representation, verbatim.
        plddt_logits = head.predict_plddt(head.layernorm_plddt(S_trunk_I))
        exp_resolved_logits = head.predict_exp_resolved(head.layernorm_exp_resolved(S_trunk_I))
        out = {
            "plddt_logits": plddt_logits,
            "exp_resolved_logits": exp_resolved_logits,
            "pae": None,
            "pde": None,
            "tm": None,
            "moments": (mean, rstd),
        }
        if probe:
            del z4, z_rows
            evidence.record_schedule(conf_form=form, conf_probe="plddt_only", **CENSUS)
            return out
        w = tm_bin_weight(rf3.find_bin_midpoints, I, dev, float(tm[0]), int(tm[1]))
        ctx = conf.Context("rf3_tm", N_d=I, w=w)
        red = conf.ContextReducer.for_layout([ctx], lay, form=form)
        asym_d, lig_d = asym_id.to(dev), is_ligand.to(dev)
        pae_fn = lambda zr: head.predict_pae(head.layernorm_pae(zr))  # noqa: E731
        pde_fn = lambda zr: head.predict_pde(head.layernorm_pde(zr))  # noqa: E731
        E_pae_loc = torch.empty((R, I), dtype=torch.float32, device=dev)
        E_pde_loc = torch.empty((R, I), dtype=torch.float32, device=dev)
        V_loc = torch.empty((R, len(TM_KEYS)), dtype=torch.float32, device=dev)
        r0 = lay.r0
        for i0, i1, lg in heads.logit_rows(pae_fn, z4, lay, rows=rows, bins=int(pae[1])):
            probs = torch.nn.Softmax(dim=-1)(lg).detach().float()
            for _k, _rows, T_rows in red.pieces(i0, i1, probs):
                V_loc[i0:i1] = tm_row_means(T_rows, tm_mask_rows(asym_d, lig_d, r0 + i0, r0 + i1))[0]
                del T_rows
            del probs
            # Compute expected PAE as in compile_af3_style_confidence_outputs (compile:272-276).
            E_pae_loc[i0:i1] = rf3.unbin_logits(lg.permute(0, 3, 1, 2).float(), float(pae[0]), int(pae[1]))[0]
            del lg
        for i0, i1, lg in heads.sym_logit_rows(pde_fn, z4, lay, rows=rows, bins=int(pde[1])):
            # Compute expected PDE as in compile_af3_style_confidence_outputs (compile:277-281).
            E_pde_loc[i0:i1] = rf3.unbin_logits(lg.permute(0, 3, 1, 2).float(), float(pde[0]), int(pde[1]))[0]
            del lg
        del z4, z_rows
        V = conf.per_row_outputs_to_rank0(V_loc, lay)
        del V_loc
        pae_host = gather_host(E_pae_loc, lay)
        del E_pae_loc
        pde_host = gather_host(E_pde_loc, lay)
        del E_pde_loc
    evidence.record_schedule(conf_form=form, conf_probe="none", **CENSUS)
    if rank == 0:
        out.update(pae=pae_host.unsqueeze(0), pde=pde_host.unsqueeze(0), tm=tm_max(V.unsqueeze(0)))
    return out


def _global_ln_moments(z_src, lay, eps: float = 1e-5):
    """Return the pair tensor's global mean and rstd, all-reduced over ranks."""
    torch = _torch()
    D = _rp("dist")
    shard = _rp("shard")
    heads = _rp("heads")
    n = 1
    for s in tuple(z_src.shape[:-3]) + (lay.N, lay.N, int(z_src.shape[-1])):
        n *= int(s)
    rb, _ = heads.conf_rows(lay.N, int(z_src.shape[-1]), None, 1, record=False)
    rows_of = (
        (lambda i0, i1: z_src.zrows(i0, i1)) if hasattr(z_src, "zrows") else (lambda i0, i1: z_src[..., i0:i1, :, :])
    )
    acc = torch.zeros((1,), dtype=torch.float64, device=z_src.device)
    for i0, i1, _g0, _g1 in shard.iter_row_blocks(lay, rb, unit=1):
        acc += rows_of(i0, i1).float().sum(dtype=torch.float64)
    D.allreduce_(acc, "sum")
    mean64 = acc[0] / n
    mean = mean64.to(torch.float32)
    acc2 = torch.zeros((1,), dtype=torch.float64, device=z_src.device)
    for i0, i1, _g0, _g1 in shard.iter_row_blocks(lay, rb, unit=1):
        d = rows_of(i0, i1).to(torch.float32, copy=True).sub_(mean)  # Copy so that an fp32 shard is never modified.
        acc2 += (d * d).sum(dtype=torch.float64)
        del d
    D.allreduce_(acc2, "sum")
    var64 = acc2[0] / n
    rstd = (1.0 / torch.sqrt(var64 + eps)).to(torch.float32)
    return mean, rstd


class _Expected(object):
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def permute(self, *dims):
        return self

    def float(self):
        return self

    @property
    def device(self):
        return self.value.device

    @property
    def shape(self):
        return self.value.shape


def compile_on_expected(PE, plddt_logits, pae, pde, *args, compile_fn: Optional[Callable] = None, **kwargs):
    """Run RF3's compile_af3_style_confidence_outputs on expected PAE / PDE matrices.

    `PE.unbin_logits` is patched during the call to pass these matrices through. If PE's compile
    function has been replaced, pass the original as `compile_fn`.
    """
    stock_unbin = PE.unbin_logits
    fn = compile_fn if compile_fn is not None else PE.compile_af3_style_confidence_outputs

    def unbin_logits(logits, max_distance, num_bins):
        if isinstance(logits, _Expected):
            return logits.value
        return stock_unbin(logits, max_distance, num_bins)

    PE.unbin_logits = unbin_logits
    try:
        return fn(plddt_logits, _Expected(pae), _Expected(pde), *args, **kwargs)
    finally:
        PE.unbin_logits = stock_unbin


def metrics_from_tm(tms: Sequence[dict]) -> dict:
    """Return `ComputePTM.compute` / `ComputeIPTM.compute` dicts from per-sample `tm` results."""
    out = {"ptm": {}, "iptm": {}}
    for d, tm in enumerate(tms):
        for key in TM_KEYS:
            v = tm[key]
            out["ptm" if key == "ptm" else "iptm"][f"{key}_{d}"] = (
                float(v.reshape(-1)[0]) if hasattr(v, "reshape") else float(v)
            )
    return out

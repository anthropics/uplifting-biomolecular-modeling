"""Row-sharded OpenFold3 trunk for inference.

Runs OpenFold3.run_trunk (`openfold3/projects/of3_all_atom/model.py:172-316`) on row shards. The
recycling loop is in opt_core, and this module supplies OpenFold3's statements as its callables. The
pair representation is built only as row slabs, following input_embedders.py:151-166. This module
also computes the replicated single representation from InputEmbedderAllAtom.forward, and composes
relpos_complex as in core/utils/relpos.py.
"""

from __future__ import annotations

import time

import torch

from . import core as C


class TrunkRefused(RuntimeError):
    pass


KERNEL_FLAGS = ("use_deepspeed_evo_attention", "use_cueq_triangle_kernels", "use_triton_triangle_kernels", "use_lma")


def input_embedder_single(emb, batch: dict, use_high_precision_attention: bool = True):
    """Compute the input embedder's single representations on every rank.

    Follows `InputEmbedderAllAtom.forward` (`input_embedders.py:105-150`), repeating OpenFold3's
    code with unchanged shapes.

    Returns (s_input, s, s_input_emb_i, s_input_emb_j).
    """
    with torch.amp.autocast(device_type="cuda", dtype=torch.float32):
        a, _, _, _ = emb.atom_attn_enc(batch=batch, use_high_precision_attention=use_high_precision_attention)
    a = a.to(dtype=emb.linear_s.weight.dtype)
    s_input = torch.cat([a, batch["restype"], batch["profile"], batch["deletion_mean"].unsqueeze(-1)], dim=-1)
    s = emb.linear_s(s_input)
    return s_input, s, emb.linear_z_i(s_input), emb.linear_z_j(s_input)


def _binned_one_hot(d, n):
    """One-hot encode int64 relative-position bins.

    Uses OpenFold3's `binned_one_hot(offset, arange(n))` (`core/utils/tensor_utils.py`).
    """
    from openfold3.core.utils.tensor_utils import binned_one_hot

    return binned_one_hot(d, torch.arange(start=0, end=n, device=d.device))


def relpos_rows(batch: dict, g0: int, g1: int, max_relative_idx: int, max_relative_chain: int, dtype=torch.float32):
    """Compute rows [g0, g1) of the relative-position features.

    Equals `relpos_complex(batch, max_relative_idx, max_relative_chain)[..., g0:g1, :, :]`
    (`core/utils/relpos.py`).
    """
    T = C.seam("trunk")
    same_chain = T.same_rows(batch["asym_id"], g0, g1)
    same_res = T.same_rows(batch["residue_index"], g0, g1)
    same_entity = T.same_rows(batch["entity_id"], g0, g1)
    rel_pos = T.relpos_onehot_rows(
        batch["residue_index"], g0, g1, max_relative_idx, condition=same_chain, dtype=dtype, one_hot=_binned_one_hot
    )
    rel_token = T.relpos_onehot_rows(
        batch["token_index"],
        g0,
        g1,
        max_relative_idx,
        condition=same_chain & same_res,
        dtype=dtype,
        one_hot=_binned_one_hot,
    )
    rel_chain = T.relpos_onehot_rows(
        batch["sym_id"], g0, g1, max_relative_chain, condition=same_entity, dtype=dtype, one_hot=_binned_one_hot
    )
    return torch.cat([rel_pos, rel_token, same_entity[..., None].to(dtype=dtype), rel_chain], dim=-1)


def relpos_bins(max_relative_idx: int, max_relative_chain: int) -> int:
    return 2 * (2 * int(max_relative_idx) + 2) + 1 + (2 * int(max_relative_chain) + 2)


def init_rows_fn_of(emb, batch: dict, emb_i, emb_j, s_dtype, inplace_safe: bool = False):
    """Return a function building z_init rows [g0, g1) with OpenFold3's per-element statements."""
    from openfold3.core.utils.tensor_utils import add

    T = C.seam("trunk")

    def init_rows_fn(g0: int, g1: int):
        tb_rows = T.feature_rows(batch["token_bonds"], g0, g1, device=emb_i.device, row_dim=-2)
        token_bonds_emb = emb.linear_token_bonds(tb_rows.unsqueeze(-1).to(dtype=s_dtype))
        del tb_rows
        z = T.outer_sum_rows(emb_i, emb_j, g0, g1)
        relpos_emb = emb.linear_relpos(
            relpos_rows(batch, g0, g1, emb.max_relative_idx, emb.max_relative_chain, dtype=z.dtype)
        )
        z = add(z, relpos_emb, inplace=inplace_safe)
        z = add(z, token_bonds_emb, inplace=inplace_safe)
        return z

    return init_rows_fn


def refuse_settings(model, mode_mem_settings, N: int) -> None:
    if model.training:
        raise TrunkRefused("multi-GPU runs support inference only (model.training is True)")
    from openfold3.projects.of3_all_atom.model import OffloadModules

    if model._do_inference_offload(seq_len=N, module_name=OffloadModules.MSA_MODULE.value):
        raise TrunkRefused("settings.memory.eval.offload_inference.msa_module=true is not supported in multi-GPU runs")
    on = [f for f in KERNEL_FLAGS if bool(getattr(mode_mem_settings, f, False))]
    if on:
        raise TrunkRefused(f"settings.memory.eval.{'/'.join(on)}=true is not supported in multi-GPU runs")


def trunk_rng_guard() -> str:
    """Return "rng" if every rank draws the MSA subsample itself, else "off"."""
    from . import msa as MSA

    return "rng" if MSA.sync_policy() == "guard" else "off"


def run_trunk_rows(model, batch: dict, num_cycles: int, inplace_safe: bool = True, lay=None, log=None):
    """Run OpenFold3.run_trunk for inference with z row-sharded from the start.

    Returns (s_input, s, z_loc, lay), where z_loc is this rank's [1, n_loc, N, 128] shard.
    """
    from . import msa as MSA, template as TEMPL, pairstack as PS

    T = C.seam("trunk")
    comm = C.comm()
    log = log or comm.log
    mode_mem_settings = model._get_mode_mem_settings()
    N = int(batch["token_mask"].shape[-1])
    refuse_settings(model, mode_mem_settings, N)
    lay = C.layout_of(N) if lay is None else lay
    if int(lay.N) != N:
        raise TrunkRefused(f"layout N={lay.N} does not match batch N={N}")
    chunk_size = mode_mem_settings.chunk_size
    kernel_kw = {f: False for f in KERNEL_FLAGS}

    C.mark("trunk_entry")
    MSA.place_batch_features(batch)
    MSA.log_batch_residency(batch, "run_trunk entry")
    emb = model.input_embedder
    s_input, s_init, emb_i, emb_j = input_embedder_single(emb, batch, use_high_precision_attention=True)
    token_mask = batch["token_mask"]
    pair_mask_loc = T.pair_mask_rows(token_mask, lay.r0, lay.r1)

    def template_fn(z_loc, cycle):
        z_loc = TEMPL.template_embedder_add_rows_(
            model.template_embedder,
            batch,
            z_loc,
            pair_mask_loc,
            lay,
            census_tag=f"cycle{cycle}.template",
            chunk_size=chunk_size,
            _mask_trans=True,
            inplace_safe=inplace_safe,
            **kernel_kw,
        )
        C.mark("after_template")
        return z_loc

    def msa_fn(z_loc, cycle):
        m, msa_mask = model.msa_module_embedder(batch=batch, s_input=s_input)
        MSA.log_batch_residency(batch, f"after msa_module_embedder (cycle {cycle}; m={tuple(m.shape)})")
        if comm.verbose:
            comm.checksum(m, f"cycle{cycle}.m")
        cutoff = mode_mem_settings.msa_module.swiglu_chunk_token_cutoff
        transition_ckpt_chunk_size = (
            mode_mem_settings.msa_module.swiglu_seq_chunk_size if cutoff is None or cutoff > m.shape[-2] else None
        )
        z_loc = MSA.msa_module_rows(
            model.msa_module,
            m,
            z_loc,
            msa_mask=msa_mask.to(dtype=m.dtype),
            pair_mask_loc=pair_mask_loc.to(dtype=z_loc.dtype),
            lay=lay,
            chunk_size=chunk_size,
            transition_ckpt_chunk_size=transition_ckpt_chunk_size,
            inplace_safe=inplace_safe,
            _mask_trans=True,
            **kernel_kw,
        )
        del m, msa_mask
        C.mark("after_msa")
        return z_loc

    def single_recycle_fn(s, cycle):
        return s_init + model.linear_s(model.layer_norm_s(s))

    def pairstack_fn(s, z_loc, cycle):
        s, z_loc = PS.pairformer_stack_rows(
            model.pairformer_stack,
            s,
            z_loc,
            single_mask=token_mask.to(dtype=z_loc.dtype),
            pair_mask_loc=pair_mask_loc.to(dtype=s.dtype),
            lay=lay,
            chunk_size=chunk_size,
            inplace_safe=inplace_safe,
            _mask_trans=True,
            **kernel_kw,
        )
        C.mark("after_pairstack")
        if comm.verbose:
            comm.checksum(s, f"cycle{cycle}.s")
        return s, z_loc

    def on_cycle_start(cycle, is_final):
        if is_final:
            model.clear_autocast_cache()

    t0 = time.time()
    out = T.run_trunk_sharded(
        lay,
        n_cycles=int(num_cycles),
        init_rows_fn=init_rows_fn_of(emb, batch, emb_i, emb_j, s_init.dtype, inplace_safe=inplace_safe),
        init_like=emb_i,
        init_channels=3 * int(emb_i.shape[-1]) + relpos_bins(emb.max_relative_idx, emb.max_relative_chain),
        recycle_update_fn=lambda z_rows: model.linear_z(model.layer_norm_z(z_rows)),
        s_init=s_init,
        single_recycle_fn=single_recycle_fn,
        template_fn=template_fn,
        msa_fn=msa_fn,
        pairstack_fn=pairstack_fn,
        s_input=s_input,
        gather="none",
        on_cycle_start=on_cycle_start,
        guard=trunk_rng_guard(),
        census_fn=lambda tag: MSA.log_live_tensors(tag),
        log=log,
    )
    del emb_i, emb_j
    C.mark("no_gather")
    log(f"trunk done N={N} P={lay.P} rows {lay.r0}:{lay.r1} in {time.time() - t0:.1f}s")
    return s_input, out.s, out.z, lay

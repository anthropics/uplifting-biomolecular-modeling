"""Run OpenFold3's MSA module with the pair tensor z sharded by rows across ranks.

Follows `latent/msa_module.py` `MSAModuleStack` / `MSAModuleBlock`, `latent/base_blocks.py`
`MSABlock`. The MSA representation m is replicated on every rank. Raw MSA features can stay in host
memory, with only the subsampled rows copied to the device.
"""

from __future__ import annotations

import functools
import math
import os

import torch
from openfold3.core.utils.tensor_utils import add

from . import core as C
from . import pairstack as PS


class MsaRefused(RuntimeError):
    pass


HOST_KEYS_MSA = ("msa", "has_deletion", "deletion_value")
ROW_DIMS_MSA = {"msa": -3, "has_deletion": -2, "deletion_value": -2}
HOST_KEYS_BONDS = ("token_bonds",)

C.register(
    "msa",
    (
        "opm_rows_budgeted",
        "pwa_bias_rows",
        "pwa_rows",
        "msa_transition_rows",
        "msa_block_sharded",
        "msa_module_sharded",
    ),
)
C.register("msa_host", ("host_mode", "park_features", "place_skipped", "rows_to_device", "residency_text"))


MSA_HOST = "rank0"
BONDS_ON_HOST = True
FORCE_HOST = False


def mode():
    return C.fn("msa_host", "host_mode")(MSA_HOST)


def forced() -> bool:
    return FORCE_HOST


def bonds_on_host() -> bool:
    return BONDS_ON_HOST


def host_keys():
    return (HOST_KEYS_MSA if mode() else ()) + (HOST_KEYS_BONDS if bonds_on_host() else ())


def log_batch_residency(batch, tag, top=12):
    comm = C.comm()
    if comm.verbose:
        comm.log(C.fn("msa_host", "residency_text")(batch, tag, top=top))


def log_live_tensors(tag, min_gib=1.0):
    comm = C.comm()
    if comm.verbose and torch.cuda.is_available():
        comm.log(
            f"[live] {tag}: allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB reserved "
            f"{torch.cuda.memory_reserved() / 2**30:.2f} GiB"
        )


def place_batch_features(batch, device=None):
    """Move the `host_keys()` features to pinned host memory in place. Idempotent.

    If `mode()` is `rank0`, ranks other than 0 keep only zero-row placeholders of the MSA features.
    """
    MH = C.seam("msa_host")
    md = mode()
    if md is not None:
        MH.park_features(batch, HOST_KEYS_MSA, mode=md, row_dims=ROW_DIMS_MSA, log=C.comm().verbose)
    if bonds_on_host():
        MH.park_features(batch, HOST_KEYS_BONDS, mode="all", row_dims={"token_bonds": -2}, log=C.comm().verbose)
    return batch


def _feat_dtype(batch):
    return functools.reduce(torch.promote_types, [batch[k].dtype for k in HOST_KEYS_MSA])


SYNC_SWITCH = "ROWPAIR_DIFF_NOISE_SYNC"


def sync_policy() -> str:
    """Return the MSA subsample sync policy, `bcast` or `guard`."""
    v = (os.environ.get(SYNC_SWITCH) or "guard").strip().lower()
    if v not in ("bcast", "guard"):
        raise MsaRefused(f"invalid {SYNC_SWITCH} value {v!r} for the MSA subsample draw, expected bcast or guard")
    return v


def msa_module_embedder_forward_host(self, batch: dict, s_input: torch.Tensor):
    """Run `MSAModuleEmbedder.forward` (`input_embedders.py`) with host-resident MSA features.

    Only the selected MSA rows are copied to the device.

    The subsample size and the selection are computed by a copy of OpenFold3's code, on the device
    and in its order.
    """
    md = mode()
    msa, device = batch["msa"], s_input.device
    use_host = md is not None and (
        msa.device != device or int(msa.shape[-3]) == 0 or (md == "rank0" and C.comm().world > 1) or forced()
    )
    if not use_host:
        from . import model as M

        return M.PATCHES.original(type(self), "forward")(self, batch=batch, s_input=s_input)
    batch_dims = tuple(msa.shape[:-3])
    if math.prod(batch_dims) > 1 or self.subsample_main_msa or not self.subsample_all_msa:
        raise MsaRefused(
            "host-resident MSA features in tp mode require batch size 1, subsample_all_msa=true and "
            "subsample_main_msa=false"
        )
    msa_mask = batch["msa_mask"]
    if msa_mask.device != device:
        msa_mask = msa_mask.to(device)
    n_msa = int(msa_mask.shape[-2])
    # Subsample row indices instead of features to get the selected rows.
    stand_in = torch.arange(n_msa, device=device).view(*batch_dims, n_msa, 1, 1)

    def draw() -> torch.Tensor:  # Replay OpenFold3's two RNG statements in their order: size, then selection.
        n_pick = torch.randint(
            low=self.min_subsampled_all_msa, high=int(self.max_subsampled_all_msa + 1), size=(1,), device=device
        ).item()
        picked, _ = type(self)._subsample_all_msa(msa_feat=stand_in, msa_mask=msa_mask, no_subsampled_all_msa=n_pick)
        return picked.reshape(-1)

    policy = sync_policy()
    if policy == "bcast":  # Rank 0 draws and broadcasts the indices.
        selected = C.fn("msa", "draw_replicated")(draw, "msa_subsample", device).to(device=device, dtype=torch.long)
    else:  # Every rank draws with an identical seed, then the draws are checked to match.
        selected = draw()
        C.fn("trunk", "guard_replicated")(selected, "msa_subsample")
    mask_sub = msa_mask.index_select(-2, selected)
    N, n_sel = int(msa_mask.shape[-1]), int(selected.numel())
    c_feats = (
        int(self.linear_m.in_features) if hasattr(self.linear_m, "in_features") else int(self.linear_m.weight.shape[1])
    )
    dtype = _feat_dtype(batch)

    def build():
        parts = []
        for k in HOST_KEYS_MSA:
            h = batch[k]
            rows = h.index_select(ROW_DIMS_MSA[k] % h.dim(), selected.to(h.device))
            parts.append(rows if k == "msa" else rows.unsqueeze(-1))
        return torch.cat(parts, dim=-1).to(device=device, dtype=dtype).contiguous()

    msa_feat = C.fn("msa_host", "rows_to_device")(
        build, shape=(*batch_dims, n_sel, N, c_feats), dtype=dtype, device=device, mode=md, name="msa_rows"
    )
    m = self.linear_m(msa_feat)
    m = m + self.linear_s_input(s_input).unsqueeze(-3)
    return m, mask_sub


def _rows2(z_loc, lay):
    if z_loc.dim() != 4 or int(z_loc.shape[0]) != 1 or int(z_loc.shape[1]) != lay.R or int(z_loc.shape[2]) != lay.N:
        raise MsaRefused(
            f"z shard {tuple(z_loc.shape)} does not have shape [1, n_loc={lay.R}, N={lay.N}, C]. Only "
            "batch size 1 is supported."
        )
    return z_loc[0]


def opm_rows(opm, m, msa_mask, z_loc, lay, chunk_size=None, inplace_safe=False):
    """Add the outer-product mean to this rank's rows of z, following `MSABlock._compute_opm`.

    The operands are computed by a copy of OpenFold3's code, on the replicated `m`. The mask
    normalization is also OpenFold3's.
    """
    MS = C.seam("msa")
    if m.dim() != 4 or int(m.shape[0]) != 1:
        raise MsaRefused(f"m {tuple(m.shape)} does not have shape [1, S, N, c_m]. Only batch size 1 is supported.")
    if msa_mask is None:
        msa_mask = m.new_ones(m.shape[:-1])
    # Apply LayerNorm in blocks of sequences on large `m`, which can reach 2^31 elements.
    ln = C.fn("shard", "ln_rows_guarded")(opm.layer_norm, m, rows_dim=-3)
    mask = msa_mask.unsqueeze(-1)
    a = (opm.linear_1(ln) * mask).transpose(-2, -3)[0]
    b = (opm.linear_2(ln) * mask).transpose(-2, -3)[0]
    del ln
    mask2 = mask[0]
    c = int(a.shape[-1])
    C_z = (
        int(opm.linear_out.out_features)
        if hasattr(opm.linear_out, "out_features")
        else int(opm.linear_out.weight.shape[0])
    )

    def outer_fn(a_blk, b_all, g0, g1):  # Compute `OuterProductMean._forward` for token rows [g0, g1).
        outer = opm._chunk(a_blk, b_all, chunk_size) if chunk_size is not None else opm._opm(a_blk, b_all)
        norm = torch.einsum("...abc,...adc->...bdc", mask2[..., g0:g1, :], mask2) + opm.eps
        if inplace_safe:
            outer /= norm
            return outer
        return outer / norm

    N = lay.N
    per_row = N * int(a.element_size()) * (2 * C_z + (c * c if chunk_size is None else 0))
    z2 = _rows2(z_loc, lay)
    if inplace_safe:
        MS.opm_rows_budgeted(
            a,
            b,
            lay,
            outer_fn,
            C_z=C_z,
            out=z2,
            add=True,
            align=chunk_size,
            global_rows=True,
            row_dim=0,
            bytes_per_row=per_row,
        )
        return z_loc
    rows = MS.opm_rows_budgeted(
        a,
        b,
        lay,
        outer_fn,
        C_z=C_z,
        out=None,
        add=False,
        align=chunk_size,
        global_rows=True,
        row_dim=0,
        bytes_per_row=per_row,
    )
    return add(z_loc, rows.unsqueeze(0), inplace=False)


def _softmax_route():
    """Return the softmax used by `layers/msa.py` `_get_pair_weighted_avg`."""
    from openfold3.core.model.layers import msa as _msa

    fused = getattr(_msa, "fused_softmax", None) if getattr(_msa, "triton_is_installed", False) else None
    return lambda x: fused(x) if (fused is not None and x.is_cuda) else _msa.softmax_no_cast(x, -1)  # noqa: E731


def pwa_rows(mod, m, z_loc, pair_mask_loc, lay, chunk_size=None):
    """Run `MSAPairWeightedAveraging.forward(m, z, mask, chunk_size)` on this rank's rows of z.

    Returns the full MSA update, replicated on every rank.
    """
    MS = C.seam("msa")
    if m.dim() != 4 or int(m.shape[0]) != 1:
        raise MsaRefused(f"m {tuple(m.shape)} does not have shape [1, S, N, c_m]. Only batch size 1 is supported.")
    z2 = _rows2(z_loc, lay)
    mask2 = pair_mask_loc.reshape(lay.R, lay.N) if pair_mask_loc is not None else None
    H = int(mod.no_heads)

    def prep_fn(z_rows, g0, g1):
        mk = mask2[g0 - lay.r0 : g1 - lay.r0] if mask2 is not None else None
        return mod._prep_inputs(z=z_rows, mask=mk).reshape(H, g1 - g0, lay.N)

    def values_fn(m_chunk):
        m_in = mod.layer_norm_m(m_chunk)
        v = mod.linear_v(m_in)
        v = v.view(v.shape[:-1] + (H, -1)).transpose(-2, -3)
        g = mod.sigmoid(mod.linear_g(m_in))
        g = g.view(g.shape[:-1] + (H, -1))
        return v, g

    def attend_fn(w, state, g0, g1):
        v, g = state
        n = int(v.shape[0])
        o = torch.einsum("...hqk,...hkc->...qhc", w.unsqueeze(0).expand(n, *w.shape), v)
        o = o * g[:, g0:g1]
        return o.reshape(n, g1 - g0, -1)

    bias = MS.pwa_bias_rows(prep_fn, z2, lay)
    S, N, c_m = int(m.shape[-3]), int(m.shape[-2]), int(m.shape[-1])
    out = MS.pwa_rows(
        m.reshape(S, N, c_m),
        bias,
        lay,
        values_fn=values_fn,
        attend_fn=attend_fn,
        out_fn=mod.linear_o,
        softmax_fn=_softmax_route(),
        s_chunk=chunk_size,
    )
    return out.reshape(m.shape[:-1] + (out.shape[-1],))


def msa_transition_rows(blk, m, msa_trans_mask, lay, chunk_size, ckpt_chunk_size):
    """Run `blk.msa_transition(m, mask, chunk_size, ckpt_chunk_size)`.

    Shards over tokens if `ROWPAIR_MSA_TRANS_SHARD=1`.
    """

    def fn(m_tok, g0, g1):
        mk = msa_trans_mask[..., g0:g1] if msa_trans_mask is not None else None
        return blk.msa_transition(m_tok, mask=mk, chunk_size=chunk_size, ckpt_chunk_size=ckpt_chunk_size)

    return C.fn("msa", "msa_transition_rows")(
        fn, m, lay, shard_tokens=C.fn("dist", "env_int")("ROWPAIR_MSA_TRANS_SHARD", 0) == 1, token_dim=-2
    )


def _block_fns(
    blk, msa_mask, pair_mask_loc, lay, chunk_size, transition_ckpt_chunk_size, inplace_safe, _mask_trans,
    _attn_chunk_size, flags,
):
    """Build the per-block callables that implement `MSAModuleBlock.forward`."""
    msa_trans_mask = msa_mask if _mask_trans else None

    def opm(m, z_loc):
        return opm_rows(
            blk.outer_product_mean, m, msa_mask, z_loc, lay, chunk_size=chunk_size, inplace_safe=inplace_safe
        )

    def msa_update(m, z_loc):
        m = add(
            m,
            blk.msa_dropout_layer(pwa_rows(blk.msa_att_row, m, z_loc, pair_mask_loc, lay, chunk_size=chunk_size)),
            inplace=inplace_safe,
        )
        return add(
            m,
            msa_transition_rows(blk, m, msa_trans_mask, lay, chunk_size, transition_ckpt_chunk_size),
            inplace=inplace_safe,
        )

    def pair_block(z_loc):
        return PS.pair_block_rows(
            blk.pair_stack,
            z_loc,
            pair_mask_loc,
            lay,
            chunk_size=chunk_size,
            inplace_safe=inplace_safe,
            _mask_trans=_mask_trans,
            _attn_chunk_size=chunk_size if _attn_chunk_size is None else _attn_chunk_size,
            **flags,
        )

    return dict(
        opm=opm,
        msa_update=None if blk.skip_msa_update else msa_update,
        pair_block=pair_block,
        opm_first=bool(blk.opm_first),
    )


def msa_block_rows(
    blk,
    m,
    z_loc,
    msa_mask,
    pair_mask_loc,
    lay,
    chunk_size=None,
    transition_ckpt_chunk_size=None,
    inplace_safe=False,
    _mask_trans=True,
    _attn_chunk_size=None,
    **flags,
):
    """Run `MSAModuleBlock.forward` on row-sharded z and return `(m, z_loc)`.

    Offloading is not supported.
    """
    fns = _block_fns(
        blk, msa_mask, pair_mask_loc, lay, chunk_size, transition_ckpt_chunk_size, inplace_safe, _mask_trans,
        _attn_chunk_size, flags,
    )
    return C.fn("msa", "msa_block_sharded")(m, z_loc, lay, **fns)


def msa_module_rows(
    stack,
    m,
    z_loc,
    msa_mask,
    pair_mask_loc,
    lay,
    chunk_size=None,
    transition_ckpt_chunk_size=None,
    inplace_safe=False,
    _mask_trans=True,
    _attn_chunk_size=None,
    **flags,
):
    """Run `MSAModuleStack.forward` on row shards and return this rank's z rows."""
    if getattr(stack, "chunk_size_tuner", None) is not None:
        raise MsaRefused(
            "MSAModuleStack.tune_chunk_size=true is not supported in tp mode. Set "
            "tune_chunk_size=false in the runner yaml."
        )
    if torch.is_grad_enabled() and getattr(stack, "blocks_per_ckpt", None):
        raise MsaRefused(
            "MSAModuleStack activation checkpointing (grad enabled) is not supported in tp mode. "
            "Only inference is supported."
        )
    blocks = [
        _block_fns(
            blk, msa_mask, pair_mask_loc, lay, chunk_size, transition_ckpt_chunk_size, inplace_safe, _mask_trans,
            _attn_chunk_size, flags,
        )
        for blk in stack.blocks
    ]

    def between_blocks(i):
        if getattr(stack, "clear_cache_between_blocks", False) and torch.cuda.is_available():
            torch.cuda.empty_cache()

    return C.fn("msa", "msa_module_sharded")(m, z_loc, lay, blocks, between_blocks=between_blocks)

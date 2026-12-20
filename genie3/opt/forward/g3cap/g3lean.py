# Restates code from Genie 3's latent/transformer.py, triangular_multiplicative_update.py and embedder/pair/v1.py.
# Modified by Anthropic PBC (first published 2026-09-17, last changed 2026-12-10): frees tensors sooner, and caches the
# pair features that stay constant.
"""Genie 3 forward passes that run the same statements upstream runs but free tensors sooner.

Patches the LatentTransformer / LatentTransformerBlock forward to free each block's input pair
tensor early, and the TriangleMultiplicativeUpdate forward to free intermediates before the bmm.
Also builds the pair features inside the CUDA graph, one batch element at a time unless that would
change rounding in `exact` mode.

The activation-checkpointing branch is upstream's own.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

LT_MARK = "_g3lean_release"
TM_MARK = "_g3lean_trimul"


def install_lt_release() -> int:
    """Patch the latent transformer to free pair tensors early.

    Returns the number of forwards patched, or 0 if already installed.
    """
    from genie3.generation.model.latent import transformer as LT

    Blk, Net = LT.LatentTransformerBlock, LT.LatentTransformer
    if getattr(Net, LT_MARK, False):
        return 0
    orig_blk, orig_net = Blk.forward, Net.forward

    def blk_forward(self, inputs):
        if not isinstance(inputs, list):
            return orig_blk(self, inputs)
        s, p, token_mask = inputs
        # Drop the caller's reference so the pair tensor can be freed.
        inputs.clear()
        del inputs
        token_pair_mask = token_mask.unsqueeze(1) * token_mask.unsqueeze(2)
        s = s + self.ipa(s, p, token_mask)
        s = self.ipa_dropout(s)
        s = self.ipa_layer_norm(s)
        s = self.ipa_transition(s)
        s = s * token_mask[..., None]
        pi = self.linear_pi(s)
        pj = self.linear_pj(s)
        p = p + self.linear_p(pi[:, :, None, :] + pj[:, None, :, :])  # Rebinding p frees the block's input pair tensor.
        p = p + self.dropout_row_layer(self.tri_mul_out(p, token_pair_mask))
        p = p + self.dropout_row_layer(self.tri_mul_in(p, token_pair_mask))
        p = p + self.pair_transition(p, token_pair_mask)
        p = p * token_pair_mask.unsqueeze(-1)
        return (s, p, token_mask)

    def net_forward(self, si, zij, mask, return_global_tokens=False):
        prepadded = False
        if isinstance(zij, list):  # Passing [zij] or [zij, prepadded] lets this function free zij early.
            _box = zij
            prepadded = len(_box) > 1 and bool(_box[1])
            zij = _box[0]
            _box.clear()
            del _box
        # Activation checkpointing needs tensor arguments, so use upstream's forward in that case.
        if self.enable_activation_checkpointing:
            return orig_net(self, si, zij, mask, return_global_tokens=return_global_tokens)
        if self.n_global_token > 0:
            batch_size, c_s = si.shape[0], si.shape[-1]
            si = torch.concat(
                [torch.zeros((batch_size, self.n_global_token, c_s), dtype=si.dtype, device=si.device), si], dim=-2
            )
            if not prepadded:
                zij = F.pad(zij, (0, 0, self.n_global_token, 0, self.n_global_token, 0, 0, 0), value=0)
            mask = torch.concat(
                [torch.ones((batch_size, self.n_global_token), dtype=mask.dtype, device=mask.device), mask], dim=-1
            )
        mods = list(self.net)
        for i in range(0, len(mods), self.chunk_size):
            ms = mods[i : i + self.chunk_size]
            box = [si, zij, mask]
            del si, zij, mask
            for m in ms:
                out = m(box)
                box = list(out)
                del out
            si, zij, mask = box
            del box
        if self.n_global_token > 0:
            gi = si[:, : self.n_global_token]
            si = si[:, self.n_global_token :]
            zij = zij[:, self.n_global_token :, self.n_global_token :]
        if return_global_tokens:
            return gi, si, zij
        else:
            return si, zij

    Blk.forward = blk_forward
    Net.forward = net_forward
    setattr(Net, LT_MARK, True)
    return 2


def install_trimul_lean() -> int:
    """Patch upstream's triangle update to free intermediates early.

    Returns 1, or 0 if already installed.
    """
    from genie3.generation.model.module import triangular_multiplicative_update as TM
    from genie3.generation.utils.tensor_utils import permute_final_dims

    cls = TM.TriangleMultiplicativeUpdate
    if getattr(cls, TM_MARK, False):
        return 0

    def forward(self, z, mask=None):
        if mask is None:
            mask = z.new_ones(z.shape[:-1], requires_grad=False)
        mask = mask.unsqueeze(-1)
        z = self.layer_norm_in(z)
        ga = self.linear_a_g(z)
        ga = torch.sigmoid_(ga)
        a = self.linear_a_p(z)
        a.mul_(ga)
        del ga
        a.mul_(mask)
        A = permute_final_dims(a, 2, 0, 1) if self._outgoing else permute_final_dims(a, 2, 1, 0)  # [*, C, N_i, N_k]
        lead = a.shape[:-3]
        C = a.shape[-1]
        del a
        # With batch size > 1, this makes the contiguous copy that torch.matmul's batched path would
        # make, so `a` is freed before the bmm.
        A = A.reshape(-1, A.shape[-2], A.shape[-1])
        gb_ = self.linear_b_g(z)
        gb_ = torch.sigmoid_(gb_)
        b = self.linear_b_p(z)
        b.mul_(gb_)
        del gb_
        b.mul_(mask)
        Bm = permute_final_dims(b, 2, 1, 0) if self._outgoing else permute_final_dims(b, 2, 0, 1)  # [*, C, N_k, N_j]
        del b
        Bm = Bm.reshape(-1, Bm.shape[-2], Bm.shape[-1])
        p = torch.matmul(A, Bm)
        del A, Bm
        p = p.view(*lead, C, p.shape[-2], p.shape[-1])
        x = permute_final_dims(p, 1, 2, 0)  # [*, N_i, N_j, C]
        del p
        x = self.layer_norm_out(x)
        x = self.linear_z(x)
        g = self.linear_g(z)
        del z
        g = torch.sigmoid_(g)
        x.mul_(g)
        return x

    cls._g3lean_orig_forward = cls.forward
    cls.forward = forward
    setattr(cls, TM_MARK, True)
    return 1


def lt_release_installed() -> bool:
    from genie3.generation.model.latent import transformer as LT

    return bool(getattr(LT.LatentTransformer, LT_MARK, False))


def designs_at_once(pfn, B: int, N: int) -> int:
    """Return the chunk size: 1, or B if TF32 is off and splitting the batch changes results."""

    def same(linear):
        device = linear.weight.device
        x = torch.randn(B, N, N, linear.in_features, device=device, generator=torch.Generator(device).manual_seed(0))
        whole = linear(x)
        return all(torch.equal(whole[b], linear(x[b].clone())) for b in (0, -1))

    linears = [
        m
        for part in (pfn.relpos_embedder, pfn.linear_template, pfn.linear_cond_template)
        for m in part.modules()
        if isinstance(m, torch.nn.Linear)
    ]
    return 1 if B == 1 or torch.backends.cuda.matmul.allow_tf32 or all(map(same, linears)) else B


def wide_static_terms(pfn, batch, out=None):
    """Compute loop-invariant pair masks, relative-position term and conditional-template term.

    If `out` is given, refill its buffers in place.
    """
    from genie3.generation.model.embedder.pair import v1 as pair_v1

    ccsf = pair_v1.compute_conditional_structure_frames
    self = pfn
    token_pair_mask = batch["token_mask"][..., None] * batch["token_mask"][..., None, :]
    token_struct_pair_mask = batch["token_struct_mask"][..., None] * batch["token_struct_mask"][..., None, :]
    token_struct_frame_pair_mask = (
        batch["token_struct_frame_mask"][..., None] * batch["token_struct_frame_mask"][..., None, :]
    )
    cond_struct_group_pair_mask = torch.zeros_like(token_pair_mask)
    n_cond_group = batch.get("_g3fast_cond_group_max", None)
    if n_cond_group is None:
        n_cond_group = batch["cond_group"].max()
    for group_id in range(1, 1 + n_cond_group):
        cond_struct_group_mask = (batch["cond_group"] == group_id) * batch["cond_struct_mask"]
        cond_struct_group_pair_mask += cond_struct_group_mask[..., None] * cond_struct_group_mask[..., None, :]
    cond_struct_group_frame_pair_mask = (
        batch["cond_struct_frame_mask"][..., None] * batch["cond_struct_frame_mask"][..., None, :]
    ) * cond_struct_group_pair_mask
    masks = {
        "tpm": token_pair_mask,
        "tspm": token_struct_pair_mask,
        "tsfpm": token_struct_frame_pair_mask,
        "csgpm": cond_struct_group_pair_mask,
        "csgfpm": cond_struct_group_frame_pair_mask,
    }
    del token_pair_mask, token_struct_pair_mask, token_struct_frame_pair_mask, cond_struct_group_pair_mask, cond_struct_group_frame_pair_mask
    if out is None:
        out = dict(masks, at_once=designs_at_once(pfn, *batch["token_mask"].shape))
    else:
        for k, v in masks.items():
            out[k].copy_(v)
    masks = {k: out[k] for k in masks}
    cond_fi = ccsf(batch)
    B = int(batch["token_mask"].shape[0])

    def R_of(sl):
        return self.relpos_embedder(
            asym_id=batch["asym_id"][sl],
            sym_id=batch["sym_id"][sl],
            entity_id=batch["entity_id"][sl],
            token_index=batch["token_index"][sl],
            residue_index=batch["residue_index"][sl],
        )

    def Clin_of(sl):
        return self.linear_cond_template(
            torch.cat(
                [
                    self._encode_positions(
                        coords=cond_fi.trans[sl],
                        dist_bin_min=self.cond_template_dist_bin_min,
                        dist_bin_max=self.cond_template_dist_bin_max,
                        dist_no_bins=self.cond_template_dist_no_bins,
                    ),
                    (self._encode_orientations(cond_fi.rots[sl]) * masks["csgfpm"][sl][..., None]),
                    masks["csgpm"][sl][..., None],
                    masks["csgfpm"][sl][..., None],
                ],
                axis=-1,
            )
        )

    for bi in range(0, B, out["at_once"]):
        sl = slice(bi, bi + out["at_once"])
        Rb = R_of(sl)
        if "R" not in out:
            out["R"] = torch.empty((B,) + tuple(Rb.shape[1:]), dtype=Rb.dtype, device=Rb.device)
        out["R"][sl].copy_(Rb)
        del Rb
        lin = Clin_of(sl)
        if "C" not in out:
            out["C"] = torch.empty((B,) + tuple(lin.shape[1:]), dtype=lin.dtype, device=lin.device)
        torch.mul(lin, masks["csgpm"][sl][..., None], out=out["C"][sl])
        del lin
    st = dict(masks, at_once=out["at_once"])
    st["R"] = out["R"]
    st["C"] = out["C"]
    return st


def wide_tail(pfn, st, si, trans, q, n_pad: int):
    """Build this step's pair features, [B, N+n_pad, N+n_pad, C].

    The first n_pad rows and columns are zero padding for the global tokens.
    """
    self = pfn
    zi = self.linear_zi(si)
    zj = self.linear_zj(si)
    B, N, C = int(zi.shape[0]), int(zi.shape[1]), int(zi.shape[2])
    g = int(n_pad)
    buf = torch.zeros((B, N + g, N + g, C), dtype=zi.dtype, device=zi.device)

    def T_of(sl):
        return self.linear_template(
            torch.cat(
                [
                    self._encode_positions(
                        coords=trans[sl],
                        dist_bin_min=self.template_dist_bin_min,
                        dist_bin_max=self.template_dist_bin_max,
                        dist_no_bins=self.template_dist_no_bins,
                    ),
                    (q[sl] * st["tsfpm"][sl][..., None]),
                    st["tspm"][sl][..., None],
                    st["tsfpm"][sl][..., None],
                    st["csgpm"][sl][..., None],
                    st["csgfpm"][sl][..., None],
                ],
                axis=-1,
            )
        )

    whole = T_of(slice(None)) if st["at_once"] > 1 else None
    for b in range(B):
        v = buf[b, g:, g:, :]  # [N, N, C] interior view of element b
        torch.add(zi[b][:, None, :], zj[b][None, :, :], out=v)
        v += st["R"][b]
        T = T_of(slice(b, b + 1))[0] if whole is None else whole[b]
        v += T * st["tspm"][b][..., None]
        del T
        v += st["C"][b]
        v *= st["tpm"][b][..., None]
    return buf

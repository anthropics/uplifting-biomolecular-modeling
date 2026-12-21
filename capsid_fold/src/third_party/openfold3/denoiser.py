# Copyright 2026 AlQuraishi Laboratory
# Copyright 2026 Advanced Micro Devices, Inc.
# Copyright 2025 NVIDIA Corporation
# Copyright 2021 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted from OpenFold3 0.4.1:
#   openfold3/core/model/layers/{attention_pair_bias,sequence_local_atom_attention}.py
#   openfold3/core/model/layers/{diffusion_conditioning,diffusion_transformer}.py
#   openfold3/core/model/primitives/attention.py
#   openfold3/core/model/structure/diffusion_module.py
#   openfold3/core/utils/{atomize_utils,relpos}.py
#   openfold3/run_openfold.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): values that are the same at every step are
# computed once, the pair conditioning is computed in blocks of rows, the token transformer runs in
# bfloat16, atoms are averaged in a fixed order, and the model is loaded without running a
# prediction.
"""Load OpenFold3, and run its diffusion module on one trunk output."""

import math

import torch

ROWS = 128


def relpos_rows(feats, rows, max_relative_idx, max_relative_chain):
    """Compute some rows of openfold3.core.utils.relpos.relpos_complex."""
    from openfold3.core.utils.tensor_utils import binned_one_hot

    def same(name):
        return feats[name][..., rows, None] == feats[name][..., None, :]

    def relpos(name, condition, clip):
        clipped = torch.clamp(feats[name][..., rows, None] - feats[name][..., None, :] + clip, min=0, max=2 * clip)
        final = torch.where(condition, clipped, (2 * clip + 1) * torch.ones_like(clipped))
        return binned_one_hot(final, torch.arange(start=0, end=2 * clip + 2, device=final.device))

    rel_pos = relpos("residue_index", same("asym_id"), max_relative_idx)
    rel_token = relpos("token_index", same("asym_id") & same("residue_index"), max_relative_idx)
    rel_chain = relpos("sym_id", same("entity_id"), max_relative_chain)
    return torch.cat([rel_pos, rel_token, same("entity_id")[..., None].to(dtype=rel_pos.dtype), rel_chain], dim=-1)


class Denoiser:
    """DiffusionModule.forward specialized for one trunk output.

    Features have leading dimensions [1, 1], as passed to OpenFold3._rollout.
    """

    @torch.no_grad()
    def __init__(self, dm, feats, si_input, si_trunk, zij_trunk):
        from openfold3.core.utils.atom_attention_block_utils import (
            convert_pair_rep_to_blocks,
            convert_single_rep_to_blocks,
        )
        from openfold3.core.utils.atomize_utils import broadcast_token_feat_to_atoms

        self.dm, self.feats = dm, feats
        dc, blocks, enc = dm.diffusion_conditioning, dm.diffusion_transformer.blocks, dm.atom_attn_enc
        npe, device, N = enc.noisy_position_embedder, si_trunk.device, zij_trunk.shape[-2]

        bias = torch.zeros(
            (len(blocks), blocks[0].attention_pair_bias.mha.no_heads, N, (N + 7) // 8 * 8),
            dtype=torch.bfloat16,
            device=device,
        )
        z_atoms = torch.zeros((1, 1, N, N, npe.linear_z.weight.shape[0]), dtype=torch.float32, device=device)
        for rows in (slice(first, first + ROWS) for first in range(0, N, ROWS)):
            z = zij_trunk[..., rows, :, :].to(torch.float32)
            z = torch.cat([z, relpos_rows(feats, rows, dc.max_relative_idx, dc.max_relative_chain).to(z.dtype)], dim=-1)
            z = dc.linear_z(dc.layer_norm_z(z))
            mask = torch.ones(z.shape[:-1], dtype=z.dtype, device=device)
            for layer in dc.transition_z:
                z = z + layer(z, mask=mask)
            for i, block in enumerate(blocks):
                apb = block.attention_pair_bias
                bias[i, :, rows, :N] = apb.linear_z(apb.layer_norm_z(z))[0, 0].permute(2, 0, 1).to(bias.dtype)
            z_atoms[..., rows, :, :] = npe.linear_z(npe.layer_norm_z(z))
        self.bias = [b[None, :, :, :N] for b in bias]
        self.si = dc.linear_s(dc.layer_norm_s(torch.cat([si_trunk, si_input], dim=-1)))

        # AtomAttentionEncoder.get_atom_reps without its coordinate-dependent term.
        cl, plm = enc.ref_atom_feature_embedder(batch=feats, n_query=enc.n_query, n_key=enc.n_key)
        cl = cl + broadcast_token_feat_to_atoms(
            token_mask=feats["token_mask"],
            num_atoms_per_token=feats["num_atoms_per_token"],
            token_feat=npe.linear_s(npe.layer_norm_s(si_trunk)),
            token_dim=-2,
        )
        plm = plm + convert_pair_rep_to_blocks(batch=feats, zij_trunk=z_atoms, n_query=enc.n_query, n_key=enc.n_key)
        cl_l, cl_m, mask = convert_single_rep_to_blocks(
            ql=cl, n_query=enc.n_query, n_key=enc.n_key, atom_mask=feats["atom_mask"]
        )
        plm = plm + (
            enc.linear_l(enc.relu(cl_l.unsqueeze(-2))) + enc.linear_m(enc.relu(cl_m.unsqueeze(-3)))
        ) * mask.unsqueeze(-1)
        plm = (plm + enc.pair_mlp(plm)) * mask.unsqueeze(-1)
        self.atom_reps = lambda batch, rl=None, si_trunk=None, zij_trunk=None: (cl + npe.linear_r(rl), cl, plm)

    def token_transformer(self, a, s):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for block, bias in zip(self.dm.diffusion_transformer.blocks, self.bias):
                apb = block.attention_pair_bias
                x = apb.layer_norm_a(a, s)
                q, k, v = apb.mha._prep_qkv(x, x, apply_scale=False)
                o = torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, attn_mask=bias.to(q.dtype), scale=1.0 / math.sqrt(apb.mha.c_hidden)
                )
                o = apb.mha._wrap_up(o.transpose(-2, -3), x)
                a = a + apb.sigmoid(apb.linear_ada_out(s)) * o
                a = a + block.conditioned_transition(a=a, s=s, mask=None)
        return a.float()

    @torch.no_grad()
    def __call__(self, x_noisy, t):
        dm, dc, sigma_data, x = self.dm, self.dm.diffusion_conditioning, self.dm.sigma_data, x_noisy[None]
        n = dc.fourier_emb((0.25 * torch.log(t / dc.sigma_data)).unsqueeze(-1))
        si = self.si + dc.linear_n(dc.layer_norm_n(n)).unsqueeze(-2)
        for layer in dc.transition_s:
            si = si + layer(si, mask=self.feats["token_mask"])
        # Set on every call, since several denoisers may share the module.
        dm.atom_attn_enc.get_atom_reps = self.atom_reps
        ai, ql, cl, plm = dm.atom_attn_enc(
            batch=self.feats, rl=x / torch.sqrt(t**2 + sigma_data**2), si_trunk=None, zij_trunk=None
        )
        ai = ai.float() + dm.linear_s(dm.layer_norm_s(si))
        ai = dm.layer_norm_a(self.token_transformer(ai[0], si[0])[None])
        update = dm.atom_attn_dec(batch=self.feats, ai=ai, ql=ql, cl=cl, plm=plm).float()
        return (
            sigma_data**2 / (sigma_data**2 + t**2) * x + sigma_data * t / torch.sqrt(sigma_data**2 + t**2) * update
        )[0]


def token_means(token_mask, token, atom_mask, x, *_):
    """Average each token's consecutive atoms in a fixed order, so that a seed repeats its result."""
    lengths = token.flatten().bincount().expand(*x.shape[:-2], -1)
    return torch.segment_reduce(x, "mean", lengths=lengths, axis=x.dim() - 2)


def load_model(checkpoint, scratch):
    from openfold3.entry_points.import_utils import _torch_gpu_setup

    _torch_gpu_setup()
    from openfold3.core.model.layers import sequence_local_atom_attention
    from openfold3.entry_points.experiment_runner import InferenceExperimentRunner
    from openfold3.entry_points.validator import InferenceExperimentConfig

    sequence_local_atom_attention.aggregate_atom_feat_to_tokens = token_means
    runner = InferenceExperimentRunner(
        InferenceExperimentConfig(inference_ckpt_path=checkpoint), 1, 1, False, False, scratch
    )
    runner.setup()
    return runner.lightning_module.model.eval().requires_grad_(False)

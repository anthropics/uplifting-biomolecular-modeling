# Copyright 2026 AlQuraishi Laboratory
# Copyright 2026 Advanced Micro Devices, Inc.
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
#   openfold3/core/data/pipelines/featurization/{conformer,msa,structure,template}.py
#   openfold3/core/data/pipelines/sample_processing/msa.py
#   openfold3/core/data/primitives/featurization/{msa,template}.py
#   openfold3/core/metrics/confidence.py
#   openfold3/core/model/heads/{head_modules,prediction_heads}.py
#   openfold3/core/model/layers/{attention_pair_bias,sequence_local_atom_attention}.py
#   openfold3/core/model/layers/{diffusion_conditioning,diffusion_transformer}.py
#   openfold3/core/model/structure/diffusion_module.py
#   openfold3/core/utils/{all_atom_multimer,atomize_utils,geometry/rotation_matrix}.py
#   openfold3/projects/of3_all_atom/config/{dataset_config_components,model_config}.py
#   openfold3/projects/of3_all_atom/model.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): each trunk pass, sampling step and head runs
# by itself on a padded crop, in mixed precision, and templates span chains.
"""OpenFold3's features and forward passes for a crop."""

import functools

import numpy as np
import torch
from openfold3.core.data.pipelines.featurization.conformer import featurize_reference_conformers_of3
from openfold3.core.data.primitives.sequence.msa import calculate_profile
from openfold3.core.data.resources.residues import MoleculeType, map_str_array_to_idx_array
from openfold3.core.utils.relpos import relpos_complex
from opt_core.of3_sampler.atom_window import block_forward as atom_block
from scipy.spatial.transform import Rotation
from torch.nn.functional import normalize

from ... import engines
from ...engines import padded, tensors
from ..transformers.shared import closeness

PROTEIN, GAP, MOST_ROWS, CHUNK = MoleculeType.PROTEIN, 31, 16384, 256
NO_TEMPLATE = np.zeros((1, 4, 3), np.float32), [GAP], [False]
autocast = functools.partial(torch.autocast, "cuda", cache_enabled=False)


def msa_features(parsed, L):
    # As upstream does, repeat the first row.
    rows, deletions = np.r_[0, : len(parsed.msa)][:MOST_ROWS], np.float32(parsed.deletion_matrix[:, :L])
    return dict(
        msa=np.int8(map_str_array_to_idx_array(parsed.msa[rows, :L], PROTEIN)),
        has_deletion=deletions[rows] > 0,
        deletion_value=8 / np.pi * np.arctan(deletions[rows] / 3),
        deletion_mean=deletions.mean(0),
        profile=np.float32(calculate_profile(parsed.msa, PROTEIN, chunk_size=1000)),
    )


def input_features(sequence, atoms, molecules):
    feats = {k: x.numpy() for k, x in featurize_reference_conformers_of3(molecules, False).items()}
    letters = map_str_array_to_idx_array(np.array(list(sequence)), PROTEIN)
    return feats | dict(residue_index=np.unique(atoms.res_id), restype=np.eye(GAP + 1, dtype=np.float32)[letters])


def hot(index, classes):
    return (index[..., None] == torch.arange(classes, device=index.device)).float()


def token_means(token_mask, token, atom_mask, x, *_):
    """Average atoms by token in a fixed order, so that a seed repeats its result."""
    own = hot(token, len(token_mask)).T * atom_mask
    return own @ x / own.sum(1, keepdim=True).clamp(min=1)


def template_features(x, letters, shown):
    """Derive template inputs from backbone coordinates.

    These deliberately span chains, unlike in upstream training.
    """
    (n, ca, c, cb), pair = x.unbind(1), (shown[:, None] & shown)[..., None]
    u, w = normalize(c - ca), normalize((c - ca).cross(n - ca, 1))
    frames = torch.stack([u, w.cross(u, 1), w], 1)
    made = dict(
        restype=hot(letters.where(shown, GAP), GAP + 1),
        pseudo_beta_mask=shown,
        backbone_frame_mask=shown,
        distogram=pair * hot((((cb[:, None] - cb).norm(dim=-1) - 3.25) // 1.25).clamp(max=38), 39),
        unit_vector=pair * (frames[:, None] * normalize(ca - ca[:, None], dim=-1)[:, :, None]).sum(-1),
    )
    return {f"template_{k}": v[None].float() for k, v in made.items()} | {"asym_id": shown}


class Stages:
    """The stages of `self.model`, which a subclass loads."""

    def move_biases(self, model):
        # Move the layers that make each block's attention bias from `denoise` to `conditioning`.
        module, self.biases = model.diffusion_module, {}
        self.stacks = dict(
            encoder=module.atom_attn_enc.atom_transformer,
            tokens=module.diffusion_transformer,
            decoder=module.atom_attn_dec.atom_transformer,
        )
        for name, stack in self.stacks.items():
            for layer in (block.attention_pair_bias for block in stack.blocks):
                norm = (layer if name == "tokens" else stack).layer_norm_z
                self.biases.setdefault(name, []).append(torch.nn.Sequential(norm, layer.linear_z))
                layer.layer_norm_z = layer.linear_z = torch.nn.Identity()

    def trunk(self, single, pair, msa, backbone, letters, shown, **feats):
        """Run one pass, keeping the single and pair representations in float32 between layers."""
        model, mask = self.model, feats["token_mask"]
        how = dict(pair_mask=mask[:, None] * mask, inplace_safe=True)
        s_input, s, z = model.input_embedder(feats, inplace_safe=True)
        s += model.linear_s(model.layer_norm_s(single))
        z += model.linear_z(model.layer_norm_z(pair.float()))
        z += model.template_embedder(template_features(backbone, letters, shown), z, chunk_size=CHUNK, **how)
        m, msa_mask = model.msa_module_embedder(feats | {"msa": hot(msa, GAP + 1)}, s_input)
        z = model.msa_module(m, z, msa_mask.float(), chunk_size=CHUNK, **how)
        with autocast(torch.bfloat16):
            s, z = model.pairformer_stack(s, z, mask, **how)
        return s_input, s, z.half()

    def conditioning(self, feats, out):
        module, (s_input, s, z) = self.model.diffusion_module, out
        layers, z = module.diffusion_conditioning, z.float()
        positions = relpos_complex(feats, layers.max_relative_idx, layers.max_relative_chain)
        for rows, more in zip(z.split(CHUNK), positions.split(CHUNK)):
            rows[:] = layers.linear_z(layers.layer_norm_z(torch.cat([rows, more], -1)))
            for transition in layers.transition_z:
                rows += transition(rows)
        _, c, p = module.atom_attn_enc.get_atom_reps(feats, feats["ref_pos"], s, z)
        return {
            name: torch.stack([(bias(z).half() if name == "tokens" else bias(p)).movedim(-1, -3) for bias in some])
            for name, some in self.biases.items()
        } | dict(
            s=layers.linear_s(layers.layer_norm_s(torch.cat([s, s_input], -1))),
            c=c,
            token=feats["atom_to_token_index"],
            token_mask=feats["token_mask"],
            atom_mask=feats["atom_mask"],
        )

    def denoise(self, x, sigma, s, c, token, token_mask, atom_mask, **biases):
        def transformer(name, a):
            for block, bias in zip(self.stacks[name].blocks, biases[name].movedim(-3, -1)):
                a = block(a, s, bias, token_mask) if name == "tokens" else atom_block(block, a, c, bias, atom_mask)
            return a

        module, spread = self.model.diffusion_module, self.model.diffusion_module.sigma_data
        layers, encoder, decoder = module.diffusion_conditioning, module.atom_attn_enc, module.atom_attn_dec
        s = s + layers.linear_n(layers.layer_norm_n(layers.fourier_emb((sigma[None] / spread).log() / 4)))
        for transition in layers.transition_s:
            s = s + transition(s)
        scale = (sigma**2 + spread**2).rsqrt()
        # A matrix product would round the coordinates to TF32.
        q = c + (scale * x[..., None, :] * encoder.noisy_position_embedder.linear_r.weight).sum(-1)
        q = transformer("encoder", q)
        a = token_means(token_mask, token, atom_mask, encoder.linear_q(q)) + module.linear_s(module.layer_norm_s(s))
        with autocast(torch.float16):
            a = transformer("tokens", a)
        q = transformer("decoder", q + decoder.linear_q_in(module.layer_norm_a(a))[:, token])
        return (spread * scale) ** 2 * x + spread * scale * sigma * decoder.linear_q_out(decoder.layer_norm(q))

    def confidence(self, feats, out, x):
        heads, mask, (s_input, s, z) = self.model.aux_heads, feats["token_mask"], out
        with autocast(torch.bfloat16):
            s, z = heads.pairformer_embedding(
                s_input, s, z.float(), x[feats["beta"]], mask, mask[:, None] * mask, inplace_safe=True
            )
        p = heads.plddt.linear(heads.plddt.layer_norm(s)).unflatten(-1, (-1, 50))[:, 1].softmax(-1)  # For C-alphas.
        return {"plddt": (p * (torch.arange(50, device=p.device) + 0.5)).mean(-1), "close": closeness(heads.pae(z))}


class View(engines.View):
    OF_TOKENS = "residue_index restype profile deletion_mean".split()
    OF_ATOMS = "ref_mask ref_charge ref_pos ref_element ref_atom_name_chars".split()
    FIRST_ID = 1

    def features(self, feats, token, starts):
        return dict(
            ref_pos=Rotation.random(self.tokens, self.rng)[token].apply(feats["ref_pos"]).astype(np.float32),
            beta=starts + np.where(np.bincount(token) > 4, 4, 1),
            atom_to_token_index=token,
            ref_space_uid=token,
            num_atoms_per_token=np.diff(starts, append=self.A),  # The last token also counts the padding.
            token_mask=np.ones(self.tokens, np.float32),
            atom_mask=np.ones(self.atoms, np.float32),
            token_bonds=np.zeros((1, 1), np.float32),
        )

    @torch.no_grad()
    def recycle(self, passes):
        N, zeros, self.cache = self.N, functools.partial(torch.zeros, device=engines.DEVICE), None
        self.state = self.state or {"single": zeros(N, 384), "pair": zeros(N, N, 128, dtype=torch.half)}
        backbone, letters, shown = [padded(x, N) for x in self.template] if self.template else NO_TEMPLATE
        trunk = engines.graphed(self.engine.trunk) if N <= 640 else self.engine.trunk
        for _ in range(passes):
            rows, mask = self.rows(GAP)
            given = tensors(rows | dict(msa_mask=mask, backbone=backbone, letters=letters, shown=shown))
            self.out = [x.clone() for x in trunk(**self.state, **self.feats, **given)]
            self.state = {"single": self.out[1], "pair": self.out[2]}

    def distogram(self):
        logits = self.engine.model.aux_heads.distogram(self.out[2].float())
        return logits.log_softmax(-1), np.linspace(2.0, 22.0, 65)[1:-1]

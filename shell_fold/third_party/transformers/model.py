# Copyright 2026 Biohub. All rights reserved.
# Copyright 2018- The Hugging Face team. All rights reserved.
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
# Adapted from Biohub's fork of transformers 4.57.6:
#   transformers/models/esmfold2/{modeling_esmfold2,modeling_esmfold2_common}.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): ESMFold2's stages run separately on padded
# crops, token attention is float16, and unused outputs are skipped.
"""ESMFold2's forward passes for a crop."""

import functools

import numpy as np
import torch
import torch.nn.functional as F
from esm.models.esmfold2 import constants
from transformers.models.esmfold2 import modeling_esmfold2_common as common

from ... import engines
from ...engines import padded, tensors
from ..esm.features import COLUMN_MASK, LM_DROPOUT, MOST_ATOMS, atom_features, distogram_edges
from .shared import ROWS, closeness

half = functools.partial(torch.autocast, "cuda", torch.bfloat16)


def msa_profile(msa):
    return np.float32([np.bincount(column, minlength=common.NUM_RES_TYPES) / len(msa) for column in msa.T])


def language_features(shim, lm, feats):
    reads = (feats[k] for k in "input_ids asym_id residue_index mol_type token_attention_mask".split())
    with half():
        states = shim.base_z_linear(common.compute_lm_hidden_states(lm, *reads))
        return (shim.base_z_combine.softmax(0) @ states).float()


def atom_inputs(encoder, feats):
    """Return the fixed inputs of `encode_atoms`."""
    real, charge, names = (feats[k] for k in ("atom_attention_mask", "ref_charge", "ref_atom_name_chars"))
    hot = F.one_hot(feats["ref_element"], common.MAX_ATOMIC_NUMBER), F.one_hot(names, common.CHAR_VOCAB_SIZE).flatten(1)
    c = encoder.atom_norm(encoder.atom_linear(torch.column_stack([feats["ref_pos"], charge, real, *hot])))
    with half(enabled=not encoder.structure_prediction):  # Match upstream's precision.
        cos, sin = encoder.atom_transformer._build_3d_rope(feats["ref_pos"][None], feats["ref_space_uid"][None])
    lengths = torch.stack([real.sum(), (~real).sum()])  # Attention treats the padding as a separate sequence.
    return dict(c=c[None], cos=cos, sin=sin, lengths=lengths, members=feats["members"], shares=feats["shares"])


def encode_atoms(encoder, x, c, cos, sin, lengths, members, shares):
    """Return token features, then what the atom decoder reuses. `x` is scaled positions, or None."""
    q = c if x is None else c + encoder.coords_linear(F.pad(x, (0, 3)))
    samples, A = q.shape[:2]
    starts = F.pad(lengths.repeat(samples).cumsum(0), (1, 0)).int()
    window = cos, sin, torch.arange(samples * A, device=q.device), starts, A
    q = encoder.atom_transformer(q, c, window)
    return (encoder.atom_to_token_linear(q).relu()[:, members] * shares[..., None]).sum(2), q, c, window


class Stages:
    """The stages of `self.model` and its diffusion module `self.diffusion`, which a subclass loads."""

    @half()
    def positions(self, feats):
        ids = "residue_index asym_id sym_id entity_id token_index".split()
        return self.model.rel_pos(**{k: feats[k][None].long() for k in ids})[0]

    @half()
    def blocks(self, stack, feats, z):
        real = feats["token_attention_mask"].float()
        return stack(z[None], real.outer(real)[None])[0]

    def embed(self, feats):
        model, encoder = self.model, self.model.inputs_embedder.atom_attention_encoder
        atoms = encode_atoms(encoder, None, **atom_inputs(encoder, feats))[0][0]
        letters = F.one_hot(feats["res_type"], common.NUM_RES_TYPES)
        single = torch.column_stack([atoms, letters, feats["profile"], feats["deletion_mean"]])
        with half():
            pair = self.positions(feats) + (model.z_init_1(single)[:, None] + model.z_init_2(single))
            return single, pair, model.language_model.base_z_mlp(feats["language"][None])[0].bfloat16()

    @half()
    def trunk(self, feats, single, pair, language, z):
        model, (decay, gain) = self.model, self.model._discretized_dynamics()
        msa, *rest = (feats[k].T[None].contiguous().float() for k in ("msa", "has_deletion", "deletion_value", "shown"))
        msa = F.one_hot(msa.long(), common.NUM_RES_TYPES) * rest[-1][..., None]
        pair = model.msa_encoder(pair[None], single[None], msa, *rest)[0]
        pair += self.blocks(model.lm_encoder, feats, F.dropout(language, LM_DROPOUT))
        pair = F.linear(model.parcae_input_norm(pair), gain) + decay.to(z) * z
        return self.blocks(model.folding_trunk, feats, pair)

    def conditioning(self, feats, out):
        (single, pair), blocks, rows = out, self.diffusion.token_transformer.attn_blocks, []
        for z, positions in zip(pair.split(256), self.positions(feats).split(256)):  # In blocks, to save memory.
            z = self.diffusion.conditioning(1.0, single[None], None, z[None], positions[None])[1]
            rows.append(torch.cat([block.pair_bias_proj(block.pair_norm(z)).half() for block in blocks]))
        biases = torch.cat(rows, 1).movedim(-1, 1).contiguous().masked_fill_(~feats["token_attention_mask"], -6e4)
        atoms = atom_inputs(self.diffusion.atom_encoder, feats)
        return dict(single=single[None], biases=biases[:, None], token=feats["atom_to_token"][None], **atoms)

    def denoise(self, x, sigma, single, biases, token, **atoms):
        module, stack, spread = self.diffusion, self.diffusion.token_transformer, self.diffusion.sigma_data
        s, _ = module.conditioning(sigma, single, None, single, None, inference_cache={"z": None})  # Skips the pairs.
        a, *skip = encode_atoms(module.atom_encoder, x / (total := (sigma**2 + spread**2).sqrt()), **atoms)
        a = a + module.s_to_token(module.s_step_norm(s))
        for block, transition, bias in zip(stack.attn_blocks, stack.transition_blocks, biases):
            h = block.adaln(a, s)
            qkv = torch.cat([block.q_proj(h), block.kv_proj(h)], -1).half().unflatten(-1, (3, block.num_heads, -1))
            seen = F.scaled_dot_product_attention(*qkv.permute(2, 0, 3, 1, 4), bias).transpose(1, 2).flatten(2)
            a = a + block.out_gate(s).sigmoid() * block.out_proj(block.g_proj(h).sigmoid() * seen)
            a = a + transition(a, s)
        update, _ = module.atom_decoder(module.token_norm(a), *skip, token, None, len(x))
        return (spread / total) ** 2 * x + spread * sigma / total * update

    def confidence(self, feats, out, x):
        head, cb = self.model.confidence_head, x[feats["distogram_atom_idx"]]
        s, z = head.s_inputs_norm(out[0]), self.positions(feats) + head.z_norm(out[1].float())
        z += head.s_to_z(s)[:, None] + head.s_to_z_transpose(s)
        z += head.s_to_z_prod_out(head.s_to_z_prod_in1(s)[:, None] * head.s_to_z_prod_in2(s))
        z += head.dist_bin_pairwise_embed(torch.bucketize((cb[:, None] - cb).norm(dim=-1), head.boundaries))
        z += self.blocks(head.folding_trunk, feats, z.bfloat16())
        s = head.plddt_ln(head.row_attention_pooling(z[None], feats["token_attention_mask"][None]))
        plddt = common._categorical_mean(s @ head.plddt_weight[:MOST_ATOMS], 0, 1).T
        return {"plddt": (plddt * feats["shares"]).sum(1), "close": closeness(head.pae_head(head.pae_ln(z)))}


class View(engines.View):
    OF_TOKENS = "residue_index res_type token_attention_mask profile deletion_mean language".split()
    OF_ATOMS = "ref_pos ref_element ref_charge ref_atom_name_chars atom_attention_mask".split()
    FIRST_ID = 0

    def features(self, feats, token, starts):
        self.shown = padded(self.rng.random(self.tokens) >= COLUMN_MASK, self.N) | (np.c_[:ROWS] == 0)
        return atom_features(self.engine.chains, self.pieces, feats, token, starts)

    def _seed(self):
        torch.manual_seed(int(self.rng.integers(2**31)))

    @torch.no_grad()
    def recycle(self, passes):
        engine, model, self.cache, self.out = self.engine, self.engine.model, None, None
        embedded = engine.embed(self.feats)
        self._seed()
        self.state = self.state or {"pair": torch.cat([*map(model._init_pair_state, embedded[1].split(640))])}
        for _ in range(passes):
            rows, mask = self.rows(constants.MSA_GAP_TOKEN_ID)
            self._seed()
            feats = self.feats | tensors(rows | {"shown": mask & self.shown})
            self.state = {"pair": engine.trunk(feats, *embedded, self.state["pair"])}
        with half():
            z = model.parcae_readout(self.state["pair"])
        self.out = embedded[0], engine.blocks(model.parcae_coda, self.feats, z)

    def distogram(self):
        logits = self.engine.model.distogram_head(self.out[1].float() + self.out[1].transpose(0, 1))
        return logits.log_softmax(-1), distogram_edges()

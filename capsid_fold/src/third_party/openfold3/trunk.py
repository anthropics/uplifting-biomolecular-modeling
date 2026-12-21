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
#   openfold3/core/data/framework/single_datasets/inference.py
#   openfold3/core/model/feature_embedders/input_embedders.py
#   openfold3/core/model/latent/template_module.py
#   openfold3/projects/of3_all_atom/config/{dataset_config_components,model_config}.py
#   openfold3/projects/of3_all_atom/model.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): the template comes from a table and spans
# chains, a pass of OpenFold3.run_trunk can leave out the last chains, s and z stay in float32, and
# TemplateEmbedderAllAtom.forward's empty template slots are computed once.
"""OpenFold3's inputs and trunk for a window of five identical chains."""

import numpy as np
import torch
from torch.nn.functional import pad

from .template_features import features
from .template_table import GAP

ROWS = 1024  # MSA rows per trunk pass.
OPTIONS = dict(chunk_size=4, inplace_safe=True)  # OpenFold3's settings for prediction.
# A template of one masked residue, which is broadcast to every token.
NO_TEMPLATE = dict(
    restype=np.array([GAP]),
    pb=np.zeros((1, 3)),
    frames=np.eye(3)[None],
    pb_mask=np.zeros(1),
    bb_mask=np.zeros(1),
)


def query_features(data, query, tokens):
    atoms, molecules = data.get_structure_with_ref_mols(query)
    return data.create_structure_features(atoms, molecules, tokens) | data.create_msa_features(query, atoms, tokens)


def template_slot(table, device):
    """Return one slot's features, marked as a single chain so that inter-chain pairs are kept."""
    slot = {name: x[None, None].to(device) for name, x in features(table).items()}
    return slot | dict(asym_id=torch.ones(1, 1, device=device))


def embed_templates(embedder, slots, z, mask):
    """Embed the model's four template slots: the first of `slots`, and three copies of the last."""
    t = [embedder.template_pair_stack(embedder.template_pair_embedder(one, z), mask[None], **OPTIONS) for one in slots]
    return embedder.linear_t(torch.relu(torch.lerp(t[-1], t[0], 1 / 4)[0]))


def trunk(model, batch, alignment, table, passes, rng):
    """Run one trunk pass for each number of chains in `passes`, and return (s_input, s, z)."""
    s_input, s_init, z_init = model.input_embedder(batch=batch, inplace_safe=True, use_high_precision_attention=True)
    s, z = torch.zeros_like(s_init).float(), torch.zeros_like(z_init).float()
    slots = [template_slot(one, z.device) for one in (table, NO_TEMPLATE) if one]
    for chains in passes:
        n, drawn = s_init.shape[1] // 5 * chains, rng.permutation(len(alignment["msa"]))[:ROWS]
        mask, new = z.new_ones(1, n, n), n - s.shape[1]  # Chains that were not in the last pass start from zero.
        s = s_init[:, :n].float() + model.linear_s(model.layer_norm_s(pad(s, (0, 0, 0, new))))
        z = z_init[:, :n, :n].float() + model.linear_z(model.layer_norm_z(pad(z, (0, 0, 0, new, 0, new))))
        z += embed_templates(model.template_embedder, slots, z, mask)
        rows = {name: x[None, drawn, :n].to(z.device) for name, x in alignment.items()}
        m, msa_mask = model.msa_module_embedder(batch=rows, s_input=s_input[:, :n])
        z = model.msa_module(m, z, msa_mask=msa_mask.to(m.dtype), pair_mask=mask, **OPTIONS)
        s, z = model.pairformer_stack(s=s, z=z, single_mask=s.new_ones(1, n), pair_mask=mask, **OPTIONS)
    return s_input, s, z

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
#   openfold3/core/data/primitives/featurization/template.py
#   openfold3/core/model/feature_embedders/template_embedders.py
#   openfold3/core/model/latent/template_module.py
#   openfold3/core/utils/{all_atom_multimer,geometry/rotation_matrix,geometry/vector}.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): TemplateEmbedderAllAtom.forward and
# TemplatePairEmbedderAllAtom._embed_feats take one template, given as coordinates, and its pairs
# are masked by group and not by chain.
"""Single-template embedder for OpenFold3."""

import torch


def unit(v):
    return v / torch.sqrt(torch.clamp((v**2).sum(-1, keepdim=True), min=1e-12))


class TemplateEmbedder:
    """Replacement for embedder.forward built from one coordinate template.

    xyz: [residues, 4, 3] as N, CA, C, CB (CA for glycine). restype, group: [residues].
    """

    def __init__(self, embedder, xyz, restype, group):
        self.embedder, self.calls = embedder, 0
        n, ca, c, cb = xyz.unbind(1)
        e0 = unit(c - ca)
        e1 = unit((n - ca) - ((n - ca) * e0).sum(-1, keepdim=True) * e0)
        frames = torch.stack([e0, e1, torch.cross(e0, e1, dim=-1)], dim=-1)
        self.directions = unit((frames[:, None] * (ca[None] - ca[:, None])[..., None]).sum(-2))
        edges = torch.linspace(3.25, 50.75, 39, device=xyz.device, dtype=torch.float64).pow(2).float()
        # Distances below the first bin edge map to -1, the all-zero last row of `bin_rows`.
        self.bins = torch.bucketize(((cb[:, None] - cb[None]) ** 2).sum(-1), edges) - 1
        self.restype, self.mask = (
            torch.nn.functional.one_hot(restype, 32).float(),
            (group[:, None] == group[None]).float()[..., None],
        )

    def __call__(self, batch, z, pair_mask, **options):
        self.calls += 1
        pair = self.embedder.template_pair_embedder
        W = {name.removesuffix(".weight"): weight.detach().float().t() for name, weight in pair.named_parameters()}
        bin_rows = torch.nn.functional.pad(W["dgram_linear"], (0, 0, 0, 1))
        u = pair.linear_z(pair.layer_norm_z(z))[0]
        t = (self.restype @ W["aatype_linear_1"])[:, None] + (self.restype @ W["aatype_linear_2"])[None] + u.float()
        t = t + (bin_rows[self.bins] + W["pseudo_beta_mask_linear"]) * self.mask
        t = (
            t
            + (self.directions @ torch.cat([W["x_linear"], W["y_linear"], W["z_linear"]]) + W["backbone_mask_linear"])
            * self.mask
        )
        t = self.embedder.template_pair_stack(
            t.to(u.dtype)[None, None], pair_mask[..., None, :, :].to(z.dtype), **options
        )
        return self.embedder.linear_t(torch.nn.functional.relu(t[:, 0]))

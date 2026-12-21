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
#   transformers/models/esmfold2/modeling_esmfold2_common.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): DiffusionStructureHead.sample's cap on the
# noise schedule, denoiser call and superposition are separate functions. Each estimate is
# superposed onto its input (the fork does the reverse), without weights and in float64.
"""ESMFold2's noise schedule and denoiser call for capsid_window."""

import inspect

import torch
import torch.nn.functional as F

CONDITIONING = (
    "ref_pos", "ref_charge", "ref_mask", "ref_element", "ref_atom_name_chars", "ref_space_uid", "tok_idx", "s_inputs",
    "s_trunk", "z_trunk", "relative_position_encoding", "asym_id", "residue_index", "entity_id", "token_index",
    "sym_id", "token_attention_mask",
)


def superpose(mobile, target):
    mobile, target = mobile.double(), target.double()
    mobile, centre = mobile - mobile.mean(1)[:, None], target.mean(1)[:, None]
    U, _, Vh = torch.linalg.svd(torch.einsum("bni,bnj->bij", mobile, target - centre).cpu())
    d = torch.sign(torch.linalg.det(Vh.mT @ U.mT))
    R = Vh.mT @ torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], dim=-1)) @ U.mT
    return (mobile @ R.to(mobile.device).mT + centre).float()


def denoiser(head, given, padding):
    arguments = dict(
        {name: given[name] for name in CONDITIONING}, inference_cache={}, return_token_repr=True, return_atom_repr=False
    )

    def denoise(x, t):
        out = head.diffusion_module(
            x_noisy=F.pad(x, padding), t_hat=x.new_full((len(x),), float(t)), num_diffusion_samples=len(x), **arguments
        )
        # Unlike upstream, superpose the denoised estimate onto the input so all windows share one frame.
        return superpose(out["x_denoised"][:, : x.shape[1]], x)

    return denoise


def noise_schedule(head, num_sampling_steps, given):
    highest = inspect.signature(type(head).sample).parameters["max_inference_sigma"].default
    schedule = head.inference_noise_schedule(num_sampling_steps, given["s_inputs"].device)
    return F.pad(schedule[schedule <= highest], (1, 0), value=highest)

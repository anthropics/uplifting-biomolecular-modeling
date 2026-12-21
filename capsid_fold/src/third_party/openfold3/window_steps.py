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
# Adapted from OpenFold3 0.4.1 and 0.5.0:
#   openfold3/core/model/structure/diffusion_module.py
#   openfold3/core/model/structure/augmentation.py (0.5.0 only)
#
# Modified by Anthropic PBC (last changed 2026-12-12): SampleDiffusion is split into functions, the
# denoiser is called on windows of chains instead of once on the whole state, and the random draws
# come from a private generator.
"""Sampler steps for capsid_window."""

import torch


def randn(generator, *shape):
    return torch.randn(shape, generator=generator, device=generator.device, dtype=torch.float32)


def random_rotations(generator, n):
    q = randn(generator, n, 4)
    w, x, y, z = (q / torch.linalg.norm(q, dim=-1, keepdim=True)).unbind(-1)
    R = torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ],
        dim=-1,
    )
    return R.reshape(n, 3, 3)


def random_poses(generator, n):
    return random_rotations(generator, n), randn(generator, n, 1, 3)


def denoise_posed(denoise, x, noisy, t, chains, R, shift):
    """Denoise windows in the given poses, centered on the pre-noise coordinates `x` as in OpenFold3's sampler."""
    centre = x[chains].flatten(1, 2).mean(dim=1)[:, None]
    estimate = denoise((noisy[chains].flatten(1, 2) - centre) @ R.transpose(-1, -2) + shift, t)
    return (estimate - shift) @ R + centre


def initial_noise(generator, shape, schedule):
    return schedule[0] * randn(generator, *shape)


def add_noise(generator, x, level, next_level, constants):
    """Return the noisy coordinates and their noise level."""
    gamma = constants["gamma_0"] if next_level > constants["gamma_min"] else 0
    t = level * (gamma + 1)
    noise = randn(generator, *x.shape)
    noisy = x + constants["noise_scale"] * torch.sqrt(t**2 - level**2) * noise
    return noisy, t


def take_step(noisy, estimate, t, next_level, constants):
    slope = (noisy - estimate) / t
    return noisy + constants["step_scale"] * (next_level - t) * slope


def denoiser(sample_diffusion, batch, conditioning):
    def denoise(x, t):
        return sample_diffusion.diffusion_module(
            batch=batch,
            xl_noisy=x[None],
            token_mask=batch["token_mask"],
            atom_mask=batch["atom_mask"],
            t=t,
            **conditioning,
        )[0]

    return denoise

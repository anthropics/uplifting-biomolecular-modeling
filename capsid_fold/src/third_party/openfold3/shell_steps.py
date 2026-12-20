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
#   openfold3/core/model/structure/diffusion_module.py
#   openfold3/projects/of3_all_atom/config/model_config.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): the noise schedule is in NumPy,
# SampleDiffusion is split into functions, the denoiser is called on windows of chains, and the
# random draws come from a private generator.
"""Noise schedule and sampler steps for shells/shell_sampler.py."""

import numpy as np
import torch

GAMMA_0, GAMMA_MIN, NOISE_SCALE, STEP_SCALE = 0.8, 1.0, 1.003, 1.5  # Sampler constants as in OpenFold3.


def noise_schedule(n_steps=200, sigma_data=16.0, s_max=160.0, s_min=4e-4, p=7.0):
    t = np.arange(0, n_steps + 1) / n_steps
    return sigma_data * (s_max ** (1 / p) + t * (s_min ** (1 / p) - s_max ** (1 / p))) ** p


def random_rotations(n, gen):
    q = torch.randn(n, 4, generator=gen, device=gen.device)
    w, x, y, z = (q / q.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ],
        -1,
    ).reshape(n, 3, 3)


def denoise_posed(denoise, window, t, gen):
    """Center, rotate and shift the windows, denoise them, and move the estimates back."""
    centre = window.mean(1, keepdim=True)
    R, shift = (
        random_rotations(len(window), gen),
        torch.randn(len(window), 1, 3, generator=gen, device=gen.device),
    )
    return (denoise((window - centre) @ R.transpose(-1, -2) + shift, t) - shift) @ R + centre


def add_noise(x, noise, sigma, sigma_next):
    """Return the noisy coordinates and their noise level."""
    gamma = GAMMA_0 if float(sigma_next) > GAMMA_MIN else 0.0
    t = sigma * (gamma + 1)
    noisy = [v + NOISE_SCALE * torch.sqrt(t**2 - sigma**2) * d for v, d in zip(x, noise)]
    return noisy, t


def take_step(noisy, estimate, t, sigma_next):
    return [a + STEP_SCALE * (sigma_next - t) * (a - b) / t for a, b in zip(noisy, estimate)]

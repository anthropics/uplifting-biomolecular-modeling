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
# Modified by Anthropic PBC (last changed 2026-12-12): the noise schedule and SampleDiffusion are
# rewritten as NumPy functions, the schedule runs between any two levels, and the denoiser is called
# on windows of chains.
"""Noise schedule and sampler steps for capsid_fast."""

import numpy as np

HIGHEST, LOWEST = 2560, 0.0064  # Ends of OpenFold3's noise schedule, in Angstrom.


def levels(steps, high, low):
    return np.linspace(high ** (1 / 7), low ** (1 / 7), steps + 1, dtype=np.float32) ** 7


def add_noise(x, sigma, after, rng):
    """Return the noisy coordinates and their noise level."""
    raised = sigma * (1.8 if after > 1 else 1)
    noisy = x + 1.003 * np.sqrt(raised**2 - sigma**2) * rng.standard_normal(x.shape, np.float32)
    return noisy, raised


def denoise_posed(denoise, x, noisy, raised, members, turn, rng):
    """Center, rotate and shift the windows, denoise them, and move the estimates back."""
    there = turn.swapaxes(-1, -2)
    shift = rng.standard_normal((3, 1), np.float32) - (there @ x.mean(2, keepdims=True)[members]).mean(1, keepdims=True)
    return turn @ (denoise(there @ noisy[members] + shift, raised) - shift)


def take_step(noisy, estimate, raised, after):
    return noisy + 1.5 * (after - raised) / raised * (noisy - estimate)

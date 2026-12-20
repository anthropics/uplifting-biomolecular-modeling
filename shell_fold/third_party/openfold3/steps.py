# Copyright 2026 AlQuraishi Laboratory
# Copyright 2026 Advanced Micro Devices, Inc.
# Copyright 2021 DeepMind Technologies Limited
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
# Adapted from OpenFold3 0.4.1 (see LICENSE):
#   openfold3/core/model/structure/diffusion_module.py
#   openfold3/projects/of3_all_atom/config/model_config.py
# Adapted from Biohub's fork of transformers 4.57.6 (see ../transformers/LICENSE):
#   transformers/models/esmfold2/modeling_esmfold2_common.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): the schedule and steps are NumPy functions on
# crops, and the schedule runs between any two levels. The noise_scale factor and the random
# translation are left out. Each estimate is superposed onto its input (the fork does the reverse).
"""Noise schedule and steps of both models' sampler, which is AlphaFold 3's."""

import numpy as np
from scipy.spatial.transform import Rotation

STEP_SCALE = 1.5


def levels(steps, high=256.0, low=0.5, power=7.0):
    return np.linspace(high ** (1 / power), low ** (1 / power), steps + 1) ** power


def denoise(views, xs, sigma, rng):
    """Return network estimates, each superposed onto its input."""
    from ...sampler import HELD, moved, superpose  # Not at the top, since sampler.py imports this file.

    asked = []
    for view, x in zip(views, xs):
        asked.append(view.denoise(moved(x - x.mean(1, keepdims=True), Rotation.random(len(x), rng).as_matrix()), sigma))
        if view not in views[:HELD]:
            view.cache = None
    ys = (np.ascontiguousarray(y[:, : x.shape[1]].mT, x.dtype).mT for x, y in zip(xs, asked))
    return [moved(y, *superpose(y, x)) for x, y in zip(xs, ys)]


def noise(samples, atoms, rng):
    return rng.standard_normal((samples, 3, atoms), np.float32).mT


def add_noise(xs, sigma, after, rng):
    """Return the noisy coordinates and their noise level."""
    raised = sigma * (1.8 if after > 1 else 1)
    xs = [x + np.sqrt(raised**2 - sigma**2) * noise(*x.shape[:2], rng) for x in xs]
    return xs, raised


def displacement(x, y, sigma, after, scale=STEP_SCALE):
    """Return the change in x over one step, given its denoised estimate y."""
    return scale * (after - sigma) / sigma * (x - y)

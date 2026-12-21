# Copyright 2026 AlQuraishi Laboratory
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
#   openfold3/core/metrics/sample_ranking.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): the thresholds of compute_has_clash are
# applied with a k-d tree, and the clashing chains are counted.
"""Count clashing chains by AlphaFold 3's rule, as OpenFold3 applies it."""

import numpy as np
from scipy.spatial import cKDTree


def flagged_chains(y):
    atoms = [x[np.isfinite(x[..., 0])] for x in y]
    count = np.array([len(a) for a in atoms])
    owner, atoms = np.r_[np.repeat(np.arange(len(y)), count), -1], np.concatenate(atoms)
    other = owner[cKDTree(atoms).query(atoms, k=6, distance_upper_bound=1.1)[1]]
    i, k = np.nonzero(other > owner[:-1, None])
    pair, n = np.unique(owner[i] * len(y) + other[i, k], return_counts=True)
    pair = np.c_[pair // len(y), pair % len(y)]
    return len(np.unique(pair[(n > 100) | (n > count[pair].min(1) / 2)]))

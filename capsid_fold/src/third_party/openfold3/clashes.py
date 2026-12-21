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

import itertools


def flagged_chains(chains):
    pairs = [
        (a, b)
        for a, b in itertools.combinations(chains, 2)
        if a.tree.count_neighbors(b.tree, 1.1) > min(100, a.tree.n / 2, b.tree.n / 2)
    ]
    return len({chain for pair in pairs for chain in pair})

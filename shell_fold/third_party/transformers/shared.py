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
# Copyright 2026 Chan Zuckerberg Biohub, Inc.
#
# The parts from esm are licensed under the MIT License, whose text is in ../esm/LICENSE.md.
#
# Adapted from Biohub's fork of transformers 4.57.6 (see LICENSE), except chain_ids:
#   transformers/models/esmfold2/{modeling_esmfold2,modeling_esmfold2_common}.py
# Adapted from OpenFold3 0.4.1 (see ../openfold3/LICENSE), except crop_profile:
#   openfold3/core/data/pipelines/featurization/structure.py
#   openfold3/core/data/primitives/featurization/{msa,structure}.py
#   openfold3/core/metrics/confidence.py
#   openfold3/core/model/feature_embedders/input_embedders.py
#   openfold3/projects/of3_all_atom/config/model_config.py
# Adapted from esm 3.3.0 (see ../esm/LICENSE.md), in chain_ids and draw_rows:
#   esm/models/esmfold2/{paired_msa,prepare_input}.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): the chain numbers, MSA rows and profile are
# computed in NumPy for a crop, rows are drawn for each entity without pairing, and closeness is the
# pTM term for each pair, with d0 fixed at 5.
"""Chain numbers, MSA rows and aligned errors, for both models."""

import numpy as np
import torch

ROWS = 1024  # MSA rows per pass.


def chain_ids(pieces, first):
    entities = [e for e, _ in pieces]
    ids = {
        "asym_id": range(len(pieces)),
        "entity_id": entities,
        "sym_id": [entities[:i].count(e) for i, e in enumerate(entities)],
    }
    return {k: np.repeat(np.int32(v) + first, [len(kept) for _, kept in pieces]) for k, v in ids.items()}


def crop_profile(whole, pieces, classes):
    letters = np.eye(classes, dtype=np.float32)
    return np.concatenate([letters[whole[e]["msa"][:, kept]].mean(0) for e, kept in pieces])


def draw_rows(whole, pieces, gap, rng):
    """Return MSA rows for one pass, and which of them are not padding."""
    drawn = {e: np.r_[0, 1 + rng.permutation(len(whole[e]["msa"]) - 1)[: ROWS - 1]] for e in dict(pieces)}
    part = lambda k, e, kept: np.pad(
        whole[e][k][drawn[e]][:, kept], [(0, ROWS - len(drawn[e])), (0, 0)], constant_values=gap * (k == "msa")
    )
    rows = {k: np.hstack([part(k, *piece) for piece in pieces]) for k in ("msa", "has_deletion", "deletion_value")}
    return rows, np.arange(ROWS) < max(map(len, drawn.values()))


def closeness(logits: torch.Tensor) -> torch.Tensor:
    """Return E[1 / (1 + (e / 5)^2)] over the predicted aligned error e in Angstroms."""
    e = (torch.arange(logits.shape[-1], device=logits.device) + 0.5) * 32.0 / logits.shape[-1]
    return (logits.float().softmax(-1) / (1 + (e / 5) ** 2)).sum(-1)

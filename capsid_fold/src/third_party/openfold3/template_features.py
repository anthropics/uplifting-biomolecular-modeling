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
# Adapted from OpenFold3 0.4.1 and 0.5.0:
#   openfold3/core/data/{pipelines,primitives}/featurization/template.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): there is one template, given as a table, and
# its inter-chain pairs are kept.
"""Turn a template table into OpenFold3's features."""

import numpy as np
import torch

from .template_table import ALPHABET

MIN_BIN, MAX_BIN, N_BINS = 3.25, 50.75, 39  # Distance bins of OpenFold3's templates.


def features(table):
    from openfold3.core.data.primitives.featurization.template import (
        create_template_distogram,
        create_template_unit_vector,
    )

    pb, frames = (table[name][None].astype(np.float64) for name in ("pb", "frames"))
    pb_mask, bb_mask = (torch.from_numpy(table[name][None]).float() for name in ("pb_mask", "bb_mask"))
    all_pairs = torch.tensor(True)
    return dict(
        template_restype=torch.nn.functional.one_hot(torch.from_numpy(table["restype"]), len(ALPHABET)),
        template_pseudo_beta_mask=pb_mask[0],
        template_backbone_frame_mask=bb_mask[0],
        template_distogram=create_template_distogram(pb, pb_mask, all_pairs, MIN_BIN, MAX_BIN, N_BINS)[0],
        template_unit_vector=create_template_unit_vector(frames, bb_mask, all_pairs)[0],
    )

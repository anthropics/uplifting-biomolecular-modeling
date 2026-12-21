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
#   openfold3/core/data/resources/residues.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): there is one template, which is filled from
# identical chains and their alignment to the sequence.
"""Residue types and atoms of a template."""

import numpy as np

# Follows the order of openfold3 STANDARD_RESIDUES_WITH_GAP_3.
ALPHABET = [
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER",
    "THR", "TRP", "TYR", "VAL", "UNK", "A", "G", "C", "U", "N", "DA", "DG", "DC", "DT", "DN", "GAP",
]
GAP = ALPHABET.index("GAP")


def template_table(chains, sequence, pairs):
    n = len(chains) * len(sequence)
    restype, pb, frames = (
        np.full(n, GAP, np.int64),
        np.full((n, 3), np.nan, np.float32),
        np.full((n, 3, 3), np.nan, np.float32),
    )
    for c, residues in enumerate(chains):
        for i, j in pairs:
            token, name, atoms = c * len(sequence) + i, residues[j]["name"], residues[j]["atoms"]
            restype[token] = ALPHABET.index(name)
            pb[token] = atoms["CA" if name == "GLY" else "CB"]
            frames[token] = atoms["N"], atoms["CA"], atoms["C"]
    return dict(pb=pb, frames=frames, pb_mask=restype != GAP, bb_mask=restype != GAP, restype=restype)

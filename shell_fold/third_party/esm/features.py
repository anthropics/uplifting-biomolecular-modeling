# Copyright 2026 Chan Zuckerberg Biohub, Inc.
#
# Licensed under the MIT License, whose text is in LICENSE.md.
#
# Adapted from esm 3.3.0:
#   esm/models/esmfold2/{paired_msa,prepare_input,processor}.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): the code is rewritten in NumPy, the MSA
# features are computed for one protein without pairing, and the atom indices are computed for a
# crop.
"""ESMFold2's default settings, MSA features, atom indices and distance bins."""

import numpy as np
from esm.models.esmfold2 import paired_msa
from esm.utils.msa import MSA

COLUMN_MASK, LM_DROPOUT, MOST_ROWS, MOST_ATOMS = 0.1, 0.3, 16384, 14


def msa_features(rows):
    letters = paired_msa.protein_letter_to_res_type()
    msa, deletions = paired_msa.msa_to_res_type_and_deletions(MSA.from_sequences(rows[:MOST_ROWS]), letters)
    values = np.pi / 2 * np.arctan(deletions / 3)
    return dict(
        msa=np.int8(msa),
        has_deletion=deletions > 0,
        deletion_value=values,
        deletion_mean=values.mean(0),
    )


def atom_features(chains, pieces, feats, token, starts):
    # Atom attention reads `ref_space_uid` as positions, so keep the gaps left by cropping.
    before = np.cumsum([0] + [len(chains[e].sequence) for e, _ in pieces])
    counts, place = np.bincount(token)[:, None], np.arange(MOST_ATOMS)
    return dict(
        distogram_atom_idx=starts + np.where(counts[:, 0] > 4, 4, 1),  # CB, or glycine's CA.
        atom_to_token=np.int64(token),
        ref_space_uid=(feats["residue_index"] + before[feats["asym_id"]])[token],
        members=starts[:, None] + place % counts,  # Each token's atoms, and their shares of its mean.
        shares=np.float32((place < counts) / counts),
    )


def distogram_edges():
    return np.linspace(2.0, 22.0, 65)[1:-1]

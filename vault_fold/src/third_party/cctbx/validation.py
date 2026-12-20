# cctbx Copyright (c) 2006, The Regents of the University of
# California, through Lawrence Berkeley National Laboratory (subject to
# receipt of any required approvals from the U.S. Dept. of Energy).  All
# rights reserved.
#
# Licensed under the BSD-3-Clause-LBNL license: see LICENSE_2_0.txt and COPYRIGHT_2_0.txt.
#
# Adapted from MolProbity's checks in cctbx:
#   mmtbx/validation/{cbetadev,ramalyze}.py
#
# Modified by Anthropic PBC (last changed 2026-12-12): only the ideal CB and the Ramachandran
# classes and cutoffs are kept, rewritten in NumPy for a whole chain of L-amino acids.
"""Ideal CB positions, and Ramachandran classes and cutoffs."""

import numpy as np

from vault_shell.structure import unit

# CB geometry from Lovell et al., 2003: `(CA-CB, C-CA-CB, N-C-CA-CB, N-CA-CB, C-N-CA-CB)`.
CB = {
    "any": (1.530, 110.1, 122.8, 110.5, -122.6),
    "ALA": (1.536, 110.1, 122.9, 110.6, -122.6),
    "PRO": (1.530, 112.2, 115.1, 103.0, -120.7),
    **dict.fromkeys(["ILE", "THR", "VAL"], (1.540, 109.1, 123.4, 111.5, -122.0)),
}
# Ramachandran grids and the value below which a residue is an outlier.
# These are the Top8000 Ramachandran grids.
RAMACHANDRAN = {
    "general-noGPIVpreP": 0.0005,
    "gly-sym": 0.001,
    "cispro": 0.002,
    "transpro": 0.001,
    "prepro-noGP": 0.001,
    "ileval-nopreP": 0.001,
}


def place(a, b, c, length, angle, torsion):
    """Place d given length c-d, angle b-c-d and torsion a-b-c-d in degrees."""
    along = unit(c - b)
    normal = unit(np.cross(b - a, along))
    angle, torsion = np.radians(angle), np.radians(torsion)
    return c + length * (
        -np.cos(angle) * along + np.sin(angle) * (np.cos(torsion) * np.cross(normal, along) + np.sin(torsion) * normal)
    )


def ideal_cb(chain, xyz):
    n, ca, c = chain.backbone(xyz, "N CA C")
    length, *angles = np.array([CB.get(residue, CB["any"]) for residue in chain.residue]).T[:, :, None]
    return ca + length * unit((place(n, c, ca, length, *angles[:2]) + place(c, n, ca, length, *angles[2:])) / 2 - ca)


def grid_of(chain, cis):
    proline = chain.residue == "PRO"
    kinds = [chain.residue == "GLY", cis, proline, np.r_[proline[1:], False], np.isin(chain.residue, ["ILE", "VAL"])]
    return np.select(kinds, [1, 2, 3, 4, 5])

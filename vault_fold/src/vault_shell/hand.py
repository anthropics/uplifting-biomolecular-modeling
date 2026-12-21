# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Compare a predicted ring's handedness with the human vault's."""

from pathlib import Path

import numpy as np

from third_party.tmalign.align import align

from .pairs import span
from .structure import dihedral, read_chains, unit

REFERENCE = read_chains(Path(__file__).resolve().parents[2] / "data" / "11JB_ca.cif")["A"]
HUMAN_NUMBER, HUMAN = REFERENCE.number, REFERENCE.xyz
HUMAN_WALL_END, HUMAN_CAP = 519, (647, 802)
WINDOW = 110


def helical(x):
    """Mark residues centered in a five-residue window with helical C-alpha spacing."""
    found = np.ones(len(x) - 4, bool)
    for a, b, ideal in ((0, 2, 5.45), (1, 3, 5.45), (2, 4, 5.45), (0, 3, 5.18), (1, 4, 5.18), (0, 4, 6.37)):
        found &= np.abs(np.linalg.norm(x[a : len(x) - 4 + a] - x[b : len(x) - 4 + b], axis=1) - ideal) < 1.0
    return np.pad(found, 2)


def cap_twist(cap):
    """Return the cap helix's winding sense about z: 1, -1, or 0."""
    azimuth, height = (
        values[-18:].mean() - values[:18].mean() for values in (np.unwrap(np.arctan2(cap[:, 1], cap[:, 0])), cap[:, 2])
    )
    return np.sign(azimuth * height) if abs(np.degrees(azimuth)) >= 10 and abs(height) >= 10 else 0


def local_axes(points):
    radial = unit(points.mean(0) * [1, 1, 0])
    return np.array([radial, np.cross([0, 0, 1], radial), [0, 0, 1]])


def hand(x, number, regions):
    """Classify the handedness of an upper-half chain relative to the human vault."""
    helix = helical(x)
    turns = dihedral(x[:-3], x[1:-2], x[2:-1], x[3:])[helix[1:-2] & helix[2:-1]]
    mirror_votes, cosines = 0, []
    for start in sorted({*range(0, len(x) - WINDOW, WINDOW // 2), max(0, len(x) - WINDOW)}):
        window = x[start : start + WINDOW]
        tm, rotation, i, j = align(window, HUMAN)
        gain = align(window, HUMAN * [1, 1, -1])[0] - tm
        mirror_votes += np.sign(gain) * (abs(gain) > 0.05)
        if tm >= 0.5 and np.median(HUMAN_NUMBER[j]) < HUMAN_CAP[0]:
            cosines.append(np.diag(local_axes(window[i]) @ rotation @ local_axes(HUMAN[j]).T))
    if np.sign(turns).sum() < 0 or mirror_votes > 0:
        return "opposite"
    if len(cosines) < 3:
        return "undecided"
    radial, tangential, axial = np.median(cosines, axis=0)
    if tangential < -0.5 and radial < 0.5 and axial > -0.5:
        return "opposite"
    twist = cap_twist(x[span(number, regions.cap_start, regions.last)]) * cap_twist(
        HUMAN[span(HUMAN_NUMBER, *HUMAN_CAP)]
    )
    if min(radial, tangential, axial) > 0.5 and twist:
        return "same" if twist > 0 else "cap opposite"
    return "undecided"

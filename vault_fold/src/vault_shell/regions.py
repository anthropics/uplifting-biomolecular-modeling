# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Find a vault protein's wall, shoulder and cap helix in its predictions."""

from typing import NamedTuple

import numpy as np
from scipy.spatial.distance import cdist

from third_party.tmalign.align import align

from .hand import HUMAN, HUMAN_CAP, HUMAN_NUMBER, HUMAN_WALL_END, helical
from .pairs import span, spread
from .structure import rmsd, superposed


class Regions(NamedTuple):
    """Residue numbers bounding the wall, shoulder and cap."""

    first: int
    wall_end: int
    cap_start: int
    last: int


def find(chains, number):
    """Return the regions of C-alpha traces [chains, residues, 3]."""
    shoulder = span(HUMAN_NUMBER, HUMAN_WALL_END + 1, HUMAN_CAP[0] + 13)
    tm, _, i, j = max((align(HUMAN[shoulder], x) for x in spread(chains, 3)), key=lambda found: found[0])
    if tm < 0.5:
        raise ValueError("no part of this chain resembles the human vault's shoulder")

    def counterpart(residue):
        offsets = residue - HUMAN_NUMBER[shoulder][i]
        return int((number[j] + offsets)[np.argmin(np.abs(offsets))])

    wall_end, cap_start = counterpart(HUMAN_WALL_END + 1) - 1, counterpart(HUMAN_CAP[0])
    # Ignore breaks in the cap helix unless nearly all chains share them and no later helix ends at
    # the human cap's length.
    helix = np.mean([helical(x) for x in chains], axis=0)
    stop = number[(number > cap_start + 10) & (helix < 0.06)].min(initial=number[-1])
    ends = number[(np.convolve(helix >= 0.5, np.ones(15))[: len(number)] == 15) & (np.roll(helix, -1) < 0.5)] + 1
    last = ends[(ends <= stop) | (np.abs(ends - cap_start - np.diff(HUMAN_CAP)) <= 3)].max(initial=0)
    contacts = sum(np.triu(cdist(x, x) < 8, 8).astype(int) for x in spread(chains, 100)) >= 0.9 * min(len(chains), 100)
    return Regions(int(number[max(np.argmax(contacts.any(1)) - 1, 0)]), wall_end, cap_start, int(last))


def starts_with_rim(x):
    """Return whether an upright trace's lowest residue, and four on each side, match the human vault."""
    _, _, i, j = align(x[:50], HUMAN)  # Align only one repeat's length, since a truncated repeat can tilt.
    loop = np.abs(i - x[:, 2].argmin()) <= 4
    return loop.sum() == 9 and rmsd(superposed(x[i[loop]], HUMAN[j[loop]]), HUMAN[j[loop]]) < 1.5

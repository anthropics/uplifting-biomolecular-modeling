# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Pack copies of a tile (a predicted pair of dimers) into an icosahedral shell."""

import itertools

import numpy as np
from scipy.spatial import cKDTree

from .common import (
    AXES2,
    AXES5,
    FLIP,
    G,
    NoAnswer,
    Prediction,
    Z,
    angle_of,
    contacts,
    frame,
    half_turn_axis,
    kabsch,
    medoid,
    move,
    place,
    rotation,
)

PREDICTIONS = [Prediction((4,), range(4301, 4311))]
AXIS = AXES2[0]
AXIS_FRAME = frame(AXIS, AXES5[0])  # The frame's x axis points toward a neighboring five-fold axis.
OTHER_TILES = np.array([g for g in G if not np.allclose(g @ AXIS, AXIS, atol=1e-6)])
TOUCH = 3.8  # C-alpha distance at which two tiles touch


def two_dimers(chains):
    """Order the chains as dimers (a, b) and (a2, b2) related by a half turn."""

    def touch(i, j):
        return contacts(chains[i].ca, chains[j].ca)

    def turn(i, j):
        return angle_of(
            kabsch(np.concatenate([chains[a].ca, chains[b].ca]), np.concatenate([chains[i].ca, chains[j].ca]))[0]
        )

    _, a, b = max((touch(i, j), i, j) for i, j in itertools.combinations(range(4), 2))
    angle, a2, b2 = max((turn(i, j), i, j) for i, j in itertools.permutations(set(range(4)) - {a, b}))
    if touch(a2, b2) < 100 or sum(touch(i, j) for i in (a, b) for j in (a2, b2)) < 10 or angle < 175.0:
        raise NoAnswer("the best sample does not show two dimers in contact with two-fold symmetry")
    return [chains[i] for i in ((a, b, a2, b2) if touch(b, b2) >= touch(a, a2) else (b, a, b2, a2))]


def symmetric_dimer(a, b, a2, b2):
    first, second = np.concatenate([a, b]), np.concatenate([a2, b2])
    centre = (0.5 * (first + second)).mean(0)
    axes = frame(half_turn_axis(0.5 * (kabsch(first, second)[0] + kabsch(second, first)[0])), a.mean(0) - centre)
    dimer = 0.5 * ((first - centre) @ axes.T + (second - centre) @ axes.T * [-1.0, -1.0, 1.0])
    own_axis = half_turn_axis(kabsch(dimer, np.roll(dimer, len(a), axis=0))[0])
    if own_axis[2] * (own_axis[:2] @ dimer.mean(0)[:2]) < 0:  # Flip so that the tile's convex side faces +z.
        dimer = dimer @ FLIP
    return dimer @ frame(Z, dimer[: len(a)].mean(0)).T


def pose(turn, height):
    return AXIS_FRAME.T @ rotation(Z, turn), height * AXIS


def contact_height(dimer, turn, highest, lowest, step):
    """Lower the tiles and return the last height before any two touch."""
    reach, height = 2 * np.linalg.norm(dimer - dimer.mean(0), axis=1).max() + TOUCH, highest
    while height >= lowest:
        ca = move(dimer, pose(turn, height))
        near = OTHER_TILES[np.linalg.norm(OTHER_TILES @ ca.mean(0) - ca.mean(0), axis=1) <= reach]
        tree = cKDTree(ca)
        if any(tree.count_neighbors(cKDTree(ca @ g.T), TOUCH) for g in near):
            break
        height -= step
    return height + step


def densest_packing(dimer):
    """Return (angle, height) for the middle of the range of angles that pack most tightly."""
    radius, turns = np.linalg.norm(dimer[:, :2], axis=1).max(), np.arange(180.0)
    coarse = np.array([contact_height(dimer, turn, 4.0 * radius, 0.6 * radius, 1.0) for turn in turns])
    nearby = turns[coarse.argmin()] + np.arange(-20.0, 20.01, 0.5)
    fine = np.array([contact_height(dimer, turn, coarse.min() + 25.0, coarse.min() - 5.0, 0.25) for turn in nearby])
    if coarse[np.abs((turns - turns[coarse.argmin()] + 90) % 180 - 90) > 20].min() < fine.min() + 5.0:
        raise NoAnswer("the packing is ambiguous, because several orientations are about equally dense")
    first = last = fine.argmin()
    while first > 0 and fine[first - 1] <= fine.min() + 3.0:
        first -= 1
    while last + 1 < len(fine) and fine[last + 1] <= fine.min() + 3.0:
        last += 1
    return nearby[(first + last) // 2], fine[(first + last) // 2]


def find(samples):
    best = max(samples, key=lambda sample: sample.ranking)
    if best.ranking < 0.6:
        raise NoAnswer("no sample has a ranking score of 0.6 or more")
    chains = two_dimers(best.chains)
    dimer = symmetric_dimer(*(chain.ca for chain in chains))
    typical = medoid(chains)
    return [place(typical, kabsch(typical.ca, ca)) for ca in np.split(move(dimer, pose(*densest_packing(dimer))), 2)]

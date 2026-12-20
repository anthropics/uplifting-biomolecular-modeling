# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Select usable two-chain predictions and pool their geometry into restraints.

Pairs are C-alpha coordinates [pairs, 2, residues, 3].
"""

from typing import NamedTuple

import numpy as np
from scipy.spatial.distance import cdist

from .structure import rmsd, superposed, unit

CUTOFF = 14.0  # Longest distance that can become a restraint.
CONTACT = 3.5  # Distance at which two C-alphas touch.
CAP_GAP = (8.0, 11.5)  # Bounds on the distance between the two cap helix axes near their ends.
PACKING_STEP = 4


class Selection(NamedTuple):
    pairs: np.ndarray
    side_by_side: np.ndarray
    chains: np.ndarray
    usable: np.ndarray


class Restraints(NamedTuple):
    within: tuple
    between: tuple
    chirality: list
    packing: tuple


def span(number, first, last):
    return (number >= first) & (number <= last)


def spread(items, count):
    return items[np.linspace(0, len(items) - 1, min(count, len(items))).round().astype(int)]


def volume(a, b, c):
    return np.einsum("ij,ij->i", np.cross(a, b), c)


def wall_direction(chain, number, regions):
    bottom, top = (
        span(number, regions.first, regions.first + 90),
        span(number, regions.wall_end - 116, regions.wall_end),
    )
    return unit(chain[..., top, :].mean(-2) - chain[..., bottom, :].mean(-2))


def side_by_side(pairs, number, regions):
    wall, up = span(number, regions.first, regions.wall_end), wall_direction(pairs, number, regions)
    spacing = np.median(np.linalg.norm(pairs[:, 0, wall] - pairs[:, 1, wall], axis=-1), axis=1)
    return ((up[:, 0] * up[:, 1]).sum(-1) > 0.9) & (spacing > 20) & (spacing < 34)


def same_order(pairs, good, number, regions):
    """Swap chains to match the most typical good pair."""
    wall, tip = span(number, regions.first, regions.wall_end), span(number, regions.last - 15, regions.last)
    walls = pairs[:, :, wall]
    spacing = np.linalg.norm(walls[good, 0] - walls[good, 1], axis=-1)
    typical = walls[good][np.argmin(np.abs(spacing - np.median(spacing, axis=0)).sum(1))]
    swap = np.array(
        [rmsd(superposed(w, typical), typical) > rmsd(superposed(w[::-1], typical), typical) for w in walls]
    )
    pairs = np.where(swap[:, None, None, None], pairs[:, ::-1], pairs)
    # Cap gaps depend on which chain is first, so also fix the overall chain order.
    centres, tips = pairs[good][:, :, wall].mean(2), pairs[good][:, :, tip].mean(2)
    across = np.cross(wall_direction(pairs[good], number, regions), centres[:, 1:] - centres[:, :1])
    return pairs if np.sign((across * (centres - tips)).sum(-1)).sum() >= 0 else pairs[:, ::-1]


def select(pairs, number, regions, min_cap_gap=CAP_GAP[0]):
    good = side_by_side(pairs, number, regions)
    if good.any():
        pairs = same_order(pairs, good, number, regions)
    cap = np.flatnonzero(span(number, regions.cap_start + 3, regions.last - 3))
    axes = np.stack([pairs[:, :, i - 3 : i + 4].mean(2) for i in cap], axis=2)
    straightness = np.linalg.norm(axes[:, :, -1] - axes[:, :, 0], axis=-1) / np.linalg.norm(
        np.diff(axes, axis=2), axis=-1
    ).sum(-1)
    chains = (straightness > 0.8) & good[:, None]
    gaps = np.array([cdist(second, first).min(1) for first, second in axes])
    closest, median = (
        gaps[:, number[cap] >= regions.last - 50].min(1),
        np.median(gaps[:, number[cap] >= regions.last - 30], axis=1),
    )
    return Selection(pairs, good, chains, chains.all(1) & (closest >= min_cap_gap) & (median <= CAP_GAP[1]))


def distances(first, second, one_chain):
    close = sum((cdist(a, b) <= CUTOFF).astype(int) for a, b in zip(first, second)) >= 0.5 * len(first)
    i, j = np.nonzero(np.triu(close, 1) if one_chain else close)
    d = np.array([np.linalg.norm(a[i] - b[j], axis=1) for a, b in zip(first, second)])
    return i, j, np.median(d, axis=0), 1.0 / (1.0 + d.std(0) ** 2)


def without_clashes(i, j, d, weight):
    """Lengthen and stiffen the restraints around residues that the predictions put too close."""
    close = (d < CONTACT) & (d > 2.5).all()  # Leave a deeper clash for build.py to warn about.
    around = (np.abs(i[:, None] - i[close]) <= 2) & (np.abs(j[:, None] - j[close]) <= 2)
    extra = (around * (CONTACT - d[close])).max(1, initial=0)
    return i, j, d + extra, np.where(extra > 0, 10 * weight, weight)


def pool(selection):
    """Pool distances and signed volumes (for chirality) into restraints."""
    chains, pairs = selection.pairs[selection.chains], selection.pairs[selection.usable]
    length = chains.shape[1]
    chirality = []
    for s in (1, 2, 3):
        i = np.arange(length - 3 * s)
        volumes = [volume(x[i + s] - x[i], x[i + 2 * s] - x[i + s], x[i + 3 * s] - x[i + 2 * s]) for x in chains]
        chirality.append((i, s, np.median(volumes, axis=0)))
    i, j, d, _ = between = without_clashes(*distances(pairs[:, 0], pairs[:, 1], one_chain=False))
    near = (d < 11.0) & (np.maximum(i, j) + PACKING_STEP < length)
    i, j = i[near], j[near]
    volumes = [volume(x[i + PACKING_STEP] - x[i], y[j + PACKING_STEP] - y[j], y[j] - x[i]) for x, y in pairs]
    return Restraints(distances(chains, chains, one_chain=True), between, chirality, (i, j, np.median(volumes, axis=0)))

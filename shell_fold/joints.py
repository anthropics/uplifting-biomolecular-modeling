# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Initial poses for docking a ring to another protein or to a flipped copy of itself."""

import copy
import functools

import numpy as np
from scipy.ndimage import minimum_filter
from scipy.sparse import csr_array
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from . import crops, groups, judge, sampler, stretches
from .arcs import made, overlap, screwed
from .engines import SIZES
from .search import near

PATCH, OVER = 340, (1, -1, -1)  # Ring tokens per crop in `probe`, and the flip that turns a ring over.


class Evidence:
    """Contact probabilities between residues of different chains, accumulated over crops."""

    def __init__(self, chains):
        self.entity, self.crops = np.repeat(np.arange(len(chains)), [len(c.sequence) for c in chains]), 0
        self.weights, self.roots = (np.full((len(self.entity),) * 2, v, np.float32) for v in (1, 0.01))

    def add(self, crop, weight, free):
        token, (kinds, kind, count) = (
            np.arange(len(crop.res)),
            np.unique(crop.unit.kind[crop.res], return_inverse=True, return_counts=True),
        )
        hot, asked = (
            csr_array((np.ones(len(token), np.float32), (kind, token))),
            np.float32((crop.piece[:, None] != crop.piece) & (np.minimum.outer(token, token) < free)),
        )
        asked, found = (
            hot @ (hot @ v).T for v in (asked, asked * np.nan_to_num(near(crop.view, 8)[: len(token), : len(token)]))
        )
        self.weights[np.ix_(kinds, kinds)] += weight * (asked > 0)
        self.roots[np.ix_(kinds, kinds)] += weight * np.minimum(found / np.minimum.outer(count, count), 1) ** 0.5
        self.crops += 1
        vars(self).pop("specific", None)

    @functools.cached_property
    def specific(self):
        mean, share = (
            self.roots / self.weights,
            np.float32(np.eye(self.entity[-1] + 1)[self.entity] / np.bincount(self.entity)),
        )
        sticky = (rows := mean @ share)[:, self.entity]
        return np.maximum(mean - sticky * sticky.T / (share.T @ rows)[np.ix_(self.entity, self.entity)], 0)

    def unmet(self, a, b, *assemblies):
        """Return contact scores between `a` and `b`, zeroing pairs within 14 A in `assemblies`."""
        odds = self.specific**2
        for unit, x in assemblies:
            for i, *_, j in judge.between(unit, cb := x[unit.cb], 14), np.nonzero(cdist(cb, cb) < 14):
                odds[unit.kind[i], unit.kind[j]] = 0
        return np.float64(odds[np.ix_(a.kind, b.kind)])


def firmness(shell):
    return np.clip(2.5 * shell.plddt / np.quantile(shell.plddt, 0.8) - 1.4, 0.02, 1)


def probe(search, ring, e, blind, aimed=0):
    """Record predicted contacts of protein `e` with a ring, returning its poses if `aimed` > 0."""
    both, guest = (crops.Unit(search.chains, entities, ring.unit.ops) for entities in ([e, *ring.unit.entities], [e]))
    ca, L, rng, evidence, found = (
        ring.unit.copies(ring.x[ring.unit.ca]),
        len(guest.ca),
        search.rng,
        search.state.evidence,
        [],
    )
    tree, shown = cKDTree(ca.reshape(-1, 3)), np.ones(ca.shape[1])
    for k in range(-blind, aimed):
        if k <= 0:
            odds = (
                firmness(ring) / shown**3
                if k
                else evidence.unmet(ring.unit, guest, (ring.unit, ring.x)).max(1) ** 2 + 1e-12
            )
        points, whole = (
            rng.choice(ca[0], p=odds / odds.sum()) + 12 * groups.normal(rng.standard_normal((12, 3))),
            int(k >= 0 or L + PATCH <= 768),
        )
        op, res, depth = crops.nearest(
            ca, points[tree.query_ball_point(points, 16, return_length=True).argmin()], PATCH
        )
        some = stretches.cut(guest, next(n for n in SIZES if n >= max(whole * L + PATCH, 640)) - PATCH, whole, rng)
        crop = search.look(
            search.engines[k % len(search.engines) * (L < 2048)],
            crops.Crop(both, np.r_[some.op, op], np.r_[some.res, res + L], None),
            2 + (k >= 0),
        )
        evidence.add(crop, 1, len(some.res))
        shown[res[depth > 0.5]] += 1
        for y in search.free(crop, 12) if k >= 0 else ():
            x, patch = y[: len(guest.residue)], y[crop.ca[len(some.res) :]]
            found.append(
                sampler.moved(
                    x, *sampler.superpose(patch, ca[op, res], 1 / (1 + (cKDTree(x).query(patch)[0] / 10) ** 4))
                )
            )
    return found


def sites(search, ring, e):
    """Return up to four distinct poses of protein `e` on a ring."""
    both, guest = (crops.Unit(search.chains, entities, ring.unit.ops) for entities in ([e, *ring.unit.entities], [e]))
    xs, odds, L, best = (
        probe(search, ring, e, 14, 8),
        search.state.evidence.unmet(guest, ring.unit, (ring.unit, ring.x)),
        len(guest.ca),
        [],
    )
    (i, j), firm = np.unravel_index(np.argsort(-odds, None)[:100], odds.shape), np.r_[np.full(L, 0.7), firmness(ring)]
    for x in sorted(
        xs, key=lambda x: overlap(both, np.r_[x, ring.x], firm) - made(both, np.r_[x, ring.x], i, j + L, odds[i, j])
    ):
        best += [x] * all(
            np.median(np.linalg.norm(guest.copies(y[guest.ca]) - x[guest.ca], axis=-1), 1).min() > 6 for y in best[:4]
        )
    return best[:4]


def energies(search, a, b, *assemblies):
    """Map contact distance to residue pair energies for rigid docking."""
    firm = np.outer(firmness(a), firmness(b)) ** 0.75
    return {4.5: 25 * firm, 9: -firm, 10: -200 * search.state.evidence.unmet(a.unit, b.unit, *assemblies)}


def leading(poses):
    poses = sorted(poses, key=lambda pose: pose[0])[:4]
    return [(1 - energy / poses[0][0], x) for energy, x in poses if energy < min(poses[0][0] / 2, 0)]


def scan(search, ring, other, way, terms=None):
    """Return (energy, turn, shift) minima for a ring docked on another ring's axis."""
    terms, a, b = (
        terms or energies(search, ring, other, (ring.unit, ring.x), (other.unit, other.x)),
        ring.x[ring.unit.cb],
        other.x[other.unit.cb] * way,
    )
    turns, shifts, rows = (
        np.arange(16) * np.pi / 8 / len(ring.unit.ops),
        np.arange(a[:, 2].min() - b[:, 2].max() - 20, a[:, 2].max() - b[:, 2].min() + 20),
        [],
    )
    for turn in turns:
        pairs = cKDTree(a[:, :2]).sparse_distance_matrix(
            cKDTree(ring.unit.copies(screwed(b, turn)).reshape(-1, 3)[:, :2]), max(terms), output_type="ndarray"
        )
        i, j = pairs["i"], pairs["j"] % len(b)
        edge = lambda within, side: np.searchsorted(
            shifts, a[i, 2] - b[j, 2] - side * np.sqrt(np.maximum(within**2 - pairs["v"] ** 2, 0))
        )
        rows.append(
            sum(
                side * np.bincount(edge(within, side), w[i, j], len(shifts))
                for within, w in terms.items()
                for side in (1, -1)
            ).cumsum()
        )
    return [
        (rows[k][n], turns[k], shifts[n])
        for k, n in np.argwhere(rows == np.minimum(minimum_filter(rows, (7, 17), mode="wrap"), -0.01))
    ]


def joined(search, ring, other):
    """Dock `other` onto `ring`, trying both orientations."""
    return leading(
        (energy, screwed(other.x * way, turn, shift))
        for way in (1, OVER)
        for energy, turn, shift in scan(search, ring, other, way)
    )


def stacked(search, ring):
    return leading(
        (energy, screwed(ring.x, -turn / 2, -shift / 2)) for energy, turn, shift in scan(search, ring, ring, OVER)
    )


def twisted(search, shell):
    """Twist a double ring's halves to form contacts across its twofold axis, or return None.

    Don't use Evidence.unmet here, since it drops contacts between a short segment and its own copy.
    """
    unit, odds = shell.unit, np.triu(np.tril(search.state.evidence.specific**2, 4), -4)
    i, _, j = judge.between(unit, shell.x[unit.cb], 14)
    odds[unit.kind[i], unit.kind[j]] = 0
    (half := copy.copy(shell)).unit = search.part(unit.entities).unit
    terms = {4.5: energies(search, half, half)[4.5], 10: -200 * odds[np.ix_(unit.kind, unit.kind)]}
    energy, turn, shift = min(scan(search, half, half, OVER, terms), default=(0, 0, 0))
    return screwed(shell.x, -turn / 2, -shift / 2) if energy < -12 and abs(shift) < 25 else None


def spun(search, shell, g):
    unit, axis, best = shell.unit, Rotation.from_matrix(shell.unit.ops[g]).as_rotvec() / np.pi, []
    terms = energies(search, shell, shell, (unit, far := shell.x + 1e4 * axis))
    energy = lambda x: sum(w[judge.between(unit, x[unit.cb], within)[::2]].sum() for within, w in terms.items())
    for x in sorted(
        (x + gap * axis for x in (search.scatter(shell.x, axis) for _ in range(64)) for gap in range(0, 12, 2)),
        key=energy,
    )[:60]:
        best += [x] * all(
            np.abs(np.abs(x[:, 2]) - np.abs(y[:, 2])).mean() > 3 or abs(x.mean(0) - y.mean(0)) @ abs(axis) > 8
            for y in best
        )
    return leading((energy(x) - energy(far), x) for x in best)

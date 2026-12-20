# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Find a predicted shell's symmetry axes and sites for extra proteins (guests)."""

import functools
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .groups import normal
from .sampler import superpose


def sums(counts):
    """Return every sum of a subset of counts."""
    return functools.reduce(lambda found, n: found | {n + m for m in found}, counts, {0})


def rings(X, w, count):
    """Yield (order, radius, center, axis) for rings of up to six chains."""
    middles = np.average(X, 1, w)
    tree = cKDTree(middles)
    for first in range(count):
        for second in tree.query(middles[first], 14)[1][1 : len(X)]:
            ring, (R, t) = [first, second], superpose(X[first], X[second], w)
            while (then := tree.query(middles[ring[-1]] @ R + t[0])[1]) not in ring and len(ring) < 6:
                ring.append(then)
            a, b, v = X[ring].reshape(-1, 3), X[np.roll(ring, 1)].reshape(-1, 3), np.tile(w, len(ring))
            R, t = superpose(a, b, v)
            if (
                then == first
                and np.average(((a @ R + t - b) ** 2).sum(1), weights=v)
                < min(12, radius := middles[ring].var(0).sum() ** 0.5) ** 2
            ):
                yield len(ring), radius, middles[ring].mean(0), normal(Rotation.from_matrix(R).as_rotvec())


class Host:
    """A predicted shell and the symmetry axes of its main entity.

    `firm` weights residues by pLDDT. Guest sites avoid clashes with `cores`, one per earlier guest.
    """

    def __init__(self, unit, x, plddt, main=None, cores=()):
        self.unit, self.x, self.plddt, self.ca, self.axes = unit, x, plddt, unit.copies(x[unit.ca]), []
        self.cores, self.guests = cores, [cKDTree(unit.copies(core).reshape(-1, 3)) for core in cores]
        self.firm = np.clip((plddt / np.quantile(plddt, 0.7) - 0.55) / 0.3, 0.02, 1)
        self.kinds, self.solid = (
            cKDTree(np.c_[self.ca.reshape(-1, 3), 1e3 * np.tile(unit.kind, len(unit.ops))]),
            cKDTree(self.ca[:, self.firm > 0.5].reshape(-1, 3)),
        )
        mass = np.bincount(np.take(unit.entities, unit.chain), self.firm)
        self.main = (
            max((e for e in unit.entities if mass[e] >= mass.max() / 2), key=unit.entities.count)
            if main is None
            else main
        )
        main = np.array([np.flatnonzero(unit.chain == k) for k, e in enumerate(unit.entities) if e == self.main])
        for order, _, point, up in sorted(
            rings(np.concatenate(self.ca[:, main]), self.firm[main].mean(0) ** 2, len(main)),
            key=lambda ring: (-ring[0], ring[1]),
        ):
            same = lambda other: (np.linalg.norm(np.cross(other @ unit.ops - point, up), axis=1) < 8) & (
                np.abs((other @ unit.ops - point) @ up) < abs(point @ up)
            )
            if same(point).sum() > 6:  # Skip rings that are only part of a larger ring about this axis.
                continue
            if abs(up @ point) > 10 + np.linalg.norm(point) / 4 and not any(
                same(axis.point).any() for axis in self.axes
            ):
                up, p = (
                    up * np.sign(up @ point),
                    self.solid.data[self.solid.query(point, min(4000, self.solid.n // 3))[1]] - point,
                )
                aside = np.linalg.norm(np.cross(p, up), axis=1)
                centres = point + np.outer(
                    np.quantile(p[np.argsort(aside)[:150]] @ up, [0.5, 0.9, 0.1]) + [0, 10, -10], up
                )
                self.axes.append(
                    SimpleNamespace(
                        order=order,
                        count=max(1, order // same(point).sum()),
                        point=point,
                        up=up,
                        centres=centres,
                        gap=aside.min(),
                    )
                )

    def places(self, fold):
        """Superpose a fold's shell patch onto each matching chain of the unit.

        Returns (fit scores, guest atoms, contact points).
        """
        (p, res, piece), kind, found = fold.ball, self.unit.kind, []
        w = self.firm[res] / (1 + (cKDTree(fold.guests[:, ::4].reshape(-1, 3)).query(p)[0] / 8) ** 6) + 1e-6
        main = piece == np.bincount(piece, w).argmax()
        for first in np.flatnonzero(kind == kind[res[main][0]]):
            R, t = superpose(p[main], self.ca[0, first + res[main] - res[main][0]], w[main] + 1e-3)
            for _ in range(3):
                d, i = self.kinds.query(np.c_[p @ R + t, 1e3 * kind[res]])
                R, t = superpose(p, self.kinds.data[i, :3], w / (1 + (d / 6) ** 4))
            found.append(
                (np.average(1 / (1 + (d / 3) ** 2), weights=w), fold.guests @ R + t, np.average(p @ R + t, 0, w))
            )
        return map(np.array, zip(*found))

    def nearest(self, points, feet):
        d, i = cKDTree(np.concatenate(self.unit.copies(np.array(points)))).query(feet)
        return d, i % len(points)

    def spread(self, fold, copies, alike=()):
        """Place copies of a fold's guests at their best sites.

        Returns (fit, chains, number of unplaced copies).
        """
        fits, sites, feet = self.places(fold)
        if alike and copies < len(fits):
            fits = np.mean([theirs[self.nearest(points, feet)[1]] for theirs, _, points in map(self.places, alike)], 0)
        taken, choices = [], {0: []}
        for some in self.filling(fits, feet, copies):
            site = [(fits[k], chain) for k in some for chain in sites[k] if self.room(taken, chain[fold.core])]
            choices = {count + len(site): some + site for count, some in choices.items()} | choices
        chosen = choices[count := min(choices, key=lambda count: (count < copies, abs(count - copies)))]
        floating = [(1e-3, sites[0, 0] + 30 * k * normal(sites[0, 0].mean(0))) for k in range(1, copies + 1)]
        fits, chains = zip(*(chosen + floating)[:copies])
        return np.mean(fits) * (1 if count == copies else 0.3), chains, max(0, copies - count)

    def filling(self, fits, feet, copies):
        """Return site indices, grouped, in the order they are filled."""
        group = np.arange(len(feet))
        if 2 * copies > len(feet) and (corners := [axis.point for axis in self.axes if axis.order == 5]):
            d = self.nearest(corners, feet)[0] + 1
            fits = fits - 0.3 * (d.min() / d) ** 4
        elif copies > 1 and (
            axes := [
                axis.point
                for axis in self.axes
                if copies in sums(other.count for other in self.axes if other.order == axis.order)
            ]
        ):
            group = self.nearest(axes, feet)[1]
        order = np.argsort(-fits)
        return sorted((order[group[order] == g] for g in set(group)), key=lambda some: -fits[some].mean())

    def room(self, taken, points):
        """If a chain and its symmetry copies have few clashes, add them to `taken` and return True."""
        others = np.concatenate([self.unit.copies(points)[1:], *taken])
        others = others[
            np.linalg.norm(others[:, 0] - points[0], axis=1) < 2 * np.linalg.norm(points - points[0], axis=1).max() + 5
        ]
        clashes = [
            tree.query(points, distance_upper_bound=3.5)[0] < 3.5
            for tree in (*self.guests, self.solid, cKDTree(others.reshape(-1, 3)))
        ]
        # A small part of a long chain can bury a short guest.
        buries = any(some.sum() > max(len(core), 40) / 2 for some, core in zip(clashes, self.cores))
        if np.any(clashes, 0).mean() < 0.15 and not buries:
            taken.append(self.unit.copies(points))
            return True

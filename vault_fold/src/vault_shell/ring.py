# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fit a C-alpha trace whose n copies about z satisfy the restraints."""

from functools import partial
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .pairs import PACKING_STEP, span, spread, volume, wall_direction
from .structure import superposed, turn, unit

HOME = 39  # Copy count used by the search. Other counts start from its best ring.
CLASH = 3.0  # Minimum C-alpha distance between chains.
CHIRALITY_WEIGHT, PACKING_WEIGHT = 200.0, 50.0


class Ring(NamedTuple):
    x: np.ndarray
    n: int
    energy: float
    closest: float
    closest_at: tuple = ()


def energy(flat, restraints, rotation):
    x, total, pushes = flat.reshape(-1, 3), 0.0, []
    for (i, j, target, weight), between in ((restraints.within, False), (restraints.between, True)):
        v = x[i] - (x[j] @ rotation.T if between else x[j])
        d = np.linalg.norm(v, axis=1) + 1e-9
        error = d - target
        total += np.sum(weight * error * error)
        g = (2 * weight * error / d)[:, None] * v
        pushes += [(i, g), (j, -(g @ rotation if between else g))]

    def volume_term(a, b, c, target, scale, weight):
        error = (volume(a, b, c) - target) / scale
        factor = (2 * weight * error / scale)[:, None]
        return weight * np.sum(error * error), factor * np.cross(b, c), factor * np.cross(c, a), factor * np.cross(a, b)

    for i, s, target in restraints.chirality:
        edges = x[i + s] - x[i], x[i + 2 * s] - x[i + s], x[i + 3 * s] - x[i + 2 * s]
        value, ga, gb, gc = volume_term(*edges, target, (3.8 * s) ** 3, CHIRALITY_WEIGHT)
        total += value
        pushes += [(i, -ga), (i + s, ga - gb), (i + 2 * s, gb - gc), (i + 3 * s, gc)]
    (i, j, target), y, s = restraints.packing, x @ rotation.T, PACKING_STEP
    value, ga, gb, gc = volume_term(
        x[i + s] - x[i], y[j + s] - y[j], y[j] - x[i], target, 6.2 * 6.2 * 9.0, PACKING_WEIGHT
    )
    pushes += [(i + s, ga), (i, -ga - gc), (j + s, gb @ rotation), (j, (-gb + gc) @ rotation)]
    index, g = map(np.concatenate, zip(*pushes))
    return total + value, np.stack([np.bincount(index, g[:, k], len(x)) for k in range(3)], axis=1).ravel()


def copies(x, n):
    return np.array([x @ turn(-2 * np.pi * k / n).T for k in range(n)])


def solve(restraints, n, start):
    fit = minimize(
        energy,
        start.ravel(),
        args=(restraints, turn(2 * np.pi / n)),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=8000, maxfun=16000, ftol=1e-13, gtol=1e-7),
    )
    x = fit.x.reshape(-1, 3)
    gaps, nearest = cKDTree(x).query(copies(x, n)[1:].reshape(-1, 3))
    return Ring(x, n, float(fit.fun), float(gaps.min()), (nearest[gaps.argmin()], gaps.argmin() % len(x)))


def best(rings):
    """Return the lowest-energy ring, preferring clash-free rings within 2x the minimum energy."""
    lowest = min(ring.energy for ring in rings)
    return min(
        [ring for ring in rings if ring.closest >= CLASH and ring.energy <= 2 * lowest] or rings,
        key=lambda ring: ring.energy,
    )


def raised(x, number, regions):
    """Swing a downward-hanging cap helix up about its first residue."""
    cap, up = number >= regions.cap_start, wall_direction(x, number, regions)
    base, tip = x[cap][[0, -1]]
    if (tip - base) @ up > 0:
        return x
    return np.where(cap[:, None], Rotation.align_vectors([up], [tip - base])[0].apply(x - base) + base, x)


def placements(pair, number, regions):
    """Return two placements of the first chain on a ring, upright and upside down."""
    up = wall_direction(pair[0], number, regions)
    centre, neighbour = pair[:, span(number, regions.first, regions.wall_end)].mean(1)
    step = neighbour - centre - ((neighbour - centre) @ up) * up
    radius = np.linalg.norm(step) / (2 * np.sin(np.pi / HOME))
    x = raised(pair[0], number, regions) - centre
    return [x @ np.array([np.cross(unit(step), z), unit(step), z]).T + [radius, 0, 0] for z in (up, -up)]


def search(restraints, selection, number, regions, starts, map=map):
    """Find the best ring of HOME copies."""
    from_start = partial(solve, restraints, HOME)
    placed = [x for pair in spread(selection.pairs[selection.usable], 4) for x in placements(pair, number, regions)]
    rings = list(map(from_start, placed))
    laid = [
        superposed(raised(x, number, regions), best(rings).x) for x in spread(selection.pairs[selection.chains], starts)
    ]
    return best(rings + list(map(from_start, laid)))


def walk(restraints, ring, spacing, route, scale):
    rings = []
    for n in route:
        start, radius = ring.x.copy(), np.hypot(ring.x[:, :1], ring.x[:, 1:2])
        start[:, :2] *= n / ring.n if scale else (radius + (n - ring.n) * (spacing / (2 * np.pi))) / radius
        rings.append(ring := solve(restraints, n, start))
    return rings


def resize(restraints, home, wanted, number, regions, map=map):
    """Return the best ring for each wanted copy count."""
    wall = home.x[span(number, regions.first, regions.wall_end)]
    spacing = np.median(np.linalg.norm(wall - copies(wall, HOME)[1], axis=1))
    up, down = range(HOME + 1, max(wanted) + 1), range(HOME - 1, min(wanted) - 1, -1)
    walks = [(route, scale) for route in (up, down) for scale in (False, True)] + [
        ([n], False) for n in wanted if n != HOME
    ]
    rings = sum(map(partial(walk, restraints, home, spacing), *zip(*walks)), [home])
    return [best([ring for ring in rings if ring.n == n]) for n in wanted]

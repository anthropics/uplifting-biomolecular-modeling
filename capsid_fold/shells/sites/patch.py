# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Build a T = 4 shell by extending a predicted patch of 6 to 14 chains."""

import itertools
from collections import namedtuple

import numpy as np

from . import net
from .common import (
    NoAnswer,
    Prediction,
    apart,
    centred,
    clash_fraction,
    contacts,
    kabsch,
    medoid,
    move,
    place,
    relation,
    rms,
    screw,
)

PREDICTIONS = [Prediction((n,), range(101, 104)) for n in (6, 8, 10, 12, 14)]

Edge = namedtuple("Edge", "i j kind contacts turn")


def touching_pairs(chains):
    """Yield touching chain pairs whose rotation fits a dimer, trimer or ring."""
    for (i, a), (j, b) in itertools.combinations(enumerate(chains), 2):
        if apart(a.ca, b.ca) <= 90 and (n := contacts(a.ca, b.ca)) >= 3:
            turn = screw(a.ca, b.ca)
            for kind, low, high in (("dimer", 155, 180), ("trimer", 100, 140), ("ring", 48, 85)):
                if low <= turn.angle <= high:
                    yield Edge(i, j, kind, n, turn)


def closed_rings(edges, n_chains):
    beside = [{e.i + e.j - i for e in edges if e.kind == "ring" and i in (e.i, e.j)} for i in range(n_chains)]
    for first in range(n_chains):
        ring = [first]
        for i in ring:  # Appending while iterating is deliberate, so the walk reaches every connected chain.
            ring += beside[i] - set(ring)
        if first == min(ring) and len(ring) in (5, 6) and all(len(beside[i]) == 2 for i in ring):
            yield sorted(ring)


def senses(edges, chains, side):
    """Return 1 for each edge that rotates counterclockwise seen from outside, else -1.

    A negative `side` flips the signs.
    """
    across = [np.eye(3) - np.outer(e.turn.axis, e.turn.axis) for e in edges]
    centre = np.linalg.lstsq(sum(across), sum(P @ e.turn.point for P, e in zip(across, edges)), rcond=None)[0]
    return [
        1 if side * e.turn.axis @ (0.5 * (chains[e.i].ca.mean(0) + chains[e.j].ca.mean(0)) - centre) > 0 else -1
        for e in edges
    ]


def steps_of(edges, signs, rings, chains, reference):
    poses, steps, groups = [kabsch(reference.ca, chain.ca) for chain in chains], [], {}
    for e, sign in zip(edges, signs):
        size = next((len(ring) for ring in rings if e.kind == "ring" and e.i in ring), 0)
        for i, j, sense in ((e.i, e.j, sign), (e.j, e.i, -sign)):
            steps.append(
                net.Step(
                    e.kind, sense, size, relation(poses[i], poses[j]), poses[i][0].T @ (sign * e.turn.axis), (i, j)
                )
            )
            partner, alike = move(reference.ca, steps[-1].motion), groups.setdefault(net.key(e.kind, sense), [])
            group = next((members for first, members in alike if rms(first, partner) < 15.0), None)
            if group is None:
                alike.append((partner, group := {}))
            group[i, j] = e.contacts
    kept = [
        max((members for _, members in alike), key=lambda members: np.mean(list(members.values())))
        for alike in groups.values()
    ]
    return [step for step in steps if any(step.pair in members for members in kept)]


def embed(edges, signs, first, lattice):
    """Map chains to `lattice` positions, starting from chain `first`, or return {} on conflict."""
    where, queue = {first: 0}, [first]
    for i in queue:
        for e, sign in zip(edges, signs):
            if i in (e.i, e.j):
                j, spot = e.i + e.j - i, int(lattice.next[net.key(e.kind, sign if i == e.i else -sign)][where[i]])
                if j not in where and spot not in where.values():
                    where[j] = spot
                    queue.append(j)
                if where.get(j) != spot:
                    return {}
    return where


def fit(chains):
    """Return placed chains, RMS error and runner-up error, or None."""
    edges = list(touching_pairs(chains))
    if len({e.kind for e in edges}) < 2:
        return None
    reference, rings, fits = centred(medoid(chains)), list(closed_rings(edges, len(chains))), []
    for side in (1, -1):
        signs = senses(edges, chains, side)
        steps = steps_of(edges, signs, rings, chains, reference)
        for lattice in map(net.Net, net.hands(steps)):
            where = max(
                (embed(edges, signs, ring[0], lattice) for ring in rings if len(ring) == 5), key=len, default=None
            )
            fits.append(net.fit(steps, reference, lattice, where))
    fits.sort(key=lambda result: result[1])
    return [place(reference, pose) for pose in fits[0][0]], fits[0][1], fits[1][1]


def find(samples):
    for sample in sorted(samples, key=lambda sample: -sample.ranking):
        if sample.iptm >= 0.35 and (result := fit(sample.chains)):
            placed, error, next_error = result
            if error <= 5.0 and next_error >= 2.0 * error and clash_fraction(placed) <= 0.10:
                return placed
    raise NoAnswer("no confident sample fits a T = 4 shell")

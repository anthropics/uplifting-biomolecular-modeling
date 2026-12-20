# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Build a T = 4 shell of one protein from rings and contacts recurring across predictions."""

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
    compose,
    contacts,
    G,
    inverse,
    kabsch,
    medoid,
    move,
    overlap,
    place,
    relation,
    rms,
    screw,
)

PREDICTIONS = [
    Prediction((n,), range(1000 * n + first, 1000 * n + first + 5)) for first in (101, 301, 401) for n in (3, 5, 6, 7)
]
RING_CONTACTS = 50  # Minimum C-alpha pairs within 8 A for ring neighbors.
MIN_IPTM = 0.5

Seen = namedtuple("Seen", "motion iptm sample chains")
Pair = namedtuple("Pair", Seen._fields + ("contacts", "turn"))
Cluster = namedtuple("Cluster", "motion seeds members")


def reference_chain(samples):
    """Return the medoid chain of the top-ranked sample and its confident, stable core residues."""
    best = max(samples, key=lambda sample: sample.ranking)
    reference = centred(medoid(best.chains))
    core = np.flatnonzero(np.mean([chain.plddt for chain in best.chains], 0) >= 80.0)
    chains = [chain.ca for sample in samples if sample.ranking >= 0.5 for chain in sample.chains]
    for _ in range(2):
        if chains and len(core) >= 3:
            fitted = np.array([move(ca, kabsch(ca[core], reference.ca[core])) for ca in chains])
            core = core[np.sqrt(((fitted - fitted.mean(0)) ** 2).sum(-1).mean(0))[core] <= 1.5]
    if not chains or len(core) < 3:
        raise NoAnswer("the chain itself is not predicted with confidence")
    return reference, core


def distance(a, b, points):
    return rms(move(points, a), move(points, b))


def mean_motion(group, points):
    return kabsch(points, np.mean([move(points, seen.motion) for seen in group], 0))


def touching_pairs(sample, points, core):
    poses = [kabsch(points, chain.ca[core]) for chain in sample.chains]
    for (i, a), (j, b) in itertools.permutations(enumerate(sample.chains), 2):
        if apart(a.ca, b.ca) <= 90 and (n := contacts(a.ca, b.ca)) >= 5:
            motion = relation(poses[i], poses[j])
            yield Pair(motion, sample.pair_iptm[i, j], sample, (i, j), n, screw(points, move(points, motion)))


def closed_rings(pairs, size, points):
    pairs = [
        p
        for p in pairs
        if abs(p.turn.angle - 360.0 / size) <= 6.0 and abs(p.turn.shift) <= 2.5 and p.contacts >= RING_CONTACTS
    ]
    pairs.sort(key=lambda p: -p.contacts)
    while pairs:
        following = {}
        for p in pairs:
            if distance(p.motion, pairs[0].motion, points) < 6.0:
                following.setdefault(p.chains[0], p)
        ring, chain = [], pairs[0].chains[0]
        while chain in following and chain not in ring:
            ring.append(chain)
            chain = following[chain].chains[1]
        closed = chain == ring[0] and len(ring) == size
        if closed:
            yield [following[i] for i in ring]
        pairs = [p for p in pairs if not set(p.chains) & set(ring if closed else ring[:1])]


def collect(samples, points, core):
    """Collect relative chain poses from confident closed rings, open rings, trimers and dimers."""
    found = {5: [], 6: [], "open": [], "trimer": [], "dimer": []}
    for sample in samples:
        touching = list(touching_pairs(sample, points, core))
        pairs = [p for p in touching if overlap(*(sample.chains[i].ca for i in p.chains)) < 0.10]
        in_rings = set()
        for size in range(4, 10):
            for ring in closed_rings(pairs, size, points):
                seen = Seen(
                    mean_motion(ring, points),
                    float(np.mean([p.iptm for p in ring])),
                    sample,
                    [p.chains[0] for p in ring],
                )
                in_rings.update(seen.chains)
                if (
                    size in found
                    and seen.iptm >= MIN_IPTM
                    and max(distance(p.motion, seen.motion, points) for p in ring) <= 2.0
                ):
                    found[size].append(seen)
        beside = [
            {p.chains[1] for p in touching if p.chains[0] == i and p.contacts >= RING_CONTACTS}
            for i in range(len(sample.chains))
        ]
        for p in (p for p in pairs if p.iptm >= MIN_IPTM):
            if p.contacts >= RING_CONTACTS:
                if 48.0 <= p.turn.angle <= 85.0 and not in_rings & set(p.chains):
                    found["open"].append(p)
            elif not beside[p.chains[0]] & beside[p.chains[1]]:  # Skip second neighbors along a ring.
                if 100.0 <= p.turn.angle <= 140.0:
                    found["trimer"].append(p)
                elif p.turn.angle >= 155.0:
                    found["dimer"].append(p)
    return found


def clusters(relations, points):
    groups = []
    for seen in sorted(relations, key=lambda seen: -seen.iptm):
        group = next((g for g in groups if distance(seen.motion, g[0].motion, points) < 4.0), None)
        if group is None:
            groups.append(group := [])
        group.append(seen)
    result = [
        Cluster(mean_motion(g, points), len({(len(seen.sample.chains), seen.sample.seed) for seen in g}), g)
        for g in groups
    ]
    return sorted(result, key=lambda c: (-c.seeds, -len(c.members), -np.mean([seen.iptm for seen in c.members])))


def same_sense(rings, points):
    """Orient all rings the same way as the most confident one."""
    first = max(rings, key=lambda seen: seen.iptm).motion
    return [
        seen._replace(motion=min((seen.motion, inverse(seen.motion)), key=lambda m: distance(m, first, points)))
        for seen in rings
    ]


def fit(pooled, reference, points):
    """Return the four poses, or None if the fit is poor or ambiguous.

    The first entry of `pooled` must be a ring, whose axis defines the outward direction.
    """
    fits = []
    for side in (1, -1):  # Either end of the ring axis may point outward.
        outward, steps = side * screw(points, move(points, pooled[0][2])).axis, []
        for kind, size, forward in pooled:
            for motion in (forward, inverse(forward)):
                axis = screw(points, move(points, motion)).axis
                sense = 1 if axis @ outward > 0 else -1
                steps.append(net.Step(kind, sense, size, motion, sense * axis))
        for lattice in map(net.Net, net.hands(steps)):
            fits.append((*net.fit(steps, reference, lattice), net.assign(steps, lattice)))
    fits.sort(key=lambda result: result[1])
    poses, error, terms = fits[0]
    worst = max(
        np.mean([distance(relation(poses[a], compose((G[g], np.zeros(3)), poses[b])), m, points) for m in motions])
        for a, b, g, motions in terms.values()
    )
    good = (
        error <= 4.0
        and fits[1][1] >= 2.0 * error
        and worst <= 6.0
        and clash_fraction([place(reference, pose) for pose in poses]) <= 0.10
    )
    return poses if good else None


def find(samples):
    reference, core = reference_chain(samples)
    points = reference.ca[core]
    found, pooled, shape = collect(samples, points, core), [], {5: reference, 6: reference}
    for size in (5, 6):
        if not (found[size] or found["open"]):
            raise NoAnswer(f"no sample has a ring of {size} chains, closed or open")
        ring = clusters(same_sense(found[size], points) if found[size] else found["open"], points)[0]
        pooled.append(("ring", size, ring.motion))
        if found[size]:  # Use the chain shape from the top cluster's most confident ring.
            best = max(ring.members, key=lambda seen: seen.iptm)
            chain = medoid([best.sample.chains[i] for i in best.chains])
            shape[size] = place(chain, kabsch(chain.ca[core], points))
    if not found["trimer"]:
        raise NoAnswer("no sample has a three-fold contact between rings")
    trimer = clusters(found["trimer"], points)[0].motion
    ring_steps = [m for _, _, forward in pooled for m in (forward, inverse(forward))]
    pooled.append(("trimer", 0, trimer))
    dimers = [
        c.motion
        for c in clusters(found["dimer"], points)
        if c.seeds >= 2
        and np.linalg.norm(c.motion[1]) < np.linalg.norm(trimer[1])
        and min(distance(compose(c.motion, r), t, points) for r in ring_steps for t in (trimer, inverse(trimer))) <= 6.0
    ]
    poses = dimers and fit(pooled + [("dimer", 0, dimers[0])], reference, points) or fit(pooled, reference, points)
    if not poses:
        raise NoAnswer("the predicted rings and contacts do not fit one T = 4 shell")
    return [place(shape[size], pose) for size, pose in zip(net.Net(1).ring_sizes, poses)]

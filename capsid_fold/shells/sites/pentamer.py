# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Build a shell of 60 copies each of three proteins from predicted pentamers.

The first protein must be the one around the five-fold axis.
"""

import itertools
from collections import Counter, namedtuple

import numpy as np
from scipy.sparse.csgraph import connected_components

from .common import (
    AXES5,
    FLIP,
    G,
    NoAnswer,
    Prediction,
    Z,
    angle_of,
    apart,
    centred,
    clash_fraction,
    compose,
    contacts,
    fit_poses,
    frame,
    images,
    inverse,
    kabsch,
    landmarks,
    medoid,
    move,
    overlap,
    place,
    relation,
    rotation,
    screw,
)

PREDICTIONS = [
    Prediction((5, 5, 5), range(201, 204)),
    *(
        Prediction(copies, range(201, 204))
        for n in (2, 3)
        for copies in itertools.product((0, n), repeat=3)
        if len(set(copies)) == 2
    ),
    *(Prediction((0, n, n), range(201, 204)) for n in (4, 6)),
    *(Prediction((0, n, n), range(211, 221)) for n in (2, 3)),
    *(Prediction((0, n, n), range(301, 306), recycles=10) for n in (2, 3)),
]
HEIGHTS = np.arange(90.0, 170.0, 2.0)  # Initial guesses for the pentamer's distance from the shell center.
AXIS_FRAME = frame(AXES5[0], AXES5[6])

Link = namedtuple("Link", "a b motion chains")


def rings_of_five(chains):
    """Return closed rings of five chains, each in ring order."""
    following = {i: [] for i in range(len(chains))}
    for (i, a), (j, b) in itertools.permutations(enumerate(chains), 2):
        if contacts(a.ca, b.ca) >= 3 and 60 <= (turn := screw(a.ca, b.ca)).angle <= 84 and abs(turn.shift) < 6:
            following[i].append((j, turn.axis))
    paths = [([0, j], axis) for j, axis in following[0]]
    for _ in range(4):
        paths = [(path + [j], first) for path, first in paths for j, axis in following[path[-1]] if axis @ first >= 0.9]
    return [[chains[i] for i in path[:5]] for path, _ in paths if path[5] == 0 and len(set(path)) == 5]


def exact_pentamer(sample):
    """Return centered reference chains and their poses in a pentamer about z, or None."""
    proteins = [[chain for chain in sample.chains if chain.entity == e] for e in range(3)]
    members = rings_of_five(proteins[0])[:1]
    if not members:
        return None
    for others in proteins[1:]:
        touch, partner = np.array([[contacts(a.cb, b.cb) for b in others] for a in members[0]]), {}
        for i, j in sorted(np.ndindex(5, 5), key=lambda ij: -touch[ij]):
            if touch[i, j] and i not in partner and j not in partner.values():
                partner[i] = j
        if len(partner) < 5:
            return None
        members.append([others[partner[i]] for i in range(5)])
    whole = np.concatenate([chain.ca for ring in members for chain in ring])
    turn = screw(whole, np.concatenate([chain.ca for ring in members for chain in ring[1:] + ring[:1]]))
    if turn.rms > 1.0 or abs(turn.angle - 72) >= 1:
        return None
    centre = turn.point + ((whole.mean(0) - turn.point) @ turn.axis) * turn.axis
    axes, references, poses = frame(turn.axis, members[0][0].ca.mean(0) - centre), [], []
    for ring in members:
        references.append(centred(medoid(ring))._replace(plddt=np.mean([chain.plddt for chain in ring], 0)))
        turned_back = [(chain.ca - centre) @ axes.T @ rotation(Z, -72.0 * i).T for i, chain in enumerate(ring)]
        poses.append(kabsch(references[-1].ca, np.mean(turned_back, 0)))
    return references, poses


def core_pose(reference, ca):
    """Fit a chain's pose on residues that agree with the reference."""
    keep = np.ones(len(ca), bool)
    for _ in range(6):
        pose = kabsch(reference[keep], ca[keep])
        error = np.sqrt(((move(reference, pose) - ca) ** 2).sum(-1))
        agree = error < max(1.5, 2.5 * np.median(error[keep]))
        if agree.sum() < 30 or (agree == keep).all():
            break
        keep = agree
    return pose


def links_of(sample, references, least_contacts):
    poses = [core_pose(references[chain.entity].ca, chain.ca) for chain in sample.chains]
    return [
        Link(a.entity, b.entity, relation(poses[i], poses[j]), (i, j))
        for (i, a), (j, b) in itertools.permutations(enumerate(sample.chains), 2)
        if apart(a.ca, b.ca) <= 110 and contacts(a.ca, b.ca) >= least_contacts
    ]


def links_between_pentamers(sample, references, ring_poses):
    for link in links_of(sample, references, 8):
        R, t = compose(compose(ring_poses[link.a], link.motion), inverse(ring_poses[link.b]))
        same_pentamer = np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))) < 12 and np.linalg.norm(t) < 12
        if (
            not same_pentamer
            and sample.pair_iptm[link.chains] >= 0.2
            and overlap(*(sample.chains[i].ca for i in sorted(link.chains))) <= 0.1
        ):
            yield link


def nearest_rotations(links, poses, points):
    """Return each link's best-matching group rotation and its RMS error."""
    copies, rotations, errors = [images(move(x, pose)) for x, pose in zip(points, poses)], [], []
    for link in links:
        error = np.sqrt(
            ((copies[link.b] - move(move(points[link.b], link.motion), poses[link.a])) ** 2).sum(-1).mean(-1)
        )
        if link.a == link.b:
            error[0] = np.inf
        rotations.append(int(error.argmin()))
        errors.append(error.min())
    return rotations, np.array(errors)


def fit(within, between, ring_poses, points, side):
    grid = (
        [compose((AXIS_FRAME.T @ rotation(Z, turn) @ side, height * AXES5[0]), pose) for pose in ring_poses]
        for turn in np.arange(0.0, 72.0, 2.0)
        for height in HEIGHTS
    )
    poses, rotations = min(grid, key=lambda start: (nearest_rotations(between, start, points)[1] ** 2).mean()), None
    for _ in range(8):
        if (nearest := nearest_rotations(within + between, poses, points)[0]) == rotations:
            break
        rotations, terms = nearest, {}
        for link, g in zip(within + between, rotations):
            terms.setdefault((link.a, link.b, g), (link.a, link.b, g, []))[3].append(link.motion)
        poses, error = fit_poses(poses, terms, points, 800)
    return error, poses, rotations


def holds_together(placed, links, rotations, errors):
    """Check that the links join the pentamers into one shell."""
    axis = AXES5[np.argmax(AXES5 @ placed[0].ca.mean(0))]
    elsewhere = [g for g in range(60) if not np.allclose(G[g] @ axis, axis, atol=1e-6)]
    joined, by_neighbour, by_angle = np.zeros((3, 60, 3, 60), bool), {}, Counter()
    for link, g, error in zip(links, rotations, errors):
        joined[link.a, :, link.b] |= np.abs((G @ G[g])[:, None] - G).max((-1, -2)) < 1e-6
        if g in elsewhere:
            by_neighbour.setdefault((link.a, link.b, g), []).append(error)
            by_angle[round(angle_of(G[g]))] += 1
    # Each link is counted in both directions, so a closed trimer needs 6 and a dimer 2.
    closed = all(n >= (6 if angle == 120 else 2) for angle, n in by_angle.items())
    confident = np.concatenate([chain.ca[chain.plddt >= 70.0] for chain in placed])
    return (
        closed
        and connected_components(joined.reshape(180, 180), directed=False)[0] == 1
        and max(np.mean(group) for group in by_neighbour.values()) <= 5.0
        and not contacts(confident, images(confident)[elsewhere].reshape(-1, 3), 3.8)
        and clash_fraction(placed) <= 0.10
    )


def find(samples):
    samples = sorted(samples, key=lambda sample: -sample.ranking)
    for whole in (sample for sample in samples if len(sample.chains) == 15):
        if pentamer := exact_pentamer(whole):
            break
    else:
        raise NoAnswer("no sample is a regular pentamer of all three proteins")
    references, ring_poses = pentamer
    within, points = links_of(whole, references, 10), [landmarks(chain) for chain in references]
    for sample in (sample for sample in samples if len(sample.chains) != 15 and sample.iptm >= 0.35):
        if between := list(links_between_pentamers(sample, references, ring_poses)):
            fits = sorted(
                (fit(within, between, ring_poses, points, side) for side in (np.eye(3), FLIP)),
                key=lambda result: result[0],
            )
            error, poses, rotations = fits[0]
            placed, links = [place(chain, pose) for chain, pose in zip(references, poses)], within + between
            if (
                error <= 5.0
                and fits[1][0] >= 2.0 * error
                and holds_together(placed, links, rotations, nearest_rotations(links, poses, points)[1])
            ):
                return placed
    raise NoAnswer("no confident sample joins the pentamers into a shell")

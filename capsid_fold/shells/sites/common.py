# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Geometry helpers for icosahedral shells, in Angstrom and degrees.

A motion (R, t) maps x to R x + t.
"""

import itertools
from collections import namedtuple

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from geometry import icosahedral_group, kabsch

Prediction = namedtuple("Prediction", "copies seeds recycles", defaults=[3])
Sample = namedtuple("Sample", "seed chains ranking iptm pair_iptm")
Chain = namedtuple("Chain", "entity ca cb atoms plddt")
Screw = namedtuple("Screw", "angle axis shift point rms")


class NoAnswer(Exception):
    """Raised when the predictions do not define a shell."""


def symmetry_axes():
    phi = (1 + 5**0.5) / 2
    five = np.array([v for a in (1, -1) for b in (phi, -phi) for v in ((0, a, b), (a, b, 0), (b, 0, a))], float)
    five /= np.linalg.norm(five, axis=1, keepdims=True)
    two = np.array([u + v for u, v in itertools.combinations(five, 2) if u @ v > 0])
    return five, two / np.linalg.norm(two, axis=1, keepdims=True)


G = icosahedral_group()
AXES5, AXES2 = symmetry_axes()
Z, FLIP = np.array([0.0, 0.0, 1.0]), np.diag([1.0, -1.0, -1.0])


def unit(v):
    return v / np.linalg.norm(v)


def rms(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(-1).mean()))


def move(x, motion):
    return x @ motion[0].T + motion[1]


def inverse(a):
    return a[0].T, -a[0].T @ a[1]


def compose(a, b):
    """Return the motion b followed by a."""
    return a[0] @ b[0], a[0] @ b[1] + a[1]


def relation(a, b):
    return a[0].T @ b[0], a[0].T @ (b[1] - a[1])


def rotation(axis, angle):
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(np.radians(angle)) * K + (1 - np.cos(np.radians(angle))) * K @ K


def angle_of(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def skew_part(R):
    return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def half_turn_axis(R):
    return np.linalg.eigh((R + R.T) / 2)[1][:, -1]


def frame(z, towards):
    x = unit(towards - (towards @ z) * z)
    return np.stack([x, np.cross(z, x), z])


def screw(a, b):
    """Return the screw motion that best maps points a onto b."""
    R, t = kabsch(a, b)
    axis = half_turn_axis(R) if np.linalg.norm(skew_part(R)) < 1e-4 else unit(skew_part(R))
    shift = float(t @ axis)
    return Screw(
        angle_of(R),
        axis,
        shift,
        np.linalg.lstsq(np.eye(3) - R, t - shift * axis, rcond=None)[0],
        rms(move(a, (R, t)), b),
    )


def apart(a, b):
    return np.linalg.norm(a.mean(0) - b.mean(0))


def contacts(a, b, cutoff=8.0):
    return int(cKDTree(a).count_neighbors(cKDTree(b), cutoff))


def overlap(a, b):
    return float((cKDTree(b).query(a)[0] < 3.0).mean())


def medoid(chains):
    distance = np.zeros((len(chains), len(chains)))
    for i, j in itertools.combinations(range(len(chains)), 2):
        distance[i, j] = distance[j, i] = screw(chains[i].ca, chains[j].ca).rms
    return chains[distance.sum(1).argmin()]


def place(chain, motion):
    return chain._replace(ca=move(chain.ca, motion), cb=move(chain.cb, motion), atoms=move(chain.atoms, motion))


def centred(chain):
    return place(chain, (np.eye(3), -chain.ca.mean(0)))


def landmarks(chain):
    return chain.ca[np.linspace(0, len(chain.ca) - 1, 24).round().astype(int)]


def images(x):
    return np.einsum("gab,lb->gla", G, x)


def clash_fraction(chains):
    shell = [ca for chain in chains for ca in images(chain.ca)]
    owner = np.repeat(np.arange(len(shell)), [len(ca) for ca in shell])
    pairs = cKDTree(np.concatenate(shell)).query_pairs(3.0, output_type="ndarray")
    return len(np.unique(pairs[owner[pairs[:, 0]] != owner[pairs[:, 1]]])) / len(owner)


def fit_poses(start, terms, points, max_evaluations):
    """Fit chain poses by least squares and return (poses, rms).

    `terms` maps a key to (a, b, g, relations), where relations are target motions of chain b under
    G[g] relative to chain a.
    """
    rows = [
        (a, b, G[g], move(points[b], m), 1.0 / np.sqrt(len(relations)))
        for a, b, g, relations in terms.values()
        for m in relations
    ]

    def poses_of(p):
        turns = [(w, np.linalg.norm(w), t) for w, t in p.reshape(-1, 2, 3)]
        return [(np.eye(3) if size < 1e-12 else rotation(w / size, np.degrees(size)), t) for w, size, t in turns]

    def residuals(p):
        poses = poses_of(p)
        errors = [
            weight * (move(points[b], poses[b]) @ g.T - move(wanted, poses[a])) for a, b, g, wanted, weight in rows
        ]
        return np.concatenate(errors).ravel() / np.sqrt(len(points[0]))

    first = [
        (np.zeros(3) if np.linalg.norm(skew_part(R)) < 1e-9 else unit(skew_part(R)) * np.radians(angle_of(R)), t)
        for R, t in start
    ]
    solution = least_squares(residuals, np.ravel(first), method="lm", max_nfev=max_evaluations)
    return poses_of(solution.x), float(np.sqrt((solution.fun**2).sum() / len(terms)))

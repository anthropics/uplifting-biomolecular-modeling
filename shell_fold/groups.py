# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Point groups and Caspar-Klug quasi-symmetry."""

import itertools

import numpy as np
from scipy.spatial import ConvexHull, cKDTree
from scipy.spatial.transform import Rotation

W = np.exp(1j * np.pi / 3)
HOME = (1 + W) / 6  # A subunit's position on a flat hexagonal net.
# Moves (sixths of a turn, shift) from that subunit to its neighbors, nearest first.
MOVES = sorted(
    ((k, a + b * W) for k in range(6) for a in range(-3, 4) for b in range(-3, 4)),
    key=lambda m: abs(HOME * W ** m[0] + m[1] - HOME),
)[:60]


def rotations(name):
    """Return the rotations of "T", "O", "I", "C<n>" or "D<n>", with the identity first."""
    ops = Rotation.create_group(name).as_matrix()
    return ops[np.argsort(-np.trace(ops, axis1=1, axis2=2), kind="stable")]


def normal(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def lattice(T):
    """Return Caspar-Klug indices (h, k) of T, or None if none exist."""
    return next(((h, k) for h in range(1, T + 1) for k in range(h + 1) if h * h + h * k + k * k == T), None)


def handed(T):
    h, k = lattice(T) or (0, 0)
    return 0 < k < h


def patch(T):
    """Return rotations from a subunit on the z axis to its neighbors on a hexagonal net."""
    edge, turns = np.sqrt(4 * np.pi / (5 * np.sqrt(3) * T)), []
    for k, shift in MOVES:
        v = edge * (shift / (1 - W**k) - HOME if k else shift)
        towards = np.array([-v.imag, v.real, 0])
        turns.append(Rotation.from_rotvec(towards).apply([0, 0, k * np.pi / 3]) if k else towards)
    return Rotation.from_rotvec(turns).as_matrix()


def mesh(h, k):
    """Return an icosahedral face, and the corners a, b, c of each subunit's triangle, with a the nearest."""
    ops = rotations("I")
    turns = Rotation.from_matrix(ops).as_rotvec()
    corners = normal(turns[np.isclose(np.linalg.norm(turns, axis=1), 2 * np.pi / 5)])
    face = corners[ConvexHull(corners).simplices[0]]
    face = face if np.linalg.det(face) > 0 else face[::-1]
    steps = np.array(list(itertools.product(range(-h - k, h + k + 1), repeat=2))) @ np.linalg.inv([[h, k], [-k, h + k]])
    shares = np.c_[1 - steps.sum(1), steps]
    points = normal(shares[(shares > -1e-6).all(1)] @ face @ ops).reshape(-1, 3)
    points = np.delete(points, [j for _, j in cKDTree(points).query_pairs(1e-4)], 0)
    triangles = [t if np.linalg.det(t) > 0 else t[::-1] for t in points[ConvexHull(points).simplices]]
    return face, *np.concatenate([np.roll(triangles, i, 1) for i in range(3)]).transpose(1, 0, 2)


def places(h, k):
    """Return the rotations of the T subunits in one icosahedral asymmetric unit."""
    ops, (face, a, b, c) = rotations("I"), mesh(h, k)
    z = normal(4 * a + b + c)
    y = normal(np.cross(z, b - a))
    chosen = []
    for i in np.argsort(-z @ (face[0] + 0.01 * face[1] + 0.003 * face[2])):
        if not chosen or (z[i] @ ops @ z[chosen].T).max() < 1 - 1e-6:
            chosen.append(i)
    return np.stack([np.cross(y, z), y, z], -1)[chosen]


def neighbors(h, k, places):
    """Return the subunit (rotation * T + place) that each move leads to from each place, by walking the lattice."""
    _, a, b, c = mesh(h, k)
    subunit = cKDTree((rotations("I")[:, None] @ places)[..., 2].reshape(-1, 3)).query(normal(4 * a + b + c))[1]
    # One step goes to the next subunit around a hexamer or pentamer, or around a triangle.
    ring, triangle = cKDTree(np.c_[a, b]).query([np.c_[a, c], np.c_[b, c]])[1]
    steps = (1, 0, ring), (-1, 0, ring.argsort()), (2, 1, triangle), (-2, W, triangle.argsort())
    found = {0: subunit.argsort()[: len(places)]}
    for (n, (turn, shift)), (sixths, ahead, step) in itertools.product(enumerate(MOVES), steps):
        for m in np.flatnonzero(np.isclose(MOVES, ((turn + sixths) % 6, shift + ahead * W**turn)).all(1)):
            found.setdefault(m, step[found[n]])
    return subunit[[found[n] for n in range(len(MOVES))]].T

# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Build both halves of a vault, with heavy atoms, from one C-alpha trace."""

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.spatial import cKDTree

from .ring import copies
from .structure import FLIP, dihedral, kabsch, turn

RIM = 0.75  # Height of the lowest C-alpha above the waist.


def upright(x):
    """Put the trace in a standard pose so `fit_waist` does not depend on input orientation."""
    x = x * FLIP if x[0, 2] > x[-1, 2] else x
    return x @ turn(-np.arctan2(x[:, 1].mean(), x[:, 0].mean())).T + [0, 0, RIM - x[:, 2].min()]


def fit_waist(x, n):
    """Rotate the trace to whichever of 40 angles keeps the two halves furthest apart."""
    rim = x[x[:, 2] < 20.0]
    upper, angles = cKDTree(copies(rim, n).reshape(-1, 3)), np.arange(40) * (2 * np.pi / n) / 40
    angle = max(angles, key=lambda angle: upper.query((rim * FLIP) @ turn(angle).T)[0].min())
    return x @ turn((np.pi / n - angle) / 2).T


def both_halves(xyz, n):
    upper = copies(xyz, n)
    return np.concatenate([upper, (upper * FLIP) @ turn(np.pi / n).T])


def peptides(atoms):
    n, ca, c = (atoms.select(atoms.name == name) for name in ("N", "CA", "C"))
    if not len(n.xyz) == len(ca.xyz) == len(c.xyz):
        return np.zeros(0), np.zeros(0), np.zeros(0, bool)
    i = np.flatnonzero(np.diff(ca.number) == 1)
    return (
        np.linalg.norm(c.xyz[i] - n.xyz[i + 1], axis=1),
        np.abs(dihedral(ca.xyz[i], c.xyz[i], n.xyz[i + 1], ca.xyz[i + 1])),
        ca.residue[i + 1] == "PRO",
    )


def bad_peptides(atoms):
    _, omega, proline = peptides(atoms)
    return int(np.where(omega < 30, ~proline, omega <= 150).sum())


def morph(atoms, x):
    ca, xyz = atoms.ca(), atoms.xyz.copy()
    for k, number in enumerate(ca.number):
        window, residue = slice(max(0, k - 2), k + 3), atoms.number == number
        rotation, shift = kabsch(ca.xyz[window], x[window])
        xyz[residue] = xyz[residue] @ rotation + shift
    return atoms._replace(xyz=xyz)


def faults(atoms, xyz):
    if (atoms.name == "CA").all():
        return None, None
    return int(cKDTree(xyz[0]).count_neighbors(cKDTree(xyz[1:].reshape(-1, 3)), 2.2)), int(
        (peptides(atoms)[0] > 2.0).sum()
    )


def outline(ca):
    """Return the side profile in nm as rows of (height, max radius)."""
    ca = ca.reshape(-1, 3) / 10
    edges = np.arange(np.floor(ca[:, 2].min() / 0.25) * 0.25, ca[:, 2].max() + 0.25, 0.25)
    height, radius = edges[:-1] + 0.125, np.zeros(len(edges) - 1)
    np.maximum.at(radius, np.digitize(ca[:, 2], edges[1:-1]), np.hypot(ca[:, 0], ca[:, 1]))
    return np.c_[height, maximum_filter1d(np.interp(height, height[radius > 0], radius[radius > 0]), 7, mode="nearest")]

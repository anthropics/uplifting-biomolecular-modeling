# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Geometry of the 60 symmetric sites.

A window is five sites, one per input chain, in order.
"""

import itertools

import numpy as np


def best_rotation(P, Q):
    U, _, Vt = np.linalg.svd(P.T @ Q)
    return Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T


def kabsch(P, Q):
    P, Q = np.asarray(P, np.float64), np.asarray(Q, np.float64)
    R = best_rotation(P - P.mean(0), Q - Q.mean(0))
    t = Q.mean(0) - R @ P.mean(0)
    return R, t, float(np.sqrt(((P @ R.T + t - Q) ** 2).sum(1).mean()))


def angle_between(R1, R2):
    return np.degrees(np.arccos(np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)))


def site_group(sites):
    """Return the symmetry of the sites as `(rotations, images, center)`."""

    def frame(i, j):
        return np.stack([v[i], v[j], np.cross(v[i], v[j])])

    sites = np.asarray(sites, np.float64)
    v = sites - sites.mean(0)
    neighbours = np.argsort(np.linalg.norm(v[:, None] - v[None], axis=2))[:, 1:6]
    rotations, images = [], []
    for i in range(len(v)):
        for j in neighbours[i]:
            R = best_rotation(frame(0, neighbours[0, 0]), frame(i, j))
            distance = np.linalg.norm((v @ R.T)[:, None] - v[None], axis=2)
            if distance.min(1).max() < 0.01:
                break
        else:
            raise ValueError("the sites are not symmetric")
        rotations.append(R)
        images.append(distance.argmin(1))
    return np.array(rotations), np.array(images), sites.mean(0)


def match_window(sites, patch, ca, n_candidates):
    """Return (window, rmsd, unambiguous) for the best fit of five chains [5, atoms, 3]."""
    centres = patch.mean(1) - patch.mean(1).mean(0)
    candidates = np.argsort(np.linalg.norm(sites - sites[0], axis=1))[1 : n_candidates + 1].tolist()
    fits = []
    for others in itertools.permutations(candidates, 4):
        window = [0, *others]
        target = sites[window] - sites[window].mean(0)
        R, _, rmsd = kabsch(centres * np.sqrt((target**2).sum() / max((centres**2).sum(), 1e-12)), target)
        fits.append((rmsd, window, R))
    fits.sort(key=lambda fit: fit[0])

    rotations, _, _ = site_group(sites)
    turns = [kabsch(patch[0, ca], chain[ca])[0] for chain in patch[1:]]
    least, close = fits[0][0], []
    for rmsd, window, R in itertools.takewhile(lambda fit: fit[0] < least + 3, fits):
        angles = [angle_between(R @ turn @ R.T, rotations[site]) for turn, site in zip(turns, window[1:])]
        close.append((angles, rmsd, window))
    _, rmsd, window = min(
        (np.linalg.norm(angles), rmsd, window) for angles, rmsd, window in close if rmsd <= least + 0.5
    )
    # Distinct sites' rotations differ by at least 72 degrees.
    same_rotations = [other for angles, _, other in close if max(angles) < 36]
    return window, rmsd, same_rotations == [window]

# TM-align
#
# References to cite:
# Y Zhang, J Skolnick. Nucl Acids Res 33, 2302-9 (2005)
#
# DISCLAIMER:
#  Permission to use, copy, modify, and distribute the Software for any
#  purpose, with or without fee, is hereby granted, provided that the
#  notices on the head, the reference information, and this copyright
#  notice appear in all copies or substantial portions of the Software.
#  It is provided "as is" without express or implied warranty.
#
# Adapted from TM-align's TMalign.cpp. LICENSE has that file's whole header, from version 20190822.
#
# Modified by Anthropic PBC (last changed 2026-12-12): the search is a shorter NumPy version that
# starts only from fragments and has no gap penalty.
"""Sequence-independent structural alignment of two C-alpha traces.

The score and its two distance scales are those of TM-align (Zhang and Skolnick, Nucleic Acids Res.
33, 2302, 2005).
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from vault_shell.structure import kabsch

FRAGMENT = 20


def match_in_order(scores):
    """Return the best-scoring order-preserving matching of rows to columns."""
    total = np.zeros((scores.shape[0] + 1, scores.shape[1] + 1))
    for i, row in enumerate(scores):
        total[i + 1, 1:] = np.maximum.accumulate(np.maximum(total[i, :-1] + row, total[i, 1:]))
    matches, j = [], scores.shape[1]
    for i in range(len(scores), 0, -1):
        if total[i, j] > total[i - 1, j]:
            j = np.searchsorted(total[i], total[i, j]) - 1
            matches.append((i - 1, j))
    return np.array(matches[::-1]).T


def seeds(moving, fixed, count):
    """Yield superpositions of sampled `moving` fragments onto their best matches in `fixed`."""
    targets = np.stack([fixed[k : len(fixed) - FRAGMENT + k + 1] for k in range(FRAGMENT)], axis=1)
    centred = targets - targets.mean(1, keepdims=True)
    for start in range(0, len(moving) - FRAGMENT + 1, 10):
        fragment = moving[start : start + FRAGMENT]
        covariance = (fragment - fragment.mean(0)).T @ centred
        values = np.linalg.svd(covariance, compute_uv=False)
        misfit = (centred**2).sum((1, 2)) - 2 * (
            values[:, 0] + values[:, 1] + np.sign(np.linalg.det(covariance)) * values[:, 2]
        )
        yield from (kabsch(fragment, targets[k]) for k in np.argsort(misfit)[:count])


def align(moving, fixed):
    """Return (TM-score normalized by len(moving), rotation, moving indices, fixed indices)."""
    d0 = 1.24 * (len(moving) - 15) ** (1 / 3) - 1.8
    tree = cKDTree(fixed)

    def score(distance):
        return 1 / (1 + (distance / d0) ** 2)

    def refine(rotation, shift):
        found = (0.0,)
        for _ in range(20):
            distance = cdist(moving @ rotation + shift, fixed)
            i, j = match_in_order(score(distance))
            d = distance[i, j]
            near, core = d < 1.5 * len(moving) ** 0.3 + 3.5, d <= max(d0 + 1, np.sort(d)[:4][-1])
            if (tm := score(d[near]).sum() / len(moving)) <= found[0] + 1e-4:
                break
            found = tm, rotation, i[near], j[near]
            rotation, shift = kabsch(moving[i[core]], fixed[j[core]])
        return found

    motions = sorted(
        seeds(moving, fixed, 20), key=lambda motion: -score(tree.query(moving @ motion[0] + motion[1])[0]).sum()
    )
    return max((refine(*motion) for motion in motions[:16]), key=lambda found: found[0])

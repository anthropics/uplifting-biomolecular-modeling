# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Score how well the model supports a symmetric assembly."""

from types import SimpleNamespace

import numpy as np
from scipy.ndimage import convolve1d, maximum_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def between(unit, points, within):
    """Return (residue, op, residue) for close pairs across chains or symmetry copies."""
    middle = points.mean(0)
    reach, seen = (
        np.linalg.norm(points - middle, axis=1).max() + within,
        ((middle - unit.shifts)[:, None] @ unit.ops)[:, 0],
    )
    g, j = np.nonzero(cdist(seen, points) < reach)
    others = (unit.ops[g] @ points[j, :, None])[..., 0] + unit.shifts[g]
    near = cKDTree(points).sparse_distance_matrix(cKDTree(others, balanced_tree=False), within, output_type="ndarray")
    i, g, j = near["i"], g[near["j"]], j[near["j"]]
    other = (g > 0) | (unit.chain[i] != unit.chain[j])
    return i[other], g[other], j[other]


def weakest(unit, kinds, strength):
    """Return the weakest interface strength needed to connect all or most of the assembly, or 0."""
    size, m, edges = len(unit.ops) * len(unit.entities), len(unit.entities), np.zeros((2, 0), int)
    for i in np.argsort(-strength):
        start, end = np.nonzero((unit.relative == kinds[i, 1]) & unit.known)
        edges = np.c_[edges, [start * m + kinds[i, 0], end * m + kinds[i, 2]]]
        parts = connected_components(coo_matrix((np.ones(edges.shape[1]), tuple(edges)), (size, size)), directed=False)[
            1
        ]
        if np.bincount(parts).max() >= (0.6 if unit.T else 0.8 if unit.shifts.any() else 1) * size:
            return strength[i]
    return 0.0


def expected(shell, pooled):
    """Average the contact map `pooled` over the weakest interface the assembly needs."""
    unit, cb = shell.unit, shell.x[shell.unit.cb]
    i, g, j = between(unit, cb, 8)
    kinds, which = np.unique(np.c_[unit.chain[i], g, unit.chain[j]], axis=0, return_inverse=True)
    # Skip same-entity contacts whose residue pair is also close within one chain.
    like = np.take(unit.entities, unit.chain[i]) == np.take(unit.entities, unit.chain[j])
    telling = ~like | (np.linalg.norm(cb[i] - cb[i + like * (unit.kind[j] - unit.kind[i])], axis=1) > 10)
    return weakest(
        unit,
        kinds,
        np.bincount(which, pooled[unit.kind[i], unit.kind[j]] * telling) / (np.bincount(which, telling) + 10),
    )


def closed(shell):
    """Score the fraction of directions from the center that the shell covers, favoring thin shells."""
    unit, cb = shell.unit, shell.x[shell.unit.cb]
    r, rays = np.linalg.norm(cb, axis=1), unit.directions(1000, np.random.default_rng(0)) * np.sign(cb[:, 2].mean())
    return (cKDTree(unit.copies(cb / r[:, None]).reshape(-1, 3)).query(rays)[0] < 4 / r.mean()).mean() - np.log(
        r.std()
    ) / 4


def mark(unit, x):
    """Return a geometric fingerprint for comparing assemblies."""
    x = x - x.mean(0) * [0, 0, unit.cyclic]
    some = np.array(
        [c[np.linspace(0, len(c) - 1, 18).astype(int)[1:-1]] for c in np.split(x[unit.ca], unit.first[1:-1])]
    )
    m, kinds, height = (
        len(some),
        [np.equal(unit.entities, e) for e in sorted(set(unit.entities))],
        np.linalg.norm(some[..., : 3 - unit.shifts.any()], axis=-1),
    )
    d = cdist(unit.copies(some.reshape(-1, 3)).reshape(-1, 3), some.reshape(-1, 3)).reshape(-1, m, 16, m, 16)
    d[0, np.arange(m), :, np.arange(m)] = np.inf
    nearest = [
        np.sort(d[:, a].reshape(-1, 16, m, 16), 0)[: min(6, len(d) - 1), :, b].mean(2) for a in kinds for b in kinds
    ]
    return np.array(nearest), np.array([height[a].mean(0) - height.mean() for a in kinds])


def alike(a, b):
    return np.exp(-max((np.abs(x - y).mean() / 2) ** 2 for x, y in zip(a.mark, b.mark)))


def sighted(crop, close, i, g, j):
    token, ops, depth = np.full((len(crop.unit.ops), len(crop.unit.ca)), -1), np.unique(crop.op), np.r_[crop.depth, 0]
    token[crop.op, crop.res] = np.arange(len(crop.res))
    a, b = token[ops[:, None], i], token[crop.unit.products()[0][ops][:, g], j]
    return (depth[a] * depth[b] * [(close[a, b] + close[b, a]) / 2, np.ones(a.shape)]).sum(1)


def judged(crops, x, singly=False):
    """Score the assembly built from the unit's coordinates `x` with the confidence head.

    `.close` holds per-contact confidence only when `singly` is true.
    """
    unit, seen = crops[0].unit, np.c_[[0, 0.05]]
    i, g, j = between(unit, x[unit.cb], 10)
    kinds, which, contacts = np.unique(
        np.c_[unit.chain[i], g, unit.chain[j]], axis=0, return_inverse=True, return_counts=True
    )
    sums, plddt = (
        np.zeros((len(unit.entities), len(unit.ops), len(unit.entities), 2)),
        np.full((len(unit.chain), 2), [0, 1e-6]),
    )
    for crop in crops:
        placed = crop.place(x)
        found = crop.view.confidence(placed - placed.mean(0))
        w, op, chain = (
            np.eye(len(crop.pieces))[crop.piece] * crop.depth[:, None],
            crop.op[crop.starts],
            unit.chain[crop.res[crop.starts]],
        )
        close = w.T @ found["close"] @ w
        np.add.at(
            sums,
            (chain[:, None], unit.relative[np.ix_(op, op)], chain),
            np.stack([(close + close.T) / 2, np.outer(w.sum(0), w.sum(0))], -1),
        )
        np.add.at(plddt, crop.res, np.c_[found["plddt"] * crop.depth, crop.depth])
        seen = seen + (singly and sighted(crop, found["close"], i, g, j))
    close, weight = sums[*kinds.T].T
    strength, plddt = close / (weight + 0.5) * contacts / (contacts + 10), plddt[:, 0] / plddt[:, 1]
    link, clashes = weakest(unit, kinds, strength), len(between(unit, x[unit.ca], 3.5)[0]) / len(unit.ca)
    score = (link + strength @ contacts**0.5 / max((contacts**0.5).sum(), 1) + plddt.mean()) / 3 - clashes
    if not np.isfinite(score):
        raise FloatingPointError("The confidence score is NaN or infinite.")
    interfaces = dict(
        kinds=kinds, contacts=contacts, strength=strength, pairs=(i, g, j), which=which, close=seen[0] / seen[1]
    )
    return SimpleNamespace(
        unit=unit, x=x, score=score, plddt=plddt, link=link, clashes=clashes, mark=mark(unit, x), **interfaces
    )


def tangled(chains, unit, X, on_average=False):
    """Mark the flawed residues [copies, residues] of stretches with many clashes or bad peptide bonds."""
    residue, found = unit.residue + len(unit.ca) * np.c_[: len(X)], np.zeros((len(X), len(unit.ca)), bool)
    pairs = residue.ravel()[cKDTree(X.reshape(-1, 3), balanced_tree=False).query_pairs(1.9, output_type="ndarray")]
    overlaps = np.isin(residue, pairs[np.ptp(pairs, 1) > 1])
    for e, at in zip(unit.entities, np.searchsorted(unit.residue, unit.first)):
        C, N = (at + np.flatnonzero(chains[e].name == name) for name in "CN")
        bad = overlaps[:, C]
        bad[:, :-1] |= abs(np.linalg.norm(X[:, C[:-1]] - X[:, N[1:]], axis=-1) - 1.33) > 0.1
        count = convolve1d(1 * bad, np.ones(12), mode="constant")
        # Twelve copies are enough, and in a helix the first ones are nearest the middle.
        found[:, unit.residue[C]] = bad & (maximum_filter1d(count[:12].mean(0) if on_average else count, 12) >= 6)
    return found

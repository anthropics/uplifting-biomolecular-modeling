# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Regrow a ring's uncertain chain ends, or stack it on a flipped copy of itself."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import crops, sampler

# Residues added per step, and how far past the kept ends the crop reaches.
# With larger values, a lone helix folds back on itself.
STEP, AHEAD = 24, 60


def surest(rings):
    return max(rings, key=lambda ring: ring.sure)


def held(unit, x, kept, own, others):
    crop = crops.Crop(unit, *np.nonzero(np.outer(unit.ops[:3, 2, 2] > 0, kept)), None)
    crop.trust, crop.view = (
        np.where(crop.op, others, own),
        SimpleNamespace(denoise=lambda *_, y=crop.place(np.stack([x, x])): y),
    )
    return crop


def onto(search, crop, ring, new, own, others):
    """Yield two folds of a crop guided by symmetry and the ring."""
    unit, kept = crop.unit, ring.kept | new
    for x in sampler.sample(
        [held(unit, ring.x, ring.kept, 1.1, 1 if ring.kept.all() else 0.2), crop],
        sampler.levels(22, 800),
        search.rng,
        scale=6.0,
    ):
        y = crop.place(x)
        found = crop.view.confidence(y - y.mean(0))
        close = found["close"][own] * (crop.piece[own, None] != crop.piece)
        clashes = (cKDTree(unit.copies(x[unit.ca[kept]]).reshape(-1, 3)).query(y[crop.ca[own]], [2])[0] < 3.3).mean()
        yield SimpleNamespace(
            x=x, kept=kept, sure=(found["plddt"][own].mean() + np.sort(close * others)[:, -60:].mean()) / 2 - clashes
        )


def extend(search, engine, unit, ring):
    number = np.c_[np.arange(len(unit.ca)) + 10_000 * unit.chain]
    ahead, root = cKDTree(number[ring.kept]).query(number)
    ca = np.where(np.c_[ahead <= AHEAD], ring.x[unit.ca[ring.kept]][root], np.nan)
    op, res, depth = crops.nearest(unit.copies(ca), search.rng.choice(ca[ahead == 1]), 1024)
    new = ~ring.kept & (ahead <= STEP) & np.isin(root, root[res[depth > 0.8]])
    crop = search.look(
        engine,
        crops.Crop(unit, op, res, depth * np.where(ahead[res], depth, 1) / np.maximum(1, ahead[res] / STEP) ** 4),
        1,
    )
    return surest(onto(search, crop, ring, new, new[res] & (depth > 0.8), True))


def stack(search, engine, ring, afresh=False):
    unit, x, over = search.unit, ring.x, search.unit.ops[:, 2, 2] < 0
    if afresh:
        x = Rotation.from_euler("xz", [np.pi * search.rng.integers(2), search.rng.uniform(0, 7)]).apply(x)
        a, b = x[unit.ca], unit.copies(x[unit.ca])[over].reshape(-1, 3)
        pairs = cKDTree(a[:, :2]).sparse_distance_matrix(cKDTree(b[:, :2]), 6, output_type="ndarray")
        x[:, 2] += (
            np.sort(b[pairs["j"], 2] - a[pairs["i"], 2] + np.sqrt(36 - pairs["v"] ** 2))[-12:].min(
                initial=6 - 2 * a[:, 2].min()
            )
            / 2
        )
    d, j = cKDTree(b := unit.copies(x[unit.ca])[over].reshape(-1, 3)).query(x[unit.ca])
    i = search.rng.choice(np.argsort(d)[:8])
    crop = search.look(
        engine, crops.Crop(unit, *crops.nearest(unit.copies(x[unit.ca]), (x[unit.ca[i]] + b[j[i]]) / 2, 640)), 1
    )
    return surest(onto(search, crop, ring, ring.kept, np.argsort(crop.depth * ~over[crop.op])[-100:], over[crop.op]))


def stacked(search, engine, x):
    return surest(
        stack(search, engine, stack(search, engine, SimpleNamespace(x=x, kept=search.unit.chain >= 0), True))
        for _ in range(10)
    ).x


def trimmed(unit, plddt, share):
    """Mark each chain's most confident stretch, or the whole chain if that stretch is short."""
    kept = unit.chain < 0
    for own in np.split(np.arange(len(kept)), unit.first[1:-1]):
        sums = np.r_[0, np.cumsum(plddt[own] - np.quantile(plddt, share))]
        last = (sums - np.minimum.accumulate(sums)).argmax()
        some = own[sums[: last + 1].argmin() : last]
        kept[some if len(some) > STEP else own] = True
    return kept


def regrown(search, engine, shell):
    """Return the shell's coordinates with uncertain chain ends regrown step by step."""
    ring = SimpleNamespace(x=shell.x, kept=trimmed(shell.unit, shell.plddt, search.rng.uniform(0.3, 0.7)))
    while not ring.kept.all():
        ring = extend(search, engine, shell.unit, ring)
    return ring.x

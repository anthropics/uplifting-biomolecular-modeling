# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Find the interfaces a model predicts for crops of random chain stretches."""

import itertools
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from . import crops, sampler

CORNERS = 8 * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
APART = (
    "No interface was predicted between copies of the proteins. If they do form a shell or ring, set 'group' and "
    "'copies' in the target file."
)


def cut(unit, tokens, whole, rng):
    """Build a crop of `whole` copies of `unit`, filled to `tokens` with random chain stretches."""
    kept = [np.arange(len(unit.ca))] * whole
    while (room := tokens - sum(map(len, kept))) > 0:
        a, b = unit.first[rng.choice(unit.chain) + np.arange(2)]
        n = min(b - a, room, max(12, int(min(b - a, 400) * rng.uniform(0.15, 0.45 if whole else 0.6))))
        kept.append(np.clip(rng.integers(a, b) - n // 2, a, b - n) + np.arange(n))
    return crops.Crop(
        unit, np.repeat(np.arange(len(kept)), [len(k) for k in kept]), np.concatenate(kept), None, whole * len(unit.ca)
    )


def read(crop, y):
    """Extract a fold's interfaces as (confidence, 16 residues per side, atoms)."""
    found, unit, seen = crop.view.confidence(y - y.mean(0)), crop.unit, []
    pairs = cKDTree(y[crop.cb]).query_pairs(10, output_type="ndarray").T
    pieces, close = crop.piece[pairs], np.asarray_chkfinite(found["close"][*pairs] + found["close"].T[*pairs]) / 2
    for p, q in np.unique(pieces[:, pieces[0] != pieces[1]], axis=1).T:
        own, w = (pieces[0] == p) & (pieces[1] == q), np.zeros(len(crop.res))
        np.maximum.at(w, pairs[:, own].ravel(), np.tile(close[own] ** 2, 2))
        sides = np.array([sampler.spread((w + 0.02 * w.max()) * (crop.piece == piece), 16) for piece in (p, q)])
        if own.sum() >= 5:
            seen.append(
                (
                    close[own].sum() / (own.sum() + 3),
                    unit.kind[crop.res[sides]],
                    y[np.c_[crop.ca[sides], crop.cb[sides]]],
                )
            )
    return SimpleNamespace(seen=seen, x=y[: len(unit.residue)] if crop.whole else None)


def neighbours(unit, x, folds, most=20):
    """Rank interfaces by confidence and frequency across folds."""
    if not any(f.seen for f in folds):
        raise RuntimeError(APART)
    fold, w, kind, y = map(np.array, zip(*((n, *sight) for n, f in enumerate(folds) for sight in f.seen)))
    rows = []
    for chains in map(np.array, itertools.product(range(len(unit.entities)), repeat=2)):
        res = kind - unit.kind[unit.first[chains], None]
        fit = ((res[..., 0] >= 0) & (res[..., 0] < np.diff(unit.first)[chains])).all(1)
        own = np.float64(x[np.c_[unit.ca, unit.cb][res[fit] + unit.first[chains, None]].mT.reshape(-1, 2, 32)])
        R, t = sampler.superpose(own, y[fit])
        bent = ((own @ R + t - y[fit]) ** 2).sum(-1).mean((1, 2))
        rows.append(
            (
                fold[fit],
                w[fit] ** 2.5 / (1 + bent / 16),
                R[:, 1] @ R[:, 0].mT,
                (t[:, 1] - t[:, 0]) @ R[:, 0].mT,
                own[:, 1].mean(1, keepdims=True) + CORNERS,
                np.full(fit.sum(), (2**chains).sum()),
            )
        )
    fold, w, R, t, A, pair = rows = [np.concatenate(v) for v in zip(*rows)]
    w *= ((A @ R + t - A) ** 2).sum(-1).mean(1) > 100  # Ignore transforms that leave the unit nearly in place.
    fold, w, R, t, A, pair = (v[sorted(np.argsort(-w)[:1500], key=fold.item)] for v in rows)
    M, B, A = (
        np.stack([np.concatenate([R, t], 1), np.concatenate([R.mT, -t @ R.mT], 1)]),
        A @ R + t,
        np.insert(A, 3, 1, -1),
    )
    off = (
        (A.mT @ A).reshape(-1, 16) @ (M @ M.mT).reshape(2, -1, 16).mT
        - 2 * (A.mT @ B).reshape(-1, 12) @ M.reshape(2, -1, 12).mT
        + (B**2).sum((1, 2))[:, None]
    ) / 4
    like, out = np.exp(-off.min(0) / 50) * (pair[:, None] == pair), []
    while len(out) < most and w.any():
        total = np.maximum.reduceat(like * w, np.unique(fold, return_index=True)[1], 1).sum(1) * (w > 0)
        i = total.argmax()
        mean = np.average(M[off[:, i].argmin(0), range(len(w))], 0, like[i] * w)
        doubt = 0.5 if np.trace(mean) < -0.9 else 1
        out.append(
            (
                doubt * (total[i] / len(folds)) ** 0.4,
                A[i, :, :3],
                A[i].mean(0) @ mean + CORNERS @ sampler.nearest_rotation(mean[:3]),
                pair[i],
            )
        )
        w = w * (like[i] < 0.1)
    if not out:
        raise RuntimeError(APART)
    return [np.array(v) for v in zip(*out)]

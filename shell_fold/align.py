# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Align predicted chains to a reference by structure and sequence profile."""

import functools

import numpy as np
import torch
from scipy.spatial.distance import cdist

from . import engines

OPEN, EXTEND = 1.0, 0.02  # Gap open and extension penalties, scaled so a superposed residue pair scores 1.


def encode(sequence):
    return np.int32(["ARNDCQEGHILKMFPSTWYV".find(letter) % 21 for letter in sequence])


def profile(rows):
    rows = rows[..., None] == np.arange(20)
    f = np.tensordot((rows / (rows.sum(0) * rows.any(0).sum(1, keepdims=True)).clip(1)).sum((1, 2)), rows, 1) + 1e-6
    f /= f.sum(1, keepdims=True)
    seen = np.exp(-1.5 * (f * np.log(f)).sum(1).mean())
    return np.c_[0.2 * np.log2((seen * f / (0.7 * f.mean(0) + 0.015) + 1.5) / (seen + 1.5)), np.full(len(f), -0.1)]


def path(S):
    """Return the best local alignments for scores S [..., n, m] as (each row's column or -1, score)."""
    j, rows, M, pairs = torch.arange(S.shape[-1], device=S.device), S.unbind(-2), [], []
    m = gapped = 0 * rows[0]
    for s in rows:
        M.append(m := s + torch.nn.functional.pad(m.maximum(gapped - OPEN)[..., :-1], (1, 0)).clip(0))
        gapped = torch.maximum(gapped - EXTEND, (m + EXTEND * j).cummax(-1).values - EXTEND * j)
    score = functools.reduce(torch.maximum, M).amax(-1)
    at, skipped, wanted = len(j), 0, score[..., None]
    for m, s in zip(M[::-1], rows[::-1]):
        gap = skipped + at - 1 - j
        gives, k = torch.where(j < at, m - (gap > 0) * (at < len(j)) * (OPEN + EXTEND * gap), -1).max(-1, True)
        hit = (gives > wanted - 2e-3) & (wanted > 2e-3)
        at, skipped, wanted = k.where(hit, at), ~hit * (skipped + 1), (m - s).gather(-1, k).where(hit, wanted)
        pairs.append(k.where(hit, -1))
    return torch.cat(pairs[::-1], -1), score


def laid(x, y, w):
    w = ((w + 1e-9) / (w + 1e-9).sum(-1, True))[..., None]
    x, middle = x - (w * x).sum(-2, True), (w * y).sum(-2, True)
    u, _, vt = torch.linalg.svd((w * x).mT @ (y - middle))
    u[..., 2] *= torch.linalg.det(u @ vt)[..., None]
    return x @ u @ vt + middle


def fragments(x, sure, y, width, count=32):
    def shape(c, starts):
        f = engines.padded(c, len(c) + width)[starts[:, None] + np.linspace(0, width - 1, 9).astype(int)]
        return np.linalg.norm(f[:, None] - f[:, :, None], axis=3).reshape(len(f), -1)

    starts = np.searchsorted(sure.cumsum(), (np.arange(count) + 0.5) / count * sure.sum()) - width // 2
    starts = starts.clip(0, len(x) - width)
    offset = np.arange(len(x)) - starts[:, None]
    # A chain shorter than `width` has no shape.
    likest = cdist(shape(x, starts) * (len(x) >= width), shape(y, np.arange(len(y) + 1))).argmin(1)
    return np.where((offset >= 0) & (offset < width), (offset + likest[:, None]).clip(max=len(y)), -1)


def _best(x, sure, odds, y, letters, seeds):
    """Refine the seed alignments [chains, F, seeds, L], and return them with their scores."""
    by_letters = odds.T[letters].where(letters[..., None] >= 0, -9).mT[:, None, None]
    pairs = torch.cat([path(by_letters)[0].expand_as(seeds[:, :, :1]), seeds], 2)
    x, sure, y = x.swapaxes(0, 1)[:, None], sure.T[:, None], y[:, None, None]
    for scale in max(3, 1.24 * np.cbrt(len(odds) - 15) - 1.8) * np.array([1.5, 1, 1, 1, 1]):
        near = lambda a, b: 1 / (1 + sum((a[..., k] - b[..., k]) ** 2 for k in range(3)) / scale**2)
        paired, w = y.take_along_dim(pairs[..., None] % y.shape[-2], -2), 1
        for _ in range(3):
            moved = laid(x, paired, w * sure * (pairs >= 0))
            w = near(moved, paired) ** 2
        pairs, scores = path(sure[..., None] * near(moved[..., None, :], y[..., None, :, :]) + by_letters)
    return pairs.cpu().numpy(), scores.cpu().numpy()


def align(folds, sure, odds, chains):
    """Map each key of `chains` to (score, best fold index, each residue's index in that chain or -1).

    `folds` [L, F, 3] holds C-alphas with weights `sure` [L, F]. A chain is (C-alphas or NaN, letters).
    """
    have = {k: np.flatnonzero(np.isfinite(y[:, 0])) for k, (y, _) in chains.items()}
    left, found = sorted(chains, key=lambda k: -len(have[k])), {}

    def prepared(k, size):
        y, letters = (v[have[k]] for v in chains[k])
        y = np.float32(y - y.mean(0))
        seeds = [np.r_[fragments(x, w, y, 16), fragments(x, w, y, 40)] for x, w in zip(folds.swapaxes(0, 1), sure.T)]
        return engines.padded(y, size), engines.padded(letters + 1, size) - 1, seeds

    while left:
        size = len(have[left[0]]) + 1
        some, left = left[: (n := max(1, 2**23 // (sure.size * size)))], left[n:]  # About 2 GB of scores.
        given = *map(np.float32, (folds, sure, odds)), *map(np.stack, zip(*(prepared(k, size) for k in some)))
        for k, pairs, scores in zip(some, *_best(*(torch.tensor(v, device=engines.DEVICE) for v in given))):
            best = np.unravel_index(scores.argmax(), scores.shape)
            found[k] = scores[best], best[0], np.r_[have[k], -1][pairs[best]]
    return found

# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Refold disordered regions that clash or have bad peptide bonds."""

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.spatial import cKDTree

from . import crops, judge, sampler, search


def flaws(unit, x):
    """Return per-residue clash counts plus peptide bond error in 0.1 A."""
    X, error = (
        unit.copies(x),
        abs(np.linalg.norm(x[unit.ca[:-1] + 1] - x[unit.ca[1:] - 1], axis=1) - 1.33) * (np.diff(unit.chain) == 0),
    )
    g, j = np.nonzero(((X > x.min(0) - 2) & (X < x.max(0) + 2)).all(-1))
    d, near = cKDTree(X[g, j], balanced_tree=False).query(x, 8)
    overlaps = (d < 1.9) & ((g[near] > 0) | (abs(unit.residue[j[near]] - np.c_[unit.residue]) > 1))
    return np.bincount(unit.residue, overlaps.sum(1)) + np.r_[error // 0.1 + 1000 * (error > 1.5), 0]


def refolded(run, shell, X):
    """Return refolded X, or None if unchanged, no less tangled, or more than 0.01 worse."""
    if not (before := judge.tangled(run.chains, shell.unit, X, on_average=True).sum()):
        return None
    unit, rng, engine, sure = shell.unit, run.rng, run.engines[0], uniform_filter1d(shell.plddt, 5)
    flaw, loose = (
        flaws(unit, x := X[0]),
        (sure < 0.6) & (np.maximum.reduceat(np.minimum(sure, shell.plddt), unit.first[:-1]) > 0.7)[unit.chain],
    )
    for n in range(100):
        if not (odds := flaw * loose * (1 - sure) ** 4 * (uniform_filter1d(1.3 * (flaw > 0), 13) > sure)).any():
            break
        at, copies = rng.choice(len(odds), p=odds / odds.sum()), unit.copies(x[unit.ca])
        beyond = np.where(unit.chain == unit.chain[at], abs(np.arange(len(odds)) - at) - rng.choice([8, 16, 32]), 99)
        free = loose & (beyond <= 0) & (sure < max(0.4, sure[at] + 0.05))
        copies[:, free & (rng.random() < 0.5)], copies[0, beyond <= 6] = np.nan, x[unit.ca[at]]
        crop = run.look(engine, crops.Crop(unit, *crops.nearest(copies, x[unit.ca[at]], search.BALL)), 3, rows=n % 2)
        for y in sampler.sample([crop], sampler.levels(20, 80, 0.2), rng, x, Hold(crop, x, free[crop.res])):
            x, flaw = min((x, flaw), (y, flaws(unit, y)), key=lambda both: both[1].sum())
    if (x == X[0]).all():
        return None
    balls, moved = (
        [run.look(engine, ball, 3) for ball in crops.cover(unit, x[unit.ca], search.BALL, rng)],
        maximum_filter1d((x != X[0]).any(1)[unit.ca], 9),
    )
    Y = sampler.release(
        balls,
        x,
        sampler.levels(12, 2.0, 0.05),
        rng,
        held=np.where(np.c_[moved[unit.residue]], np.nan, X).reshape(-1, 3).T,
    )
    return (
        None
        if judge.judged(balls, Y[0]).score < judge.judged(balls, X[0]).score - 0.01
        or judge.tangled(run.chains, unit, Y, on_average=True).sum() >= before
        else Y
    )


class Hold:
    """Guide sampling of one crop, holding all but its free residues fixed."""

    def __init__(self, crop, x, free):
        self.crop, self.x, self.own, self.weight = (
            crop,
            x,
            (free & (crop.op == 0))[crop.token],
            (crop.depth * ~free + 1e-4)[crop.token],
        )

    def __call__(self, ys, sigma, afresh):
        (R, t), x = sampler.superpose(ys[0], self.crop.place(self.x), self.weight), np.stack([self.x] * 2)
        x[:, self.crop.atom[self.own]] = (ys[0] @ R + t)[:, self.own]
        return x, R[:, None], t

    def place(self, x):
        return [self.crop.place(x)]

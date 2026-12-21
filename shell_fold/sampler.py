# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Symmetry-guided diffusion on crops, refitting the symmetry axes to each network estimate."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from .judge import between
from .third_party.openfold3.steps import (
    STEP_SCALE,
    add_noise,
    denoise,
    displacement,
    levels,  # noqa: F401  # Other modules call it as sampler.levels.
    noise,
)

UP, LAST, TURNS = np.eye(3)[2], np.eye(4)[:, 3:], np.cross(np.eye(3), np.eye(3)[:, None]).mT.reshape(3, 9)
HELD = 36  # Views that keep their conditioning cache, about 0.4 GB each, between steps.


def nearest_rotation(m):
    u, _, vt = np.linalg.svd(m)
    u[..., 2] *= np.linalg.det(u @ vt)[..., None]
    return u @ vt


def moved(x, R, t=0):
    """Return x @ R + t, using a coordinate-major layout for speed."""
    return (R.mT @ x.mT).mT + t


def superpose(x, y, w=None):
    """Return (R, t) so that x @ R + t best fits y [..., n, 3]."""
    w = (np.ones(x.shape[-2], x.dtype) if w is None else w)[..., None, :]
    cx, cy = (w @ p / w.sum(-1, keepdims=True) for p in (x, y))
    R = nearest_rotation(w * (x - cx).mT @ (y - cy))
    return R, cy - cx @ R


def cross(p):
    return (p @ TURNS).reshape(*p.shape, 3)


def slopes(M, middle):
    """Return the pose Jacobian [..., 4, 3, 6] for a rotation about `middle` and a translation."""
    D = np.zeros((*M.shape, 6))
    D[..., :3], D[..., 3, :, 3:] = cross(M - LAST * middle), np.eye(3)
    return D


def stepped(M, middle, step):
    turn = Rotation.from_rotvec(step[..., :3].reshape(-1, 3)).as_matrix().reshape(*M.shape[:-2], 3, 3)
    return (M - LAST * middle) @ turn.mT + LAST * (middle + step[..., None, 3:])


def spread(w, n):
    return np.searchsorted(np.cumsum(w), (np.arange(n) + 0.5) / n * w.sum())


def screwed(R, z, screw):
    if z.any():
        R = Rotation.from_rotvec(np.outer(screw[:, :1] * z, UP)).as_matrix().reshape(len(screw), -1, 3, 3) @ R
    return R, ((1 + screw[:, 1:]) * z)[..., None] * UP


class Glue:
    """Fit a symmetric assembly to per-crop estimates, moving each crop rigidly."""

    def __init__(self, crops, scale=3.0, guide=None, radius=0):
        self.crops, self.unit, self.scale, self.guide, self.radius, self.screw = (
            crops,
            crops[0].unit,
            scale,
            guide,
            radius,
            np.zeros((1, 2)),
        )
        joined = lambda name: np.concatenate([getattr(c, name) for c in crops])
        self.owner = np.repeat(np.arange(len(crops)), [len(c.res) for c in crops])
        self.res, self.op, piece = joined("res"), joined("op"), joined("piece") + 1000 * self.owner
        self.weight = joined("trust") + 1e-4
        home, order = np.zeros(len(self.unit.chain), int), np.argsort(self.weight)
        home[self.res[order]] = order
        self.home = home[self.res]
        a = np.flatnonzero(self.home != np.arange(len(self.res)))
        pair, trust = piece[a] * 1_000_000 + piece[self.home[a]], self.weight[a]
        w = trust * np.minimum(1, trust * 300 * len(crops) / trust.sum())
        # Sample 32 shared residues per pair of chain segments: `self.a`, `self.b` and `self.trust` are [links, 32].
        links = [np.flatnonzero(pair == key) for key in np.unique(pair)]
        odds = [w[i] + 0.05 * w[i].max() for i in links]
        some = [spread(v, 32) for v in odds]
        self.a, self.trust = (
            np.array([a[i[k]] for i, k in zip(links, some)]),
            np.array([(w[i] / v)[k] * v.sum() / 32 for i, v, k in zip(links, odds, some)]),
        )
        self.b, self.firm = self.home[self.a], np.array([trust[i].sum() * (len(i) >= 5) for i in links])
        (self.u, g), (self.v, h) = ((self.owner[i[:, 0]], self.op[i[:, 0]]) for i in (self.a, self.b))
        self.R = self.unit.ops[g] @ self.unit.ops[h].mT
        self.z = self.unit.shifts[g, 2] - self.R[:, 2, 2] * self.unit.shifts[h, 2]

    def turns(self, p):
        """Return initial crop poses from a closed-form fit or from the guide."""
        if self.guide is not None:
            return np.stack(
                [
                    np.concatenate(superpose(p[:, self.owner == v], c.place(self.guide)[c.ca], c.trust + 0.01), 1)
                    for v, c in enumerate(self.crops)
                ],
                1,
            )
        V, K = len(self.crops), superpose(p[:, self.b], p[:, self.a])[0]
        H = np.zeros((V, V, len(p), 9, 9))
        np.add.at(H, (self.v, self.u), np.einsum("n,snij,nlk->nsikjl", self.firm, K, self.R).reshape(-1, len(p), 9, 9))
        H = H.transpose(2, 0, 3, 1, 4).reshape(-1, 9 * V, 9 * V)
        Q = np.linalg.eigh(H + H.mT)[1][..., -1].reshape(-1, V, 3, 3)
        return np.eye(4, 3) @ nearest_rotation(Q * np.sign(np.linalg.det(Q).sum(1))[:, None, None, None])

    def settle(self, p, M, screw, scales):
        """Refine poses M [S, crops, 4, 3] and the screw parameters by robust Gauss-Newton."""
        S, V, u, v = len(p), len(self.crops), self.u, self.v
        p, screw = p @ np.eye(3, 4) + LAST.T, screw + np.zeros((S, 2))
        ends, centres = (
            np.concatenate([p[:, self.a], p[:, self.b]], -1),
            np.add.reduceat(p, np.searchsorted(self.owner, range(V)), 1)[:, :, None],
        )
        n, E, columns = (
            6 * V + 3,
            np.zeros((S, len(u), 8, 3, 15)),
            (6 * np.c_[u, v, 0 * u + V][..., None] + range(6)).reshape(-1, 18)[:, :15],
        )
        cells = ((np.arange(S)[:, None, None, None] * n + columns[..., None]) * n + columns[:, None]).ravel()
        for scale in (*scales, None):
            R, shift = screwed(self.R, self.z, screw)
            E[..., -1] = misfit = np.concatenate([M[:, u], -M[:, v] @ R.mT - LAST * shift[..., None, :]], -2)
            r2 = (ends @ misfit) ** 2 @ np.ones(3)
            if scale is None:
                return M, screw, (np.log1p(r2 / scales[-1] ** 2) * self.trust).sum((1, 2)) / self.trust.sum()
            w, middle = self.trust / (1 + r2 / scale**2), centres @ M / centres[..., 3:]
            D = slopes(M, middle)
            E[:, :, :4, :, :6], E[:, :, 4:, :, 6:12] = D[:, u], -R[..., None, :, :] @ D[:, v]
            E[:, :, 4:, :, 12], E[:, :, 7, 2, 13] = self.z[:, None, None] * misfit[:, :, 4:] @ TURNS[:, 2::3], -self.z
            blocks = E.reshape(S, len(u), 24, -1).mT @ (
                w[:, :, None] * ends.mT @ ends @ E.reshape(S, len(u), 8, -1)
            ).reshape(S, len(u), 24, -1)
            H = np.bincount(cells, blocks.ravel(), S * n * n).reshape(S, n, n)
            damping = (
                np.diag([400, 400, 400, 1, 1, 1] * V + ([1e20, 1e20] if self.unit.given else [1e7, 4e4]))
                * 1e-5
                * w.sum((1, 2))[:, None, None]
                / V
            )
            step = -np.linalg.solve(H[:, :-1, :-1] + damping, H[:, :-1, -1:])[..., 0]
            M, screw = stepped(M, middle, step[:, :-2].reshape(S, V, 6)), np.clip(screw + step[:, -2:], -0.5, 0.5)

    def __call__(self, ys, sigma, afresh=True):
        """Return symmetrized unit atoms [S, atoms, 3] and crop poses (Q, t) from crop estimates ys."""
        p = np.concatenate([y[:, c.ca] for y, c in zip(ys, self.crops)], 1)
        scale = self.scale + min(sigma, 50) / 10
        M, self.screw, loss = self.settle(
            p, np.tile(np.eye(4, 3), (len(p), len(ys), 1, 1)), self.screw, (2 * scale, scale)
        )
        if afresh:
            *new, other = self.settle(p, self.turns(p), 0, (1e4, 4 * scale, 2 * scale, scale)[self.guide is not None :])
            M[other < loss], self.screw[other < loss] = (v[other < loss] for v in new)
        Q, t, self.motions = M[:, :, :3], M[:, :, 3], screwed(self.unit.ops, self.unit.shifts[:, 2], self.screw)
        ys = [c.back(moved(y, Q[:, v], t[:, v, None]), *self.motions) for v, (y, c) in enumerate(zip(ys, self.crops))]
        p = np.concatenate([y[:, c.ca] for y, c in zip(ys, self.crops)], 1)
        weight = self.weight / (1 + ((p - p[:, self.home]) ** 2).sum(-1) / scale**2)
        weight /= np.array([np.bincount(self.res, w)[self.res] for w in weight])
        ys = np.concatenate(
            [
                y.mT * weight[:, self.owner == v][:, None].take(c.token, -1)
                for v, (y, c) in enumerate(zip(ys, self.crops))
            ],
            -1,
        )
        atom = np.concatenate([c.atom for c in self.crops])
        x = np.array([[np.bincount(atom, row, len(self.unit.residue)) for row in y] for y in ys]).mT
        if self.radius and sigma > 1:
            x *= 1 + (self.radius - self.unit.radius(x))[:, None, None] / np.linalg.norm(
                x, axis=-1, keepdims=True
            ).clip(1)
        return x, Q, t

    def place(self, x):
        return [c.place(x, *self.motions) for c in self.crops]


def relabel(crop, ys, radius, rng, tries=200):
    """Assign each neighbor copy in a crop its symmetry operator from the estimates ys."""
    unit, ops, S = crop.unit, crop.unit.ops[1:], len(ys) * tries
    ca, options, a, b, w = ys[:, crop.ca] - ys[:, crop.ca[: crop.whole]].mean(1, keepdims=True), [], [], [], []
    pieces = [i for i in np.split(np.arange(len(crop.res)), crop.starts[1:]) if i[0] >= crop.whole]
    for p, i in enumerate(pieces):
        v, own = crop.trust[i] ** 2 + 1e-6, unit.chain[crop.res[i[0]]]
        some = i[spread(v, 8)]
        for k in np.flatnonzero(np.equal(unit.entities, unit.entities[own])):
            options.append((p, k, unit.first[k] - unit.first[own]))
            a.append(crop.res[some] + options[-1][2]), b.append(some), w.append(v.sum() ** 0.5)
    (A, B), w = (np.insert(np.float64(ca[:, np.array(i)]), 3, 1, -1) for i in (a, b)), np.array(w)
    forms = np.einsum("soab,gij->sogaibj", B.mT @ A, -ops) + np.einsum(
        "soab,gij->sogaibj", A.mT @ A + B.mT @ B, np.eye(3)[None] / 2
    )
    forms = (forms + forms.transpose(0, 1, 2, 5, 6, 3, 4)).reshape(len(ys), -1, 144) / 8
    M = np.concatenate(
        [
            Rotation.random(S, rng).as_matrix(),
            (radius * rng.uniform(0.8, 1.3, (S, 1)) * unit.directions(S, rng))[:, None],
        ],
        1,
    )
    for scale in (30, 20, 15, 10, 7, 5, 5, None):
        m = M.reshape(S, 12, 1)
        e = ((m * m.mT).reshape(len(ys), tries, 144) @ forms.mT).reshape(S, -1, len(ops))
        if scale:
            v, D = (
                (e == e.min(-1, keepdims=True)) * (w / (1 + e.min(-1) / scale**2) ** 2)[..., None],
                slopes(M, M[:, 3:]).reshape(S, 12, 6),
            )
            H = D.mT @ (8 * v.reshape(len(ys), tries, -1) @ forms).reshape(S, 12, 12)
            M = stepped(
                M,
                M[:, 3:],
                -np.linalg.solve(
                    H @ D + np.diag([400, 400, 400, 1, 1, 1]) * 0.02 * v.sum((1, 2))[:, None, None], H @ m
                )[..., 0],
            )
            M[:, 3] *= np.clip(n := np.linalg.norm(M[:, 3], axis=1, keepdims=True), 0.65 * radius, 1.8 * radius) / n
    fit, (p, k, shift) = np.full((S, len(pieces), len(unit.entities), len(ops)), -1e3, np.float32), np.array(options).T
    fit[:, p, k] = w[:, None] / (1 + e / 25)
    fit = fit.reshape(S, len(pieces), -1)
    total = (fit * (fit == fit.max(2, keepdims=True))).max(1).sum(1)
    overlap = lambda i: len(between(unit, ca[i // tries, : crop.whole] @ M[i, :3] + M[i, 3], 3.5)[0]) / crop.whole
    worth = lambda i: total[i] / (1 + 3 * overlap(i))
    i = max(np.argsort(-total)[np.unique(np.geomspace(1, S / 2, 24).astype(int)) - 1], key=worth)
    op, res, places = (
        crop.op.copy(),
        crop.res.copy(),
        linear_sum_assignment(-np.hstack([fit[i] - 100 * n for n in range(1 + len(pieces) // len(ops))]))[1],
    )
    for n, (chain, g) in enumerate(zip(*np.divmod(places % fit.shape[2], len(ops)))):
        op[pieces[n]], res[pieces[n]] = g + 1, res[pieces[n]] + shift[(p == n) & (k == chain)]
    crop.label(op, res)


def sample(crops, sigmas, rng, start=None, steer=True, scale=3.0):
    """Run AlphaFold 3's sampler steps (from third_party/) on each crop, optionally steered toward symmetry.

    Returns the unit's atoms if steered by `Glue`, else each crop's.
    """
    xs = [sigmas[0] * noise(2, len(c.atom), rng) + (0 if start is None else c.place(start)) for c in crops]
    glue, unit = Glue(crops, scale) if steer is True else steer, None
    for sigma, after in zip(sigmas[:-1], sigmas[1:]):
        xs, raised = add_noise(xs, sigma, after, rng)
        ys = denoise([c.view for c in crops], xs, raised, rng)
        if steer:
            unit, Q, t = glue(ys, sigma, afresh=sigma > 20)
            xs = [moved(x, Q[:, v], t[:, v, None]) for v, x in enumerate(xs)]
            ys = glue.place(unit)
        xs = [x + displacement(x, y, raised, after) for x, y in zip(xs, ys)]
    return unit if steer else ys


def release(crops, x, sigmas, rng, batch=2, held=np.nan):
    """Run the final steps without enforcing symmetry, denoising each crop at every copy.

    `held` [3, G * atoms] gives fixed atom positions, or NaN for free atoms. Returns all G copies as
    [G, atoms, 3].
    """
    unit, G = crops[0].unit, len(crops[0].unit.ops)
    times, laps = unit.products()
    times = times[np.arange(G + -G % batch) % G]
    X = (unit.copies(x) + sigmas[0] * noise(G, len(x), rng)).reshape(-1, 3).T.astype(np.float32, order="C")
    for sigma, after in zip(sigmas, [*sigmas[1:], 0]):
        Y = np.concatenate([R @ X + t for R, t in laps], 1, dtype=np.float32)
        total, weight = 1e-12 * np.float64(Y), 1e-12
        for crop in crops:
            places, w = (
                times[:, crop.op[crop.token]] * len(x) + crop.atom,
                np.tile(crop.depth[crop.token] ** 2 + 1e-6, G),
            )
            ys = denoise(
                [crop.view] * G,
                [Y.take(some, 1).transpose(1, 2, 0) for some in np.split(places, len(places) // batch)],
                sigma,
                rng,
            )
            total += [
                np.bincount(places[:G].ravel(), w * np.concatenate([y[..., k] for y in ys])[:G].ravel(), Y.shape[1])
                for k in range(3)
            ]
            weight += np.bincount(places[:G].ravel(), w, Y.shape[1])
            if crop not in crops[:HELD]:
                crop.view.cache = None
        weights = np.split(weight, len(laps))
        total = sum(R.T @ (part - t * w) for (R, t), part, w in zip(laps, np.split(total, len(laps), 1), weights))
        X += displacement(
            X, np.where(np.isnan(held), total / sum(weights), held), sigma, after, STEP_SCALE if after else 1
        )
    return X.T.reshape(G, -1, 3)

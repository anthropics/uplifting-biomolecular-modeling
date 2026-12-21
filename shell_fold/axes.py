# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Score symmetry axes against the interfaces seen in predicted folds.

Axis orders are (2, p, n): p = 0 gives C<n>, p = 2 gives D<n>, and p = 3 gives T, O or I for n = 3,
4, 5, or a Caspar-Klug net for 5 < n < 6.
"""

from types import SimpleNamespace

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist
from scipy.spatial.transform import Rotation

from . import groups, sampler, stretches


def interfaces(unit, folds):
    """Summarize the interfaces and protein geometry seen in a unit's folds."""
    apart, sure = (
        np.float32([pdist(f.x[unit.ca[:: len(unit.ca) // 60 + 1]]) for f in folds]),
        [max([0.01] + [sight[0] for sight in f.seen]) ** 2 for f in folds],
    )
    x = np.float64(folds[np.argmax([(1 / (4 + (apart - d) ** 2)).mean(1) @ sure for d in apart])].x)
    w, A, B, pair = stretches.neighbours(unit, x, folds, 7 + 3 * len(unit.entities))
    (R, t), ca, proteins = sampler.superpose(A, B), x[unit.ca], np.c_[: len(unit.entities)]
    turn, crowd = (
        Rotation.from_matrix(R).as_rotvec(degrees=True),
        uniform_filter1d((cdist(ca, ca) < 14).sum(1, float), 15),
    )
    angle, packed = np.linalg.norm(turn, axis=1), (unit.chain == proteins) & (crowd >= min(20, 0.8 * np.median(crowd)))
    helical = (packed[:, 3:] & (np.linalg.norm(ca[3:] - ca[:-3], axis=1) < 6)).sum(1) / (packed.sum(1) + 1)
    w = w * (1 + (angle > 162))  # Restore the weight of twofold contacts, which stretches.neighbours halves.
    return SimpleNamespace(
        w=w,
        A=A,
        B=B,
        angle=angle,
        screw=np.vecdot(groups.normal(turn), t[:, 0]),
        own=pair == 2 << proteins,
        lengths=np.diff(unit.first),
        ca=[ca[some] for some in packed],
        helical=helical,
    )


def clear(value, half=0.2):
    return value**2 / (value**2 + half**2)


def turns(p, n):
    c = np.cos(np.pi / max(p, 2)) / np.sin(np.pi / n)
    step, two = Rotation.from_rotvec([[0, 0, 2 * np.pi / n], np.pi * np.array([np.sqrt(1 - c * c), 0, c])]).as_matrix()
    return np.array(
        [step, step @ step]
        + [two, two @ step, step @ two, two @ step @ two, step.T @ two @ step, step @ two @ step.T] * bool(p)
    )


def posed(w, A, B, ops, centres, rng):
    """Fit poses [S, 4, 3] in which `ops` map A onto B, from random starts."""
    S, (A, B) = len(centres), np.insert([A, B], 3, 1, -1)
    forms = np.einsum("oab,gij->ogaibj", B.mT @ A, -ops) + np.einsum(
        "oab,gij->ogaibj", A.mT @ A + B.mT @ B, np.eye(3)[None] / 2
    )
    forms, M = (
        (forms + forms.transpose(0, 1, 4, 5, 2, 3)).reshape(-1, 144) / A.shape[1],
        np.concatenate([Rotation.random(S, rng).as_matrix(), centres[:, None]], 1),
    )
    for scale in (60, 40, 30, 20, 15, 10, 8, 6, 6, 6, None):
        m = M.reshape(S, 12, 1)
        e = ((m * m.mT).reshape(S, 144) @ forms.T).reshape(S, len(w), -1)
        if scale is None:
            return M, e
        v, D = (
            np.eye(len(ops))[e.argmin(-1)] * (w / (1 + e.min(-1) / scale**2) ** 2 + 1e-12)[..., None],
            sampler.slopes(M, M[:, 3:]).reshape(S, 12, 6),
        )
        H = D.mT @ (v.reshape(S, -1) @ forms).reshape(S, 12, 12)
        M = sampler.stepped(
            M,
            M[:, 3:],
            -np.linalg.solve(H @ D + np.diag([400, 400, 400, 1, 1, 1]) * 2e-4 * v.sum((1, 2))[:, None, None], H @ m)[
                ..., 0
            ],
        )


def shadow(x, up):
    """Estimate the area of C-alpha coordinates `x` projected along `up`."""
    up = np.linalg.eigh(np.cov(x.T))[1][:, 0] if up is None else up
    return 30 * len(np.unique(x @ np.linalg.svd([up])[2][1:].T // 6, axis=0))


def fitted(w, A, B, ca, p, n, rng, starts=160):
    """Score how well symmetry axes of orders (2, p, n) fit the interfaces."""
    # Doubling the points' spread about their centroid gives rotations more weight in the fit.
    (A, B), ca = (2 * v - v.mean(1, keepdims=True) - ca.mean(0) for v in (A, B)), ca - ca.mean(0)
    ops, shell, tree = (every := turns(p, n))[: 2 + p], p == 3, cKDTree(ca)
    count = 12 * n / (6 - n) if shell else n
    centre = (135 * len(ca)) ** (1 / 3) * (
        np.sqrt(count / 10) * groups.normal(3 * sampler.UP + ops[2, 2]) if shell else np.array([n / 8, 0, 0])
    )
    M, e = posed(w**2, A, B, np.r_[ops, ops.mT], rng.normal(centre, 15, (starts, 3)), rng)
    op = e.argmin(-1) % len(ops)
    fit = np.where(op == 1, 0.85, 1) / (1 + e.min(-1) / 6**2)
    overlap = (
        lambda Q, s: np.isfinite(tree.query(((ca[::2] @ Q + s) @ every.mT - s) @ Q.T, distance_upper_bound=3.5)[0])
        .mean(1)
        .sum()
    )
    k = max(
        np.argsort(-fit @ w**2)[np.unique(np.geomspace(1, starts / 2, 30).astype(int)) - 1],
        key=lambda k: fit[k] @ w**2 / (1 + overlap(M[k, :3], M[k, 3])),
    )
    fit, op, (x, A, B) = fit[k], op[k], (v @ M[k, :3] + M[k, 3] for v in (ca, A, B))
    axes = (w * fit * (op == np.c_[[0, 2, 3, 4]])).max(1)
    second = np.sort(axes)[-2]
    main = max(axes[0], second * shell, *axes[2:] * (n == 3))
    a, b = ((v - v.mean(1, keepdims=True)) @ [1, 1j, 0] for v in (A, B))
    turn = np.average(
        [*np.abs(np.angle(np.vecdot(a, b))) / (1 + op), 2 * np.pi / n],
        0,
        [*w**2 * fit * (op < 2) * (1 + op), np.sort(axes[1:])[-2] ** 2 + 1e-4],
    )
    area = None
    if shell:
        radius = np.average(np.linalg.norm(A.mean(1), axis=1), 0, (w * fit) ** 2 + 1e-9)
        guess = shadow(x, groups.normal(x.mean(0)) if second > 0.1 else sampler.UP if axes[0] > 0.1 else None)
        area = guess * np.clip(4 * np.pi * radius**2 / count / guess, 0.5, 1.6) ** clear(second, 0.12)
    return SimpleNamespace(
        odds=15 * w**2 @ (fit - 0.6) + 8 * clear(main) + 10 * second, main=clear(main), n=2 * np.pi / turn, area=area
    )

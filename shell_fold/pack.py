# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Pack symmetric copies of a folded subunit, coarse-grained as beads, into starting assemblies."""

import numpy as np
import torch
from scipy.cluster.vq import kmeans2
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from . import crops, engines, stretches
from .engines import SIZES
from .groups import normal

_times = lambda A, B: (A[..., None] * B[..., None, :, :]).sum(-2)
_tensor = lambda x: torch.tensor(np.float32(x), device=engines.DEVICE)


def _placed(x, pose):
    """Place points x by poses [..., 3, 3]: two frame vectors and a center."""
    a, c = (v / v.norm(dim=-1, keepdim=True) for v in (pose[..., 0, :], pose[..., 0, :].cross(pose[..., 1, :], -1)))
    return _times(x, torch.stack([a, c.cross(a, -1), c], -2)) + pose[..., 2:, :]


@torch.compile(dynamic=True)
def _touching(y, others, push, pull):
    """Return the contact energy of beads y [bodies, n, 3] with `others` [bodies, neighbors, n, 3]."""
    # Sum the energy and its gradient in float64, so that a seed's result does not depend on the order of the sums.
    d2 = sum((y[..., a, None, None].double() - others[:, None, ..., a]).float() ** 2 for a in range(3))
    reach = ((2.6 - d2) / 1.6).clip(0, 1)
    pairs = push[:, None] * (1 - d2).relu() ** 2 - pull[:, None] * reach**2 * (3 - 2 * reach)
    return pairs.double().sum((1, 2, 3)).float()


@torch.enable_grad()
def _descend(poses, ops, x, push, pull, width, thin, steps):
    """Optimize starting poses [starts, bodies, 3, 3] with an Adam-like update.

    Returns poses, energies and fingerprints used to drop near-duplicates.
    """
    m, firm, mean, square = poses.shape[1], push.diag() / push.trace(), 0, 0

    def energy(y, near):
        others = _times(y.detach()[:, None].take_along_dim(near[..., None, None] % m, 2), ops[near // m].mT)
        touching = _touching(y.flatten(0, 1) / width, others.flatten(0, 1) / width, push, pull).view(-1, m).mean(1)
        within, r = torch.var_mean(y.norm(dim=-1), 1, correction=0)
        spread = (firm * (r - (firm * r).sum(1, True)) ** 2).sum(1) / (1 - firm @ firm)
        return touching + thin * (spread.log() + (firm * within).sum(1) / 15)

    for lengths in steps:
        some = _placed(x[:: len(x) // 6], poses)
        copies = _times(some[:, None], ops.mT[:, None]).flatten(1, 2)
        apart = (some[:, :, None, :, None] - copies[:, None, :, None]).norm(dim=-1)
        near = apart.amin((3, 4)).argsort(stable=True)[..., 1:12]
        for length in lengths:
            e = energy(_placed(x, poses.requires_grad_()), near)
            (slope,) = torch.autograd.grad(e.sum(), poses)
            mean, square = 0.7 * mean + 0.3 * slope, (slope**2).mean((1, 2, 3), True).clip(0.8 * square)
            poses = poses.detach() - length * mean / (9 * square + 1e-12).sqrt()
    marks = apart.diagonal(0, 3, 4).sort(2).values[:, :, :6]
    marks[:, :, 0] = 2 * some.norm(dim=-1)
    return poses, e.detach(), marks.mean(1).flatten(1)


def packed(unit, x, firm, pull, rng, count):
    """Return distinct assemblies of `unit`, best packed first.

    `firm` [L] and `pull` [L, L] weight residue stiffness and attraction, both scaled to about 1.
    """
    L, m, residue = len(firm), len(unit.ca) // len(firm), unit.residue[: len(x)]
    x, copies, starts = x - np.average(x, 0, firm[residue]), m * max(60 * unit.T, len(unit.ops)), 8192 * 8 ** (m > 1)
    sides, z, spread = (
        Rotation.random(starts, rng).as_matrix(),
        unit.directions(starts * m, rng).reshape(-1, m, 3),
        np.cov(x.T, aweights=firm[residue]),
    )
    y = normal(np.cross(z, rng.standard_normal(z.shape)))
    poses = sides[:, None] @ np.stack([np.cross(y, z), y, z], -2) * 0.7 * np.trace(spread) ** 0.5
    poses[:, :, 2] = (
        z
        * np.sqrt(copies * np.linalg.det((sides.mT @ spread @ sides)[:, None, None, :2, :2]) ** 0.5)
        * rng.uniform(0.8, 1.05, (starts, 1, 1))
    )
    for n, length in ((np.clip(L // 4, 6, 64), 0.3 * L**0.5), (np.clip(L // 2, 6, 192), 2)):
        beads, which = kmeans2(x, x[np.linspace(0, len(x) - 1, n).astype(int)], minit="matrix")
        share, size = np.eye(L)[residue].T @ np.eye(n)[which] / 7.8, (L / n) ** (1 / 3)
        hard = 11 * size * firm @ share / np.sqrt((share.sum(0) + 1e-9) * np.maximum(share.sum(0), L / n))
        fixed = (
            unit.ops,
            beads,
            np.outer(hard, hard),
            share.T @ (pull * np.outer(firm, firm) ** 0.5) @ share / size**4,
            5.9 * size,
            1.5 * L ** (2 / 3) * (copies >= 60),
            np.geomspace(length, 0.2, 60).reshape(6, 10),
        )
        found = [_descend(some, *map(_tensor, fixed)) for some in _tensor(poses).chunk(starts // 8192)]
        poses, e, marks = (torch.cat(v).cpu().numpy() for v in zip(*found))
        left, best = np.argsort(e)[:4096], []
        while len(left) and len(best) < 256:
            best.append(poses[left[0]])
            left = left[((marks[left] - marks[left[0]]) ** 2).mean(1) > 6]
        poses = np.r_[best, rng.normal(np.resize(best, (4096 - len(best), m, 3, 3)), 0.15 * L**0.5)]
    return _placed(_tensor(x), _tensor(best[:count])).flatten(1, 2).double().cpu().numpy()


def starts(search, engine):
    """Fold the subunit and yield (model, coordinates) pairs for packed assemblies."""
    unit, state, rng, kinds = search.unit, search.state, search.rng, sorted(set(search.unit.entities))
    body = crops.Unit(search.chains, kinds, unit.ops) if unit.entities == 2 * kinds else unit
    L, size = len(body.ca), next((n for n in SIZES if n >= max(640, 1.5 * len(body.ca) + 200)), np.inf)
    for _ in range((size <= engine.most_tokens) * (1 if body is unit else 3)):
        for _ in range(4 if body is not unit or state.rounds > 1 else 8):
            search.pool(crop := search.look(engine, stretches.cut(body, size, 1, rng), 3))
        state.forms += [
            (
                crop.view.confidence(y - y.mean(0))["plddt"][:L],
                np.float64(y[crop.token < L]),
                search.engines.index(engine),
            )
            for y in search.free(crop, 12)
        ]
        plddt, x, folder = max(state.forms[-2 * rng.integers(2) :], key=lambda form: form[0].mean())
        d, *others = (cdist(y[body.cb], y[body.cb]) for y in [x] + [form[1] for form in state.forms])
        firm = np.clip(2 * plddt / np.quantile(plddt, 0.75) - 1, 0.05, 1) / (
            1 + np.median([np.median(np.abs(d - e), 1) for e in others], 0) ** 2 / 8
        )
        firm = np.clip(firm / np.median(firm), 0.03, 1)
        level = lambda p: p / (firm @ p @ firm / firm.sum() ** 2)
        xs = packed(
            unit,
            x,
            firm,
            0.5 + 0.5 * level(np.log1p(level(state.pooled[np.ix_(body.kind, body.kind)] * (d > 11)))),
            rng,
            20,
        )
        yield from ((search.engines[folder], xs[k % len(xs)]) for k in rng.integers([0, 1, 3, 8], [1, 3, 8, 20]))

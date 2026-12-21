# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Repeating units of symmetric assemblies, and crops of those assemblies."""

import numpy as np
from scipy.spatial import cKDTree


class Unit:
    """Chains repeated by the rotations `ops` [G, 3, 3], with ops[0] the identity."""

    def __init__(self, chains, entities, ops, T=0):
        """T must be 0 if `ops` is a full group, else the T passed to groups.patch."""
        self.entities, self.ops, self.T = list(entities), np.asarray(ops), T
        self.cyclic = np.allclose(self.ops[:, 2, 2], 1)
        self.given = None
        self.shifts = np.zeros((len(ops), 3))
        # relative[a, b]: index of copy b as seen from copy a.
        # Where `known` is False, no copy matches and the entry is invalid.
        likeness = (self.ops.swapaxes(1, 2)[:, None] @ self.ops).reshape(len(ops), -1, 9) @ self.ops.reshape(-1, 9).T
        self.relative, self.known = likeness.argmax(-1), likeness.max(-1) > 1 + 2 * np.cos(0.45 / np.sqrt(max(T, 1)))
        lengths = [len(chains[e].sequence) for e in entities]
        self.first = np.cumsum([0, *lengths])
        self.chain = np.repeat(np.arange(len(lengths)), lengths)
        edges = np.cumsum([0] + [len(c.sequence) for c in chains])
        self.kind = np.concatenate([np.arange(edges[e], edges[e + 1]) for e in entities])
        self.residue = np.concatenate([chains[e].residue + at for e, at in zip(entities, self.first)])
        name = np.concatenate([chains[e].name for e in entities])
        self.ca = np.flatnonzero(name == "CA")
        self.cb = self.ca.copy()
        self.cb[self.residue[name == "CB"]] = np.flatnonzero(name == "CB")
        self.backbone = np.c_[self.ca - 1, self.ca, self.ca + 1, self.cb]

    def copies(self, x):
        return x @ self.ops.swapaxes(1, 2) + self.shifts[:, None]

    def radius(self, x):
        return np.median(
            np.linalg.norm(x[..., self.ca[np.take(self.entities, self.chain) == self.entities[0]], :], axis=-1), -1
        )

    def products(self):
        return np.argsort(self.relative, 1), [(np.eye(3), 0)]

    def gathered(self, x):
        first, *others = np.split(x, np.searchsorted(self.residue, self.first[1:-1]))
        for y in others:
            g = np.linalg.norm(self.ops @ y.mean(0) + self.shifts - first.mean(0), axis=1).argmin()
            first = np.r_[first, y @ self.ops[g].T + self.shifts[g]]
        return first

    def directions(self, n, rng):
        spread = (
            (60 * self.T) ** -0.5
            if self.T
            else [1, 1, 0 if self.cyclic else 0.3 if np.allclose(np.abs(self.ops[:, 2, 2]), 1) else 1]
        )
        v = rng.standard_normal((n, 3)) * spread + [0, 0, bool(self.T)]
        return v / np.linalg.norm(v, axis=1, keepdims=True)


class Crop:
    """Assembly crop where token t is unit residue res[t] under rotation op[t]."""

    def __init__(self, unit, op, res, depth, whole=0):
        self.unit, self.depth, self.whole = unit, depth, whole
        self.label(op, res)

    def label(self, op, res):
        unit, self.op, self.res = self.unit, op, res
        chain = unit.chain[res]
        self.piece = np.cumsum(np.r_[False, (np.diff(op) != 0) | (np.diff(chain) != 0) | (np.diff(res) <= 0)])
        self.starts = np.flatnonzero(np.diff(self.piece, prepend=-1))
        self.pieces = [
            (unit.entities[c], r - unit.first[c]) for c, r in zip(chain[self.starts], np.split(res, self.starts[1:]))
        ]
        counts = np.bincount(unit.residue)
        begins, own = np.cumsum(counts) - counts, np.cumsum(counts[res]) - counts[res]
        self.token = np.repeat(np.arange(len(res)), counts[res])
        self.atom = np.arange(len(self.token)) + (begins[res] - own)[self.token]
        self.ca, self.cb = (own + (atom - begins)[res] for atom in (unit.ca, unit.cb))

    def parts(self, y, ops, shifts):
        return [
            (ops[..., g, :, :], shifts[..., g, :, None], part)
            for g, part in zip(self.op[self.starts], np.split(y, np.searchsorted(self.token, self.starts[1:]), -1))
        ]

    def place(self, x, *motions):
        """Return the crop's atoms [..., atoms, 3] in the assembly built from unit atoms x."""
        return np.concatenate(
            [
                R @ y + t
                for R, t, y in self.parts(x.mT.take(self.atom, -1), *motions or (self.unit.ops, self.unit.shifts))
            ],
            -1,
        ).mT

    def back(self, y, *motions):
        return np.concatenate([R.mT @ (y - t) for R, t, y in self.parts(y.mT, *motions)], -1).mT


def ball(order, shape, tokens):
    rank = np.argsort(order)
    return *np.unravel_index(order[rank], shape), 1 - (rank / tokens) ** 2


def nearest(copies, point, tokens):
    d = np.linalg.norm(copies - point, axis=-1)
    return ball(np.argsort(d, None)[: min(tokens, np.isfinite(d).sum())], d.shape, tokens)


def around(unit, ca, chains, tokens, rng, shown=True):
    """Return a crop of the given chains and the nearest residues of their neighbors."""
    own, copies = np.flatnonzero(np.isin(unit.chain, chains)), unit.copies(np.where(np.c_[shown], ca, np.nan))
    copies[0, own] = np.nan
    op, res, depth = nearest(copies, rng.choice(ca[own], 8).mean(0), tokens - len(own))
    return Crop(unit, np.r_[0 * own, op], np.r_[own, res], np.r_[np.ones(len(own)), depth], len(own))


def cover(unit, ca, tokens, rng, least=2, given=np.zeros((0, 3))):
    """Return crops of `tokens` residues so that each unit residue is well inside one."""
    tree, centres = (
        cKDTree(unit.copies(ca).reshape(-1, 3), balanced_tree=False),
        np.r_[given, ca[rng.integers(4) :: 4], ca[unit.first[:-1]], ca[unit.first[1:] - 1]],
    )
    options = [ball(order, (len(unit.ops), len(ca)), tokens) for order in tree.query(centres, min(tokens, tree.n))[1]]
    depths = np.zeros((len(options), len(ca)), np.float32)
    for row, (_, res, depth) in zip(depths, options):
        np.maximum.at(row, res, depth)
    have, out = np.zeros(len(ca), np.float32), []
    while len(out) < max(least, len(given)) or (have < np.minimum(0.55, depths.max(0))).any():
        best = len(out) if len(out) < len(given) else ((1 - np.maximum(depths, have)) ** 2).sum(1).argmin()
        have = np.maximum(have, depths[best])
        out.append(Crop(unit, *options[best]))
    return out

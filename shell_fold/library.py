# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Predict assemblies using known protein shells with similar proteins as templates."""

import functools
from types import SimpleNamespace

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation

from . import align, crops, extras, faults, groups, ripen, search
from .ends import Cut
from .sampler import superpose

CHANCE = 0.2  # Likeness score typical of unrelated proteins.
places = functools.cache(lambda T, hand=1: groups.places(*groups.lattice(T)[::hand]))


def known(paths, group, count, hand, lattice=None):
    """Yield (code, new T or 0, sequences, backbones) for shells that fit.

    Backbones are one [copies, residues, 4, 3] array per protein.
    """
    for path in paths:
        if (z := np.load(path))["group"] == group:
            sequences, parts = zip(*((s, z[f"arr_{e}"].astype(float)) for e, s in enumerate(z["sequences"])))
            sizes, near, old = [len(x) for x in parts], {count, count + (count > 1)}, int(z["T"])
            if near & {*sizes, *np.cumsum(sizes)} and old * hand >= 0 and lattice in (None, old):
                yield path.stem, 0, sequences, parts
            for T in filter(groups.lattice, near - {old * hand}):
                if old and lattice in (None, T) and len((new := relaid(parts, z["first"], old, T, hand))[0]):
                    yield path.stem, T, *zip(*((s, x) for s, x in zip(sequences, new) if len(x)))


def relaid(parts, first, old, T, hand=1):
    """Move a shell's chains from lattice `old` to Caspar-Klug lattice `T`."""
    grow, radius = np.sqrt(T / old), np.linalg.norm(np.nanmean(parts[0], (1, 2)), axis=1).mean()

    def moved(x, place):
        up = groups.normal(np.nanmean(x, (0, 1)))
        return (
            (x + up * radius * (grow - 1))
            @ Rotation.from_rotvec(np.cross([0, 0, 1 - 1 / grow], up)).as_matrix()
            @ place.T
        )

    return [
        np.array(
            [
                moved(x[u - k] @ places(old)[u], p)
                for t, p in enumerate(places(T, hand))
                if 0 <= (u := min(t, old - 1)) - k < len(x)
            ]
        )
        for x, k in zip(parts, first)
    ]


def seats(like, copies, lengths, parts, ops):
    counts = np.array([len(x) for x in parts])
    own, theirs = (np.repeat(np.arange(len(n)), n) for n in (copies, counts))
    middle = groups.normal(np.concatenate([np.nanmean(x, (1, 2)) for x in parts]))
    gain = (like * lengths[:, None] * (2 + (copies[:, None] == counts)))[own][:, theirs]
    i, j = linear_sum_assignment(
        gain + 1e-3 * np.outer(1 / copies[own], (middle * (middle @ ops[1:13])).sum(2).max(0)), maximize=True
    )
    e, f, ok = own[i], theirs[j], gain[i, j] > 0
    for _ in range(3):
        ok &= (np.bincount(e, ok)[e] == copies[e]) & (np.bincount(f, ok)[f] == counts[f])
    return np.c_[e, f, j - np.searchsorted(theirs, f)][sorted(np.flatnonzero(ok), key=lambda k: -copies[e[k]])]


def thread(folds, sure, v, pairs, x, letters):
    x = np.where(pairs[:, None, None] >= 0, x[pairs], np.nan)
    ok = np.flatnonzero(np.isfinite(x[:, 1, 0]))
    R, t = superpose(folds[ok, v], x[ok, 1], sure[ok, v])
    ca = folds[:, v] @ R + t
    return ca + np.transpose([np.interp(np.arange(len(ca)), ok, v) for v in (x[:, 1] - ca)[ok].T]), x, letters[pairs]


def score(proposal):
    """Return the mean score of the last two rounds, never counting the initial round."""
    return np.mean([shell.score for shell in proposal.shells[1:][-2:]] or -1)


def worth(proposal):
    """Return the score plus a bonus for likeness to the proposal's known shell."""
    return score(proposal) + 0.1 * np.log(proposal.like / CHANCE)


def predict(walks, paths, find_ends, hand, engines, group, copies, seed):
    """Return (search, asymmetric unit, atoms), calling `walks` if matches are missing or weak."""
    try:
        own = Search(paths, hand, engines, group, copies, seed)
        if find_ends and own.library:
            ends = np.array([own.ordered(e) for e in range(len(copies))])
            own = (
                Search(paths, hand, [Cut(engine, ends) for engine in engines], group, copies, seed)
                if np.diff(ends).sum() < own.lengths.sum()
                else own
            )
        best = own.race()
    except Exception as error:
        best = faults.caught(error)
    if not best:
        return walks()
    own.fixed_hand = any(path.stem == best.code and not np.load(path)["T"] for path in paths)
    if (other := worth(best) < (0.66 if group == "I" else 0.85) and own.attempt(walks)) and other[1].score > worth(
        best
    ):
        return other
    return own.attempt(own.finish, best) or other or walks()


class Search(search.Search):
    """Align entities to known shells and refine the closest matches."""

    def __init__(self, paths, hand, engines, group, copies, seed):
        super().__init__(engines, group, copies, seed)
        self.extras = {}  # Filled later with the entities that the chosen shell lacks.
        self.copies, self.lengths, self.queries = (
            np.array(copies),
            np.array([len(c.sequence) for c in self.chains]),
            [self.query(e) for e in range(len(copies))],
        )
        self.main = np.argmax(
            [
                n * sure.max(1).sum() * (self.lattice in (None, 0, n, n + 1))
                for n, (_, sure, _) in zip(copies, self.queries)
            ]
        )
        self.handed = group == "I" and any(groups.handed(copies[self.main] + k) for k in (0, 1))
        self.library = list(known(paths, group, copies[self.main], hand if self.handed else 1, self.lattice))
        chains = {
            (code, s): max(x[:, :, 1], key=lambda y: np.isfinite(y).sum())
            for code, _, sequences, parts in self.library
            for s, x in zip(sequences, parts)
        }
        self.found = [
            dict.fromkeys(chains, (0, 0, None))
            | align.align(*q, {k: (y, align.encode(k[1])) for k, y in chains.items() if 1 / 5 < len(y) / len(q[0]) < 4})
            for q in self.queries
        ]

    def query(self, e):
        """Fold an entity alone and return its C-alphas, residue confidence and MSA profile."""
        unit = crops.Unit(self.chains, [e], self.whole.ops)
        crop = crops.Crop(unit, unit.chain, np.arange(L := len(unit.ca)), None)

        def fold(engine, *how):
            return max(
                (
                    (y[unit.ca], crop.view.confidence(y - y.mean(0))["plddt"])
                    for y in self.free(self.look(engine, crop, *how))
                ),
                key=lambda f: f[1].mean(),
            )

        folds, (rows, _) = [fold(engine, 8) for engine in self.engines[::-1]], crop.view.rows(20)
        if max(np.median(plddt) for _, plddt in folds) < 0.75 and 100 < L <= 1536:
            folds += [
                fold(engine, 3, {e: (state, 0)})
                for engine, state in zip(self.engines, ripen.ripen(self.engines, e, self.rng))
            ]
        ca, plddt = (np.stack(v, 1) for v in zip(*folds))
        return ca, np.clip(2 * plddt - 0.6, 0.1, 1), align.profile(rows["msa"][:, :L])

    def ordered(self, e):
        L, (m, total, _, pairs) = (
            self.lengths[e],
            max(((len(s), *found) for (_, s), found in self.found[e].items()), key=lambda o: o[1] / o[0] ** 0.25),
        )
        first, last = np.flatnonzero(pairs >= 0)[[0, -1]] if total > 1 else (0, L - 1)
        like = total / m**0.25 / np.clip(last - first, m, L) ** 0.75
        last += np.cumsum((self.queries[e][1][last:].min(1) > 0.6) - 0.4).argmax()
        margin = round(30 * max(0, 1.3 - like)) if like > (0.3 if e == self.main else 0.5) else L
        return max(0, first - margin), min(L, last + 1 + margin)

    def proposals(self):
        out = []
        for code, moved, sequences, parts in self.library:
            like = np.array(
                [
                    [found[code, s][0] / n**0.75 / len(s) ** 0.25 for s in sequences]
                    for found, n in zip(self.found, self.lengths)
                ]
            )
            if (
                self.main
                in (taken := seats((like - CHANCE).clip(0), self.copies, self.lengths, parts, self.whole.ops))[:, 0]
            ):
                out.append(
                    (
                        like[*taken.T[:2]]
                        @ self.lengths[taken[:, 0]]
                        / (self.copies @ self.lengths)
                        * 0.85 ** bool(moved),
                        code,
                        moved,
                        sequences,
                        parts,
                        taken,
                    )
                )
        for like, code, moved, sequences, parts, taken in sorted(out, key=lambda o: -o[0])[:6]:
            if like > 1.2 * CHANCE:
                chains = [
                    thread(
                        *self.queries[e][:2],
                        *self.found[e][code, sequences[f]][1:],
                        parts[f][k],
                        align.encode(sequences[f]),
                    )
                    for e, f, k in taken
                ]
                ca, *template = map(np.concatenate, zip(*chains))
                yield SimpleNamespace(
                    unit=crops.Unit(self.chains, taken[:, 0].tolist(), self.whole.ops),
                    ca=ca,
                    template=template,
                    like=like,
                    code=code,
                    moved=moved,
                    shells=[],
                )

    def race(self):
        """Refine and prune the proposals in stages and return the best, or None."""
        left = list(self.proposals())
        for length, kept in (2, 4), (5, 2), (14, 1), (48, 1):
            for p in left:
                self.attempt(self.follow, p, length, 0.75 if length < 9 and (len(left) > 1 or p.like < 1) else 0.57)
            left.sort(key=worth, reverse=True)
            left = [p for p in left[:kept] if worth(p) > max(worth(left[0]) - 0.4 / length, 0.38 - 0.3 / length)]
        return next(iter(left), None)

    def follow(self, p, length, enough):
        self.template = p.template
        while len(p.shells) < length and score(p) < enough:
            p.shells.append(self.refine(self.engines[0], p.unit, p.shells[-1].x if p.shells else p.ca[p.unit.residue]))

    def finish(self, p):
        shell = max(p.shells[-4:], key=lambda s: s.score)
        # If the shell was moved, record whether its new lattice is chiral.
        self.handed = groups.handed(p.moved) if p.moved else self.handed
        if missing := {e: n for e, n in enumerate(self.copies) if e not in p.unit.entities}:
            self.extras, self.template = (
                missing,
                (shell.x[p.unit.backbone], align.encode("".join(self.chains[e].sequence for e in p.unit.entities))),
            )
            shell = extras.attach(self, shell)
        self.template, self.source = p.template, {"template": p.code, "likeness": round(float(p.like), 2)}
        return self, *self.fold(self.refine(self.engines[0], shell.unit, shell.x))

# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Build ring assemblies by refolding a few whole copies of the unit.

One copy is placed rigidly on the ring implied by its transform to a neighboring copy, and the
copies are then refolded from noise around that ring.
"""

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from . import crops, grow, judge, sampler, stretches
from .engines import SIZES
from .search import near

SIGMAS = sampler.levels(16, 160)  # Noise levels that hide a domain's fold but barely blur its position.


def screwed(x, turn, shift=0):
    return Rotation.from_rotvec([0, 0, turn]).apply(x) + [0, 0, shift]


def overlap(unit, x, firm):
    i, _, j = judge.between(unit, x[unit.ca], 3.5)
    return firm[i] @ firm[j] / (firm @ firm)


def made(unit, x, i, j, odds):
    """Return the fraction of likely interchain contacts that an assembly roughly makes."""
    i, j = (v[sampler.spread(odds + 1e-12, 200)] for v in (i, j))
    d = np.linalg.norm(unit.copies(x[unit.cb[j]]) - x[unit.cb[i]], axis=-1)
    d[0, unit.chain[i] == unit.chain[j]] = np.inf
    return np.mean(1 / (1 + (d.min(0) / 12) ** 4))


def drafts(crop, y, single, double):
    """Yield (score, search, coordinates) for rings built from y, a prediction made without symmetry."""
    unit, found, hot, cb = (
        crop.unit,
        crop.view.confidence(y - y.mean(0)),
        np.eye(len(crop.pieces))[crop.piece],
        y[crop.cb],
    )
    close, chain = (found["close"] + found["close"].T) / 2, unit.chain[crop.res[crop.starts]]
    d = np.where(crop.piece[:, None] != crop.piece, cdist(cb, cb), np.inf)
    i, j = np.nonzero(d <= max(9, d.min()))
    sure, known, whole = close[i, j] ** 2, hot.T @ close @ hot, crop.starts < crop.whole
    bond, touching = hot[i].T * sure @ hot[j], np.bincount(crop.res[i], sure, len(unit.ca))
    for p in np.flatnonzero(whole):
        own, steps = [p], []
        while len(own) < len(unit.entities):
            own.append(np.where(whole & ~np.isin(chain, chain[own]), bond[own].sum(0), -1).argmax())
        atoms, tokens = (
            np.concatenate([np.flatnonzero(piece == q) for q in sorted(own, key=chain.item)])
            for piece in (crop.piece[crop.token], crop.piece)
        )
        for q in [q for q in np.argsort(-known[p]) if chain[q] == chain[p] and q != p][:3]:
            a = tokens[crop.res[b := crop.piece == q]]
            w = close[a, b] ** 2 * (touching[crop.res[a]] + 0.2 * touching.mean())
            steps.append(
                (
                    Rotation.from_matrix(sampler.superpose(cb[a], cb[b], w)[0].T),
                    np.average(cb[a], 0, w),
                    np.average(cb[b], 0, w),
                )
            )
        dyads, rings = (
            [(turn, (here + there) / 2) for turn, here, there in steps if double and turn.magnitude() > 2.6],
            [],
        )
        for turn, here, there in steps:
            upright = (
                Rotation.align_vectors(
                    np.eye(3)[1:], [there - here + 1e-6, turn.as_rotvec() + [1e-6, 0, 0]], [np.inf, 1]
                )[0]
                * turn**0.5
            )
            placed = lambda x: upright.apply(x - here) + [
                np.linalg.norm(there - here) / 2 / np.sin(np.pi / len(unit.ops)),
                0,
                0,
            ]
            rings += [(single, x := placed(y[atoms]))]
            rings += [
                (double, screwed(x, -np.arctan2(v, u), -z))
                for other, middle in dyads
                if other is not turn
                for u, v, z in [placed(middle)]
            ]
        rings += [
            (
                double,
                double.scatter(
                    Rotation.align_vectors([1, 0, 0], turn.as_rotvec())[0].apply(y[atoms] - middle), np.eye(3)[0]
                ),
            )
            for turn, middle in dyads[:1]
        ]
        yield from (
            (
                made(s.unit, x, crop.res[i], crop.res[j], sure) - overlap(s.unit, x, found["plddt"][tokens] ** 2) / 2,
                s,
                x,
            )
            for s, x in rings
        )


def seat(crop, unit, x, fixed=0):
    """Assign the crop's segments to copies in assembly x using predicted contacts."""
    (i, g, j), token, crop.unit = (
        judge.between(unit, x[unit.cb], 9),
        np.full((len(crop.pieces), len(unit.ca)), -1),
        unit,
    )
    token[crop.piece, crop.res] = np.arange(len(crop.res))
    agree = np.pad(near(crop.view, 10) + 0.01, (0, 1))[token[:, None, i], token[:, j]] @ np.eye(len(unit.ops))[g]
    agree[..., 0] -= 1e6 * ((token >= 0) @ (token >= 0).T)
    op = dict(enumerate(crop.op[crop.starts[:fixed]])) or {(agree.max(2) * (1 - np.eye(len(token)))).sum(1).argmax(): 0}
    while len(op) < len(token):
        gain = sum(agree[p][:, unit.relative[h]] for p, h in op.items())
        gain[list(op)] = -np.inf
        op.update([np.unravel_index(gain.argmax(), gain.shape)])
    crop.op = np.array([op[p] for p in crop.piece])
    ca = crop.place(x)[crop.ca]
    shown, there = (
        cKDTree(points).query_ball_point(ca, 16, return_length=True)
        for points in (ca, unit.copies(x[unit.ca]).reshape(-1, 3))
    )
    crop.trust = crop.depth = np.minimum(shown / there, 1) ** 4
    return crop


def drawn(crop, ring, rng):
    """Pull weakly placed residues out along the ring axis."""
    unit, x, close = ring.unit, ring.unit.gathered(ring.x), np.zeros((len(ring.plddt),) * 2)
    found, ca = crop.view.confidence((y := seat(crop, unit, x).place(x)) - y.mean(0))["close"], x[unit.ca]
    for some in crop.op == np.c_[np.unique(crop.op)]:
        at = np.ix_(crop.res[some], crop.res[some])
        close[at] = np.maximum(close[at], (found + found.T)[np.ix_(some, some)] / 2)
    held, d, number = (
        np.bincount(ring.pairs[0], ring.close**4, len(ca)) + 1e-9,
        cdist(ca, ca),
        np.arange(len(ca)) + unit.chain,
    )
    placed = close @ (held * close[rng.choice(len(ca), p=held / held.sum())] ** 2)
    core, lengths = (
        np.flatnonzero(placed > placed.max() * rng.uniform(0.25, 0.5)),
        np.where(abs(number[:, None] - number) == 1, 2.5, d * (d < 12) * (close > 0.6)),
    )
    ahead, _, root = dijkstra(lengths, indices=core, return_predecessors=True, min_only=True)
    out, root, ahead = ca.copy(), root[reached := root >= 0], ahead[reached]
    out[reached] = ca[root] + np.outer(
        0.9 * ahead * np.sign(ca[root, 2] - rng.choice(ca[core, 2], 5).mean()), sampler.UP
    )
    return x + (out - ca)[unit.residue]


def turned_out(ring):
    """Turn over a folded chain end that doubles back from the ring's top or bottom and hangs free, or return None."""
    unit, ca, firm = ring.unit, ring.x[ring.unit.ca], ring.plddt > 0.7
    section, number = np.c_[np.hypot(*ca[:, :2].T), ca[:, 2]], np.arange(len(ca))
    for hinge in (np.where(firm, way * ca[:, 2], -np.inf).argmax() for way in (1, -1)):
        own = unit.chain == unit.chain[hinge]
        end = min(own & (number < hinge), own & (number > hinge), key=np.sum)
        deep = end & firm & (abs(ca[:, 2] - ca[hinge, 2]) > 25)
        if deep.sum() >= 15 and cdist(section[deep], section[firm & ~end]).min() > 10:
            turn = Rotation.from_rotvec(np.pi * ca[hinge] * [1, 1, 0] / section[hinge, 0])
            return np.where(np.c_[end[unit.residue]], turn.apply(ring.x - ca[hinge]) + ca[hinge], ring.x)


def fold(search, engine, double=None):
    """Fold a few copies of the unit and record the resulting candidate rings."""
    unit, rng, L = search.unit, search.rng, len(search.unit.ca)
    n = min(
        len(unit.ops) - 1,
        (engine.most_tokens - 48) // L,
        max(2, min(rng.integers(5, 9), (rng.choice([1536, 1792, 2048]) - 48) // L)),
    )
    if not n:
        return
    crop = search.look(
        engine,
        stretches.cut(unit, next(m for m in SIZES if m >= min(max(n * L + 48, 1.4 * L), engine.most_tokens)), n, rng),
    )
    search.state.evidence.add(crop, 4, len(crop.res))
    found = [sorted(drafts(crop, y, search, double), key=lambda draft: -draft[0]) for y in search.free(crop, 14)]
    for part in dict.fromkeys([search] + [some[0][1] for some in found]):
        steered = lambda *xs: max(
            (
                judge.judged([crop], y, True)
                for x in xs
                for y in sampler.sample([seat(crop, part.unit, x)], SIGMAS, rng, x, scale=6.0)
            ),
            key=part.worth,
        )
        rings = [steered(*(x for some in found for x in [x for _, s, x in some if s is part][:1]))]
        rings += [steered(*(drawn(crop, rings[0], rng) for _ in range(3)))] if part is search else []
        max(
            (
                part.keep(engine, max(ring, steered(ring.x), key=part.worth).x, origin)
                for ring, origin in zip(rings, ("arc", "drawn"))
            ),
            key=part.worth,
        ).votes = 1


def beside(search, engine, x, k):
    """Refold copies of chain k of ring x next to the other chains."""
    unit, own = search.unit, search.unit.chain == k
    rest, L = unit.copies(np.where(np.c_[own], np.nan, x[unit.ca])), own.sum()
    gap, n = (
        cKDTree(rest[:, ~own].reshape(-1, 3)).query(x[unit.ca[own]])[0],
        np.clip(640 // L, 2, min(5, len(unit.ops))),
    )
    op, res, _ = crops.nearest(
        rest,
        np.average(x[unit.ca[own]], 0, np.maximum(gap, 8) ** -4),
        next(m for m in SIZES if m >= n * L + 340) - n * L,
    )
    crop = search.look(
        engine,
        crops.Crop(unit, np.r_[op, np.repeat(np.arange(n), L)], np.r_[res, np.tile(np.flatnonzero(own), n)], None),
    )
    ys = sampler.sample(
        [grow.held(unit, x, ~own, 0.31, 0.3), seat(crop, unit, x, len(crop.pieces) - n)],
        SIGMAS,
        search.rng,
        x,
        scale=6.0,
    )
    return max((judge.judged([crop], y, True) for y in ys), key=lambda s: own[s.pairs[0]] @ s.close**4).x

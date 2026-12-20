# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Search for a symmetric assembly by repeatedly folding crops and re-cropping."""

import functools
import itertools
from types import SimpleNamespace

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from . import crops, faults, groups, judge, nets, notes, pack, ripen, sampler, swaps
from .engines import SIZES, padded

BALL = 640  # Crop size in tokens, near the models' training crop size.


def near(view, within):
    """Return the trunk's probabilities that token pairs lie within a distance."""
    logp, edges = view.distogram()
    p, real = (
        (logp.exp() * logp.new_tensor(np.r_[edges, 99] <= within + 0.1)).sum(-1).cpu().numpy(),
        slice(getattr(view, "tokens", None)),
    )
    faults.check(p[real, real])
    return p


def touch(crop, within):
    """Return contact probabilities [crop.whole, tokens] between different chains."""
    return near(crop.view, within)[: crop.whole, : len(crop.res)] * (crop.piece[: crop.whole, None] != crop.piece)


def within(state, token, piece):
    """Gather trunk state at `token`, zeroing pair entries between different chain copies."""
    n = len(state["pair"])
    token, piece = (torch.as_tensor(x, device=state["pair"].device) for x in (token.clip(-n, n - 1), piece))
    same = (piece[:, None] == piece) & (piece > 0)
    return {
        k: torch.where(same[..., None], v[token[:, None], token], 0) if k == "pair" else v[token] * (piece > 0)[:, None]
        for k, v in state.items()
    }


def size(engine, tokens):
    """Return the crop size for chains with `tokens` tokens in total."""
    return next(
        n for n in SIZES if n >= min(max(3.4 * tokens, BALL), 1.4 * tokens + 520, tokens + 1200, engine.most_tokens)
    )


def merit(shell):
    """Return the score used to rank results, with extra weight on pLDDT."""
    return shell.score + 0.7 * shell.plddt.mean()


class Search:
    keep_ends = False
    lattice = None
    sided = False
    compact, narrower = False, False
    strained, mature = False, False
    alike = staticmethod(judge.alike)
    unmended = None  # Lattice and per-model trunk states saved partway through `nets.mend`.
    template = None
    dropped = None
    swapped = ()

    def __init__(self, engines, group, copies, seed=0):
        self.engines, self.chains, self.rng, self.hand = engines, engines[0].chains, np.random.default_rng(seed), 1
        self.group, self.state, self.known, self.alone = (
            group,
            SimpleNamespace(shells=[], forms=[], pooled=0, starts=0, rounds=0),
            {},
            {},
        )
        T, entities, self.extras = nets.plan(group, [len(c.sequence) for c in self.chains], copies, self.lattice)
        self.whole = crops.Unit(self.chains, entities * (copies[entities[0]] if T else 1), groups.rotations(group))
        self.unit = crops.Unit(self.chains, entities, groups.patch(T), T) if T else self.whole
        self.spare = {}

    def run(self, rounds):
        """Return the final asymmetric unit and all atoms [rotations, atoms, 3]."""
        if not (shells := self.explore(rounds)):
            raise RuntimeError("every round of the search failed")
        best = self.attempt(nets.other_side, self, shells[0]) or shells[0]
        best = self.improved(self.attempt(swaps.rejoined, self, best) or best)
        if not (shell := self.attempt(nets.settle, self, best)):
            self.engines = self.engines[:1]
            shell = nets.settle(self, best)
        return self.attempt(self.fold, shell) or self.fold(shell)

    def improved(self, best):
        again = self.attempt(self.refine, self.engines[0], best.unit, best.x) or best
        if merit(again) > merit(best) - 0.05:
            best = again
        else:
            self.engines = self.engines[best.engine :] + self.engines[: best.engine]
        if best.unit.T:
            best = self.attempt(nets.mend, self, best) or best
        return best

    def attempt(self, step, *arguments):
        """Run a step, returning None on a non-fatal error so the search can go on."""
        try:
            return step(*arguments)
        except Exception as error:
            faults.caught(error)

    def look(self, engine, crop, passes=4, known=None, rows=0):
        """Run the trunk on a crop, starting from any known per-chain states."""
        view = crop.view = engine.view(crop.pieces, int(self.rng.integers(2**31)))
        entity, residue, piece = padded(
            np.concatenate([np.broadcast_arrays(*p, n) for n, p in enumerate(crop.pieces, 1)], 1), view.N, 1
        )
        if known := known or self.known.get(engine):
            view.state = functools.reduce(
                lambda a, b: {k: a[k] + b[k] for k in a},
                (within(state, at + residue, piece * (entity == e)) for e, (state, at) in known.items()),
            )
        if self.template:
            x, letters = (v.take(crop.res, 0, mode="clip") for v in self.template)
            view.template = (
                np.float32(np.nan_to_num(x) @ crop.unit.ops[crop.op].mT),
                letters,
                np.isfinite(x).all((1, 2)) & (crop.res < len(self.template[0])),
            )
        if rows:
            view.narrow(rows)
        view.recycle(passes)
        crop.trust = crop.depth
        if crop.whole:
            crop.trust = np.r_[np.full(crop.whole, 1.01), touch(crop, 10)[:, crop.whole :].max(0)]
        return crop

    def pool(self, crop):
        kind, found = self.unit.kind[crop.res], np.zeros((self.unit.kind.max() + 1,) * 2, np.float32)
        np.add.at(found, (kind[: crop.whole, None], kind), np.nan_to_num(touch(crop, 8)))
        self.state.pooled += np.minimum(np.maximum(found, found.T), 1)
        self.state.starts += crop.whole / len(self.unit.ca)

    def worth(self, shell):
        state = self.state
        if shell.starts < 0.8 * state.starts:
            shell.starts, shell.worth = (
                state.starts,
                merit(shell) + 0.03 * np.log(judge.expected(shell, state.pooled) / state.starts + 0.003),
            )
            shell.worth += 0.8 * judge.closed(shell) if self.group == "I" else 0
        return shell.worth

    def ranked(self, most=5):
        shells = sorted(self.state.shells, key=self.worth, reverse=True)
        return list(
            itertools.islice(
                (s for i, s in enumerate(shells) if all(self.alike(s, better) < 0.5 for better in shells[:i])), most
            )
        )

    def free(self, crop, steps=20):
        return sampler.sample([crop], sampler.levels(steps, 640), self.rng, steer=False)[0]

    def scatter(self, x, axis=None):
        unit, rng = self.unit, self.rng
        if axis is None:
            x = unit.gathered(x)
            axis, x = unit.directions(1, rng)[0], Rotation.random(rng=rng).apply(x - x.mean(0))
        else:
            over = Rotation.from_rotvec(groups.normal(np.cross(axis, [0.3, 0.5, 0.7])) * np.pi * rng.integers(2))
            x = (Rotation.from_rotvec(axis * rng.uniform(0, 2 * np.pi)) * over).apply(x - (x.mean(0) @ axis) * axis)
        count = lambda r: len(judge.between(unit, x[unit.cb] + r * axis, 5.0)[0])
        radii = (
            np.sqrt(max(60 * unit.T, len(unit.ops)) / 4 / np.pi)
            * (135 * len(unit.cb)) ** (1 / 3)
            * np.geomspace(6, 0.2, 90)
        )
        enough = count(radii[0]) + 0.12 * len(unit.cb)
        return x + axis * next((r for r in radii if count(r) > enough), radii[-1])

    def move(self, engine, x, copies=0, start=False, shown=True, passes=1, known=None):
        """Fold `self.unit` from noise among its neighbors in `x`, or with copies of itself.

        Default to one trunk pass, since recycling makes the trunk overconfident in the crop.
        """
        unit, rng, L, x = self.unit, self.rng, len(self.unit.chain), self.unit.gathered(x)
        if copies:
            views = [
                crops.Crop(unit, np.repeat(np.arange(copies), L), np.tile(np.arange(L), copies), np.ones(copies * L), L)
            ]
        elif L <= engine.most_tokens - 512:
            views = [crops.around(unit, x[unit.ca], range(len(unit.entities)), size(engine, L), rng, shown)]
        else:
            views = [
                crops.around(unit, x[unit.ca], [k], min(size(engine, n), max(1792, n + 256)), rng, shown)
                for k, n in enumerate(np.diff(unit.first))
            ]
        for view in views:
            self.look(engine, view, passes, known)
            if known is not None:
                known |= {e: (view.view.state, at) for (e, _), at in zip(view.pieces, view.starts) if at < view.whole}
            if start:
                self.pool(view)
        if len(views) == 1:
            sampler.relabel(views[0], self.free(views[0], 10), np.linalg.norm(x.mean(0) * [1, 1, not unit.cyclic]), rng)
        folds = [judge.judged(views, y) for y in sampler.sample(views, sampler.levels(24, 640), rng)]
        best = max(folds, key=lambda s: s.score + s.clashes - min(s.clashes, 0.15))
        return best, self.onward(best)

    def onward(self, best):
        if best.link and best.clashes < 0.15:
            return best.x
        turns = Rotation.from_matrix((unit := self.unit).ops).as_rotvec()[best.kinds[np.argsort(-best.strength), 1]]
        axes = [
            groups.normal(t) * (np.sign(t[2]) if unit.T else 1)
            for t in turns
            if (abs(t[2]) > 0.5 if unit.T else t.any())
        ]
        return self.scatter(best.x, axes[0] if axes and not unit.cyclic else None)

    def cover(self, unit, x, tokens, least=2):
        return crops.cover(unit, x[unit.ca], tokens, self.rng, least)

    def refine(self, engine, unit, x, radius=0):
        balls = [self.look(engine, ball, 3) for ball in crops.cover(unit, x[unit.ca], BALL, self.rng)]
        glue = sampler.Glue(balls, guide=x if self.sided else None, radius=radius)
        return max(
            (judge.judged(balls, y) for y in sampler.sample(balls, sampler.levels(10, 60), self.rng, x, glue)),
            key=lambda s: s.score,
        )

    def keep(self, engine, x, origin):
        self.state.shells.append(shell := self.refine(engine, self.unit, x))
        shell.engine, shell.origin, shell.starts = self.engines.index(engine), origin, 0
        return shell

    def begin(self, engine):
        unit = self.unit
        if engine not in self.alone:
            own = dict(zip(unit.entities, np.split(np.arange(len(unit.chain)), unit.first[1:-1])))
            self.alone[engine] = {e: self.look(engine, crops.Crop(unit, 0 * res, res, None)) for e, res in own.items()}
        x = np.concatenate(
            [
                y - y.mean(0) + self.rng.standard_normal(3) * y.std(0)
                for e in unit.entities
                for y in self.free(self.alone[engine][e], 10)[:1]
            ]
        )
        for crop in self.alone[engine].values():
            crop.view.cache = None  # Free the cache, since for a long chain it leaves no memory for `move`.
        return x + 1000 * unit.directions(1, self.rng), {
            e: (crop.view.state, 0) for e, crop in self.alone[engine].items()
        }

    def walk(self, engine, x, origin, known=(), **first):
        """Refold repeatedly from `x` until a result repeats."""
        path, known = [], self.known.get(engine, {}) | dict(known)
        x = self.move(engine, x, known=known, start=origin in ("alone", "whole"), **first)[1]
        while len(path) < 5 and all(
            judge.alike(path[-1], before) < 0.5 or before.clashes > 0.15 for before in path[:-1]
        ):
            result, x = self.move(engine, x, known=known)
            path.append(result)
        if (best := max(path, key=merit)).clashes < 0.3 or not self.state.shells:
            self.keep(engine, best.x, origin)

    def convinced(self):
        starts = lambda best: sum(
            s.origin in ("alone", "whole") and judge.alike(s, best) > 0.5 for s in self.state.shells
        )
        return any(starts(best) > max(1, (0.75 - best.score) / 0.02) for best in self.ranked(1))

    def round(self, engine):
        L, rng = len(self.unit.chain), self.rng
        most = min(len(self.unit.ops), engine.most_tokens // L, max(3, min(6, 2048 // L), min(10, 1536 // L)))
        for origin in ("alone", "alone", "whole" if most > 1 else "alone", "again"):
            (x, known), good = self.begin(engine), rng.choice(self.ranked(3) or [None])
            if origin == "alone":
                self.walk(engine, self.scatter(x), origin, known)
            elif origin == "whole":
                n = rng.integers(min(5, most), most + 1)
                self.walk(
                    engine,
                    min((self.scatter(x) for _ in range(4)), key=lambda y: np.linalg.norm(y.mean(0))),
                    origin,
                    copies=n,
                    passes=max(4, 6400 // max(n * L, BALL)),
                )
            else:
                sure = np.convolve(np.pad(good.plddt, 4, "edge"), np.ones(9), "valid")
                self.walk(engine, good.x, origin, passes=4, shown=sure >= np.quantile(sure, rng.uniform(0, 0.3)))
            if self.convinced():
                break
        else:
            if packed := self.group in ("T", "O", "I") and [
                self.keep(folder, x, "packed") for folder, x in pack.starts(self, engine)
            ]:
                self.walk(engine, max(packed, key=self.worth).x, "repacked")

    def unripe(self):
        return set(self.unit.entities)

    def ripened(self, entities):
        ripe = {
            e: self.attempt(ripen.ripen, self.engines, e, self.rng)
            for e in entities
            if len(self.chains[e].sequence) <= 1536
        }
        return {
            engine: {e: (states[k], 0) for e, states in ripe.items() if states} for k, engine in enumerate(self.engines)
        }

    def explore(self, rounds):
        """Return scored assemblies, best first."""
        L, state = len(self.unit.chain), self.state
        while state.rounds < rounds * min(0.75, 1280 / size(self.engines[0], L)) and not self.convinced():
            notes.show(f"Search round {state.rounds + 1}...")
            if state.rounds == 2:
                self.known = self.ripened(self.unripe())
                self.alone.clear()  # Clear in place so that the `Search` this was copied from also frees GPU memory.
            engine = self.engines[state.rounds % len(self.engines)]
            self.attempt(
                self.round, engine if engine.most_tokens >= min(2 * L, max(2560, L + 512)) else self.engines[0]
            )
            state.rounds += 1
        return self.ranked()

    def fold(self, shell):
        """Fold the final prediction, usually from noise, on crops covering the assembly."""
        notes.show("Predicting the full assembly...")
        unit = shell.unit
        for n in range(1, 6):
            # The fourth try uses smaller crops, as short chains that fit entirely in one crop can be confused.
            balls = self.cover(unit, shell.x, 384 if n == 4 else BALL, 4 + len(unit.ca) // 300)
            balls = [self.look(self.engines[0], ball, 3) for ball in balls]
            sigmas, start = (sampler.levels(20, low=2.0), None) if n < 5 else (sampler.levels(20, 40.0, 2.0), shell.x)
            # Weak matches in later tries may be a different ring, so recheck them with `judge.alike`.
            matches = lambda s: (share := self.alike(s, shell)) > 0.5**n and (
                share > 0.25 or judge.alike(s, shell) > 0.5**n
            )
            best = max(
                (
                    judge.judged(balls, x)
                    for _ in range(2)
                    for x in sampler.sample(balls, sigmas, self.rng, start, scale=6.0)
                ),
                key=lambda s: (matches(s), s.score),
            )
            if matches(best) and best.score > shell.score - 0.04 * n:
                break
        best.from_noise = start is None
        return best, sampler.release(balls, best.x, sampler.levels(5, 2.0, 0.05), self.rng)

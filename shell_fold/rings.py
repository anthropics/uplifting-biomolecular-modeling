# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Search for cyclic and dihedral ring assemblies.

A dihedral assembly is found as a cyclic half, then docked to its symmetric copy.
"""

import copy

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from . import arcs, crops, groups, grow, joints, judge, notes, sampler, search

SHORT = 400  # Maximum length, in residues, of a chain refolded in the ring's context.
# Vote weight of an assembly by origin, for counting agreement with the best one.
VOTES = {"alone": 1, "site": 0.4, "joined": 0.4, "stacked": 0.4, "spun": 0.4}


def weakest(shell, values):
    return judge.weakest(shell.unit, shell.kinds, np.bincount(shell.which, values, len(shell.kinds)))


def link(shell):
    """Return the weakest interface's confidence, weighting contacts by their confidence."""
    return weakest(shell, shell.close**3 / (np.bincount(shell.which, shell.close**2) + 3)[shell.which])


def holds(shell):
    return np.bincount(shell.unit.chain[shell.pairs[0]], shell.close**4, len(shell.unit.entities))


class Search(search.Search):
    def __init__(self, engines, group, copies, seed=0):
        super().__init__(engines, group, copies, seed)
        self.state.parts, self.state.evidence = {}, joints.Evidence(self.chains[: max(self.unit.entities) + 1])

    def run(self, rounds):
        """Run the search, adding one with ESMFold2 first for some inputs with a shallow MSA."""
        thin, names = (
            any(len(protein["msa"]) < 10 for protein in self.engines[0].whole),
            [engine.given[0] for engine in self.engines],
        )
        twice = thin and names == ["openfold3", "esmfold2"] and len(self.unit.ca) <= 2048 and not self.extras
        other = twice and self.attempt(
            search.Search.run,
            Search(self.engines[::-1], self.group, np.bincount(self.unit.entities), copy.deepcopy(self.rng)),
            rounds,
        )
        return max(
            filter(None, [super().run(rounds), other]),
            key=lambda result: (result[0].from_noise, search.merit(result[0])),
        )

    def part(self, entities, group=None):
        """Return a search over some chains, with cyclic symmetry unless `group` is given."""
        part, entities, group = copy.copy(self), sorted(entities), group or "C" + self.group[1:]
        if (entities, group) != (self.unit.entities, self.group):
            part.unit, part.group, part.alone, part.state = (
                crops.Unit(self.chains, entities, groups.rotations(group)),
                group,
                {},
                copy.copy(self.state),
            )
            part.state.shells = self.state.parts.setdefault((group, *entities), [])
        return part

    def pool(self, crop):
        self.state.evidence.add(crop, 0.3, crop.whole)

    def worth(self, shell):
        """Score an assembly by confidence and contacts, penalizing overlap and poor docking energy."""
        unit, (i, g, j), evidence = shell.unit, shell.pairs, self.state.evidence
        if not hasattr(shell, "nearest"):
            cb = np.c_[unit.copies(shell.x[unit.cb]).reshape(-1, 3), 1e3 * np.tile(unit.kind, len(unit.ops))]
            shell.nearest = (
                cKDTree(cb, balanced_tree=False).query(np.c_[cb[i, :3], cb[j, 3]])[1] == g * len(unit.cb) + j
            )
            chains = 2 * np.log(holds(shell) + 2) + 10 * np.bincount(unit.chain, shell.plddt) / np.diff(unit.first)
            shell.merit, shell.crops = (
                chains.mean() + np.log(link(shell) + 0.03) - 10 * arcs.overlap(unit, shell.x, shell.plddt),
                None,
            )
        if shell.crops != evidence.crops:
            shell.crops, shell.backing = (
                evidence.crops,
                weakest(shell, shell.nearest * shell.close**2 * evidence.specific[unit.kind[i], unit.kind[j]]),
            )
        return shell.merit + 1.2 * np.log(shell.backing + 0.3) - 3 * getattr(shell, "lag", 0)

    @staticmethod
    def alike(a, b):
        kind, sure = b.unit.kind, b.close**2
        kept = sure * np.isin(*(kind[i] * 100_000 + kind[j] for i, _, j in (b.pairs, a.pairs)))
        r, other = (np.bincount(kind, np.hypot(*s.x[s.unit.ca, :2].T))[kind] / np.bincount(kind)[kind] for s in (b, a))
        shape = np.average(1 / (1 + ((r - other) / (3 + r / 20)) ** 2), weights=joints.firmness(b)) ** 2
        return min(
            shape, (kept.sum() + 0.01) / (sure.sum() + 0.01), (weakest(b, kept) + 0.01) / (weakest(b, sure) + 0.01)
        )

    def cover(self, unit, x, tokens, least=2):
        i, g, j = judge.between(unit, cb := x[unit.cb], 10)
        a, b, over, middles = (
            unit.chain[i],
            unit.chain[j],
            unit.ops[g, 2, 2] < 0,
            (cb[i] + np.matvec(unit.ops[g], cb[j])) / 2,
        )
        joint = np.where((a < b) | (a == b) & over, 2 * (a * len(unit.entities) + b) + over, 0)
        given = [
            p[np.exp(-cdist(p, p) / 15).sum(1).argmax()]
            for k in np.unique(joint[joint > 0])[:8]
            for p in [middles[sampler.spread(joint == k, 300)]]
        ]
        return crops.cover(unit, x[unit.ca], tokens, self.rng, least, np.reshape(given, (-1, 3)))

    def refine(self, engine, unit, x):
        """Refine an assembly from crops of it.

        Rings need more noise than shells, or bent regions stay bent.
        """
        balls = [self.look(engine, ball, 3) for ball in self.cover(unit, x, search.BALL)]
        return max(
            (
                judge.judged(balls, y, True)
                for y in sampler.sample(balls, sampler.levels(14, 200), self.rng, x, scale=6.0)
            ),
            key=lambda s: s.score,
        )

    def keep(self, engine, x, origin, lag=0, tries=0):
        """Refine and score with the first model so that scores are comparable."""
        shell = super().keep(self.engines[0], self.unit.gathered(x), origin)
        shell.finder, shell.round, shell.lag, shell.tries, shell.votes = (
            self.engines.index(engine),
            self.state.rounds,
            lag,
            tries,
            0 if tries else VOTES.get(origin, 0),
        )
        return shell

    def best(self, engine=None):
        return max(self.state.shells, key=lambda s: self.worth(s) + (self.engines[s.finder] is engine), default=None)

    def sure(self):
        """Return whether enough starting points have converged on the best assembly.

        Docking only confirms how two rings meet, so a stacked assembly has not converged if its
        rings are much taller or flatter than the best cyclic half.
        """
        half = (best := self.best()) and best.origin in ("stacked", "met") and self.part(self.unit.entities).best()
        if half and abs(half.x[:, 2].std() - best.x[:, 2].std()) > 5:
            return False
        return best and sum(s.votes for s in self.state.shells if s.votes and self.alike(s, best) > 0.5) > max(
            1, 7.5 - 10 * link(best)
        )

    def early(self):
        return self.state.rounds < (4 if self.unripe() else 2)

    def convinced(self):
        return not self.early() and self.sure()

    def unripe(self):
        best = max((s for s in self.state.shells if s.round < 2), key=lambda s: s.plddt.mean(), default=None)
        return {
            e for k, e in enumerate(self.unit.entities) if not best or np.median(best.plddt[self.unit.chain == k]) < 0.8
        }

    def polish(self, times):
        """Further refine the most promising assemblies."""
        for shell in self.state.shells:
            shell.tries = min(shell.tries, 2)
        for _ in range(times if self.state.shells else 0):
            if (shell := max(self.state.shells, key=lambda s: self.worth(s) + 5 / 2**s.tries)).tries > 2:
                break
            for other in self.state.shells:
                other.tries += self.alike(other, shell) > 0.7
            x, k = shell.x, holds(shell).argmin()
            if (
                self.unit.cyclic
                and self.unit.entities[1:]
                and np.diff(self.unit.first)[k] < SHORT
                and link(shell) < 0.65
                and self.rng.random() < 0.5
            ):
                x = arcs.beside(self, self.engines[0], x, k)
            self.keep(self.engines[shell.finder], x, shell.origin, shell.lag, shell.tries)

    def inherit(self, shell):
        if shell:
            some = [
                k
                for k, e in enumerate(shell.unit.entities)
                if shell.unit.entities[:k].count(e) < self.unit.entities.count(e)
            ]
            self.keep(
                self.engines[shell.finder],
                shell.x[np.isin(shell.unit.chain[shell.unit.residue], some)],
                "part",
                tries=2,
            )

    def join(self, engine, ring, e):
        k, own = self.unit.entities.index(e), self.part([e]).best()
        both = lambda x: np.insert(ring.x, np.searchsorted(ring.unit.residue, ring.unit.first[k]), x, 0)
        for x in map(both, joints.sites(self, ring, e)):
            self.keep(
                engine, arcs.beside(self, self.engines[0], x, k) if len(self.chains[e].sequence) < SHORT else x, "site"
            )
        for lag, x in joints.joined(self, ring, own) if own and link(own) > 0.3 else ():
            self.keep(engine, both(x), "joined", lag / 2)

    def build(self, engine):
        """Build a ring one chain at a time, adding the likeliest partner first."""
        entities, evidence = self.unit.entities, self.state.evidence
        singles = [self.part([e]) for e in sorted(set(entities))]
        for part in singles if singles[1:] else ():
            if not part.sure():
                arcs.fold(part, engine)
        if not (part := self.part(set(entities))).sure():
            part = max(singles, key=lambda p: holds(p.best())[0] if p.best() else -1)
        while part.best() and (
            left := [
                p.unit for p in singles for e in p.unit.entities if part.unit.entities.count(e) < entities.count(e)
            ]
        ):
            part.inherit(self.best())
            part.polish(2)
            ring = part.best(engine)
            (e,) = max(
                left, key=lambda guest: np.sort(evidence.unmet(ring.unit, guest, (ring.unit, ring.x)), None)[-30:].sum()
            ).entities
            if not (part := self.part([e, *ring.unit.entities])).sure():
                part.join(engine, ring, e)

    def spread(self, part, turns):
        ring = part.best()
        x = np.concatenate(
            [
                y @ R.T
                for y in np.split(ring.x, np.searchsorted(ring.unit.residue, ring.unit.first[1:-1]))
                for R in turns
            ]
        )
        self.keep(self.engines[ring.finder], x, "spread", ring.lag).votes = 2 * part.sure()

    def repeat(self, engine, copies):
        entities, n = self.unit.entities[::copies], len(self.unit.ops)
        narrow, wide, double = (self.part(entities, group) for group in (self.group, f"C{n * copies}", f"D{n}"))
        arcs.fold(wide, engine)
        if wide.best() and (not narrow.best() or self.worth(wide.best()) > self.worth(narrow.best()) - 0.5):
            self.spread(wide, [arcs.screwed(np.eye(3), 2 * np.pi * k / n / copies) for k in range(copies)])
        if copies == 2 and narrow.best():
            if not double.sure():
                double.stack(engine, narrow)
            self.spread(double, [np.eye(3), np.diag(joints.OVER)])

    def stack(self, engine, half):
        """Dock the two halves of a dihedral assembly."""
        ring, kinds = half.best(engine), set(self.unit.entities)
        for e in kinds:
            self.attempt(joints.probe, self, ring, e, 16 // len(kinds))
        for lag, x in joints.stacked(self, ring):
            self.keep(engine, x, "stacked", lag)
        if self.state.rounds % 2 or not self.state.shells:
            self.keep(engine, grow.stacked(self, self.engines[0], ring.x), "met", 0.5)
        dimers = lambda s: np.bincount(s.pairs[1], s.close**4, len(self.unit.ops)) * (self.unit.ops[:, 2, 2] < 0)
        shell = max(self.state.shells, key=lambda s: dimers(s).max())
        for lag, x in (
            joints.spun(self, shell, dimers(shell).argmax()) if dimers(shell).max() > holds(ring).sum() / 2 else ()
        ):
            self.keep(engine, x, "spun", lag)

    def explore(self, rounds):
        """Explore, then also try a twisted twofold interface if the best assembly was stacked.

        The negative `lag` favors the twisted interface, since the model is about as confident in a
        wrong twist.
        """
        found = super().explore(rounds)
        if found and found[0].origin == "stacked" and (x := self.attempt(joints.twisted, self, found[0])) is not None:
            (other := copy.copy(self)).rng = copy.deepcopy(self.rng)
            self.attempt(other.keep, self.engines[0], x, "stacked", -0.5)
        for best in self.ranked(1):
            self.attempt(self.unfold, best)
        return self.ranked()

    def unfold(self, best):
        """Try, and slightly favor, the outward form of a double ring's inward-folded end, such as a vault's cap."""
        if not self.unit.cyclic and (x := arcs.turned_out(best)) is not None:
            notes.say(
                f"A chain end doubled back in the best {self.group} ring, so it was also tried pointing outward. The "
                "models can be confident either way, so compare several seeds."
            )
            (other := copy.copy(self)).rng = copy.deepcopy(self.rng)
            for _ in range(3):
                x = other.keep(self.engines[0], x, best.origin, best.lag - 0.2).x

    def round(self, engine):
        entities, rounds, dihedral, first = self.unit.entities, self.state.rounds, not self.unit.cyclic, self.engines[0]
        half, kinds, copies = self.part(entities), self.part(set(entities)), np.gcd.reduce(np.bincount(entities))
        doubtful = lambda: not (half.sure() or self.sure())
        for folder in self.engines if self.early() or not kinds.sure() else ():
            self.attempt(
                arcs.fold,
                kinds,
                folder,
                self.part(set(entities), "D" + self.group[1:]) if dihedral or copies == 2 else None,
            )
        if dihedral and doubtful():
            half.inherit(self.best())
        if copies > 1 and doubtful():
            self.attempt(half.repeat, engine, copies)
        if 1 < len(entities) < 8 and doubtful():
            self.attempt(half.build, engine)
        if rounds % 2 and half.best() and (rounds == 1 or doubtful()):
            half.keep(first, grow.regrown(half, first, half.best()), "grown")
        if (
            not self.state.shells
            and not half.best()
            or rounds
            and doubtful()
            and link(self.best() or half.best()) < 0.6
        ):
            x, known = self.begin(first)
            self.walk(first, self.scatter(x), "alone", known)
            self.walk(first, self.best().x, "again", passes=4)
        half.polish(6)
        if dihedral:
            if half.best() and not self.sure():
                self.stack(engine, half)
            self.polish(4)

    def improved(self, best):
        """Check some low-scoring docked dihedral assemblies for rings joined by the wrong faces."""
        if (
            best.origin == "stacked"
            and best.score < 0.6
            and len(self.chains) == len(self.unit.entities) == 1
            and len(self.unit.ops) <= 60
        ):
            other = search.Search(self.engines[:1], self.group, [1], copy.deepcopy(self.rng))
            if (
                (found := other.explore(2))
                and other.worth(found[0]) > other.worth(best)
                and np.corrcoef(abs(found[0].x[:, 2]), abs(best.x[:, 2]))[0, 1] < -0.8
            ):
                best = self.attempt(self.keep, self.engines[0], found[0].x, "alone") or best
        return super().improved(best)

    def fold(self, shell):
        """Let another model make the prediction if it is much more confident."""
        for engine in self.engines[1:]:
            (other := copy.copy(self)).engines, other.rng = [engine], self.rng.spawn(1)[0]
            if (again := self.attempt(other.refine, engine, shell.unit, shell.x)) and search.merit(
                again
            ) > search.merit(shell) + 0.05:
                return other.fold(again)
        return super().fold(shell)

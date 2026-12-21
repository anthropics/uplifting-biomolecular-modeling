# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Fold extra proteins (guests), such as decoration proteins and pentons, onto a shell.

Each probe folds whole guest chains with a nearby patch of the shell.
"""

import collections
import copy
import itertools
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from . import crops, judge, notes, ripen, sampler, search as searching, sites
from .engines import SIZES
from .groups import normal

FEW, MANY = 12, 90  # Probe cost limits per guest, in 1,024-token probes.
SURE = 400
# Binding mode. `axis` is a symmetry order or 0. `side` is 1 outside the shell, -1 inside and 0 otherwise.
Way = collections.namedtuple("Way", "axis guests side")
CORNER = Way(5, 5, 0)


def attach(search, shell):
    """Add the extra proteins to the shell, most abundant first.

    Guests that may compete for sites are placed after the others.
    """
    host, finders, guests, choosy = sites.Host(shell.unit, shell.x, shell.plddt), {0}, [], []
    left = dict.fromkeys(sorted(search.extras, key=search.extras.get, reverse=True), np.inf)
    for e in (e for e in left if len(search.chains[e].sequence) <= 768):
        for engine, state in zip(search.engines, search.attempt(ripen.ripen, search.engines, e, search.rng, 16) or ()):
            search.known.setdefault(engine, {})[e] = state, 0
    while left:
        last, guest = left.pop(e := max(left, key=left.get)) < np.inf or not left, Guest(search, host, e)
        notes.show(f"Placing protein {e + 1}...")
        if (best := guest.best(MANY if last else FEW)).worth < SURE and not last:
            left[e] = best.worth
            continue
        finders.add(best.engine)
        guests.append(guest)
        if 1 < guest.copies < max(np.bincount(shell.unit.entities)):
            choosy.append(guest)
        else:
            host = guest.onto(host)
    for guest in ordered(host, choosy):
        host = guest.onto(host)
    for guest in guests:  # Spare copies go last so they don't take others' sites.
        host = guest.elsewhere(host)
    shells = {
        k: search.refine(engine, host.unit, search.refine(engine, host.unit, host.x).x)
        for k, engine in enumerate(search.engines)
        if k in finders
    }
    k = max(shells, key=lambda k: searching.merit(shells[k]) - 0.05 * (k > 0))
    search.engines, shell = search.engines[k:] + search.engines[:k], shells[k]
    for e in search.extras:
        shell = search.attempt(swapped, search, shell, e) or shell
    return shell


def swapped(search, shell, e):
    """Swap N-terminal tips between paired copies of protein e if refolding improves confidence."""
    unit, residue, n = shell.unit, search.chains[e].residue, search.extras[e]
    own = np.take(unit.entities, unit.chain) == e
    plddt, chains = (
        shell.plddt[own].reshape(n, -1),
        unit.copies(shell.x[own[unit.residue]]).reshape(-1, len(residue), 3),
    )
    hinge = (np.maximum.accumulate(plddt, 1) - plddt).sum(0)[:40].argmax()
    points = chains[:, residue == hinge].mean(1)
    np.fill_diagonal(gaps := cdist(points[:n], points), np.inf)
    partner = gaps.argmin(1) % n
    paired = (partner[partner] == np.arange(n)) & (gaps.min(1) < 20) & ((plddt + plddt[partner])[:, hinge] / 2 < 0.6)
    if paired.any() and 5 < hinge < plddt.shape[1] / 2:
        tips, x, trial = np.outer(paired, np.arange(plddt.shape[1]) < hinge), shell.x.copy(), copy.copy(search)
        x[own[unit.residue]] = np.concatenate(np.where(tips[:, residue, None], chains[gaps.argmin(1)], chains[:n]))
        trial.rng = copy.deepcopy(search.rng)  # Copy the RNG so a rejected swap leaves results unchanged.
        rival = trial.refine(search.engines[0], unit, x)
        if (rival.plddt - shell.plddt)[own][tips.ravel()].mean() > 0.05 and searching.merit(rival) > searching.merit(
            shell
        ):
            return rival


def warn(search):
    for e in filter(search.spare.get, search.spare):
        notes.say(
            f"No good binding site was found for {search.spare[e]} of the {search.extras[e]} copies of protein "
            f"{e + 1}. Such copies (its last chains in each asymmetric unit) are probably misplaced, even if the "
            "score is high. Check 'copies' for every protein."
        )


def ordered(host, rivals):
    """Order competing guests by copy count, or by best fold score if that fits better."""

    def tried(order, host=host):
        for guest in order:
            host = guest.onto(host)
        return np.array(
            [sum(guest.fit * guest.copies for guest in order), len(judge.between(host.unit, host.ca[0], 3.5)[0])]
        )

    rarest, surest = (
        sorted(rivals, key=lambda guest: guest.copies),
        sorted(rivals, key=lambda guest: -max(f.worth for f in guest.folds)),
    )
    gain, clashes = tried(surest) - tried(rarest) if surest != rarest else (0, 0)
    # Many more clashes may mean a large protein covers a small one.
    return surest if gain > 0.02 and clashes < 30 else rarest


def ways(host, copies):
    """Return fixed prior odds for each way a guest may bind."""
    # Guests can lie side by side around a large ring, whose own axis is not in `host.axes`.
    large = np.isclose(host.unit.ops[:, 2, 2], 1).sum() > 6
    counts, odds = (
        lambda *orders: [axis.count for axis in host.axes if axis.order in orders],
        {(0, n, 0): n**-3 if host.axes and not large else 1 for n in (1, 2, 3)},
    )
    for n in (n for n in (3, 2, 5, 6, 4) if min(counts(n), default=np.inf) <= copies):
        outside = (0.5 if n == 6 else 1) * (
            1 if copies in sites.sums(counts(n, 5) if n > 4 else [*counts(n), n]) else 0.2
        )
        odds |= {(n, n, 1): outside, (n, n, -1): outside / 4}
    odds |= {
        (6, n, 1): 1 / min(n, 2)
        for n in (1, 2, 3)
        if copies in sites.sums(c * n // 6 for c in counts(6) if c * n % 6 == 0)
    }
    if sum(axis.count for axis in host.axes if axis.order == 5 and axis.gap > 16) == copies:
        odds[CORNER] = 20
    return {Way(*way): v for way, v in odds.items()}


class Guest:
    def __init__(self, search, host, e):
        self.search, self.host, self.chain, self.copies = search, host, search.chains[e], search.extras[e]
        self.unit, self.odds, self.folds = (
            crops.Unit(search.chains, [*host.unit.entities, e], host.unit.ops),
            ways(host, self.copies),
            [],
        )
        self.maps = {
            k: [] for k, engine in enumerate(search.engines) if engine.most_tokens >= len(self.chain.sequence) + 256
        }

    def best(self, most):
        """Run probes with a soft budget of `most` and return the best fold."""
        spent, tried, best = collections.Counter(), collections.defaultdict(list), None
        while (total := spent.total()) < min(most, FEW * max(1, SURE / best.worth if best else 1)) or sum(
            map(len, tried.values())
        ) < 6:
            if (
                again := best
                and 2 * spent["again"] + 5 < total
                and max(self.folds, key=lambda f: f.own**2 * self.odds[f.way] * f.sound / len(tried[f.place]))
            ):
                way, place = again.way if again.all_bound or again.sound > 3 else Way(0, 1, 0), again.place
            else:
                odds = (
                    lambda way: self.odds[way]
                    * max([1] + [f.sound for f in self.folds if f.way.guests == way.guests]) ** 0.5
                )
                way = max(
                    self.odds, key=lambda way: odds(way) / (0.5 + spent[way] if way.axis else 1.3 + spent[way] / 3)
                )
                place = way if way.axis else len(tried)
            tried[place].append(
                engine := min(self.maps, key=lambda k: (tried[place].count(k), sum(tried.values(), []).count(k)))
            )
            (crop, axis), rows = (
                self.cut(way, again),
                self.search.rng.choice([0, 96, 24] + ([again.rows] * 2 if again else [])),
            )
            passes = 12 if len(crop.res) <= (1024 if again and total > FEW else 768) else 6
            spent["again" if again else way] += 0.1 + (len(crop.res) / 1024) ** 2 * (passes + 3) / 10
            if self.search.attempt(
                self.probe, crop, axis, passes, dict(way=way, place=place, engine=engine, rows=rows)
            ):
                best = self.judged()
        while best and astray(best, self.folds):
            self.folds = [f for f in self.folds if f is not best]
            best = self.judged()
        return best

    def cut(self, way, again=None):
        """Return a probe's crop and its symmetry axis, which may be None."""
        host, rng, L, axis = self.host, self.search.rng, len(self.chain.sequence), None
        n = min(way.guests, max(1 + (L < 1100), (2200 if way == CORNER else rng.choice([900, 1800])) // L))
        if way.axis:
            axis = rng.choice(
                [a for a in host.axes if a.order == way.axis and a.count * way.guests <= self.copies * way.axis]
            )
            centre = axis.centres[way.side] + (
                1 + 1.5 * (1 - n / way.guests) * max(axis.gap, 3 * L ** (1 / 3))
            ) * normal(np.cross(axis.up, rng.standard_normal(3)))
        elif again:
            centre = rng.normal(again.foot, 3)
        else:
            odds = host.firm / np.bincount(host.unit.kind)[host.unit.kind]
            points = rng.choice(host.ca[0], 200, p=odds / odds.sum()) + 12 * normal(rng.standard_normal((200, 3)))
            centre = points[np.argmax(host.solid.query(points)[0] > 8)]
        tokens = next(
            size
            for size in SIZES
            if size
            >= np.clip(
                n * L + rng.choice([300, 600, 900][: 3 if again else 2] if axis else [300, 450]),
                512,
                max(2560, L + 256),
            )
        )
        op, res, depth = crops.nearest(np.where(np.c_[host.firm > 0.1], host.ca, np.nan), centre, tokens - n * L)
        return crops.Crop(
            self.unit,
            np.r_[np.zeros(n * L, int), op],
            np.r_[np.tile(len(host.firm) + np.arange(L), n), res],
            np.r_[np.ones(n * L), depth],
            n * L,
        ), axis

    def probe(self, crop, axis, passes, origin):
        """Fold a crop unconstrained, and also with ring symmetry if several guests share an axis."""
        search, host = self.search, self.host
        search.look(search.engines[origin["engine"]], crop, passes, rows=origin["rows"])
        expected = np.minimum(by_kind(crop, np.nan_to_num(searching.touch(crop, 8))).mean(0), 1)
        folds = [read(host, crop, expected, y, free=True, **origin) for y in search.free(crop, 16)]
        if axis and crop.piece[crop.whole] > 1:
            ring = Ring(
                host,
                crop,
                axis,
                origin["way"].guests,
                np.maximum(folds[0].plddt / folds[0].plddt.max(), 0.4)[self.chain.residue] ** 4,
            )
            folds += [
                read(host, crop, expected, y, free=False, **origin)
                for y in sampler.sample([crop], sampler.levels(20, 160), search.rng, steer=ring)
            ]
        self.maps[origin["engine"]].append((origin["way"].guests, expected))
        self.folds += folds
        return folds

    def judged(self):
        """Score all folds and return the best, placed on the shell."""
        stacks = [list(map(np.array, zip(*some))) for some in self.maps.values() if some]
        for f in self.folds:
            ring = min(
                support(maps, f.ring) @ (same := guests == f.way.guests) / (same.sum() + 0.5) for guests, maps in stacks
            )
            f.sound = (1 + min(ring, 5) ** 2 / 2) * f.fit
            f.worth = (
                self.odds[f.way]
                * f.sound
                * f.own
                * np.prod([np.mean(support(maps, f.pairs) ** 2) for _, maps in stacks]) ** (1 / len(stacks))
            )
        while not (best := max(self.folds, key=lambda f: f.worth)).chains:
            fit, best.chains, _ = self.host.spread(best, self.copies)
            best.fit, best.worth = best.fit * fit, best.worth * fit
        return best

    def onto(self, host):
        """Add the best fold's copies to the host, except those without a site."""
        best, *_ = folds = sorted(self.folds, key=lambda f: -f.worth)
        self.fit, chains, spare = host.spread(
            best,
            self.copies,
            [f for f in folds if f.free and np.isin(best.pairs, f.pairs).sum() > 0.6 * len(best.pairs)][:16],
        )
        self.search.spare[self.unit.entities[-1]], self.stack = spare, chains[self.copies - spare :]
        return self.added(host, chains[: self.copies - spare], best.plddt, best.core)

    def elsewhere(self, host):
        """Add the remaining copies at unoccupied sites from the next-best folds."""
        folds, stack = sorted(self.folds, key=lambda f: -f.worth), iter(self.stack)
        options = (
            (chain, f.core)
            for f in folds
            for fit, site, _ in sorted(zip(*self.host.places(f)), key=lambda place: -place[0])
            if fit > 0.2
            for chain in site
        )
        for _ in self.stack:
            # Use a uniform pLDDT so the clash check includes low-confidence residues.
            room = sites.Host(host.unit, host.x, np.ones_like(host.plddt), cores=host.cores).room
            host = self.added(
                host,
                [next(itertools.chain((chain for chain, core in options if room([], chain[core])), stack))],
                folds[0].plddt,
            )
        return host

    def added(self, host, chains, plddt, core=slice(0)):
        """Add chains to the assembly.

        Later proteins must avoid the `core` atoms even at low pLDDT, since ESMFold2 can
        underestimate pLDDT.
        """
        cores = [*host.cores, *(chain[core] for chain in chains)]
        unit = crops.Unit(self.search.chains, host.unit.entities + self.unit.entities[-1:] * len(chains), host.unit.ops)
        return sites.Host(
            unit, np.concatenate([host.x, *chains]), np.r_[host.plddt, np.tile(plddt, len(chains))], host.main, cores
        )


def by_kind(crop, pairs):
    """Sum [guest tokens, tokens] values by `unit.kind`, giving [guests, residues * kinds]."""
    return (pairs @ np.float32(crop.unit.kind[crop.res, None] == np.unique(crop.unit.kind))).reshape(
        crop.piece[crop.whole], -1
    )


def support(expected, pairs):
    """Score `pairs` by expected contacts, about 5 to 10 for a confident interface."""
    return expected[..., pairs].sum(-1) / np.sqrt(len(pairs) + 20) + 1e-3


def astray(fold, folds):
    """Return whether a restrained fold's guest shape differs from similar unrestrained folds.

    Contact scores miss this, since a chain end bound to the wrong partner copy has the same contacts.
    """
    alike = [
        f
        for f in folds
        if f.free and f.worth > fold.worth / 2 and np.isin(fold.pairs, f.pairs).sum() > 0.6 * len(fold.pairs)
    ]
    if not fold.free and len(alike) >= 4:
        d = np.array([cdist(x := f.guests[0][fold.core], x[:: len(x) // 32 + 1]) for f in (fold, *alike)])
        off = np.median(abs(d - np.median(d[1:], 0)), -1) > 5
        return (off[0] & (off[1:].mean(0) <= 0.25)).sum() >= 5


def read(host, crop, expected, y, **origin):
    G, L, d, found = (
        crop.whole,
        crop.starts[1],
        cdist(y[crop.cb[: crop.whole]], y[crop.cb]),
        crop.view.confidence(y - y.mean(0)),
    )
    pairs = [np.flatnonzero(v) for v in by_kind(crop, (d < 8) & (crop.piece >= G // L))]
    own = np.array([support(expected, some) for some in pairs])
    k, *others = bound = [k for k in np.argsort(-own) if own[k] >= 0.5 * own.max()]
    f, mine = (
        SimpleNamespace(**origin, own=own[k], pairs=pairs[k], all_bound=len(bound) == len(own), chains=None),
        np.arange(L) + k * L,
    )
    near = G + (found["close"][G:, mine] / (1 + (d[mine, G:].T / 8) ** 4)).sum(1).argsort()[-20:]
    known = found["close"][near][:, mine].mean(0)
    f.plddt, f.foot = (
        found["plddt"][mine] * np.minimum(1, 2 * known / known.max()),
        np.median(host.ca[crop.op[near], crop.res[near]], 0),
    )
    f.guests, f.core, f.ball = (
        y[crop.token < G].reshape(len(own), -1, 3)[bound],
        crop.ca[:L][f.plddt >= 0.6 * f.plddt.max()],
        (y[crop.ca[G:]], crop.res[G:], crop.piece[G:]),
    )
    f.ring, f.fit = (
        np.flatnonzero(by_kind(crop, (d < 8) & np.isin(crop.piece, others))[k]),
        1 / (1 + (d[mine][:, crop.piece != k] < 3).sum() / 5),
    )
    return f


class Ring:
    def __init__(self, host, crop, axis, order, w):
        self.crop, self.w, self.firm = crop, w, np.r_[np.zeros(crop.whole), host.firm[crop.res[crop.whole :]]]
        self.x, orders = (
            crop.place(np.r_[host.x, np.zeros((len(w), 3))]) - axis.point,
            list(itertools.permutations(range(crop.piece[crop.whole]))),
        )
        self.turns = Rotation.from_rotvec(np.outer(np.arange(order) * 2 * np.pi / order, axis.up)).as_matrix()[orders]

    def __call__(self, ys, sigma, afresh):
        (y,), crop, off = ys, self.crop, 0
        for _ in range(3):
            y = sampler.moved(
                y, *sampler.superpose(y[:, crop.ca], self.x[crop.ca], self.firm * (crop.depth + 0.1) / (1 + off / 25))
            )
            off = ((y - self.x)[:, crop.ca] ** 2).sum(-1)
        y = np.where((self.firm[crop.token, None] > 0.5) & (sigma > 4), self.x, y)
        y[:, crop.token < crop.whole] = [
            self.even(guests.reshape(-1, len(self.w), 3)) for guests in y[:, crop.token < crop.whole]
        ]
        return y, np.eye(3)[None, None], np.zeros((1, 1, 3))

    def even(self, guests):
        for _ in range(2):
            R = self.turns[(guests[:, sampler.spread(self.w, 16)] @ self.turns.mT).var(1).sum((1, 2)).argmin()]
            ring = np.concatenate((guests @ R.mT).mean(0) @ R)
            guests = sampler.moved(
                guests, *sampler.superpose(np.concatenate(guests), ring, np.tile(self.w, len(guests)))
            )
        return ring

    def place(self, y):
        return [y]

# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Search for helical assemblies such as filaments and tubes.

The symmetry is a lattice of (angle, height) pairs that contains (2 pi, 0). Candidate helices are
fitted to interfaces seen in unconstrained folds of chain segments. Crops cut from a candidate are
then folded under its symmetry, refitting twist and rise unless they are given.
"""

import copy
import itertools
import math
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from . import crops, groups, judge, notes, sampler, search, stretches
from .engines import SIZES

TURN, UP, OVER, FLAT = np.array([2 * np.pi, 0]), sampler.UP, np.array([1, -1, -1.0]), np.array([1, 1j, 0])


def turned(angle, over=0):
    """Return rotations about z, after a half turn about x where `over` is 1."""
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c, -s, 0 * c, s, c, 0 * c, 0 * c, 0 * c, 0 * c + 1], -1).reshape(*np.shape(c), 3, 3) * np.where(
        np.asarray(over)[..., None, None], OVER, 1
    )


class Helix(crops.Unit):
    """Unit with screw and cyclic symmetry about z, and optionally a dyad along x."""

    def __init__(self, chains, entities):
        super().__init__(chains, entities, np.eye(3)[None])

    def index(self, step, turn, over):
        return ((2 * np.abs(step) - (step > 0)) * self.order + turn % self.order) * (1 + self.dyad) + over

    def wound(self, x, twist, rise, order, dyad, least=3):
        """Return a copy with the given symmetry and enough screw steps to cover crops around x."""
        new = copy.copy(self)
        reach = np.ptp(x[:, 2]) + dyad * 2 * abs(x[:, 2].mean()) + 60
        new.twist, new.rise, new.order, new.dyad, new.steps = (
            twist,
            rise,
            order,
            int(dyad),
            max(least, int(min(reach / rise + 1, 320 / order / (1 + dyad)))),
        )
        steps = sorted(range(-new.steps, new.steps + 1), key=lambda m: abs(m - 0.1))
        new.step, new.turn, new.over = np.array(list(itertools.product(steps, range(order), range(1 + dyad)))).T
        new.ops, new.shifts, new.cyclic = (
            turned(new.step * twist + new.turn * 2 * np.pi / order, new.over),
            np.outer(new.step * rise, UP),
            not dyad,
        )
        step, turn = ((1 - 2 * new.over[:, None]) * (v - v[:, None]) for v in (new.step, new.turn))
        new.relative, new.known = (
            np.minimum(new.index(step, turn, new.over ^ new.over[:, None]), len(step) - 1),
            np.abs(step) <= new.steps,
        )
        return new

    def gathered(self, x):
        x = super().gathered(x)
        step = round(x[:, 2].mean() / self.rise)
        return x @ turned(-step * self.twist).T - step * self.rise * UP

    def products(self):
        n, (step, turn) = (
            2 * self.steps + 1,
            (v[:, None] + (1 - 2 * self.over[:, None]) * v for v in (self.step, self.turn)),
        )
        lap = (step + self.steps) // n
        return self.index(step - lap * n, turn, self.over ^ self.over[:, None]) + lap % 3 * len(step), [
            (turned(k * self.twist), np.c_[k * self.rise * UP]) for k in (0, n, -n)
        ]

    def symmetry(self):
        twist = np.degrees((self.twist * self.order + np.pi) % (2 * np.pi) - np.pi) / self.order
        return {
            "twist": round(float(twist), 2),
            "rise": round(float(self.rise), 2),
            "order": int(self.order),
            "dyad": bool(self.dyad),
        }


def screw(basis):
    """Return (twist, rise, order) of a lattice basis."""
    p, q = (round(v) for v in TURN @ np.linalg.inv(basis))
    order = math.gcd(p, q)
    p, q = p // order, q // order
    s = pow(p, -1, abs(q)) if q else p
    twist, rise = np.array([(p * s - 1) // q if q else 0, s]) @ basis
    return np.sign(rise) * twist % (2 * np.pi / order), abs(rise), order


def reduced(basis, radius):
    """Reduce bases [S, 2, 2] to their shortest vectors on cylinders of the given radii."""
    dot = lambda a, b: a[:, 0] * b[:, 0] * radius**2 + a[:, 1] * b[:, 1]
    a, b = basis[:, 0], basis[:, 1]
    for _ in range(8):
        a, b = b - np.round(dot(a, b) / dot(a, a))[:, None] * a, a
    return np.stack([a, b], 1)


def guesses(seen, x, S, rng):
    """Guess poses (x @ Q + s), lattices and dyads from one to three observed neighbors."""
    w, (R, t) = seen[0], sampler.superpose(seen[1] - x.mean(0), seen[2] - x.mean(0))
    turns, pick = -Rotation.from_matrix(R).as_rotvec(), lambda p: rng.choice(len(w), S, p=p / p.sum())
    half = np.linalg.norm(turns, axis=1) > 2.6
    dyad, d, j = (rng.random(S) < 0.4) & half.any(), pick(w * half + 1e-9), np.c_[pick(w**2), pick(w)]
    both = (dyad[:, None] & half[j] & (rng.random((S, 2)) < 0.7))[..., None, None]  # Two dyads compose to a screw.
    R, shift = np.where(both, R[d, None] @ R[j], R[j]), (t[j] + both * (t[d, None] @ R[j]))[:, :, 0]
    second, noise = (
        rng.choice(3, S, p=[0.6, 0.12, 0.28]),
        rng.uniform(0, 0.12, (2 * S, 1)) * rng.standard_normal((2 * S, 3)),
    )
    q, used = (
        (Rotation.from_rotvec(noise) * Rotation.from_matrix(R.reshape(-1, 3, 3)).inv())
        .as_quat(canonical=True)
        .reshape(S, 2, 4),
        np.c_[np.ones(S), second == 0],
    )
    lines = np.concatenate(
        [
            q[..., :3] * used[..., None],
            ((second > 0) * rng.choice([0, 0.14], S))[:, None, None] * groups.normal(shift[:, :1] + 1e-9),
        ],
        1,
    )
    side = groups.normal(np.where(dyad[:, None], turns[d], rng.standard_normal((S, 3))))
    lines -= dyad[:, None, None] * (lines @ side[..., None]) * side[:, None]
    axis = np.linalg.eigh(lines.mT @ lines)[1][..., -1]
    across = groups.normal(np.cross(axis, side))
    Q = np.stack([np.cross(across, axis), across, axis], -1)
    angle, shift = 2 * np.arctan2((q[..., :3] @ axis[..., None])[..., 0], q[..., 3]), shift @ Q
    chord = used * (np.exp(1j * angle) - 1)
    at = (chord.conj() * (shift @ FLAT)).sum(1) / ((np.abs(chord) ** 2).sum(1) + 1e-5)
    s, basis, radius = (
        np.c_[at.real, at.imag, -0.5 * dyad * (t[d, 0] * axis).sum(1)] - x.mean(0) @ Q,
        np.stack([angle, shift[..., 2]], -1),
        np.abs(at) + 5,
    )
    strand = radius * angle[:, 0] + 1j * shift[:, 0, 2]
    beside = strand * (
        rng.uniform(-0.5, 0.5, S) + 1j * (1 + dyad) * x.std(0).mean() * rng.uniform(2, 6, S) / (np.abs(strand) + 1e-9)
    )
    basis[:, 1] = np.choose(second[:, None], [basis[:, 1], TURN, np.c_[beside.real / radius, beside.imag]])
    whole = np.round(
        TURN @ np.linalg.pinv(basis) + rng.uniform(-1.2, 1.2, (S, 2)) * ((second != 1) * rng.random(S))[:, None]
    )
    basis += whole[..., None] * (TURN - (whole[:, None] @ basis)) / np.maximum((whole**2).sum(1), 1)[:, None, None]
    sound = whole.any(1) & (np.abs(whole).max(1) < 130) & (np.abs(np.linalg.det(basis)) > 2)
    return [v[sound] for v in (Q, s, basis, dyad, second == 2)]


def rolled(unit, x):
    """Guess helices that keep a helix's contacts at nearby diameters and start numbers."""
    cb = x[unit.cb]
    touch = cb[np.r_[judge.between(unit, cb, 10)[0], 0]]
    radius, at = np.abs(touch @ FLAT).mean(), touch.mean(0)
    cell = reduced(np.array([[[unit.twist, unit.rise], TURN / unit.order]]), radius)[0] @ [radius, 1j]
    rounds = 2 * np.pi * radius + np.array(list(itertools.product(range(-7, 8), repeat=2))) @ cell
    rounds = rounds[np.abs(rounds / (2 * np.pi * radius) - 1) < 0.7]
    new, tilt, side = np.abs(rounds) / (2 * np.pi), -np.angle(rounds), np.angle(at @ FLAT)
    flat = np.r_[cell, radius * side + 1j * at[2]] * np.exp(1j * tilt)[:, None]
    back = turned(flat[:, 2].real / new).mT
    Q = turned(side) @ Rotation.from_rotvec(np.outer(tilt, [1, 0, 0])).as_matrix().mT @ back
    s = (np.hypot(*at[:2]) + new - radius)[:, None] * back[:, 0] + flat[:, 2:].imag * UP - at @ Q
    return (
        Q,
        s,
        np.stack([flat.real / new[:, None], flat.imag], -1)[:, :2],
        np.full(len(Q), bool(unit.dyad)),
        np.full(len(Q), True),
    )


def placed(x, S, rng, twist, rise, order, dyad):
    """Return random guesses for a given symmetry."""
    Q, radius = (
        Rotation.random(S, rng).as_matrix(),
        (135 * len(x)) ** (2 / 3) * order * (1 + dyad) / (2 * np.pi * rise) * rng.uniform(0.3, 2.8, S),
    )
    s = (
        radius[:, None] * turned(rng.uniform(0, 2 * np.pi, S))[:, 0]
        + np.outer(rise * rng.random(S), UP)
        - x.mean(0) @ Q
    )
    return Q, s, np.tile([[np.radians(twist), rise], TURN / order], (S, 1, 1)), np.full(S, dyad), np.full(S, 1e12)


def fits(unit, x, seen, Q, s, basis, dyad, guessed, most=20):
    """Fit helices that best explain the observed neighbors with little overlap."""
    (w, A, B, pair), ca = seen, x[unit.ca]
    for scale in (40, 25, 15, 12) * bool(unit.given) + (10, 8, 6, 6, None):
        a, b = (v @ Q[:, None] + s[:, None, None] for v in (A, B))
        basis, u, v, options = reduced(basis, np.sqrt((a[..., :2] ** 2).sum(-1).mean((1, 2)))), a @ FLAT, b @ FLAT, []
        for over in (0, 1):
            up = b[..., 2] - (1 - 2 * over) * a[..., 2]
            angle, z = (
                np.round(
                    np.stack([np.angle((v * (u if over else u.conj())).sum(-1)), up.mean(-1)], -1)
                    @ np.linalg.inv(basis)
                )
                @ basis
            ).transpose(2, 0, 1)
            e = (
                np.abs(v - np.exp(1j * angle)[..., None] * (u.conj() if over else u)) ** 2 + (up - z[..., None]) ** 2
            ).mean(-1)
            options.append(
                np.stack(
                    [
                        e + 1e9 * (~dyad[:, None] if over else np.abs(z) + 1 - np.cos(angle) < 1e-6),
                        angle,
                        z,
                        0 * z + over,
                    ]
                )
            )
        e, angle, z, over = np.where(options[0][0] < options[1][0], *options)
        # Count each copy once, treating a copy and its inverse as one.
        fit, key = (
            w / (1 + e / 64) ** 2,
            np.where(over, z + np.sin(angle), np.abs(z) + np.sin(angle) * z / (np.abs(z) + 1))
            + 3 * np.cos(angle)
            + 1e3 * over
            + 1e4 * pair,
        )
        fit *= ~((np.abs(key[..., None] - key[:, None]) < 1e-5) & (fit[:, None] > fit[..., None])).any(-1)
        if scale in (8, None):
            overlap, touch = crowded(ca, Q, s, basis, dyad)
            cell = np.abs(np.linalg.det(basis)) / (1 + dyad)
            worth = (
                (fit.sum(1) + 0.02 * touch)
                / (1 + overlap * len(ca) ** 0.5 / 4)
                * cell**0.1
                * filled(len(ca), cell * np.abs((ca.mean(0) @ Q + s) @ FLAT))
            )
            names = np.c_[
                dyad,
                np.sort(np.abs(np.round(TURN @ np.linalg.inv(basis)))),
                np.sort(np.argsort(-fit)[:, :2]),
                np.round(np.sign(angle) * z * (1 - over) * 2 * np.pi / cell[:, None])[range(len(Q)), fit.argmax(1)],
            ]
            kept = (order := np.argsort(-worth))[
                np.sort(np.unique(names[order], axis=0, return_index=True)[1])[: 200 if scale else most]
            ]
            Q, s, basis, dyad, guessed, a, b, e, angle, z, over, fit, worth = (
                v[kept] for v in (Q, s, basis, dyad, guessed, a, b, e, angle, z, over, fit, worth)
            )
        if scale:
            R, middle, z = turned(angle, over)[:, :, None], (ca.mean(0) @ Q + s)[:, None, None], z[..., None, None]
            c, v = (R @ a[..., None])[..., 0], ((fit > 0) * np.sqrt(w) / (1 + e / scale**2 / 2) ** 2)[..., None, None]
            J = [
                sampler.cross(b - middle) - R @ sampler.cross(a - middle),
                np.broadcast_to(np.eye(3) - R, (*a.shape, 3)),
                np.stack([-z * np.cross(UP, c), 0 * c - z * UP], -1),
            ]
            J, r = (
                (np.concatenate(J, -1) * v[..., None]).reshape(len(Q), -1, 8),
                ((b - c - z * UP) * v).reshape(len(Q), -1, 1),
            )
            damping = (
                np.diag([200, 200, 200, 0.1, 0.1, 0.1, 1e5, 400])
                + np.diag([0] * 6 + [1e7, 4e4]) * guessed[:, None, None]
            )
            step = -np.linalg.solve(J.mT @ J + damping * (0.01 * (v**2).sum(1) + 1e-12), J.mT @ r)[..., 0]
            M = sampler.stepped(np.concatenate([Q, s[:, None]], 1), middle[:, 0], step[:, :6])
            Q, s, basis = M[:, :3], M[:, 3], basis + basis[..., 1:] * np.clip(step[:, None, 6:], -0.4, 0.4)
    units = [unit.wound(y, *screw(lattice), d) for y, lattice, d in zip(x @ Q + s[:, None], basis, dyad)]
    return [
        SimpleNamespace(unit=u, x=y, worth=value, mark=judge.mark(u, y))
        for u, y, value in zip(units, x @ Q + s[:, None], worth)
    ]


def filled(residues, area):
    """Return a penalty factor, below 1 if the units cover the cylinder sparsely."""
    return np.minimum(1, 3.3 * (135 * residues) ** (2 / 3) / area)


def crowded(ca, Q, s, basis, dyad):
    """Estimate the fraction of clashing residues and how many copies touch the unit."""
    low, some = ca.min(0) - 12, np.float32(ca[sampler.spread(np.ones(len(ca)), 96)] @ Q + s[:, None])
    grid = np.ones(np.int64((ca.max(0) + 12 - low) / 2), bool)
    grid[*np.int64((ca - low) / 2).T] = False
    mate, over = 2 * np.c_[np.angle(some.mean(1) @ FLAT), some[..., 2].mean(1)][:, None], np.arange(15) > 5
    near = (
        np.concatenate(
            [
                np.tile([[1, 0], [0, 1], [1, 1], [1, -1], [2, 0], [0, 2]], (len(Q), 1, 1)),
                np.round(mate @ np.linalg.inv(basis)) + list(itertools.product((-1, 0, 1), repeat=2)),
            ],
            1,
        )
        @ basis
    )
    back = some[:, None] @ np.float32(turned(near[..., 0], over).mT @ Q.mT[:, None]) + np.float32(
        (near[..., 1:, None] * UP - s[:, None, None]) @ Q.mT[:, None] - low
    )
    d = (
        2
        * distance_transform_edt(grid)[
            *np.clip(np.int32(back / 2), 0, np.subtract(grid.shape, 1)).transpose(3, 0, 1, 2)
        ]
    )
    count = np.where(over, dyad[:, None], 2) * (np.abs(near[..., 0] - over * mate[..., 0]) < np.pi + 1e-6)
    return ((d < 3).mean(-1) * count).sum(1), (np.tanh((d < 8).mean(-1) * len(ca) / 8) * (count > 0)).sum(1)


def on(crop, unit):
    crop = copy.copy(crop)
    crop.unit = unit
    return crop


def contacts(shell):
    i, g, j = judge.between(shell.unit, shell.x[shell.unit.cb], 11)
    return i[g > 0], g[g > 0], j[g > 0]


def starts(shell):
    """Return a key that separates helices with the same contacts."""
    unit, g = shell.unit, contacts(shell)[1]
    some = np.argsort(-np.bincount(g, minlength=len(unit.ops)) * (unit.step > 0) * (1 - unit.over), kind="stable")[:2]
    return unit.order, unit.dyad, *sorted(unit.step[some] * np.isin(some, g))


def usual(shell):
    """Return a log-odds prior over helices with the same contacts."""
    unit, g = shell.unit, contacts(shell)[1]
    ring = ((unit.step[g] == 0) & (unit.turn[g] > 0)).sum() > 0.05 * len(g)
    orders = {1: 0, 3: 0} | ({5: 4} if len(unit.ca) < 100 else {6: 0.5 + 2.5 * ring})
    return orders.get(unit.order, -2) - 12 * np.log(min(np.sqrt(2 * (shell.x[:, :2] ** 2).mean()), 50))


class Search(search.Search):
    """Search where each candidate has its own symmetry, `shell.unit`.

    Only the first model in `engines` is used.
    """

    def __init__(self, engines, group, copies, seed=0):
        super().__init__(engines, "C1", copies, seed)
        self.unit, self.extras, self.state.folds = (
            Helix(self.chains, np.repeat(np.arange(len(copies)), copies).tolist()),
            {},
            [],
        )

    def probe(self, tokens, whole):
        crop = self.look(self.engines[0], stretches.cut(self.unit, tokens, whole, self.rng), 6)
        return [
            stretches.read(crop, np.float32(y))
            for y in sampler.sample([crop], sampler.levels(16, 800), self.rng, steer=False)[0]
        ]

    def refine(self, shell, tokens=0, sigmas=sampler.levels(10, 60)):
        """Return the better of two steered folds of crops cut from a helix."""
        u, x, tokens = shell.unit, shell.unit.gathered(shell.x), tokens or (384 if len(self.unit.ca) < 300 else 640)
        # Use the same crop centers for every helix so that scores are comparable.
        centres = x[u.ca[sampler.spread(np.ones(len(u.ca)), 3072 // tokens)]]
        balls = [
            self.look(self.engines[0], ball, 3) for ball in crops.cover(u, x[u.ca], tokens, self.rng, given=centres)
        ]
        xs = sampler.sample(
            balls, sigmas, self.rng, x if sigmas[0] < 100 else None, glue := sampler.Glue(balls, guide=x)
        )
        units = [
            u.wound(y, u.twist + a * u.rise, u.rise * (1 + b), u.order, u.dyad, u.steps)
            for y, (a, b) in zip(xs, glue.screw)
        ]
        return max(
            (judge.judged([on(ball, unit) for ball in balls], y) for unit, y in zip(units, xs)), key=lambda s: s.score
        )

    def drafts(self, x):
        seen = stretches.neighbours(self.unit, x, self.state.folds)
        return fits(
            self.unit,
            x,
            seen,
            *(
                placed(x[self.unit.ca], 4000, self.rng, **self.unit.given)
                if self.unit.given
                else guesses(seen, x[self.unit.ca], 3000, self.rng)
            ),
        )

    def weigh(self, draft):
        """Refine a draft, twice if promising, and compute its value.

        Each interface seen in the probe folds adds value, so that a lone strand does not outrank
        its bundle.
        """
        shell = self.refine(draft)
        if shell.score > max([0.2] + [s.score - 0.2 for s in self.state.shells]):
            shell = self.refine(shell)
        unit, (w, A, B, pair), (k, g, l) = (
            shell.unit,
            stretches.neighbours(shell.unit, shell.x, self.state.folds),
            shell.kinds.T,
        )
        e = ((unit.copies(A.reshape(-1, 3)).reshape(-1, *A.shape) - B) ** 2).sum(-1).mean(-1)
        shell.backing = (
            w / (1 + np.minimum(e[g], e[unit.relative[g, 0]]) / 64) ** 2 * (pair == np.c_[2**k + 2**l])
        ).max(1)
        share = (g > 0) * (1 + (k == l) * (unit.relative[g, 0] == g)) / 2 * shell.contacts / (shell.contacts + 15)
        shell.backed, shell.agrees, shell.scores, shell.draft = (
            share @ shell.backing**0.5,
            np.log(w**2.5 @ (1 / (4 + e.min(0)))),
            [shell.score],
            draft,
        )
        area = 2 * np.pi * abs(shell.x.mean(0) @ FLAT) * unit.rise / unit.order / (1 + unit.dyad)
        shell.value = (
            shell.link
            - shell.clashes
            + 0.3 * shell.backed
            - 0.15 * unit.dyad
            + 0.2 * np.log(filled(len(unit.ca), area))
        )
        return shell

    def ranked(self):
        return sorted(self.state.shells, key=lambda s: -s.value - 0.5 * np.log(s.draft.worth))

    def round(self):
        state, L = self.state, len(self.unit.ca)
        tokens = next(n for n in SIZES if n >= min(1.4 * L, L + 256, self.engines[0].most_tokens))
        new = [
            fold
            for size in [(tokens, 1)] * max(3, 4608 // tokens) + [(SIZES[0], 0)] * 6 * (tokens > 640)
            for fold in self.probe(*size)
        ]
        state.folds += new
        drafts = [
            draft for form in self.ranked()[:1] + new[:12:2] if form.x is not None for draft in self.drafts(form.x)
        ]
        for _ in range(5):
            state.shells.append(
                self.weigh(
                    max(drafts, key=lambda d: d.worth * 0.6 ** sum(judge.alike(d, s.draft) > 0.1 for s in state.shells))
                )
            )

    def settle(self, top):
        """Try other tube diameters with the same contacts and rescore the best."""
        same = lambda s: s.unit.dyad == top.unit.dyad and s.backed >= 0.85 * top.backed and s.value > top.value - 0.15
        merit = lambda s: 50 * np.mean(s.scores) + 3 * s.agrees + usual(s)
        kin, tried = list(filter(same, self.state.shells)), set()
        for _ in range(0 if self.unit.given else 2):
            best = max(kin, key=merit)
            drafts = fits(
                self.unit,
                best.x,
                stretches.neighbours(self.unit, best.x, self.state.folds),
                *rolled(best.unit, best.x),
                most=50,
            )
            drafts = {
                starts(d): d
                for d in sorted(drafts, key=lambda d: d.worth)
                if d.worth > 0.65 * max(d.worth for d in drafts)
            }
            new = sorted(
                set(drafts) - tried, key=lambda name: -15 * np.log(drafts[name].worth) - 0.6 * usual(drafts[name])
            )[:6]
            kin, tried = kin + list(filter(same, (self.weigh(drafts[name]) for name in new))), tried | set(new)
        for shell in (kin := sorted(kin, key=merit, reverse=True)[:4]):
            shell.scores += [self.refine(shell, tokens).score for tokens in (384, 640)]
        return max(kin, key=merit)

    def run(self, rounds):
        if len(self.unit.ca) > self.engines[0].most_tokens:
            raise ValueError(f"The asymmetric unit of a helix can have at most {self.engines[0].most_tokens} residues.")
        while self.state.rounds < rounds / 2:
            notes.show(f"Search round {self.state.rounds + 1}...")
            self.attempt(self.round)
            self.state.rounds += 1
        if not self.state.shells:
            raise RuntimeError("every round of the search failed")
        shell = self.attempt(self.settle, self.ranked()[0]) or self.ranked()[0]
        notes.show("Predicting the full assembly...")
        for n in range(1, 7):
            best = self.refine(shell, sigmas=sampler.levels(30, 800 if n < 6 else 40, 2.0))
            if (best.link or not shell.link) and best.score > shell.score - 0.03 * n:
                break
        balls, best.from_noise = crops.cover(best.unit, best.x[best.unit.ca], 384, self.rng, least=4), n < 6
        return best, sampler.release(
            [self.look(self.engines[0], ball, 3) for ball in balls], best.x, sampler.levels(9, 2.0, 0.05), self.rng
        )

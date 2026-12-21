# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Regrow the N-terminal arm, which whole-chain folding tends to tuck in.

A tucked arm shrinks the shell, so cut off the arm, expand the shell, and regrow the arm a few
residues at a time.
"""

import copy
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist

from . import align, crops, ends, groups, judge, nets, notes, sampler, search

ROOT, STEP = 8, 4  # Arm residues kept on the bare shell, and residues added per step.


def formed(run, shell):
    """Regrow the shell's arm, or pick a similarly confident narrower shell if `run.compact`."""
    width, merit = lambda s: s.unit.radius(s.x) / shell.unit.radius(shell.x), search.merit
    same_side = [s for s in run.state.shells if np.corrcoef(s.mark[1][0], shell.mark[1][0])[0, 1] > 0.7]
    compact = max(
        (s for s in same_side if width(s) < 0.93 and merit(s) > merit(shell) - 0.05),
        key=lambda s: merit(s) - width(s),
        default=shell,
    )
    run.narrower = compact is not shell
    return (run, compact) if run.compact else mended(run, shell)


def mended(run, shell):
    if len(arm := found(run.state.shells)):
        notes.show("Rebuilding N-terminal arms...")
        run, shell = regrown(run, shell, arm)
        shell = surest(
            own := arm[-1] + np.arange(40), shell, *(settled(run, x) for x in [shell.x, *swapped(shell, own)])
        )
    return run, shell


def regrown(run, shell, arm):
    run.mature, run.strained = True, run.narrower and shell.score < 0.58
    unit, xs, (bare, core) = shell.unit, np.stack([shell.x] * 2), shortened(run, arm, ROOT)
    xs[:, core[unit.residue]] = stretched(bare, shell.x[core[unit.residue]])
    n, xs = grown(shortened(run, arm, len(arm))[0], xs, arm, bar := 0.62 * shell.plddt.max())
    short, kept = shortened(run, arm, n)
    best = max((settled(short, x[kept[unit.residue]]) for x in [shell.x, *xs]), key=lambda rival: rival.worth)
    if n < len(arm) and best.score < 0.4:  # Low confidence cannot distinguish a real arm from a loose end.
        return run, shell
    old, new = shell.x[unit.ca[kept]], best.x[best.unit.ca]
    wider = np.median(np.linalg.norm(new, axis=1) / np.linalg.norm(old, axis=1)) > 1.02
    short.strained = best.score < 0.58 and (run.narrower or wider)
    moved = np.linalg.norm(sampler.moved(old, *sampler.superpose(old, new)) - new, axis=1)[arm[-1] :][2 * STEP : n] > 6
    # Expanding a multi-entity shell can break it, so reject a low-confidence expansion if the arm
    # barely moved or confidence dropped.
    if (
        len(unit.entities) > 1
        and wider
        and short.strained
        and (moved.sum() < STEP or search.merit(best) < search.merit(shell))
    ):
        return run, shell
    sure_end = (np.cumsum(shell.plddt[arm[n:]] - bar - 0.05) > 0.5).any()
    unripe = unit.T < 7 and best.plddt[core[kept]].mean() < shell.plddt[core].mean() - 0.02
    needed = np.inf if sure_end and moved.sum() < STEP else 0.1 if unripe else 0.04 if sure_end else -0.03
    return (short, best) if worth(best) > worth(shell) + needed else (run, shell)


def ripened(run, net, shell):
    """Return a shell refined with stored states for non-arm residues if loops improve, else None."""
    (old, states), unit, ca, ripe = run.unmended, net.unit, net.x[net.unit.ca], copy.copy(run)
    narrower = lambda s: 1.015 * s.unit.radius(s.x) < unit.radius(net.x)
    # Skip small shells, and shells that were expanded, since stored states would undo the expansion.
    if unit.T < 7 or narrower(old):
        return None
    core = ~np.isin(np.arange(len(ca)), found(run.state.shells)[len(old.unit.ca) - len(ca) :])
    cores = list(zip(unit.entities, np.split(np.int32(core), unit.first[1:-1])))
    ripe.known = {
        engine: {e: (search.within(known[e][0], np.arange(-len(own), 0), own), 0) for e, own in cores if e in known}
        for engine, known in zip(run.engines, states)
    }
    # Use a separate random stream so that a rejected attempt leaves `run` unchanged.
    ripe.extras, ripe.sided, ripe.rng = {}, True, np.random.Generator(run.rng.bit_generator.jumped())
    new, ripe.sided = settled(ripe, settled(ripe, net.x).x), run.sided
    shift = np.linalg.norm(sampler.moved(ca, *sampler.superpose(ca, new.x[unit.ca])) - new.x[unit.ca], axis=1)
    inner = core & (np.arange(len(ca)) < unit.first[unit.chain + 1] - 8)
    smooth = lambda v: np.convolve(v.reshape(-1, len(ca)).mean(0)[inner], np.ones(9) / 9, "valid")
    sure, moved = smooth(new.plddt), smooth(shift) > 5
    spoilt = narrower(new) or (shift[~core] > 8).sum() >= 2 * STEP or (smooth(net.plddt) > sure)[moved].any()
    if spoilt or (sure <= (bar := np.maximum(0.88, smooth(shell.plddt) + 0.15 * ~moved))).all():
        return None
    rival = nets.settle(ripe, new)
    if (np.minimum(sure, smooth(rival.plddt)) > bar).any() and rival.score > shell.score - 0.05:
        run.known = ripe.known
        return rival


def found(shells):
    """Return the longest chain's N-terminal arm with its root, or []."""
    unit = shells[0].unit
    own = np.flatnonzero(unit.chain == np.diff(unit.first).argmax())
    common = np.triu(np.mean([cdist(s.x[unit.cb[own]], s.x[unit.cb[own]]) < 10 for s in shells], 0) ** 2, 10)
    severed = np.cumsum(common.sum(1) - common.sum(0))
    n = np.argmax(severed > min(160, 0.4 * severed.max()))
    return own[: n + ROOT][::-1] if len(own) > 250 and 16 <= n < len(own) - 100 else []


def worth(shell):
    """Score a shell, favoring wider shells since models can be as confident in compact ones."""
    return (
        search.merit(shell) + 0.8 * judge.closed(shell) + np.log(shell.unit.radius(shell.x)) + 2 * min(shell.link, 0.2)
    )


def shortened(run, arm, n):
    """Return a copy of `run` keeping n arm residues, and the kept-residue mask.

    Stored states in `known` are dropped, since they would keep the shell in its old conformation.
    """
    unit, short, e = run.unit, copy.copy(run), run.unit.entities[run.unit.chain[arm[0]]]
    short.engines = [
        ends.Cut(engine, [((len(arm) - n) * (f == e), len(c.sequence)) for f, c in enumerate(run.chains)])
        for engine in run.engines
    ]
    short.chains, short.known = short.engines[0].chains, {}
    short.dropped = (short.chains[e].start - len(arm[n:]) + 1, short.chains[e].start, e + 1) if n < len(arm) else None
    short.unit, short.whole = (crops.Unit(short.chains, u.entities, u.ops, u.T) for u in (unit, run.whole))
    return short, ~np.isin(np.arange(len(unit.ca)), arm[n:])


def stretched(run, start):
    forms = []
    for again in (False, True, False, True):
        x = max(forms, key=worth).x if again else start
        for radius in [1.15 * run.unit.radius(x)] * 6 + [0]:
            x = run.refine(run.engines[0], run.unit, x, radius).x
        forms.append(run.refine(run.engines[0], run.unit, x))
    x = max(forms, key=worth).x
    return x, run.refine(run.engines[0], run.unit, x, 1.04 * run.unit.radius(x)).x


def settled(run, x):
    """Refine a candidate a fixed number of times, since confidence grows with refinement."""
    path = [run.refine(run.engines[0], run.unit, x)]
    while len(path) < 4:
        path.append(run.refine(run.engines[0], run.unit, path[-1].x))
    best = max(path[1:], key=worth)
    best.worth = np.mean([worth(shell) for shell in path[1:]])
    return best


def grown(run, xs, arm, bar, tries=10):
    """Regrow the arm by beam search from its root on each shell in `xs`.

    Returns (number of arm residues to keep, coordinates of the best paths).
    """
    ca, steps, sure = (
        run.unit.ca,
        [[[SimpleNamespace(x=x, coaxed=coaxed, hope=0, total=0)] for x in xs for coaxed in (False, True)]],
        [0],
    )
    for n in range(ROOT - 2, len(arm), STEP):
        beams = [
            sorted(
                (new for k in range(tries) for new in longer(run, beam[k % len(beam)], arm, n)),
                key=lambda path: -path.hope,
            )
            for beam in steps[-1]
        ]
        steps.append(
            [
                unlike([path for path in beam if path.hope > beam[0].hope - 0.7], ca[arm[n : n + STEP]], 5)
                for beam in beams
            ]
        )
        sure.append(
            sure[-1] + max(path.sure for beam in steps[-1] for path in beam if not path.coaxed) - bar - 0.1 * (n > 64)
        )
        placed = ROOT - 2 + STEP * (last := np.argmax(sure))
        if (cut := not run.keep_ends and len(arm) - placed >= 24) and sure[-1] < sure[last] - 0.5:
            break
    beams = (sorted(beam, key=lambda path: -path.total) for beam in steps[last + 1 if cut else -1])
    return placed + STEP if cut else len(arm), [
        path.x for beam in beams for path in unlike(beam, ca[arm[max(0, placed - 20) : placed]], 2)
    ]


def unlike(paths, atoms, most):
    chosen = []
    for path in paths:
        if all(np.linalg.norm(path.x[atoms] - other.x[atoms], axis=1).mean() > 5 for other in chosen):
            chosen.append(path)
    return chosen[:most]


def longer(run, path, arm, n):
    """Yield extensions of a path by the next arm residues, folded in a local crop."""
    unit, rng, ca = run.unit, run.rng, path.x[run.unit.ca]
    x, ahead = np.where(np.c_[np.isin(unit.residue, arm[n:])], ca[arm[n - 1]], path.x), rng.choice([4, 8, 8, 16])
    copies, centre = (
        unit.copies(x[unit.ca]),
        rng.normal(ca[arm[n - 1]] + 8 * groups.normal((ca[arm[n - 2 : n]] - ca[arm[n - 6 : n - 4]]).sum(0)), 3),
    )
    centre += path.coaxed * rng.uniform(0, 30) * groups.normal(centre)
    backbone = np.where(np.c_[np.isin(unit.residue, arm[n - 2 :])], np.nan, x).take(unit.backbone, 0, mode="clip")
    run.template = (
        path.coaxed
        and rng.random() < 0.5
        and (backbone, align.encode("".join(run.chains[e].sequence for e in unit.entities)))
    )
    copies[:, arm[n + min(ahead, 8) :]], copies[0, arm[n - 4 : n + ahead]] = np.nan, centre
    crop = run.look(run.engines[0], crops.Crop(unit, *crops.nearest(copies, centre, 384)), 3)
    free = np.isin(crop.res, arm[n - 2 :])
    own, reward = (free & (crop.op == 0))[crop.token], 0.3 * min(1, n / 22)
    for y in sampler.sample(
        [crop], sampler.levels(10, 160, 1), rng, x, Pins(crop.place(x), (crop.depth * ~free)[crop.token])
    ):
        x = x.copy()
        x[crop.atom[own]] = y[own]
        sure = crop.view.confidence(y - y.mean(0))["plddt"][
            np.isin(crop.res, arm[n : n + STEP]) & (crop.op == 0)
        ].mean()
        d = np.linalg.norm(unit.copies(x[unit.cb])[:, :, None] - x[unit.cb[arm[n : n + STEP]]], axis=-1)
        d[:, arm[n + STEP :]] = d[0, arm[n - 6 :]] = np.inf
        bond = np.linalg.norm(np.diff(x[unit.ca[arm[n - 3 : n + STEP]]], axis=0), axis=1).max()
        gain = sure + reward * min(1, (d[1:] < 10).sum() / 40) - 0.05 * ((d < 3).sum() + max(bond - 4.5, 0))
        yield SimpleNamespace(x=x, coaxed=path.coaxed, sure=sure, hope=0.85 * path.hope + gain, total=path.total + gain)


def swapped(shell, own):
    unit, ca = shell.unit, shell.x[shell.unit.ca]
    (i, j), tips, sure = (
        np.add(np.triu_indices(len(own) - 6, 1), 6),
        unit.copies(ca[own])[1:],
        np.cumsum(shell.plddt[own] ** 4),
    )
    cost = np.where(np.linalg.norm(tips[:, i] - ca[own[j]], axis=-1) < 2.2 * (j - i), sure[j] - sure[i], np.inf)
    for g in np.argsort(cost.min(1))[:3]:
        if np.isfinite(cost[g, k := cost[g].argmin()]):
            new = ca.copy()
            new[own[: j[k] + 1]] = np.r_[tips[g, : i[k]], np.linspace(tips[g, i[k]], ca[own[j[k]]], j[k] - i[k] + 1)]
            yield shell.x + (new - ca)[unit.residue]


def surest(own, before, shell, *rivals):
    """Choose the shell or a refined candidate by `worth` and lowest-quartile pLDDT."""
    least = lambda s, some=slice(None): np.sort(p := s.plddt[some])[: len(p) // 4].mean() - (s.clashes > 0.2)
    tip = lambda s: least(s, own)
    by_all = max([shell, *(s for s in rivals if least(s) > least(shell) + 0.02 and s.worth > shell.worth)], key=least)
    by_tip = max(
        [shell, *(s for s in rivals if tip(s) > max(tip(before), tip(shell)) + 0.02 and s.worth > shell.worth - 0.03)],
        key=tip,
    )
    apart = np.linalg.norm(by_tip.x - by_all.x, axis=1)[shell.unit.ca[own[:16]]].mean() > 8
    return by_tip if apart and max(map(tip, [before, shell, *rivals])) > 0.7 else by_all


class Pins:
    def __init__(self, x, weight):
        self.x, self.weight = x, weight

    def __call__(self, ys, sigma, afresh):
        R, t = sampler.superpose(ys[0], self.x, self.weight)
        return np.where(np.c_[self.weight > 0] & (sigma > 5), self.x, ys[0] @ R + t), R[:, None], t

    def place(self, y):
        return [y]

# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Search for icosahedral shells using one subunit of a Caspar-Klug net."""

import itertools

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import correlation
from scipy.spatial.transform import Rotation

from . import arms, crops, extras, groups, judge, sampler


def lattices(copies):
    """Return the T numbers of lattices this many copies can form, one per (h, k)."""
    return [
        T
        for h in range(copies)
        for k in range(h + 1)
        if copies > 2 and (T := h * h + h * k + k * k) - copies in (0, 1, 3 * (T % 3 == 0))
    ]


def plan(group, lengths, copies, lattice=None):
    """Return (T, searched entities, extra copies), guessing the net unless `lattice` is given."""
    # Weight by copy number, since a rare fiber or scaffold protein may be the longest.
    main = np.argmax(lengths * np.power(copies, 1.3))
    c, longest = copies[main], np.argsort(lengths)[::-1].tolist()
    penton = c in (3, 12) and any(n == 1 and length > lengths[main] / 2 for n, length in zip(copies, lengths))
    T = next((T for T in (c + penton, c + 1) if group == "I" and c > 2 and groups.lattice(T)), 0)
    if lattice is not None:
        main, c, T = 0, copies[0], lattice
    if T:
        entities = [e for e, n in enumerate(copies) if n == c and lengths[e] >= 0.6 * lengths[main]]
    else:
        longest.sort(key=lambda e: -lengths[e] * min(copies[e], 4))
        room = np.cumsum([lengths[e] * copies[e] for e in longest]) <= max(
            2560, lengths[longest[0]] * copies[longest[0]]
        )
        entities = sorted(e for e in itertools.compress(longest, room) for _ in range(copies[e]))
    return T, entities, {e: copies[e] for e in longest if e not in entities}


def doubts(search, copies):
    """Yield warnings if the copy numbers could fit another shell layout."""
    T, given = search.unit.T, search.lattice is not None
    c = copies[main := search.unit.entities[0] if T else np.argmax(copies)]
    inner = any(n == 2 and len(chain.sequence) > 500 for n, chain in zip(copies, search.chains))
    kinds = {
        "72 pentamers": c == 6 and T < 9,
        "two layers": c > 9 and inner,
        "pseudo-hexameric trimers (as in adenovirus)": c > 9 and groups.lattice(2 * c + 1) and not (T and given),
    }
    kinds["the same T but a different (h, k)"] = lattices(c).count(T) > 1
    kinds = " or ".join(filter(kinds.get, kinds))
    other_net = T != c or len(lattices(c)) > 1 and (c > 9 or 1 in copies)
    other_protein = T and not c == copies[0] == max(copies)
    if other_protein or not given and any(map(lattices, copies)) and (other_net or kinds):
        net = (
            f"form a T = {T} lattice, (h, k) = {groups.lattice(T)[:: search.hand]}"
            if T
            else "do not form a Caspar-Klug lattice"
        )
        yield (
            f"Assuming that the {c} copies of protein {main + 1} "
            f"{net}{', with the five-fold axes empty or filled by another protein' * (T > c)}. If that is wrong, list "
            "the main protein first and set 'lattice' to the T number."
        )
    if kinds:
        yield (
            f"These copy numbers also fit a shell with {kinds}. The search cannot build such a shell, so expect a "
            "wrong result if yours is one."
        )


def mend(search, shell):
    """Flip a seemingly inside-out shell if T > 4, then fix any arm."""
    unit, shell.x, search.sided = shell.unit, upright(shell.unit, shell.x), True
    if (slope := unit.T > 4 and search.attempt(cone, search, shell.x)) and slope < -0.05:
        middle = np.average(np.linalg.norm(shell.x[unit.ca], axis=1), weights=shell.plddt**4) * sampler.UP
        # Flip `shell.x` in place so the flip is kept if the next step fails.
        shell.x = Rotation.from_rotvec(np.pi * np.array([np.sqrt(0.75), 0.5, 0])).apply(shell.x - middle) + middle
        shell = arms.settled(search, shell.x)
    search.unmended = (shell, [search.known[engine] for engine in search.engines]) if search.known else None
    short, shell = search.attempt(arms.formed, search, shell) or (search, shell)
    # If the cone test did not run, clear `sided`, since the shell may still turn right side out.
    vars(search).update(vars(short), sided=bool(slope))
    return shell


def cone(search, x):
    """Return a five-subunit cone's slope, negative if the net is inside out."""
    unit, ca = search.unit, x[search.unit.ca]
    sixth = next(R for R in unit.ops if np.isclose(np.trace(R), 2))
    res, slopes = np.sort(np.argsort(np.linalg.norm(ca @ sixth - ca, axis=1))[:358]), []
    w = np.exp(-((ca[res] - np.median(ca[res], 0)) ** 2).sum(1) / 400)
    while len(slopes) < 4 or len(slopes) < 16 and np.mean(slopes) < 0.1:
        crop = search.look(
            search.engines[len(slopes) // 2 % len(search.engines)],
            crops.Crop(unit, np.repeat(np.arange(5), len(res)), np.tile(res, 5), None),
            3,
        )
        for y in search.free(crop, 12)[:, crop.ca].reshape(-1, 5, len(res), 3):
            up = groups.normal(w @ ca[res]) @ sampler.superpose(ca[res], y, w)[0]
            slopes.append((groups.normal(w @ (y - y.mean(0))) * up).sum(1).mean() * (up.mean(0) ** 2).sum())
    return np.mean(slopes)


def settle(search, shell):
    """Build the full asymmetric unit and attach any remaining entities."""
    if shell.unit.T:
        first, x = search.engines[0], lift(shell.unit, search.whole, upright(shell.unit, shell.x), search.hand)
        net, shell = shell, search.refine(first, search.whole, search.refine(first, search.whole, x).x)
        if search.unmended and not search.known:
            shell = search.attempt(arms.ripened, search, net, shell) or shell
    return extras.attach(search, shell) if search.extras else shell


def scarce(search, shell):
    T, copies = search.unit.T, np.bincount([e for e in shell.unit.entities if e not in search.extras])
    empty_corner = T == max(copies) + 1 and 1 not in copies
    singles = [k for k, e in enumerate(shell.unit.entities) if search.extras.get(e) == 1]
    # A single chain touching its own five-fold copy.
    penton = empty_corner and any(a == b == k and g <= 12 for k in singles for a, g, b in shell.kinds)
    return T > 0 and sum(n for n in search.extras.values() if n < max(copies)) > penton


def other_side(search, shell, margin=0):
    """For T = 3 or 4, return the best shell facing opposite to `shell`, or None.

    Prefer the opposite orientation unless it scores lower by `margin` or more. The charge term
    favors positive residues facing inward, as most capsids are more positive inside.
    """
    if search.unit.T not in (3, 4):
        return None
    e, found = (
        max(search.unit.entities, key=lambda e: len(search.chains[e].sequence)),
        sorted(search.state.shells, key=search.worth, reverse=True),
    )
    charge = np.array([(a in "KR") - (a in "DE") for a in search.chains[e].sequence])
    # The chain's start may have been trimmed.
    mean = (
        lambda s, v: v[np.take(s.unit.entities, s.unit.chain) == e]
        .reshape(s.unit.entities.count(e), -1)
        .mean(0)[-len(charge) :]
    )
    heights = lambda s: mean(s, np.linalg.norm(s.x[s.unit.ca], axis=1))

    def worth(side):
        if not side or side[0].worth < found[0].worth - 0.15:
            return -np.inf
        return (
            side[0].worth / 2
            + 0.1 * np.log(len(side) + 2)
            - np.mean([charge * (h - h.mean()) / h.std() for h in map(heights, side)])
        )

    same, other = (
        [s for s in found if correlation(sign * heights(s), heights(shell), mean(shell, shell.plddt) ** 4) < 0.3]
        for sign in (1, -1)
    )
    return other[0] if worth(other) > worth(same) - margin else None


def upright(unit, x):
    if (x := unit.gathered(x))[:, 2].mean() < 0:
        x = Rotation.from_rotvec(np.pi * np.array([-0.5, np.sqrt(0.75), 0])).apply(x)
    return max(unit.copies(x), key=lambda y: y[:, 2].mean())


def lift(unit, whole, x, hand=1):
    """Build the quasi-equivalent subunits of the asymmetric unit from one upright subunit."""
    L, places = len(unit.chain), groups.places(*groups.lattice(unit.T)[::hand])
    # Unoccupied lattice positions must come first, and `groups.places` lists the two three-fold positions last.
    if len(whole.chain) == (unit.T - 3) * L:
        places = np.roll(places, 2, 0)
    _, g, j = judge.between(unit, x[unit.cb], 14)
    op, res = np.unique(np.c_[np.r_[np.zeros(L, int), g], np.r_[np.arange(L), j]], axis=0).T
    y, first = crops.Crop(unit, op, res, None).place(x), unit.T - len(whole.chain) // L
    views, ys = [], []
    if unit.T > 13:  # On larger lattices, a distant subunit's rotation can match better than the true neighbor's.
        neighbors = groups.neighbors(*groups.lattice(unit.T)[::hand], places)
    else:
        subunits = (whole.ops[:, None] @ places).reshape(-1, 9)
        neighbors = [((place @ unit.ops).reshape(-1, 9) @ subunits.T).argmax(1) for place in places]
    for place, near in zip(places[first:], neighbors[first:]):
        g, k = np.divmod(near[op], unit.T)
        views.append(crops.Crop(whole, g, np.maximum(k - first, 0) * L + res, None))
        views[-1].trust = np.where(
            op == 0, 1, 0.01 * (k >= first) / (1 + (cKDTree(y[: len(x)]).query(y[views[-1].cb])[0] / 6) ** 4)
        )
        ys.append(y[None] @ place.T)
    glue = sampler.Glue(views)
    for sigma in (50, 50, 0):
        x, Q, t = glue(ys, sigma, afresh=False)
        ys = [y @ Q[:, v] + t[:, v, None] for v, y in enumerate(ys)]
    return x[0]

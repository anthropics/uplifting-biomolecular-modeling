# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for symmetry axes and guest sites on synthetic shells."""

import types

import numpy as np
import pytest
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from shell_fold import crops, extras, groups, notes, sites
from shell_fold.search import Search

L = 100
CHAINS = [types.SimpleNamespace(sequence="G" * L, residue=np.arange(L), name=np.full(L, "CA"))] * 2


def net(T, first=0):
    """Build a synthetic shell of flat subunits, skipping the first `first` lattice positions."""
    x = np.random.default_rng(0).uniform(-1, 1, (L, 3)) * [14, 14, 6] + [0, 0, 65 * np.sqrt(T)]
    unit = crops.Unit(CHAINS, [0] * (T - first), groups.rotations("I"))
    return sites.Host(unit, np.concatenate(x @ groups.places(*groups.lattice(T))[first:].mT), np.ones(len(unit.ca)))


def probed(host, order, copies):
    search = types.SimpleNamespace(chains=CHAINS, engines=[], extras={1: copies}, rng=np.random.default_rng(copies))
    crop, axis = extras.Guest(search, host, 1).cut(extras.Way(order, order, 1))
    guest = search.rng.uniform(-4, 4, (L, 3)) + 9 * groups.normal(np.cross(axis.up, [1, 2, 3]))
    y = crop.place(np.r_[host.x, guest])
    y[: crop.whole] = (
        np.concatenate([Rotation.from_rotvec(2 * np.pi * k / order * axis.up).apply(guest) for k in range(order)])
        + axis.centres[1]
    )
    return crop, axis, y


@pytest.mark.parametrize("T", [3, 4, 7, 13])
def test_each_kind_of_axis_has_room_for_a_guest_on_every_subunit(T):
    axes = net(T).axes
    assert [sum(axis.count for axis in axes if axis.order in orders) for orders in ([2], [3], [5, 6])] == [T] * 3


@pytest.mark.parametrize("copies, plddt", [(1, 1), (4, 1), (7, 0.3)])
@pytest.mark.parametrize("way", [1, -1])
def test_a_rarer_or_loose_protein_gives_no_axes_wherever_it_is_listed(copies, plddt, way):
    host = net(7)
    counts, xs, plddts = zip(
        *[(7, host.x, 1), (copies, np.random.default_rng(0).normal(0.6 * host.x[: copies * L], 20), plddt)][::way]
    )
    both = sites.Host(
        crops.Unit(CHAINS, np.repeat([0, 1], counts), host.unit.ops),
        np.concatenate(xs),
        np.repeat(plddts, counts).repeat(L),
    )
    assert np.array_equal([axis.point for axis in both.axes], [axis.point for axis in host.axes])


@pytest.mark.parametrize("group, orders", [("C6", {6}), ("C12", set()), ("D10", {2})])
def test_part_of_a_large_ring_is_not_taken_for_a_small_one(group, orders):
    x = np.random.default_rng(0).uniform(-12, 12, (L, 3)) + [60, 10, 20]
    assert {
        axis.order for axis in sites.Host(crops.Unit(CHAINS, [0], groups.rotations(group)), x, np.ones(L)).axes
    } == orders


def test_an_empty_corner_is_tried_first():
    odds = extras.ways(net(7, 1), 1)
    assert max(odds, key=odds.get) == extras.CORNER not in extras.ways(net(7), 1)


@pytest.mark.parametrize("group, odds", [("C7", 1), ("D7", 1), ("D6", 1 / 8), ("O", 1 / 8)])
def test_guests_are_folded_side_by_side_on_large_rings(group, odds):
    x = np.random.default_rng(0).uniform(-12, 12, (L, 3)) + [60, 10, 20]
    host = sites.Host(crops.Unit(CHAINS, [0], groups.rotations(group)), x, np.ones(L))
    assert extras.ways(host, 1)[extras.Way(0, 2, 0)] == odds


@pytest.mark.parametrize("order, copies", [(3, 7), (3, 4), (3, 1), (2, 7), (2, 5)])
def test_whole_rings_make_up_the_copies(order, copies):
    crop, _, y = probed(host := net(7), order, copies)
    G = crop.whole
    fold = types.SimpleNamespace(
        guests=y[:G].reshape(order, L, 3), core=np.arange(L), ball=(y[G:], crop.res[G:], crop.piece[G:])
    )
    fit, chains, _ = host.spread(fold, copies, [fold])
    middles = np.mean(chains, 1)
    assert (
        fit > 0.3
        and (
            (np.linalg.norm(np.concatenate(host.unit.copies(middles)) - middles[:, None], axis=-1) < 20).sum(1) >= order
        ).all()
    )


@pytest.mark.parametrize(
    "copies, fit, spare, stacked",
    [([5], 1, 0, 0), ([7], 1, 0, 0), ([11], 1, 4, 0), ([16], 1, 9, 2), ([9], 0.1, 2, 2), ([13, 2], 1, 6, 1)],
)
def test_spare_copies_are_told_and_take_the_next_folds_free_sites(copies, fit, spare, stacked, monkeypatch):
    made, host, places, folds = types.SimpleNamespace, net(7), sites.Host.places, []
    for order, worth, share in (2, 1, fit), (2, 2, fit), (3, 800, 1), (3, 900, 1):
        crop, _, y = probed(host, order, 7)
        guests, ball = (
            y[: crop.whole].reshape(order, L, 3) + 0.1 / worth,
            [v[crop.whole :] for v in (y, crop.res, crop.piece)],
        )
        folds.append(
            made(
                guests=guests,
                core=np.arange(L),
                ball=ball,
                worth=worth,
                share=share,
                free=False,
                engine=0,
                plddt=np.full(L, 0.3),
            )
        )
    monkeypatch.setattr(
        sites.Host, "places", lambda host, fold: map(np.multiply, places(host, fold), (fold.share, 1, 1))
    )
    monkeypatch.setattr(
        extras.Guest,
        "best",
        lambda guest, _: guest.folds.extend(folds if guest.copies == copies[0] else folds[:1]) or guest.folds[-1],
    )
    search = Search([made(chains=CHAINS + CHAINS[:1], most_tokens=0)], "I", [7, 1, 1])
    search.extras, search.attempt, search.refine = (
        dict(enumerate(copies, 1)),
        lambda *_: None,
        lambda _, unit, x: made(unit=unit, x=x, score=0, plddt=np.ones(1)),
    )
    guests = extras.attach(search, host).x[len(host.x) :].reshape(sum(copies), L, 3)
    assert (host.solid.query(guests)[0].min(1) // 25).tolist() == [0] * (len(guests) - stacked) + list(
        range(1, stacked + 1)
    )
    assert pdist(np.concatenate(host.unit.copies(guests.mean(1)))).min() > 8
    fits, chains, _ = places(host, folds[1])
    assert copies != [11] or np.array_equal(guests[7], chains[fits.argmax(), 0]), (
        "the next best fold's best place comes first"
    )
    assert extras.Guest(search, host, 1).added(host, guests, np.ones(L)).main == 0, (
        "a guest's axes would replace the shell's"
    )
    extras.warn(search)
    assert [f"{spare} of the {copies[0]} copies of protein 2." in text for text in notes.said] == [True] * (spare > 0)


@pytest.mark.parametrize(
    "elsewhere, worth, plddt, winner", [(0.85, 900, 1, 2), (0.865, 900, 1, 1), (0.85, 450, 1, 1), (0.85, 900, 0.3, 1)]
)
def test_a_rare_guest_yields_its_sites_to_a_surer_one_that_needs_them_more(
    monkeypatch, elsewhere, worth, plddt, winner
):
    above, made = 1.5 * (host := net(7)).x.reshape(7, 1, L, 3), types.SimpleNamespace
    fold = lambda elsewhere, worth, plddt: made(
        fits=np.r_[[elsewhere] * 5, 0.9, 0.9],
        worth=worth,
        plddt=np.full(L, plddt),
        core=np.arange(L if plddt == 1 else 2),
        free=False,
        engine=0,
    )
    folds, refine = (
        {2: fold(0.87, 500, 1), 3: fold(elsewhere, worth, plddt)},
        lambda _, unit, x: made(unit=unit, x=x, score=0, plddt=np.ones(1)),
    )
    monkeypatch.setattr(sites, "rings", lambda *_: ())
    monkeypatch.setattr(sites.Host, "places", lambda _, fold: (fold.fits, above, above.mean((1, 2))))
    monkeypatch.setattr(
        extras.Guest, "best", lambda guest, _: guest.folds.append(folds[guest.copies]) or guest.folds[0]
    )
    shell = extras.attach(
        made(
            chains=CHAINS * 2,
            engines=[made(most_tokens=0)],
            extras={1: 2, 2: 3},
            spare={},
            rng=None,
            attempt=lambda *_: None,
            refine=refine,
        ),
        host,
    )
    assert [e for e, x in zip(shell.unit.entities, shell.x.reshape(-1, L, 3)) if (x == above[6]).all()] == [winner]


@pytest.mark.parametrize("core, overlaps, fits", [(60, [25, 25], True), (60, [35, 0], False), (10, [10, 10], True)])
def test_a_long_guest_may_touch_short_ones_but_not_bury_one(core, overlaps, fits):
    host, search = net(7), types.SimpleNamespace(chains=CHAINS, engines=[], extras={1: 2})
    short = 3 * host.x[: 2 * L].reshape(2, L, 3)
    both = extras.Guest(search, host, 1).added(host, short, np.full(L, 0.3), np.arange(core))
    long = np.concatenate([*(chain[:n] for chain, n in zip(short, overlaps)), 4 * host.x])
    assert bool(both.room([], long @ host.unit.ops[9])) == fits


def test_steering_brings_a_ring_back_to_its_axis():
    crop, axis, y = probed(host := net(7), 3, 7)
    off = y + np.outer(np.arange(len(y)) < crop.whole, 6 * np.cross(axis.up, [0, 0.6, 0.8]))
    steered = extras.Ring(host, crop, axis, 3, np.ones(L))([off @ Rotation.random(2, 0).as_matrix()], 10, False)[0]
    assert np.abs(steered + axis.point - y).max() < 0.01


@pytest.mark.parametrize(
    "gap, hinge, gain, score, taken",
    [
        (10, 0.4, 0.1, 0, True),
        (30, 0.4, 0.1, 0, False),
        (10, 0.7, 0.1, 0, False),
        (10, 0.4, 0.02, 0, False),
        (10, 0.4, 0.1, -0.2, False),
    ],
)
def test_tips_are_swapped_across_a_twofold_axis_if_confidence_improves(monkeypatch, gap, hinge, gain, score, taken):
    """Only the first two guest copies are mutual nearest neighbors across the twofold axis."""
    made, x = (
        types.SimpleNamespace,
        np.c_[np.repeat([50, 100, -100 - gap, 102 + 2 * gap], L), np.zeros(4 * L), np.arange(4 * L) % L],
    )
    shell = made(
        unit=crops.Unit(CHAINS, [0, 1, 1, 1], groups.rotations("C2")),
        x=x.copy(),
        plddt=np.where(x[:, 2] == 20, hinge, 0.8),
        score=0,
    )
    monkeypatch.setattr(
        Search,
        "refine",
        lambda search, _, unit, x: made(x=x, plddt=shell.plddt + gain, score=score + 1e-3 * search.rng.random()),
    )
    (search := Search([made(chains=CHAINS)], "C2", [1, 3])).extras = {1: 3}
    x.reshape(4, L, 3)[1:3, :20, 0] += taken * gap
    assert (
        np.allclose((extras.swapped(search, shell, 1) or shell).x, x)
        and search.rng.random() == np.random.default_rng(0).random()
    )

# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Helix geometry tests on synthetic chains, without a model or GPU."""

import types

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from shell_fold import crops, helices, notes, sampler, stretches
from shell_fold.__main__ import note_doubts

L = 150
CHAIN = types.SimpleNamespace(sequence="A" * L, residue=np.repeat(np.arange(L), 2), name=np.tile(["CA", "CB"], L))
each = pytest.mark.parametrize(
    "shape",
    [
        (-166.7, 14, 1, False, 15),
        (65.4, 4.7, 1, False, 28),
        (17.2, 30, 6, False, 30),
        (30, 55, 4, True, 25),
        (-73, 10, 1, True, 20),
    ],
)


def made_up(twist, rise, order, dyad, radius):
    """Build a helix and a synthetic chain in its asymmetric unit."""
    rng, middle = np.random.default_rng(0), np.array([[radius, radius / 4, dyad * max(9, rise / 4)]])
    unit, points = (
        helices.Helix([CHAIN], [0]).wound(middle, np.radians(twist), rise, order, dyad),
        middle + np.mgrid[-40:40:4.6, -40:40:4.6, -40:40:4.6].reshape(3, -1).T,
    )
    d, cell = cKDTree(unit.copies(middle)[:, 0]).query(points, 2)
    own = (cell[:, 0] == 0) & (d[:, 1] - d[:, 0] > 3)
    x = np.repeat(points[own][np.argsort(d[own, 0])[:L]] + rng.normal(0, 0.3, (L, 3)), 2, 0)
    return unit.wound(x, unit.twist, rise, order, dyad), x, rng


def seen_in(unit, x, rng):
    crop = crops.around(unit, x[unit.ca], [0], 640, rng)
    crop.view = types.SimpleNamespace(confidence=lambda y: {"close": np.full((640, 640), 0.6)})
    return [stretches.read(crop, Rotation.random(rng=rng).apply(crop.place(x)) + 30)]


@each
def test_interfaces_give_the_symmetry_back(shape):
    unit, x, rng = made_up(*shape)
    folds = seen_in(unit, x, rng)
    y, seen = folds[0].x, stretches.neighbours(unit, folds[0].x, folds)
    best = max(helices.fits(unit, y, seen, *helices.guesses(seen, y[unit.ca], 3000, rng)), key=lambda d: d.worth)
    assert list(best.unit.symmetry().values()) == pytest.approx(shape[:4], abs=0.7)


def test_a_tube_rolls_to_the_next_diameters():
    unit, x, rng = made_up(17.2, 30, 6, False, 30)
    drafts = helices.fits(unit, x, stretches.neighbours(unit, x, seen_in(unit, x, rng)), *helices.rolled(unit, x))
    assert drafts[0].unit.order == 6 and {1, 5, 7} <= {d.unit.order for d in drafts}


def test_the_best_helices_are_judged_twice_more():
    s, (unit, x, _) = helices.Search([types.SimpleNamespace(chains=[CHAIN])], "H", [1]), made_up(17.2, 30, 6, False, 30)
    s.state.shells = [
        types.SimpleNamespace(unit=unit, x=x, backed=1, value=1, agrees=1, scores=[first], score=later)
        for first, later in ((0.6, 0.4), (0.5, 0.5))
    ]
    s.unit.given, s.refine = unit.symmetry(), lambda shell, _: shell
    assert s.settle(s.state.shells[0]) is s.state.shells[1]


@each
def test_balls_give_twist_and_rise_back(shape):
    unit, x, rng = made_up(*shape)
    balls, wrong = (
        crops.cover(unit, x[unit.ca], 640, rng),
        unit.wound(x, unit.twist + 0.003 * unit.rise, 1.1 * unit.rise, unit.order, unit.dyad, unit.steps),
    )
    for ball in balls:
        ball.trust = ball.depth
    glue = sampler.Glue([helices.on(ball, wrong) for ball in balls], guide=x + [3, 0, 0])
    glue([ball.place(x) @ Rotation.random(2, rng).as_matrix() + rng.normal(0, 50, 3) for ball in balls], 1.0)
    assert glue.screw[0] == pytest.approx([-0.003 / 1.1, 1 / 1.1 - 1], rel=0.01)


@each
def test_the_last_steps_see_an_endless_helix(shape):
    unit, x, rng = made_up(*shape)
    balls, off = crops.cover(unit, x[unit.ca], 640, rng), []

    def denoise(noisy, sigma, ball):
        y = ball.place(x)
        off.append(np.abs(sampler.moved(noisy, *sampler.superpose(noisy, y)) - y).max() / (sigma + 0.1))
        return 0 * noisy + y

    for ball in balls:
        ball.view = types.SimpleNamespace(denoise=lambda noisy, sigma, ball=ball: denoise(noisy, sigma, ball))
    assert (
        np.abs(sampler.release(balls, x, sampler.levels(9, 2.0, 0.05), rng) - unit.copies(x)).max() < 0.5
        and max(off) < 8
    )


@each
def test_a_given_symmetry_is_kept_and_the_unit_finds_its_place(shape):
    unit, x, rng = made_up(*shape)
    unit.given, folds = unit.symmetry(), seen_in(unit, x, rng)
    y = folds[0].x
    best = helices.fits(
        unit, y, stretches.neighbours(unit, y, folds), *helices.placed(y[unit.ca], 4000, rng, **unit.given)
    )[0]
    assert best.unit.symmetry() == unit.given and np.abs(best.x @ helices.FLAT) == pytest.approx(
        np.abs(x @ helices.FLAT), abs=1
    )


@pytest.mark.parametrize(
    "radius, given, score, reported",
    [(60, False, 0.7, 0.52), (60, False, 0.4, 0.4), (60, True, 0.7, 0.7), (40, False, 0.7, 0.7)],
)
def test_a_wide_tube_is_not_confident_unless_its_symmetry_was_given(radius, given, score, reported):
    unit, x, _ = made_up(65.4, 4.7, 1, False, radius)
    unit.given, search = given and unit.symmetry(), helices.Search([types.SimpleNamespace(chains=[CHAIN])], "H", [1])
    note_doubts(search, shell := types.SimpleNamespace(unit=unit, x=x, score=score, from_noise=True), 0)
    assert (shell.score, len(notes.said)) == (pytest.approx(reported), reported != score)

# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Geometry tests on synthetic shells, with no model, weights or GPU."""

import types

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from shell_fold import crops, groups, judge, nets, pack, sampler, search

L = 150
CHAIN = types.SimpleNamespace(sequence="A" * L, residue=np.repeat(np.arange(L), 2), name=np.tile(["CA", "CB"], L))


def tiled(unit, directions, radius, rng):
    points = groups.normal(rng.standard_normal((400_000, 3))) * rng.uniform(radius - 10, radius + 10, (400_000, 1))
    d, cell = cKDTree((directions @ unit.ops.swapaxes(1, 2)).reshape(-1, 3) * radius).query(points)
    return np.repeat(np.concatenate([points[(cell == k) & (d < 35)][:L] for k in range(len(directions))]), 2, 0)


def made_up(group, m, rng):
    unit = crops.Unit([CHAIN], [0] * m, groups.rotations(group))
    tries = unit.directions(200 * m, rng).reshape(-1, m, 3)
    apart = lambda d: cKDTree((d @ unit.ops.swapaxes(1, 2)).reshape(-1, 3)).query(d, 2)[0][:, 1].min()
    return unit, tiled(unit, max(tries, key=apart), 9 * np.sqrt(m * len(unit.ops)), rng)


def radii(x):
    return np.linalg.norm(x, axis=-1)


@pytest.mark.parametrize("group, m", [("T", 1), ("O", 2), ("I", 1), ("I", 3), ("D8", 1)])
def test_balls_in_any_pose_give_the_shell_back(group, m):
    rng = np.random.default_rng(0)
    unit, x = made_up(group, m, rng)
    balls = crops.cover(unit, x[unit.ca], 640, rng)
    for ball in balls:
        ball.trust = ball.depth
    ys = [ball.place(x) @ Rotation.random(2, rng).as_matrix() + rng.normal(0, 50, 3) for ball in balls]
    assert np.abs(radii(sampler.Glue(balls)(ys, 1.0)[0]) - radii(x)).max() < 0.05


@pytest.mark.parametrize("group", ["T", "O", "I"])
def test_neighbours_find_their_places_again(group):
    rng = np.random.default_rng(0)
    unit, x = made_up(group, 1, rng)
    crop = crops.around(unit, x[unit.ca], [0], 512, rng)
    y, crop.trust = crop.place(x) @ Rotation.random(2, rng).as_matrix(), np.where(crop.op == 0, 1.01, 0.5)
    crop.label(crop.piece, crop.res)
    assert np.abs(radii(sampler.Glue([crop])([y], 1.0)[0]) - radii(x)).max() > 5
    sampler.relabel(crop, y, 1.2 * radii(x.mean(0)), rng)
    assert np.abs(radii(sampler.Glue([crop])([y], 1.0)[0]) - radii(x)).max() < 0.2


def test_the_last_steps_move_every_chain_by_its_own_crops():
    rng = np.random.default_rng(0)
    unit, x = made_up("I", 1, rng)
    balls = crops.cover(unit, x[unit.ca], 640, rng)
    for ball in balls:
        ball.view = types.SimpleNamespace(denoise=lambda noisy, sigma, ball=ball: 0 * noisy + ball.place(x))
    X = sampler.release(balls, x + rng.standard_normal(x.shape), sampler.levels(9, 2.0, 0.05), rng)
    assert np.abs(X - x @ unit.ops.swapaxes(1, 2)).max() < 0.3
    assert np.abs(X[1] - X[0] @ unit.ops[1].T).max() > 1e-3


@pytest.mark.parametrize("T", [3, 4, 7, 13, 16, 39])
@pytest.mark.parametrize("hand", [1, -1])
def test_a_net_lifts_to_an_even_shell(T, hand):
    s = search.Search([types.SimpleNamespace(chains=[CHAIN])], "I", [T])
    x = tiled(s.unit, np.array([[0, 0, 1.0]]), 9 * np.sqrt(60 * T), s.rng)
    x = nets.lift(s.unit, s.whole, nets.upright(s.unit, x), hand)
    middles = (x.reshape(T, -1, 3).mean(1) @ s.whole.ops.swapaxes(1, 2)).reshape(-1, 3)
    d = cKDTree(middles).query(middles, 2)[0][:, 1]
    assert len(middles) == 60 * T and d.min() > 0.75 * d.max()


def test_rings_alone_do_not_join_a_shell():
    unit = crops.Unit([CHAIN], [0], groups.rotations("I"))
    turns = Rotation.from_matrix(unit.ops).as_rotvec()
    other = next(g for g in range(1, 13) if radii(np.cross(turns[1], turns[g])) > 0.1)
    assert judge.weakest(unit, np.array([[0, 1, 0]]), np.array([0.9])) == 0
    assert judge.weakest(unit, np.array([[0, 1, 0], [0, other, 0]]), np.array([0.9, 0.4])) == 0.4


def test_plans():
    assert nets.plan("I", [300, 100], [7, 2]) == (7, [0], {1: 2})
    assert nets.plan("I", [400, 380], [12, 1]) == (13, [0], {1: 1})
    assert nets.plan("I", [700], [2]) == (0, [0, 0], {})
    assert nets.plan("O", [200], [3]) == (0, [0, 0, 0], {})
    assert nets.plan("I", [200, 130, 160], [3, 3, 2]) == (3, [0, 1], {2: 2})
    assert nets.plan("I", [200, 110], [3, 3]) == (3, [0], {1: 3})


@pytest.mark.parametrize("bodies", [1, 2])
def test_packing_moves_overlapping_copies_apart_until_they_just_touch(bodies):
    beads, ops, ones = 6.0 * np.indices((2, 2, 2)).reshape(3, 8).T - 3, groups.rotations("T"), np.ones((8, 8))
    starts, steps = np.random.default_rng(0).normal(0, 5, (16, bodies, 3, 3)), np.geomspace(3, 0.2, 60).reshape(6, 10)
    with torch.compiler.set_stance("force_eager"):
        poses, e, _ = pack._descend(*map(pack._tensor, (starts, ops, beads, 200 * ones, ones, 6, 0, steps)))
    X = (pack._placed(pack._tensor(beads), poses[e.argmin()]).numpy() @ ops[:, None].mT).reshape(-1, 3)
    assert e.min() < 0 and 5 < cKDTree(X[8:]).query(X[:8])[0].min() < 7


def test_a_stored_state_is_copied_within_chains_but_not_to_a_longer_protein():
    state = {"single": torch.tensor([[1], [2]]), "pair": torch.tensor([[[3], [4]], [[5], [6]]])}
    found = search.within(state, np.array([0, 1, 1, 9]), np.array([1, 1, 2, 0]))
    assert found["single"][:, 0].tolist() == [1, 2, 2, 0]
    assert found["pair"][..., 0].tolist() == [[3, 4, 0, 0], [5, 6, 0, 0], [0, 0, 6, 0], [0, 0, 0, 0]]

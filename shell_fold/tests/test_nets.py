# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for repairing synthetic shells with a stub model."""

import types

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from shell_fold import arms, faults, groups, inputs, judge, nets, notes, search

L, ARM, LOOSE, RADIUS = 300, 60, 36, 280
CHAIN = types.SimpleNamespace(sequence="G" * L, residue=np.arange(L), name=np.full(L, "CA"), element=np.full(L, "C"))


class Search(search.Search):
    """Stub search with a slab subunit, a straight arm and a low-confidence loose end."""

    def __init__(self):
        super().__init__([type("Engine", (), {"chains": [CHAIN]})], "I", [7])
        points = self.rng.uniform([-40, -40, RADIUS - 10], [40, 40, RADIUS + 10], (3000, 3))
        d, cell = cKDTree(self.unit.ops[:, :, 2] * RADIUS).query(points, 2)
        core = points[(cell[:, 0] == 0) & (d[:, 1] > d[:, 0] + 4)][: L - ARM]
        self.true = np.r_[np.outer(np.arange(ARM, 0, -1), [1, 0.3, 0.1]) + [0, 0, RADIUS + 20], core]

    def look(self, engine, crop, passes):
        x, N = self.true[-len(crop.unit.ca) :], len(crop.res)
        y = crop.place(x)
        if crop.depth is None:
            axis = groups.normal(np.array([-np.sqrt(3), -1, 6]))
            y = np.concatenate(
                [Rotation.from_rotvec(axis * k * 0.4 * np.pi).apply(x - [0, 0, RADIUS - 100]) for k in range(5)]
            )
        found = {"plddt": np.where(crop.res + L - len(x) < LOOSE, 0.3, 0.9), "close": np.ones((N, N))}
        crop.trust, crop.view = (
            crop.depth,
            types.SimpleNamespace(denoise=lambda *_: np.stack([y, y]), confidence=lambda _: found),
        )
        return crop


def both_sides(basic, right, wrong, lead):
    """Return a T=3 search with shells of both orientations, plus one shell of each."""
    chain = types.SimpleNamespace(**vars(CHAIN) | {"sequence": ("K" * basic).ljust(L, "G")})
    s = search.Search([types.SimpleNamespace(chains=[chain])], "I", [3])
    x = np.c_[s.rng.uniform(-15, 15, (L, 2)), np.linspace(100, 130, L)]
    net = lambda x, worth: types.SimpleNamespace(
        unit=s.unit, x=x, plddt=np.ones(L), score=0.5, mark=judge.mark(s.unit, x), starts=0, worth=worth
    )
    s.state.shells = [net(x, 1)] * right + [net((x - [0, 0, 230]) * [1, -1, -1], 1 + lead)] * wrong
    return s, s.state.shells[0], s.state.shells[-1]


@pytest.mark.parametrize(
    "found, doubted",
    [
        ((0, 30, 10, 0.03), [0, 1]),
        ((20, 10, 15, 0.03), [0, 1]),
        ((0, 10, 10, 0.03), [1, 1]),
        ((20, 50, 1, 0.2), [1, 0]),
    ],
)
def test_a_small_shell_is_doubted_unless_its_side_is_the_likelier(found, doubted):
    s, *sides = both_sides(*found)
    s = arms.shortened(s, np.arange(4), 0)[0]
    shells = [
        types.SimpleNamespace(unit=s.whole, x=nets.lift(s.unit, s.whole, net.x[4:]), plddt=np.ones(len(s.whole.ca)))
        for net in sides
    ]
    assert [nets.other_side(s, shell, 0.04) is other for shell, other in zip(shells, sides[::-1])] == doubted


def test_five_subunits_tell_the_outside():
    s = Search()
    assert nets.cone(s, s.true) > 0.2 and nets.cone(s, (s.true - [0, 0, 2 * RADIUS]) * [1, -1, -1]) < -0.2


@pytest.mark.parametrize("over", [False, True])
def test_a_net_ends_right_side_out_even_if_its_arm_fails(over, monkeypatch):
    monkeypatch.setattr(arms, "settled", lambda s, x: types.SimpleNamespace(x=x))
    monkeypatch.setattr(arms, "mended", lambda s, shell: 1 / 0)
    s = Search()
    x = (s.true - [0, 0, 2 * RADIUS]) * [1, -1, -1] if over else s.true
    assert nets.cone(s, nets.mend(s, types.SimpleNamespace(unit=s.unit, x=x, plddt=np.ones(L))).x) > 0.2


@pytest.mark.parametrize(
    "change",
    [
        {}, {"fall": 0.01, "loop": 12}, {"fall": 0.1}, {"sure": 0.85}, {"stays": False}, {"score": 0.5}, {"T": 4},
        {"old": 0.95}, {"new": 0.95}, {"other": 12}, {"tip": 20},
    ],
)
def test_the_ripened_states_come_back_only_if_they_mend_a_loop(change, monkeypatch):
    s, c = (
        Search(),
        types.SimpleNamespace(
            **dict(fall=0.2, sure=0.9, stays=True, score=0.7, T=7, old=1, new=1, loop=0, other=0, tip=0) | change
        ),
    )
    arm, (loop, other, tip) = (
        np.arange(ARM)[::-1],
        (np.abs(np.arange(LOOSE, L) - middle) < 6 for middle in (150, 200, LOOSE + 5)),
    )
    ripe, bare, attached = (
        c.new * s.true[LOOSE:],
        s.true[LOOSE:] + np.outer(c.loop * loop + c.other * other + c.tip * tip, [0, 0, 1]),
        [],
    )

    def refine(run, engine, unit, x):
        x, unsure, score = (
            (ripe, other, c.score)
            if run.known and (run.sided if unit.T else c.stays and np.allclose(x, ripe))
            else (bare, loop, 0.7)
        )
        return types.SimpleNamespace(
            unit=unit,
            x=x,
            plddt=np.tile(c.sure - c.fall * unsure, len(unit.entities)),
            score=score,
            link=1,
            drawn=run.rng.random(),
        )

    monkeypatch.setattr(Search, "refine", refine)
    monkeypatch.setattr(arms, "found", lambda shells: arm)
    monkeypatch.setattr(
        arms,
        "mended",
        lambda run, _: (short := arms.shortened(run, arm, ARM - LOOSE)[0], short.refine(None, short.unit, None)),
    )
    monkeypatch.setattr(nets, "upright", lambda unit, x: x)
    monkeypatch.setattr(nets, "lift", lambda unit, whole, x, hand: x)
    monkeypatch.setattr(nets.extras, "attach", lambda run, shell: attached.append(run) or shell)
    monkeypatch.setattr(nets, "cone", lambda *_: False)
    s.rng, s.unit.T, s.extras, s.known = (
        np.random.default_rng(0),
        c.T,
        {1: 1},
        {s.engines[0]: {0: ({"single": torch.arange(1.0, L + 1)[:, None], "pair": torch.ones(L, L, 1)}, 0)}},
    )
    shell = nets.settle(s, nets.mend(s, types.SimpleNamespace(unit=s.unit, x=c.old * s.true)))
    assert not search.faults.count and shell.unit is s.whole and attached == [s]
    if c.loop or not change:
        state, at = s.known[s.engines[0]][0]
        assert shell.x is ripe and state["single"][at:, 0].tolist() == [0] * (ARM - LOOSE) + list(
            range(ARM + 1, L + 1)
        ), "the core has its own states, and the arm none"
    else:
        assert not s.known and [shell.drawn, s.rng.random()] == np.random.default_rng(0).random(4)[2:].tolist(), (
            "the run goes on as it would have"
        )


@pytest.mark.parametrize("found", [False, True])
def test_compact_takes_a_much_narrower_net_that_is_as_sure_and_the_same_side_out(found):
    s = Search()
    net = lambda x, score=0.5: types.SimpleNamespace(
        unit=s.unit, x=x, score=score, plddt=np.ones(L), mark=judge.mark(s.unit, x)
    )
    best, narrow, inside_out = net(s.true), net(0.88 * s.true), (s.true - [0, 0, 2 * RADIUS]) * [1, -1, -1]
    s.compact, s.state.shells = (
        True,
        [net(0.96 * s.true, 0.6), net(0.7 * s.true, 0.4), net(0.8 * inside_out)]
        + found * [net(0.92 * s.true, 0.52), narrow],
    )
    assert nets.mend(s, best) is (narrow if found else best) and not faults.count
    inputs.unmet({}, s)
    assert len(notes.said) == (not found)
    s.library = []
    inputs.unmet({}, s)
    assert "without --library" in notes.said[-1]


@pytest.mark.parametrize(
    "change, swaps",
    [
        ({}, True),
        ({"rival": 0.71}, False),
        ({"worth": -0.05}, False),
        ({"clashes": 0.3}, False),
        ({"shift": 2}, False),
        ({"before": 0.85, "rest": 0.95, "worth": 0.05}, False),
        ({"less": 0.3}, False),
        ({"less": 0.3, "rest": 0.95, "worth": 0.05}, True),
    ],
)
def test_a_sure_tip_is_judged_by_its_own_residues(change, swaps, monkeypatch):
    """`before` and `rival` control the linker pLDDT of the regrown and swapped shells."""
    s, c = (
        Search(),
        types.SimpleNamespace(
            **dict(before=0.7, rival=0.8, less=0, rest=0.8, worth=-0.02, clashes=0, shift=20) | change
        ),
    )

    def net(linker, rest=0.9, worth=0, clashes=0, shift=0):
        return types.SimpleNamespace(
            unit=s.unit,
            x=s.true + shift * np.c_[np.arange(L) < 20],
            plddt=np.where(np.arange(L) // 10 == 2, linker - c.less, rest),
            worth=worth,
            clashes=clashes,
        )

    settled = net(0.7), net(c.rival, c.rest, c.worth, c.clashes, c.shift)
    monkeypatch.setattr(arms, "found", lambda shells: np.arange(ARM)[::-1])
    monkeypatch.setattr(arms, "regrown", lambda run, *_: (run, net(c.before)))
    monkeypatch.setattr(arms, "swapped", lambda *_: [None])
    monkeypatch.setattr(arms, "settled", lambda run, x: settled[x is None])
    assert arms.mended(s, None)[1] is settled[swaps]


@pytest.mark.parametrize(
    "wider, other, score, strained",
    [(1.03, 1, 0.5, True), (1.01, 1, 0.5, False), (1.01, 0.9, 0.5, True), (1.1, 0.9, 0.7, False)],
)
def test_a_net_is_strained_if_it_is_wider_and_unsure(wider, other, score, strained, monkeypatch):
    s = Search()
    s.state.shells = [shell := s.refine(None, s.unit, s.true)]
    shell.score = shell.worth = score
    s.state.shells.append(types.SimpleNamespace(**vars(shell) | {"x": other * shell.x}))
    monkeypatch.setattr(arms, "stretched", lambda s, x: x)
    monkeypatch.setattr(arms, "grown", lambda s, xs, arm, bar: (len(arm), []))
    monkeypatch.setattr(arms, "settled", lambda s, x: types.SimpleNamespace(**vars(shell) | {"x": wider * x}))
    assert s.unit.radius(nets.mend(s, shell).x) > s.unit.radius(shell.x)
    assert not faults.count and s.strained == strained and s.mature


@pytest.mark.parametrize("lost, score, taken", [(32, 0.5, True), (32, 0.3, False), (0, 0.3, True)])
def test_no_end_is_cut_on_a_doubtful_net(lost, score, taken, monkeypatch):
    s = Search()
    monkeypatch.setattr(arms, "stretched", lambda s, x: x)
    monkeypatch.setattr(arms, "grown", lambda s, xs, arm, bar: (len(arm) - lost, []))
    monkeypatch.setattr(
        arms,
        "settled",
        lambda s, x: types.SimpleNamespace(**vars(s.refine(None, s.unit, x)) | {"score": score, "worth": 0}),
    )
    (shell := s.refine(None, s.unit, s.true)).score = 0
    assert (arms.regrown(s, shell, np.arange(ARM)[::-1])[1] is not shell) == taken


@pytest.mark.parametrize("keep_ends", [False, True])
def test_the_arm_stays_and_its_loose_end_goes(keep_ends, monkeypatch):
    monkeypatch.setattr(arms.grown, "__defaults__", (1,))
    s = Search()
    s.keep_ends, s.state.shells = keep_ends, [s.refine(None, s.unit, s.true)]
    shell = nets.mend(s, s.state.shells[0])
    assert s.template is None, "the arm's template would reach the last fold"
    gone = L - len(s.chains[0].sequence)
    assert not faults.count
    assert gone == 0 if keep_ends else LOOSE - 8 <= gone <= LOOSE
    assert s.dropped == (None if keep_ends else (1, gone, 1))
    assert (
        len(s.whole.ca) == 7 * len(shell.x)
        and np.abs(np.linalg.norm(shell.x, axis=1) - np.linalg.norm(s.true[gone:], axis=1)).max() < 10
    )

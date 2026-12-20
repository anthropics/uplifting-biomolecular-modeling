# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests the ring search with a synthetic model of a known ring."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation

from shell_fold import arcs, faults, grow, joints, judge, rings, stretches

L = 80
CHAIN = SimpleNamespace(sequence="A" * L, residue=np.repeat(np.arange(L), 2), name=np.tile(["CA", "CB"], L))


def made_up(group):
    s, (r, turn, z) = (
        rings.Search([SimpleNamespace(chains=[CHAIN] * 2, most_tokens=768)], group, [1, 1]),
        np.indices((4, 4, 5)).reshape(3, -1),
    )
    flat = (45 + 6 * r) * np.exp(2j * np.pi * (turn + 0.3 * z) / 4 / 12)
    x = np.repeat(
        [np.c_[flat.real, flat.imag, 3 + 6 * z + 30 * e] + s.rng.uniform(-0.5, 0.5, (L, 3)) for e in (0, 1)], 2, 1
    )

    def look(engine, crop, passes=4, known=None):
        crop.op %= len(crop.unit.ops)
        y = Rotation.random(rng=s.rng).apply(crop.place(np.concatenate(x[crop.unit.entities])))
        d = cdist(y[crop.cb], y[crop.cb])
        crop.trust, crop.view = (
            crop.depth,
            SimpleNamespace(
                denoise=lambda *_: np.stack([y, y]),
                distogram=lambda: (-9.0 * torch.tensor(np.stack([d >= 8, d < 8], -1)), [8]),
            ),
        )
        crop.view.confidence = lambda p: {
            "plddt": np.full(len(d), 0.9),
            "close": 0.9 / (1 + (cdist(p[crop.cb], p[crop.cb]) - d) ** 2 / 9),
        }
        return crop

    s.look = look
    return s, np.concatenate(x)


def off(unit, x, y):
    return np.abs(np.subtract(*(np.sort(np.linalg.norm(unit.copies(v) - v[0], axis=-1), 0) for v in (x, y)))).max()


def test_an_arc_implies_its_ring():
    s, x = made_up("C12")
    crop = s.look(None, stretches.cut(s.unit, 540, 3, s.rng))
    assert off(s.unit, max(arcs.drafts(crop, crop.view.denoise()[0], s, None), key=lambda draft: draft[0])[2], x) < 0.1


def test_copies_find_their_seats():
    s, x = made_up("C12")
    crop = s.look(None, stretches.cut(s.unit, 640, 4, s.rng))
    true, crop.op = crop.op, s.rng.permutation(12)[crop.op]
    op = arcs.seat(crop, s.unit, x).op
    assert (s.unit.relative[op[0], op] == true).all()


def test_only_what_is_unsure_is_drawn_out():
    s, x = made_up("C12")
    crop, tail = (
        arcs.seat(s.look(None, stretches.cut(s.unit, 480, 3, s.rng)), s.unit, x),
        np.arange(2 * L) >= 2 * L - 20,
    )
    crop.view.confidence = lambda _: {"plddt": np.ones(480), "close": 0.9 * np.outer(*[~tail[crop.res]] * 2)}
    shift = (arcs.drawn(crop, judge.judged([crop], x, True), s.rng) - x)[s.unit.ca]
    assert np.allclose(shift[~tail], 0) and shift[-1, 2] > 40


@pytest.mark.parametrize("width, reproduced", [(1.05, True), (1.15, False)])
def test_a_fold_of_a_different_ring_does_not_count_as_reproduced(width, reproduced):
    s, x = made_up("C12")
    draft = judge.judged([s.look(None, ball) for ball in s.cover(s.unit, x, 640)], x * [width, width, 1], True)
    assert s.fold(draft)[0].from_noise == reproduced


def test_docking_finds_the_expected_contacts():
    s, x = made_up("D12")
    for ball in s.cover(s.unit, x, 640, 8):
        s.state.evidence.add(s.look(None, ball), 1, 640)
    ring = lambda entities, y: SimpleNamespace(unit=s.part(entities).unit, x=y, plddt=np.ones(len(y) // 2))
    a, b = np.split(x, 2)
    assert (
        off(s.unit, np.r_[a, joints.joined(s, ring([0], a), ring([1], arcs.screwed(b * joints.OVER, 1, 70)))[0][1]], x)
        < 3
    )
    assert off(s.unit, joints.stacked(s, ring([0, 1], arcs.screwed(x, 1.2, 70)))[0][1], x) < 4


def test_twofold_contacts_correct_a_wrong_twist():
    s, x = made_up("D12")
    for ball in (balls := s.cover(s.unit, x, 640, 8)):
        s.state.evidence.add(s.look(None, ball), 1, 640)
    true, wrong = (judge.judged(balls, arcs.screwed(x, turn), True) for turn in (0, np.pi / 30))
    wrong.origin, s.state.shells = "stacked", [wrong]
    assert off(s.unit, s.explore(0)[0].x, x) < 0.5 and off(s.unit, joints.twisted(s, wrong), x) < 7
    # Shifting by 60 along z flips the two halves.
    assert joints.twisted(s, true) is None and joints.twisted(s, judge.judged(balls, x - [0, 0, 60])) is None


def test_a_twisted_stack_is_unlike_the_true_one_and_worth_less():
    s, x = made_up("D12")
    balls = [s.look(None, ball) for ball in s.cover(s.unit, x, 640)]
    true, twisted = (judge.judged(balls, arcs.screwed(x, turn), True) for turn in (0, np.pi / 24))
    assert s.alike(twisted, true) < 0.5 < s.alike(true, true) and s.worth(twisted) < s.worth(true)


@pytest.mark.parametrize(
    "change",
    [
        {}, {"origin": "arc"}, {"score": 0.65}, {"copies": 2}, {"group": "D39"}, {"lead": -0.01},
        {"heights": [5, 15, 30]}, {"heights": [15, 30, 5]},
    ],
)
def test_only_rings_docked_by_the_wrong_faces_are_replaced(change, monkeypatch):
    case = SimpleNamespace(
        **dict(origin="stacked", score=0.55, group="D12", copies=1, lead=0.01, heights=[-30, -20, -5]) | change
    )
    s, (x, y) = (
        rings.Search([SimpleNamespace(chains=[CHAIN])], case.group, [case.copies]),
        (np.outer(z, [0, 0, 1]) for z in ([-5, -15, -30], case.heights)),
    )
    draft = lambda x, worth=0: SimpleNamespace(
        unit=s.unit, x=x, origin=case.origin, score=case.score, worth=worth, starts=0, plddt=np.ones(1)
    )
    # Stub refinement adds 1 to the coordinates.
    s.refine, s.unit.gathered = lambda engine, unit, x: draft(x + 1), lambda x: x
    monkeypatch.setattr(rings.search.Search, "explore", lambda *_: [draft(y, case.lead)])
    assert (s.improved(draft(x)).x == (x + 1 if change else y + 2)).all()


@pytest.mark.parametrize("change", [{}, {"radius": 95}, {"plddt": 0.5}, {"worth": -1}, {"group": "C39"}])
def test_only_a_folded_end_that_hangs_free_is_turned_outward(change, capsys):
    case, n = SimpleNamespace(**dict(radius=70, plddt=0.9, worth=-0.1, group="D39") | change), np.arange(L) - 50
    s, plddt = made_up("D12")[0].part([0], case.group), np.where(n > 0, case.plddt, 0.9)
    x = np.repeat(np.c_[np.where(n > 0, case.radius, 100), n, 155.0 - 3 * abs(n)], 2, 0)
    draft = lambda x, worth: SimpleNamespace(unit=s.unit, x=x, plddt=plddt, origin="met", lag=0, worth=worth)
    s.state.shells, s.refine = [draft(x, 0)], lambda engine, unit, x: draft(x, case.worth)
    s.worth, s.alike = lambda ring: ring.worth - 3 * ring.lag, lambda a, b: 1
    assert np.allclose(s.explore(0)[0].x[-1], x[-1] if change else [70, -29, 242]) and not faults.count
    assert ("doubled back" in capsys.readouterr().err) == (change.keys() <= {"worth"})


def test_a_ring_grows_back():
    s, x = made_up("C12")
    plddt = np.tile(np.linspace(1, 0, L), 2)
    assert (
        off(
            s.unit,
            grow.regrown(s, None, SimpleNamespace(unit=s.unit, x=x * np.c_[plddt[s.unit.residue] > 0.2], plddt=plddt)),
            x,
        )
        < 0.5
    )


@pytest.mark.parametrize("group, rounds", [("C12", 0), ("D12", 1)])
def test_a_round_runs_through(group, rounds):
    """The stub model returns the true ring for any starting structure, so wrong starts pass too."""
    s, x = made_up(group)
    s.state.rounds = rounds
    s.round(s.engines[0])
    assert not faults.count and off(s.unit, s.best().x, x) < 0.5

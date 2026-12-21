# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for symmetry selection and chain-end trimming."""

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from shell_fold import axes, choice, crops, ends, faults, groups, notes, stretches
from shell_fold.engines import Chain

L = 150
CHAIN = Chain("A" * L, np.repeat(np.arange(L), 2), np.tile(["CA", "CB"], L), np.full(2 * L, "C"))


def read(ops, middle, shifts=0):
    """Return symmetry options read from a synthetic shell."""
    unit, rng = crops.Unit([CHAIN], [0], ops), np.random.default_rng(0)
    unit.shifts, points = unit.shifts + shifts, rng.uniform(-22, 22, (9999, 3)) + middle
    d, copy = cKDTree(unit.copies(np.array([middle]))[:, 0]).query(points, 2)
    x = np.repeat(
        points[
            (copy[:, 0] == 0)
            & (d[:, 0] < np.minimum(22, d[:, 1] - 4))
            & (np.abs((points - middle) @ groups.normal(middle)) < 12)
        ][:L],
        2,
        0,
    )
    crop = crops.around(unit, x[unit.ca], [0], 640, rng)
    crop.view = SimpleNamespace(confidence=lambda y: {"close": np.full((640, 640), 0.7), "plddt": np.ones(640)})
    folds = [stretches.read(crop, y) for y in crop.place(x) @ Rotation.random(2, rng).as_matrix()]
    return [option[2:] for option in choice.options(list(choice.kinds(axes.interfaces(unit, folds), [600], rng)))]


def predict(options, scores):
    """Run `choice.Scout` on fixed group scores and return (searched groups, winner)."""
    scout, searched = choice.Scout([SimpleNamespace(chains=[CHAIN])]), []
    searching = lambda group, copies: searched.append(group) or SimpleNamespace(group=group, ranked=list)
    winner = scout.predict(
        options,
        searching,
        lambda new: (new, SimpleNamespace(score=scores[new.group], contacts=np.full(L, 3), plddt=np.ones(L)), None),
    )[0].group
    assert winner == scout.chosen[0][0] and notes.said[-1].startswith(f"Group {winner} ")
    return "".join(searched), winner


@pytest.mark.parametrize("group", ["T", "O", "I", "C12", "C21", "D7"])
def test_the_turns_tell_the_group(group):
    ops, points = groups.rotations(group), groups.normal(np.random.default_rng(0).normal(size=(999, 3)))
    gaps = np.linalg.norm(points @ ops[1:] - points, axis=-1).min(0)
    assert read(ops, points[gaps.argmax()] * 28 / gaps.max())[0] == (group, [1])


def test_the_turns_tell_a_net_but_not_its_size():
    assert read(groups.patch(7), np.array([0, 0, 70 * 7**0.5]))[0] == ("I", [3])


def test_a_screw_tells_a_helix():
    steps = np.outer(sorted(range(-9, 10), key=abs), [0, 0, 1])
    assert read(Rotation.from_rotvec(0.6 * steps).as_matrix(), np.array([46.0, 0, 0]), shifts=9 * steps)[0] == (
        "H",
        [1],
    )


@pytest.mark.parametrize(
    "scores, searched, winner",
    [
        (dict(I=0.75), "I", "I"),
        (dict(I=0.5, H=0.52), "IH", "I"),
        (dict(I=0.4, H=0.65), "IH", "H"),
        (dict(H=0.3), "IH", "H"),
    ],
)
def test_a_likely_rival_is_searched_if_it_may_win(scores, searched, winner):
    assert predict([(0, "I", "I", [1]), (-1, "H", "H", [1]), (-4, "T", "T", [1])], scores) == (
        searched,
        winner,
    ) and faults.count == ("I" not in scores)


@pytest.mark.parametrize(
    "group, copies, score, odds, helix, searched, winner",
    [
        ("I", 1, 0.55, -3, 0.62, "IH", "H"),
        ("I", 1, 0.55, -2, 0.62, "IH", "H"),
        ("I", 1, 0.3, -3, 0.59, "IH", "I"),
        ("I", 1, 0.57, -3, 0.61, "IH", "I"),
        ("I", 1, 0.59, -3, 0.8, "I", "I"),
        ("I", 1, 0.3, -4, 0.8, "I", "I"),
        ("I", 2, 0.3, -3, 0.8, "I", "I"),
        ("D6", 1, 0.3, -3, 0.8, "D6", "D6"),
    ],
)
def test_a_confident_helix_replaces_a_low_scoring_shell(group, copies, score, odds, helix, searched, winner):
    assert predict([(0, group[0], group, [copies]), (odds, "H", "H", [1])], {group: score, "H": helix}) == (
        searched,
        winner,
    )


def test_a_cut_chain_counts_from_its_new_start():
    cut = ends.Cut(SimpleNamespace(chains=[CHAIN], view=lambda pieces, seed: pieces), [(36, 124)])
    assert len(cut.chains[0].name) == 2 * 88 and cut.view([(0, 5)], 0) == [(0, 41)]


@pytest.mark.parametrize(
    "end, folded, bound, cut",
    [("GSKR", 0, 0, True), ("GSKR", 0, 1, False), ("GLKV", 0, 0, False), ("GLKV", 1, 0, True), ("GLKV", 1, 1, False)],
)
@pytest.mark.parametrize("way", [1, -1])
def test_an_end_goes_unless_it_binds_or_may_be_a_domain_that_was_not_folded(end, folded, bound, cut, way):
    part = np.repeat([folded, 2], [80, L])
    own, other = 0.9 * (part[:, None] == part) * (part > 0), np.repeat([0.9 * bound, 0, 0, 0.9], [12, 68, L - 50, 50])
    first, beyond = ends.kept((20 * end + L * "A")[::way], own[::way, ::way], other[::way])
    assert (first, 80 + L - beyond)[::way] == (72 * cut, 0)

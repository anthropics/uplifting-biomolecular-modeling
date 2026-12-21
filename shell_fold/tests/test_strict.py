# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Test strict scoring and the `notes` that it records."""

import numpy as np
import pytest
from test_score import CHAIN, SEQUENCES

from shell_fold import notes, score


def stack(first=CHAIN, others=CHAIN, minor=CHAIN):
    places = [(min(k, 1), 30 * k, k // 12 * 12) for k in range(24)] + [(2, 0, 24)]
    return score.Truth(
        SEQUENCES * 2,
        [(0, first), (0, others), (1, minor)],
        [(c, score.about_z(turn), np.array([0, 0, up])) for c, turn, up in places],
    )


def moved(residues, by):
    return np.concatenate([CHAIN[:residues] + by, CHAIN[residues:]])


@pytest.mark.parametrize(
    "change, words",
    [
        ({}, ""),
        (dict(others=moved(1, np.nan)), ""),
        (dict(others=moved(2, np.nan)), "is missing 46"),
        (dict(minor=moved(10, np.nan)), "is missing 10"),
        (dict(minor=moved(10, [0, 0, 30])), "chains of protein 2"),
        (dict(first=moved(10, [0, 0, -45])), "chains of protein 1"),
        (dict(minor=CHAIN + [0, 0, 2]), "contacts between protein 2"),
        (dict(minor=CHAIN + [0, 0, 9]), "24 of its 25 chains"),
        (dict(others=moved(4, [37, 0, 0])), "overall shape"),
    ],
)
def test_a_correct_prediction_is_strict_or_says_why_not(change, words):
    found = stack().score(stack(**change).chains())
    assert found["correct"] and found["strict"] == (not words) == (not notes.said) and words in " ".join(notes.said)


def test_a_miss_that_meets_paper_bar_is_noted():
    found = stack().score(stack(first=CHAIN - [0, 0, 30], minor=CHAIN + [0, 0, 30]).chains())
    assert found["paper_bar"] and not found["correct"] and "not correct" in notes.said[0]


def test_a_wide_ring_may_be_off_in_size_by_up_to_20_angstrom():
    block = np.mgrid[500:508:4, :20:4, :160:4].reshape(3, -1, 1).transpose(1, 2, 0) + CHAIN[0] - CHAIN[0, 0]
    ring = score.Truth(
        ["G" * 400], [(0, block)], [(0, R, np.zeros(3)) for R in score.about_z(np.arange(160) * 360 / 160)]
    )
    near, far = (ring.score([(e, size * x) for e, x in ring.chains()]) for size in (1.035, 1.045))
    assert near["strict"] and far["correct"] and not far["strict"]


@pytest.mark.parametrize("outward, words", [(-12, "overlap"), (12, "barely touch")])
def test_an_entry_with_a_misplaced_axis_is_noted(outward, words):
    stack(*[CHAIN + [outward, 0, 0]] * 3).score(stack().chains())
    assert words in notes.said[0]

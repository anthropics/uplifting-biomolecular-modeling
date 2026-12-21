# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Test the check for swapped ends on a synthetic cage with a stub model."""

from types import SimpleNamespace

import numpy as np
import pytest

from shell_fold import __main__ as cli, ends, engines, judge, notes, search

CHAIN, END = engines.Chain("G" * 130, np.arange(130), np.full(130, "CA"), np.full(130, "C")), np.arange(125) >= 110
TRUE = 4.0 * np.indices((5, 5, 5)).reshape(3, 125).T + [0, 5, 12]


def predicted(found, refined=0.7):
    """Finish a search whose best result has a swapped end, with a pLDDT of 0.8 at its hinge.

    The true shell has the pLDDT `found` there in the search, and `refined` afterwards.
    """

    def shell(x, sure):
        plddt = np.where(abs(np.arange(125) - 110) < 4, sure if np.allclose(x, TRUE) else 0.8, 0.9)
        rest = dict(score=0.7, link=0.7, engine=0, from_noise=True)
        return SimpleNamespace(unit=s.unit, x=x, plddt=plddt, mark=judge.mark(s.unit, x), **rest)

    s = search.Search([ends.Cut(SimpleNamespace(chains=[CHAIN]), [(5, 130)])], "T", [1])
    s.state.shells = [shell(x, found) for x in (np.where(np.c_[END], s.unit.copies(TRUE)[1], TRUE), TRUE, TRUE)]
    s.explore, s.refine, s.fold = lambda _: s.state.shells, lambda _, __, x: shell(x, refined), lambda best: best
    cli.note_doubts(s, best := s.run(1), 0)
    return best.x


@pytest.mark.parametrize("found, told", [(0.9, 1), (0.8, 1), (0.7, 0)])
def test_a_doubtful_end_is_told(found, told):
    predicted(found)
    assert [note.split(" may ")[0] for note in notes.said] == ["Residues 116 to 130 of protein 1"] * told


@pytest.mark.parametrize("found, refined, mended", [(0.85, 0.85, True), (0.85, 0.7, False), (0.7, 1, False)])
def test_the_more_confident_hinge_wins(found, refined, mended):
    assert np.allclose(predicted(found, refined), TRUE) == mended

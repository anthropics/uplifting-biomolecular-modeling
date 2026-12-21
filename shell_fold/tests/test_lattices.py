# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for guessing or accepting a lattice, with the search stubbed."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from shell_fold import __main__ as cli, engines, groups, library, nets, search


@pytest.fixture
def call(tmp_path, monkeypatch):
    """Return a CLI runner.

    The result's `gaps` maps directions to distance from the nearest chain.
    """
    engine, found = SimpleNamespace(most_tokens=3072, load=lambda _: None), {}

    def run(self, *_):
        x, radius, self.extras = self.rng.uniform(-8, 8, (len(self.unit.ca), 3)), 9 * np.sqrt(60 * self.unit.T), {}
        shell = nets.settle(self, self.refine(None, self.unit, x - x.mean(0) + [0, 0, radius + 1]))
        middles = groups.normal(np.add.reduceat(shell.x, shell.unit.first[:-1]))
        found["gaps"] = (
            lambda directions: radius
            * cKDTree(np.concatenate(shell.unit.copies(middles))).query(groups.normal(directions))[0]
        )
        return shell, shell.x[None]

    def call(lengths, copies, **keys):
        engine.chains = [
            engines.Chain(a * L, np.arange(L), np.full(L, "CA"), np.full(L, "C")) for a, L in zip("GA", lengths)
        ]
        entities = [
            {"sequence": chain.sequence, "copies": n, "msa": chain.sequence[0]}
            for chain, n in zip(engine.chains, copies)
        ]
        for e in entities:
            (tmp_path / e["msa"]).write_text(f">query\n{e['sequence']}\n")
        (tmp_path / "target.json").write_text(json.dumps({"group": "I", "entities": entities} | keys))
        cli.main()
        return json.loads((tmp_path / "result.json").read_text()) | found

    (tmp_path / "openfold3/weights").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sys.argv", "shell_fold target.json --weights . --out . --engines openfold3 --keep-ends".split()
    )
    monkeypatch.setattr(engines, "start", lambda *_: engine)
    refine = lambda self, engine, unit, x: SimpleNamespace(
        unit=unit, x=x, score=0.5, link=0.5, plddt=np.ones(len(x)), from_noise=True
    )
    for name, value in ("run", run), ("refine", refine), ("lattice", None):
        monkeypatch.setattr(search.Search, name, value)
    return call


@pytest.mark.parametrize(
    "lengths, copies, given, T, notes",
    [
        ([60], [2], None, 0, []),
        ([60], [3], None, 3, []),
        ([60, 40], [7, 1], None, 7, []),
        ([60], [9], None, 9, []),
        ([60], [8], None, 9, ["five-fold"]),
        ([60, 40], [3, 1], None, 4, ["T = 4"]),
        ([60, 40], [3, 1], 3, 3, []),
        ([60, 20], [3, 1], None, 3, ["T = 3"]),
        ([60], [3], 0, 0, []),
        ([60, 300], [3, 1], None, 0, ["do not form"]),
        ([60, 300], [3, 1], 4, 4, []),
        ([60, 60], [3, 5], None, 0, ["do not form"]),
        ([60], [12], 0, 0, ["trimers"]),
        ([60, 90], [4, 3], None, 3, ["protein 2"]),
        ([60, 90], [4, 3], 4, 4, []),
        ([60, 90], [3, 4], 4, 4, ["protein 1"]),
        ([90, 60], [1, 4], None, 4, ["protein 2"]),
        ([60], [6], None, 7, ["T = 7", "72 pentamers"]),
        ([60], [6], 7, 7, ["72 pentamers"]),
        ([60], [6], 9, 9, []),
        ([60], [13], None, 13, ["T = 13", "trimers"]),
        ([60, 600], [13, 2], 13, 13, ["with two layers."]),
        ([60], [27], None, 27, ["(3, 3)", "built incorrectly"]),
        ([60], [25], 25, 25, []),
        ([60], [49], None, 49, ["(5, 3)", "different (h, k)", "built incorrectly"]),
        ([60], [49], 49, 49, ["different (h, k)", "built incorrectly"]),
    ],
)
def test_a_doubtful_guess_is_told_and_can_be_overruled(call, lengths, copies, given, T, notes):
    result = call(lengths, copies, **{} if given is None else {"lattice": given})
    assert result.get("lattice", {"T": 0})["T"] == T
    assert all(words in text for words, text in zip(notes, result["notes"], strict=True))


@pytest.mark.parametrize(
    "group, copies, lattice",
    [("I", [1], 0), ("I", [1], 1.0), ("I", [1], 3), ("I", [2, 1], 3), ("I", [1, 3], 4), ("O", [3], 3)],
)
def test_a_lattice_that_is_not_needed_is_ignored_with_a_note(call, group, copies, lattice):
    assert (
        "Ignoring 'lattice'" in call([60] * len(copies), copies, group=group, lattice=lattice)["notes"][0]
        and search.Search.lattice is None
    )


@pytest.mark.parametrize("copies, T, holes", [(3, 4, [5]), (8, 9, [5]), (6, 9, [3, 5]), (9, 12, [3, 5])])
def test_fewer_copies_leave_the_axes_open(call, copies, T, holes):
    gaps, axes = (
        call([60], [copies], lattice=T)["gaps"],
        Rotation.from_matrix(groups.rotations("I")[[-1, 13, 1]]).as_rotvec(),
    )
    assert (gaps(library.places(T)[:, :, 2]) < 8).sum() == copies and np.compress(
        gaps(axes) > 40, [2, 3, 5]
    ).tolist() == holes


@pytest.mark.parametrize("T, limited", [(7, False), (9, True)])
def test_a_single_copy_passes_for_a_penton_only_if_no_other_axis_is_open(T, limited):
    unit = SimpleNamespace(T=T, entities=[0] * 6 + [1])
    assert (
        nets.scarce(SimpleNamespace(unit=unit, extras={1: 1}), SimpleNamespace(unit=unit, kinds=[(6, 1, 6)])) == limited
    )


@pytest.mark.parametrize("T, hand, h, k", [(7, "laevo", 2, 1), (7, "dextro", 1, 2), (4, "laevo", 2, 0)])
def test_the_result_names_its_lattice(call, T, hand, h, k):
    result = call([60], [T], lattice=T, hand=hand)
    assert result["lattice"] == {"T": T, "h": h, "k": k} and result["gaps"](groups.places(h, k)[:, :, 2]).max() < 8
    assert any("'hand' has no effect" in note for note in result["notes"]) == (k == 0)


def test_a_lattice_that_turns_over_is_reported_with_its_new_hand(call, monkeypatch):
    monkeypatch.setattr(nets, "lift", lambda *given, lift=nets.lift: -lift(*given))
    result = call([60], [7])
    assert result["gaps"](groups.places(1, 2)[:, :, 2]).max() < 8 and result["lattice"] == {"T": 7, "h": 1, "k": 2}


@pytest.mark.parametrize("lattice, copies", [(None, [3, 4]), (3, [3]), (4, [4]), (0, [])])
def test_the_library_keeps_to_a_given_lattice(tmp_path, monkeypatch, lattice, copies):
    x, chain = (
        np.random.default_rng(0).normal([0, 0, 130], 5, (40, 4, 3)),
        engines.Chain("G", np.arange(1), np.array(["CA"]), np.array(["C"])),
    )
    np.savez(
        path := tmp_path / "known.npz",
        x @ library.places(3)[:, None].mT,
        group="I",
        sequences=["G" * 40],
        T=3,
        first=[0],
    )
    monkeypatch.setattr(search.Search, "lattice", lattice)
    monkeypatch.setattr(library.Search, "query", lambda *_: np.ones((3, 1, 1)))
    assert [
        len(parts[0]) for *_, parts in library.Search([path], 1, [SimpleNamespace(chains=[chain])], "I", [3], 0).library
    ] == copies

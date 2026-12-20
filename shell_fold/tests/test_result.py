# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests of the score and warnings that the CLI reports for a synthetic prediction."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from shell_fold import __main__ as cli, crops, engines, groups, library, nets, notes, search

CHAINS = [engines.Chain("G" * n, np.arange(n), np.full(n, "CA"), np.full(n, "C")) for n in (300, 60, 200)]


@pytest.mark.parametrize(
    "copies, score, reported",
    [
        ([7, 1], 0.62, 0.5), ([6, 2], 0.55, 0.5), ([12, 11, 1], 0.62, 0.5), ([6, 1, 1], 0.62, 0.5),
        ([7, 2], 0.4, 0.4), ([7], 0.62, 0.62), ([7, 7, 7], 0.62, 0.62), ([3, 3, 1], 0.62, 0.62),
        ([10, 1], 0.62, 0.62), ([7, 7], 0.58, 0.58),
    ],
)
def test_a_choice_among_like_sites_limits_the_score(copies, score, reported, tmp_path, monkeypatch):
    chains, target = CHAINS[: len(copies)], tmp_path / "target.json"
    target.write_text(
        json.dumps(
            {
                "group": "I",
                "entities": [
                    {"sequence": c.sequence, "copies": n, "msa": f"{e}.a3m"}
                    for e, (c, n) in enumerate(zip(chains, copies))
                ],
            }
        )
    )
    for e, c in enumerate(chains):
        (tmp_path / f"{e}.a3m").write_text(f">query\n{c.sequence}\n")
    (tmp_path / "openfold3/weights").mkdir(parents=True)
    unit, last = (
        crops.Unit(chains, np.repeat(range(len(copies)), copies).tolist(), groups.rotations("I")),
        sum(copies) - 1,
    )
    shell = SimpleNamespace(
        unit=unit, score=score, link=0.5, plddt=np.ones(len(unit.ca)), from_noise=True, kinds=[(last, 1, last)]
    )
    monkeypatch.setattr(
        engines, "start", lambda *_: SimpleNamespace(load=lambda _: None, chains=chains, most_tokens=3072)
    )
    monkeypatch.setattr(search.Search, "run", lambda *_: (shell, np.zeros((1, len(unit.ca), 3))))
    monkeypatch.setattr(
        "sys.argv",
        ["", str(target), "--weights", str(tmp_path), "--out", str(tmp_path), "--engines", "openfold3", "--keep-ends"],
    )
    cli.main()
    result = json.loads((tmp_path / "result.json").read_text())
    assert result["score"] == reported and any(f"from {score}" in note for note in result["notes"]) == (
        reported < score
    )
    assert any("did not include" in note for note in result["notes"]) == (copies == [7, 7])


@pytest.mark.parametrize(
    "copies, lacking, limited",
    [([6, 2, 1], {}, False), ([6, 2, 1], {2: 1}, False), ([6, 2, 1], {1: 2}, True), ([6, 1, 1], {1: 1}, True)],
)
def test_only_what_a_known_shell_lacks_is_a_choice(copies, lacking, limited, monkeypatch):
    monkeypatch.setattr(library.Search, "query", lambda *_: (None, np.ones((1, 1)), None))
    s = library.Search([], 1, [SimpleNamespace(chains=CHAINS)], "I", copies, 0)
    s.extras |= lacking
    assert (
        nets.scarce(s, SimpleNamespace(unit=SimpleNamespace(entities=np.repeat(range(3), copies)), kinds=[(8, 1, 8)]))
        == limited
    )


def test_the_warning_names_only_clashing_or_distorted_residues(monkeypatch):
    chain = SimpleNamespace(
        sequence="G" * 60, start=100, residue=np.arange(180) // 3, name=np.tile(["N", "CA", "C"], 60)
    )
    s, x = search.Search([SimpleNamespace(chains=[chain])], "C7", [1]), np.outer(3 + 1.33 * np.arange(180), [1, 0, 0])
    monkeypatch.setattr(cli.tangles, "refolded", lambda *_: None)
    for y in x, np.r_[x[:21, ::-1], x[21:150], x[150] + 0.9 * (x[150:] - x[150])]:
        cli.untangled(s, SimpleNamespace(unit=s.unit), s.unit.copies(y))
    assert [note.split(" have ")[0] for note in notes.said] == ["Residues 101 to 107, 151 to 159 of protein 1"]

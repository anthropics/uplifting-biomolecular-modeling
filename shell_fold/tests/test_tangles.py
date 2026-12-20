# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Test refolding of low-confidence tangled ends on a synthetic ring with a stub model."""

import gzip
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shell_fold import __main__ as cli, ends, engines, notes, rings, search

CHAIN, SPOKE = (
    engines.Chain("G" * 60, np.arange(180) // 3, np.tile(["N", "CA", "C"], 60), np.tile(list("NCC"), 60)),
    np.outer(9 + 1.33 * np.arange(180), [1, 0, 0]) + 1,
)
SHRUNK, BENT = (
    np.r_[SPOKE[21] + 0.9 * (SPOKE[:21] - SPOKE[21]), SPOKE[21:]],
    SPOKE + np.outer(np.arange(180) > 90, [0, 0, 0.1]),
)


@pytest.mark.parametrize(
    "end, rest, afterwards, refolded",
    [(0.3, 0.9, 1, True), (0.3, 0.65, 1, False), (0.65, 0.9, 1, False), (0.3, 0.9, 0, False)],
)
def test_only_an_unsure_tangle_is_refolded(end, rest, afterwards, refolded, tmp_path, monkeypatch):
    def look(self, engine, crop, *_, **__):
        sure = iter([afterwards, 1])
        crop.view = SimpleNamespace(
            denoise=lambda *_: crop.place(np.stack([BENT] * 2)),
            confidence=lambda _: {"plddt": next(sure), "close": np.eye(len(crop.res))},
        )
        return crop

    monkeypatch.chdir(tmp_path)
    (
        Path("openfold3/weights").mkdir(parents=True),
        Path("t.json").write_text(
            '{"group": "C7", "entities": [{"sequence": "%s", "copies": 1, "msa": "t.json"}]}' % CHAIN.sequence
        ),
    )
    monkeypatch.setattr(
        engines, "start", lambda *_: SimpleNamespace(load=lambda _: None, chains=[CHAIN], most_tokens=3072)
    )
    monkeypatch.setattr(rings.Search, "look", look)
    monkeypatch.setattr(
        rings.Search,
        "run",
        lambda s, _: (
            SimpleNamespace(unit=s.unit, score=0.7, link=0.5, plddt=np.repeat([end, rest], [9, 51]), from_noise=True),
            s.unit.copies(SHRUNK),
        ),
    )
    monkeypatch.setattr("sys.argv", "shell_fold t.json --weights . --out . --engines openfold3 --keep-ends".split())
    assert (
        cli.main() == 0
        and "Residues 1 to 7" in (result := Path("result.json").read_text())
        and ("refolded" in result) == refolded
    )
    x = np.loadtxt(gzip.open("assembly.cif.gz"), skiprows=20, usecols=[13, 14, 15])[:180]
    assert np.allclose(x, SPOKE if refolded else SHRUNK, atol=0.3) and np.allclose(x[36:], SHRUNK[36:], atol=1e-3)


def test_an_unsure_tangle_is_refolded_even_if_a_confident_one_stays():
    def look(engine, crop, *_, **__):
        found = {"plddt": 1, "close": np.eye(len(crop.res))}
        crop.view = SimpleNamespace(denoise=lambda *_: crop.place(np.stack([BENT] * 2)), confidence=lambda _: found)
        return crop

    s, x = search.Search([SimpleNamespace(chains=[CHAIN])], "C7", [1]), SHRUNK.copy()
    s.look, x[159:] = look, x[159] + 0.9 * (x[159:] - x[159])
    Y = cli.tangles.refolded(s, SimpleNamespace(unit=s.unit, plddt=np.repeat([0.3, 0.9], [9, 51])), s.unit.copies(x))
    assert np.allclose(Y[0], np.r_[SPOKE[:159], x[159:]], atol=0.3)


def test_a_tangle_in_one_copy_is_told():
    s = search.Search([ends.Cut(SimpleNamespace(chains=[CHAIN]), [(0, 60)])], "C14", [1])
    X = np.r_[s.unit.copies(SPOKE)[:-1], s.unit.copies(SHRUNK)[-1:]]
    cli.untangled(s, SimpleNamespace(unit=s.unit, plddt=np.ones(60)), X)
    assert len(notes.said) == 1 and notes.said[0].startswith("Residues 1 to 7 of protein 1")

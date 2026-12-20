# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests trimming tails and domains with a stub model."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shell_fold import __main__ as cli, ends, engines, library, search
from shell_fold.engines import Chain

L = 120  # Residues per segment of a stub chain.


class Engine:
    """Stub model whose chains are strings with one letter per segment.

    `t` is a tail, `d` a lone domain, `p` forms pairs, `s` binds copies head to tail.
    """

    def __init__(self, *words):
        self.words, sequences = (
            words,
            ["".join(("GSKR" if part == "t" else "GLKV") * (L // 4) for part in word) for word in words],
        )
        self.chains = [
            Chain(s, np.repeat(np.arange(len(s)), 2), np.tile(["CA", "CB"], len(s)), np.full(2 * len(s), "C"))
            for s in sequences
        ]
        self.whole = [{"msa": np.ones((1, len(s)))} for s in sequences]

    def view(self, pieces, seed):
        piece, res, part = map(
            np.array, zip(*((n, r, self.words[e][r // L]) for n, (e, some) in enumerate(pieces) for r in some))
        )
        same, step = (res[:, None] // L == res // L) & (part[:, None] == part), res[:, None] - res
        own, way = same & (part != "t") & (abs(step) < 20), same * step * np.sign(piece[:, None] - piece)
        pairs = (piece[:, None] + piece) % 2 * (0.9 * (way == 25) + 0.35 * (way == -25))
        other = (part == "p") * pairs + (part == "s") * 0.7 * (way == 25) + own * (way > 0)
        p = np.where(piece[:, None] == piece, own, other).clip(0.01, 0.9)
        logp = torch.tensor(np.stack([p, 1 - p], -1)).float().log()
        return SimpleNamespace(recycle=lambda passes: None, distogram=lambda: (logp, [8]))


@pytest.mark.parametrize(
    "words, kept, domains",
    [
        (["s"], [(0, 120)], []),
        (["ts"], [(112, 240)], []),
        (["dst"], [(112, 248)], [(0, 0, 112)]),
        (["ts", "sd"], [(112, 240), (0, 128)], [(1, 128, 240)]),
    ],
)
def test_a_domain_that_goes_is_told_but_no_tail(words, kept, domains):
    gone = []
    assert ends.found([Engine(*words)], 0, gone.extend, "I", 4) == kept and gone == domains


@pytest.mark.parametrize("word, kept", [("dp", (0, 240)), ("pdt", (0, 360)), ("tp", (112, 240)), ("dsp", (112, 360))])
def test_a_domain_stays_if_the_rest_only_pairs_up(word, kept):
    gone = []
    assert ends.found([Engine(word)], 0, gone.extend, "I", 4) == [kept] and len(gone) == ("s" in word)


@pytest.mark.parametrize("group, first", [("T", 0), ("O", 0), ("H", 112), (None, 0)])
def test_a_possible_capsid_keeps_its_domain_if_the_rest_forms_only_dimers(group, first):
    gone = []
    assert ends.found([Engine("dp")], 0, gone.extend, group, 4) == [(first, 240)] and bool(gone) == bool(first)


@pytest.mark.parametrize(
    "word, group, kept",
    [("dst", "C12", (0, 360)), ("ds", "D7", (0, 240)), ("ts", "C12", (112, 240)), ("ds", "O", (112, 240))],
)
def test_a_ring_loses_a_tail_but_no_domain(word, group, kept):
    gone = []
    assert ends.found([Engine(word)], 0, gone.extend, group, 4) == [kept] and bool(gone) == (group == "O")
    assert ["1 to 112" in note for note in ends.notes.said] == [True] * (kept[0] == 0)


@pytest.mark.parametrize(
    "word, group, relatives, both, kept",
    [
        ("dts", "C12", 200, 5, (232, 360)),
        ("pd", "I", 200, 5, (0, 128)),
        ("ds", "C12", 200, 15, (0, 240)),
        ("ds", "C12", 50, 5, (0, 240)),
        ("dsd", "D7", 200, 5, (112, 360)),
        ("dpd", "I", 200, 5, (112, 360)),
    ],
)
def test_a_fused_tag_goes(word, group, relatives, both, kept):
    """MSA rows: `relatives` cover only the first `d` segment, `both` cover the whole chain."""
    engine, tag = Engine("t", word), np.arange(L * len(word)) // L == word.index("d")
    engine.whole[1]["msa"] = np.repeat([tag | ~tag, tag, ~tag], [both, relatives, 300], 0)
    assert ends.found([engine], 0, (gone := []).extend, group, 4)[1] == kept and gone == ends.outside(
        [(0, L), kept], [L, len(tag)]
    )


@pytest.mark.parametrize(
    "word, at, kept",
    [
        ("ds", 0, (105, 240)),
        ("dds", 0, (105, 360)),
        ("sp", 130, (0, 130)),
        ("sp", 120, (0, 240)),
        ("ps", 95, (0, 240)),
        ("pd", 0, (0, 240)),
        ("s", 0, (0, 120)),
    ],
)
def test_a_common_tag_goes_from_an_end_if_the_rest_binds_without_it(word, at, kept):
    (chain,), thioredoxin = (engine := Engine(word)).chains, "DKIIHLT" + "V" * 94 + "LDAN"
    engine.chains = [chain._replace(sequence=chain.sequence[:at] + thioredoxin + chain.sequence[at + 105 :])]
    assert ends.found([engine], 0, (gone := []).extend, "C12", 4) == [kept]
    assert gone == ends.outside([kept], [L * len(word)]) and len(ends.notes.said) == (word in ("dds", "pd"))
    assert ends.untagged("G" * L + thioredoxin + "G" * 9 + "H" * 6, 0, 2 * L) == (0, L)


@pytest.mark.parametrize(
    "word, match, wins, named",
    [
        ("dst", (0, 320), False, ["1 to 112"]),
        ("dpt", (0, 320), False, []),
        ("dst", (40, 320), True, ["1 to 40", "321 to 360"]),
        ("dst", (39, 360), True, []),
    ],
)
def test_the_note_is_of_the_search_that_won(word, match, wins, named, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    sequence = (engine := Engine(word)).chains[0].sequence
    Path("t.json").write_text(
        json.dumps({"group": "T", "entities": [{"sequence": sequence, "copies": 1, "msa": "a.a3m"}]})
    )
    Path("a.a3m").write_text(f">query\n{sequence}\n")
    Path("openfold3/weights").mkdir(parents=True)
    np.savez("known.npz", np.zeros((1, 9, 4, 3)), group="T", sequences=["G" * 9], T=0, first=[0])
    made = lambda s: (
        SimpleNamespace(unit=s.whole, score=0.5, link=0.5, plddt=np.ones(len(s.whole.ca)), from_noise=True),
        np.zeros((1, len(s.whole.residue), 3)),
    )
    monkeypatch.setattr(
        engines,
        "start",
        lambda *_: SimpleNamespace(
            load=lambda _: None, chains=engine.chains, view=engine.view, whole=engine.whole, most_tokens=3072
        ),
    )
    monkeypatch.setattr(search.Search, "run", lambda s, rounds: made(s))
    monkeypatch.setattr(library, "worth", lambda _: 0.6 if wins else 0.4)
    for name, step in dict(
        query=lambda *_: (sequence, np.ones((1, 1)), None),
        ordered=lambda *_: match,
        race=lambda _: SimpleNamespace(code="known"),
        finish=lambda s, _: (s, *made(s)),
    ).items():
        monkeypatch.setattr(library.Search, name, step)
    monkeypatch.setattr(
        "sys.argv", "shell_fold t.json --weights . --out . --engines openfold3 --library known.npz".split()
    )
    assert cli.main() == 0 and re.findall(r"(\d+ to \d+) of protein 1", Path("result.json").read_text()) == named


@pytest.mark.parametrize(
    "word, copies, match, printed, warned",
    [
        ("s", 3, 0, [], []),
        ("ts", 1, 0, ["1 to 112"], []),
        ("tst", 3, 0, ["249 to 360"], [("1 to 112", "arm")]),
        ("ds", 3, 0, [], [("1 to 112", "domain")]),
        ("ts", 3, 24, ["1 to 24"], []),
        ("ts", 3, 25, [], [("1 to 25", "arm")]),
    ],
)
def test_every_cut_is_printed_and_a_lattices_start_is_a_warning(
    word, copies, match, printed, warned, tmp_path, capsys, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    sequence = (engine := Engine(word)).chains[0].sequence
    Path("t.json").write_text(
        json.dumps({"group": "I", "entities": [{"sequence": sequence, "copies": copies, "msa": "a.a3m"}]})
    )
    Path("a.a3m").write_text(f">query\n{sequence}\n")
    Path("openfold3/weights").mkdir(parents=True)
    np.savez("known.npz")
    made = lambda s, *_: (
        SimpleNamespace(
            unit=s.whole,
            x=(x := np.ones((len(s.whole.residue), 3))),
            score=0.5,
            link=0.5,
            plddt=np.ones(len(s.whole.ca)),
            from_noise=True,
        ),
        x[None],
    )
    monkeypatch.setattr(
        engines,
        "start",
        lambda *_: SimpleNamespace(
            load=lambda _: None, chains=engine.chains, view=engine.view, whole=engine.whole, most_tokens=3072
        ),
    )
    monkeypatch.setattr(search.Search, "run", made)
    monkeypatch.setattr(library.Search, "__init__", search.Search.__init__)
    monkeypatch.setattr(
        library,
        "predict",
        lambda *_: (s := library.Search([ends.Cut(engine, [(match, 240)])], "I", [copies]), *made(s)),
    )
    monkeypatch.setattr(
        "sys.argv",
        "shell_fold t.json --weights . --out . --engines openfold3".split() + ["--library", "known.npz"] * (match > 0),
    )
    assert cli.main() == 0 and re.findall(r"(?m)^Residues (\d+ to \d+)", capsys.readouterr().err) == printed
    assert re.findall(r"(\d+ to \d+) of[^.]*(arm|domain)", Path("result.json").read_text()) == warned
    monkeypatch.setattr("sys.stderr", SimpleNamespace(write=lambda _: Path("no terminal").read_text()))
    assert cli.main() == 0

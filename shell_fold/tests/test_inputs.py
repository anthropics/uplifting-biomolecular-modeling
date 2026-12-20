# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for reading and checking target files and command-line options."""

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shell_fold import __main__, axes, crops, engines, inputs, library, notes, score, search, stretches

TOP, HELIX = Path(inputs.__file__).parent, dict(twist=22.03, rise=1.41, order=1, dyad=False)
CHAIN = engines.Chain("G" * 40, np.arange(40), np.full(40, "CA"), np.full(40, "C"))
MODEL = SimpleNamespace(chains=[CHAIN], most_tokens=3072, load=lambda entities: None)


@pytest.fixture
def exits(tmp_path, monkeypatch):
    """Return a runner that gives a command's exit code."""

    def run(module, given, arguments):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["", "target.json", *arguments.split()])
        Path("target.json").write_text(given), Path("a").touch()
        for name in engines.NAMES:
            Path(name, "weights").mkdir(parents=True)
        return pytest.raises(SystemExit, module.main).value.code

    return run


def text(group, *proteins, **more):
    usual = {"sequence": "MKVL", "msa": "a"} | ({"copies": 1} if group else {})
    return json.dumps({"entities": [usual | e for e in proteins or [{}]]} | ({"group": group} if group else {}) | more)


@pytest.mark.parametrize(
    "given",
    [
        (TOP / "example/target.json").read_text(),
        text("H", helix=HELIX | dict(rise=-1, order=2.0)),
        text(None),
        text("C010", {}, dict(sequence="GS", copies=10)),
    ],
)
def test_a_sound_target_stays_as_it_is(given):
    assert inputs.read(given) == json.loads(given) and not notes.said


@pytest.mark.parametrize(
    "given, word",
    [
        (text("I", entities=[]), "a list"),
        (text("I", hand="d"), "laevo"),
        (text(None, dict(copies=3)), "both"),
        (text("H", helix={}), "twist"),
        *(
            (text("H", helix=HELIX | odd), "in helix")
            for odd in (dict(order=2.5), dict(rise=0), dict(twist=np.nan), dict(dyad="false"))
        ),
        (text("C1"), "no symmetry"),
        (text("C01"), "no symmetry"),
        *((text(group), "group must") for group in ("H6", "C0", "T3")),
        *((text("I", dict(copies=n)), "integer") for n in (0, 1.5, True)),
        *((given, "cannot use") for given in (text("I", dict(hand="dextro")), text("I", Lattice=7), text("H", rise=1))),
        (text("I", handedness="dextro"), "cannot use"),
        (text("C12", helix=HELIX), "requires group H"),
        (text(None, helix=HELIX | dict(rise=0)), "in helix"),
        *((text("I", dict(copies=4), lattice=T), "does not fit") for T in (3, 7, [2, 0])),
        (text("I", {}, dict(sequence="GASP", copies=3), lattice=7), "listed first"),
        *((text(group, lattice=7), "requires group I") for group in ("I", None)),
    ],
)
def test_a_malformed_target_is_refused(given, word, exits, capsys):
    assert exits(__main__, given, "--weights . --out out") and word in capsys.readouterr().err


@pytest.mark.parametrize(
    "given, used, key",
    [
        (text("I", dict(copies=1.0), name="x"), text("I"), "name"),
        ('{"group": "O", ' + text("I")[1:], text("I"), "group"),
    ],
)
def test_a_key_that_cannot_be_used_is_ignored_with_a_note(given, used, key, exits, monkeypatch):
    assert json.loads(json.dumps(inputs.read(given)), parse_float=str) == json.loads(used) and [
        repr(key) in note for note in notes.said
    ] == [True]
    monkeypatch.setattr(score, "entry", lambda path, sequences, assembly, helix: sys.exit([helix]))
    assert exits(score, given, "model entry") == [False]


@pytest.mark.parametrize(
    "option, word", [("--rounds 0", "or more"), ("--seed -1", "or more"), ("--library a --library b", "last --library")]
)
def test_an_odd_option_is_refused(option, word, exits, capsys):
    assert exits(__main__, text("I"), f"--weights . --out out {option}") and word in capsys.readouterr().err


def test_an_option_that_cannot_be_used_is_noted(exits, monkeypatch):
    monkeypatch.setattr(engines, "Later", lambda *_: MODEL)
    monkeypatch.setattr(__main__, "Search", type("Search", (search.Search,), {"run": lambda *_: (None, None)}))
    monkeypatch.setattr(inputs, "unmet", lambda *given, unmet=inputs.unmet: sys.exit(unmet(*given)))
    exits(__main__, text("I"), "--weights . --out out --keep-ends --compact")
    assert re.findall(r"--(\w+)", str(notes.said)) == ["compact"]


@pytest.mark.parametrize(
    "given, meant",
    [
        (text("I", {}, dict(sequence="GS"), dict(copies=2, msa="b")), text("I", dict(copies=3), dict(sequence="GS"))),
        (text(None, {}, {}), text(None)),
        (text(None, helix=HELIX), text("H", helix=HELIX)),
    ],
)
def test_a_target_is_read_as_it_is_meant_also_by_the_scorer(given, meant, exits, monkeypatch):
    monkeypatch.setattr(score, "entry", lambda path, sequences, assembly, helix: sys.exit([len(sequences), helix]))
    assert inputs.read(given) == json.loads(meant) and exits(score, given, "model entry") == [
        meant.count("msa"),
        "helix" in meant,
    ]


@pytest.mark.parametrize(
    "given, word",
    [
        (text("I", dict(copies=180)), "divide"),
        (text("I", {}, {}), "merged"),
        (text("I", {}, dict(sequence="KVLA")), "overlap"),
        (text("H"), "guessed"),
    ],
)
def test_a_doubtful_target_is_noted(given, word):
    assert inputs.read(given) and [word in note for note in notes.said] == [True]


@pytest.mark.parametrize("T", [0, 7])
def test_a_known_shell_that_keeps_its_own_hand_is_noted(T, tmp_path, monkeypatch):
    np.savez(path := tmp_path / "known.npz", group="I", T=T)
    monkeypatch.setattr(library, "known", lambda *_: [])
    monkeypatch.setattr(library, "worth", lambda _: 1)
    for name, step in dict(
        query=lambda *_: np.ones((3, 1, 1)), race=lambda _: SimpleNamespace(code="known"), finish=lambda self, _: self
    ).items():
        monkeypatch.setattr(library.Search, name, step)
    inputs.unmet({"hand": "dextro"}, library.predict(None, [path], False, -1, [MODEL], "I", [7], 0))
    assert len(notes.said) == (T == 0)


@pytest.mark.parametrize("copies, handed", [(1, False), (3, False), (4, False), (6, True), (7, True), (12, True)])
def test_a_hand_counts_only_where_the_lattice_has_one(copies, handed, monkeypatch):
    monkeypatch.setattr(library.Search, "query", lambda *_: np.ones((3, 1, 1)))
    monkeypatch.setattr(library, "known", lambda paths, group, count, hand, *_: [(hand, False, [], [])])
    inputs.unmet({"hand": "dextro"}, s := library.Search([], -1, [MODEL], "I", [copies], 0))
    assert (not notes.said) == handed == (s.library[0][0] == -1)


@pytest.mark.parametrize("apart", [500, 0])
def test_folds_without_an_interface_give_a_plain_error(apart):
    unit, rng = crops.Unit([CHAIN], [0], np.eye(3)[None]), np.random.default_rng(0)
    crop, x = stretches.cut(unit, 80, 2, rng), rng.normal(0, 5, (40, 3))
    crop.view = SimpleNamespace(confidence=lambda y: {"close": np.ones((80, 80))})
    pytest.raises(RuntimeError, axes.interfaces, unit, [stretches.read(crop, np.r_[x, x + apart])]).match("interface")

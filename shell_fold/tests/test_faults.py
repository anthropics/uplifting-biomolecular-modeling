# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests of the command line, mainly its error handling, using stub models instead of real weights or a GPU."""

import fcntl
import functools
import json
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shell_fold import choice, ends, engines, faults, library, notes, ripen, sampler, search

L = 27
TRUE = 4.0 * np.indices((3, 3, 3)).reshape(3, L).T + [0, 5, 12]
FULL = torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 9.00 GiB.")
SPOILT = ["CUDA error: out of memory", "CUDA driver error: invalid argument", "Triton Error [CUDA]: invalid argument"]


class Engine:
    most_tokens, chains = 3072, [engines.Chain("G" * L, np.arange(L), np.full(L, "CA"), np.full(L, "C"))]

    def __init__(self, folder):
        Path(folder, "w").read_bytes()

    def load(self, entities):
        pass


def look(self, engine, crop, *_):
    y, found = crop.place(TRUE), {"plddt": np.ones(len(crop.res)), "close": np.ones((len(crop.res),) * 2)}
    crop.trust, crop.view = crop.depth, SimpleNamespace(denoise=lambda *_: np.stack([y, y]), confidence=lambda _: found)
    return crop


def fails(error):
    def step(*_):
        raise error

    return step


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(os, "_exit", sys.exit)
    monkeypatch.delitem(sys.modules, "shell_fold.__main__", raising=False)
    monkeypatch.setattr(search.Search, "look", look)
    monkeypatch.setattr(search.Search, "worth", lambda s, shell: shell.score)
    monkeypatch.setattr("shell_fold.judge.weakest", lambda *_: 0.8)  # The stub assembly is only weakly connected.
    monkeypatch.setattr(ends, "found", lambda *_: [(0, L)])
    monkeypatch.setattr(sampler, "levels", lambda *_, **__: np.array([30.0, 1.0]))
    for name in engines.NAMES:
        monkeypatch.setitem(sys.modules, f"shell_fold.engines.{name}", SimpleNamespace(Engine=Engine))
        os.mkdir(name)
        Path(name, "w").touch()
    Path("a.a3m").write_text(f">query\n{'G' * L}\n")
    Path("t.json").write_text(
        json.dumps({"group": "T", "entities": [{"sequence": "G" * L, "copies": 1, "msa": "a.a3m"}]})
    )

    def run(flags="", step=lambda s: s.engines[1].chains):
        monkeypatch.setattr(engines, "start", functools.cache(engines.start.__wrapped__))
        monkeypatch.setattr(
            search.Search, "round", lambda s, engine: (s.attempt(step, s), s.keep(engine, TRUE, "alone"))
        )
        monkeypatch.setattr(sys, "argv", f"shell_fold t.json --weights . --out . --rounds 1 {flags}".split())
        with pytest.raises(SystemExit) as stop:
            runpy.run_module("shell_fold", run_name="__main__")
        assert os.path.exists("result.json") == os.path.exists("assembly.cif.gz")
        return stop.value.code, json.loads(Path("result.json").read_text()) if os.path.exists("result.json") else None

    return run


def told(result, words):
    return any(words in note for note in result["notes"])


@pytest.mark.parametrize("error", [*map(RuntimeError, SPOILT)])
def test_a_gpu_error_ends_the_run_even_inside_another_error(error, run):
    (outer := RuntimeError()).__context__ = error
    assert run(step=fails(error)) == run(step=fails(outer)) == (1, None)


@pytest.mark.parametrize("error", [FULL, np.linalg.LinAlgError("SVD did not converge")])
def test_another_failed_step_is_told(error, run, capsys):
    code, result = run(step=fails(error))
    assert code == 3 and result["failed_steps"] == 1 and told(result, "A step failed")
    assert str(error) in capsys.readouterr().err


@pytest.mark.parametrize("error, end", [(RuntimeError(SPOILT[0]), (1, None)), (KeyError(), (3, 1))])
def test_the_library_is_no_exception(error, end, run, monkeypatch):
    np.savez("known.npz", np.zeros((1, L, 4, 3)), group="T", sequences=["G" * L], T=0, first=[0])
    monkeypatch.setattr(library.Search, "query", fails(error))
    code, result = run("--library known.npz")
    assert (code, result and result["failed_steps"]) == end


def test_progress_is_printed_but_is_not_a_note(run, capsys):
    result, printed = run()[1], capsys.readouterr().err
    assert (
        "Search round 1" in printed
        and printed.endswith(f"assembly.cif.gz (score {result['score']:.3f})\n")
        and not result["notes"]
    )


@pytest.mark.parametrize("link", [0.45, 0.55])
def test_a_high_score_that_hides_a_weak_interface_is_told(link, run, monkeypatch):
    monkeypatch.setattr("shell_fold.judge.weakest", lambda *_: link)
    code, result = run()
    assert code == 0 and result["score"] > 0.6 and told(result, "despite its score") == (link < 0.5)


def test_a_known_shell_that_wins_is_named(run, monkeypatch):
    np.savez("known", group="O")
    monkeypatch.setattr(library.Search, "query", lambda *_: np.ones((3, 1, 1)))
    monkeypatch.setattr(
        library.Search,
        "proposals",
        lambda s: [SimpleNamespace(unit=s.unit, ca=TRUE, template=None, like=1.5, code="0XXX", moved=0, shells=[])],
    )
    code, result = run("--library known.npz")
    assert (code, result["template"]) == (0, "0XXX")


def test_without_a_group_the_chosen_one_is_folded_and_the_library_is_refused(run, monkeypatch, capsys):
    monkeypatch.setattr(choice.Scout, "choose", lambda _: [(0, "T", "T", [1])])
    Path("t.json").write_text(json.dumps({"entities": [{"sequence": "G" * L, "msa": "a.a3m"}]}))
    assert run()[1]["symmetries"] == [{"group": "T", "copies": [1]}]
    assert run("--library a") == (2, None) and "requires group" in capsys.readouterr().err


def test_the_first_model_stands_in_for_a_second_that_cannot_start(run, capsys):
    os.remove("esmfold2/w")
    assert run() == (2, None) and "no weights for esmfold2" in capsys.readouterr().err
    Path("esmfold2/other").touch()
    code, result = run()
    assert (
        (code, result["failed_steps"]) == (3, 1)
        and told(result, "esmfold2 could not start")
        and "FileNotFoundError" in capsys.readouterr().err
    )


def test_a_failed_start_ends_the_run_if_it_is_the_first_or_a_gpu_error_but_not_if_the_pool_was_full(run):
    os.rename("esmfold2/w", "esmfold2/other")
    assert pytest.raises(FileNotFoundError, run, "--engines esmfold2 openfold3").match(
        "esmfold2"
    ) and not os.path.exists("result.json")
    sys.modules["shell_fold.engines.esmfold2"].Engine = fails(RuntimeError(SPOILT[0]))
    assert run() == (1, None)
    sys.modules["shell_fold.engines.esmfold2"].Engine = fails(FULL)
    code, result = run()
    assert code == 3 and told(result, "is used instead")


@pytest.mark.parametrize("alike", [0, 1])
def test_a_last_fold_that_is_not_from_noise_is_told(alike, run, monkeypatch):
    monkeypatch.setattr(search.Search, "alike", lambda *_: alike)
    code, result = run()
    assert code == 0 and result["from_noise"] == alike != told(result, "could not reproduce")


@pytest.mark.parametrize(
    "X, error", [(np.full((12, L, 3), np.inf), FloatingPointError), (np.zeros((12, L, 2)), TypeError)]
)
def test_no_assembly_is_left_that_is_not_finite_or_not_whole(X, error, run, monkeypatch):
    monkeypatch.setattr(sampler, "release", lambda *_: X)
    with pytest.raises(error):
        run()
    assert not os.path.exists("assembly.cif.gz")


@pytest.mark.filterwarnings("ignore:invalid value")
@pytest.mark.parametrize("at, value", [(0, np.nan), (0, np.inf), (-1, np.nan)])
@pytest.mark.parametrize(
    "read",
    [
        lambda v: engines.View.confidence(v, TRUE),
        lambda v: search.near(v, 8),
        lambda v: ripen.ripen([v.engine], 0, np.random.default_rng(0)),
    ],
)
def test_a_number_that_is_not_finite_counts_unless_it_is_padding(at, value, read):
    (out := torch.zeros(4 * L, 4 * L, 2))[at, at] = value
    view = lambda pieces, seed: SimpleNamespace(
        engine=engine, tokens=L * len(pieces), A=L, feats=0, out=0, state={}, recycle=id, distogram=lambda: (out, [8])
    )
    engine = SimpleNamespace(chains=Engine.chains, view=view, confidence=lambda *_, x: {"close": out[..., 0]})
    read(view([0], 0))
    assert bool(faults.count) == bool(notes.said) == (at == 0)


def test_no_older_result_is_lost_to_a_later_call_or_to_one_beside_it(run, monkeypatch):
    # Replacing a file fails unless `result.lock` is held.
    monkeypatch.setattr(Path, "replace", lambda old, new: os.stat("result.lock") and os.replace(old, new))
    beside = lambda s: [Path(name).write_text("other") for name in ("result.json", "assembly.cif.gz")]
    assert run()[0] == run(step=beside)[0] == 0 and run("--seed -1") == (2, None)
    assert [path.read_text() == "other" for path in sorted(Path().glob("result.json*"))] == [
        False,
        True,
        False,
    ] and len(list(Path().glob("assembly*"))) == 3


def test_a_run_waits_for_another_that_is_writing_but_not_forever(run, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: Path("result.json").write_text("other"))
    assert run(step=lambda s: Path("result.lock").touch())[0] == 0
    assert Path("result.json.old").read_text() == "other" and not Path("result.lock").exists()


def test_a_run_leaves_the_files_of_a_paused_one_alone(run, monkeypatch):
    monkeypatch.setattr("time.sleep", lambda _: None)
    with open("result.lock", "x") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        Path("result.json").write_text('"other"'), Path("assembly.cif.gz").touch()
        assert run() == (0, "other") and Path("result.lock").exists()
    [own] = Path().glob("*-result.json")
    assert Path(own.name.replace("result.json", "assembly.cif.gz")).exists()


def test_the_models_get_no_repeated_row_or_null_byte(run, monkeypatch):
    Path("a.a3m").write_text("\0" + (kept := "#2\t1\n>101\nGG\n>a\nG-\n>b\nGk-\n") + ">101\nG\nG\n>c\nGk-\n\0\n")
    monkeypatch.setattr(Engine, "load", lambda _, entities: sys.exit(entities[0][1]))
    assert run()[0] == kept

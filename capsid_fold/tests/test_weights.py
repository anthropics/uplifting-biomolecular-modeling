# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for checkpoint verification."""

import hashlib
import os
import runpy
import sys

import pytest

import fold
from test_fold import argv  # noqa: F401  # pytest fixture.


@pytest.mark.parametrize("target", ["pinned", "other"])
def test_only_the_pinned_checkpoint_gets_no_warning(target, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "stock").mkdir()
    fold.write_json(
        tmp_path / "stock" / "PINS.json", dict(weights=dict(file="a.pt", sha256=hashlib.sha256(b"1").hexdigest()))
    )
    (tmp_path / "pinned").write_text("1")
    (tmp_path / "other").write_text("2")
    os.symlink(target, "a.pt")
    fold.check_checkpoint("a.pt", tmp_path)
    assert ("WARNING" in capsys.readouterr().err) == (target != "pinned")


def test_openbind0_gets_a_hashed_checkpoint_and_no_settings_from_beside_it(argv, tmp_path, monkeypatch, capsys):
    (tmp_path / "runner.yml").touch()
    monkeypatch.setenv("OPENFOLD_CACHE", str(tmp_path))
    _, env = fold.prepare(fold.parse_args(argv("openbind0")))
    assert not os.listdir(env["OPENFOLD_CACHE"]) and "SHA-256" in capsys.readouterr().err
    assert env["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] == "1"


@pytest.mark.parametrize("line", ["[kit] WARNING of weights", "WARNING: from run.sh", "falling back", "Falling back"])
def test_a_kits_warning_reaches_the_terminal(line, tmp_path, capsys):
    routine = "WARNING:library:a message\nfalling back (fallback:c:64x64)"
    fold.run_model(["echo", f"{line}\n{routine}"], dict(os.environ), tmp_path)
    assert capsys.readouterr().out == line + "\n"


@pytest.mark.parametrize("command", ["fold_fast.py", "shells/fold_shell.py", "shells/find_sites.py --method patch"])
def test_the_other_openfold_scripts_check_their_checkpoint(command, argv, monkeypatch):
    monkeypatch.setattr(sys, "argv", command.split() + argv("openfold3")[2:])
    monkeypatch.syspath_prepend((script := fold.HERE / sys.argv[0]).parent)
    monkeypatch.setattr(fold, "check_checkpoint", lambda path, kit: sys.exit(f"{path} against {kit.name}"))
    with pytest.raises(SystemExit, match="weights.pt against openfold3$"):
        runpy.run_path(str(script), run_name="__main__")

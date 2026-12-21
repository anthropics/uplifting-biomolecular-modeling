# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Check the models' inputs. Needs both kits, but no weights or GPU."""

from types import SimpleNamespace

import numpy as np
import pytest

from shell_fold import inputs
from shell_fold.engines import esmfold2, openfold3
from shell_fold.third_party.openfold3.model import GAP

ALL = "ACDEFGHIKLMNPQRSTVWY"
ENTITIES = [(ALL, f">query\n{ALL}\n>far\n{ALL[::-1]}\n>near\n{ALL[:5]}-a{ALL[6:]}\n"), ("GSHMKV", ">query\nGSHMKV\n")]
PIECES = [(0, np.arange(20)), (0, np.r_[2:7, 11:15]), (1, np.arange(6))]


@pytest.mark.parametrize("model", [openfold3, esmfold2])
def test_a_doubtful_alignment_is_told_and_a_ragged_one_is_refused(model, capsys):
    assert np.flatnonzero(model.alignment(*ENTITIES[0], 1)["has_deletion"][-1]).tolist() == [6]
    assert not capsys.readouterr().err
    model.alignment(ALL, f">query\nG{ALL[1:]}\n", 2)
    assert "Protein 2's alignment begins" in capsys.readouterr().err
    with pytest.raises(ValueError, match="^Protein 2"):
        model.Engine.load(SimpleNamespace(), [ENTITIES[0], ("GSH", ">query\nGSH\n>short\nGS\n")])


def test_indents_and_byte_order_marks_are_ignored(tmp_path):
    text, path = ENTITIES[0][1], tmp_path / "protein.a3m"
    path.write_text(text.replace("\n", "\n \t").replace(">", "\ufeff>"), "utf-8")
    assert inputs.alignment(path) == text.strip()


def test_an_unpinned_weights_file_is_told(tmp_path, capsys, monkeypatch):
    monkeypatch.setitem(esmfold2.PINS, "biohub/model", {"snapshot_commit": "0", "files": {}})
    (folder := tmp_path / "hub/models--biohub--model/snapshots/0").mkdir(parents=True)
    for name, warnings in ("README.md", 0), ("model.safetensors", 1):
        (folder / name).touch()
        esmfold2.snapshot(tmp_path, "model")
        assert capsys.readouterr().err.count("Loading them anyway") == warnings


def test_other_weights_are_told_and_other_data_is_refused(tmp_path, capsys):
    for name, pin in esmfold2.PINS.items():
        folder = tmp_path / f"hub/models--{name.replace('/', '--')}/snapshots/{pin['snapshot_commit']}"
        folder.mkdir(parents=True)
        (folder / "ccd.pkl").touch()
    assert pytest.raises(ValueError, esmfold2.Engine, tmp_path).match("ccd.pkl does not match")
    assert capsys.readouterr().err.count("Loading them anyway") == 2


def test_both_models_order_atoms_alike():
    openfold3.Engine.load(engine := SimpleNamespace(), ENTITIES)
    tables, chain = esmfold2.constants, engine.chains[0]
    for k, letter in enumerate(ALL):
        assert [*chain.name[chain.residue == k]] == [*tables.PROTEIN_HEAVY_ATOMS[tables.PROTEIN_1TO3[letter]]]


def test_a_crop_keeps_its_gaps_and_gives_copies_the_same_rows():
    openfold3.Engine.load(engine := SimpleNamespace(), ENTITIES)
    view = openfold3.View(engine, PIECES, 0)
    assert (view.tokens, view.N) == (35, 384)
    assert view.feats["residue_index"][20:29].diff().tolist() == np.diff(PIECES[1][1]).tolist()
    rows, mask = view.rows(GAP)
    assert (rows["msa"][:, PIECES[1][1]] == rows["msa"][:, 20:29]).all() and mask.sum() == 4 * 35
    view.narrow(2)
    rows, mask = view.rows(GAP)
    assert (rows["msa"] != rows["msa"][0])[:3, :20].sum() == 1 and mask.sum() == 3 * 35

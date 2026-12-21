# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests of the capsid scorer."""

import itertools
import json
import runpy
from pathlib import Path

import numpy as np
import pytest

import geometry

gemmi = pytest.importorskip("gemmi")
for module in ("scipy", "Bio"):
    pytest.importorskip(module)

ROOT = Path(__file__).resolve().parents[1]
ENTRY = str(ROOT / "score" / "1LP3_minimal.cif")
scorer = runpy.run_path(str(ROOT / "score" / "score_shell.py"))


def turn(degrees):
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def trace(sequence, ca):
    return scorer["Chain"](sequence, ca, range(len(ca)), ["CA"] * len(ca))


def ring(move=lambda sequence, ca: ca):
    """Build six rotated units, each with three chains."""
    block = 3.0 * np.random.default_rng(0).permutation(np.indices((3, 3, 3)).reshape(3, -1).T)
    unit = [("A" * 27, block + [30, 0, 0]), ("A" * 27, block + [40, 0, 0]), ("G" * 27, block + [30, 0, 10])]
    return [trace(sequence, move(sequence, ca @ turn(60 * i))) for i in range(6) for sequence, ca in unit]


def score(predicted):
    return scorer["score"](*scorer["pair_chains"](predicted, ring()))


@pytest.fixture(scope="module")
def capsid(tmp_path_factory):
    """Write the entry's capsid, rotated, shifted and 1% too large."""
    structure, path = gemmi.read_structure(ENTRY), str(tmp_path_factory.mktemp("prediction") / "capsid.cif")
    structure.transform_to_assembly("1", gemmi.HowToNameCopiedChain.Short)
    structure[0].transform_pos_and_adp(gemmi.Transform(gemmi.Mat33((1.01 * turn(25)).tolist()), gemmi.Vec3(7, 0, 0)))
    structure.make_mmcif_document().write_file(path)
    return path


def test_a_whole_capsid(capsid, tmp_path):
    scorer["main"]([capsid, "--entry", ENTRY, "--out", str(out := tmp_path / "new" / "scores.json")])
    scores = json.loads(out.read_text())
    assert (scores["rmsd"], scores["tm_score"]) == pytest.approx((1.0987, 0.9991), abs=1e-4)
    assert [scores[key] for key in ("residues", "interfaces", "acceptable", "clashing_chains", "flagged_chains")] == [
        31140,
        210,
        210,
        0,
        0,
    ]


def test_similar_residues_are_paired_before_chance_matches():
    assert scorer["align"]("WCHULIVLIVKRWCH", "WCHUIVLIVLRKWCH")[0].tolist() == list(range(15))


def test_a_variant_that_lacks_residues_against_an_entry_without_its_first(capsid, tmp_path, capsys):
    structure = gemmi.read_structure(capsid)
    for chain in structure[0]:
        chain[368].name = "ALA"
        del chain[419:]
    structure.make_mmcif_document().write_file(str(tmp_path / "variant.cif"))
    scorer["main"](
        [str(tmp_path / "variant.cif"), "--entry", ENTRY, "--skip-first", "11", "--out", str(tmp_path / "scores.json")]
    )
    scores = json.loads((tmp_path / "scores.json").read_text())
    assert scores["scaled_rmsd"] < 0.01 and scores["tm_score"] == pytest.approx(408 / 508, abs=1e-3)
    assert f"over {60 * 408} of {60 * 508} residues" in capsys.readouterr().out


def test_residues_that_the_entry_lacks_count_for_clashes_and_breaks_but_not_for_the_rmsd(capsid, tmp_path, capsys):
    structure = gemmi.read_structure(capsid)
    for chain, i in itertools.product(structure[0], range(120)):
        added = chain.add_residue(chain[0].clone())
        added.seqid.num = added.label_seq = 1000 + i
        for atom in added:
            atom.pos = gemmi.Position(200 + 10 * i, 0, 0)
    structure.make_mmcif_document().write_file(str(tmp_path / "tail.cif"))
    scorer["main"]([str(tmp_path / "tail.cif"), "--entry", ENTRY])
    out, err = capsys.readouterr()
    assert (
        "RMSD 1.10 A" in out
        and "identity 81.2%" in out
        and "60 by the 2 A test, 60 by the 1.1 A test" in out
        and "chains are broken" in err
    )


@pytest.mark.parametrize("shift", [0, -7])
def test_an_entry_that_does_not_fit_its_operators_gets_a_warning(capsid, shift, tmp_path, capsys):
    document = gemmi.cif.read(ENTRY)
    for i, x in enumerate(column := document[0].find_values("_atom_site.Cartn_x")):
        column[i] = f"{float(x) + shift:.3f}"
    document.write_file(str(tmp_path / "entry.cif"))
    scorer["main"]([capsid, "--entry", str(tmp_path / "entry.cif")])
    assert ("PDB entry clash" in capsys.readouterr().err) == bool(shift)


@pytest.mark.parametrize("every, warned", [(25, False), (15, True)])
def test_chains_with_over_a_tenth_of_their_steps_broken_get_a_warning(capsid, every, warned, tmp_path, capsys):
    structure = gemmi.read_structure(capsid)
    for residue in (residue for chain in structure[0] for residue in chain[1::every]):
        residue["CA"][0].pos += gemmi.Position(10, 0, 0)
    structure.make_mmcif_document().write_file(str(tmp_path / "broken.cif"))
    scorer["main"]([str(tmp_path / "broken.cif"), "--entry", ENTRY])
    assert ("chains are broken" in capsys.readouterr().err) == warned


def test_a_structure_is_not_overwritten(capsid, tmp_path):
    (out := tmp_path / "chosen.cif").write_text("atoms")
    with pytest.raises(SystemExit, match="2"):
        scorer["main"]([capsid, "--entry", ENTRY, "--out", str(out)])
    assert out.read_text() == "atoms"


def test_the_order_of_the_chains_and_a_rigid_motion_do_not_matter():
    scores = score(ring(lambda _, ca: ca[:, [1, 2, 0]] @ turn(25) + 7)[::-1])
    assert (scores["rmsd"], scores["tm_score"]) == pytest.approx((0, 1), abs=1e-6)
    assert scores["interfaces"] == scores["acceptable"] == 12


def test_a_perfect_interface_has_a_dockq_of_1():
    assert scorer["interface_scores"](ring(), ring()) == pytest.approx([1] * 12)


def test_a_mirror_image_is_wrong():
    assert score(ring(lambda _, ca: ca * [1, 1, -1]))["rmsd"] > 3


def test_a_shell_that_is_too_large_is_right_when_scaled():
    scores = score(ring(lambda _, ca: 1.05 * ca))
    assert scores["rmsd"] > 1 and (scores["scaled_rmsd"], scores["scale"]) == pytest.approx((0, 1 / 1.05), abs=1e-6)


@pytest.mark.parametrize(
    "pdb, size, degrees",
    [("9I8E", 1.0, [-30, 0, 0, 0]), ("6HTX", 1.0, [60, 0, 0, 0]), ("6HTX", 1.08, [15, 15, 15, 15])],
)
def test_a_lattice_is_paired_although_its_chains_are_turned_or_too_far_out(pdb, size, degrees):
    table = np.loadtxt(ROOT / "tests" / "asymmetric_units.tsv", dtype=str, skiprows=2)
    unit = table[table[:, 0] == pdb, 2:].astype(float).reshape(4, -1, 3)
    moved = np.array([(ca - ca.mean(0)) @ turn(angle) + size * ca.mean(0) for ca, angle in zip(unit, degrees)])
    predicted, entry = (
        [trace("A" * len(ca), ca @ g.T) for ca in chains for g in geometry.icosahedral_group()]
        for chains in (moved, unit)
    )
    x, y = (
        np.concatenate([chain.ca for chain in chains])
        for chains in scorer["pair_chains"](predicted[7:] + predicted[:7], entry)
    )
    assert scorer["rms"](x @ scorer["kabsch"](x, y)[0].T - y) == pytest.approx(scorer["rms"](moved - unit), abs=1e-3)


def test_an_entry_needs_no_symmetry():
    rng, entry = np.random.default_rng(0), scorer["read_entry"](ENTRY)[:8]
    for _ in range(20):
        predicted, reference = scorer["pair_chains"]([entry[i] for i in rng.permutation(8)], entry)
        assert predicted == reference


def test_the_copies_in_an_entry_need_no_residue_in_common():
    halves = [slice(13), slice(13, None)] * 9
    entry = [scorer["Chain"](c.sequence, c.ca[half], c.residue[half], c.name[half]) for c, half in zip(ring(), halves)]
    assert scorer["score"](*scorer["pair_chains"](ring(), entry))["rmsd"] < 1e-6


def test_a_misplaced_protein_loses_its_interfaces():
    scores = score(ring(lambda sequence, ca: ca + [0, 0, 40 * (sequence[0] == "G")]))
    assert scores["rmsd"] > 10 and (scores["interfaces"], scores["acceptable"]) == (12, 6)


def test_a_protein_may_be_left_out_but_not_one_of_its_copies():
    assert score([chain for chain in ring() if chain.sequence[0] == "A"])["chains"] == 12
    with pytest.raises(ValueError, match="17 and 18 chains"):
        score(ring()[1:])


@pytest.mark.parametrize(
    "count, cutoff, length, allowed",
    [("clashing_chains", 2.0, 20, 2), ("flagged_chains", 1.1, 20, 10), ("flagged_chains", 1.1, 300, 100)],
)
def test_the_limits_of_the_two_clash_counts(count, cutoff, length, allowed):
    line = np.outer(np.arange(length), [3.8, 0, 0])
    for touching, expected in ((allowed, 0), (allowed + 1, 2)):
        beside = line + np.outer(cutoff + np.where(np.arange(length) < touching, -0.1, 0.1), [0, 1, 0])
        assert scorer[count]([trace("A" * length, line), trace("A" * length, beside)]) == expected


def test_the_entry_of_another_protein_is_refused():
    with pytest.raises(ValueError, match="no protein in the entry"):
        scorer["renumber"](scorer["read_prediction"](ENTRY), ring())

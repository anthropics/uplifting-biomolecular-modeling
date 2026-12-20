# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the vault shell builder, mostly using chain pairs from the human vault."""

import json
from pathlib import Path

import build
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from score import score
from vault_shell import pairs, regions, ring, shell
from vault_shell.hand import HUMAN, HUMAN_NUMBER, REFERENCE, hand
from vault_shell.structure import Atoms, read_chains, rmsd, superposed, turn

TOP = Path(build.__file__).parent
PARTS = regions.Regions(5, 519, 647, 802)
NUMBER = HUMAN_NUMBER[HUMAN_NUMBER <= PARTS.last]
PAIR = ring.copies(HUMAN[: len(NUMBER)], 39)[:2]


def scattered(pair, count):
    """Return noisy, randomly rotated copies of a pair in both chain orders."""
    rng = np.random.default_rng(0)
    return np.array(
        [
            (pair[:: (-1) ** k] + rng.normal(0, 0.02, pair.shape))
            @ Rotation.from_rotvec(rng.normal(size=3)).as_matrix()
            for k in range(count)
        ]
    )


def write_pairs(directory, xyz, chains=(REFERENCE, REFERENCE)):
    directory.mkdir()
    head = (TOP / "data" / "11JB_ca.cif").read_text().partition("\nATOM")[0]
    for k, pair in enumerate(xyz):
        (directory / f"{k}_model.cif").write_text(
            head
            + "".join(
                f"\nATOM 1 C CA . {residue} {name} {i} {x:.3f} {y:.3f} {z:.3f} 1 0 {i}"
                for name, atoms, chain in zip("AB", chains, pair)
                for i, residue, (x, y, z) in zip(atoms.number, atoms.residue, chain)
            )
            + "\n"
        )
    return directory


def run(tmp_path, *words):
    code = build.main([*map(str, words), "--out", str(tmp_path / "out"), "--starts", "2"])
    return code, None if code == 1 else json.loads((tmp_path / "out" / "result.json").read_text())


def test_gradient():
    restraints, rng = pairs.pool(pairs.select(scattered(PAIR, 3), NUMBER, PARTS)), np.random.default_rng(0)
    x, step = PAIR[0].ravel() + rng.normal(size=PAIR[0].size), rng.normal(0, 1e-5, PAIR[0].size)
    (up, _), (down, _), (_, gradient) = (ring.energy(y, restraints, turn(0.16)) for y in (x + step, x - step, x))
    assert (up - down) / 2 == pytest.approx(gradient @ step, rel=1e-6)


def test_each_filter_rejects_its_fault():
    first, second = PAIR
    tip, centre = (NUMBER > 725)[:, None], second[NUMBER <= PARTS.wall_end].mean(0)
    faulty = [
        np.where((NUMBER < 96)[:, None], centre + 100, second),
        second + second.mean(0) - first.mean(0),
        (first + second) / 2,
        np.where(tip, 2 * second[NUMBER == 725] - second, second),
        np.where(tip, second + 0.3 * (first - second), second),
        np.where(tip, second - 0.3 * (first - second), second),
    ]
    selection = pairs.select(np.array([*scattered(PAIR, 6), *([first, x] for x in faulty)]), NUMBER, PARTS)
    assert selection.side_by_side[6:].tolist() == [False, False, False, True, True, True]
    assert selection.chains[6:].sum(1).tolist() == [0, 0, 0, 1, 2, 2]
    assert selection.usable.tolist() == [True] * 6 + [False] * 6
    assert all(rmsd(superposed(pair, PAIR), PAIR) < 0.1 for pair in selection.pairs[:6])
    assert pairs.pool(selection).between[3].min() > 0.99


def test_a_hanging_cap_is_raised():
    x, cap = PAIR[0], NUMBER >= PARTS.cap_start
    raised = ring.raised(np.where(cap[:, None], (x - x[cap][0]) * [1, -1, -1] + x[cap][0], x), NUMBER, PARTS)
    assert raised[-1, 2] > x[cap][0, 2] + 100 and np.array_equal(raised[~cap], x[~cap])
    assert rmsd(superposed(raised[cap], x[cap]), x[cap]) < 1e-6


def test_a_cap_that_always_folds_back_is_not_cut_short():
    hinge = HUMAN[HUMAN_NUMBER == 720]
    hairpin = np.where((HUMAN_NUMBER > 720)[:, None], (HUMAN - hinge) * [1, -1, -1] + hinge, HUMAN)
    assert regions.find(hairpin[None], HUMAN_NUMBER) == pytest.approx(PARTS, abs=1)


def test_warnings():
    good, inverted = ring.Ring(PAIR[0], 39, 0, 4), PAIR[0] - np.outer(NUMBER > 790, [0, 0, 150])
    assert build.check("same", [good], NUMBER, PARTS) == []
    hand_, clash, cap = build.check(
        "undecided", [good._replace(closest=2.9, closest_at=(9, 3)), good._replace(x=inverted)], NUMBER, PARTS
    )
    assert "undecided" in hand_ and "residue 8 is 2.90 A from residue 14" in clash and "inwards" in cap


@pytest.mark.parametrize("push", [0, 0.6])
def test_a_clash_that_the_fitted_ring_lacks_is_reported(push, tmp_path):
    x = PAIR[0] + np.outer(NUMBER == 354, push * (PAIR[1, NUMBER == 327] - PAIR[0, NUMBER == 354]))
    places = {(0, 0): (write_pairs(tmp_path / "pairs", [[x, x]]) / "0_model.cif", 0, "A")}
    build.write_outputs(ring.Ring(PAIR[0], 39, 0, 4), x[None, None], NUMBER, places, tmp_path, warnings := [])
    assert any("clash" in warning for warning in warnings) == bool(push)


def test_both_halves_rebuild_the_entry():
    whole = shell.both_halves(HUMAN, 39)
    assert rmsd(superposed(whole[39:], whole[:39]), whole[:39]) < 1e-6
    # Expected value from the 11JB entry.
    assert np.linalg.norm(whole[39:, :, None] - HUMAN[:60], axis=-1).min() == pytest.approx(4.34, abs=0.01)


def test_a_clash_free_ring_wins_unless_its_energy_is_far_higher():
    clashing, clean, inside_out = (
        ring.Ring(None, 39, energy, closest) for energy, closest in ((100, 1), (150, 4), (900, 4))
    )
    assert ring.best([clashing, clean, inside_out]) is clean
    assert ring.best([clashing, inside_out]) is clashing


def test_a_clash_in_the_predictions_is_not_copied():
    towards = PAIR[1, NUMBER == 327] - PAIR[0, NUMBER == 354]  # The closest contact, at 4.2 A.
    x = PAIR[0] + np.outer(pairs.span(NUMBER, 352, 356), 0.35 * towards)
    restraints = pairs.pool(pairs.select(scattered(ring.copies(x, 39)[:2], 3), NUMBER, PARTS))
    assert ring.solve(restraints, 39, x * [1, -1, -1]).closest > ring.CLASH


def test_hand():
    x = shell.upright(PAIR[0])
    centre, base = x[NUMBER <= PARTS.wall_end].mean(0) * [1, 1, 0], x[NUMBER == PARTS.cap_start]
    facing = x @ turn(-np.arctan2(base[0, 1], base[0, 0])).T
    assert hand(x, NUMBER, PARTS) == "same"
    assert hand(x * [1, -1, 1], NUMBER, PARTS) == "opposite"
    assert hand((x - centre) * [-1, -1, 1] + centre, NUMBER, PARTS) == "opposite"
    leaning = facing - np.outer(NUMBER >= PARTS.cap_start, [0, 2, 0]) * facing[-1, 1] * (x[:, 2:] - base[0, 2]) / (
        x[-1, 2] - base[0, 2]
    )
    assert hand(leaning, NUMBER, PARTS) == "cap opposite"


def test_morph_moves_whole_residues():
    x, target = HUMAN[:40], HUMAN[:40] @ turn(1.0).T + 5
    atoms = Atoms(
        np.repeat(np.arange(40), 2),
        np.repeat("ALA", 80),
        np.tile(["CA", "CB"], 40),
        np.repeat("C", 80),
        np.stack([x, x + 0.9], axis=1).reshape(-1, 3),
    )
    assert np.allclose(shell.morph(atoms, target).xyz, atoms.xyz @ turn(1.0).T + 5)


@pytest.mark.parametrize("omega, second, bad", [(180, "ALA", 0), (0, "PRO", 0), (0, "ALA", 1), (90, "PRO", 1)])
def test_bad_peptides(omega, second, bad):
    y, z = np.cos(np.radians(omega)), np.sin(np.radians(omega))
    xyz = np.array([[-2, 1, 0], [-0.6, 1, 0], [0, 0, 0], [1.3, 0, 0], [1.9, y, z], [3.4, y, z]])
    atoms = Atoms(
        np.repeat([1, 2], 3),
        np.repeat(["ALA", second], 3),
        np.tile(["N", "CA", "C"], 2),
        np.tile(["N", "C", "C"], 2),
        xyz,
    )
    assert shell.bad_peptides(atoms) == bad
    assert shell.faults(atoms._replace(xyz=3 * xyz), np.array([3 * xyz] * 2)) == (6, 1)


def test_true_pairs_give_back_the_vault(tmp_path):
    code, result = run(
        tmp_path, write_pairs(tmp_path / "pairs", scattered(ring.copies(HUMAN, 39)[:2], 10)), "--copies", 38, 39, 41
    )
    assert code == 0 and result["regions"] == pytest.approx(PARTS._asdict(), abs=1)
    assert score(tmp_path / "out" / "shell_39.cif.gz")["half"] < 0.2
    assert np.diff([built["width_nm"] for built in result["shells"]]) == pytest.approx([0.9, 1.8], abs=0.1)
    chains = read_chains(tmp_path / "out" / "shell_41.cif.gz")
    assert len(chains) == 82 and chains["A7"].xyz[:, 2].min() - chains["B3"].xyz[:, 2].max() == pytest.approx(
        1.5, abs=0.2
    )
    outline = np.loadtxt(tmp_path / "out" / "outline_41.tsv", skiprows=1)
    assert 2 * outline[:, 1].max() == pytest.approx(result["shells"][2]["width_nm"], abs=0.01)


def test_a_start_that_would_keep_the_rings_apart_is_left_out(tmp_path):
    pair = ring.copies(HUMAN - np.outer(HUMAN_NUMBER < 8, [0, 0, 10]), 39)[:2]
    code, result = run(tmp_path, write_pairs(tmp_path / "pairs", scattered(pair, 10)), "--copies", 39)
    assert code == 0 and result["regions"]["first"] == 8


def test_a_truncated_protein_keeps_its_rim(tmp_path):
    cut = REFERENCE.select(HUMAN_NUMBER >= 28)
    folder = write_pairs(tmp_path / "pairs", scattered(ring.copies(cut.xyz, 39)[:2], 10), (cut, cut))
    code, result = run(tmp_path, folder, "--copies", 39)
    assert code == 0 and result["regions"]["first"] == 28


def test_the_example(tmp_path):
    code, result = run(tmp_path, TOP / "tests" / "human_pairs.cif.gz", "--copies", 39)
    assert code == 0 and result["regions"] == PARTS._asdict()
    assert result["shells"][0] == pytest.approx(
        dict(
            copies=39,
            length_nm=65.78,
            width_nm=39.02,
            energy=248.998,
            closest_ca=4.105,
            overlaps=None,
            broken_bonds=None,
        ),
        abs=0.015,
    )
    assert score(tmp_path / "out" / "shell_39.cif.gz") == pytest.approx(
        dict(residues=764, shell=5.58, half=3.80, chain=2.97), abs=0.01
    )
    assert np.loadtxt(tmp_path / "out" / "outline_39.tsv", skiprows=1)[:, 1].mean() == pytest.approx(15.22, abs=0.01)


def test_a_mirrored_shell_is_flagged(tmp_path):
    code, result = run(
        tmp_path, write_pairs(tmp_path / "pairs", -scattered(PAIR, 10)), "--copies", 39, "--regions", *PARTS
    )
    assert (code, result["hand"]) == (3, "opposite")


def test_nine_pairs_are_too_few_even_if_repeated(tmp_path, capsys):
    assert run(tmp_path, *(write_pairs(tmp_path / name, scattered(PAIR, 9)) for name in "ab"), "--regions", *PARTS) == (
        1,
        None,
    )
    assert "10 usable pairs are needed" in capsys.readouterr().err


def test_min_cap_gap(tmp_path, capsys):
    assert run(
        tmp_path, write_pairs(tmp_path / "pairs", scattered(PAIR, 10)), "--regions", *PARTS, "--min-cap-gap", 11
    ) == (1, None)
    assert "7 would give 10" in capsys.readouterr().err


def test_two_copies_with_different_numbers_take_the_atoms_of_the_first(tmp_path):
    renumbered = write_pairs(
        tmp_path / "pairs", scattered(PAIR, 2), (REFERENCE, REFERENCE._replace(number=REFERENCE.number + 1))
    )
    places = build.load(
        build.parse_args([str(renumbered), "--out", str(tmp_path / "out"), "--regions", *map(str, PARTS)]), map
    )[3]
    assert {name for _, _, name in places.values()} == {"A"}


def test_two_different_chains(tmp_path, capsys):
    kept = (NUMBER < 200) | (NUMBER > 204)
    other = REFERENCE.select(np.flatnonzero(kept))._replace(number=np.arange(1, kept.sum() + 1))
    mixed = write_pairs(tmp_path / "mixed", [(a, b[kept]) for a, b in scattered(PAIR, 2)], (REFERENCE, other))
    xyz, number, _, places = build.load(
        build.parse_args([str(mixed), "--out", str(tmp_path / "out"), "--regions", *map(str, PARTS)]), map
    )
    assert np.array_equal(number, NUMBER[kept]) and rmsd(superposed(xyz[0], PAIR[:, kept]), PAIR[:, kept]) < 0.1
    assert {name for _, _, name in places.values()} == {"A"}
    assert run(tmp_path, mixed, write_pairs(tmp_path / "pairs", scattered(PAIR, 2))) == (1, None)
    assert "different sequences" in capsys.readouterr().err


@pytest.mark.parametrize("first, last", [(113, 802), (5, 770)])
def test_a_second_chain_that_lacks_an_end(first, last, tmp_path, capsys):
    kept = pairs.span(NUMBER, first, last)
    mixed = write_pairs(
        tmp_path / "mixed",
        [(a, b[kept]) for a, b in scattered(PAIR, 2)],
        (REFERENCE, REFERENCE.select(np.flatnonzero(kept))),
    )
    assert run(tmp_path, mixed, "--regions", *PARTS) == (1, None)
    assert f"only to residues {first} to {last}" in capsys.readouterr().err

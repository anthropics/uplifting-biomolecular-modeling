# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for the scorer on synthetic rings, helices and shells."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from shell_fold import groups, score

rng = np.random.default_rng(0)
KINDS = rng.choice(list(score.THREE), 60)
SEQUENCES = ["".join(map(score.THREE.get, KINDS))]
ANGLE, RADIUS, HEIGHT = np.mgrid[:5, :4, :3].reshape(3, -1) * np.c_[[np.radians(6), 4, 4]]
CHAIN = np.c_[(36 + RADIUS) * np.cos(ANGLE), (36 + RADIUS) * np.sin(ANGLE), HEIGHT][:, None] + rng.normal(
    0, 0.2, (60, 4, 3)
)


def written(path, twist, rise, count):
    columns = [f"matrix[{i}][{j}]" for i in "123" for j in "123"] + [f"vector[{i}]" for i in "123"]
    lines = [
        f"_pdbx_struct_assembly_gen.{pair}"
        for pair in ("assembly_id 1", f"oper_expression '(1-{count})'", "asym_id_list A")
    ]
    lines += ["loop_", *(f"_pdbx_struct_oper_list.{column}" for column in ["id", *columns])]
    lines += [" ".join(map(str, [k + 1, *score.about_z(k * twist).flat, 0, 0, k * rise])) for k in range(count)]
    lines += [
        "loop_",
        *(
            f"_atom_site.{column}"
            for column in "group_PDB label_asym_id label_seq_id label_comp_id label_atom_id Cartn_x Cartn_y Cartn_z".split()
        ),
    ]
    lines += [
        f"ATOM A {r + 7} {KINDS[r]} {name} {x} {y} {z}"
        for r in range(60)
        for name, (x, y, z) in zip(("N", "CA", "C", "O"), CHAIN[r])
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize("right, wrong", [((30, 0, 12), (-30, 9, 12)), ((29.5, 1, 40), (-29.5, 1, 40))])
def test_only_the_same_arrangement_is_correct(tmp_path, right, wrong):
    truth, turn = (
        score.entry(written(tmp_path / "entry.cif", *right), SEQUENCES, helix=right[1] > 0),
        Rotation.random(rng=1).as_matrix(),
    )
    moved = lambda how: [
        (e, x @ turn + 50) for e, x in score.entry(written(tmp_path / "other.cif", *how), SEQUENCES).chains()[::-1]
    ]
    assert (
        (found := truth.score(moved(right)))["accurate"]
        and found["rmsd"] < 0.01
        and found["outline"] < 0.01
        and found["dockq"] > 0.99
    )
    assert not truth.score(moved(wrong))["correct"]
    doubled = truth.score([(e, x + shift * turn[2]) for e, x in moved(right) for shift in (0, 0.5)])
    assert found["paper_bar"] and not doubled["paper_bar"] and not doubled["correct"]


def test_the_helix_of_two_nearly_straight_strands_is_found():
    chains = score.extend([(0, CHAIN)], dict(twist=179.5, rise=6, order=1, dyad=False), range(40))
    assert score.find_helix(chains)[1]["twist"] == pytest.approx(179.5, abs=0.01)


@pytest.mark.parametrize("noise", [0, 0.1])
def test_a_nearly_straight_strand_is_noted_unless_its_copies_are_exact(noise, monkeypatch):
    jitter = np.random.default_rng(0).normal(0, noise, (4, *CHAIN.shape))
    chains = {k: (0, CHAIN @ score.about_z(k) + [0, 0, 12 * k] + jitter[k]) for k in range(4)}
    monkeypatch.setattr(score, "read", lambda *_: (chains, "_em_helical_entity.axial_rise_per_subunit 12"))
    assert score.entry("", SEQUENCES, helix=True) and bool(score.notes.said) == bool(noise)


def stack(rings):
    return score.Truth(
        SEQUENCES,
        [(0, CHAIN)],
        [(0, score.about_z(30 * k), np.array([0, 0, 12 * (k // 12)])) for k in range(12 * rings)],
    )


def test_a_long_assembly_that_is_too_large_keeps_its_pairing():
    found = stack(20).score([(e, 1.12 * x) for e, x in stack(20).chains()[::-1]])
    assert found["correct"] and found["rmsd_scaled"] < 0.01


def test_a_stray_chain_does_not_spoil_the_pairing_of_the_rest():
    assert stack(2).score([(0, x + 600 * (k == 5)) for k, x in enumerate(stack(2).x)])["largest_piece"] == 23


def test_a_large_shell_is_paired_though_its_hexamers_are_turned_and_its_first_protein_is_misplaced():
    def shell(turn):
        chain = (CHAIN - CHAIN.mean((0, 1)) + [26, 15, 400]) @ score.about_z(turn) - [26, 15, 0]
        unit = [(0, CHAIN + [0, 5 * turn, 420]), *((1, chain @ R.T) for R in groups.places(3, 1))]
        return score.Truth(SEQUENCES * 2, unit, [(c, R, 0) for c in range(14) for R in groups.rotations("I")])

    a, b = (np.concatenate(x[60:])[:, 1] for x in (shell(0).match(shell(15).chains(), outwards=True), shell(0).x))
    assert score.rms(score.superpose(a, b)(a), b) < 9


def test_chains_are_paired_though_no_protein_has_a_common_resolved_part():
    halves = [
        (e, np.where((RADIUS > 5)[:, None, None] == outer, CHAIN, np.nan)) for e in (0, 1) for outer in (False, True)
    ]
    truth = score.Truth(
        SEQUENCES * 2, halves, [(k // 12 * 2 + k % 2, R, t) for k, (_, R, t) in enumerate(stack(2).copies)]
    )
    assert truth.score([(e, x + 50) for e, x in zip(truth.entity, stack(2).x)][::-1])["rmsd"] < 0.01


@pytest.mark.parametrize("proteins", [1, 2])
def test_a_protein_is_paired_though_its_chains_resolve_different_parts(proteins):
    halves = [(proteins - 1, np.where((RADIUS > 5)[:, None, None] == outer, CHAIN, np.nan)) for outer in (False, True)]
    truth = score.Truth(
        SEQUENCES * proteins,
        [(0, CHAIN), *halves],
        [(k // 12 * (1 + k % 2), R, t) for k, (_, R, t) in enumerate(stack(2).copies)],
    )
    assert truth.score([(e, x + 50) for e, x in zip(truth.entity, stack(2).x)][::-1])["accurate"]


@pytest.mark.parametrize("rings, turned", [(4, 30 * (HEIGHT > 0)), (2, 15 + 0 * HEIGHT)])
def test_a_turned_ring_is_a_miss(rings, turned):
    found = stack(rings).score(
        [(0, x @ score.about_z(turned * (k // 12 == rings - 1))) for k, x in enumerate(stack(rings).x)]
    )
    # The `twisted` note appears only when the ring's contacts are kept.
    assert not found["correct"] and ("twisted" in str(score.notes.said)) == (turned[0] == 0)


@pytest.mark.parametrize("joined_first", [False, True])
def test_a_second_pairing_must_be_better_in_both_rmsd_and_interfaces(joined_first):
    truth = stack(4)
    joined = [x @ score.about_z(30 * (HEIGHT > 0) * (k >= 36)) - [0, 0, 20 * (k == 0)] for k, x in enumerate(truth.x)]
    nearer = truth.match(chains := [(0, x) for x in joined])
    truth.match = lambda chains, outwards=False: nearer if outwards == joined_first else joined
    assert truth.score(chains)["correct"] == joined_first


@pytest.mark.parametrize("before, stated, noted", [([], "C1", 1), ([], "C2", 2), (["G" * 60], "C1", 2)])
def test_a_helix_is_sought_in_each_assembly_and_protein(tmp_path, before, stated, noted):
    lines = written(path := tmp_path / "entry.cif", 29.5, 1, 40).read_text().splitlines()[3:]
    lines += [f"ATOM B {r + 1} GLY CA {x + 16} {y} {z}" for r, (x, y, z) in enumerate(CHAIN[:, 1])]
    lines += [
        "loop_",
        *(f"_pdbx_struct_assembly_gen.{column}" for column in ("assembly_id", "oper_expression", "asym_id_list")),
        "1 1 A,B",
        "2 1-40 A",
        "2 20 B",
    ]
    path.write_text(
        "\n".join(
            [*lines, "_em_helical_entity.axial_rise_per_subunit 1.0", f"_em_helical_entity.axial_symmetry {stated}"]
        )
    )
    assert (
        score.entry(path, before + SEQUENCES, helix=True).helix["twist"] == pytest.approx(29.5)
        and len(score.notes.said) == noted
    )


def test_an_unresolved_domain_alone_is_a_miss(tmp_path):
    truth = score.entry(written(tmp_path / "entry.cif", 30, 0, 12), [SEQUENCES[0] + "G" * 60])
    assert not truth.score([(e, x[::-1]) for e, x in truth.chains()])["correct"]


def test_one_overlapping_operator_is_found():
    wrong = score.Truth(SEQUENCES, [(0, CHAIN)], [*stack(3).copies[1:], (0, np.eye(3), np.array([12, 0, 4]))])
    assert stack(3).overlap() < 0.2 < wrong.overlap()


def test_the_outline_allows_for_size_but_not_for_caps_turned_in():
    shell = Rotation.random(20000, rng=2).apply([0, 0, 400])
    dented = np.c_[shell[:, :2], 2 * shell[:, 2].clip(-340, 340) - shell[:, 2]]
    assert score.outline(0.95 * shell, shell) < 15 < score.outline(dented, shell)


@pytest.mark.parametrize("helix", [False, True])
def test_a_file_that_defines_no_assembly_is_taken_as_it_is(helix, tmp_path):
    columns = [
        line
        for line in written(tmp_path / "entry.cif", 29.5, 1, 40).read_text().splitlines()
        if line.startswith("_atom_site")
    ]
    chains = [CHAIN @ score.about_z(29.5 * k).T + [0, 0, k] for k in range(39)]
    atoms = [
        f"ATOM A{k} {r + 1} {KINDS[r]} {name} {x} {y} {z}"
        for k, chain in enumerate(chains)
        for r in range(60)
        for name, (x, y, z) in zip(("N", "CA", "C", "O"), chain[r])
    ]
    (path := tmp_path / "chains.cif").write_text("\n".join(columns + atoms))
    assert score.entry(path, SEQUENCES[:1], helix=helix).score(list(score.read(path, SEQUENCES[:1])[0].values()))[
        "correct"
    ]

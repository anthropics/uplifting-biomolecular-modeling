# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Tests for relaxation on a small symmetric shell of ideal helices."""

import build
import numpy as np
import pytest
import relax
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from third_party.cctbx.validation import place
from vault_shell import relax_geometry as geometry
from vault_shell.shell import both_halves
from vault_shell.structure import Atoms, read_chains, rmsd, superposed, unit, write_shell

ALLOWED = np.ones((6, 180, 180))
SIDE_CHAINS = {  # Each atom is placed from three prior atoms by length, angle and torsion.
    "ALA": [],
    "THR": [("N CA CB OG1", 1.43, 109.5, -60), ("N CA CB CG2", 1.53, 111, 180)],
    "PHE": [
        ("N CA CB CG", 1.50, 114, 180),
        ("CA CB CG CD1", 1.39, 120, 80),
        ("CA CB CG CD2", 1.39, 120, -100),
        ("CB CG CD1 CE1", 1.39, 120, 180),
        ("CB CG CD2 CE2", 1.39, 120, 180),
        ("CG CD1 CE1 CZ", 1.39, 120, 0),
    ],
}
THR, PHE = 2, 3


@pytest.fixture
def helix():
    rows, at = [], {"N": np.array([-0.523, 1.362, 0]), "CA": np.zeros(3), "C": np.array([1.525, 0, 0])}
    backbone = [
        ("N CA C O", 1.229, 120.1, 135),
        ("N C CA CB", 1.535, 110, 123),
        ("N CA C N+", 1.336, 117.2, -45),
        ("CA C N+ CA+", 1.459, 121.7, 180),
        ("C N+ CA+ C+", 1.525, 111, -60),
    ]
    for number, residue in enumerate("ALA ALA THR PHE ALA ALA ALA".split(), 11):
        for names, *values in backbone + SIDE_CHAINS[residue]:
            *before, name = names.split()
            at[name] = place(*(at[key] for key in before), *values)
        rows += [(number, residue, name, name[0], xyz) for name, xyz in at.items() if "+" not in name]
        at = {name: at[name + "+"] for name in ("N", "CA", "C")}
    atoms = Atoms(*map(np.array, zip(*rows)))
    return atoms._replace(
        xyz=superposed(atoms.xyz, np.array([8, 0, 9]) + np.outer(atoms.number - 11, [0, 0, 1.5]) + 0.01 * atoms.xyz)
    )


def write(path, atoms):
    write_shell(path, atoms, both_halves(atoms.xyz, 6), "A test.")
    return path


def write_grids(directory, bins):
    for name in geometry.RAMACHANDRAN:
        np.savetxt(directory / f"rama8000-{name}.data", np.c_[bins.reshape(2, -1).T, np.ones(bins[0].size)], fmt="%d")
    return directory


def run(directory, atoms):
    grids = write_grids(directory, np.mgrid[-179:180:2, -179:180:2])
    shell, out = write(directory / "shell.cif.gz", atoms), directory / "relaxed.cif.gz"
    return relax.main([str(shell), "--out", str(out), "--top8000", str(grids), "--platform", "CPU"]), shell, out


def test_an_ideal_helix_has_no_faults(helix):
    chain = geometry.Chain(helix)
    assert not geometry.strained(chain, helix.xyz, angles=True).any()
    assert not geometry.outliers(chain, helix.xyz, ALLOWED).any()
    assert not geometry.repair_centres(chain, helix.xyz, tolerance=0.35)[1].any()


def test_the_ramachandran_grids_are_phi_by_psi(helix, tmp_path):
    helical = np.mgrid[-65:-54:2, -49:-40:2]
    for bins, expected in (helical, []), (helical[::-1], [1, 2, 3, 4, 5]):
        grids = geometry.read_grids(write_grids(tmp_path, bins))
        assert np.flatnonzero(geometry.outliers(geometry.Chain(helix), helix.xyz, grids)).tolist() == expected


def test_each_residue_gets_its_own_grid(helix):
    chain = geometry.Chain(helix._replace(residue=np.array("GLY PRO ILE PRO VAL ILE ALA".split())[helix.number - 11]))
    names = [list(geometry.RAMACHANDRAN)[k].split("-")[0] for k in geometry.grid_of(chain, np.arange(7) == 1)]
    assert names == "gly cispro prepro transpro ileval ileval general".split()


def test_a_bent_angle_is_strain_only_if_angles_count(helix):
    chain, xyz = geometry.Chain(helix), helix.xyz.copy()
    xyz[chain.atoms(1, "O")] = place(*xyz[chain.atoms(1, "N CA C")], 1.229, 140, 135)
    assert geometry.strained(chain, xyz, angles=True)[1] and not geometry.strained(chain, xyz, angles=False).any()


@pytest.mark.parametrize("omega, outliers, cis", [(140, [4, 5], 0), (5, [], 1)])
def test_a_twisted_peptide_is_an_outlier_and_a_cis_one_is_counted(helix, omega, outliers, cis):
    chain, xyz = geometry.Chain(helix), helix.xyz.copy()
    (c, n), later = xyz[chain.atoms(5, "C- N")], chain.owner >= 5
    xyz[later] = Rotation.from_rotvec((180 - omega) * unit(n - c), degrees=True).apply(xyz[later] - n) + n
    assert np.flatnonzero(geometry.outliers(chain, xyz, ALLOWED)).tolist() == outliers
    assert f"{len(outliers)} residues with bad backbone geometry, {cis} non-proline cis peptides," in geometry.summary(
        chain, xyz, [], ALLOWED
    )


def test_a_torn_bond_is_strain_but_a_gap_in_the_numbering_is_not(helix):
    xyz = helix.xyz + np.outer(helix.number > 13, [0, 0, 2.0])
    assert np.flatnonzero(geometry.strained(geometry.Chain(helix), xyz, angles=False)).tolist() == [2, 3]
    assert not geometry.strained(
        geometry.Chain(helix._replace(number=helix.number + (helix.number > 13))), xyz, angles=True
    ).any()


def test_inverted_centres_are_mended(helix):
    chain, xyz = geometry.Chain(helix), helix.xyz.copy()
    n, ca, c = xyz[chain.atoms(PHE, "N CA C")]
    side = (chain.owner == PHE) & chain.side
    xyz[side] = geometry.mirrored(xyz[side], ca, np.cross(n - ca, c - ca))
    xyz[chain.atoms(THR, "OG1 CG2")] = xyz[chain.atoms(THR, "CG2 OG1")]
    xyz, mended = geometry.repair_centres(chain, xyz)
    assert np.flatnonzero(mended).tolist() == [THR, PHE]
    back = chain.atoms(THR, "OG1 CG2") + chain.atoms(PHE, "CB")
    assert np.abs(xyz[back] - helix.xyz[back]).max() < 0.2


def test_a_side_chain_is_turned_away_from_a_bond_through_its_ring(helix):
    chain, xyz = geometry.Chain(helix, sorted(cKDTree(helix.xyz).query_pairs(1.7))), helix.xyz.copy()
    assert not geometry.pierced(chain, xyz, []).any()
    ring = xyz[chain.atoms(PHE, "CG CE1 CE2")]
    xyz[chain.atoms(6, "CA CB")] = ring.mean(0) + np.outer(
        [-0.15, 0.15], np.cross(ring[1] - ring[0], ring[2] - ring[0])
    )
    stuck = geometry.pierced(chain, xyz, [])
    assert np.flatnonzero(stuck).tolist() == [PHE, 6]
    assert not geometry.pierced(chain, geometry.rebuild_side_chains(chain, xyz, stuck, []), []).any()


def test_only_a_whole_symmetric_shell_is_read(helix, tmp_path):
    atoms, images = relax.read_shell(write(tmp_path / "good.cif.gz", helix))
    assert rmsd(np.array([atoms.xyz @ image.T for image in images]), both_halves(helix.xyz, 6)) < 0.001
    with pytest.raises(ValueError, match="side chains"):
        relax.read_shell(write(tmp_path / "trace.cif.gz", helix.ca()))
    write_shell(tmp_path / "moved.cif.gz", helix, np.array([helix.xyz @ image.T for image in images]) + 1, "A test.")
    with pytest.raises(ValueError, match="symmetry"):
        relax.read_shell(tmp_path / "moved.cif.gz")


@pytest.mark.parametrize("script", [build, relax])
def test_an_unwritable_directory_is_refused(script, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("os.access", lambda path, mode: path != tmp_path)
    with pytest.raises(SystemExit, match="2"):
        script.main(["in.cif", "--out", str(tmp_path / "new.cif.gz")])
    assert " writable" in capsys.readouterr().err


def test_relaxation_closes_a_bond_and_parts_the_chains(helix, tmp_path):
    pytest.importorskip("openmm")
    torn = helix._replace(xyz=helix.xyz + np.outer(helix.number > 13, [0, 0, 1.0]))
    code, shell, out = run(tmp_path, torn)
    assert code == 0
    (relaxed, images), chain = relax.read_shell(out), geometry.Chain(helix)
    assert list(read_chains(out)) == list(read_chains(shell)) and rmsd(relaxed.ca().xyz, torn.ca().xyz) < 1.5
    for atoms, faulty in (torn, True), (relaxed, False):
        assert geometry.strained(chain, atoms.xyz, angles=True).any() == faulty
        assert (len(geometry.clashes(chain, atoms.xyz, images[1:], 2.6, 2.2)) > 0) == faulty


def test_a_blow_up_writes_nothing(helix, tmp_path, monkeypatch, capsys):
    pytest.importorskip("openmm")
    from vault_shell.relax_openmm import Patch

    monkeypatch.setattr(Patch, "minimise", lambda *_: None)
    monkeypatch.setattr(
        Patch, "move", lambda patch, *_: patch.context.setPositions(np.full((len(patch.masses), 3), np.nan))
    )
    code, _, out = run(tmp_path, helix)
    assert code == 1 and not out.exists() and "another --seed" in capsys.readouterr().err

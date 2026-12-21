# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Warn about torn bonds, which `--use_potentials` or `force: true` can cause."""

import numpy as np

SLACK = 0.7


def warning(out_dir, name: str, seed: int, elements, conformers, coords, scores) -> str:
    """Return a log warning about torn bonds, or ''."""
    with np.load(f"{out_dir}/boltz_results_{name}/processed/structures/{name}.npz") as structure:
        names, residues, chains, bonds = (
            structure["atoms"]["name"],
            structure["residues"],
            structure["chains"],
            structure["bonds"],
        )
    residue, atoms = np.arange(len(residues)).repeat(residues["atom_num"]), np.arange(len(names))
    length = lambda x, pairs: np.linalg.norm(x[..., pairs[0], :] - x[..., pairs[1], :], axis=-1)
    later = ((following := residues["atom_num"].cumsum()[residue]) - atoms - 1) * residues["is_standard"][residue]
    later[(names == "P") & (residues["res_idx"][residue] == 0)] = 0
    pairs = np.stack([atoms.repeat(later), np.arange(later.sum()) + (following - later.cumsum()).repeat(later)])
    pairs = pairs[:, length(conformers, pairs) < 1.9]
    linked = residues["is_standard"] & np.roll(residues["is_standard"] & (residues["res_idx"] > 0), -1)
    ends = atoms[linked[residue] & np.isin(names, ["C", "O3'"])]
    # Allow bonds from the bond table up to 3 angstroms, or 2 for ordinary C/N/O bonds within a residue.
    listed = np.stack([bonds["atom_1"], bonds["atom_2"]])
    plain = (
        np.isin(elements[listed], [6, 7, 8]).all(0)
        & np.equal(*residue[listed])
        & (abs(length(conformers, listed) - 1.4) < 0.25)
    )
    usual = np.hstack(
        [length(conformers, pairs), np.where(names[ends] == "C", 1.33, 1.6), np.where(plain, 2.0 - SLACK, 2.3)]
    )
    pairs = np.hstack([pairs, [ends, following[ends]], listed])
    excess = length(coords[(-scores).argsort(kind="stable")], pairs) - usual
    if not len(ranks := np.flatnonzero((excess > SLACK).any(1))):
        return ""
    atom = pairs[0, bond := excess[ranks[0]].argmax()]
    where = (
        f"chain {chains['name'].repeat(chains['atom_num'])[atom]}, residue "
        f"{residues['res_idx'][residue[atom]] + 1}, atom {names[atom]}"
    )
    return (
        f"[boltz2-opt] WARNING: {name} at seed {seed} has a torn bond in "
        f"{', '.join(f'model_{rank}' for rank in ranks)} (in model_{ranks[0]}, a bond at {where} is "
        f"{excess[ranks[0], bond] + usual[bond]:.1f} angstroms long). This can happen with --use_potentials or force: "
        "true. Try another sample or seed, or use force: true on fewer constraints.\n"
    )

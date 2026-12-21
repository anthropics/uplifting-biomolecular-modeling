# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Structure file I/O and rigid-body geometry."""

import gzip
from typing import NamedTuple

import gemmi
import numpy as np

FLIP = np.array([1.0, -1.0, -1.0])


class Atoms(NamedTuple):
    number: np.ndarray
    residue: np.ndarray
    name: np.ndarray
    element: np.ndarray
    xyz: np.ndarray

    def select(self, mask):
        return Atoms(*(field[mask] for field in self))

    def ca(self):
        return self.select(self.name == "CA")


def chains_of(model):
    chains = {}
    for chain in model:
        rows = [
            (residue.seqid.num, residue.name, atom.name, atom.element.name, atom.pos.tolist())
            for residue in chain
            if residue.find_atom("CA", "*", gemmi.Element("C"))
            for atom in residue.first_conformer()
            if not atom.is_hydrogen()
        ]
        if rows:
            chains[chain.name] = Atoms(*map(np.array, zip(*rows)))
    return chains


def read_chains(path, model=0):
    return chains_of(gemmi.read_structure(str(path))[model])


def write_shell(path, atoms, xyz, comment):
    """Write coordinates [2n, atoms, 3] as gzipped mmCIF with chains A1..An, B1..Bn."""
    n = len(xyz) // 2
    names = [f"{half}{k + 1}" for half in "AB" for k in range(n)]
    columns = (
        "group_PDB id type_symbol label_atom_id label_alt_id label_comp_id label_asym_id label_entity_id label_seq_id "
        "pdbx_PDB_ins_code Cartn_x Cartn_y Cartn_z occupancy B_iso_or_equiv auth_seq_id auth_asym_id pdbx_PDB_model_num"
    )
    labels = list(zip(*(field.tolist() for field in atoms[:4])))
    with gzip.open(path, "xt", compresslevel=6) as fh:  # Exclusive create does not follow a symlink.
        fh.write(
            "data_vault\n"
            f"# {comment} Not an experimental structure.\n"
            "_entry.id vault\n"
            "#\n"
            "_entity.id 1\n"
            "_entity.type polymer\n"
            "#\n"
        )
        fh.write(
            "loop_\n_struct_asym.id\n_struct_asym.entity_id\n" + "".join(f"{chain} 1\n" for chain in names) + "#\n"
        )
        fh.write("loop_\n" + "".join(f"_atom_site.{column}\n" for column in columns.split()))
        for c, chain in enumerate(names):
            fh.write(
                "".join(
                    f"ATOM {k} {element} {name} . {residue} {chain} 1 {i} ? {x:.3f} {y:.3f} {z:.3f} "
                    f"1.00 0.00 {i} {chain} 1\n"
                    for k, ((i, residue, name, element), (x, y, z)) in enumerate(
                        zip(labels, xyz[c].tolist()), c * len(labels) + 1
                    )
                )
            )
        fh.write("#\n")


def turn(angle):
    """Return the rotation matrix about the z axis.

    Rotate row vectors with x @ turn(angle).T.
    """
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rmsd(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(-1).mean()))


def kabsch(moving, fixed):
    """Return (rotation, shift) such that `moving @ rotation + shift` best fits `fixed`."""
    centre, target = moving.mean(0), fixed.mean(0)
    u, _, vt = np.linalg.svd((moving - centre).T @ (fixed - target))
    rotation = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return rotation, target - centre @ rotation


def superposed(moving, fixed):
    rotation, shift = kabsch(moving.reshape(-1, 3), fixed.reshape(-1, 3))
    return moving @ rotation + shift


def dihedral(a, b, c, d):
    axis = unit(c - b)
    v, w = (p - (p * axis).sum(-1, keepdims=True) * axis for p in (a - b, d - c))
    return np.degrees(np.arctan2((np.cross(axis, v) * w).sum(-1), (v * w).sum(-1)))

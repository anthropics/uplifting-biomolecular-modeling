# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Workarounds for upstream Boltz issues in `fast` and `big` modes."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from boltz.data import const
from boltz.data.feature.featurizerv2 import Boltz2Featurizer
from boltz.model.potentials import potentials
from rdkit import Chem

from . import stack, stereo_marks


def _say(data, words: str) -> None:
    sys.stdout.write(f"[boltz2-opt] UPSTREAM-FIX item={data.record.id}: {words}\n"), sys.stdout.flush()


def _open_ends(data):
    """Drop S or Se bonds that would make Boltz treat the first chain as cyclic."""
    chain, bonds, names = data.structure.chains[0], data.structure.bonds, data.structure.atoms["name"]
    if chain["mol_type"] != const.chain_type_ids["PROTEIN"] or chain["res_num"] < 3 or chain["cyclic_period"]:
        return data
    closing = (np.minimum(bonds["res_1"], bonds["res_2"]) == 0) & (
        np.maximum(bonds["res_1"], bonds["res_2"]) == chain["res_num"] - 1
    )
    if not closing.any() or not all(
        "S" in (names[bond["atom_1"]][0], names[bond["atom_2"]][0]) for bond in bonds[closing]
    ):
        return data
    _say(
        data,
        f"the end residues of chain {chain['name']} are bonded through sulfur or selenium. Unlike in Boltz, the chain "
        "is not treated as cyclic. Check that bond, as it may not form properly. If "
        "the ring is wrong, compare with --mode exact. For a head-to-tail ring, add cyclic: true",
    )
    return replace(data, structure=replace(data.structure, bonds=bonds[~closing]))


def _lone_pairs(data, molecules: dict):
    """Fix mirrored chirality constraints at lone-pair stereocenters."""
    rows, residues, names = (
        data.residue_constraints.chiral_atom_constraints.copy(),
        data.structure.residues,
        data.structure.atoms["name"],
    )
    for row in rows:
        if names[centre := row["atom_idxs"][3]][0] != "C":
            molecule = molecules[residues["name"][residues["atom_idx"].searchsorted(centre, "right") - 1]]
            atoms = list(map({atom.GetProp("name"): atom for atom in molecule.GetAtoms()}.get, names[row["atom_idxs"]]))
            if atoms[3].GetTotalDegree() == 3 and not molecule.HasProp(stereo_marks.OTHERS):
                x = np.array(
                    [
                        conformer.GetPositions()[[atom.GetIdx() for atom in atoms]]
                        for conformer in molecule.GetConformers()
                    ]
                )
                row["is_r"] = np.linalg.det(x[:, 1:] - x[:, :1]).sum() > 0
    return replace(data, residue_constraints=replace(data.residue_constraints, chiral_atom_constraints=rows))


def _stacked(a, b) -> bool:
    shorter = min(a.query_en - a.query_st, b.query_en - b.query_st)
    same = (a.name, a.template_chain) == (b.name, b.template_chain) and min(a.template_en, b.template_en) - max(
        a.template_st, b.template_st
    ) > shorter / 2
    return same and (a.query_chain != b.query_chain or abs(a.query_st - b.query_st) >= shorter > 10)


def _copies(data):
    records, forced = [], {record.name for record in data.record.templates if record.force}
    for record in data.record.templates:
        if (name := record.name) in forced:
            while any(_stacked(earlier, record) for earlier in records):
                record = replace(record, name=record.name + "/copy")
        if record.name != name:
            _say(
                data,
                f"template {name} is used again for chain {record.query_chain}, where it now counts as another "
                "template. boltz would force the copies onto each other. Only the first forced template is enforced",
            )
        records.append(record)
    shared = lambda by_name: {record.name: by_name[record.name.split("/")[0]] for record in records}
    return replace(
        data,
        record=replace(data.record, templates=records),
        templates=shared(data.templates),
        template_tokens=shared(data.template_tokens),
    )


def _elements() -> dict:
    table, taken = dict(const.ambiguous_atoms), {one.stem for one in Path(f"{stack.cache_dir()}/mols").glob("LIG*")}
    # SMILES ligands only. In other molecules, an atom named CD1 is carbon, not cadmium.
    ligands = [f"LIG{k}" for k in range(1, 100) if f"LIG{k}" not in taken]
    for element in (Chem.Atom(number).GetSymbol().upper() for number in range(1, 119)):
        guess = table.get(element, element[0])
        table[element] = (guess if isinstance(guess, dict) else {"*": guess}) | dict.fromkeys(ligands, element)
    return table


class ContactPotentital(potentials.ContactPotentital):
    """Contact potential that avoids subnormal softmax terms, which can inflate forces."""

    def compute_args(self, feats, parameters):
        self.sharpness = parameters["union_lambda"]
        return super().compute_args(feats, parameters)

    def compute_function(self, *args, **more):
        made = super().compute_function(*args, **more)
        energy = made[0] if more["compute_derivative"] else made
        # Double the energy where exp(-sharpness * energy) would be subnormal, so the term underflows to zero.
        energy *= 1 + (energy * self.sharpness > 87.3)
        return made


def install(put=setattr) -> None:
    featurize = Boltz2Featurizer.process

    def process(self, data, **more):
        data = _open_ends(data)
        if data.residue_constraints and not more.get("compute_affinity"):
            data = _lone_pairs(data, more["molecules"])
        if data.templates and not more.get("compute_affinity"):
            data = _copies(data)
        return featurize(self, data, **more)

    put(Boltz2Featurizer, "process", process)
    put(const, "ambiguous_atoms", _elements())
    put(potentials, "ContactPotentital", ContactPotentital)

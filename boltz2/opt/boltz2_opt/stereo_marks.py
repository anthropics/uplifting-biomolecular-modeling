# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Warn about ligand SMILES that RDKit and other programs read as different isomers."""

import re

from rdkit import Chem

OTHERS = "read_as_other_programs_do"  # Molecules with this property keep Boltz's original chirality constraints.


def _is_ambiguous(smiles: str) -> bool:
    """Return whether RDKit and other programs disagree at a lone-pair stereocenter with no H."""
    (how := Chem.SmilesParserParams()).removeHs = False
    mol = Chem.MolFromSmiles(smiles, how) or Chem.Mol()
    # Open Babel, Indigo and OpenEye read a lone pair the way RDKit reads an H in the atom's brackets.
    filled = Chem.MolFromSmiles(re.sub(r"@(TH\d)?(H0)?(?=[]+:-])", r"@\1H", smiles), sanitize=False)
    centres = (
        atom for atom in mol.GetAtoms() if atom.HasProp("_CIPCode") and Chem.AtomFromSmarts("[X3H0^3]").Match(atom)
    )
    return any(atom.GetChiralTag() != filled.GetAtomWithIdx(atom.GetIdx()).GetChiralTag() for atom in centres)


def settle(given: dict, target):
    first = {}  # Boltz makes one molecule per distinct SMILES, in input order.
    for ligand in (one["ligand"] for one in given["sequences"] if next(iter(one)) == "ligand"):
        first.setdefault(str(ligand.get("smiles", ligand.get("ccd"))), ligand)
    for ligand, molecule in zip((one for one in first.values() if "smiles" in one), target.extra_mols.values()):
        if "@" in ligand["smiles"] and _is_ambiguous(ligand["smiles"].split()[0]):
            chain = ligand["id"] if isinstance(ligand["id"], str) else "/".join(ligand["id"])
            molecule.SetBoolProp(OTHERS, True)
            yield (
                f"RDKit and most other programs read the SMILES of chain {chain} as different "
                "isomers, at a non-carbon atom that starts the SMILES or comes before a ring number. "
                "Check that atom in the output structure"
            )

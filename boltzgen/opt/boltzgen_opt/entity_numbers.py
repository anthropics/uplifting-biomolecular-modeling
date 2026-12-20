# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
# Where this file follows upstream code, that part keeps upstream's licence: see THIRD_PARTY_NOTICES.md.
"""Fix upstream's chain entity numbering and PDB residue numbering.

Mode `exact` only warns.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

from . import TAG, print_fresh

ID, ID_PDB = "entity_numbers", "pdb_residue_numbers"
APPLIED, APPLIED_PDB = f"[{TAG}] UPSTREAM-FIX {ID} applied: ", f"[{TAG}] UPSTREAM-FIX {ID_PDB} applied: "
MEND = True


def say(applied: str, would: str, does: str) -> None:
    print_fresh(
        (
            f"{applied}the original BoltzGen would {would}. The kit {does}, so designs may differ from those "
            "of the original BoltzGen"
        )
        if MEND
        else f"[{TAG}] WARNING: like the original BoltzGen, this mode will {would}. Use fast or big mode to avoid this"
    )


def part(before, chains, own, was) -> List[str]:
    """Renumber, in place, new chains whose entity number clashes with another entity."""
    import numpy as np

    number = chains["entity_id"]
    taken, met = own & np.isin(number, before["entity_id"]), {}
    for row in np.flatnonzero(own & ~taken):
        taken[row] = met.setdefault(number[row], was[row]) != was[row]
    if not taken.any():
        return []
    stay = np.concatenate([before, chains[~taken]])
    told = [
        f"{chain['name']} and {'/'.join(stay['name'][stay['entity_id'] == chain['entity_id']])}"
        for chain in chains[taken]
    ]
    pairs = np.stack([number[taken], was[taken]], 1)
    number[taken] = stay["entity_id"].max() + 1 + np.unique(pairs, axis=0, return_inverse=True)[1].reshape(-1)
    return told


def wrap(inner):
    said = set()

    def concatenate(cls, str_1, str_2, return_renaming=False):
        out = inner(cls, str_1, str_2, return_renaming)
        # Skip renumbering if either input is empty, since upstream returns the other unchanged.
        if len(str_1.atoms) and len(str_2.atoms):
            n, chains = len(str_1.chains), (out[0] if return_renaming else out).chains
            own = chains["sym_id"][n:] == str_2.chains["sym_id"]
            told = ", ".join(
                part(chains[:n], chains[n:] if MEND else chains[n:].copy(), own, str_2.chains["entity_id"])
            )
            if told and told not in said:
                said.add(told)
                say(
                    APPLIED,
                    f"give chains {told} the same entity number, so the model treats these different chains "
                    "as copies of one molecule",
                    "gives them separate entity numbers",
                )
        return out

    return concatenate


def number(gemmi, structure) -> List[str]:
    """Set label_seq by sequence alignment for all but the first chain of each polymer entity.

    Follows upstream's data/parse/pdb_parser.py:36-60.
    """
    structure.setup_entities()
    told = []
    for entity in structure.entities:
        for name in entity.subchains[1:] if entity.entity_type.name == "Polymer" and len(entity.full_sequence) else ():
            chain = structure[0].get_subchain(name)
            if not len(chain):
                continue
            match = gemmi.align_sequence_to_polymer(
                entity.full_sequence, chain, entity.polymer_type, gemmi.AlignmentScoring()
            ).match_string
            placed, listed = (
                list(zip(chain.first_conformer(), (j + 1 for j, sign in enumerate(match) if sign == "|"))),
                dict(enumerate(entity.full_sequence, 1)),
            )
            if any(place in listed and listed[place] != residue.name for residue, place in placed):
                print_fresh(
                    f"[{TAG}] WARNING: chain {name[0]} of {structure.name}.pdb differs from its SEQRES records, "
                    "so it is read without coordinates, as in the original BoltzGen. If your spec uses that "
                    "chain, correct those records"
                )
                continue
            for residue, place in placed:
                residue.label_seq = place
            told.append(name[0])
    return told


class Gemmi:
    def __init__(self, gemmi):
        self._gemmi, self.numbered = gemmi, {}

    def __getattr__(self, name):
        return getattr(self._gemmi, name)

    def read_structure(self, path):
        structure = self._gemmi.read_structure(path)
        told = number(self._gemmi, structure)
        if not told:
            return self._gemmi.read_structure(path)  # Reread so upstream gets the structure unchanged.
        self.numbered[path] = told
        return structure if MEND else self._gemmi.read_structure(path)


def wrap_file(inner, numbered):
    said = set()

    def parse_file(self, item, mols, mol_dir, ligand_id, base_file_path=Path(".")):
        file, before = item["file"], set(numbered)
        out = inner(self, item, mols, mol_dir, ligand_id, base_file_path)
        named = str((Path(base_file_path) / file["path"]).resolve()) if isinstance(file["path"], (str, Path)) else None
        path = next(iter(numbered.keys() - before), named)  # The PDB file just read, possibly via nested YAML.
        if path not in numbered or path in said:
            return out
        used = out[0].chains["name"] if path == named else numbered[path]
        if path == named and (near := file.get("include_proximity")):
            used = (
                [str(entry["chain"]["id"]) for entry in (*near, *file["include"])]
                if isinstance(file.get("include"), list)
                else numbered[path]
            )
        if kept := ", ".join(c for c in numbered[path] if c in used):
            said.add(path)
            say(
                APPLIED_PDB,
                f"read chain(s) {kept} of {path} without coordinates, because the file's SEQRES records give them the "
                "same sequence as an earlier chain",
                "reads their coordinates",
            )
        return out

    return parse_file


def install() -> None:
    """Install both fixes before the data loader forks workers."""
    from boltzgen.data.data import Structure
    from boltzgen.data.parse import pdb_parser, schema

    Structure.concatenate = classmethod(wrap(Structure.concatenate.__func__))
    pdb_parser.gemmi = Gemmi(pdb_parser.gemmi)
    schema.YamlDesignParser.parse_file = wrap_file(schema.YamlDesignParser.parse_file, pdb_parser.gemmi.numbered)

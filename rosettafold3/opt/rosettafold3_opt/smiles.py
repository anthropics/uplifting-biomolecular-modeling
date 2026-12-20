# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Extend RDKit's timeout for SMILES with stereochemistry, except in `exact` mode.

Warn if such a SMILES yields no conformer.
"""

import functools
import sys

from . import _core, swaps


def patient(theirs, mode: str):
    @functools.wraps(theirs)
    def smiles_to_rdkit(smiles, **how):
        marked = set(smiles) & set("@/\\")
        mol = theirs(smiles, **({"timeout": 120} if marked and mode != "exact" else {}) | how)
        if marked and how.get("generate_conformers", True) and not mol.GetNumConformers():
            print(
                "[rosettafold3-opt] WARNING RDKit failed to generate a 3D conformer for the SMILES starting "
                f"with {smiles[:60]!r}, so the ligand's stereocenters may be wrong. Provide the ligand as an "
                "SDF file with 3D coordinates.",
                file=sys.stderr,
                flush=True,
            )
        return mol

    return smiles_to_rdkit


def install(mode: str) -> None:
    if swaps._version("atomworks") == "2.2.1":
        _core.load("autoload").patch_attr_at_import(
            "atomworks.io.tools.rdkit",
            "smiles_to_rdkit",
            functools.partial(patient, mode=mode),
            tag="rosettafold3-opt",
            name="smiles",
        )

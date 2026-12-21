# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Set ligand stereochemistry from CCD coordinates, as OpenFold3 0.5.0 does.

This applies in `fast` and `big` modes. Upstream 0.4.1 gives ligands in ccd_codes random stereochemistry.
"""

import contextlib
import functools
import os
import random
import sys

from opt_core import autoload

from .templ_guard import _log

QUERY, ENV = "openfold3.core.data.primitives.structure.query", "OPENFOLD3_OPT_CCD_STEREO"
# CCD codes whose ideal coordinates give the wrong isomer.
WRONG_IDEALS = (
    "110 24A 3PI 964 A1BM8 A1EB6 A1L1M A58 BLI C49 CHN CPJ CPK CT9 CWI D2C DXL ECO FQ8 FRR GST ITS J4U KSG MA8 "
    "MGB MJC MSL MYG NN3 P2S P3S PCC PII RB0 RPX SCB SQD TXF TYT U25 UPM UQ XPX YJ0 ZQH"
).split()
# Number of conformer searches to skip per CCD code, since they fail slowly or give the wrong isomer.
FAILING = dict.fromkeys("9QQ B13 B1M BCL HCB HEO NUI O7Q OBL OBV SIR".split(), 1) | dict.fromkeys(
    "07G 6MI A1ILF BVQ G0Z IFH MDS MQW NOF RFA ROB THU UP1 YKL YKX YLF".split(), 2
)
_once, _EMBEDS = functools.cache(_log), {}


def _as_observed(mol, rows) -> None:
    import numpy as np
    from rdkit import Chem

    ideal = [atom.GetChiralTag() for atom in mol.GetAtoms()]
    mol.GetConformer().SetPositions(
        np.stack([rows["model_Cartn_" + x].as_array(float, np.nan) for x in "xyz"], 1)[
            rows["type_symbol"].as_array() != "H"
        ]
    )
    Chem.RemoveStereochemistry(mol), Chem.AssignStereochemistryFrom3D(mol)
    for atom, tag in zip(mol.GetAtoms(), ideal):
        atom.SetChiralTag(atom.GetChiralTag() or tag)


def _workable(mol, code: str):
    from rdkit import rdBase
    from rdkit.Chem import AllChem

    freed, how = AllChem.Mol(mol), AllChem.ETKDGv3()
    how.useRandomCoords, how.maxIterations, how.randomSeed = True, 20, 1
    for atom in (x for x in freed.GetAtoms() if x.GetSymbol() not in ("B", "C", "N", "Si", "P", "S")):
        atom.SetChiralTag(AllChem.CHI_UNSPECIFIED)
    for form in (mol, freed)[FAILING.get(code, 0) :]:
        if (name := AllChem.MolToSmiles(AllChem.Mol(form), canonical=False)) not in _EMBEDS:
            with rdBase.BlockLogs():
                _EMBEDS[name] = AllChem.EmbedMolecule(AllChem.AddHs(form), how) >= 0
        if _EMBEDS[name]:
            return form


def with_stereo(process, mend: bool):
    @functools.wraps(process)
    def call(atom_array, atoms_to_mask=None):
        from openfold3.core.data.primitives.structure.conformer import ConformerGenerationError
        from rdkit import Chem

        up = sys.modules[QUERY]
        if atoms_to_mask is not None or {*getattr(atom_array, "molecule_type_id", ())} != {up.MoleculeType.LIGAND}:
            return process(atom_array, atoms_to_mask)
        Chem.SanitizeMol(mol := up.to_mol(atom_array, kekulize=True))
        flat, drawn = Chem.MolToSmiles(mol), random.getstate()
        Chem.AssignStereochemistryFrom3D(mol)
        if (
            mend
            and (code := atom_array.res_name[0]) in WRONG_IDEALS
            and atom_array.coord.tolist() == up.atom_array_from_ccd_code(code, "A").coord.tolist()
        ):
            _as_observed(mol, up.struc.info.get_from_ccd("chem_comp_atom", code))
        mol.RemoveAllConformers()
        if Chem.MolToSmiles(mol) == flat:
            return process(atom_array)
        if not mend:
            _once(
                "WARNING as in the original OpenFold3 0.4.1, ligands in ccd_codes get random stereochemistry. Give "
                f"them as SMILES, or use fast or big mode with {ENV} unset."
            )
            return process(atom_array)
        _once(
            "NOTE unlike the original OpenFold3 0.4.1, this mode takes the stereochemistry of ligands in ccd_codes "
            f"from the Chemical Component Dictionary. Set {ENV}=0 to keep it random."
        )
        with contextlib.suppress(ConformerGenerationError, RuntimeError):
            if (form := _workable(mol, atom_array.res_name[0])) is not None:
                return up.processed_reference_molecule_from_mol(mol=form, atom_names=atom_array.atom_name)
        _once(
            f"WARNING no conformer was found for the correct isomer of {atom_array.res_name[0]}. Falling back to the "
            "original conformer search, which gives random stereochemistry or may fail."
        )
        random.setstate(drawn)  # Restore RNG state to match upstream.
        return process(atom_array)

    return call


def install(tag: str, mend: bool) -> None:
    wrap = functools.partial(with_stereo, mend=mend and os.environ.get(ENV) != "0")
    autoload.patch_attr_at_import(
        QUERY, "processed_reference_molecule_from_atom_array", wrap, tag=tag, name="ccd_stereo"
    )

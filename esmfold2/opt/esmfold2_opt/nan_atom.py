# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Keep CCD atoms named NAN, which upstream drops.

NAN atoms are listed last so the other atoms keep their `atom_idx`. GetPropsAsDict is overridden
because RDKit otherwise reads the name NAN as a number.
"""

from __future__ import annotations

import functools
import sys


def _is_nan(atom) -> bool:
    return atom.HasProp("name") and atom.GetProp("name") == "NAN"


class _NamesAsText:
    def __init__(self, real):
        self.real = real

    def __getattr__(self, name):
        return getattr(self.real, name)

    def GetPropsAsDict(self):
        return self.real.GetPropsAsDict() | ({"name": "NAN"} if _is_nan(self) else {})

    def GetAtoms(self):
        return sorted(map(_NamesAsText, self.real.GetAtoms()), key=_is_nan)

    def GetBonds(self):
        return list(map(_NamesAsText, self.real.GetBonds()))

    def GetBeginAtom(self):
        return _NamesAsText(self.real.GetBeginAtom())

    def GetEndAtom(self):
        return _NamesAsText(self.real.GetEndAtom())


@functools.cache
def install() -> None:
    from esm.models.esmfold2 import conformers

    theirs, say_once = conformers._get_ccd_mol_with_significant_h, functools.cache(sys.stderr.write)

    def with_nan(comp_id):
        mol, conformer = theirs(comp_id)
        if mol is not None and any(map(_is_nan, mol.GetAtoms())):
            say_once(
                f"[esmfold2-opt] NOTE {comp_id} keeps its nitrogen named NAN, which the original model leaves out\n"
            )
            mol = _NamesAsText(mol)
        return mol, conformer

    conformers._get_ccd_mol_with_significant_h = with_nan
    # Clear components cached before this patch.
    for cache in conformers._CCD_CONFORMERS, conformers._CCD_ATOM_CACHE, conformers._CCD_BONDS_CACHE:
        cache.clear()

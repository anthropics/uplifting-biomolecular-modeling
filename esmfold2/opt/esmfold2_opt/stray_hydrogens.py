# Copyright 2026 Anthropic PBC
# SPDX-License-Identifier: Apache-2.0
"""Drop hydrogens that upstream keeps in CCD components.

A hydrogen is dropped only if its sole neighbor is a heavy atom and removing it won't shift indices
used by covalent bonds or distogram conditioning.
"""

from __future__ import annotations

import functools
import importlib
import sys

MODULE = "esm.models.esmfold2.prepare_input"


def _is_stray(token, chain, atoms: list, input) -> bool:
    """Return whether to drop this hydrogen token."""
    if chain.ligand_bonds or any(given.chain_id == chain.chain_id for given in input.distogram_conditioning or ()):
        return False
    residue, name = (
        [atoms[t.atom_start] for t in chain.tokens if t.residue_index == token.residue_index],
        atoms[token.atom_start].name,
    )
    bonds = importlib.import_module(MODULE).get_ligand_ccd_bonds(token.residue_name) or ()
    neighbours = [atom.element for atom in residue if (name, atom.name) in bonds or (atom.name, name) in bonds]
    ends = [
        end
        for b in input.covalent_bonds or ()
        for end in ((b.chain_id1, b.res_idx1, b.atom_idx1), (b.chain_id2, b.res_idx2, b.atom_idx2))
    ]
    earlier = range(token.atom_start - residue[0].atom_index)
    return (
        len(neighbours) == 1
        and neighbours != ["H"]
        and all(end[2] in earlier for end in ends if end[:2] == (chain.chain_id, token.residue_index))
    )


@functools.cache
def install() -> None:
    theirs, say_once = (
        importlib.import_module(MODULE).build_chains_from_input,
        functools.cache(lambda words: print("[esmfold2-opt]", words, file=sys.stderr)),
    )

    def without_hydrogens(input, seed=None):
        chains, tokens, atoms = theirs(input, seed=seed)
        hydrogens = [t for t in tokens if atoms[t.atom_start].element == "H"]
        if any(chains[t.asym_id].ligand_bonds for t in hydrogens):
            say_once(
                "NOTE a SMILES ligand is predicted with a hydrogen, which the original model usually places "
                "far from its atom"
            )
        if not (stray := {t.token_index for t in hydrogens if _is_stray(t, chains[t.asym_id], atoms, input)}):
            return chains, tokens, atoms
        for k in sorted(stray):
            say_once(
                f"NOTE {tokens[k].residue_name} is predicted without the hydrogens that the "
                "original model keeps and misplaces"
            )
        tokens, kept = [], []
        for chain in chains:
            chain.tokens = [t for t in chain.tokens if t.token_index not in stray]
            for token in chain.tokens:
                own, token.token_index, token.atom_start = (
                    atoms[token.atom_start : token.atom_start + token.atom_count],
                    len(tokens),
                    len(kept),
                )
                for k, atom in enumerate(own, len(kept)):
                    atom.token_index, atom.atom_index = token.token_index, k
                tokens.append(token), kept.extend(own)
        return chains, tokens, kept

    importlib.import_module(MODULE).build_chains_from_input = without_hydrogens
